package models

import "gorm.io/gorm"

// Repo wraps DB access to the vademécum.
type Repo struct{ db *gorm.DB }

func NewRepo(db *gorm.DB) *Repo { return &Repo{db: db} }

// AutoMigrate creates/updates the schema.
func (r *Repo) AutoMigrate() error { return r.db.AutoMigrate(&LlmModel{}) }

// CandidateQuery describes what a routing decision needs from a model.
type CandidateQuery struct {
	Tier               Tier    // minimum capability the request needs
	HasTools           bool    // request carries function-calling tools → only ToolsOK models
	RequiresVision     bool    // request carries image_url parts → only VisionOK models
	RequiresJSONSchema bool    // response_format=json_schema → only JSONSchemaOK models
	ContextChars       int     // total chars across ALL messages; 0 = skip context filter
	MaxOutput          int     // tokens to reserve for the completion
	Margin             float64 // safety multiplier on estimated input tokens (default 1.2)
	Name               string  // non-empty → only the model with exactly this name
}

// CandidatesFor returns eligible models ordered cheapest-sufficient first.
//
// This is the heart of data-driven routing, ported from Pillbox's
// LlmModel::scopeCandidatesFor. Order: tier_max ASC, cost ASC, weight DESC.
// The first healthy result is the model to use.
//
// Filters:
//   - enabled = true
//   - tier_max >= requested tier (model is capable enough)
//   - json_schema_ok = true ONLY when the caller sent response_format=json_schema
//   - context fits: each model is judged by ITS OWN chars_per_token ratio —
//     estimated_input = context_chars/chars_per_token, and the model qualifies
//     when context_window >= estimated_input*margin + max_output (0 window = kept)
func (r *Repo) CandidatesFor(q CandidateQuery) ([]LlmModel, error) {
	tx := r.db.Where("enabled = ?", true).
		Where("tier_max >= ?", q.Tier)

	if q.Name != "" {
		tx = tx.Where("name = ?", q.Name)
	}
	if q.HasTools {
		// Exclude models that break stateless function-calling clients.
		tx = tx.Where("tools_ok = ?", true)
	}
	if q.RequiresVision {
		// Hard filter: a text-only model doesn't fail loudly on images —
		// DeepSeek answers 200 and silently drops them (measured 2026-09-07),
		// which is worse than an error.
		tx = tx.Where("vision_ok = ?", true)
	}
	if q.RequiresJSONSchema {
		// NOT a hard filter on json_schema_ok: measured 2026-07-28, no provider
		// in the vademécum implements response_format=json_schema (DeepSeek 400s,
		// Ollama Cloud and cc_bridge accept it and ignore it), so the proxy
		// emulates it by instruction. What that emulation needs is a model whose
		// answer is the answer — exactly the property tools_ok already tracks,
		// since it is false for models whose thinking mode returns content in a
		// shape stateless clients can't use. A natively capable model, if one
		// ever exists, is preferred by the ORDER below.
		tx = tx.Where("tools_ok = ?", true)
	}
	if q.ContextChars > 0 {
		margin := q.Margin
		if margin <= 0 {
			margin = 1.2
		}
		// per-row arithmetic: divide by the model's own chars_per_token (guard 0).
		tx = tx.Where(
			"context_window = 0 OR context_window >= "+
				"(CAST(? AS REAL) / (CASE WHEN chars_per_token > 0 THEN chars_per_token ELSE 4 END)) * ? + ?",
			q.ContextChars, margin, q.MaxOutput)
	}

	order := "tier_max ASC, cost ASC, weight DESC"
	if q.RequiresJSONSchema {
		// Prefer a natively capable model over one that has to be instructed.
		order = "json_schema_ok DESC, " + order
	}

	var out []LlmModel
	err := tx.Order(order).Find(&out).Error
	return out, err
}

// GetByName returns the model with exactly that name, or nil if there is none.
// Find with a limit rather than First: an unknown name is ordinary client input
// and must not be logged as a "record not found" error.
func (r *Repo) GetByName(name string) (*LlmModel, error) {
	var rows []LlmModel
	if err := r.db.Where("name = ?", name).Limit(1).Find(&rows).Error; err != nil || len(rows) == 0 {
		return nil, err
	}
	return &rows[0], nil
}

// UpdateCharsPerToken folds an observed ratio into the model's EMA. Observations
// outside a sane range are ignored (provider quirks / bad data). alpha in (0,1].
func (r *Repo) UpdateCharsPerToken(id uint, observed, alpha float64) error {
	if observed < 1.5 || observed > 8 {
		return nil
	}
	var m LlmModel
	if err := r.db.First(&m, id).Error; err != nil {
		return err
	}
	cur := m.CharsPerToken
	if cur <= 0 {
		cur = 4
	}
	next := alpha*observed + (1-alpha)*cur
	return r.db.Model(&LlmModel{}).Where("id = ?", id).Update("chars_per_token", next).Error
}

// MostExpensiveEnabled returns the priciest enabled model, used as the honest
// savings baseline (fixes freerouter's hardcoded claude-opus baseline).
func (r *Repo) MostExpensiveEnabled() (*LlmModel, error) {
	var m LlmModel
	err := r.db.Where("enabled = ?", true).
		Order("(input_price + output_price) DESC").
		First(&m).Error
	if err != nil {
		return nil, err
	}
	return &m, nil
}

func (r *Repo) List() ([]LlmModel, error) {
	var out []LlmModel
	return out, r.db.Order("tier_max ASC, cost ASC").Find(&out).Error
}

func (r *Repo) Get(id uint) (*LlmModel, error) {
	var m LlmModel
	return &m, r.db.First(&m, id).Error
}

// Create inserts the model and then Saves it with the caller's capability
// flags restored. Two traps compose here (both measured in prod 2026-09-07
// creating gpt-6-astra): (1) a bool with a gorm default (ToolsOK default:true)
// is OMITTED from the INSERT when the struct carries the zero value, so the
// column default silently flips an explicit tools_ok:false to true; (2) Create
// then refreshes the struct from the DB (RETURNING), overwriting the caller's
// false — so a naive follow-up Save persists the flipped value right back.
// Snapshot the flags before Create, restore them, then Save every column.
func (r *Repo) Create(m *LlmModel) error {
	toolsOK, jsonOK, visionOK := m.ToolsOK, m.JSONSchemaOK, m.VisionOK
	if err := r.db.Create(m).Error; err != nil {
		return err
	}
	m.ToolsOK, m.JSONSchemaOK, m.VisionOK = toolsOK, jsonOK, visionOK
	return r.db.Save(m).Error
}
func (r *Repo) Save(m *LlmModel) error   { return r.db.Save(m).Error }
func (r *Repo) Delete(id uint) error     { return r.db.Delete(&LlmModel{}, id).Error }
