package router

import (
	"errors"
	"math/rand/v2"

	"github.com/andyeswong/freerouter-go/internal/models"
)

// Request is what the router needs to make a decision. Fields beyond Prompt are
// optional caller hints — when present they override the heuristic classifier.
type Request struct {
	Prompt             string
	SystemPrompt       string
	MaxTokens          int
	ContextChars       int  // total chars across ALL messages (for context sizing); 0 = derive from prompt+system
	HasTools           bool // request carries function-calling tools → only ToolsOK models
	RequiresVision     bool // request carries image_url parts → only VisionOK models
	RequiresJSONSchema bool // response_format=json_schema → only JSONSchemaOK models

	// Optional declared metadata (data-driven path, preferred over heuristics).
	Tier models.Tier // 0 = let the classifier decide
}

// Decision is the routing result plus metadata for logging / savings.
type Decision struct {
	Model       models.LlmModel
	Tier        models.Tier
	Confidence  float64
	Method      string // "declared" | "override" | "heuristic" | "pinned"
	CostEstimate float64
	BaselineCost float64
	Savings      float64 // fraction [0,1] vs most-expensive enabled model
	Reason       string
}

var ErrNoCandidate = errors.New("no eligible model for request")

// ErrNoJSONSchemaModel names the structured-output case specifically: the
// schema is emulated by instruction, which needs a model that answers plainly
// (tools_ok), so the fix is to enable one — not to shrink the request.
// ErrNoVisionModel names the multimodal case: the request carries images and
// no enabled vision_ok model can serve its tier/context. Enabling one (or
// marking a capable model vision_ok) is the fix.
var ErrNoVisionModel = errors.New("no eligible model can serve an image request (needs an enabled vision_ok model)")

var ErrNoJSONSchemaModel = errors.New("no eligible model can serve a json_schema request (needs an enabled tools_ok model)")

// MaxOutputClamp caps the caller-supplied max_output used for the context-fit
// check in CandidatesFor. No real model streams hundreds of thousands of output
// tokens; some clients (e.g. Coder's aibridge) reserve a huge output budget
// derived from a 1M context_limit, which — added to a large input — wrongly
// pushes even 1M-window models past the context filter, yielding a spurious
// "no eligible model". Clamping only affects ROUTING eligibility; the untouched
// request body (with the caller's original max_tokens) is still relayed upstream.
var MaxOutputClamp = 131072

// Router ties the classifier to the vademécum.
type Router struct {
	repo *models.Repo
	cfg  HeuristicConfig
}

func New(repo *models.Repo, cfg HeuristicConfig) *Router {
	return &Router{repo: repo, cfg: cfg}
}

func estTokens(s string) int { return (len(s) + 3) / 4 }

// Route picks the cheapest sufficient healthy model.
func (rt *Router) Route(req Request) (*Decision, error) {
	prompt := req.Prompt
	method := "heuristic"
	tier := req.Tier
	conf := 0.6

	// 1. Mode override (prompt prefix) beats everything.
	if ot, stripped, ok := ModeOverride(prompt); ok {
		tier, prompt, method, conf = ot, stripped, "override", 0.99
	} else if tier != 0 {
		method, conf = "declared", 0.95
	}

	// 2. Heuristic fallback only if still no tier.
	if tier == 0 {
		tier, conf = Classify(prompt, estTokens(prompt), rt.cfg)
	}

	// Size the real request by ALL messages, not just the last prompt.
	ctxChars := req.ContextChars
	if ctxChars == 0 {
		ctxChars = len(req.SystemPrompt) + len(req.Prompt)
	}

	// Clamp an unrealistic caller max_output for the context-fit check only.
	maxOut := req.MaxTokens
	if maxOut > MaxOutputClamp {
		maxOut = MaxOutputClamp
	}

	cands, err := rt.repo.CandidatesFor(models.CandidateQuery{
		Tier:               tier,
		HasTools:           req.HasTools,
		RequiresVision:     req.RequiresVision,
		RequiresJSONSchema: req.RequiresJSONSchema,
		ContextChars:       ctxChars,
		MaxOutput:          maxOut,
		Margin:             1.2,
	})
	if err != nil {
		return nil, err
	}

	// First healthy candidate; fall back to first candidate if none are "up".
	var pick *models.LlmModel
	for i := range cands {
		if cands[i].Health == models.HealthUp || cands[i].Health == models.HealthUnknown {
			pick = &cands[i]
			break
		}
	}
	if pick == nil && len(cands) > 0 {
		pick = &cands[0]
	}
	if pick == nil {
		if req.RequiresVision {
			return nil, ErrNoVisionModel
		}
		if req.RequiresJSONSchema {
			return nil, ErrNoJSONSchemaModel
		}
		return nil, ErrNoCandidate
	}

	// Load-balance across the winner's group, if it has one.
	pick = lbPick(cands, pick)

	d := &Decision{
		Model:      *pick,
		Tier:       tier,
		Confidence: conf,
		Method:     method,
	}
	// Estimate input tokens for the savings calc using the chosen model's ratio.
	cpt := pick.CharsPerToken
	if cpt <= 0 {
		cpt = 4
	}
	estInput := int(float64(ctxChars) / cpt)
	rt.computeSavings(d, estInput, req.MaxTokens)
	d.Reason = method + " -> tier " + tierName(tier)
	return d, nil
}

// lbPick spreads load across a group of interchangeable models. Given the
// deterministic winner, it gathers every healthy candidate that ties it on the
// ordering keys — same Group, TierMax and Cost — and draws one weighted by
// Weight. Because the pool is exactly the winning (tier_max, cost) bucket, load
// balancing never routes to a strictly costlier or higher-tier model: the
// cheapest-sufficient law holds. A member that is down (or the whole feature,
// via an empty Group) drops out, so its share flows to the surviving peer and
// ungrouped routing stays byte-for-byte identical to the plain order.
func lbPick(cands []models.LlmModel, winner *models.LlmModel) *models.LlmModel {
	if winner.Group == "" {
		return winner
	}
	var pool []*models.LlmModel
	total := 0
	for i := range cands {
		c := &cands[i]
		if c.Group != winner.Group || c.TierMax != winner.TierMax || c.Cost != winner.Cost {
			continue
		}
		if c.Health != models.HealthUp && c.Health != models.HealthUnknown {
			continue
		}
		w := c.Weight
		if w < 1 {
			w = 1
		}
		total += w
		pool = append(pool, c)
	}
	if len(pool) < 2 {
		return winner
	}
	// Weighted draw: r in [0,total) lands in one member's slice ∝ its weight.
	r := rand.IntN(total)
	for _, c := range pool {
		w := c.Weight
		if w < 1 {
			w = 1
		}
		if r < w {
			return c
		}
		r -= w
	}
	return pool[len(pool)-1]
}

func tierName(t models.Tier) string {
	switch t {
	case models.TierSimple:
		return "SIMPLE"
	case models.TierMedium:
		return "MEDIUM"
	case models.TierComplex:
		return "COMPLEX"
	case models.TierReasoning:
		return "REASONING"
	default:
		return "MAX"
	}
}
