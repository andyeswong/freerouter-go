// Package models holds the "vademécum" — the table of LLM models the router
// can choose from. Mirrors Pillbox's LlmModel: routing is data-driven, not
// keyword-driven. The cheapest sufficient model wins.
package models

import "time"

// Tier is the coarse complexity bucket a request maps to. 1 = trivial, 5 = hardest.
type Tier int

const (
	TierSimple    Tier = 1
	TierMedium    Tier = 2
	TierComplex   Tier = 3
	TierReasoning Tier = 4
	TierMax       Tier = 5
)

// Health is the result of the last scan against the model endpoint.
type Health string

const (
	HealthUnknown  Health = "unknown"
	HealthUp       Health = "up"
	HealthDegraded Health = "degraded"
	HealthDown     Health = "down"
)

// LlmModel is one routable model. Pricing is per 1M tokens.
//
// Routing key fields (see repo.CandidatesFor):
//   - TierMax: the highest tier this model is allowed to serve. A request at
//     tier T is eligible for any model whose TierMax >= T.
//   - Cost: relative cost rank used for ordering (lower wins).
//   - Weight: tie-breaker preference (higher wins).
type LlmModel struct {
	ID uint `gorm:"primaryKey" json:"id"`

	Name       string `gorm:"uniqueIndex;not null" json:"name"`        // human label, also the id callers may pin
	Provider   string `json:"provider"`                                // anthropic | openai | ollama | ...
	ModelID    string `gorm:"not null" json:"model_id"`                // upstream model id sent over the wire
	APIBaseURL string `json:"api_base_url"`                            // OpenAI-compatible base, e.g. http://localhost:11434/v1
	APIKeyRef  string `json:"api_key_ref"`                             // name of env var / secret holding the key (never the key itself)

	InputPrice    float64 `json:"input_price"`  // USD per 1M input tokens
	OutputPrice   float64 `json:"output_price"` // USD per 1M output tokens
	ContextWindow int     `json:"context_window"`

	// CharsPerToken is the empirical chars-per-token ratio for this model,
	// auto-calibrated (EMA) from real usage.prompt_tokens on every request.
	// Used to size context for routing and to estimate token counts when a
	// provider doesn't report them. Default 4.0.
	CharsPerToken float64 `gorm:"default:4" json:"chars_per_token"`

	TierMax Tier `gorm:"index" json:"tier_max"`
	Cost    int  `gorm:"index" json:"cost"`   // ordering rank, lower = cheaper
	Weight  int  `json:"weight"`              // tie-breaker, higher = preferred

	// Group tags a model into a load-balancing pool. When the routing winner
	// carries a Group, requests are spread across its healthy peers that tie it
	// on the ordering keys (same group, tier_max and cost) — genuinely
	// interchangeable models — drawn weighted by Weight (see router.lbPick).
	// Empty = no pool: the model is routed by the plain deterministic order, so
	// ungrouped behavior is unchanged. Two similar models (e.g. MiniMax-M3 and
	// GLM-5.2 at tier5) sharing a Group split their traffic and back each other
	// up: if one goes unhealthy its share flows to the peer automatically.
	Group string `gorm:"index" json:"group"`

	// CustomSystemPrompt, if set, is injected as a system message at the front
	// of every request routed to this model — per-model behavior steering
	// (e.g. "do not execute tools, return the command instead").
	CustomSystemPrompt string `json:"custom_system_prompt"`

	// ForceNoExec injects "no_exec":true into every request to this model. For
	// cc_bridge-backed Claude models it means: don't execute tools, return the
	// tool call to the parent harness instead. See cc_bridge no_exec mode.
	ForceNoExec bool `json:"force_no_exec"`

	// ToolsOK = the model plays nicely with stateless OpenAI function-calling
	// clients. Set false for models whose API breaks such clients (e.g. DeepSeek
	// v4 thinking mode requires reasoning_content to be round-tripped, which
	// clients like Charm Crush / OpenCode don't preserve). Requests that carry
	// tools are routed only to ToolsOK models. Default true.
	ToolsOK bool `gorm:"default:true" json:"tools_ok"`

	// JSONSchemaOK = the model accepts response_format:{"type":"json_schema"}
	// (strict structured output). Most OpenAI-compatible providers we route to
	// do NOT: DeepSeek/GLM/MiniMax reject it upstream with 400 "This
	// response_format type is unavailable now". Default false, so a request
	// demanding a JSON schema is only routed to models explicitly marked
	// capable (e.g. real Claude via cc_bridge) instead of failing at the
	// provider. Requests without response_format ignore this flag entirely.
	JSONSchemaOK bool `gorm:"index;default:false" json:"json_schema_ok"`

	// VisionOK = the model accepts image_url content parts (multimodal input).
	// Measured 2026-09-07 against every provider in the vademécum: MiniMax-M3
	// and gpt-6-astra see the image; glm-5.2/minimax-m2.7 (Ollama Cloud) 400
	// with "this model does not support image input"; DeepSeek is the trap —
	// it answers 200 and silently DROPS the image (flash says "I can't see the
	// image", pro burns thousands of reasoning tokens about an image it never
	// saw). A request carrying images must therefore be routed only to models
	// explicitly marked capable. Default false.
	VisionOK bool `gorm:"index;default:false" json:"vision_ok"`

	Enabled bool   `gorm:"index" json:"enabled"`
	Health  Health `gorm:"default:unknown" json:"health"`
	LatencyP50Ms int `json:"latency_p50_ms"`

	CreatedAt time.Time `json:"created_at"`
	UpdatedAt time.Time `json:"updated_at"`
}
