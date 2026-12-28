package router

import (
	"fmt"
	"net/http"

	"github.com/andyeswong/freerouter-go/internal/models"
)

// PinError says why a requested model cannot serve a request. Status and Code
// are meant to be returned to the client as they are.
type PinError struct {
	Status  int
	Code    string
	Message string
}

func (e *PinError) Error() string { return e.Message }

func pinError(status int, code, format, name string) *PinError {
	return &PinError{Status: status, Code: code, Message: fmt.Sprintf(format, ShortName(name))}
}

// ShortName cuts a model name sent by a client to a length that is safe to echo
// back and to store.
func ShortName(name string) string {
	const limit = 100
	if r := []rune(name); len(r) > limit {
		return string(r[:limit]) + "…"
	}
	return name
}

// Pin resolves the model a caller asked for by name. It returns exactly that
// model or an error: no classification, no group balancing and no substitute.
// Health is not consulted, because it is only refreshed by a manual scan and may
// be stale.
func (rt *Router) Pin(name string, req Request) (*Decision, error) {
	m, err := rt.repo.GetByName(name)
	if err != nil {
		return nil, err
	}
	switch {
	case m == nil:
		return nil, pinError(http.StatusNotFound, "model_not_found", "model %q does not exist", name)
	case !m.Enabled:
		return nil, pinError(http.StatusNotFound, "model_disabled", "model %q is disabled", name)
	// json_schema is emulated by instruction, which needs a tools_ok model too.
	case (req.HasTools || req.RequiresJSONSchema) && !m.ToolsOK:
		return nil, pinError(http.StatusBadRequest, "model_not_capable", "model %q cannot handle tools or structured output", name)
	case req.RequiresVision && !m.VisionOK:
		return nil, pinError(http.StatusBadRequest, "model_not_capable", "model %q cannot read images", name)
	}

	ctxChars := req.ContextChars
	if ctxChars == 0 {
		ctxChars = len(req.SystemPrompt) + len(req.Prompt)
	}
	if !canFit(m, ctxChars, min(req.MaxTokens, MaxOutputClamp)) {
		return nil, pinError(http.StatusBadRequest, "context_length_exceeded", "the request (input plus max_tokens) does not fit in the context window of model %q", name)
	}

	d := &Decision{Model: *m, Confidence: 1, Method: "pinned", Reason: "pinned by caller"}
	cpt := m.CharsPerToken
	if cpt <= 0 {
		cpt = 4
	}
	rt.computeSavings(d, int(float64(ctxChars)/cpt), req.MaxTokens)
	return d, nil
}

// canFit reports false only for a request that clearly cannot fit the model's
// window. It is deliberately looser than the automatic route, which can move to
// a larger model: the learned chars_per_token sinks with tool-heavy traffic
// (tool definitions are billed as tokens but are not part of ContextChars), so
// the estimate assumes at least 4 chars per token and adds no safety margin.
// The provider judges the borderline cases.
func canFit(m *models.LlmModel, ctxChars, maxOutput int) bool {
	if m.ContextWindow == 0 {
		return true
	}
	return float64(ctxChars)/max(m.CharsPerToken, 4)+float64(maxOutput) <= float64(m.ContextWindow)
}
