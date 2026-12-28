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
	return &PinError{Status: status, Code: code, Message: fmt.Sprintf(format, name)}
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
	// The same context filter the automatic route uses, narrowed to one model.
	fits, err := rt.repo.CandidatesFor(models.CandidateQuery{
		Name:         name,
		ContextChars: ctxChars,
		MaxOutput:    min(req.MaxTokens, MaxOutputClamp),
		Margin:       1.2,
	})
	if err != nil {
		return nil, err
	}
	if len(fits) == 0 {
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
