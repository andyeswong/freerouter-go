package router

import (
	"errors"
	"strings"
	"testing"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	"github.com/andyeswong/freerouter-go/internal/models"
)

func pinRouter(t *testing.T) *Router {
	t.Helper()
	db, err := gorm.Open(sqlite.Open(t.TempDir()+"/t.db"), &gorm.Config{})
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sqlDB.Close() })

	repo := models.NewRepo(db)
	if err := repo.AutoMigrate(); err != nil {
		t.Fatal(err)
	}
	for _, mm := range []models.LlmModel{
		// Degraded, and grouped with a healthy twin: neither may divert a pin.
		{Name: "minimax", ModelID: "MiniMax-M3", Enabled: true, ToolsOK: true, VisionOK: true, TierMax: 5, Cost: 3, Weight: 100, Group: "g", ContextWindow: 1000, Health: models.HealthDegraded},
		{Name: "par", ModelID: "p", Enabled: true, ToolsOK: true, TierMax: 5, Cost: 3, Weight: 100, Group: "g", Health: models.HealthUp},
		{Name: "texto", ModelID: "t", Enabled: true, ToolsOK: false, TierMax: 5},
		{Name: "grande", ModelID: "g", Enabled: true, ToolsOK: true, TierMax: 5, ContextWindow: 200000},
		{Name: "apagado", ModelID: "a", Enabled: false, ToolsOK: true, TierMax: 5},
	} {
		if err := repo.Create(&mm); err != nil {
			t.Fatal(err)
		}
	}
	return New(repo, HeuristicConfig{})
}

func TestPinUsesExactlyThatModel(t *testing.T) {
	rt := pinRouter(t)
	for i := 0; i < 50; i++ {
		d, err := rt.Pin("minimax", Request{Prompt: "/max hola", Tier: 1, ContextChars: 100})
		if err != nil {
			t.Fatal(err)
		}
		if d.Model.Name != "minimax" || d.Method != "pinned" || d.Tier != 0 {
			t.Fatalf("got %s %s tier=%d", d.Model.Name, d.Method, d.Tier)
		}
	}
	if _, err := rt.Pin("grande", Request{ContextChars: 100, MaxTokens: 1_000_000}); err != nil {
		t.Errorf("an oversized max_tokens must be clamped: %v", err)
	}
}

func TestPinRejections(t *testing.T) {
	rt := pinRouter(t)
	for _, tc := range []struct {
		name   string
		req    Request
		status int
		code   string
	}{
		{"nope", Request{}, 404, "model_not_found"},
		{"Minimax", Request{}, 404, "model_not_found"},
		{"MiniMax-M3", Request{}, 404, "model_not_found"},
		{"apagado", Request{}, 404, "model_disabled"},
		{"texto", Request{HasTools: true}, 400, "model_not_capable"},
		{"texto", Request{RequiresJSONSchema: true}, 400, "model_not_capable"},
		{"texto", Request{RequiresVision: true}, 400, "model_not_capable"},
		{"minimax", Request{ContextChars: 100_000}, 400, "context_length_exceeded"},
	} {
		_, err := rt.Pin(tc.name, tc.req)
		var pe *PinError
		if !errors.As(err, &pe) || pe.Status != tc.status || pe.Code != tc.code {
			t.Errorf("%s %+v: got %v, want %d %s", tc.name, tc.req, err, tc.status, tc.code)
			continue
		}
		if !strings.Contains(pe.Message, tc.name) {
			t.Errorf("message does not name %q: %q", tc.name, pe.Message)
		}
	}
}

// max_tokens counts against the window, so even a short prompt can be rejected:
// the message has to say why.
func TestPinContextMessageMentionsMaxTokens(t *testing.T) {
	_, err := pinRouter(t).Pin("minimax", Request{ContextChars: 4, MaxTokens: 5000})
	var pe *PinError
	if !errors.As(err, &pe) || pe.Code != "context_length_exceeded" || !strings.Contains(pe.Message, "max_tokens") {
		t.Fatalf("got %v, want context_length_exceeded mentioning max_tokens", err)
	}
}
