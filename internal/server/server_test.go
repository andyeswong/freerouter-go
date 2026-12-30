package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/gin-gonic/gin"
	"github.com/glebarez/sqlite"
	"gorm.io/gorm"

	"github.com/andyeswong/freerouter-go/internal/auth"
	"github.com/andyeswong/freerouter-go/internal/models"
	"github.com/andyeswong/freerouter-go/internal/promptlog"
	"github.com/andyeswong/freerouter-go/internal/quota"
	"github.com/andyeswong/freerouter-go/internal/router"
	"github.com/andyeswong/freerouter-go/internal/secrets"
	"github.com/andyeswong/freerouter-go/internal/usage"
)

// harness is the whole server on a throwaway database, wired as in main.go.
type harness struct {
	engine *gin.Engine
	repo   *models.Repo
	tokens *auth.Repo
	usage  *usage.Repo
}

func newHarness(t *testing.T) *harness {
	t.Helper()
	gin.SetMode(gin.TestMode)
	db, err := gorm.Open(sqlite.Open(t.TempDir()+"/t.db"), &gorm.Config{})
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, err := db.DB()
	if err != nil {
		t.Fatal(err)
	}
	sqlDB.SetMaxOpenConns(1)
	t.Cleanup(func() { sqlDB.Close() })

	h := &harness{repo: models.NewRepo(db), tokens: auth.NewRepo(db), usage: usage.NewRepo(db)}
	secretsRepo := secrets.NewRepo(db)
	for _, migrate := range []func() error{h.repo.AutoMigrate, h.tokens.AutoMigrate, h.usage.AutoMigrate, secretsRepo.AutoMigrate} {
		if err := migrate(); err != nil {
			t.Fatal(err)
		}
	}
	srv := New(h.repo, router.New(h.repo, router.HeuristicConfig{}), h.tokens, h.usage, secretsRepo,
		quota.NewTracker(h.usage, time.UTC), promptlog.New(promptlog.Config{}), "adm")
	h.engine = srv.Engine()
	return h
}

func (h *harness) do(method, path, bearer, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	if bearer != "" {
		req.Header.Set("Authorization", "Bearer "+bearer)
	}
	w := httptest.NewRecorder()
	h.engine.ServeHTTP(w, req)
	return w
}

// token issues a consumer token, with model choice on if allow is true.
func (h *harness) token(t *testing.T, allow bool) (uint, string) {
	t.Helper()
	tok, plain, err := h.tokens.Issue("dev")
	if err != nil {
		t.Fatal(err)
	}
	if allow {
		if err := h.tokens.SetModelChoice(tok.ID, true); err != nil {
			t.Fatal(err)
		}
	}
	return tok.ID, plain
}

func (h *harness) allows(t *testing.T, id uint) bool {
	t.Helper()
	tok, err := h.tokens.Get(id)
	if err != nil {
		t.Fatal(err)
	}
	return tok.AllowModelChoice
}

func TestModelChoiceToggle(t *testing.T) {
	h := newHarness(t)
	id, _ := h.token(t, false)
	path := fmt.Sprintf("/admin/tokens/%d/model-choice", id)
	if h.allows(t, id) {
		t.Fatal("a new token starts with model choice off")
	}
	w := h.do("PUT", path, "adm", `{"allow":true}`)
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"allow_model_choice":true`) {
		t.Fatalf("turn on: %d %s", w.Code, w.Body)
	}
	if w := h.do("PUT", path, "adm", `{}`); w.Code != http.StatusBadRequest {
		t.Errorf("without allow: %d, want 400", w.Code)
	}
	if w := h.do("PUT", "/admin/tokens/999/model-choice", "adm", `{"allow":true}`); w.Code != http.StatusNotFound {
		t.Errorf("unknown token: %d, want 404", w.Code)
	}
	if !h.allows(t, id) {
		t.Fatal("a rejected request must not change the flag")
	}
	h.do("PUT", path, "adm", `{"allow":false}`)
	if w := h.do("GET", "/admin/tokens", "adm", ""); !strings.Contains(w.Body.String(), `"allow_model_choice":false`) {
		t.Errorf("token list does not show the flag: %s", w.Body)
	}
}

// fixture is a harness with models that answer from a fake provider.
type fixture struct {
	*harness
	hits atomic.Int64 // requests that reached the fake provider
}

// chatFixture registers five models. "barato" is the cheapest, so it is what
// automatic routing picks.
func chatFixture(t *testing.T) *fixture {
	t.Helper()
	f := &fixture{harness: newHarness(t)}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.hits.Add(1)
		var body struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.Header().Set("Content-Type", "application/json")
		if body.Model == "m-429" {
			w.WriteHeader(http.StatusTooManyRequests)
			fmt.Fprint(w, `{"error":"rate limited"}`)
			return
		}
		fmt.Fprintf(w, `{"model":%q,"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}`, body.Model)
	}))
	t.Cleanup(upstream.Close)

	for _, m := range []models.LlmModel{
		{Name: "barato", ModelID: "m-barato", APIBaseURL: upstream.URL, Cost: 0, Enabled: true},
		{Name: "caro", ModelID: "m-caro", APIBaseURL: upstream.URL, Cost: 9, Enabled: true},
		{Name: "limitado", ModelID: "m-429", APIBaseURL: upstream.URL, Cost: 9, Enabled: true},
		{Name: "caido", ModelID: "m-caido", APIBaseURL: "http://127.0.0.1:1", Cost: 9, Enabled: true},
		{Name: "apagado", ModelID: "m-off", APIBaseURL: upstream.URL, Cost: 9, Enabled: false},
	} {
		m.TierMax, m.ToolsOK = 5, true
		if err := f.repo.Create(&m); err != nil {
			t.Fatal(err)
		}
	}
	return f
}

func (f *fixture) chat(token, model string) *httptest.ResponseRecorder {
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hola"}]}`, model)
	return f.do("POST", "/v1/chat/completions", token, body)
}

// waitRecord polls for a usage row: rows are written off the request path.
func (f *fixture) waitRecord(t *testing.T, match func(usage.Record) bool) {
	t.Helper()
	var rows []usage.Record
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		var err error
		if rows, err = f.usage.Recent(usage.Filter{}, 100); err != nil {
			t.Fatal(err)
		}
		for _, r := range rows {
			if match(r) {
				return
			}
		}
	}
	t.Fatalf("usage row not found in %+v", rows)
}

func TestChatModelChoice(t *testing.T) {
	f := chatFixture(t)
	for _, tc := range []struct {
		allow  bool
		model  string
		status int
		routed string
	}{
		{false, "caro", 200, "barato"},
		{false, "apagado", 200, "barato"},
		{false, "no-existe", 200, "barato"},
		{true, "", 200, "barato"},
		{true, "auto", 200, "barato"},
		{true, "caro", 200, "caro"},
		{true, "limitado", 429, "limitado"},
		{true, "caido", 502, "caido"},
		{true, "apagado", 404, ""},
		{true, "no-existe", 404, ""},
	} {
		_, plain := f.token(t, tc.allow)
		before := f.hits.Load()
		w := f.chat(plain, tc.model)
		if w.Code != tc.status || w.Header().Get("X-FreeRouter-Model") != tc.routed {
			t.Errorf("allow=%v model=%q: %d %q, want %d %q", tc.allow, tc.model, w.Code, w.Header().Get("X-FreeRouter-Model"), tc.status, tc.routed)
		}
		// The header is the router's decision; this is what the provider was asked for.
		if tc.status == 200 && !strings.Contains(w.Body.String(), `"model":"m-`+tc.routed+`"`) {
			t.Errorf("allow=%v model=%q: provider was not asked for %q: %s", tc.allow, tc.model, tc.routed, w.Body)
		}
		if tc.routed == "" && (f.hits.Load() != before || !strings.Contains(w.Body.String(), `"code":"model_`)) {
			t.Errorf("%q: a rejection must not call the provider and must carry a code: %s", tc.model, w.Body)
		}
		if tc.status == 429 && !strings.Contains(w.Body.String(), "rate limited") {
			t.Errorf("the provider error must be passed through: %s", w.Body)
		}
	}
}

func TestPinnedIsRecordedAndToggleIsLive(t *testing.T) {
	f := chatFixture(t)
	id, plain := f.token(t, false)
	if got := f.chat(plain, "caro").Header().Get("X-FreeRouter-Model"); got != "barato" {
		t.Fatalf("off: %q", got)
	}
	f.do("PUT", fmt.Sprintf("/admin/tokens/%d/model-choice", id), "adm", `{"allow":true}`)
	w := f.chat(plain, "caro")
	if w.Header().Get("X-FreeRouter-Model") != "caro" || w.Header().Get("X-FreeRouter-Tier") != "0" {
		t.Fatalf("on: %v", w.Header())
	}
	f.chat(plain, "no-existe")
	f.waitRecord(t, func(r usage.Record) bool {
		return r.Model == "caro" && r.Method == "pinned" && r.Tier == 0 && r.Status == 200
	})
	f.waitRecord(t, func(r usage.Record) bool { return r.Model == "no-existe" && r.Method == "pinned" && r.Status == 404 })
}

func TestListModelsByChoice(t *testing.T) {
	f := chatFixture(t)
	for _, tc := range []struct {
		allow   bool
		showOff bool
	}{{false, true}, {true, false}} {
		_, plain := f.token(t, tc.allow)
		body := f.do("GET", "/v1/models", plain, "").Body.String()
		if !strings.Contains(body, `"id":"caro"`) {
			t.Errorf("allow=%v: an enabled model is missing: %s", tc.allow, body)
		}
		if got := strings.Contains(body, `"id":"apagado"`); got != tc.showOff {
			t.Errorf("allow=%v: disabled model listed=%v, want %v", tc.allow, got, tc.showOff)
		}
	}
}

// A rejected model name is client input: it must not be echoed or stored whole.
func TestRejectedModelNameIsTruncated(t *testing.T) {
	f := chatFixture(t)
	_, plain := f.token(t, true)
	w := f.chat(plain, strings.Repeat("ñ", 100_000))
	if w.Code != http.StatusNotFound || w.Body.Len() > 1000 || !utf8.Valid(w.Body.Bytes()) {
		t.Fatalf("status=%d, body of %d bytes", w.Code, w.Body.Len())
	}
	want := strings.Repeat("ñ", 100) + "…"
	f.waitRecord(t, func(r usage.Record) bool { return r.Status == http.StatusNotFound && r.Model == want })
}
