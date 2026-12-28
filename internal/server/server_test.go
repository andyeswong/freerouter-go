package server

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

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
