package auth

import (
	"testing"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"
)

// legacyToken is the api_tokens table as it was before allow_model_choice.
type legacyToken struct {
	ID        uint `gorm:"primaryKey"`
	Name      string
	TokenHash string
	Prefix    string
	Enabled   bool
}

func (legacyToken) TableName() string { return "api_tokens" }

func TestMigrateKeepsExistingTokensOff(t *testing.T) {
	db, err := gorm.Open(sqlite.Open(t.TempDir()+"/t.db"), &gorm.Config{})
	if err != nil {
		t.Fatal(err)
	}
	sqlDB, _ := db.DB()
	sqlDB.SetMaxOpenConns(1)
	t.Cleanup(func() { sqlDB.Close() })

	if err := db.AutoMigrate(&legacyToken{}); err != nil {
		t.Fatal(err)
	}
	if err := db.Create(&legacyToken{Name: "viejo", TokenHash: hashToken("frgo_x"), Enabled: true}).Error; err != nil {
		t.Fatal(err)
	}

	r := NewRepo(db)
	if err := r.AutoMigrate(); err != nil {
		t.Fatal(err)
	}
	tok, ok := r.Verify("frgo_x")
	if !ok || tok.AllowModelChoice {
		t.Fatalf("ok=%v tok=%+v, want a valid token with model choice off", ok, tok)
	}
}
