package providers

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/andyeswong/freerouter-go/internal/models"
)

func TestExtractJSON(t *testing.T) {
	cases := []struct {
		name, in, want string
		found          bool
	}{
		{"bare object", `{"a":1}`, `{"a":1}`, true},
		{"code fence", "```json\n{\"a\":1}\n```", `{"a":1}`, true},
		{"prose before and after", `Sure! {"a":1} hope that helps`, `{"a":1}`, true},
		{"nested", `{"a":{"b":[1,2]},"c":3}`, `{"a":{"b":[1,2]},"c":3}`, true},
		{"brace inside string", `{"a":"}{ not a brace"}`, `{"a":"}{ not a brace"}`, true},
		{"escaped quote then brace", `{"a":"say \"hi\"","b":{"c":1}}`, `{"a":"say \"hi\"","b":{"c":1}}`, true},
		{"no object", `there is no json here`, "", false},
		{"unterminated (hit max_tokens)", `{"a":1,"b":`, "", false},
	}
	for _, tc := range cases {
		got, found := ExtractJSON(tc.in)
		if found != tc.found || got != tc.want {
			t.Errorf("%s: ExtractJSON(%q) = (%q,%v), want (%q,%v)", tc.name, tc.in, got, found, tc.want, tc.found)
		}
	}
}

const schemaBody = `{"model":"auto","messages":[{"role":"user","content":"hi"}],
  "response_format":{"type":"json_schema","json_schema":{"name":"tarea","schema":{"type":"object","properties":{"t":{"type":"string"}}}}}}`

// A model that doesn't implement json_schema must receive the schema as an
// instruction and NOT the response_format field — DeepSeek 400s on it and the
// others ignore it silently.
func TestProxyEmulatesSchemaForIncapableModel(t *testing.T) {
	var seen map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &seen)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"{}"}}]}`))
	}))
	defer srv.Close()

	m := models.LlmModel{ModelID: "m1", APIBaseURL: srv.URL, JSONSchemaOK: false}
	resp, err := Proxy(m, []byte(schemaBody))
	if err != nil {
		t.Fatalf("proxy: %v", err)
	}
	Drain(resp.Body)

	if _, present := seen["response_format"]; present {
		t.Error("response_format reached an incapable provider; it must be stripped")
	}
	msgs, _ := seen["messages"].([]any)
	if len(msgs) != 2 {
		t.Fatalf("messages = %d, want 2 (original + instruction)", len(msgs))
	}
	last, _ := msgs[len(msgs)-1].(map[string]any)
	content, _ := last["content"].(string)
	if !strings.Contains(content, "JSON Schema") || !strings.Contains(content, `"t"`) {
		t.Errorf("instruction does not carry the schema: %q", content)
	}
	if role, _ := last["role"].(string); role != "system" {
		t.Errorf("instruction role = %q, want system", role)
	}
}

// A natively capable model must get the field untouched and no instruction.
func TestProxyLeavesSchemaAloneForCapableModel(t *testing.T) {
	var seen map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &seen)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	m := models.LlmModel{ModelID: "m1", APIBaseURL: srv.URL, JSONSchemaOK: true}
	resp, err := Proxy(m, []byte(schemaBody))
	if err != nil {
		t.Fatalf("proxy: %v", err)
	}
	Drain(resp.Body)

	if _, present := seen["response_format"]; !present {
		t.Error("a capable model must still receive response_format")
	}
	if msgs, _ := seen["messages"].([]any); len(msgs) != 1 {
		t.Errorf("messages = %d, want 1 (no instruction appended)", len(msgs))
	}
}

func TestEmulatesJSONSchema(t *testing.T) {
	var req ChatRequest
	if err := json.Unmarshal([]byte(schemaBody), &req); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if !EmulatesJSONSchema(models.LlmModel{JSONSchemaOK: false}, req) {
		t.Error("incapable model + json_schema request should emulate")
	}
	if EmulatesJSONSchema(models.LlmModel{JSONSchemaOK: true}, req) {
		t.Error("capable model must not emulate")
	}
	var plain ChatRequest
	_ = json.Unmarshal([]byte(`{"messages":[]}`), &plain)
	if EmulatesJSONSchema(models.LlmModel{}, plain) {
		t.Error("a request without response_format must not emulate")
	}
}

// A "file" content block — what Coder's aibridge attaches for a large paste —
// took the whole request down with DeepSeek's "unknown variant `file`,
// expected `text`" (prod, 2026-07-29). It must reach the provider as text.
func TestProxyFlattensFileBlocks(t *testing.T) {
	var seen map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &seen)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	// "hola mundo" as a base64 data URI, the OpenAI file_data shape.
	body := `{"model":"auto","messages":[{"role":"user","content":[
	  {"type":"text","text":"resume esto"},
	  {"type":"file","file":{"filename":"paste.txt","file_data":"data:text/plain;base64,aG9sYSBtdW5kbw=="}}]}]}`

	resp, err := Proxy(models.LlmModel{ModelID: "m1", APIBaseURL: srv.URL}, []byte(body))
	if err != nil {
		t.Fatalf("proxy: %v", err)
	}
	Drain(resp.Body)

	msgs, _ := seen["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("messages = %d, want 1", len(msgs))
	}
	blocks, _ := msgs[0].(map[string]any)["content"].([]any)
	if len(blocks) != 2 {
		t.Fatalf("blocks = %d, want 2", len(blocks))
	}
	for i, b := range blocks {
		if typ, _ := b.(map[string]any)["type"].(string); typ != "text" {
			t.Errorf("block %d type = %q, want text", i, typ)
		}
	}
	if got, _ := blocks[1].(map[string]any)["text"].(string); !strings.Contains(got, "hola mundo") {
		t.Errorf("pasted payload lost: block 1 text = %q", got)
	}
}

func TestBlockText(t *testing.T) {
	cases := []struct {
		name, in, want string
		ok             bool
	}{
		{"plain text block", `{"type":"text","text":"hola"}`, "hola", true},
		{"file base64 data uri", `{"type":"file","file":{"file_data":"data:text/plain;base64,aG9sYQ=="}}`, "hola", true},
		{"file plain data uri", `{"type":"file","file":{"file_data":"data:text/plain,hola%20mundo"}}`, "hola mundo", true},
		{"file bare text", `{"type":"file","file":{"file_data":"hola mundo"}}`, "hola mundo", true},
		{"filename prefixed", `{"type":"file","file":{"filename":"a.txt","file_data":"hola"}}`, "a.txt:\nhola", true},
		// Unknown envelope (e.g. an Anthropic-shaped bridge): still recovered.
		{"nested source.data", `{"type":"file","source":{"data":"aG9sYQ=="}}`, "hola", true},
		{"binary attachment named", `{"type":"file","file":{"filename":"x.pdf","file_data":"data:application/pdf;base64,3q2+7w=="}}`,
			"[attachment x.pdf omitted: this model accepts text only]", true},
		{"nothing to show", `{"type":"file"}`, "", false},
		{"image passes through untouched", `{"type":"image_url","image_url":{"url":"http://x/y.png"}}`, "", false},
	}
	for _, tc := range cases {
		var blk map[string]any
		if err := json.Unmarshal([]byte(tc.in), &blk); err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		got, ok := BlockText(blk)
		if got != tc.want || ok != tc.ok {
			t.Errorf("%s: BlockText() = (%q,%v), want (%q,%v)", tc.name, got, ok, tc.want, tc.ok)
		}
	}
}

// Routing sizes the context from Message.Content, so a paste that arrives as a
// file block must not measure as an empty turn.
func TestFileBlockCountsTowardContext(t *testing.T) {
	var req ChatRequest
	body := `{"messages":[{"role":"user","content":[
	  {"type":"file","file":{"filename":"p.txt","file_data":"data:text/plain;base64,aG9sYSBtdW5kbw=="}}]}]}`
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if !strings.Contains(req.Messages[0].Content, "hola mundo") {
		t.Errorf("content = %q, want the decoded paste", req.Messages[0].Content)
	}
	if ContextChars(req.Messages) <= 8 {
		t.Error("a file block measured as an empty context")
	}
}

// --- vision routing + per-provider rewrites (2026-09-07) ---

func TestHasImagesCountsImageURLParts(t *testing.T) {
	raw := `{"model":"auto","messages":[
	 {"role":"user","content":[
	   {"type":"text","text":"what is this?"},
	   {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}`
	var req ChatRequest
	if err := json.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatal(err)
	}
	if !req.HasImages() {
		t.Fatal("expected HasImages=true for image_url content part")
	}
	if req.Messages[0].Content != "what is this?" {
		t.Fatalf("text flattening broken: %q", req.Messages[0].Content)
	}
	// An image must add context weight (vision providers bill it as tokens).
	if got := ContextChars(req.Messages); got < 3200 {
		t.Fatalf("image not charged in ContextChars: %d", got)
	}
}

func TestHasImagesFalseForPlainText(t *testing.T) {
	raw := `{"model":"auto","messages":[{"role":"user","content":"hola"}]}`
	var req ChatRequest
	if err := json.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatal(err)
	}
	if req.HasImages() {
		t.Fatal("expected HasImages=false")
	}
}

func TestPrepareBodyTranslatesMaxTokensForOpenAI(t *testing.T) {
	m := models.LlmModel{Provider: "openai", ModelID: "gpt-6-astra"}
	out, err := PrepareBody(m, []byte(`{"model":"auto","max_tokens":500,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(out, &body); err != nil {
		t.Fatal(err)
	}
	if _, has := body["max_tokens"]; has {
		t.Fatal("max_tokens must be stripped for openai provider")
	}
	if v, _ := body["max_completion_tokens"].(float64); v != 500 {
		t.Fatalf("max_completion_tokens = %v, want 500", body["max_completion_tokens"])
	}
}

func TestPrepareBodyKeepsMaxTokensForOtherProviders(t *testing.T) {
	m := models.LlmModel{Provider: "deepseek", ModelID: "deepseek-v4-flash"}
	out, err := PrepareBody(m, []byte(`{"model":"auto","max_tokens":500,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	_ = json.Unmarshal(out, &body)
	if v, _ := body["max_tokens"].(float64); v != 500 {
		t.Fatalf("max_tokens = %v, want 500 untouched", body["max_tokens"])
	}
}

func TestPrepareBodyKeepsImageURLBlocks(t *testing.T) {
	m := models.LlmModel{Provider: "minimax", ModelID: "MiniMax-M3"}
	raw := `{"model":"auto","messages":[{"role":"user","content":[
	  {"type":"text","text":"describe"},
	  {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}`
	out, err := PrepareBody(m, []byte(raw))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"image_url"`) {
		t.Fatal("image_url block must survive PrepareBody for the vision provider")
	}
}

// --- /v1/responses adapter (2026-09-07) ---

func TestTranslateChatToResponses(t *testing.T) {
	body := map[string]any{
		"model":      "gpt-6-astra",
		"max_tokens": float64(500),
		"tools": []any{map[string]any{"type": "function", "function": map[string]any{
			"name": "act", "description": "click", "parameters": map[string]any{"type": "object"}}}},
		"messages": []any{
			map[string]any{"role": "user", "content": "Click Continue"},
			map[string]any{"role": "assistant", "content": "", "tool_calls": []any{map[string]any{
				"id": "call_1", "type": "function", "function": map[string]any{
					"name": "act", "arguments": `{"role":"button"}`}}}},
			map[string]any{"role": "tool", "tool_call_id": "call_1", "content": `{"ok":true}`},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "and this?"},
				map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,AA"}},
			}},
		},
	}
	out, err := TranslateChatToResponses(body)
	if err != nil {
		t.Fatal(err)
	}
	if out["max_output_tokens"] != float64(500) {
		t.Fatalf("max_output_tokens=%v", out["max_output_tokens"])
	}
	tools := out["tools"].([]any)
	tf := tools[0].(map[string]any)
	if tf["name"] != "act" || tf["function"] != nil {
		t.Fatalf("tools not flattened: %v", tf)
	}
	input := out["input"].([]any)
	if len(input) != 4 {
		t.Fatalf("input len=%d want 4", len(input))
	}
	if fc := input[1].(map[string]any); fc["type"] != "function_call" || fc["call_id"] != "call_1" {
		t.Fatalf("function_call item wrong: %v", fc)
	}
	if fo := input[2].(map[string]any); fo["type"] != "function_call_output" || fo["output"] != `{"ok":true}` {
		t.Fatalf("function_call_output wrong: %v", fo)
	}
	parts := input[3].(map[string]any)["content"].([]any)
	if parts[0].(map[string]any)["type"] != "input_text" || parts[1].(map[string]any)["type"] != "input_image" {
		t.Fatalf("content parts wrong: %v", parts)
	}
	if parts[1].(map[string]any)["image_url"] != "data:image/png;base64,AA" {
		t.Fatalf("image_url not unwrapped: %v", parts[1])
	}
}

func TestTranslateResponsesToChat(t *testing.T) {
	upstream := []byte(`{"id":"resp_1","status":"completed","output":[
	 {"type":"reasoning"},
	 {"type":"function_call","call_id":"c9","name":"act","arguments":"{\"a\":1}"},
	 {"type":"message","content":[{"type":"output_text","text":"done"}]}],
	 "usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}`)
	chat, err := TranslateResponsesToChat(upstream, "gpt-6-astra")
	if err != nil {
		t.Fatal(err)
	}
	var d map[string]any
	if err := json.Unmarshal(chat, &d); err != nil {
		t.Fatal(err)
	}
	ch := d["choices"].([]any)[0].(map[string]any)
	if ch["finish_reason"] != "tool_calls" {
		t.Fatalf("finish=%v", ch["finish_reason"])
	}
	msg := ch["message"].(map[string]any)
	tc := msg["tool_calls"].([]any)[0].(map[string]any)
	if tc["id"] != "c9" || tc["function"].(map[string]any)["name"] != "act" {
		t.Fatalf("tool_call wrong: %v", tc)
	}
	if msg["content"] != "done" {
		t.Fatalf("content=%v", msg["content"])
	}
	u := d["usage"].(map[string]any)
	if u["prompt_tokens"] != float64(10) || u["completion_tokens"] != float64(5) {
		t.Fatalf("usage wrong: %v", u)
	}
}

func TestChatToSSEShape(t *testing.T) {
	chat := []byte(`{"id":"x","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hola"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`)
	sse := string(chatToSSE(chat))
	if !strings.Contains(sse, `"delta":{"content":"hola"`) && !strings.Contains(sse, `"content":"hola"`) {
		t.Fatalf("delta missing content: %s", sse)
	}
	if !strings.HasSuffix(strings.TrimSpace(sse), "data: [DONE]") {
		t.Fatalf("no DONE terminator")
	}
	if u := ParseUsage([]byte(sse)); u.TotalTokens != 3 {
		t.Fatalf("ParseUsage on synthetic SSE = %+v", u)
	}
}

func TestPrepareBodyInjectsReasoningContentForDeepSeek(t *testing.T) {
	m := models.LlmModel{Provider: "deepseek", ModelID: "deepseek-v4-flash"}
	raw := `{"model":"auto","messages":[
	 {"role":"user","content":"click"},
	 {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"act","arguments":"{}"}}]},
	 {"role":"tool","tool_call_id":"c1","content":"ok"}]}`
	out, err := PrepareBody(m, []byte(raw))
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	_ = json.Unmarshal(out, &body)
	msgs := body["messages"].([]any)
	as := msgs[1].(map[string]any)
	if v, has := as["reasoning_content"]; !has || v != "" {
		t.Fatalf("reasoning_content not injected: %v", as)
	}
	// Non-deepseek providers must stay untouched.
	out2, _ := PrepareBody(models.LlmModel{Provider: "minimax", ModelID: "MiniMax-M3"}, []byte(raw))
	var b2 map[string]any
	_ = json.Unmarshal(out2, &b2)
	if _, has := b2["messages"].([]any)[1].(map[string]any)["reasoning_content"]; has {
		t.Fatal("reasoning_content leaked into non-deepseek provider")
	}
}
