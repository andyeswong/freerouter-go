// OpenAI /v1/responses adapter. Measured 2026-09-07: gpt-6-astra REFUSES
// function tools on /v1/chat/completions (400 either way — the error suggests
// reasoning_effort:'none' and then rejects that value too), but serves them
// perfectly on /v1/responses, including tools+vision in one request. Models
// with provider "openai-responses" are proxied through this translator: the
// caller keeps speaking chat/completions and never knows.
package providers

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"github.com/andyeswong/freerouter-go/internal/models"
)

// ProviderOpenAIResponses marks a model served via the /v1/responses endpoint.
const ProviderOpenAIResponses = "openai-responses"

// proxyViaResponses is Proxy for openai-responses models: prepare the chat
// body as usual, translate it to a /v1/responses request, call upstream, and
// hand back a synthetic *http.Response whose body is chat/completions-shaped —
// so the chat handler, the health scan and usage billing all work unchanged.
func proxyViaResponses(m models.LlmModel, rawBody []byte) (*http.Response, error) {
	prepared, err := PrepareBody(m, rawBody)
	if err != nil {
		return nil, err
	}
	var body map[string]any
	if err := json.Unmarshal(prepared, &body); err != nil {
		return nil, err
	}

	wantStream, _ := body["stream"].(bool)

	reqBody, err := TranslateChatToResponses(body)
	if err != nil {
		return nil, err
	}
	out, err := json.Marshal(reqBody)
	if err != nil {
		return nil, err
	}

	url := strings.TrimRight(m.APIBaseURL, "/") + "/responses"
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(out))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if key := KeyResolver(m.APIKeyRef); key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	upstream, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= 400 {
		// Relay the upstream error untouched; it is already JSON.
		return syntheticResponse(resp.StatusCode, "application/json", upstream), nil
	}

	chatBody, err := TranslateResponsesToChat(upstream, m.ModelID)
	if err != nil {
		return nil, err
	}

	if wantStream {
		// The caller asked for SSE. /v1/responses streams a different event
		// grammar, so serve a synthetic single-chunk chat stream instead: the
		// full message as one delta, usage in the final chunk (ParseUsage reads
		// it), then [DONE]. Latency profile differs from true streaming but the
		// wire format is exactly what a chat client expects.
		return syntheticResponse(200, "text/event-stream", chatToSSE(chatBody)), nil
	}
	return syntheticResponse(200, "application/json", chatBody), nil
}

func syntheticResponse(status int, contentType string, body []byte) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{contentType}},
		Body:       io.NopCloser(bytes.NewReader(body)),
	}
}

// TranslateChatToResponses maps a chat/completions request body to the
// /v1/responses shape. Exported for tests.
func TranslateChatToResponses(body map[string]any) (map[string]any, error) {
	out := map[string]any{}
	if v, ok := body["model"]; ok {
		out["model"] = v
	}
	// Output budget: chat callers send max_tokens (or the openai-provider
	// translation max_completion_tokens); responses wants max_output_tokens.
	for _, k := range []string{"max_output_tokens", "max_completion_tokens", "max_tokens"} {
		if v, ok := body[k]; ok {
			out["max_output_tokens"] = v
			break
		}
	}
	if v, ok := body["temperature"]; ok {
		out["temperature"] = v
	}

	// Tools: chat wraps {type:function, function:{name,...}}; responses is flat.
	if tools, ok := body["tools"].([]any); ok && len(tools) > 0 {
		flat := make([]any, 0, len(tools))
		for _, t := range tools {
			tm, _ := t.(map[string]any)
			if tm == nil {
				continue
			}
			if fn, ok := tm["function"].(map[string]any); ok {
				item := map[string]any{"type": "function"}
				for _, k := range []string{"name", "description", "parameters", "strict"} {
					if v, ok := fn[k]; ok {
						item[k] = v
					}
				}
				flat = append(flat, item)
			} else {
				flat = append(flat, tm) // already flat or a hosted tool
			}
		}
		out["tools"] = flat
	}
	if v, ok := body["tool_choice"]; ok {
		out["tool_choice"] = v
	}

	msgs, _ := body["messages"].([]any)
	input := make([]any, 0, len(msgs))
	for _, mi := range msgs {
		msg, _ := mi.(map[string]any)
		if msg == nil {
			continue
		}
		role, _ := msg["role"].(string)

		// Assistant tool calls become top-level function_call items.
		if tcs, ok := msg["tool_calls"].([]any); ok && len(tcs) > 0 {
			for _, tci := range tcs {
				tc, _ := tci.(map[string]any)
				if tc == nil {
					continue
				}
				fn, _ := tc["function"].(map[string]any)
				if fn == nil {
					continue
				}
				input = append(input, map[string]any{
					"type":      "function_call",
					"call_id":   tc["id"],
					"name":      fn["name"],
					"arguments": fn["arguments"],
				})
			}
			// Any content alongside tool_calls is usually empty; skip the message.
			if s, _ := msg["content"].(string); strings.TrimSpace(s) == "" {
				continue
			}
		}

		// Tool results become function_call_output items.
		if role == "tool" {
			outStr := ""
			switch c := msg["content"].(type) {
			case string:
				outStr = c
			default:
				b, _ := json.Marshal(c)
				outStr = string(b)
			}
			input = append(input, map[string]any{
				"type":    "function_call_output",
				"call_id": msg["tool_call_id"],
				"output":  outStr,
			})
			continue
		}

		// Regular message: string content passes through; content parts map
		// text->input_text and image_url->input_image.
		switch c := msg["content"].(type) {
		case string:
			input = append(input, map[string]any{"role": role, "content": c})
		case []any:
			parts := make([]any, 0, len(c))
			for _, pi := range c {
				p, _ := pi.(map[string]any)
				if p == nil {
					continue
				}
				switch p["type"] {
				case "text":
					parts = append(parts, map[string]any{"type": "input_text", "text": p["text"]})
				case "image_url":
					urlStr := ""
					switch iu := p["image_url"].(type) {
					case string:
						urlStr = iu
					case map[string]any:
						urlStr, _ = iu["url"].(string)
					}
					parts = append(parts, map[string]any{"type": "input_image", "image_url": urlStr})
				}
			}
			if len(parts) > 0 {
				input = append(input, map[string]any{"role": role, "content": parts})
			}
		}
	}
	out["input"] = input
	return out, nil
}

// TranslateResponsesToChat maps a /v1/responses result to chat/completions
// JSON. Exported for tests.
func TranslateResponsesToChat(upstream []byte, modelID string) ([]byte, error) {
	var r struct {
		ID     string `json:"id"`
		Status string `json:"status"`
		Output []struct {
			Type    string `json:"type"`
			CallID  string `json:"call_id"`
			Name    string `json:"name"`
			Args    string `json:"arguments"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
		Usage struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(upstream, &r); err != nil {
		return nil, err
	}

	var text strings.Builder
	toolCalls := make([]map[string]any, 0, 2)
	for _, o := range r.Output {
		switch o.Type {
		case "message":
			for _, c := range o.Content {
				if c.Type == "output_text" {
					text.WriteString(c.Text)
				}
			}
		case "function_call":
			toolCalls = append(toolCalls, map[string]any{
				"id":   o.CallID,
				"type": "function",
				"function": map[string]any{
					"name":      o.Name,
					"arguments": o.Args,
				},
			})
		}
	}

	msg := map[string]any{"role": "assistant"}
	finish := "stop"
	if text.Len() > 0 {
		msg["content"] = text.String()
	} else {
		msg["content"] = nil
	}
	if len(toolCalls) > 0 {
		msg["tool_calls"] = toolCalls
		finish = "tool_calls"
	}
	if r.Status == "incomplete" {
		finish = "length"
	}

	chat := map[string]any{
		"id":      r.ID,
		"object":  "chat.completion",
		"model":   modelID,
		"choices": []any{map[string]any{"index": 0, "message": msg, "finish_reason": finish}},
		"usage": map[string]any{
			"prompt_tokens":     r.Usage.InputTokens,
			"completion_tokens": r.Usage.OutputTokens,
			"total_tokens":      r.Usage.TotalTokens,
		},
	}
	return json.Marshal(chat)
}

// chatToSSE wraps a complete chat/completions body into a minimal SSE stream:
// one delta chunk with the whole message, a final chunk carrying usage, [DONE].
func chatToSSE(chatBody []byte) []byte {
	var full map[string]any
	if json.Unmarshal(chatBody, &full) != nil {
		return chatBody
	}
	choices, _ := full["choices"].([]any)
	var delta map[string]any
	finish := "stop"
	if len(choices) > 0 {
		if ch, ok := choices[0].(map[string]any); ok {
			if fr, ok := ch["finish_reason"].(string); ok {
				finish = fr
			}
			if m, ok := ch["message"].(map[string]any); ok {
				delta = m
			}
		}
	}
	if delta == nil {
		delta = map[string]any{}
	}

	mk := func(v map[string]any) string {
		b, _ := json.Marshal(v)
		return "data: " + string(b) + "\n\n"
	}
	head := map[string]any{
		"id": full["id"], "object": "chat.completion.chunk", "model": full["model"],
		"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": nil}},
	}
	tail := map[string]any{
		"id": full["id"], "object": "chat.completion.chunk", "model": full["model"],
		"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": finish}},
		"usage":   full["usage"],
	}
	var b strings.Builder
	b.WriteString(mk(head))
	b.WriteString(mk(tail))
	b.WriteString("data: [DONE]\n\n")
	return []byte(b.String())
}


