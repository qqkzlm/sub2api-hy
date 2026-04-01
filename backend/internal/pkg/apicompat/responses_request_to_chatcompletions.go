package apicompat

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ResponsesRequestToChatCompletions converts a Responses API request to a
// Chat Completions API request. This enables Responses API clients to
// communicate with Chat Completions-only upstreams.
func ResponsesRequestToChatCompletions(req *ResponsesRequest) (*ChatCompletionsRequest, error) {
	messages, err := parseResponsesInputToMessages(req.Input)
	if err != nil {
		return nil, fmt.Errorf("parse input: %w", err)
	}

	out := &ChatCompletionsRequest{
		Model:    req.Model,
		Messages: messages,
		Stream:   req.Stream,
	}

	// max_output_tokens → max_tokens
	if req.MaxOutputTokens != nil {
		out.MaxTokens = req.MaxOutputTokens
	}

	// temperature, top_p
	if req.Temperature != nil {
		out.Temperature = req.Temperature
	}
	if req.TopP != nil {
		out.TopP = req.TopP
	}

	// reasoning.effort → reasoning_effort
	if req.Reasoning != nil && req.Reasoning.Effort != "" {
		out.ReasoningEffort = req.Reasoning.Effort
	}

	// tools
	if len(req.Tools) > 0 {
		out.Tools = convertResponsesToolsToChat(req.Tools)
	}

	// tool_choice - pass through as-is (compatible format)
	if len(req.ToolChoice) > 0 {
		out.ToolChoice = req.ToolChoice
	}

	// service_tier
	if req.ServiceTier != "" {
		out.ServiceTier = req.ServiceTier
	}

	return out, nil
}

// parseResponsesInputToMessages parses the Responses input field into ChatMessages.
func parseResponsesInputToMessages(input json.RawMessage) ([]ChatMessage, error) {
	if len(input) == 0 {
		return nil, nil
	}

	// Try string first (shorthand for single user message)
	var s string
	if err := json.Unmarshal(input, &s); err == nil {
		content, _ := json.Marshal(s)
		return []ChatMessage{{Role: "user", Content: content}}, nil
	}

	// Try array of input items
	var items []ResponsesInputItem
	if err := json.Unmarshal(input, &items); err != nil {
		return nil, fmt.Errorf("input must be string or array: %w", err)
	}

	return responsesInputItemsToMessages(items)
}

// responsesInputItemsToMessages converts Responses input items to ChatMessages.
func responsesInputItemsToMessages(items []ResponsesInputItem) ([]ChatMessage, error) {
	var messages []ChatMessage

	for _, item := range items {
		msg, err := responsesInputItemToMessage(item)
		if err != nil {
			return nil, err
		}
		if msg != nil {
			messages = append(messages, *msg)
		}
	}

	return messages, nil
}

// responsesInputItemToMessage converts a single ResponsesInputItem to a ChatMessage.
func responsesInputItemToMessage(item ResponsesInputItem) (*ChatMessage, error) {
	switch {
	case item.Type == "function_call":
		// function_call item → assistant message with tool_calls
		return &ChatMessage{
			Role: "assistant",
			ToolCalls: []ChatToolCall{{
				ID:   item.CallID,
				Type: "function",
				Function: ChatFunctionCall{
					Name:      item.Name,
					Arguments: item.Arguments,
				},
			}},
		}, nil

	case item.Type == "function_call_output":
		// function_call_output → tool role message
		// Output can be string, array, or object - convert to appropriate format
		content := convertFunctionCallOutputToContent(item.Output)
		return &ChatMessage{
			Role:       "tool",
			Content:    content,
			ToolCallID: item.CallID,
		}, nil

	case item.Role != "":
		// Role-based message (system, user, assistant)
		content, err := convertResponsesContentToChat(item.Content)
		if err != nil {
			return nil, err
		}
		return &ChatMessage{
			Role:    item.Role,
			Content: content,
		}, nil

	default:
		return nil, nil
	}
}

// convertResponsesContentToChat converts Responses content to Chat content.
func convertResponsesContentToChat(content json.RawMessage) (json.RawMessage, error) {
	if len(content) == 0 {
		return json.Marshal("")
	}

	// Try string
	var s string
	if err := json.Unmarshal(content, &s); err == nil {
		return json.Marshal(s)
	}

	// Try array of ResponsesContentPart
	var parts []ResponsesContentPart
	if err := json.Unmarshal(content, &parts); err != nil {
		return nil, fmt.Errorf("content must be string or array: %w", err)
	}

	chatParts := make([]ChatContentPart, 0, len(parts))
	for _, p := range parts {
		switch p.Type {
		case "input_text", "output_text":
			chatParts = append(chatParts, ChatContentPart{
				Type: "text",
				Text: p.Text,
			})
		case "input_image":
			chatParts = append(chatParts, ChatContentPart{
				Type: "image_url",
				ImageURL: &ChatImageURL{
					URL: p.ImageURL,
				},
			})
		}
	}

	return json.Marshal(chatParts)
}

// convertFunctionCallOutputToContent converts function_call_output.output to
// Chat Completions tool message content format.
// Output can be: string, array of strings, or object.
// Chat Completions expects: string or array of content parts.
func convertFunctionCallOutputToContent(output json.RawMessage) json.RawMessage {
	if len(output) == 0 {
		return json.RawMessage(`""`)
	}

	// Try string
	var s string
	if json.Unmarshal(output, &s) == nil {
		return output
	}

	// Try array of strings
	var strArr []string
	if json.Unmarshal(output, &strArr) == nil {
		// Convert to single string joined by newline
		var sb strings.Builder
		for i, s := range strArr {
			if i > 0 {
				sb.WriteString("\n")
			}
			sb.WriteString(s)
		}
		return json.RawMessage(fmt.Sprintf("%q", sb.String()))
	}

	// Try array of objects
	var objArr []map[string]interface{}
	if json.Unmarshal(output, &objArr) == nil {
		// Convert to text content parts
		parts := make([]ChatContentPart, 0, len(objArr))
		for _, obj := range objArr {
			if text, ok := obj["text"].(string); ok {
				parts = append(parts, ChatContentPart{
					Type: "text",
					Text: text,
				})
			}
		}
		if len(parts) > 0 {
			b, _ := json.Marshal(parts)
			return b
		}
	}

	// Fallback: return as-is (object)
	return output
}

// convertResponsesToolsToChat converts Responses tools to Chat tools.
func convertResponsesToolsToChat(tools []ResponsesTool) []ChatTool {
	out := make([]ChatTool, 0, len(tools))
	for _, t := range tools {
		if t.Type != "function" {
			continue
		}
		out = append(out, ChatTool{
			Type: "function",
			Function: &ChatFunction{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
				Strict:      t.Strict,
			},
		})
	}
	return out
}
