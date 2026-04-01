package apicompat

import (
	"encoding/json"
	"time"
)

// ChatCompletionsToResponsesResponse converts a Chat Completions response to a
// Responses API response. This enables Responses API clients to receive
// properly formatted responses from Chat Completions upstreams.
func ChatCompletionsToResponsesResponse(chat *ChatCompletionsResponse) *ResponsesResponse {
	out := &ResponsesResponse{
		ID:      chat.ID,
		Object:  "response",
		Model:   chat.Model,
		Status:  "completed",
	}

	if len(chat.Choices) > 0 {
		choice := chat.Choices[0]
		output := ResponsesOutput{
			Type:    "message",
			ID:      chat.ID,
			Role:    "assistant",
			Content: convertChatContentToResponses(choice.Message),
			Status:  "completed",
		}
		out.Output = []ResponsesOutput{output}

		// Handle finish reason
		if choice.FinishReason == "length" {
			out.Status = "incomplete"
			out.IncompleteDetails = &ResponsesIncompleteDetails{
				Reason: "max_output_tokens",
			}
		}

		// Handle tool calls
		if len(choice.Message.ToolCalls) > 0 {
			for _, tc := range choice.Message.ToolCalls {
				out.Output = append(out.Output, ResponsesOutput{
					Type:      "function_call",
					ID:        tc.ID,
					CallID:    tc.ID,
					Name:      tc.Function.Name,
					Arguments: tc.Function.Arguments,
				})
			}
		}

		// Handle reasoning content
		if choice.Message.ReasoningContent != "" {
			out.Output = append(out.Output, ResponsesOutput{
				Type: "reasoning",
				Summary: []ResponsesSummary{{
					Type: "summary_text",
					Text: choice.Message.ReasoningContent,
				}},
			})
		}
	}

	if chat.Usage != nil {
		out.Usage = &ResponsesUsage{
			InputTokens:  chat.Usage.PromptTokens,
			OutputTokens: chat.Usage.CompletionTokens,
		}
		if chat.Usage.PromptTokensDetails != nil {
			out.Usage.InputTokensDetails = &ResponsesInputTokensDetails{
				CachedTokens: chat.Usage.PromptTokensDetails.CachedTokens,
			}
		}
	}

	return out
}

// convertChatContentToResponses converts Chat Completions message content to
// Responses API content parts.
func convertChatContentToResponses(msg ChatMessage) []ResponsesContentPart {
	var parts []ResponsesContentPart

	if len(msg.Content) > 0 {
		var s string
		if err := json.Unmarshal(msg.Content, &s); err == nil {
			parts = append(parts, ResponsesContentPart{
				Type: "output_text",
				Text: s,
			})
		} else {
			var chatParts []ChatContentPart
			if err := json.Unmarshal(msg.Content, &chatParts); err == nil {
				for _, p := range chatParts {
					if p.Type == "text" && p.Text != "" {
						parts = append(parts, ResponsesContentPart{
							Type: "output_text",
							Text: p.Text,
						})
					}
				}
			}
		}
	}

	if len(parts) == 0 {
		return nil
	}
	return parts
}

// ChatCompletionsChunkToResponsesEvents converts a Chat Completions streaming chunk
// to Responses API streaming events. Returns nil for chunks that don't map to
// Responses events (e.g., finish chunks are handled differently).
func ChatCompletionsChunkToResponsesEvents(chunk *ChatCompletionsChunk, state *ChatToResponsesStreamState) []*ResponsesStreamEvent {
	if state.ID == "" && chunk.ID != "" {
		state.ID = chunk.ID
	}
	if state.Model == "" && chunk.Model != "" {
		state.Model = chunk.Model
	}
	if state.Created == 0 && chunk.Created != 0 {
		state.Created = chunk.Created
	}
	if state.MessageID == "" {
		state.MessageID = "msg_" + state.ID
	}

	var events []*ResponsesStreamEvent

	if len(chunk.Choices) > 0 {
		delta := chunk.Choices[0].Delta

		// Send response.created on first content
		if !state.CreatedEvent && (delta.Content != nil || delta.ReasoningContent != nil || len(delta.ToolCalls) > 0) {
			state.SequenceNumber++
			events = append(events, &ResponsesStreamEvent{
				Type: "response.created",
				Response: &ResponsesResponse{
					ID:      state.ID,
					Object:  "response",
					Model:   state.Model,
					Status:  "in_progress",
				},
				SequenceNumber: state.SequenceNumber,
			})
			state.CreatedEvent = true

			// Send response.in_progress
			state.SequenceNumber++
			events = append(events, &ResponsesStreamEvent{
				Type: "response.in_progress",
				Response: &ResponsesResponse{
					ID:      state.ID,
					Object:  "response",
					Model:   state.Model,
					Status:  "in_progress",
				},
				SequenceNumber: state.SequenceNumber,
			})
		}

		// Handle role delta - send response.output_item.added
		if delta.Role != "" && !state.RoleSent {
			state.SequenceNumber++
			events = append(events, &ResponsesStreamEvent{
				Type:        "response.output_item.added",
				OutputIndex: state.OutputIndex,
				Item: &ResponsesOutput{
					Type:   "message",
					ID:     state.MessageID,
					Role:   "assistant",
					Status: "in_progress",
				},
				SequenceNumber: state.SequenceNumber,
			})

			// Send response.content_part.added for text content
			state.SequenceNumber++
			events = append(events, &ResponsesStreamEvent{
				Type:         "response.content_part.added",
				OutputIndex:  state.OutputIndex,
				ContentIndex: state.ContentIndex,
				ItemID:       state.MessageID,
				Part: &ResponsesContentPart{
					Type: "output_text",
					Text: "",
				},
				SequenceNumber: state.SequenceNumber,
			})

			state.RoleSent = true
		}

		// Handle text content delta
		if delta.Content != nil && *delta.Content != "" {
			state.SequenceNumber++
			events = append(events, &ResponsesStreamEvent{
				Type:           "response.output_text.delta",
				OutputIndex:    state.OutputIndex,
				ContentIndex:   state.ContentIndex,
				Delta:          *delta.Content,
				ItemID:         state.MessageID,
				SequenceNumber: state.SequenceNumber,
			})
			state.AccumulatedText += *delta.Content
			state.TextSent = true
		}

		// Handle reasoning delta - convert to regular content for client compatibility
		if delta.ReasoningContent != nil && *delta.ReasoningContent != "" {
			state.SequenceNumber++
			events = append(events, &ResponsesStreamEvent{
				Type:           "response.output_text.delta",
				OutputIndex:    state.OutputIndex,
				ContentIndex:   state.ContentIndex,
				Delta:          *delta.ReasoningContent,
				ItemID:         state.MessageID,
				SequenceNumber: state.SequenceNumber,
			})
			state.AccumulatedText += *delta.ReasoningContent
			state.TextSent = true
		}

		// Handle tool calls
		for _, tc := range delta.ToolCalls {
			tcIndex := 0
			if tc.Index != nil {
				tcIndex = *tc.Index
			}

			if tc.Function.Name != "" {
				callID := tc.ID
				if callID == "" {
					callID = "call_" + state.ID
				}
				state.SequenceNumber++
				events = append(events, &ResponsesStreamEvent{
					Type:        "response.output_item.added",
					OutputIndex: state.OutputIndex,
					Item: &ResponsesOutput{
						Type:   "function_call",
						ID:     callID,
						CallID: callID,
						Name:   tc.Function.Name,
					},
					SequenceNumber: state.SequenceNumber,
				})
				if tc.Index != nil {
					state.ToolCallIndices[tc.Index] = state.OutputIndex
				}
				state.ToolCallIDs[tcIndex] = callID
				state.ToolCallNames[tcIndex] = tc.Function.Name
				state.ToolCallArguments[tcIndex] = ""
				state.FunctionCallOutputIndex = state.OutputIndex
				state.OutputIndex++
			}
			if tc.Function.Arguments != "" {
				outputIdx := state.FunctionCallOutputIndex
				if tc.Index != nil {
					if idx, ok := state.ToolCallIndices[tc.Index]; ok {
						outputIdx = idx
					}
				}
				state.SequenceNumber++
				events = append(events, &ResponsesStreamEvent{
					Type:           "response.function_call_arguments.delta",
					OutputIndex:    outputIdx,
					Delta:          tc.Function.Arguments,
					SequenceNumber: state.SequenceNumber,
				})
				state.ToolCallArguments[tcIndex] += tc.Function.Arguments
			}
		}

		// Handle finish
		if chunk.Choices[0].FinishReason != nil {
			finishReason := *chunk.Choices[0].FinishReason

			// Send function_call_arguments.done and output_item.done for any pending tool calls
			if finishReason == "tool_calls" || len(state.ToolCallIDs) > 0 {
				for tcIndex, callID := range state.ToolCallIDs {
					args := state.ToolCallArguments[tcIndex]
					name := state.ToolCallNames[tcIndex]
					outputIdx := tcIndex
					for k, v := range state.ToolCallIndices {
						if *k == tcIndex {
							outputIdx = v
							break
						}
					}

					// Send function_call_arguments.done
					state.SequenceNumber++
					events = append(events, &ResponsesStreamEvent{
						Type:           "response.function_call_arguments.done",
						OutputIndex:    outputIdx,
						CallID:         callID,
						Name:           name,
						Arguments:      args,
						SequenceNumber: state.SequenceNumber,
					})

					// Send output_item.done for function_call
					state.SequenceNumber++
					events = append(events, &ResponsesStreamEvent{
						Type:        "response.output_item.done",
						OutputIndex: outputIdx,
						Item: &ResponsesOutput{
							Type:      "function_call",
							ID:        callID,
							CallID:    callID,
							Name:      name,
							Arguments: args,
							Status:    "completed",
						},
						SequenceNumber: state.SequenceNumber,
					})
				}
			}

			// Send response.output_text.done if we sent text
			if state.TextSent {
				state.SequenceNumber++
				events = append(events, &ResponsesStreamEvent{
					Type:           "response.output_text.done",
					OutputIndex:    state.OutputIndex,
					ContentIndex:   state.ContentIndex,
					ItemID:         state.MessageID,
					Text:           state.AccumulatedText,
					SequenceNumber: state.SequenceNumber,
				})

				// Send response.content_part.done
				state.SequenceNumber++
				events = append(events, &ResponsesStreamEvent{
					Type:         "response.content_part.done",
					OutputIndex:  state.OutputIndex,
					ContentIndex: state.ContentIndex,
					ItemID:       state.MessageID,
					Part: &ResponsesContentPart{
						Type: "output_text",
						Text: state.AccumulatedText,
					},
					SequenceNumber: state.SequenceNumber,
				})

				// Send response.output_item.done
				state.SequenceNumber++
				events = append(events, &ResponsesStreamEvent{
					Type:        "response.output_item.done",
					OutputIndex: state.OutputIndex,
					Item: &ResponsesOutput{
						Type:   "message",
						ID:     state.MessageID,
						Role:   "assistant",
						Status: "completed",
						Content: []ResponsesContentPart{
							{
								Type: "output_text",
								Text: state.AccumulatedText,
							},
						},
					},
					SequenceNumber: state.SequenceNumber,
				})
			}

			state.FinishReason = finishReason
			state.Finished = true
		}
	}

	// Send response.completed when we have usage OR when finished without usage
	if chunk.Usage != nil {
		state.SequenceNumber++
		status := "completed"
		if state.FinishReason == "length" {
			status = "incomplete"
		}
		events = append(events, &ResponsesStreamEvent{
			Type: "response.completed",
			Response: &ResponsesResponse{
				ID:     state.ID,
				Object: "response",
				Model:  state.Model,
				Status: status,
				Usage: &ResponsesUsage{
					InputTokens:  chunk.Usage.PromptTokens,
					OutputTokens: chunk.Usage.CompletionTokens,
				},
			},
			SequenceNumber: state.SequenceNumber,
		})
		state.CompletedSent = true
	} else if state.Finished && !state.CompletedSent {
		// No usage data, send response.completed without usage
		state.SequenceNumber++
		status := "completed"
		if state.FinishReason == "length" {
			status = "incomplete"
		}
		events = append(events, &ResponsesStreamEvent{
			Type: "response.completed",
			Response: &ResponsesResponse{
				ID:     state.ID,
				Object: "response",
				Model:  state.Model,
				Status: status,
			},
			SequenceNumber: state.SequenceNumber,
		})
		state.CompletedSent = true
	}

	return events
}

// ChatToResponsesStreamState tracks state for converting Chat Completions
// stream chunks to Responses API events.
type ChatToResponsesStreamState struct {
	ID                      string
	Model                   string
	Created                 int64
	CreatedEvent            bool
	RoleSent                bool
	OutputIndex             int
	ContentIndex            int
	ReasoningStarted        bool
	ReasoningOutputIndex    int
	ToolCallIndices         map[*int]int    // tool_call index → output_index
	ToolCallIDs             map[int]string  // tool_call index → call_id
	ToolCallNames           map[int]string  // tool_call index → function name
	ToolCallArguments       map[int]string  // tool_call index → accumulated arguments
	SequenceNumber          int
	MessageID               string
	TextSent                bool
	AccumulatedText         string // Accumulated text for response.output_text.done
	Finished                bool   // Whether finish_reason was received
	FinishReason            string // The finish_reason value
	CompletedSent           bool   // Whether response.completed has been sent
	FunctionCallOutputIndex int    // Output index for the most recent function_call
}

// NewChatToResponsesStreamState creates a new stream state.
func NewChatToResponsesStreamState() *ChatToResponsesStreamState {
	return &ChatToResponsesStreamState{
		Created:           time.Now().Unix(),
		ToolCallIndices:   make(map[*int]int),
		ToolCallIDs:       make(map[int]string),
		ToolCallNames:     make(map[int]string),
		ToolCallArguments: make(map[int]string),
	}
}
