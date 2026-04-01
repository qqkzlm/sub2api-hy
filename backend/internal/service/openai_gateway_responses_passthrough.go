package service

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/pkg/apicompat"
	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/Wei-Shaw/sub2api/internal/util/responseheaders"
	"github.com/gin-gonic/gin"
	"go.uber.org/zap"
)

// forwardOpenAIResponsesAsChatCompletions handles Responses API requests by
// converting them to Chat Completions format and forwarding to a Chat Completions
// upstream. Used when account.base_url ends with /chat/completions.
func (s *OpenAIGatewayService) forwardOpenAIResponsesAsChatCompletions(
	ctx context.Context,
	c *gin.Context,
	account *Account,
	body []byte,
	promptCacheKey string,
	defaultMappedModel string,
	startTime time.Time,
) (*OpenAIForwardResult, error) {
	var responsesReq apicompat.ResponsesRequest
	if err := json.Unmarshal(body, &responsesReq); err != nil {
		return nil, fmt.Errorf("parse responses request: %w", err)
	}

	originalModel := responsesReq.Model
	clientStream := responsesReq.Stream

	mappedModel := resolveOpenAIForwardModel(account, originalModel, defaultMappedModel)

	logFields := []zap.Field{
		zap.Int64("account_id", account.ID),
		zap.String("original_model", originalModel),
		zap.String("mapped_model", mappedModel),
		zap.Bool("stream", clientStream),
		zap.String("upstream_endpoint", "responses_to_chat_completions_passthrough"),
	}
	logger.L().Debug("openai responses_to_chat_completions: forwarding request", logFields...)

	// Chat Completions upstreams don't support previous_response_id (conversation history).
	// Return error if previous_response_id is provided - the caller needs to include full message history.
	if responsesReq.PreviousResponseID != "" {
		return nil, fmt.Errorf("previous_response_id is not supported for Chat Completions upstreams; include full conversation in input instead")
	}

	SetOpsUpstreamEndpointOverride(c, "/v1/chat/completions")

	chatReq, err := apicompat.ResponsesRequestToChatCompletions(&responsesReq)
	if err != nil {
		return nil, fmt.Errorf("convert responses to chat completions: %w", err)
	}
	chatReq.Model = mappedModel

	reqBody, err := json.Marshal(chatReq)
	if err != nil {
		return nil, fmt.Errorf("marshal chat completions request: %w", err)
	}

	token, _, err := s.GetAccessToken(ctx, account)
	if err != nil {
		return nil, fmt.Errorf("get access token: %w", err)
	}

	baseURL := account.GetOpenAIBaseURL()
	targetURL := strings.TrimRight(baseURL, "/")
	if !strings.HasSuffix(targetURL, "/chat/completions") {
		targetURL = strings.TrimSuffix(targetURL, "/v1") + "/v1/chat/completions"
	}

	req, err := http.NewRequestWithContext(c.Request.Context(), http.MethodPost, targetURL, bytes.NewReader(reqBody))
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+token)
	if clientStream {
		req.Header.Set("Accept", "text/event-stream")
	}

	proxyURL := ""
	if account.ProxyID != nil && account.Proxy != nil {
		proxyURL = account.Proxy.URL()
	}

	resp, err := s.httpUpstream.Do(req, proxyURL, account.ID, account.Concurrency)
	if err != nil {
		return nil, fmt.Errorf("upstream request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		respBody, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		var errResp struct {
			Error *struct {
				Message string `json:"message"`
				Type    string `json:"type"`
				Code    string `json:"code"`
			} `json:"error"`
		}
		var responsesErr struct {
			ID     string `json:"id"`
			Object string `json:"object"`
			Error  *struct {
				Type    string `json:"type"`
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(respBody, &errResp) == nil && errResp.Error != nil {
			responsesErr.ID = "error_" + originalModel
			responsesErr.Object = "response"
			responsesErr.Error = &struct {
				Type    string `json:"type"`
				Code    string `json:"code"`
				Message string `json:"message"`
			}{
				Type:    errResp.Error.Type,
				Code:    errResp.Error.Code,
				Message: errResp.Error.Message,
			}
			errBody, _ := json.Marshal(responsesErr)
			c.Data(resp.StatusCode, "application/json", errBody)
			return nil, fmt.Errorf("upstream error: %d %s", resp.StatusCode, string(respBody))
		}
		c.Data(resp.StatusCode, "application/json", respBody)
		return nil, fmt.Errorf("upstream error: %d %s", resp.StatusCode, string(respBody))
	}

	reasoningEffort := ExtractResponsesReasoningEffortFromBody(body)

	if !clientStream {
		result, err := s.handleResponsesPassthroughNonStream(c, resp, originalModel, mappedModel, startTime)
		if err != nil {
			return nil, err
		}
		result.ReasoningEffort = reasoningEffort
		return result, nil
	}
	result, err := s.handleResponsesPassthroughStream(c, resp, originalModel, mappedModel, startTime)
	if err != nil {
		return nil, err
	}
	result.ReasoningEffort = reasoningEffort
	return result, nil
}

func (s *OpenAIGatewayService) handleResponsesPassthroughNonStream(
	c *gin.Context,
	resp *http.Response,
	originalModel, mappedModel string,
	startTime time.Time,
) (*OpenAIForwardResult, error) {
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 10<<20))
	if err != nil {
		return nil, fmt.Errorf("read upstream response: %w", err)
	}

	var chatResp apicompat.ChatCompletionsResponse
	if err := json.Unmarshal(respBody, &chatResp); err != nil {
		return nil, fmt.Errorf("parse chat completions response: %w", err)
	}

	for i := range chatResp.Choices {
		chatResp.Choices[i].Message.ReasoningContent = ""
	}

	responsesResp := apicompat.ChatCompletionsToResponsesResponse(&chatResp)
	responsesResp.Model = originalModel

	if s.responseHeaderFilter != nil {
		responseheaders.WriteFilteredHeaders(c.Writer.Header(), resp.Header, s.responseHeaderFilter)
	}
	c.JSON(http.StatusOK, responsesResp)

	usage := OpenAIUsage{}
	if chatResp.Usage != nil {
		usage.InputTokens = chatResp.Usage.PromptTokens
		usage.OutputTokens = chatResp.Usage.CompletionTokens
	}

	return &OpenAIForwardResult{
		RequestID:     "",
		Usage:         usage,
		Model:         originalModel,
		BillingModel:  originalModel,
		UpstreamModel: chatResp.Model,
		Stream:        false,
		Duration:      time.Since(startTime),
	}, nil
}

func (s *OpenAIGatewayService) handleResponsesPassthroughStream(
	c *gin.Context,
	resp *http.Response,
	originalModel, mappedModel string,
	startTime time.Time,
) (*OpenAIForwardResult, error) {
	if s.responseHeaderFilter != nil {
		responseheaders.WriteFilteredHeaders(c.Writer.Header(), resp.Header, s.responseHeaderFilter)
	}
	c.Writer.Header().Set("Content-Type", "text/event-stream")
	c.Writer.Header().Set("Cache-Control", "no-cache")
	c.Writer.Header().Set("Connection", "keep-alive")
	c.Writer.Header().Set("X-Accel-Buffering", "no")
	c.Writer.WriteHeader(http.StatusOK)

	var usage OpenAIUsage
	var firstTokenMs *int
	firstChunk := true
	var upstreamModel string
	state := apicompat.NewChatToResponsesStreamState()
	state.Model = originalModel

	scanner := bufio.NewScanner(resp.Body)
	maxLineSize := defaultMaxLineSize
	if s.cfg != nil && s.cfg.Gateway.MaxLineSize > 0 {
		maxLineSize = s.cfg.Gateway.MaxLineSize
	}
	scanner.Buffer(make([]byte, 0, 64*1024), maxLineSize)

	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		if line == "data: [DONE]" {
			break
		}
		if firstChunk {
			firstChunk = false
			ms := int(time.Since(startTime).Milliseconds())
			firstTokenMs = &ms
		}

		var chunk apicompat.ChatCompletionsChunk
		if err := json.Unmarshal([]byte(line[6:]), &chunk); err != nil {
			continue
		}

		if chunk.Model != "" && upstreamModel == "" {
			upstreamModel = chunk.Model
		}
		if chunk.Usage != nil {
			usage.InputTokens = chunk.Usage.PromptTokens
			usage.OutputTokens = chunk.Usage.CompletionTokens
		}

		for i := range chunk.Choices {
			if chunk.Choices[i].Delta.ReasoningContent != nil && *chunk.Choices[i].Delta.ReasoningContent != "" {
				chunk.Choices[i].Delta.Content = chunk.Choices[i].Delta.ReasoningContent
			}
			chunk.Choices[i].Delta.ReasoningContent = nil
		}

		events := apicompat.ChatCompletionsChunkToResponsesEvents(&chunk, state)
		for _, evt := range events {
			evtData, err := json.Marshal(evt)
			if err != nil {
				continue
			}
			fmt.Fprintf(c.Writer, "event: %s\ndata: %s\n\n", evt.Type, evtData)
		}
		c.Writer.Flush()
	}

	fmt.Fprintf(c.Writer, "event: response.done\ndata: {}\n\n")
	c.Writer.Flush()

	if upstreamModel == "" {
		upstreamModel = mappedModel
	}
	return &OpenAIForwardResult{
		RequestID:     "",
		Usage:         usage,
		Model:         originalModel,
		BillingModel:  originalModel,
		UpstreamModel: upstreamModel,
		Stream:        true,
		Duration:      time.Since(startTime),
		FirstTokenMs:  firstTokenMs,
	}, nil
}
