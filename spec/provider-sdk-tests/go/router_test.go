package provider_test

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"testing"

	grad "github.com/Gradiated/grad/sdks/go"
	anthropic "github.com/anthropics/anthropic-sdk-go"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
	"google.golang.org/genai"
)

const (
	instructions = "Be concise."
	callID       = "call_search"
	arguments    = `{"limit":2,"query":"books"}`
	result       = `{"matches":2}`
	openAIModel  = "gpt-4.1-mini"
	candidate    = "openai/" + openAIModel
)

func chatRequest() openai.ChatCompletionNewParams {
	assistant := openai.AssistantMessage("I will search.")
	assistant.OfAssistant.ToolCalls = []openai.ChatCompletionMessageToolCallUnionParam{{
		OfFunction: &openai.ChatCompletionMessageFunctionToolCallParam{
			ID: callID,
			Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{
				Name: "search", Arguments: arguments,
			},
		},
	}}
	return openai.ChatCompletionNewParams{
		Model: openAIModel,
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.SystemMessage(instructions),
			openai.UserMessage([]openai.ChatCompletionContentPartUnionParam{
				openai.TextContentPart("Find"), openai.TextContentPart(" books."),
			}),
			assistant,
			openai.ToolMessage(result, callID),
			openai.UserMessage("Summarize."),
		},
	}
}

func responsesRequest() responses.ResponseNewParams {
	toolResult := responses.ResponseInputItemParamOfFunctionCallOutput(result)
	toolResult.OfFunctionCallOutput.CallID = openai.String(callID)
	return responses.ResponseNewParams{
		Model:        openAIModel,
		Instructions: openai.String(instructions),
		Input: responses.ResponseNewParamsInputUnion{
			OfInputItemList: []responses.ResponseInputItemUnionParam{
				responses.ResponseInputItemParamOfMessage(responses.ResponseInputMessageContentListParam{
					responses.ResponseInputContentParamOfInputText("Find"),
					responses.ResponseInputContentParamOfInputText(" books."),
				}, responses.EasyInputMessageRoleUser),
				responses.ResponseInputItemParamOfMessage("I will search.", responses.EasyInputMessageRoleAssistant),
				responses.ResponseInputItemParamOfFunctionCall(arguments, callID, "search"),
				toolResult,
				responses.ResponseInputItemParamOfMessage("Summarize.", responses.EasyInputMessageRoleUser),
			},
		},
	}
}

func anthropicRequest() anthropic.MessageNewParams {
	return anthropic.MessageNewParams{
		Model:     "claude-sonnet-4-6",
		MaxTokens: 32,
		System:    []anthropic.TextBlockParam{{Text: instructions}},
		Messages: []anthropic.MessageParam{
			anthropic.NewUserMessage(anthropic.NewTextBlock("Find"), anthropic.NewTextBlock(" books.")),
			anthropic.NewAssistantMessage(
				anthropic.NewTextBlock("I will search."),
				anthropic.NewToolUseBlock(callID, map[string]any{"query": "books", "limit": 2}, "search"),
			),
			anthropic.NewUserMessage(anthropic.NewToolResultBlock(callID, result, false), anthropic.NewTextBlock("Summarize.")),
		},
	}
}

func geminiRequest() ([]*genai.Content, *genai.GenerateContentConfig) {
	call := genai.NewPartFromFunctionCall("search", map[string]any{"query": "books", "limit": 2})
	call.FunctionCall.ID = callID
	response := genai.NewPartFromFunctionResponse("search", map[string]any{"matches": 2})
	response.FunctionResponse.ID = callID
	return []*genai.Content{
		genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("Find"), genai.NewPartFromText(" books.")}, genai.RoleUser),
		genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("I will search."), call}, genai.RoleModel),
		genai.NewContentFromParts([]*genai.Part{response, genai.NewPartFromText("Summarize.")}, genai.RoleUser),
	}, &genai.GenerateContentConfig{SystemInstruction: genai.NewContentFromText(instructions, genai.RoleUser)}
}

func routingFixture(t *testing.T) []any {
	t.Helper()
	data, err := os.ReadFile("../../fixtures/router_inputs.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct{ State []any }
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	return fixture.State
}

func checkSelection(t *testing.T, input any, expected []any) {
	t.Helper()
	requests := make(chan []any, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/systemone" {
			http.Error(w, "unexpected route", http.StatusNotFound)
			return
		}
		var request struct{ State []any }
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, "invalid JSON", http.StatusBadRequest)
			return
		}
		requests <- request.State
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Gradiated-Generation-Id", "decision-fixture")
		_, _ = io.WriteString(w, `{"model":"org/router/v1","answers":{"model":{"choice":"`+candidate+`","confidence":0.91,"probabilities":{"`+candidate+`":0.91}}}}`)
	}))
	defer server.Close()
	client := grad.NewClient(grad.WithBaseURL(server.URL), grad.WithAPIKey("grad_fixture"))
	router := client.Router("org/router/v1", grad.RouterOptions{Fallback: candidate})
	pick, err := router.Select(t.Context(), input, &grad.SelectOptions{
		Candidates: []string{candidate}, Strict: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if pick.Fallback || pick.Model != candidate || pick.DecisionID != "decision-fixture" {
		t.Fatalf("unexpected decision: %+v", pick)
	}
	select {
	case state := <-requests:
		if !reflect.DeepEqual(state, expected) {
			got, _ := json.Marshal(state)
			want, _ := json.Marshal(expected)
			t.Fatalf("routing state = %s\nwant %s", got, want)
		}
	default:
		t.Fatal("mock router did not receive a selection request")
	}
}

func TestNativeProviderRequests(t *testing.T) {
	chat := chatRequest()
	responseParams := responsesRequest()
	messageParams := anthropicRequest()
	contents, config := geminiRequest()
	expected := routingFixture(t)
	for _, tc := range []struct {
		name  string
		input any
	}{
		{"OpenAI Chat request", chat},
		{"OpenAI Chat messages", chat.Messages},
		{"OpenAI Responses request", responseParams},
		{"OpenAI Responses input", grad.ResponsesInput(responseParams.Input, instructions)},
		{"Anthropic request", messageParams},
		{"Anthropic messages and system", grad.AnthropicInput(messageParams.Messages, messageParams.System)},
		{"Gemini contents and config", grad.GeminiInput(contents, config)},
	} {
		t.Run(tc.name, func(t *testing.T) { checkSelection(t, tc.input, expected) })
	}
}

func TestNativeResponsesStringInput(t *testing.T) {
	request := responses.ResponseNewParams{
		Model:        openAIModel,
		Input:        responses.ResponseNewParamsInputUnion{OfString: openai.String("Find books.")},
		Instructions: openai.String(instructions),
	}
	checkSelection(t, request, []any{
		map[string]any{"role": "system", "content": instructions},
		map[string]any{"role": "user", "content": "Find books."},
	})
}

func TestExplicitFormatForNativeAnthropicMessages(t *testing.T) {
	messages := []anthropic.MessageParam{anthropic.NewUserMessage(anthropic.NewTextBlock("Find books."))}
	checkSelection(t, grad.RouterInput{Format: grad.RouterAnthropic, Request: messages}, []any{
		map[string]any{"role": "user", "content": "Find books."},
	})
}

func TestNativeGeminiToolRoundTripWithoutProviderIDs(t *testing.T) {
	contents, config := geminiRequest()
	contents[1].Parts[1].FunctionCall.ID = ""
	contents[2].Parts[0].FunctionResponse.ID = ""
	expected := routingFixture(t)
	assistant := expected[2].(map[string]any)
	assistant["tool_calls"].([]any)[0].(map[string]any)["id"] = "gemini_call_1"
	expected[3].(map[string]any)["tool_call_id"] = "gemini_call_1"
	checkSelection(t, grad.GeminiInput(contents, config), expected)
}
