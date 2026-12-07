package grad

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// RouterFormat disambiguates provider request types whose histories have the same shape.
type RouterFormat string

const (
	RouterOpenAIChat      RouterFormat = "openai_chat"
	RouterOpenAIResponses RouterFormat = "openai_responses"
	RouterAnthropic       RouterFormat = "anthropic"
	RouterGemini          RouterFormat = "gemini"
)

// RouterInput wraps a provider request or history with its explicit format. Request can be a
// provider SDK type that supports encoding/json. Select also accepts provider requests directly.
type RouterInput struct {
	Format  RouterFormat
	Request any
}

// ResponsesInput pairs native Responses input with its optional separate instructions.
func ResponsesInput(input any, instructions string) RouterInput {
	request := map[string]any{"input": input}
	if instructions != "" {
		request["instructions"] = instructions
	}
	return RouterInput{RouterOpenAIResponses, request}
}

// AnthropicInput pairs native Anthropic messages with their separate system instruction.
func AnthropicInput(messages, system any) RouterInput {
	return RouterInput{RouterAnthropic, map[string]any{"messages": messages, "system": system}}
}

// GeminiInput pairs native Gemini contents with their GenerateContentConfig.
func GeminiInput(contents, config any) RouterInput {
	return RouterInput{RouterGemini, map[string]any{"contents": contents, "config": config}}
}

type routerMessage = map[string]any

type inputState struct {
	messages []routerMessage
	calls    map[string]string
	pending  map[string]string
}

type inputError string

func badInput(detail string) { panic(inputError(detail)) }

func inputObject(value any, label string) routerMessage {
	obj, ok := value.(map[string]any)
	if !ok {
		badInput(label + " must be an object")
	}
	return obj
}

func inputList(value any, label string) []any {
	list, ok := value.([]any)
	if !ok {
		badInput(label + " must be a list")
	}
	return list
}

func inputText(value any, label string) string {
	text, ok := value.(string)
	if !ok {
		badInput(label + " must be text")
	}
	return text
}

func inputID(value any, label string) string {
	text := inputText(value, label)
	if strings.TrimSpace(text) == "" {
		badInput(label + " must not be empty")
	}
	return text
}

func inputParts(value any, label string) []string {
	if text, ok := value.(string); ok {
		return []string{text}
	}
	var parts []string
	for _, value := range inputList(value, label) {
		part := inputObject(value, label)
		switch part["type"] {
		case "text", "input_text", "output_text":
			parts = append(parts, inputText(part["text"], label))
		default:
			badInput(fmt.Sprintf("unsupported %s block %q; only text can be routed", label, part["type"]))
		}
	}
	return parts
}

func inputJSON(value any, label string) string {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(inputObject(value, label)); err != nil {
		badInput(label + " must be a JSON object")
	}
	return strings.TrimSuffix(buffer.String(), "\n")
}

func (s *inputState) text(role string, parts []string) {
	var content any = ""
	if len(parts) == 1 {
		content = parts[0]
	} else if len(parts) > 1 {
		blocks := make([]routerMessage, 0, len(parts))
		for _, text := range parts {
			blocks = append(blocks, routerMessage{"type": "text", "text": text})
		}
		content = blocks
	}
	s.messages = append(s.messages, routerMessage{"role": role, "content": content})
}

func (s *inputState) call(idValue, nameValue any, arguments string) {
	id, name := inputID(idValue, "tool call ID"), inputID(nameValue, "tool name")
	if _, ok := s.calls[id]; ok {
		badInput("duplicate tool call ID")
	}
	s.calls[id], s.pending[id] = name, name
	if len(s.messages) == 0 || s.messages[len(s.messages)-1]["role"] != "assistant" {
		s.messages = append(s.messages, routerMessage{"role": "assistant", "content": nil})
	}
	last := s.messages[len(s.messages)-1]
	calls, _ := last["tool_calls"].([]routerMessage)
	last["tool_calls"] = append(calls, routerMessage{"id": id, "type": "function", "function": routerMessage{"name": name, "arguments": arguments}})
}

func (s *inputState) result(idValue any, parts []string, name string) {
	id := inputID(idValue, "tool result call ID")
	if pending, ok := s.pending[id]; !ok || (name != "" && name != pending) {
		badInput("tool result does not match an earlier unresolved tool call")
	}
	delete(s.pending, id)
	s.text("tool", parts)
	s.messages[len(s.messages)-1]["tool_call_id"] = id
}

func (s *inputState) chat(m routerMessage) {
	role := inputText(m["role"], "message role")
	switch role {
	case "tool":
		s.result(m["tool_call_id"], inputParts(m["content"], "tool result"), "")
		return
	case "system", "developer", "user", "assistant", "function":
	default:
		badInput("unsupported Chat Completions message role")
	}
	if m["function_call"] != nil || m["audio"] != nil || (m["refusal"] != nil && m["refusal"] != "") {
		badInput("unsupported Chat Completions message content")
	}
	var calls []any
	if m["tool_calls"] != nil {
		calls = inputList(m["tool_calls"], "tool calls")
	}
	if m["content"] != nil || len(calls) == 0 {
		s.text(role, inputParts(m["content"], "message content"))
	} else {
		s.messages = append(s.messages, routerMessage{"role": role, "content": nil})
	}
	if m["name"] != nil {
		s.messages[len(s.messages)-1]["name"] = inputText(m["name"], "speaker name")
	}
	for _, value := range calls {
		call := inputObject(value, "tool call")
		if role != "assistant" || call["type"] != "function" {
			badInput("unsupported Chat Completions tool call")
		}
		fn := inputObject(call["function"], "tool function")
		s.call(call["id"], fn["name"], inputText(fn["arguments"], "tool arguments"))
	}
}

func (s *inputState) responses(value any) {
	if text, ok := value.(string); ok {
		s.text("user", []string{text})
		return
	}
	for _, value := range inputList(value, "Responses input") {
		item := inputObject(value, "Responses input item")
		switch item["type"] {
		case nil, "message":
			role := inputText(item["role"], "Responses message role")
			switch role {
			case "user", "assistant", "system", "developer":
				s.text(role, inputParts(item["content"], "Responses message content"))
			default:
				badInput("unsupported Responses message role")
			}
		case "input_text":
			s.text("user", []string{inputText(item["text"], "input text")})
		case "function_call":
			s.call(item["call_id"], item["name"], inputText(item["arguments"], "tool arguments"))
		case "function_call_output":
			s.result(item["call_id"], inputParts(item["output"], "function call output"), "")
		default:
			badInput(fmt.Sprintf("unsupported Responses input item %q", item["type"]))
		}
	}
}

func firstValue(values ...any) any {
	for _, value := range values {
		if value != nil {
			return value
		}
	}
	return nil
}

func (s *inputState) geminiResult(value any) {
	result := inputObject(value, "Gemini function response")
	parts, _ := result["parts"].([]any)
	if len(parts) > 0 || firstValue(result["willContinue"], result["will_continue"]) == true {
		badInput("Gemini multipart or streaming function responses are not supported")
	}
	name := inputID(result["name"], "tool name")
	id, _ := result["id"].(string)
	if id == "" {
		for candidate, pending := range s.pending {
			if pending == name {
				if id != "" {
					badInput("Gemini function response needs an ID or a unique pending call with the same name")
				}
				id = candidate
			}
		}
	}
	s.result(id, []string{inputJSON(result["response"], "function response")}, name)
}

func geminiText(part routerMessage) bool {
	if part["text"] == nil || part["thought"] == true {
		return false
	}
	for key := range part {
		switch key {
		case "text", "thought", "thoughtSignature", "thought_signature":
		default:
			return false
		}
	}
	return true
}

func (s *inputState) blocks(role string, values []any, format RouterFormat) {
	var text []string
	flush := func() {
		if len(text) > 0 {
			s.text(role, text)
			text = nil
		}
	}
	for _, value := range values {
		if part, ok := value.(string); ok && format == RouterGemini {
			text = append(text, part)
			continue
		}
		part := inputObject(value, "message block")
		kind := part["type"]
		call := firstValue(part["functionCall"], part["function_call"])
		result := firstValue(part["functionResponse"], part["function_response"])
		if format == RouterGemini {
			payloads := 0
			for _, payload := range []any{part["text"], call, result} {
				if payload != nil {
					payloads++
				}
			}
			if payloads != 1 || firstValue(part["inlineData"], part["fileData"], part["executableCode"], part["codeExecutionResult"], part["toolCall"], part["toolResponse"], part["inline_data"], part["file_data"], part["executable_code"], part["code_execution_result"], part["tool_call"], part["tool_response"]) != nil {
				badInput("unsupported Gemini block; expected exactly one text, function call, or function response")
			}
			if role == "tool" && result == nil {
				badInput("Gemini tool role requires a function response")
			}
		}
		if (format == RouterAnthropic && kind == "text") || (format == RouterGemini && geminiText(part)) {
			text = append(text, inputText(part["text"], "text block"))
			continue
		}
		flush()
		switch {
		case format == RouterAnthropic && kind == "tool_use" && role == "assistant":
			s.call(part["id"], part["name"], inputJSON(part["input"], "tool input"))
		case format == RouterAnthropic && kind == "tool_result" && role == "user":
			body := inputParts(firstValue(part["content"], ""), "tool result")
			if part["is_error"] == true {
				if len(body) == 0 {
					body = []string{""}
				}
				body[0] = "Tool error: " + body[0]
			}
			s.result(part["tool_use_id"], body, "")
		case format == RouterGemini && call != nil && part["thought"] != true && role == "assistant":
			fn := inputObject(call, "Gemini function call")
			if firstValue(fn["partialArgs"], fn["partial_args"]) != nil || firstValue(fn["willContinue"], fn["will_continue"]) == true {
				badInput("Gemini streaming function calls are not supported")
			}
			id, _ := fn["id"].(string)
			if id == "" {
				id = fmt.Sprintf("gemini_call_%d", len(s.calls)+1)
			}
			s.call(id, fn["name"], inputJSON(firstValue(fn["args"], routerMessage{}), "function arguments"))
		case format == RouterGemini && result != nil && part["thought"] != true && (role == "user" || role == "tool"):
			s.geminiResult(result)
		default:
			badInput(fmt.Sprintf("unsupported %s message block", format))
		}
	}
	flush()
}

func (s *inputState) gemini(value any) {
	values, ok := value.([]any)
	if !ok {
		values = []any{value}
	}
	var parts []any
	role := "user"
	for _, value := range values {
		content, _ := value.(map[string]any)
		if content["parts"] != nil {
			if len(parts) > 0 {
				s.blocks(role, parts, RouterGemini)
				parts = nil
			}
			contentRole := "user"
			switch content["role"] {
			case nil, "", "user":
			case "model":
				contentRole = "assistant"
			case "tool":
				contentRole = "tool"
			default:
				badInput("unsupported Gemini content role")
			}
			s.blocks(contentRole, inputList(content["parts"], "Gemini content parts"), RouterGemini)
			continue
		}
		partRole := "user"
		if firstValue(content["functionCall"], content["function_call"]) != nil {
			partRole = "assistant"
		}
		if len(parts) > 0 && role != partRole {
			s.blocks(role, parts, RouterGemini)
			parts = nil
		}
		role = partRole
		parts = append(parts, value)
	}
	if len(parts) > 0 {
		s.blocks(role, parts, RouterGemini)
	}
}

func historyFormat(value any) RouterFormat {
	if _, ok := value.(string); ok {
		return RouterOpenAIResponses
	}
	items, _ := value.([]any)
	for _, item := range items {
		message, _ := item.(map[string]any)
		switch message["type"] {
		case "message", "input_text", "function_call", "function_call_output":
			return RouterOpenAIResponses
		}
		if message["parts"] != nil {
			return RouterGemini
		}
		if blocks, ok := message["content"].([]any); ok {
			for _, block := range blocks {
				part, _ := block.(map[string]any)
				switch part["type"] {
				case "tool_use", "tool_result":
					return RouterAnthropic
				}
			}
		}
	}
	return ""
}

func (s *inputState) request(value any, format RouterFormat) (any, RouterFormat) {
	request, ok := value.(map[string]any)
	if !ok {
		return value, format
	}
	if (format == "" || format == RouterGemini) && (request["parts"] != nil || geminiText(request)) {
		return value, RouterGemini
	}
	field := ""
	for _, candidate := range []string{"messages", "input", "contents"} {
		if _, exists := request[candidate]; exists {
			if field != "" {
				badInput("pass exactly one of messages, input, or contents")
			}
			field = candidate
		}
	}
	inferred := map[string]RouterFormat{"messages": RouterOpenAIChat, "input": RouterOpenAIResponses, "contents": RouterGemini}[field]
	if format == "" {
		format = inferred
		if field == "messages" && (request["system"] != nil || historyFormat(request[field]) == RouterAnthropic) {
			format = RouterAnthropic
		}
	}
	if field == "" || (format != inferred && !(field == "messages" && format == RouterAnthropic)) {
		badInput("request field does not match format; pass exactly one of messages, input, or contents")
	}
	switch format {
	case RouterOpenAIResponses:
		if request["previous_response_id"] != nil || request["conversation"] != nil || request["prompt"] != nil {
			badInput("stateful Responses references need the full input history")
		}
		if instruction := request["instructions"]; instruction != nil {
			s.text("system", inputParts(instruction, "system instruction"))
		}
	case RouterAnthropic:
		if instruction := request["system"]; instruction != nil {
			s.text("system", inputParts(instruction, "system instruction"))
		}
	case RouterGemini:
		config, _ := request["config"].(map[string]any)
		if firstValue(config["cachedContent"], config["cached_content"], request["cachedContent"], request["cached_content"]) != nil {
			badInput("Gemini cached content needs the full input history")
		}
		if instruction := firstValue(config["systemInstruction"], config["system_instruction"], request["systemInstruction"], request["system_instruction"]); instruction != nil {
			if obj, ok := instruction.(map[string]any); ok && obj["parts"] != nil {
				instruction = obj["parts"]
			}
			parts, ok := instruction.([]any)
			if !ok {
				parts = []any{instruction}
			}
			var text []string
			for _, part := range parts {
				if str, ok := part.(string); ok {
					text = append(text, str)
				} else {
					obj := inputObject(part, "system instruction")
					if !geminiText(obj) {
						badInput("Gemini system instruction must contain only text")
					}
					text = append(text, inputText(obj["text"], "system instruction"))
				}
			}
			s.text("system", text)
		}
	}
	return request[field], format
}

func normalizeRouterInput(input any) (messages []routerMessage, err error) {
	// Validation failures unwind nested blocks and are always input errors, never routing fallbacks.
	defer func() {
		if failure := recover(); failure != nil {
			invalid, ok := failure.(inputError)
			if !ok {
				panic(failure)
			}
			messages, err = nil, &GradError{Code: "invalid_argument", Message: "grad: invalid router input: " + string(invalid)}
		}
	}()
	format := RouterFormat("")
	if typed, ok := input.(RouterInput); ok {
		format, input = typed.Format, typed.Request
	}
	encoded, err := json.Marshal(input)
	if err != nil {
		badInput("provider request must be JSON serializable")
	}
	var value any
	decoder := json.NewDecoder(bytes.NewReader(encoded))
	decoder.UseNumber()
	if err := decoder.Decode(&value); err != nil {
		badInput("provider request must be JSON serializable")
	}
	s := inputState{calls: map[string]string{}, pending: map[string]string{}}
	value, format = s.request(value, format)
	start := len(s.messages)
	if format == "" {
		format = historyFormat(value)
		if format == "" {
			for _, value := range inputList(value, "messages") {
				s.messages = append(s.messages, inputObject(value, "message"))
			}
		}
	}
	switch format {
	case "":
	case RouterOpenAIResponses:
		s.responses(value)
	case RouterGemini:
		s.gemini(value)
	case RouterOpenAIChat, RouterAnthropic:
		for _, value := range inputList(value, "messages") {
			message := inputObject(value, "message")
			if format == RouterOpenAIChat {
				s.chat(message)
				continue
			}
			role := inputText(message["role"], "message role")
			if role != "assistant" && role != "user" && role != "system" {
				badInput("unsupported Anthropic message role")
			}
			if content, ok := message["content"].(string); ok {
				s.text(role, []string{content})
			} else {
				s.blocks(role, inputList(message["content"], "Anthropic message content"), RouterAnthropic)
			}
		}
	default:
		badInput("unknown format; use openai_chat, openai_responses, anthropic, or gemini")
	}
	if len(s.messages) == start {
		badInput("conversation must not be empty")
	}
	return s.messages, nil
}
