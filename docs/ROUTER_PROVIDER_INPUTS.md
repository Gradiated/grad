# Route provider requests

Call the Grad router with the conversation you already have. The SDK builds the router's chat-shaped state, and `select` returns a choice and its metadata. Keep your original request for the generation call. Provider SDKs are optional dependencies of your application.

## Python

```python
from anthropic.types import MessageCreateParams
from google.genai import types
from openai.types.chat import CompletionCreateParams
from openai.types.responses import ResponseCreateParams
from grad import Grad

router = Grad().router("your-org/support-router")
text = "Where is my order?"
instructions = "Answer briefly."

chat: CompletionCreateParams = {
    "model": "gpt-4.1-mini",
    "messages": [
        {"role": "system", "content": instructions},
        {"role": "user", "content": text},
    ],
}
chat_pick = router.select(chat["messages"], strict=True)

responses: ResponseCreateParams = {
    "model": "gpt-4.1-mini",
    "instructions": instructions,
    "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
}
responses_pick = router.select(input=responses["input"], instructions=instructions, strict=True)
# A string works too: router.select(input=text, instructions=instructions)

claude: MessageCreateParams = {
    "model": "claude-sonnet-4-6",
    "max_tokens": 256,
    "system": instructions,
    "messages": [{"role": "user", "content": text}],
}
claude_pick = router.select(claude["messages"], system=claude["system"], strict=True)

contents = [types.Content(role="user", parts=[types.Part.from_text(text=text)])]
config = types.GenerateContentConfig(system_instruction=instructions)
gemini_pick = router.select(contents=contents, config=config, strict=True)
```

Full Chat, Responses and Anthropic request mappings also work. For a bare Anthropic list, `router.select(messages, format="anthropic")` selects the Anthropic parser. `format` also accepts `openai_chat`, `openai_responses`, and `gemini`.

## TypeScript

The [TypeScript SDK guide](../sdks/typescript/README.md#route-native-provider-requests) has complete Chat Completions, Responses, Anthropic Messages, and Gemini examples. The provider parameter types fit directly:

```ts
import { Grad } from "@gradiated/grad";
import type { ChatCompletionCreateParams } from "openai/resources/chat/completions";
import type { ResponseCreateParams } from "openai/resources/responses/responses";
import type { MessageCreateParams } from "@anthropic-ai/sdk/resources/messages";
import type { GenerateContentParameters } from "@google/genai";

const router = new Grad().router("your-org/support-router");

export const routeChat = (request: ChatCompletionCreateParams) => router.select(request.messages, { strict: true });
export const routeResponses = (request: ResponseCreateParams) => router.select(request, { strict: true });
export const routeClaude = (request: MessageCreateParams) => router.select(request, { format: "anthropic", strict: true });
export const routeGemini = (request: GenerateContentParameters) => router.select(request, { strict: true });
```

Use `instructions` on the Responses request, `system` on the Anthropic request, and `config.systemInstruction` on the Gemini request. `input` can be a string or the typed Responses item list. You can also pass the history itself with `format` and the matching instruction option, such as `router.select(request.messages, { format: "anthropic", system: request.system })`.

## Go

```go
package routing

import (
    "context"

    "github.com/anthropics/anthropic-sdk-go"
    grad "github.com/Gradiated/grad/sdks/go"
    "github.com/openai/openai-go/v3"
    "github.com/openai/openai-go/v3/responses"
    "google.golang.org/genai"
)

func RouteChat(ctx context.Context, router *grad.RouterHandle[string], req openai.ChatCompletionNewParams) (*grad.RouterSelection[string], error) {
    return router.Select(ctx, req.Messages, &grad.SelectOptions{Strict: true})
}

func RouteResponses(ctx context.Context, router *grad.RouterHandle[string], req responses.ResponseNewParams) (*grad.RouterSelection[string], error) {
    // req.Input accepts a string or typed items. req.Instructions stays on the request.
    return router.Select(ctx, req, &grad.SelectOptions{Strict: true})
}

func RouteClaude(ctx context.Context, router *grad.RouterHandle[string], req anthropic.MessageNewParams) (*grad.RouterSelection[string], error) {
    return router.Select(ctx, grad.AnthropicInput(req.Messages, req.System), &grad.SelectOptions{Strict: true})
}

func RouteGemini(ctx context.Context, router *grad.RouterHandle[string], contents []*genai.Content, config *genai.GenerateContentConfig) (*grad.RouterSelection[string], error) {
    return router.Select(ctx, grad.GeminiInput(contents, config), &grad.SelectOptions{Strict: true})
}
```

Create the handle with `grad.NewClient().Router("your-org/support-router", grad.RouterOptions{})`. The SDK uses the provider type's standard JSON serialization. `grad.ResponsesInput(input, instructions)` is useful when you have separate arguments. `grad.RouterInput{Format: grad.RouterAnthropic, Request: req}` selects a format explicitly.

## Rust

Rust uses the same `serde::Serialize` contract for third-party provider clients and your own request types. These imports match the [provider compatibility tests](../spec/provider-sdk-tests/rust/tests/native_requests.rs).

```rust
use anthropic_sdk::MessageCreateParams;
use async_openai::types::{chat::CreateChatCompletionRequest, responses::CreateResponse};
use gemini_genai::types::{Content, GenerateContentConfig};
use grad::{Router, RouterFormat, RouterInput, RouterSelection, SelectOptions};

fn strict() -> SelectOptions<String> {
    SelectOptions { strict: true, ..Default::default() }
}

async fn route_chat(router: &Router, request: &CreateChatCompletionRequest) -> grad::Result<RouterSelection> {
    router.select_request(request, RouterFormat::OpenAiChat, strict()).await
}

async fn route_responses(router: &Router, request: &CreateResponse) -> grad::Result<RouterSelection> {
    // InputParam::Text and InputParam::Items work with the same API.
    let input = RouterInput::responses(&request.input, request.instructions.as_deref())?;
    router.select(&input, strict()).await
}

async fn route_claude(router: &Router, request: &MessageCreateParams) -> grad::Result<RouterSelection> {
    let input = RouterInput::anthropic(&request.messages, &request.system)?;
    router.select(&input, strict()).await
}

async fn route_gemini(router: &Router, contents: &[Content], config: &GenerateContentConfig) -> grad::Result<RouterSelection> {
    let input = RouterInput::gemini(contents, config)?;
    router.select(&input, strict()).await
}
```

Create the handle with `client.router::<String>("your-org/support-router", grad::RouterOptions::default())?`. Full requests work with `select_request` and an explicit format. Existing `select(&[Value], options)` callers keep their wire format.

## Use the selected provider

Model IDs are the labels your router was trained to choose. Bind those IDs to native provider calls in your application, including any alias mapping between a routing label and a provider model ID. For example, with three native requests whose `model` fields already name the intended provider deployments:

```python
send = {
    "openai-fast": lambda: openai_client.responses.create(**responses),
    "anthropic-default": lambda: anthropic_client.messages.create(**claude),
    "gemini-pro": lambda: gemini_client.models.generate_content(
        model="gemini-3.1-pro-preview", contents=contents, config=config,
    ),
}
pick = router.select(responses, candidates=list(send), strict=True)
reply = send[pick.model]()
```

The app prepares the native requests for the providers it can call. Within one provider, keep the same input and use the selected provider model ID in its `model` setting. The normalized router state is for inference by the router alone.

## History and unsupported values

Chat message arrays without an explicit format retain their existing wire shape. Provider requests and explicitly formatted histories validate before network I/O. Invalid input raises even in fail-open mode.

Normalization preserves message order, text block order, system and developer instructions, function names and arguments, and tool result association. Responses uses `call_id` to associate results. Anthropic uses `tool_use.id` and `tool_result.tool_use_id`. An Anthropic error result carries a `Tool error: ` text prefix. Gemini uses its explicit call ID when present. Without one, a result must match exactly one unresolved call by name. Ambiguous results and results without a call in the supplied history are errors.

Only inline text and completed client function-call history are supported. Image, audio, files, opaque or stateful history references, model reasoning, and unsupported tool blocks raise an error in the normalization path. Generation controls such as temperature, output limits, and tool definitions, plus ancillary properties such as cache hints and annotations, stay in the original generation request. If a conversation contains unsupported content required for routing, supply a deliberate text representation rather than dropping it accidentally.

## Deadlines and results

| SDK | Default router timeout | Per-call override |
| --- | --- | --- |
| Python | `3.0` seconds | `select(..., timeout=1.0)` |
| TypeScript | `3000` milliseconds | `select(..., { timeoutMs: 1000 })` |
| Go | `3 * time.Second` | `&grad.SelectOptions{Timeout: time.Second}` |
| Rust | `Duration::from_secs(3)` | `SelectOptions { timeout: Some(Duration::from_secs(1)), ..Default::default() }` |

A tighter custom deadline can fall back before a cold connection finishes. Strict mode returns the underlying routing error instead. A fallback keeps the configured candidate restrictions and includes a reason. A live decision includes the resolved router version and decision ID, plus request ID, usage, and server latency when the server reports them. Log those beside your application's correlation ID. `session_id` has separate affinity semantics.

Candidate probabilities estimate success independently. The selected model follows the trained router policy, which can account for cost. It need not have the largest reported probability. Handle `fallback` separately from an actual selection when measuring policy outcomes.

## Verify the adapters

The SDK tests use `spec/fixtures/router_inputs.json` to compare emitted state for one equivalent conversation with instructions, structured text, and a complete tool round trip. Provider version pins below apply only to compatibility tests.

```bash
uv run --with httpx --with pytest --with openai==3.65.0 --with anthropic==2.17.0 --with google-genai==3.7.0 \
  pytest sdks/python/tests/test_routing.py sdks/python/tests/test_router_provider_types.py
pnpm -C sdks/typescript check
(cd sdks/go && go test ./...)
(cd spec/provider-sdk-tests/go && go test ./...)
cargo test -p grad-sdk --test routing
cargo test --locked --manifest-path spec/provider-sdk-tests/rust/Cargo.toml
```

Python, TypeScript, and Go compatibility tests check the outgoing request using a mock transport or loopback fixture. The Rust provider compatibility module checks the normalized state using actual provider request types; the Grad Rust routing tests separately check the outgoing wire request.
