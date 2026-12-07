//! Opt-in compatibility tests with third-party Rust provider clients.
use anthropic_sdk::{ContentBlockParam, MessageCreateBuilder, MessageCreateParams};
use async_openai::types::{
    chat::CreateChatCompletionRequest,
    responses::{
        CreateResponse, EasyInputContent, EasyInputMessage, FunctionCallOutput,
        FunctionCallOutputItemParam, FunctionToolCall, InputContent, InputItem, InputParam,
        InputTextContent, Item, Role,
    },
};
use gemini_genai::types::{Content, GenerateContentConfig, Part};
use grad::{RouterFormat, RouterInput};
use serde_json::{json, Value};

const INSTRUCTIONS: &str = "Be concise.";
const CALL_ID: &str = "call_search";
const ARGUMENTS: &str = r#"{"limit":2,"query":"books"}"#;
const RESULT: &str = r#"{"matches":2}"#;

fn fixture() -> Value {
    serde_json::from_str(include_str!("../../../fixtures/router_inputs.json")).unwrap()
}

fn check_state(state: RouterInput, expected: &Value) {
    assert_eq!(serde_json::to_value(&*state).unwrap(), *expected);
}

fn response_message(role: Role, content: EasyInputContent) -> InputItem {
    InputItem::EasyMessage(EasyInputMessage {
        role,
        content,
        ..Default::default()
    })
}

fn responses_request() -> CreateResponse {
    let input_text = |text: &str| {
        InputContent::InputText(InputTextContent {
            text: text.into(),
            ..Default::default()
        })
    };
    CreateResponse {
        model: Some("gpt-4.1-mini".into()),
        instructions: Some(INSTRUCTIONS.into()),
        input: InputParam::Items(vec![
            response_message(
                Role::User,
                EasyInputContent::ContentList(vec![input_text("Find"), input_text(" books.")]),
            ),
            response_message(
                Role::Assistant,
                EasyInputContent::Text("I will search.".into()),
            ),
            InputItem::Item(Item::FunctionCall(FunctionToolCall {
                id: Some("fc_item".into()),
                call_id: CALL_ID.into(),
                name: "search".into(),
                arguments: ARGUMENTS.into(),
                ..Default::default()
            })),
            InputItem::Item(Item::FunctionCallOutput(FunctionCallOutputItemParam {
                call_id: Some(CALL_ID.into()),
                output: FunctionCallOutput::Text(RESULT.into()),
                id: None,
                status: None,
                name: None,
                namespace: None,
                caller: None,
            })),
            response_message(Role::User, EasyInputContent::Text("Summarize.".into())),
        ]),
        ..Default::default()
    }
}

fn anthropic_request() -> MessageCreateParams {
    let text = |text: &str| ContentBlockParam::Text { text: text.into() };
    MessageCreateBuilder::new("claude-sonnet-4-6", 32)
        .system(INSTRUCTIONS)
        .user(vec![text("Find"), text(" books.")])
        .assistant(vec![
            text("I will search."),
            ContentBlockParam::ToolUse {
                id: CALL_ID.into(),
                name: "search".into(),
                input: json!({"query": "books", "limit": 2}),
            },
        ])
        .user(vec![
            ContentBlockParam::ToolResult {
                tool_use_id: CALL_ID.into(),
                content: Some(RESULT.into()),
                is_error: Some(false),
            },
            text("Summarize."),
        ])
        .build()
}

#[test]
fn chat_completions_accepts_a_native_request_and_its_messages() {
    let fixture = fixture();
    let request = CreateChatCompletionRequest {
        model: "gpt-4.1-mini".into(),
        messages: serde_json::from_value(fixture["openai_chat"]["messages"].clone()).unwrap(),
        ..Default::default()
    };
    check_state(
        RouterInput::new(&request, RouterFormat::OpenAiChat).unwrap(),
        &fixture["state"],
    );
    check_state(
        RouterInput::new(&request.messages, RouterFormat::OpenAiChat).unwrap(),
        &fixture["state"],
    );
}

#[test]
fn responses_accepts_native_items_and_instructions() {
    let fixture = fixture();
    let request = responses_request();
    check_state(
        RouterInput::new(&request, RouterFormat::OpenAiResponses).unwrap(),
        &fixture["state"],
    );
    check_state(
        RouterInput::responses(&request.input, request.instructions.as_deref()).unwrap(),
        &fixture["state"],
    );
}

#[test]
fn responses_accepts_native_string_input_and_instructions() {
    let input = InputParam::Text("Find books.".into());
    check_state(
        RouterInput::responses(&input, Some(INSTRUCTIONS)).unwrap(),
        &json!([
            {"role":"system", "content": INSTRUCTIONS},
            {"role":"user", "content": "Find books."}
        ]),
    );
}

#[test]
fn anthropic_accepts_a_native_request_and_separate_system_instruction() {
    let fixture = fixture();
    let request = anthropic_request();
    check_state(
        RouterInput::new(&request, RouterFormat::Anthropic).unwrap(),
        &fixture["state"],
    );
    check_state(
        RouterInput::anthropic(&request.messages, &request.system).unwrap(),
        &fixture["state"],
    );
}

#[test]
fn gemini_accepts_native_contents_and_system_instruction() {
    let fixture = fixture();
    let (contents, config) = gemini_request(&fixture);
    check_state(
        RouterInput::gemini(&contents, &config).unwrap(),
        &fixture["state"],
    );
}

fn gemini_request(fixture: &Value) -> (Vec<Content>, GenerateContentConfig) {
    let contents = serde_json::from_value(fixture["gemini"]["contents"].clone()).unwrap();
    let config = GenerateContentConfig {
        system_instruction: Some(Content {
            parts: Some(vec![Part::from_text(INSTRUCTIONS)]),
            ..Default::default()
        }),
        ..Default::default()
    };
    (contents, config)
}

#[test]
fn gemini_pairs_native_calls_and_responses_without_provider_ids() {
    let mut fixture = fixture();
    let (mut contents, config) = gemini_request(&fixture);
    contents[1].parts.as_mut().unwrap()[1]
        .function_call
        .as_mut()
        .unwrap()
        .id = None;
    contents[2].parts.as_mut().unwrap()[0]
        .function_response
        .as_mut()
        .unwrap()
        .id = None;
    let expected = &mut fixture["state"];
    expected[2]["tool_calls"][0]["id"] = json!("gemini_call_1");
    expected[3]["tool_call_id"] = json!("gemini_call_1");
    check_state(RouterInput::gemini(&contents, &config).unwrap(), expected);
}
