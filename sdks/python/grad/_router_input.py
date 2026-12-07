"""Convert provider request history to the router's chat-shaped state."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, TypeAlias, cast

RouterFormat = Literal["openai_chat", "openai_responses", "anthropic", "gemini"]
_FORMATS = {"openai_chat", "openai_responses", "anthropic", "gemini"}
_CHAT_ROLES = {"system", "developer", "user", "assistant", "tool", "function"}
_TEXT_BLOCKS = {"text", "input_text", "output_text"}
_GEMINI_OPAQUE_PARTS = {
    "inlineData", "fileData", "executableCode", "codeExecutionResult", "toolCall", "toolResponse",
    "inline_data", "file_data", "executable_code", "code_execution_result", "tool_call", "tool_response",
}


class _ProviderModel(Protocol):
    def model_dump(self, *, mode: Literal["json"], by_alias: bool, exclude_none: bool) -> Mapping[str, object]: ...


RouterObject: TypeAlias = Mapping[str, object] | _ProviderModel
RouterHistory: TypeAlias = RouterObject | str | Sequence[RouterObject | str]


def _invalid(detail: str) -> ValueError:
    return ValueError(f"Invalid router input: {detail}.")


def _array(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _native(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _native(item) for key, item in value.items()}
    if _array(value):
        return [_native(item) for item in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json", by_alias=True, exclude_none=True)
        except (TypeError, ValueError) as exc:
            raise _invalid("provider request is not JSON serializable") from exc
    legacy_dump = getattr(value, "dict", None)
    if callable(legacy_dump):
        return _native(legacy_dump(by_alias=True, exclude_none=True))
    return value


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _invalid(f"{label} must be an object")
    return value


def _list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise _invalid(f"{label} must be a list")
    return value


def _text(value: Any, label: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise _invalid(f"{label} must be {'a non-empty string' if nonempty else 'text'}")
    return value


def _parts(value: Any, label: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    parts = []
    for value in _list(value, label):
        part = _object(value, label)
        if part.get("type") not in _TEXT_BLOCKS:
            raise _invalid(f"unsupported {label} block {part.get('type')!r}; only text can be routed")
        parts.append(_text(part.get("text"), label))
    return parts


def _content(parts: list[str]) -> str | list[dict[str, str]]:
    return (parts[0] if parts else "") if len(parts) < 2 else [{"type": "text", "text": text} for text in parts]


def _json_object(value: Any, label: str) -> str:
    try:
        return json.dumps(_object(value, label), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _invalid(f"{label} must be a JSON object") from exc


class _State:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.calls: dict[str, str] = {}
        self.pending: dict[str, str] = {}

    def text(self, role: str, parts: list[str]) -> None:
        self.messages.append({"role": role, "content": _content(parts)})

    def call(self, id_value: Any, name_value: Any, arguments: str) -> None:
        call_id = _text(id_value, "tool call ID", nonempty=True)
        name = _text(name_value, "tool name", nonempty=True)
        if call_id in self.calls:
            raise _invalid("duplicate tool call ID")
        self.calls[call_id] = self.pending[call_id] = name
        if not self.messages or self.messages[-1]["role"] != "assistant":
            self.messages.append({"role": "assistant", "content": None})
        self.messages[-1].setdefault("tool_calls", []).append({
            "id": call_id, "type": "function", "function": {"name": name, "arguments": arguments},
        })

    def result(self, id_value: Any, parts: list[str], name: Any = None) -> None:
        call_id = _text(id_value, "tool result call ID", nonempty=True)
        if call_id not in self.pending or (name is not None and name != self.pending[call_id]):
            raise _invalid("tool result does not match an earlier unresolved tool call")
        del self.pending[call_id]
        self.text("tool", parts)
        self.messages[-1]["tool_call_id"] = call_id

    def chat(self, message: dict[str, Any]) -> None:
        role = message.get("role")
        if role not in _CHAT_ROLES:
            raise _invalid("unsupported Chat Completions message role")
        if message.get("refusal") or message.get("audio") or message.get("function_call"):
            raise _invalid("unsupported Chat Completions message content")
        content, calls = message.get("content"), message.get("tool_calls")
        if role == "tool":
            self.result(message.get("tool_call_id"), _parts(content, "tool result"))
            return
        if content is not None or not calls:
            self.text(role, _parts(content, "message content"))
        elif role == "assistant":
            self.messages.append({"role": "assistant", "content": None})
        if message.get("name") is not None:
            self.messages[-1]["name"] = _text(message["name"], "speaker name")
        if calls:
            if role != "assistant":
                raise _invalid("tool calls must be in an assistant message")
            for call in _list(calls, "tool calls"):
                call = _object(call, "tool call")
                if call.get("type") != "function":
                    raise _invalid("unsupported Chat Completions tool call")
                fn = _object(call.get("function"), "tool function")
                self.call(call.get("id"), fn.get("name"), _text(fn.get("arguments"), "tool arguments"))

    def responses(self, input_value: Any) -> None:
        if isinstance(input_value, str):
            self.text("user", [input_value])
            return
        for item in _list(input_value, "Responses input"):
            item = _object(item, "Responses input item")
            kind = item.get("type", "message")
            if kind == "message" and item.get("role") in {"user", "assistant", "system", "developer"}:
                self.text(item["role"], _parts(item.get("content"), "Responses message content"))
            elif kind == "input_text":
                self.text("user", [_text(item.get("text"), "input text")])
            elif kind == "function_call":
                self.call(item.get("call_id"), item.get("name"), _text(item.get("arguments"), "tool arguments"))
            elif kind == "function_call_output":
                self.result(item.get("call_id"), _parts(item.get("output"), "function call output"))
            else:
                raise _invalid(f"unsupported Responses input item {kind!r}")

    def blocks(self, role: str, blocks: list[Any], provider: RouterFormat) -> None:
        text: list[str] = []
        for value in blocks:
            if provider == "gemini" and isinstance(value, str):
                text.append(value)
                continue
            part = _object(value, "message block")
            kind = part.get("type")
            call = part.get("functionCall", part.get("function_call"))
            result = part.get("functionResponse", part.get("function_response"))
            if provider == "gemini":
                if sum(item is not None for item in (part.get("text"), call, result)) != 1 or any(
                    part.get(key) is not None for key in _GEMINI_OPAQUE_PARTS
                ):
                    raise _invalid("unsupported gemini block; expected exactly one text, function call, or function response")
                if role == "tool" and result is None:
                    raise _invalid("Gemini tool role requires a function response")
            if (provider == "anthropic" and kind == "text") or (provider == "gemini" and _gemini_text(part)):
                text.append(_text(part.get("text"), "text block"))
                continue
            if text:
                self.text(role, text)
                text = []
            if provider == "anthropic" and kind == "tool_use" and role == "assistant":
                self.call(part.get("id"), part.get("name"), _json_object(part.get("input"), "tool input"))
            elif provider == "anthropic" and kind == "tool_result" and role == "user":
                body = _parts(part.get("content", ""), "tool result")
                if part.get("is_error"):
                    body = [f"Tool error: {body[0]}", *body[1:]] if body else ["Tool error: "]
                self.result(part.get("tool_use_id"), body)
            elif provider == "gemini" and call is not None and not part.get("thought") and role == "assistant":
                call = _object(call, "Gemini function call")
                if call.get("partialArgs", call.get("partial_args")) is not None or call.get("willContinue", call.get("will_continue")):
                    raise _invalid("Gemini streaming function calls are not supported")
                args = call.get("args")
                self.call(call.get("id") or f"gemini_call_{len(self.calls) + 1}", call.get("name"), _json_object({} if args is None else args, "function arguments"))
            elif provider == "gemini" and result is not None and not part.get("thought") and role in {"user", "tool"}:
                result = _object(result, "Gemini function response")
                if result.get("parts") or result.get("willContinue", result.get("will_continue")):
                    raise _invalid("Gemini multipart or streaming function responses are not supported")
                name = _text(result.get("name"), "tool name", nonempty=True)
                call_id = result.get("id")
                if not call_id:
                    matches = [call_id for call_id, pending_name in self.pending.items() if pending_name == name]
                    if len(matches) != 1:
                        raise _invalid("Gemini function response needs an ID or a unique pending call with the same name")
                    call_id = matches[0]
                self.result(call_id, [_json_object(result.get("response"), "function response")], name)
            else:
                raise _invalid(f"unsupported {provider} block{f' {kind!r}' if kind else ''}")
        if text:
            self.text(role, text)

    def gemini(self, contents: Any) -> None:
        parts: list[Any] = []
        part_role = "user"
        for value in contents if isinstance(contents, list) else [contents]:
            if isinstance(value, dict) and "parts" in value:
                if parts:
                    self.blocks(part_role, parts, "gemini")
                    parts = []
                role = {"user": "user", "model": "assistant", "tool": "tool"}.get(value.get("role") or "user")
                if role is None:
                    raise _invalid("unsupported Gemini content role")
                self.blocks(role, _list(value["parts"], "Gemini content parts"), "gemini")
            else:
                role = "assistant" if isinstance(value, dict) and ("functionCall" in value or "function_call" in value) else "user"
                if parts and role != part_role:
                    self.blocks(part_role, parts, "gemini")
                    parts = []
                parts.append(value)
                part_role = role
        if parts:
            self.blocks(part_role, parts, "gemini")


def _history_format(value: Any) -> RouterFormat | None:
    if isinstance(value, str):
        return "openai_responses"
    if not isinstance(value, list):
        return None
    for item in value:
        if not isinstance(item, dict):
            continue
        if item.get("type") in {"message", "input_text", "function_call", "function_call_output"}:
            return "openai_responses"
        if "parts" in item:
            return "gemini"
        content = item.get("content")
        if isinstance(content, list) and any(isinstance(block, dict) and block.get("type") in {"tool_use", "tool_result"} for block in content):
            return "anthropic"
    return None


def _gemini_text(part: dict[str, Any]) -> bool:
    return not part.get("thought") and set(part).issubset({"text", "thought", "thoughtSignature", "thought_signature"}) and isinstance(part.get("text"), str)


def _system_parts(value: Any) -> list[str]:
    if isinstance(value, dict) and "parts" in value:
        value = value["parts"]
    parts = []
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict) and _gemini_text(item):
            parts.append(item["text"])
        else:
            raise _invalid("Gemini system instruction must contain only text")
    return parts


def normalize_router_input(value: Any, format: RouterFormat | None = None) -> list[dict[str, Any]]:
    value = _native(value)
    state = _State()
    if format is not None and format not in _FORMATS:
        raise _invalid("unknown format; use openai_chat, openai_responses, anthropic, or gemini")
    if isinstance(value, dict) and ("parts" in value or _gemini_text(value)) and format in {None, "gemini"}:
        value, format = [value], "gemini"
    if isinstance(value, dict):
        fields = {field for field in ("messages", "input", "contents") if field in value}
        if len(fields) != 1:
            raise _invalid("pass exactly one of messages, input, or contents")
        field = fields.pop()
        inferred = {"input": "openai_responses", "contents": "gemini"}.get(field)
        if inferred is None:
            inferred = "anthropic" if "system" in value or _history_format(value[field]) == "anthropic" else "openai_chat"
        format = format or cast(RouterFormat, inferred)
        if field != {"openai_chat": "messages", "anthropic": "messages", "openai_responses": "input", "gemini": "contents"}[format]:
            raise _invalid("request field does not match format")
        if format == "openai_responses" and any(value.get(key) is not None for key in ("previous_response_id", "conversation", "prompt")):
            raise _invalid("stateful Responses references need the full input history")
        config = _object(value.get("config") or {}, "Gemini config") if format == "gemini" else {}
        if format == "gemini" and (config.get("cachedContent") or config.get("cached_content") or value.get("cachedContent") or value.get("cached_content")):
            raise _invalid("Gemini cached content needs the full input history")
        instruction = value.get("instructions") if format == "openai_responses" else value.get("system")
        if format == "gemini":
            instruction = config.get("systemInstruction", config.get("system_instruction", value.get("systemInstruction", value.get("system_instruction"))))
            if instruction is not None:
                state.text("system", _system_parts(instruction))
        elif instruction is not None:
            state.text("system", _parts(instruction, "system instruction"))
        value = value[field]
    format = format or _history_format(value)
    if format is None:
        if not isinstance(value, list) or not value:
            raise ValueError("messages must be a non-empty list of chat messages.")
        return [_object(item, "each message") for item in value]
    start = len(state.messages)
    if format == "openai_responses":
        state.responses(value)
    elif format == "gemini":
        state.gemini(value)
    else:
        for message in _list(value, "messages"):
            message = _object(message, "message")
            if format == "openai_chat":
                state.chat(message)
            else:
                role = message.get("role")
                if role not in {"assistant", "user", "system"}:
                    raise _invalid("unsupported Anthropic message role")
                content = message.get("content")
                if isinstance(content, str):
                    state.text(role, [content])
                else:
                    state.blocks(role, _list(content, "Anthropic message content"), "anthropic")
    if len(state.messages) == start:
        raise _invalid("conversation must not be empty")
    return state.messages
