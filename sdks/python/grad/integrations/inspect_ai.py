"""``inspect-ai`` model provider integration for ``grad``.

Run ``inspect eval`` against a live :class:`grad.Snapshot`, a :class:`grad.Trainer`, or any
deployed OpenAI-compatible ``grad`` endpoint (:class:`grad.policies.OpenAI`)::

    from inspect_ai import eval
    from grad.integrations.inspect_ai import grad_model

    with trainer.snapshot() as snap:
        eval(my_task, model=grad_model(snap))

``inspect-ai`` is an optional extra (``pip install 'grad-sdk[inspect]'``); importing this
module requires no extra dependencies.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from .. import policies
from .._errors import GradError
from ..recipes import _thinking
from ..trainers import LONG_POLL_S, SAMPLE_DEADLINE_S, Sample, Snapshot, Trainer, _values

__all__ = ["GradInspectModel", "grad_model", "register_inspect_modelapi"]

_INSTALL_HINT = "inspect-ai is required for grad.integrations.inspect_ai. Install with: pip install 'grad-sdk[inspect]'"


def _require_inspect_ai() -> Any:
    try:
        return importlib.import_module("inspect_ai.model")
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc


def _optional_inspect_module(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


_inspect_model_mod: Any = None
_ModelAPIBase: type[Any] = object
try:
    _inspect_model_mod = importlib.import_module("inspect_ai.model")
    _ModelAPIBase = getattr(_inspect_model_mod, "ModelAPI", object)
except ImportError:
    pass


# ----------------------------------------------------------------- translation helpers


def _extract_inspect_content(content: Any) -> tuple[str, str]:
    """Return ``(text, reasoning)`` from an inspect-ai message ``content``."""
    if content is None:
        return "", ""
    if isinstance(content, str):
        return content, ""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    if isinstance(content, Sequence):
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
                continue
            ptype = part.get("type") if isinstance(part, Mapping) else getattr(part, "type", None)
            if ptype == "reasoning":
                val = part.get("reasoning") if isinstance(part, Mapping) else getattr(part, "reasoning", None)
                if isinstance(val, str) and val:
                    reasoning_parts.append(val)
            else:
                val = part.get("text") if isinstance(part, Mapping) else getattr(part, "text", None)
                if isinstance(val, str):
                    text_parts.append(val)
    else:
        text_parts.append(str(content))
    return "".join(text_parts), "\n".join(reasoning_parts)


def _inspect_tool_call_to_openai(tc: Any) -> dict[str, Any]:
    if isinstance(tc, Mapping):
        tc_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
        fn_name = str(tc.get("function") or "")
        args = tc.get("arguments", {})
        tc_type = str(tc.get("type") or "function")
    else:
        tc_id = str(getattr(tc, "id", None) or f"call_{uuid.uuid4().hex[:12]}")
        fn_name = str(getattr(tc, "function", "") or "")
        args = getattr(tc, "arguments", {})
        tc_type = str(getattr(tc, "type", None) or "function")
    args_str = args if isinstance(args, str) else json.dumps(args if args is not None else {}, sort_keys=True)
    return {
        "id": tc_id,
        "type": tc_type,
        "function": {"name": fn_name, "arguments": args_str},
    }


def _inspect_messages_to_grad(messages: Sequence[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", "user"))
        raw_content = msg.get("content") if isinstance(msg, Mapping) else getattr(msg, "content", "")
        text, reasoning = _extract_inspect_content(raw_content)
        if role == "tool":
            error = msg.get("error") if isinstance(msg, Mapping) else getattr(msg, "error", None)
            if not text and error is not None:
                err_msg = error.get("message") if isinstance(error, Mapping) else getattr(error, "message", str(error))
                text = f"Error: {err_msg}"
            tool_call_id = msg.get("tool_call_id") if isinstance(msg, Mapping) else getattr(msg, "tool_call_id", None)
            entry: dict[str, Any] = {"role": "tool", "content": text}
            if tool_call_id is not None:
                entry["tool_call_id"] = str(tool_call_id)
            out.append(entry)
        elif role == "assistant":
            entry = {"role": "assistant", "content": text}
            if reasoning:
                entry["reasoning_content"] = reasoning
            raw_calls = msg.get("tool_calls") if isinstance(msg, Mapping) else getattr(msg, "tool_calls", None)
            if raw_calls:
                entry["tool_calls"] = [_inspect_tool_call_to_openai(tc) for tc in raw_calls]
            out.append(entry)
        else:
            out.append({"role": role, "content": text})
    return out


def _schema_from_param(param: Any) -> dict[str, Any]:
    if isinstance(param, Mapping):
        return dict(param)
    dump = getattr(param, "model_dump", None)
    if callable(dump):
        try:
            dumped = dump(exclude_none=True)
            if isinstance(dumped, Mapping):
                return dict(dumped)
        except TypeError:
            dumped = dump()
            if isinstance(dumped, Mapping):
                return dict(dumped)
    out: dict[str, Any] = {}
    for attr in ("type", "description", "enum", "default", "items", "properties", "required", "additionalProperties"):
        val = getattr(param, attr, None)
        if val is not None:
            if attr == "properties" and isinstance(val, Mapping):
                out[attr] = {str(k): _schema_from_param(v) for k, v in val.items()}
            elif attr == "items":
                out[attr] = _schema_from_param(val)
            else:
                out[attr] = val
    return out


def _forced_tool_name(tool_choice: Any) -> str | None:
    if tool_choice is None or isinstance(tool_choice, str):
        return None
    if isinstance(tool_choice, Mapping):
        name = tool_choice.get("name")
        return str(name) if isinstance(name, str) and name else None
    name = getattr(tool_choice, "name", None)
    return str(name) if isinstance(name, str) and name else None


def _inspect_tools_to_grad(tools: Sequence[Any], tool_choice: Any) -> list[dict[str, Any]] | None:
    if not tools or tool_choice == "none":
        return None
    forced = _forced_tool_name(tool_choice)
    out: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, Mapping):
            name = str(tool.get("name") or "")
            desc = str(tool.get("description") or "")
            params = tool.get("parameters")
        else:
            name = str(getattr(tool, "name", "") or "")
            desc = str(getattr(tool, "description", "") or "")
            params = getattr(tool, "parameters", None)
        if forced is not None and name != forced:
            continue
        schema = _schema_from_param(params) if params is not None else {"type": "object", "properties": {}}
        if "type" not in schema:
            schema["type"] = "object"
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": schema,
                },
            }
        )
    return out or None


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, Mapping):
                return dict(decoded)
            return {"_value": decoded}
        except ValueError:
            return {"_raw": raw}
    return {}


def _inspect_tool_call_cls(model_mod: Any) -> Any:
    tool_mod = _optional_inspect_module("inspect_ai.tool")
    cls = getattr(tool_mod, "ToolCall", None) if tool_mod is not None else None
    if cls is None:
        cls = getattr(model_mod, "ToolCall", None)
    return cls


def _map_stop_reason(finish_reason: str | None, has_tool_calls: bool) -> str:
    reason = str(finish_reason or "stop")
    if reason == "length":
        return "max_tokens"
    if reason == "context_full":
        return "model_length"
    if has_tool_calls and reason == "stop":
        return "tool_calls"
    if reason in ("stop", "max_tokens", "model_length", "tool_calls", "content_filter"):
        return reason
    return "unknown"


def _build_assistant_message(model_mod: Any, msg: Mapping[str, Any], *, model_name: str) -> tuple[Any, bool]:
    text = str(msg.get("content") or "")
    reasoning = msg.get("reasoning_content")
    content_mod = _optional_inspect_module("inspect_ai.content")
    content_reasoning_cls = getattr(model_mod, "ContentReasoning", None) or (getattr(content_mod, "ContentReasoning", None) if content_mod is not None else None)
    content_text_cls = getattr(model_mod, "ContentText", None) or (getattr(content_mod, "ContentText", None) if content_mod is not None else None)
    content: Any
    if isinstance(reasoning, str) and reasoning and content_reasoning_cls is not None and (not text or content_text_cls is not None):
        content = [content_reasoning_cls(reasoning=reasoning)]
        if text and content_text_cls is not None:
            content.append(content_text_cls(text=text))
    else:
        content = text

    raw_calls = msg.get("tool_calls") or []
    tc_cls = _inspect_tool_call_cls(model_mod)
    tool_calls: list[Any] | None = None
    if raw_calls:
        tool_calls = []
        for raw in raw_calls:
            fn = raw.get("function") or {}
            tc_id = str(raw.get("id") or f"call_{uuid.uuid4().hex[:12]}")
            fn_name = str(fn.get("name") or "")
            args = _parse_tool_args(fn.get("arguments"))
            if tc_cls is not None:
                tool_calls.append(tc_cls(id=tc_id, function=fn_name, arguments=args, type="function"))
            else:
                tool_calls.append({"id": tc_id, "function": fn_name, "arguments": args, "type": "function"})

    assistant_cls = getattr(model_mod, "ChatMessageAssistant")
    kwargs: dict[str, Any] = {"content": content, "model": model_name}
    if tool_calls:
        kwargs["tool_calls"] = tool_calls
    try:
        assistant_msg = assistant_cls(**kwargs)
    except TypeError:
        kwargs.pop("model", None)
        assistant_msg = assistant_cls(**kwargs)
    return assistant_msg, bool(tool_calls)


def _sample_to_message(sample: Sample) -> dict[str, Any]:
    if not sample.parsed:
        return {"role": "assistant", "content": sample.text}
    if isinstance(sample.message, Mapping):
        return dict(sample.message)
    return {"role": "assistant", "content": sample.text}


# -------------------------------------------------------------------------- ModelAPI


class GradInspectModel(_ModelAPIBase):  # type: ignore[misc]
    """``inspect-ai`` :class:`ModelAPI` backed by a ``grad`` Snapshot, Trainer, or policy.

    Pass one of:
    - ``snapshot=snap`` (:class:`grad.Snapshot`)
    - ``trainer=trainer`` (:class:`grad.Trainer`)
    - ``policy=policies.OpenAI(...)`` (any ``grad`` policy with ``.turn()``)
    - ``base_url=...`` (and optional ``api_key=...``) to construct ``policies.OpenAI``
    - ``model_name="trn_..."`` (with optional ``client=Grad()``) to resolve a live trainer by id
    """

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_vars: Sequence[str] = (),
        config: Any = None,
        *,
        snapshot: Snapshot | None = None,
        trainer: Trainer | None = None,
        policy: Any = None,
        client: Any = None,
        thinking: Any = None,
        max_connections: int = 32,
        **model_args: Any,
    ) -> None:
        model_mod = _require_inspect_ai()
        if config is None:
            gen_cfg_cls = getattr(model_mod, "GenerateConfig", None)
            config = gen_cfg_cls() if gen_cfg_cls is not None else None
        if _ModelAPIBase is not object and issubclass(type(self), _ModelAPIBase):
            super().__init__(
                model_name=model_name,
                base_url=base_url,
                api_key=api_key,
                api_key_vars=list(api_key_vars),
                config=config,
            )
        else:
            self.model_name = model_name
            self.base_url = base_url
            self.api_key = api_key
            self.config = config
        self._model_args = dict(model_args)
        self._thinking: str | None = _thinking(thinking) if thinking is not None else None
        self._max_connections = max(1, int(max_connections))
        self._owns_policy = False
        self._snapshot: Snapshot | None = snapshot
        self._trainer: Trainer | None = trainer
        self._policy: Any = policy

        if self._snapshot is None and self._trainer is None and self._policy is None:
            if base_url:
                self._policy = policies.OpenAI(model_name, base_url=base_url, api_key=api_key)
                self._owns_policy = True
            elif model_name.startswith("trn_"):
                from ..client import Grad

                grad_client = client if client is not None else Grad()
                handle = grad_client.trainers.get(model_name)
                if not isinstance(handle, Trainer):
                    raise ValueError("Inspect requires a language model trainer.")
                self._trainer = handle
            else:
                raise ValueError(
                    "GradInspectModel requires snapshot=, trainer=, policy=, base_url=, "
                    "or a trainer id model_name ('trn_...')."
                )

    def max_connections(self) -> int:
        return self._max_connections

    def close(self) -> None:
        if self._owns_policy and self._policy is not None:
            close_fn = getattr(self._policy, "close", None)
            if callable(close_fn):
                close_fn()
            self._owns_policy = False

    async def aclose(self) -> None:
        self.close()

    def _generate_policy_sync(
        self,
        messages: list[dict[str, Any]],
        grad_tools: list[dict[str, Any]] | None,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int | None,
        num_choices: int,
    ) -> tuple[list[tuple[dict[str, Any], str]], int, int]:
        assert self._policy is not None
        entries: list[tuple[dict[str, Any], str]] = []
        prompt_tokens = 0
        completion_tokens = 0
        for idx in range(num_choices):
            req = policies.TurnRequest(
                messages=messages,
                tools=grad_tools,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=None if seed is None else seed + idx,
                thinking=self._thinking,
            )
            turn_res = self._policy.turn(req)
            msg = dict(turn_res.message) if getattr(turn_res, "parsed", True) and isinstance(turn_res.message, Mapping) else {"role": "assistant", "content": str(getattr(turn_res, "text", "") or "")}
            entries.append((msg, str(turn_res.finish_reason or "stop")))
            prompt_tokens += int(turn_res.usage.get("prompt_tokens") or 0)
            completion_tokens += int(turn_res.usage.get("completion_tokens") or 0)
        return entries, prompt_tokens, completion_tokens

    async def _generate_target(
        self,
        messages: list[dict[str, Any]],
        grad_tools: list[dict[str, Any]] | None,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int | None,
        stop_seqs: list[str] | None,
        seed: int | None,
        num_choices: int,
    ) -> tuple[list[tuple[dict[str, Any], str]], int, int]:
        prompt: dict[str, Any] = {"messages": messages}
        if grad_tools:
            prompt["tools"] = grad_tools
        if self._thinking is not None:
            prompt["thinking"] = self._thinking
        target: Snapshot | Trainer = self._snapshot if self._snapshot is not None else self._trainer  # type: ignore[assignment]
        sample_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "num_samples": num_choices,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop_seqs,
            "seed": seed,
        }
        if top_k is not None:
            sample_kwargs["top_k"] = top_k
        fut = await asyncio.to_thread(lambda: target.sample(prompt, **sample_kwargs))
        timeout = SAMPLE_DEADLINE_S + LONG_POLL_S
        if hasattr(fut, "__await__"):
            out = await asyncio.wait_for(fut, timeout=timeout)
        else:
            out = await asyncio.to_thread(fut.result, timeout=timeout)
        if not out.results:
            raise GradError("Trainer sample op returned no results.", code="invalid_result")
        res = out.results[0]
        prompt_tokens = len(_values(res.prompt_tokens))
        completion_tokens = 0
        entries: list[tuple[dict[str, Any], str]] = []
        for smp in res.samples:
            completion_tokens += len(_values(smp.tokens))
            entries.append((_sample_to_message(smp), str(smp.finish_reason or "stop")))
        return entries, prompt_tokens, completion_tokens

    async def generate(
        self,
        input: Sequence[Any],
        tools: Sequence[Any],
        tool_choice: Any,
        config: Any,
    ) -> Any:
        model_mod = _require_inspect_ai()
        messages = _inspect_messages_to_grad(input)
        grad_tools = _inspect_tools_to_grad(tools, tool_choice)

        max_tokens = int(getattr(config, "max_tokens", None) or 1024)
        temp_val = getattr(config, "temperature", None)
        temperature = 1.0 if temp_val is None else float(temp_val)
        top_p_val = getattr(config, "top_p", None)
        top_p = 1.0 if top_p_val is None else float(top_p_val)
        top_k_val = getattr(config, "top_k", None)
        top_k = None if top_k_val is None else int(top_k_val)
        raw_stop = getattr(config, "stop_seqs", None)
        stop_seqs = [str(s) for s in raw_stop] if raw_stop else None
        seed_val = getattr(config, "seed", None)
        seed = None if seed_val is None else int(seed_val)
        num_choices = max(1, int(getattr(config, "num_choices", None) or 1))

        if self._snapshot is not None or self._trainer is not None:
            entries, prompt_tokens, completion_tokens = await self._generate_target(
                messages,
                grad_tools,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_seqs=stop_seqs,
                seed=seed,
                num_choices=num_choices,
            )
        else:
            entries, prompt_tokens, completion_tokens = await asyncio.to_thread(
                self._generate_policy_sync,
                messages,
                grad_tools,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                num_choices=num_choices,
            )

        choice_cls = getattr(model_mod, "ChatCompletionChoice")
        usage_cls = getattr(model_mod, "ModelUsage")
        output_cls = getattr(model_mod, "ModelOutput")

        choices = []
        for msg, finish_reason in entries:
            assistant_msg, has_tool_calls = _build_assistant_message(model_mod, msg, model_name=self.model_name)
            stop_reason = _map_stop_reason(finish_reason, has_tool_calls)
            choices.append(choice_cls(message=assistant_msg, stop_reason=stop_reason))

        usage = usage_cls(
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return output_cls(model=self.model_name, choices=choices, usage=usage)


def grad_model(
    target: Any = None,
    *,
    model_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    client: Any = None,
    config: Any = None,
    thinking: Any = None,
    max_connections: int = 32,
    **model_args: Any,
) -> Any:
    """Build an ``inspect_ai.model.Model`` backed by a ``grad`` Snapshot, Trainer, or policy.

    Examples::

        model = grad_model(snapshot)
        model = grad_model(trainer)
        model = grad_model(policies.OpenAI("my-lora@latest", base_url=URL, api_key=KEY))
        model = grad_model("my-lora@latest", base_url=URL, api_key=KEY)
    """
    model_mod = _require_inspect_ai()
    snapshot: Snapshot | None = None
    trainer: Trainer | None = None
    policy: Any = None
    resolved_name = model_name

    if isinstance(target, Snapshot):
        snapshot = target
        resolved_name = resolved_name or target.label
    elif isinstance(target, Trainer):
        trainer = target
        resolved_name = resolved_name or target.model or target.id
    elif isinstance(target, str):
        resolved_name = resolved_name or target
    elif target is not None and callable(getattr(target, "turn", None)):
        policy = target
        resolved_name = resolved_name or str(getattr(target, "model", None) or getattr(target, "label", "grad"))
    elif target is not None:
        raise TypeError(
            f"grad_model target must be a Snapshot, Trainer, policy, or model name string, got {type(target).__name__}."
        )

    if not resolved_name:
        raise ValueError("Pass a Snapshot, Trainer, policy, or model_name=.")

    gen_cfg = config if config is not None else getattr(model_mod, "GenerateConfig")()
    api = GradInspectModel(
        model_name=resolved_name,
        base_url=base_url,
        api_key=api_key,
        config=gen_cfg,
        snapshot=snapshot,
        trainer=trainer,
        policy=policy,
        client=client,
        thinking=thinking,
        max_connections=max_connections,
        **model_args,
    )
    return getattr(model_mod, "Model")(api=api, config=gen_cfg)


def register_inspect_modelapi() -> Any:
    """Register the ``grad`` provider with ``inspect_ai`` (``@modelapi(name="grad")``)."""
    model_mod = _require_inspect_ai()
    modelapi_dec = getattr(model_mod, "modelapi", None)
    if modelapi_dec is None:
        return GradInspectModel

    def _grad_provider() -> type[Any]:
        return GradInspectModel

    return modelapi_dec(name="grad")(_grad_provider)


if _inspect_model_mod is not None and getattr(_inspect_model_mod, "modelapi", None) is not None:  # pragma: no cover
    register_inspect_modelapi()
