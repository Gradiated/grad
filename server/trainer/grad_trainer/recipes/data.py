"""Record-shape helpers shared by recipes (no torch)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Iterator, Sequence

from ..errors import RecipeDataError

TRAJECTORY_SCHEMA = "grad.trajectory/1"

# (prompt, chosen, rejected, record or group id)
Pair = tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str]


def record_id(rec: dict[str, Any], index: int) -> str:
    value = rec.get("id")
    return str(value) if value is not None else f"row:{index}"


def as_messages(value: Any, default_role: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, str):
        return [{"role": default_role, "content": value}]
    if isinstance(value, dict):
        if "role" in value:
            return [dict(value)]
        if isinstance(value.get("content"), str):
            return [{"role": default_role, "content": value["content"]}]
        if isinstance(value.get("messages"), list):
            return as_messages(value["messages"], default_role)
        raise RecipeDataError(f"Can't read messages from {sorted(value)}.")
    if isinstance(value, list):
        out: list[dict[str, Any]] = []
        for item in value:
            out.extend(as_messages(item, default_role))
        return out
    raise RecipeDataError(f"Can't read messages from a {type(value).__name__}.")


def trajectory_messages(rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(prompt messages, output turns) of a ``grad.trajectory/1`` record."""
    inp = rec.get("input") or {}
    out = rec.get("output") or {}
    prompt = as_messages(inp.get("messages") if isinstance(inp, dict) else inp, "user")
    turns = as_messages(out.get("turns", out.get("messages")) if isinstance(out, dict) else out, "assistant")
    return prompt, turns


def expected_turns(value: Any) -> list[dict[str, Any]]:
    """The assistant answer an ``expected_output`` stands for (a gold answer or a synced
    correction), or ``[]`` when it isn't one. A string, a number, a message, a list of messages
    or ``{"messages": [...]}`` map directly; a one-key object with a string value (LangSmith
    ``{"answer": ...}``, ``{"label": ...}``) is that string; any other object is its JSON, the
    way providers store a structured output."""
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [{"role": "assistant", "content": str(value)}]
    if isinstance(value, str):
        return [{"role": "assistant", "content": value}] if value.strip() else []
    if isinstance(value, dict):
        if "role" in value or isinstance(value.get("messages"), list) or isinstance(value.get("content"), str):
            turns = as_messages(value, "assistant")
        elif len(value) == 1 and isinstance(next(iter(value.values())), str):
            return expected_turns(next(iter(value.values())))
        elif not value:
            return []
        else:
            return [{"role": "assistant", "content": json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)}]
    elif isinstance(value, list):
        try:
            turns = as_messages(value, "assistant")
        except RecipeDataError:
            return []
    else:
        return []
    return turns if any(t.get("role") == "assistant" for t in turns) else []


def own_messages(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The conversation as logged, with the record's own answer: chat ``messages``,
    ``input.messages`` + ``output.turns``, or ``prompt`` + ``completion``."""
    if isinstance(rec.get("messages"), list) and rec["messages"]:
        return [dict(m) for m in rec["messages"]]
    inp = rec.get("input")
    if rec.get("schema") == TRAJECTORY_SCHEMA or (isinstance(inp, dict) and inp.get("messages")):
        prompt, turns = trajectory_messages(rec)
        return prompt + turns
    if rec.get("prompt") is not None:
        return as_messages(rec["prompt"], "user") + as_messages(rec.get("completion"), "assistant")
    return []


def split_answer(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(prompt, answer): the answer is the run of assistant turns that ends the conversation."""
    cut = len(messages)
    while cut and messages[cut - 1].get("role") == "assistant":
        cut -= 1
    return messages[:cut], messages[cut:]


def record_messages(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The conversation a record trains on. ``expected_output`` is used as the assistant
    completion only when the record has no assistant turn yet (for example ``prompt`` +
    ``expected_output`` or user-only ``messages`` + ``expected_output``); an existing
    assistant turn is never overwritten. Without a prompt, a record trains on nothing."""
    conversation = own_messages(rec)
    prompt, _ = split_answer(conversation)
    if not prompt:
        return []
    if any(m.get("role") == "assistant" for m in conversation):
        return conversation
    target = expected_turns(rec.get("expected_output"))
    return conversation + target if target else conversation


def scored_messages(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The answer a record's ``scores`` grade: its own answer, else its ``expected_output``."""
    conversation = own_messages(rec)
    return conversation if split_answer(conversation)[1] else record_messages(rec)


def prompt_messages(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The conversation up to (not including) the trailing assistant turns."""
    return split_answer(own_messages(rec))[0]


def common_prefix(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def _leading_system_turns(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for turn in messages:
        if turn.get("role") != "system":
            break
        out.append(turn)
    return out


def _strip_shared_prefix(
    prompt: list[dict[str, Any]],
    chosen: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Strip a shared conversation prefix from ``chosen``/``rejected`` when ``prompt`` or
    ``messages`` is also present (e.g. ``HuggingFaceH4/ultrafeedback_binarized``)."""
    shared = common_prefix(chosen, rejected)
    if shared > 0:
        if shared == len(chosen) or shared == len(rejected):
            while shared > 0 and chosen[shared - 1].get("role") == "assistant":
                shared -= 1
        prefix = chosen[:shared]
        rem_chosen = chosen[shared:]
        rem_rejected = rejected[shared:]
        starts_with_prompt = bool(prompt) and prefix[: len(prompt)] == prompt
        has_non_assistant = any(turn.get("role") != "assistant" for turn in prefix)
        if shared > 0 and rem_chosen and rem_rejected and (has_non_assistant or starts_with_prompt):
            leading_system = _leading_system_turns(prompt)
            if leading_system and not any(turn.get("role") == "system" for turn in prefix):
                prefix = leading_system + prefix
            return prefix, rem_chosen, rem_rejected
    if prompt and chosen[: len(prompt)] == prompt and rejected[: len(prompt)] == prompt:
        return prompt, chosen[len(prompt) :], rejected[len(prompt) :]
    return prompt, chosen, rejected


def _completion(value: Any) -> list[dict[str, Any]]:
    turns = as_messages(value, "assistant")
    for turn in turns:
        if turn.get("role") != "assistant":
            raise RecipeDataError("DPO completions must be assistant turns.")
    return turns


def extract_pairs(records: Iterable[dict[str, Any]]) -> tuple[list[Pair], int]:
    """Build (prompt, chosen, rejected, id) pairs. Returns pairs and the count of dropped rows."""
    dropped = [0]
    pairs = list(iter_pairs(records, dropped))
    return pairs, dropped[0]


def _has_text(value: object) -> bool:
    # Match Rust's trim, which excludes the ASCII information separators from whitespace.
    return isinstance(value, str) and not all(
        ch.isspace() and not "\x1c" <= ch <= "\x1f" for ch in value
    )


def _normalize_preference_text(turns: list[dict[str, Any]]) -> None:
    """Match the planner before comparing or rendering DPO text parts."""
    # as_messages copies the turn, but its content list still belongs to the source.
    for turn in turns:
        content = turn.get("content")
        if isinstance(content, list):
            turn["content"] = [
                {**part, "text": json.dumps(part["text"], ensure_ascii=False, sort_keys=True)}
                if isinstance(part, dict) and "text" in part and not isinstance(part["text"], str)
                else part
                for part in content
            ]


def _blank_response(turns: list[dict[str, Any]]) -> bool:
    # Match the planner on the completion, after stripping any shared prompt.
    for turn in turns:
        if turn.get("tool_calls") or _has_text(turn.get("reasoning_content")) or _has_text(turn.get("reasoning")):
            return False
        content = turn.get("content")
        if _has_text(content) or (isinstance(content, list) and any(
            isinstance(part, dict) and (part.get("type") == "image_url" or _has_text(part.get("text")))
            for part in content
        )):
            return False
    return True


def iter_pairs(
    records: Iterable[dict[str, Any]], dropped: list[int], *, rule_version: str = "auto@1"
) -> Iterator[Pair]:
    """Stream direct pairs and group trajectories, counting dropped rows in ``dropped[0]``.

    The DPO rule recorded in the plan decides whether blank responses are eligible.
    """
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    dpo_v5 = rule_version == "auto@5"

    def valid(pair: Pair) -> Pair | None:
        prompt, chosen, rejected, rid = pair
        # A blank side disqualifies the pair even if the other side still
        # contains a full conversation. Saved rules keep the old validation order.
        if dpo_v5 and (_blank_response(chosen) or _blank_response(rejected)):
            dropped[0] += 1
            return None
        chosen, rejected = _completion(chosen), _completion(rejected)
        if not prompt or not chosen or not rejected or chosen == rejected:
            dropped[0] += 1
            return None
        return prompt, chosen, rejected, rid

    for index, rec in enumerate(records):
        rid = record_id(rec, index)
        role, group = rec.get("role"), rec.get("group_id")
        if rec.get("schema") == TRAJECTORY_SCHEMA and role in ("chosen", "rejected") and group is not None:
            groups.setdefault(str(group), {"chosen": [], "rejected": []})[role].append(rec)
            continue
        chosen_raw, rejected_raw = rec.get("chosen"), rec.get("rejected")
        if chosen_raw is None or rejected_raw is None:
            dropped[0] += 1
            continue
        chosen = as_messages(chosen_raw, "assistant")
        rejected = as_messages(rejected_raw, "assistant")
        if dpo_v5:
            _normalize_preference_text(chosen)
            _normalize_preference_text(rejected)
        if rec.get("prompt") is not None or rec.get("messages"):
            history = rec["prompt"] if rec.get("prompt") is not None else rec["messages"]
            prompt = as_messages(history, "user")
            if dpo_v5:
                _normalize_preference_text(prompt)
            prompt, chosen, rejected = _strip_shared_prefix(prompt, chosen, rejected)
        else:
            shared = common_prefix(chosen, rejected)
            prompt, chosen, rejected = chosen[:shared], chosen[shared:], rejected[shared:]
        if (pair := valid((prompt, chosen, rejected, rid))) is not None:
            yield pair

    for group_id, sides in sorted(groups.items()):
        if len(sides["chosen"]) != 1 or not sides["rejected"]:
            dropped[0] += len(sides["chosen"]) + len(sides["rejected"])
            continue
        prompt, chosen = trajectory_messages(sides["chosen"][0])
        if dpo_v5:
            _normalize_preference_text(prompt)
            _normalize_preference_text(chosen)
        for rej in sides["rejected"]:
            rej_prompt, rejected = trajectory_messages(rej)
            if dpo_v5:
                _normalize_preference_text(rej_prompt)
                _normalize_preference_text(rejected)
            if rej_prompt != prompt:
                raise RecipeDataError(f"Preference group '{group_id}' has different prompts on each side.")
            if (pair := valid((prompt, chosen, rejected, group_id))) is not None:
                yield pair


def prompt_key(rec: dict[str, Any]) -> str:
    """A router record's prompt group: its ``group_id``, else a hash of its prompt messages.

    The Rust planner in core/src/records.rs computes the same key.
    """
    if rec.get("group_id") is not None:
        return str(rec["group_id"])
    canonical = json.dumps(prompt_messages(rec), sort_keys=True, ensure_ascii=False)
    return "prompt:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def with_prompt_groups(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every record a ``group_id`` (its prompt key), so a split keeps prompt groups whole."""
    return [rec if rec.get("group_id") is not None else {**rec, "group_id": prompt_key(rec)} for rec in records]


def prepare_router_records(records: Sequence[dict[str, Any]], strategy: str) -> list[dict[str, Any]]:
    """Assign prompt ``group_id``s and, under ``by_session``, normalize ``session_id`` per group.

    A prompt group must never be torn across train/eval. When every record in a prompt group
    that carries a non-empty ``session_id`` agrees on the same one (e.g. a multi-turn
    conversation id), all rows in that group share that ``session_id`` so the conversation stays
    on one side of the split. When a prompt group has no ``session_id`` or distinct per-row
    ``session_id``s (e.g. per-response ids), its ``session_id`` falls back to ``group_id``.

    Matches the Rust planner in ``core/src/records.rs``.
    """
    grouped = with_prompt_groups(records)
    if strategy != "by_session":
        return grouped
    group_sessions: dict[str, set[str]] = {}
    for rec in grouped:
        gid = str(rec["group_id"])
        sid = rec.get("session_id")
        if isinstance(sid, str) and sid:
            group_sessions.setdefault(gid, set()).add(sid)
    out: list[dict[str, Any]] = []
    for rec in grouped:
        gid = str(rec["group_id"])
        sids = group_sessions.get(gid)
        canonical_sid = next(iter(sids)) if sids and len(sids) == 1 else gid
        out.append(rec if rec.get("session_id") == canonical_sid else {**rec, "session_id": canonical_sid})
    return out
