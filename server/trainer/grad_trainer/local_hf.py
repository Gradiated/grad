"""Stream public Hub records to the local workspace using the hosted reader."""

import json
import sys

from .errors import SourceUnavailableError
from .import_runner import parse_row
from .sources import hf_rows, ignored_columns_note


def _has_turn_content(turn: dict) -> bool:
    content = turn.get("content")
    if isinstance(content, str):
        content = content.strip()
    return bool(content or any(value for key, value in turn.items() if key not in ("role", "content")))


def _matches_text_prompt(explicit: object, prompt: str, messages: list[dict]) -> bool:
    if isinstance(explicit, str):
        return explicit == prompt
    if not isinstance(explicit, list):
        return False

    if not explicit or not all(isinstance(turn, dict) for turn in explicit):
        return False

    turns = [dict(turn) for turn in explicit]
    for turn in turns:
        if turn.get("tool_calls") == []:
            del turn["tool_calls"]

    if turns == messages:
        return True

    # Gemma joins the leading system message before trimming, but trims other parts separately.
    for index, turn in enumerate(turns):
        content = turn.get("content")
        if not isinstance(content, list):
            continue
        if not all(
            isinstance(part, dict) and part.get("type", "text") in ("text", "input_text")
            and isinstance(part.get("text"), str)
            for part in content
        ):
            return False
        text = "".join(part["text"] for part in content)
        leading_system = index == 0 and turn.get("role") == "system"
        if not leading_system and text.strip() != "".join(part["text"].strip() for part in content):
            return False
        turn["content"] = text

    return turns == [{"role": "user", "content": prompt}] or turns == messages


def main() -> None:
    source = json.load(sys.stdin)
    ignored_columns: set[str] = set()
    try:
        for index, (location, row, _) in enumerate(
            hf_rows(source, scope_ids_by_config=True, ignored_columns=ignored_columns)
        ):
            if index >= 200_000:
                raise SourceUnavailableError("Local imports support 200,000 records. Use --limit to import fewer.")
            record, reason = parse_row(row, "grad_trajectories")
            if record is None:
                # On success, JSON strings are skipped-row diagnostics and objects are records.
                print(json.dumps(f"{location}: {reason}"))
                continue
            if isinstance(record.get("input"), str) and isinstance(record.get("output"), str):
                prompt = record.pop("input")
                completion = record.pop("output")
                messages = record.get("messages", [])
                has_chat = any(_has_turn_content(turn) for turn in messages)
                same_prompt = _matches_text_prompt(record.get("prompt", prompt), prompt, messages if has_chat else [])
                if not has_chat:
                    record.pop("messages", None)
                    if same_prompt:
                        record.setdefault("prompt", prompt)
                        if completion.strip():
                            record.setdefault("completion", completion)
                elif (
                    same_prompt
                    and completion.strip()
                    and "expected_output" not in record
                    and "completion" not in record
                    and not any(turn.get("role") == "assistant" for turn in messages)
                    and messages[-1].get("role") == "user"
                    and messages[-1].get("content") == prompt
                ):
                    record["expected_output"] = completion
            try:
                encoded = json.dumps(record, allow_nan=False, separators=(",", ":"))
            except (TypeError, ValueError) as exc:
                raise SourceUnavailableError(f"{location}: cannot encode record as JSON.") from exc
            print(encoded)
    except SourceUnavailableError as exc:
        print("ERROR " + json.dumps(str(exc)[:1024]))
        raise SystemExit(1) from None
    if ignored_columns:
        # Tagged like a fatal error, so it isn't counted as a skipped row.
        print("WARNING " + json.dumps(ignored_columns_note(ignored_columns)[:1024]))
