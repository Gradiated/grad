"""Stream public Hub records to the local workspace using the hosted reader."""

import json
import sys

from .errors import SourceUnavailableError
from .import_runner import parse_row
from .sources import hf_rows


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

    # Compare without changing the saved prompt. Grad renders adjacent text parts without separators.
    turns = []
    for turn in explicit:
        if not isinstance(turn, dict):
            return False
        content = turn.get("content")
        if isinstance(content, list):
            if not all(isinstance(part, dict) and part.get("type") != "image_url"
                       and isinstance(part.get("text"), str) for part in content):
                return False
            turn = {**turn, "content": "".join(part["text"] for part in content)}
        turns.append(turn)

    return turns == [{"role": "user", "content": prompt}] or (bool(messages) and turns == messages)


def main() -> None:
    source = json.load(sys.stdin)
    try:
        for index, (location, row, _) in enumerate(hf_rows(source, scope_ids_by_config=True)):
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
