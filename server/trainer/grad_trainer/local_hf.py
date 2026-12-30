"""Stream public Hub records to the local workspace using the hosted reader."""

import json
import sys

from .errors import SourceUnavailableError
from .import_runner import parse_row
from .sources import hf_rows


def main() -> None:
    source = json.load(sys.stdin)
    try:
        for index, (location, row, _) in enumerate(hf_rows(source, scope_ids_by_config=True)):
            if index >= 200_000:
                raise SourceUnavailableError("Local imports support 200,000 records. Use --limit to import fewer.")
            if isinstance(row.get("input"), str) and isinstance(row.get("output"), str):
                prompt = row.pop("input")
                completion = row.pop("output")
                if not row.get("messages") and row.get("prompt") is None and row.get("completion") is None:
                    row["prompt"] = prompt
                    row["completion"] = completion
            record, reason = parse_row(row, "grad_trajectories")
            if record is None:
                # On success, JSON strings are skipped-row diagnostics and objects are records.
                print(json.dumps(f"{location}: {reason}"))
                continue
            try:
                encoded = json.dumps(record, allow_nan=False, separators=(",", ":"))
            except (TypeError, ValueError) as exc:
                raise SourceUnavailableError(f"{location}: cannot encode record as JSON.") from exc
            print(encoded)
    except SourceUnavailableError as exc:
        print("ERROR " + json.dumps(str(exc)[:1024]))
        raise SystemExit(1) from None
