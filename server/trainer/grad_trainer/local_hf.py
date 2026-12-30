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
            record, reason = parse_row(row)
            if record is None:
                raise SourceUnavailableError(f"Cannot import {location}: {reason}.")
            print(json.dumps(record, allow_nan=False, separators=(",", ":")))
    except SourceUnavailableError as exc:
        # Only a final JSON string on failure is a diagnostic. Never forward process logs.
        print(json.dumps(str(exc)[:1024]))
        raise SystemExit(1) from None
