"""Stream public Hub records to the local workspace using the hosted reader."""

import json
import sys

from .errors import SourceUnavailableError
from .sources import hf_rows


def main() -> None:
    source = json.load(sys.stdin)
    try:
        for index, (_, record, _) in enumerate(hf_rows(source)):
            if index >= 200_000:
                raise SourceUnavailableError("Local imports support 200,000 records. Use --limit to import fewer.")
            print(json.dumps(record, allow_nan=False, separators=(",", ":")))
    except SourceUnavailableError as exc:
        # Only a final JSON string on failure is a diagnostic. Never forward process logs.
        print(json.dumps(str(exc)[:1024]))
        raise SystemExit(1) from None
