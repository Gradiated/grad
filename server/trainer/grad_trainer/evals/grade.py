"""Line-oriented bridge to the SDK and trainer's deterministic graders.

Rust starts this module once per evaluation in an isolated Python interpreter.
Each request contains a validator name, generated text and optional reference.
No customer code or arbitrary module names are accepted.
"""

import json
import sys

sys.path.insert(0, sys.argv[1])

from graders.sdk import ifeval_score, math_equivalence_matches
from graders.trainer import ANSWER_VALIDATORS, answer_reference, choice_matches, final_number_matches

CHECKS = {
    "choice": choice_matches,
    "final_number": final_number_matches,
    "math_equivalence": math_equivalence_matches,
    "ifeval": ifeval_score,
}

if "--ready" in sys.argv[2:]:
    print("ready", flush=True)

for line in sys.stdin:
    try:
        name, output, reference = json.loads(line)
        if name in ANSWER_VALIDATORS:
            # Raw score-mode completions can start inside a prompt-opened block,
            # just like their references. Grade only the answer on both sides.
            reference = answer_reference(reference) if reference else None
            output = answer_reference(output)
        if name in ANSWER_VALIDATORS and (not reference or output is None):
            reply = "0.0"
        else:
            reply = json.dumps(float(CHECKS[name](output, reference)), allow_nan=False)
    except Exception:
        # Keep the protocol aligned without echoing the row or exception.
        reply = "null"
    print(reply, flush=True)
