"""Offline PyTorch SFT calibration with no user examples, updates or checkpoints."""
from pathlib import Path
import math
import statistics
import sys
import tempfile
import time

from .config import parse_train_spec
from .local_plan import Measurements
from .gpu import is_out_of_memory


def _measure(step, length):
    """Stop at the first allocation failure. A failed step may leave partial gradients."""
    step(length)
    budgets = [length * count for count in (1, 2, 4)]
    trials = {}
    for tokens in budgets + budgets[::-1]:
        try:
            seconds = step(tokens)
        except (RuntimeError, MemoryError) as exc:
            if not isinstance(exc, MemoryError) and not is_out_of_memory(exc):
                raise
            trials.pop(tokens, None)
            if not trials:
                raise
            print(f"Insufficient memory at {tokens} tokens. Keeping completed trials.", file=sys.stderr)
            break
        trials.setdefault(tokens, []).append(seconds)
        print(f"{tokens} tokens per micro-batch · {seconds:.2f}s per step", file=sys.stderr, flush=True)
    return trials


def calibrate(args, device):
    from .recipes.sft import SFTTask

    config = args["resolved"]["resolved_config"]
    samples = Measurements(args, device, config)
    with tempfile.TemporaryDirectory() as work:
        task = SFTTask(parse_train_spec("sft", config), args["records"], [], Path(work))
        indices = list(range(task.num_train_items()))
        length = max(map(task.item_tokens, indices))

        def step(tokens):
            task.engine.micro_batch_tokens = tokens
            start = time.perf_counter()
            # train_step reads loss and grad norm back to the host, synchronizing device work.
            result = task.train_step(indices, lr=0.0)
            if not math.isfinite(result["loss"]):
                raise ValueError("Non-finite training loss during calibration.")
            return time.perf_counter() - start

        try:
            trials = _measure(step, length)
        finally:
            task.close()
        medians = {tokens: statistics.median(times) for tokens, times in trials.items()}
        # Prefer lower peak memory if elapsed times are within five percent.
        winner = min(n for n, t in medians.items() if t <= 1.05 * min(medians.values()))
        if not samples.save("calibration", winner):
            raise ValueError("Unable to save the local training calibration.")
        return dict(model=config["model"], device=device.id, micro_batch_tokens=winner, step_seconds=trials)
