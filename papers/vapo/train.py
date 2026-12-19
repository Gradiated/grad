"""Small actor-critic example. Learn prefix values with a tabular critic."""

from collections import defaultdict
from hashlib import blake2b

import grad

if __package__:
    from .training import DEFAULT_SAMPLING, rl
else:
    from training import DEFAULT_SAMPLING, rl


def objective(groups, values):
    batch = []
    targets = defaultdict(list)
    for group in groups:
        for response in group:
            if response.failed:
                continue
            if len(response.segments) != 1:
                raise ValueError("This example needs single-segment responses")
            (datum,) = grad.Datum.from_trajectory(response)
            positions = [i for i, w in enumerate(datum.weights) if w]
            # Back up the terminal reward with a length-dependent GAE trace.
            decay = 1 - 1 / max(1, len(positions))
            next_value, trace = 0.0, 0.0
            state = blake2b(digest_size=16)
            prefixes = {}
            for i, token in enumerate(datum.tokens):
                if datum.weights[i]:
                    prefixes[i] = state.digest()
                state.update(int(token).to_bytes(4, "little"))
            for i in reversed(positions):
                prefix = prefixes[i]
                v = values.get(prefix, 0.5)
                reward = response.reward if i == positions[-1] else 0
                trace = reward + next_value - v + decay * trace
                datum.advantages[i] = trace
                targets[prefix].append(response.reward)
                next_value = v
            if positions:
                batch.append(datum)
    # Freeze the critic within each batch so ordering cannot affect advantages.
    for prefix, samples in targets.items():
        values[prefix] = sum(samples) / len(samples)
    return batch, grad.losses.PPO(clip_low=0.2, clip_high=0.28)


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    values = {}
    rl(
        trainer,
        env,
        tasks,
        steps,
        sampling,
        lambda groups: objective(groups, values),
        revisit=True,
    )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
