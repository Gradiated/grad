"""Each row supplies ordinary keyword arguments to train()."""

variants = {
    "grpo": {"standardize": True, "fixed_length": False},
    "fixed-length": {"standardize": True, "fixed_length": True},
    "center-only": {"standardize": False, "fixed_length": False},
    "dr-grpo": {"standardize": False, "fixed_length": True},
}


def group_sizes():
    from paper_runtime import run
    from train import train
    from training import Sampling

    return run(
        train,
        runs={
            f"group-{size}": {"sampling": Sampling(group_size=size)}
            for size in (4, 8, 16)
        },
    )


if __name__ == "__main__":
    group_sizes()
