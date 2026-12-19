"""One coefficient per answer token before PPO clipping. No model or GPU required."""

import tomllib
from pathlib import Path
from statistics import fmean, pstdev


def coefficients(rewards, lengths, variant, budget):
    scale = max(pstdev(rewards), 1e-6) if variant["standardize"] else 1
    mean = fmean(rewards)
    fixed = variant["divisor"] == "Token budget"
    return [
        (reward - mean) / scale / len(rewards) / (budget if fixed else length)
        for reward, length in zip(rewards, lengths, strict=True)
    ]


if __name__ == "__main__":
    project = tomllib.loads(Path(__file__).with_name("project.toml").read_text())
    for arm in project["variant"]:
        print(arm["name"], coefficients([1, 0], [128, 512], arm, project["max_tokens"]))
