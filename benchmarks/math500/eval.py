"""Proposed MATH500 preset. Pass the pinned math500 import and model references."""


def evaluation(dataset, version, models):
    return {
        "dataset": dataset,
        "dataset_version": version,
        "models": models,
        "samples": 1,
        "temperature": 0.0,
        "max_tokens": 1024,
    }
