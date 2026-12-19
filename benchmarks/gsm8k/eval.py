"""Proposed GSM8K preset. Pass the pinned gsm8k import and model references."""


def evaluation(dataset, version, models):
    return {
        "dataset": dataset,
        "dataset_version": version,
        "models": models,
        "samples": 1,
        "temperature": 0.0,
        "max_tokens": 1024,
    }
