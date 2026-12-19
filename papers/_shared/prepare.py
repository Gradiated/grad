# /// script
# requires-python = ">=3.11"
# dependencies = ["datasets==4.5.0"]
# ///
"""Write a training split to a new file. Never replace the fork's tasks implicitly."""

import argparse
import json
from itertools import islice
from pathlib import Path

# Only training splits are selectable. Record the revision separately from the benchmark.
SOURCES = {
    "limo": ("GAIR/LIMO", "b60f4462da9d927930b9c9bd43399cf875564416", None, "train"),
    "gpt4": (
        "vicgalle/alpaca-gpt4",
        "f7e3ded725cb81e8e564e32feb12860f376f2b51",
        None,
        "train",
    ),
    "oasst": (
        "OpenAssistant/oasst1",
        "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        None,
        "train",
    ),
    "prm800k": (
        "trl-lib/prm800k",
        "80f9eb3db495dc550414291c9c21359dd8c35efc",
        None,
        "train",
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main",
        "train",
    ),
    "ultrafeedback": (
        "HuggingFaceH4/ultrafeedback_binarized",
        "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        None,
        "train_prefs",
    ),
    "hh-helpful": (
        "Anthropic/hh-rlhf",
        "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa",
        None,
        "train",
    ),
    "alpaca": (
        "tatsu-lab/alpaca",
        "dce01c9b08f87459cf36a430d809084718273017",
        None,
        "train",
    ),
    "s1k": (
        "simplescaling/s1K",
        "278d72baaa2b887a7e76a70a0ae254a5a45536e4",
        None,
        "train",
    ),
    "ultrachat": (
        "HuggingFaceH4/ultrachat_200k",
        "8049631c405ae6576f93f445c6b8166f76f5505a",
        None,
        "train_sft",
    ),
    "tulu": (
        "allenai/tulu-3-sft-mixture",
        "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
        None,
        "train",
    ),
    "dolly": (
        "databricks/databricks-dolly-15k",
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        None,
        "train",
    ),
    "openthoughts": (
        "open-thoughts/OpenThoughts-114k",
        "bd093c3994fd54d2390985b66988ddf282a55eb6",
        None,
        "train",
    ),
}


def convert(source, row):
    if source == "limo":
        return {
            "prompt": row["question"],
            "rationale": row["solution"],
            "answer": row["answer"],
        }
    if source == "prm800k":
        return {
            "prompt": row["prompt"],
            "answer": "Yes" if row["labels"][-1] else "No",
            "rationale": "\n".join(row["completions"]),
            "verdict": True,
        }
    if source == "oasst":
        return {"prompt": row["parent"], "answer": row["text"]}
    if source == "gsm8k":
        rationale, answer = row["answer"].rsplit("####", 1)
        return {
            "prompt": row["question"],
            "answer": answer.strip().replace(",", ""),
            "rationale": rationale.strip(),
        }
    if source == "s1k":
        return {
            "prompt": row["question"],
            "rationale": row["thinking_trajectories"][0],
            "answer": row["attempt"],
        }
    if source == "hh-helpful":
        q, a = row["chosen"].rsplit("\n\nAssistant:", 1)
        other, b = row["rejected"].rsplit("\n\nAssistant:", 1)
        if q != other:
            return None
        return {"prompt": q.strip(), "answer": a.strip(), "rejected": b.strip()}
    if source == "ultrafeedback":
        a, b = row["chosen"], row["rejected"]
        if a[:-1] != b[:-1] or len(a) != 2:
            return None
        return {
            "prompt": a[0]["content"],
            "answer": a[-1]["content"],
            "rejected": b[-1]["content"],
            "score": row["score_chosen"],
        }
    if source in ("alpaca", "dolly", "gpt4"):
        context = row.get("input") or row.get("context") or ""
        return {
            "prompt": (row["instruction"] + "\n" + context).strip(),
            "answer": row.get("output") or row.get("response"),
            "category": row.get("category", "instruction"),
        }
    if source == "openthoughts":
        question, answer = row["conversations"][:2]
        return {"prompt": question["value"], "answer": answer["value"]}
    first, second = row["messages"][:2]
    if first["role"] == "user" and second["role"] == "assistant":
        return {"prompt": first["content"], "answer": second["content"]}


def messages(rows):
    roots = {}
    for row in rows:
        if row["deleted"]:
            continue
        if row["role"] == "prompter" and not row["parent_id"]:
            roots[row["message_id"]] = row["text"]
        elif row["role"] == "assistant" and row["parent_id"] in roots:
            yield {**row, "parent": roots[row["parent_id"]]}


def traces(repo, revision):
    # Iterate one Parquet batch at a time without Arrow prefetch on very long traces.
    from huggingface_hub import HfFileSystem
    from pyarrow.parquet import ParquetFile

    fs = HfFileSystem()
    for shard in range(6):
        path = f"datasets/{repo}@{revision}/data/train-{shard:05d}-of-00006.parquet"
        with fs.open(path, "rb") as f:
            for batch in ParquetFile(f).iter_batches(batch_size=16, use_threads=False):
                yield from batch.to_pylist()


def prepare(source, limit, output):
    import pyarrow
    from datasets import load_dataset

    pyarrow.set_io_thread_count(1)

    repo, revision, config, split = SOURCES[source]
    extra = {"data_dir": "helpful-base"} if source == "hh-helpful" else {}
    rows = (
        traces(repo, revision)
        if source == "openthoughts"
        else load_dataset(
            repo, config, revision=revision, split=split, streaming=True, **extra
        )
    )

    if source == "oasst":
        rows = messages(rows)

    def usable():
        for i, row in enumerate(rows):
            item = convert(source, row)
            if (
                not item
                or not item["prompt"].strip()
                or not item["answer"]
                or not item["answer"].strip()
            ):
                continue
            if "rejected" in item and (
                not item["rejected"].strip() or item["answer"] == item["rejected"]
            ):
                continue
            yield json.dumps(
                dict(**item, source=repo, revision=revision, split=split, index=i),
                ensure_ascii=False,
            )

    iterator = usable()
    try:
        records = list(islice(iterator, limit))
    finally:
        iterator.close()
    if not records:
        raise ValueError("No compatible records")
    with output.open("x", encoding="utf-8") as f:
        f.write("\n".join(records) + "\n")
    print(f"Wrote {len(records)} examples from {repo} ({split}) to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("train.jsonl"))
    args = parser.parse_args()
    if args.limit < 1 or args.out.exists():
        parser.error("Choose a positive limit and a new output file.")
    prepare(args.source, args.limit, args.out)
