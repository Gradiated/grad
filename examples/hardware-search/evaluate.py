"""Score a local exported Sentence Transformers encoder on hardware-test.jsonl."""
import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def evaluate(model_path: str, data: Path) -> None:
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    titles = sorted({row["positive"] for row in rows})
    model = SentenceTransformer(model_path, local_files_only=True, device="cpu")
    metadata = Path(model_path) / "grad_embedding.json"
    settings = json.loads(metadata.read_text()) if metadata.exists() else {}
    documents = [settings.get("doc_prefix", "") + title for title in titles]
    queries = [settings.get("query_prefix", "") + row["query"] for row in rows]
    vectors = model.encode(documents + queries, show_progress_bar=False)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    scores = vectors[len(titles):] @ vectors[:len(titles)].T
    order = np.argsort(-scores, axis=1, kind="stable")
    expected = np.array([titles.index(row["positive"]) for row in rows])
    ranks = np.argmax(order == expected[:, None], axis=1) + 1
    print(json.dumps(dict(dimensions=vectors.shape[1], queries=len(rows), products=len(titles),
                          recall_at_1=float(np.mean(ranks == 1)), recall_at_5=float(np.mean(ranks <= 5)),
                          mrr=float(np.mean(1 / ranks)))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    evaluate(args.model, args.data)
