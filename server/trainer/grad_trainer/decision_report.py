"""The decision recipe's run report (run report contract v1, docs/RUN_REPORTS.md): ``eval_report.decision``
and the held-out examples. Pure functions over what the recipe already computed; the head math stays
in ``decision_heads``."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import numpy as np

#: The most ``eval_report.decision`` may take (the server drops a larger section).
MAX_SECTION_BYTES = 64 * 1024
#: What the report aims for, leaving room for JSON the server re-encodes differently.
TARGET_BYTES = 60 * 1024
#: Equal-width reliability bins on [0, 1].
CALIBRATION_BINS = 10
MAX_TEXT_CHARS = 2000
MAX_OPTION_TEXT_CHARS = 500
#: Score levels shorter than this name the options; longer ones become the options' text.
MAX_LEVEL_NAME_CHARS = 40
#: Curve points a thinned curve keeps (first, best and last included).
THIN_POINTS = 12


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if not np.isfinite(value) else round(value, digits)


def _text(value: Any, limit: int) -> str | None:
    """A question's or option's wording as text (JSON for structured wording), at most ``limit`` chars."""
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    text = text.strip()
    if not text:
        return None
    return text if len(text) <= limit else text[: limit - 1] + "…"


def display_options(question: Mapping[str, Any]) -> tuple[list[str], dict[str, str]]:
    """The options as people read them and their descriptions: choice keys; yes/no ``true``/``false``;
    score levels by name when they are short distinct strings, else ``1``..``K``."""
    kind, criteria = question["type"], question.get("criteria")
    if kind == "score":
        levels = list(criteria or [])
        named = all(isinstance(lv, str) and 0 < len(lv) <= MAX_LEVEL_NAME_CHARS for lv in levels) and len(set(levels)) == len(levels)
        options = [str(lv) for lv in levels] if named else [str(i + 1) for i in range(len(levels))]
        text = {} if named else {o: t for o, lv in zip(options, levels) if (t := _text(lv, MAX_OPTION_TEXT_CHARS))}
        return options, text
    options = list(question["options"])
    text: dict[str, str] = {}
    if isinstance(criteria, dict):
        for key in options:
            if (t := _text(criteria.get(key), MAX_OPTION_TEXT_CHARS)) is not None:
                text[key] = t
    return options, text


def label_of(kind: str, options: Sequence[str], y: float) -> str:
    """A training label as a display option (yes/no labels count as ``true`` at >= 0.5)."""
    if kind == "noul":
        return "true" if y >= 0.5 else "false"
    return options[int(y)]


def label_counts(kind: str, options: Sequence[str], ys: Sequence[float]) -> dict[str, int]:
    counts = {o: 0 for o in options}
    for y in ys:
        counts[label_of(kind, options, float(y))] += 1
    return counts


def calibration_bins(kind: str, probs: np.ndarray, ys: Sequence[float]) -> list[dict[str, Any]]:
    """Reliability bins (non-empty ones): yes/no P(true) against the label; choice and score the
    confidence (top probability) against being right."""
    if kind == "noul":
        predicted = [float(p) for p in probs]
        observed = [float(y) for y in ys]
    else:
        predicted = [float(row.max()) for row in probs]
        observed = [float(int(row.argmax()) == int(y)) for row, y in zip(probs, ys)]
    sums = [[0.0, 0.0, 0] for _ in range(CALIBRATION_BINS)]
    for p, o in zip(predicted, observed):
        i = min(CALIBRATION_BINS - 1, int(p * CALIBRATION_BINS))
        sums[i][0] += p
        sums[i][1] += o
        sums[i][2] += 1
    return [
        {
            "lo": round(i / CALIBRATION_BINS, 2),
            "hi": round((i + 1) / CALIBRATION_BINS, 2),
            "count": n,
            "mean_predicted": _round(sp / n),
            "mean_observed": _round(so / n),
        }
        for i, (sp, so, n) in enumerate(sums)
        if n
    ]


def curve_points(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"epoch": int(p["epoch"]), "train_loss": _round(p.get("train_loss")), "selection_loss": _round(p.get("selection_loss"))}
        for p in points
    ]


def thin(points: list[dict[str, Any]], keep: int, best_epoch: int | None) -> list[dict[str, Any]]:
    """At most ``keep`` points spread evenly, always with the first, the best and the last."""
    if len(points) <= keep:
        return points
    step = (len(points) - 1) / (keep - 1)
    picked = {round(i * step) for i in range(keep)}
    return [p for i, p in enumerate(points) if i in picked or p["epoch"] == best_epoch]


def answer(kind: str, options: Sequence[str], probs: np.ndarray | float, y: float) -> dict[str, Any]:
    """One held-out answer: the label, the model's answer, its probabilities and whether it was right."""
    if kind == "noul":
        p = float(probs)
        gold = float(y) >= 0.5
        out: dict[str, Any] = {
            "gold": gold,
            "predicted": p >= 0.5,
            "probabilities": {"true": round(p, 4), "false": round(1.0 - p, 4)},
            "confidence": round(max(p, 1.0 - p), 4),
            "correct": (p >= 0.5) == gold,
        }
        if 0.0 < float(y) < 1.0:
            out["gold_soft"] = round(float(y), 4)
        return out
    row = np.asarray(probs, dtype=float)
    pred = int(row.argmax())
    out = {
        "gold": options[int(y)],
        "predicted": options[pred],
        "probabilities": {o: round(float(v), 4) for o, v in zip(options, row)},
        "confidence": round(float(row.max()), 4),
        "correct": pred == int(y),
    }
    if kind == "score":
        out["expected"] = round(float((row * np.arange(len(row))).sum()), 4)
    return out


def state_messages(state: Any) -> list[dict[str, Any]]:
    """What the model read, as chat messages: a chat as is, anything else as one user message."""
    if isinstance(state, list) and state and all(isinstance(m, dict) and "role" in m for m in state):
        return state
    if isinstance(state, str):
        return [{"role": "user", "content": state}]
    return [{"role": "user", "content": json.dumps(state, ensure_ascii=False, default=str)}]


def size_of(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def _kept(training: Mapping[str, Any], curve: Mapping[str, Any]) -> bool:
    return curve["init"] == training.get("init") and curve["lr"] == training.get("lr")


def fit_section(section: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """``section`` within TARGET_BYTES: first the curves of runs not kept go, then the kept curves are
    thinned, then calibration and wording shrink. Returns the section and a note when it shrank."""
    if size_of(section) <= TARGET_BYTES:
        return section, None
    questions = section["questions"]
    steps = [
        lambda q: q["training"] and q["training"].update(curves=[c for c in q["training"]["curves"] if _kept(q["training"], c)]),
        lambda q: q["training"]
        and [c.update(epochs=thin(c["epochs"], THIN_POINTS, q["training"].get("best_epoch"))) for c in q["training"]["curves"]],
        lambda q: q.update(calibration=None),
        lambda q: q.update(text=_text(q.get("text"), 200), option_text={k: _text(v, 80) for k, v in (q.get("option_text") or {}).items()}),
        lambda q: q["training"] and q["training"].update(curves=[]),
    ]
    for step in steps:
        for q in questions.values():
            step(q)
        if size_of(section) <= TARGET_BYTES:
            break
    return section, "The run report's per-question curves and calibration were shortened to fit its size limit."
