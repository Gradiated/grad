"""Which level of a ``score`` question a training label names.

One module on purpose: grad #62 owns the canonical numeric-level helpers (``_score_number``,
``_number_name``, ``_is_numeric_name``, with ``score_range``); when it lands, these delegate to
them with a one-line import. ``server/api/src/score-labels.ts`` applies the same rules at plan time.

- With ``levels`` (a ``DecisionModelRecipe(schema=...)`` question: each level's native value),
  a label is the level with that value: ``3`` (or ``"3"``) is the level whose value is 3,
  ``"low"`` the level ``"low"``, whatever the levels' descriptions.
- Without it, a number is the level of that name (``3`` is level ``"3"`` of a 1-5 rating),
  and the level at that index only when no level name is a number; a string is a level name,
  or an index written as text. Anything else is rejected rather than guessed.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from .errors import RecipeDataError

#: A level name that reads as a number: digits with an optional sign and decimals (no "0x10",
#: "1_000", "1e3" or spaces), the same pattern on both sides.
NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")


def level_name(level: Any) -> str:
    """A level as text: a string as written, anything else as compact sorted JSON."""
    if isinstance(level, str):
        return level
    return json.dumps(level, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def number_name(value: float | int) -> str:
    """How a number reads as a level name, as JavaScript's String(): 3.0 -> "3"."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def is_number_name(text: str) -> bool:
    return NUMBER.fullmatch(text) is not None


def _key(value: Any) -> Any:
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return ("n", float(value))
    if isinstance(value, str) and is_number_name(value):
        return ("n", float(value))
    return ("s", level_name(value))


def check_levels(levels: Any, count: int, name: str) -> list[Any]:
    """``levels`` of a score question: ``count`` distinct strings or numbers."""
    if (
        not isinstance(levels, list)
        or len(levels) != count
        or not all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in levels)
        or len({_key(v) for v in levels}) != len(levels)
    ):
        raise RecipeDataError(f"Score question '{name}': levels must be {count} distinct strings or numbers, one per level.")
    return list(levels)


def score_index(question: dict[str, Any], answer: Any, name: str) -> int:
    """The index of the level ``answer`` names (see the module docstring)."""
    if isinstance(answer, float) and not math.isfinite(answer):
        raise RecipeDataError(f"Answer {answer!r} for score question '{name}' is not a finite number.")
    levels: Sequence[Any] | None = question.get("levels")
    if levels is not None:
        key = _key(answer)
        for index, level in enumerate(levels):
            if _key(level) == key:
                return index
        raise RecipeDataError(f"Answer {answer!r} for score question '{name}' is not one of its levels {list(levels)}.")
    names = [level_name(lvl) for lvl in question["criteria"]]
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        named = number_name(answer)
        if named in names:
            return names.index(named)
        if not any(is_number_name(n) for n in names) and float(answer).is_integer() and 0 <= answer < len(names):
            return int(answer)
        raise RecipeDataError(f"Answer {answer!r} for score question '{name}' is not one of its levels {names}.")
    if isinstance(answer, str):
        if answer in names:
            return names.index(answer)
        if re.fullmatch(r"[0-9]+", answer) and int(answer) < len(names) and not any(is_number_name(n) for n in names):
            return int(answer)
    raise RecipeDataError(f"Answer {answer!r} for score question '{name}' is not one of its levels {names}.")
