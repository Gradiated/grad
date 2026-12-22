"""Small terminal view of observed rewards. The parent series never changes."""

from __future__ import annotations

import math
import os
import shutil
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

_current: ContextVar["Curve | None"] = ContextVar("grad_curve", default=None)


class Curve:
    def __init__(self, history: list[dict[str, Any]], step: int, total: int):
        self.parent: dict[int, float] = {}
        for point in history:
            values = point.get("metrics") or {}
            reward = values.get("reward", values.get("mean_reward"))
            index = point.get("step")
            if type(index) is int and index >= 0 and isinstance(reward, (int, float)) and math.isfinite(reward):
                self.parent[index] = reward
        self.step = step
        self.total = max([total, step, *self.parent, 1])
        self.child = {step: self.parent[step]} if step in self.parent else {}
        self.height = 0

    def frame(self, width: int, height: int) -> list[str]:
        values = [*self.parent.values(), *self.child.values()]
        bottom, top = min(values), max(values)
        span = top - bottom or 1.0

        def x(step: int) -> int:
            return min(width - 1, round((width - 1) * step / self.total))

        grid = [[" "] * width for _ in range(height)]
        for row in grid:
            row[x(self.step)] = "│"
        for series, color in [(self.parent, "145;149;149"), (self.child, "94;225;179")]:
            for i, reward in sorted(series.items()):
                mark = "·" if series is self.parent and i > self.step else "●"
                y = round((top - reward) / span * (height - 1))
                grid[y][x(i)] = f"\033[38;2;{color}m{mark}\033[0m"
        latest = max(self.child, default=self.step)
        original = self.parent.get(latest)
        current = self.child.get(latest)
        a = "—" if original is None else f"{original:.4g}"
        b = "—" if current is None else f"{current:.4g}"
        return [f"Reward    Step {latest}/{self.total}    Fork {self.step}", *("".join(row) for row in grid),
                f"Original {a}    Your fork {b}"]

    def draw(self) -> None:
        columns, lines = shutil.get_terminal_size()
        if not self.parent or columns < 48 or lines < 12:
            self.height = 0
            return
        frame = self.frame(min(96, columns - 2), min(10, lines - 6))
        previous = f"\033[{self.height}A" if self.height else ""
        sys.stderr.write(previous + "".join("\r\033[2K" + line + "\n" for line in frame))
        sys.stderr.flush()
        self.height = len(frame)


def observe(step: int, metrics: dict[str, float]) -> bool:
    view = _current.get()
    reward = metrics.get("reward")
    if view is None or reward is None or not math.isfinite(reward) or step <= view.step:
        return False
    view.child[step] = reward
    view.draw()
    return bool(view.height)


@contextmanager
def branch_curve(history: list[dict[str, Any]], *, step: int, total: int) -> Iterator[None]:
    """Show an original reward history alongside future calls to training.log in this context."""
    if not sys.stderr.isatty() or os.environ.get("TERM") == "dumb" or "NO_COLOR" in os.environ:
        yield
        return
    view = Curve(history, step, total)
    token = _current.set(view)
    try:
        view.draw()
        yield
    finally:
        _current.reset(token)
