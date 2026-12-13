"""Deterministic reward validators for managed verifiable RL (GRPO).

Semantics match ``server/api/src/services/evals/scoring.ts`` and ``answers.ts`` so
training rewards and server-side evaluation scores agree.
"""

from __future__ import annotations

import json
import math
import os
import re
import select
import signal
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from . import logs
from .errors import RecipeConfigError

GRPO_VALIDATORS: tuple[str, ...] = (
    "exact_match",
    "contains",
    "math_equivalence",
    "final_number",
    "choice",
    "json",
    "non_empty",
    "regex",
)
VALIDATOR_ALIASES: dict[str, str] = {
    "math": "math_equivalence",
    "json_valid": "json",
}
PROMPT_ONLY_VALIDATORS: frozenset[str] = frozenset({"json", "non_empty", "regex"})
MAX_REGEX_PATTERN_LENGTH = 256
_MAX_SCORED_CHARS = 16_384
# A customer's validator_pattern runs in a helper process (see _BoundedRegex for the rules).
REGEX_SEARCH_CPU_SECONDS = 2
REGEX_OUTPUT_WALL_SECONDS = 12.0
REGEX_MAX_FAILED_SEARCHES = 5
REGEX_MAX_KILLED_OUTPUTS = 5
_REGEX_HELPER_READY_SECONDS = 5.0
_REGEX_HELPER_MEMORY_BYTES = 1 << 30
_REGEX_HELPER_MEMORY_EXIT = 77
_REGEX_HELPER_RESTART_EXIT = 78
# All the helper gets of the worker's environment: what an interpreter may need to start.
_REGEX_HELPER_ENV = ("PATH", "PYTHONHOME", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT")
_ABS_TOL = 1e-9
_REL_TOL = 1e-6
_MAX_MATH_DEPTH = 48

_NUMBER_RE = re.compile(r"(?<!\d)-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")
# The possessive *+ repeats match the same text as plain ones here, without cubic backtracking
# over a long run of asterisks or spaces after "Answer".
_CHOICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:[Aa]nswer|ANSWER)(?:\s+is)?\**+\s*+[:：]?\**+\s*+(?:\(([A-Pa-p])\)|\**([A-HJ-P]|I(?!\s+[a-z]|['’]))\b)"),
    re.compile(r"^\s*\(?([A-Pa-p])[).:\s]*$"),
    re.compile(r"^\s*\(?([A-P])[).:]"),
)
_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\b")
_BRACE_TOKEN_RE = re.compile(r"\\.|[{}]", re.DOTALL)
_ANSWER_LINE_RE = re.compile(
    r"(?:the\s+final\s+answer\s+is|final\s+answer\s*[:=]|the\s+answer\s+is|answer\s*[:=])\s*([^\r\n]+)",
    re.IGNORECASE,
)
_UNWRAP_CMD_RE = re.compile(
    r"\\(?:text|textbf|textit|textrm|textsf|texttt|mathrm|mathbf|mathit|operatorname|mbox|hbox)\b"
)
_SIZING_CMD_RE = re.compile(
    r"\\(?:displaystyle|textstyle|scriptstyle|left|right|bigl|bigr|Bigl|Bigr|bigg|Bigg|quad|qquad)\b"
)
_THOUSANDS_RE = re.compile(r"(?<![\d.])([1-9]\d{0,2}(?:,\d{3})+)(?!\d)")
_MIXED_FRAC_RE = re.compile(r"(^|[\s(\[+\-*/=,])(\d+)\s*\\frac\{(\d+)\}\{(\d+)\}")
_MATH_NUM_RE = re.compile(r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_LATEX_IDENT_RE = re.compile(r"\\([A-Za-z]+)")
_ALPHA_RUN_RE = re.compile(r"[A-Za-z]+")


def normalize_validator(name: str | None) -> str:
    """Resolve a GRPO validator name (including aliases) or raise ``RecipeConfigError``."""
    raw = "exact_match" if name is None else str(name).strip().lower()
    canonical = VALIDATOR_ALIASES.get(raw, raw)
    if canonical not in GRPO_VALIDATORS:
        raise RecipeConfigError(
            f"Unknown GRPO validator '{name}'. Supported: {', '.join(GRPO_VALIDATORS)} (aliases: math, json_valid)."
        )
    return canonical


def _last_number(text: str) -> float | None:
    tail = text.rsplit("####", 1)[-1]
    matches = _NUMBER_RE.findall(tail)
    if not matches:
        return None
    try:
        val = float(matches[-1].replace(",", ""))
    except ValueError:  # pragma: no cover - regex guarantees float syntax
        return None
    return val if math.isfinite(val) else None


def final_number_matches(output: str, reference: str | None) -> bool:
    """GSM8K-style: the final number (after ``####`` when present) matches ``reference``."""
    if reference is None:
        return False
    want = _last_number(reference)
    got = _last_number(output)
    return want is not None and got is not None and abs(want - got) < 1e-6


def choice_matches(output: str, reference: str | None) -> bool:
    """Multiple choice: the chosen letter (``Answer: C``, ``(C)``, ``C.``) matches ``reference``."""
    if reference is None:
        return False
    want = reference.strip().upper()
    if not want:
        return False
    for pattern in _CHOICE_PATTERNS:
        m = pattern.search(output)
        if m:
            letter = m.group(1) or m.group(2)
            if letter:
                return letter.upper() == want
    return False


def _read_brace_group(text: str, start: int) -> tuple[str, int] | None:
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    return None


def _extract_last_boxed(text: str) -> str | None:
    """The answer of the last ``\\boxed`` that has one, in one pass and constant memory.

    Only the newest ``\\boxed{`` still open can become the answer: an older one can close only
    after it, and then starts earlier. So one open group is tracked, with ``_read_brace_group``'s
    rules, and the scan from an older group reads the same braces as a scan from a newer one."""
    n = len(text)
    best: tuple[int, int | None] | None = None  # where the answer starts; its "}", or None for the bare form
    boxed = _BOXED_RE.finditer(text)

    def next_brace_start() -> int | None:
        """The next ``\\boxed{`` brace; bare forms (``\\boxed 42``) on the way are judged here."""
        nonlocal best
        for match in boxed:
            pos = match.end()
            while pos < n and text[pos].isspace():
                pos += 1
            if pos < n and text[pos] == "{":
                return pos
            end = pos
            while end < n and text[end] in ".,;":
                end += 1
            if end < n and not text[end].isspace() and (best is None or pos > best[0]):
                best = (pos, None)
        return None

    upcoming = next_brace_start()
    if upcoming is not None:
        opened: int | None = None
        depth = 0
        for match in _BRACE_TOKEN_RE.finditer(text, upcoming):
            token = match.group()
            if token == "{":
                depth += 1
                while upcoming is not None and upcoming < match.start():
                    upcoming = next_brace_start()
                if upcoming == match.start():
                    opened, depth = upcoming, 1
                    upcoming = next_brace_start()
            elif token == "}" and opened is not None:
                depth -= 1
                if depth == 0:
                    if best is None or opened > best[0]:
                        best = (opened, match.start())
                    opened = None
            if opened is None and upcoming is None:
                break
    if best is None:
        return None
    start, close = best
    if close is not None:
        return text[start + 1 : close]
    end = start
    while end < n and not text[end].isspace():
        end += 1
    return text[start:end].rstrip(".,;")


def extract_math_answer(text: str) -> str:
    """Extract the final answer from ``\\boxed{...}``, ``#### ...``, answer line, or last line."""
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed.strip()
    if "####" in text:
        tail = text.rsplit("####", 1)[-1].strip()
        first = tail.splitlines()[0].strip() if tail else ""
        if first:
            return first
    matches = list(_ANSWER_LINE_RE.finditer(text))
    if matches:
        ans = matches[-1].group(1).strip()
        if ans:
            return ans
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _unwrap_commands(text: str) -> str:
    out = text
    for _ in range(4):
        match = _UNWRAP_CMD_RE.search(out)
        if match is None:
            break
        pos = match.end()
        while pos < len(out) and out[pos].isspace():
            pos += 1
        group = _read_brace_group(out, pos)
        if group is None:
            break
        out = out[: match.start()] + group[0] + out[group[1] :]
    return out


def _normalize_math(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"^\*\*(.*)\*\*$", r"\1", s).strip()
    s = re.sub(r"^`(.*)`$", r"\1", s).strip()
    s = re.sub(r"\\\[|\\\]|\\\(|\\\)", "", s)
    s = s.replace("$$", "").replace("\\$", "").replace("$", "")
    s = _SIZING_CMD_RE.sub("", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = _unwrap_commands(s)
    s = s.strip().rstrip(".;").strip()
    for src, dst in (
        ("\u2212", "-"),
        ("\u2013", "-"),
        ("\u2014", "-"),
        ("\u00d7", "*"),
        ("\u00b7", "*"),
        ("\u00f7", "/"),
        ("\u03c0", "\\pi"),
        ("\u221a", "\\sqrt"),
    ):
        s = s.replace(src, dst)
    s = re.sub(r"\\(?:d|t|c)frac\b", r"\\frac", s)
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = s.replace("\\%", "%")
    s = _MIXED_FRAC_RE.sub(r"\1(\2+\\frac{\3}{\4})", s)
    s = _THOUSANDS_RE.sub(lambda m: m.group(0).replace(",", ""), s)
    return s.strip()


def _tokenize_math(expr: str) -> list[tuple[str, Any]] | None:
    tokens: list[tuple[str, Any]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and expr[i + 1].isdigit()):
            m = _MATH_NUM_RE.match(expr, i)
            assert m is not None
            tokens.append(("num", float(m.group(0))))
            i += len(m.group(0))
            continue
        if ch == "\\":
            m = _LATEX_IDENT_RE.match(expr, i)
            if not m:
                return None
            tokens.append(("ident", m.group(1)))
            i += len(m.group(0))
            continue
        if ch.isascii() and ch.isalpha():
            m = _ALPHA_RUN_RE.match(expr, i)
            assert m is not None
            word = m.group(0)
            tokens.append(("ident", word))
            i += len(word)
            continue
        if ch in "+-*/^(){}%":
            tokens.append(("op", ch))
            i += 1
            continue
        return None
    return tokens


def _eval_math(expr: str) -> float | None:
    tokens = _tokenize_math(expr)
    if not tokens:
        return None
    pos = 0
    depth = 0
    n = len(tokens)

    def match_op(op: str) -> bool:
        nonlocal pos
        if pos < n and tokens[pos] == ("op", op):
            pos += 1
            return True
        return False

    def parse_expr() -> float | None:
        nonlocal depth
        depth += 1
        if depth > _MAX_MATH_DEPTH:
            depth -= 1
            return None
        try:
            left = parse_term()
            if left is None:
                return None
            while True:
                if match_op("+"):
                    right = parse_term()
                    if right is None:
                        return None
                    left = left + right
                elif match_op("-"):
                    right = parse_term()
                    if right is None:
                        return None
                    left = left - right
                else:
                    break
            return left
        finally:
            depth -= 1

    def parse_term() -> float | None:
        left = parse_unary()
        if left is None:
            return None
        while True:
            if match_op("*"):
                right = parse_unary()
                if right is None:
                    return None
                left = left * right
            elif match_op("/"):
                right = parse_unary()
                if right is None or right == 0.0:
                    return None
                left = left / right
            elif pos < n and (tokens[pos][0] in ("num", "ident") or tokens[pos] in (("op", "("), ("op", "{"))):
                right = parse_power()
                if right is None:
                    return None
                left = left * right
            else:
                break
        return left

    def parse_unary() -> float | None:
        sign = 1.0
        while True:
            if match_op("+"):
                continue
            if match_op("-"):
                sign = -sign
                continue
            break
        val = parse_power()
        return None if val is None else sign * val

    def parse_power() -> float | None:
        base = parse_postfix()
        if base is None:
            return None
        if match_op("^"):
            exp = parse_unary()
            if exp is None:
                return None
            try:
                base = math.pow(base, exp)
            except (ValueError, OverflowError):
                return None
        return base

    def parse_postfix() -> float | None:
        val = parse_primary()
        if val is None:
            return None
        while match_op("%"):
            val = val / 100.0
        return val

    def parse_group() -> float | None:
        if match_op("{"):
            v = parse_expr()
            return v if v is not None and match_op("}") else None
        if match_op("("):
            v = parse_expr()
            return v if v is not None and match_op(")") else None
        return parse_unary()

    def parse_primary() -> float | None:
        nonlocal pos
        if pos >= n:
            return None
        kind, val = tokens[pos]
        if kind == "num":
            pos += 1
            return float(val)
        if kind == "op" and val == "(":
            pos += 1
            inner = parse_expr()
            return inner if inner is not None and match_op(")") else None
        if kind == "op" and val == "{":
            pos += 1
            inner = parse_expr()
            return inner if inner is not None and match_op("}") else None
        if kind == "ident":
            pos += 1
            if val == "pi":
                return math.pi
            if val == "frac":
                num = parse_group()
                den = parse_group() if num is not None else None
                if num is None or den is None or den == 0.0:
                    return None
                return num / den
            if val == "sqrt":
                arg = parse_group()
                if arg is None or arg < 0.0:
                    return None
                return math.sqrt(arg)
            return None
        return None

    result = parse_expr()
    if result is None or pos != n or not math.isfinite(result):
        return None
    return result


def math_equivalence_matches(output: str, reference: str | None) -> bool:
    """Math equivalence for GSM8K (``####``) and MATH-500 (``\\boxed{...}``) answers."""
    if reference is None:
        return False
    got_raw = extract_math_answer(output)
    want_raw = extract_math_answer(reference)
    got = _normalize_math(got_raw)
    want = _normalize_math(want_raw)
    if not got or not want:
        return False
    if re.sub(r"\s+", "", got).lower() == re.sub(r"\s+", "", want).lower():
        return True
    got_val = _eval_math(got)
    want_val = _eval_math(want)
    if got_val is not None and want_val is not None:
        return abs(got_val - want_val) <= _ABS_TOL + _REL_TOL * max(abs(got_val), abs(want_val))
    return False


# argv: the CPU seconds one search may use, the address-space limit in bytes, and the exit codes
# for "out of memory" and "start me again". Every reply is one byte.
# Before each search the helper allows itself that much more CPU (soft RLIMIT_CPU), so a search
# that uses more ends it with SIGXCPU. When a hard limit it inherited leaves no room for that, it
# exits to be started again instead of searching: a new helper has used no CPU yet.
# On Linux the kernel also kills it when the thread that started it exits (PR_SET_PDEATHSIG),
# which includes the worker dying, and it has an address-space limit. It holds customer text and
# is ended by signals that dump core by default, so it leaves no core file.
_REGEX_HELPER = """
import math, os, re, resource, struct, sys, time
cpu_seconds, memory_bytes, memory_exit, restart_exit = (int(arg) for arg in sys.argv[1:5])
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ValueError, OSError):
    pass
if sys.platform == "linux":
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        libc.prctl(1, 9)
        libc.prctl(4, 0)
    except Exception:
        pass
    try:
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        resource.setrlimit(
            resource.RLIMIT_AS, (memory_bytes if hard == resource.RLIM_INFINITY else min(memory_bytes, hard), hard)
        )
    except (ValueError, OSError):
        pass
inp, out = sys.stdin.buffer, sys.stdout.buffer
def frame():
    head = inp.read(4)
    if len(head) < 4:
        sys.exit(0)
    return inp.read(struct.unpack(">I", head)[0]).decode("utf-8", "surrogatepass")
def reply(kind):
    out.write(kind)
    out.flush()
compiled = re.compile(frame())
reply(b"R")
while True:
    text = frame()
    allowed = math.ceil(time.process_time()) + cpu_seconds
    try:
        hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
        if hard != resource.RLIM_INFINITY and allowed > hard - 1:
            os._exit(restart_exit)
        resource.setrlimit(resource.RLIMIT_CPU, (allowed, hard))
    except (ValueError, OSError):
        os._exit(restart_exit)
    try:
        found = compiled.search(text)
    except MemoryError:
        os._exit(memory_exit)
    reply(b"1" if found else b"0")
"""


class _BoundedRegex:
    """Scores with a customer's pattern in a helper process, so that a pattern that backtracks
    without end (``(a+)+$``) cannot hold the training worker and its GPU. Python ``re`` has no
    timeout and holds the GIL. The helper runs the same ``re`` engine, so matches are unchanged.

    1. Only CPU blames the pattern. A search that uses more than ``cpu_seconds`` of CPU ends the
       helper with SIGXCPU; that, or running out of memory, scores 0 and is counted, and the run
       fails on the ``REGEX_MAX_FAILED_SEARCHES``-th. Nothing else is counted.
    2. A helper that cannot allow itself that CPU, because of a hard limit it inherited, exits
       without searching and a new one gets the output. If the new one cannot either, rule 5.
    3. One output has ``wall_seconds`` in all. When they pass before the CPU limit is hit, the
       host is short of CPU: the output scores 0, with a warning, uncounted and not tried again.
    4. When the helper ends during a search for any other reason, a new one gets the output once.
       If that one ends too, the output scores 0, and later outputs still get a helper. The run
       fails, as a worker error, on the ``REGEX_MAX_KILLED_OUTPUTS``-th such output: the host's
       memory limit may be killing the helper, or the pattern may be.
    5. When the helper cannot be started (it cannot be spawned or made ready, or rule 2 gave
       up), which no pattern can cause, searches run in this process for the rest of this
       scorer's life, without a limit, as they did before the helper existed. One warning says so.

    The helper gets none of the worker's environment beyond what an interpreter needs to start."""

    def __init__(
        self, pattern: str, cpu_seconds: int = REGEX_SEARCH_CPU_SECONDS, wall_seconds: float = REGEX_OUTPUT_WALL_SECONDS
    ) -> None:
        self._pattern = pattern
        self._cpu_seconds = cpu_seconds
        self._wall_seconds = wall_seconds
        self._proc: subprocess.Popen[bytes] | None = None
        self._inline: re.Pattern[str] | None = None
        self._lock = threading.Lock()
        self.failed_searches = 0
        self.killed_outputs = 0

    def __call__(self, output: str, _reference: str | None = None) -> float:
        return 1.0 if self.search(output[:_MAX_SCORED_CHARS]) else 0.0

    def search(self, text: str) -> bool:
        with self._lock:
            if self._inline is not None:
                return self._inline.search(text) is not None
            if self._proc is not None and self._proc.poll() is not None:
                self._stop()  # it ended since the last search
            deadline = time.monotonic() + self._wall_seconds
            ended = restarted = False
            while True:
                reply: bytes | BaseException | None = b""
                problem = None if self._proc is not None else self._start(deadline)
                if problem is None:
                    reply = self._exchange(text, deadline)
                    if reply in (b"0", b"1"):
                        return reply == b"1"
                exit_code = self._stop()
                if problem is not None and problem is not _OUT_OF_TIME:
                    # Rule 5. An output that already ended one helper is not searched here.
                    self._search_in_process(problem)
                    return not ended and self._inline.search(text) is not None
                if reply is None or problem is _OUT_OF_TIME:
                    self._warn(
                        f"GRPO validator_pattern search did not finish in {self._wall_seconds:g}s without using "
                        f"{self._cpu_seconds}s of CPU, so the host is short of CPU; scored as no match, not counted",
                        text,
                    )
                    return False
                if exit_code == -signal.SIGXCPU:
                    return self._failed(text, f"used more than {self._cpu_seconds}s of CPU")
                if exit_code == _REGEX_HELPER_MEMORY_EXIT:
                    return self._failed(text, "ran out of memory")
                if exit_code == _REGEX_HELPER_RESTART_EXIT and not restarted:
                    restarted = True
                    continue
                if exit_code == _REGEX_HELPER_RESTART_EXIT:
                    self._search_in_process(f"it cannot allow itself {self._cpu_seconds}s of CPU under this process's limit")
                    return not ended and self._inline.search(text) is not None
                self._warn(
                    "GRPO regex validator's helper process ended during a search for a reason the pattern does not "
                    "explain; " + ("scored as no match" if ended else "searching the output once more"),
                    text,
                    exit_code=exit_code,
                    error=repr(reply) if isinstance(reply, BaseException) else None,
                )
                if ended:
                    self.killed_outputs += 1
                    if self.killed_outputs >= REGEX_MAX_KILLED_OUTPUTS:
                        raise RuntimeError(
                            f"The GRPO regex validator's helper process keeps being killed during searches: it ended "
                            f"twice on each of {self.killed_outputs} model outputs (validator_pattern {self._pattern!r}, "
                            f"last exit status {exit_code}). The host's memory limit may be the cause, or the pattern."
                        )
                    return False
                ended = True

    def close(self) -> None:
        """Ends the helper process; a later search starts a new one."""
        with self._lock:
            self._stop()

    def _warn(self, msg: str, text: str, **fields: Any) -> None:
        logs.log("warn", msg, validator_pattern=self._pattern, output_chars=len(text), **fields)

    def _failed(self, text: str, reason: str) -> bool:
        self.failed_searches += 1
        self._warn(f"GRPO validator_pattern search {reason}; scored as no match", text, failed_searches=self.failed_searches)
        if self.failed_searches >= REGEX_MAX_FAILED_SEARCHES:
            raise RecipeConfigError(
                f"validator_pattern {self._pattern!r} could not be searched on {self.failed_searches} model outputs "
                f"(the last search {reason}). Simplify it: nested repeats such as (a+)+ backtrack without end."
            )
        return False

    def _search_in_process(self, reason: str) -> None:
        self._inline = re.compile(self._pattern)
        logs.log(
            "warn",
            f"GRPO regex validator cannot use its helper process ({reason}): validator_pattern searches "
            "run in the worker WITHOUT A TIME LIMIT for the rest of this run",
            validator_pattern=self._pattern,
        )

    def _start(self, deadline: float) -> str | None:
        """Starts the helper. Returns None, why it cannot be used, or ``_OUT_OF_TIME`` when the
        output's deadline came before the helper had its time to become ready."""
        try:
            # -P -s -S: only the standard library, and not the working directory. Not -I, which
            # would also ignore a PYTHONHOME this install may need to start at all.
            self._proc = subprocess.Popen(
                [sys.executable, "-P", "-s", "-S", "-c", _REGEX_HELPER]
                + [str(self._cpu_seconds), str(_REGEX_HELPER_MEMORY_BYTES)]
                + [str(_REGEX_HELPER_MEMORY_EXIT), str(_REGEX_HELPER_RESTART_EXIT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                env={name: os.environ[name] for name in _REGEX_HELPER_ENV if name in os.environ},
            )
            assert self._proc.stdin is not None
            os.set_blocking(self._proc.stdin.fileno(), False)
        except OSError as exc:
            return f"it could not be started: {exc!r}"
        ready_by = time.monotonic() + _REGEX_HELPER_READY_SECONDS
        reply = self._exchange(self._pattern, min(ready_by, deadline))
        if reply == b"R":
            return None
        if reply is None:
            return _OUT_OF_TIME if deadline < ready_by else f"it was not ready in {_REGEX_HELPER_READY_SECONDS:g}s"
        return f"it ended before it was ready ({reply!r}, exit code {self._stop()})"

    def _exchange(self, text: str, deadline: float) -> bytes | BaseException | None:
        """Sends one frame and returns the helper's one-byte reply, under one deadline.

        None when the deadline passed; ``b""`` or the error when the helper ended or could not be
        reached. Nothing raised by the pipes or the wait leaves this method."""
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        data = text.encode("utf-8", "surrogatepass")
        pending = memoryview(struct.pack(">I", len(data)) + data)
        try:
            write_fd, read_fd = self._proc.stdin.fileno(), self._proc.stdout.fileno()
            while pending:
                if not _wait_for(write_fd, select.POLLOUT, deadline):
                    return None
                try:
                    pending = pending[os.write(write_fd, pending) :]
                except BlockingIOError:
                    continue
            if not _wait_for(read_fd, select.POLLIN, deadline):
                return None
            return os.read(read_fd, 1)
        except Exception as exc:  # a closed pipe, or a wait this platform cannot do
            return exc

    def _stop(self) -> int | None:
        """Kills the helper and returns its exit code (negative for a signal), None without one."""
        proc, self._proc = self._proc, None
        if proc is None:
            return None
        proc.kill()
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        return proc.wait()

    def __del__(self) -> None:
        try:
            self._stop()
        except Exception:  # interpreter shutdown: the helper exits on its own when stdin closes
            pass


_OUT_OF_TIME = "out of time"


def _wait_for(fd: int, event: int, deadline: float) -> bool:
    """Whether ``fd`` became ready (or was hung up) before ``deadline``. ``poll`` has no ceiling on
    the descriptor number, unlike ``select``, which refuses 1024 and above."""
    poller = select.poll()
    poller.register(fd, event)
    return bool(poller.poll(max(0.0, deadline - time.monotonic()) * 1000))


def build_validator(name: str | None, pattern: str | None = None) -> tuple[str, Callable[[str, str | None], float]]:
    """Build a deterministic ``(output, reference) -> reward`` scorer in ``[0.0, 1.0]``."""
    canonical = normalize_validator(name)
    if canonical == "regex":
        if not isinstance(pattern, str) or not pattern:
            raise RecipeConfigError("GRPO validator='regex' requires a non-empty validator_pattern.")
        if len(pattern) > MAX_REGEX_PATTERN_LENGTH:
            raise RecipeConfigError(f"validator_pattern must be at most {MAX_REGEX_PATTERN_LENGTH} characters.")
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise RecipeConfigError(f"Invalid GRPO validator_pattern {pattern!r}: {exc}") from exc
        del compiled  # checked here; searched in a helper process so it cannot hold the worker
        return canonical, _BoundedRegex(pattern)
    if pattern is not None:
        raise RecipeConfigError(f"validator_pattern only applies when validator='regex' (got '{canonical}').")
    if canonical == "exact_match":
        return canonical, lambda output, ref: 1.0 if ref is not None and output.strip() == ref.strip() else 0.0
    if canonical == "contains":
        return canonical, lambda output, ref: 1.0 if ref is not None and ref.strip() and ref.strip() in output else 0.0
    if canonical == "json":
        def _json_valid(output: str, _ref: str | None) -> float:
            try:
                json.loads(output.strip())
            except ValueError:
                return 0.0
            return 1.0

        return canonical, _json_valid
    if canonical == "non_empty":
        return canonical, lambda output, _ref: 1.0 if output.strip() else 0.0
    if canonical == "final_number":
        return canonical, lambda output, ref: 1.0 if final_number_matches(output, ref) else 0.0
    if canonical == "choice":
        return canonical, lambda output, ref: 1.0 if choice_matches(output, ref) else 0.0
    return canonical, lambda output, ref: 1.0 if math_equivalence_matches(output, ref) else 0.0
