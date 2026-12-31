"""Built-in deterministic checks that the server runs during evaluations.

Use them as a rubric item (``Rubric([validators.JSON()])``), as a scorer's function
(``Scorer("valid_json", weight=0.3, fn=validators.JSON())``) or call them locally:
``validators.JSON()(text) -> 1.0 | 0.0``. Server-side they run with the same rules
(output trimmed; ``ExactMatch`` compares against the record's expected answer; ``Regex``
uses JavaScript regex syntax with a hard timeout; ``MathEquivalence`` and ``IFEval`` run
the same deterministic graders locally and server-side).

``SQL``, ``TypeScriptAST``, ``NumericMatch`` and ``JSONSchema`` appear in the docs but the
v0 server has no such validators; constructing one raises
:class:`grad.NotAvailableInV0Error` with a local-scorer alternative.
"""

from __future__ import annotations

import decimal
import json
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ._errors import NotAvailableInV0Error

__all__ = [
    "JSON",
    "SQL",
    "ExactMatch",
    "IFEval",
    "JSONFenced",
    "JSONSchema",
    "MathEquivalence",
    "NonEmpty",
    "NumericMatch",
    "Regex",
    "TypeScriptAST",
    "Validator",
    "exact_match",
    "ifeval",
    "json_fenced",
    "json_valid",
    "math_equivalence",
    "non_empty",
    "regex",
]

_PY_ONLY_REGEX = re.compile(r"\(\?P[<=>]|\(\?#|\\[AZz]|\(\?[aLx]")
_FOUR_PLACES = decimal.Decimal("0.0001")
_LEADING_THINK_RE = re.compile(r"^(?:\s*<think>[\s\S]*?</think>\s*)+")
_JSON_FENCE_OPEN_RE = re.compile(r"^```(?:[ \t]*json)?[ \t]*\r?\n", re.IGNORECASE | re.ASCII)


def _strip_leading_think(text: str) -> str:
    return _LEADING_THINK_RE.sub("", text)


def _strip_for_reference(text: str, reference: str | None) -> str:
    return text if (reference is not None and "<think>" in reference) else _strip_leading_think(text)


def _round4(value: float) -> float:
    return float(decimal.Decimal(value).quantize(_FOUR_PLACES, rounding=decimal.ROUND_HALF_UP))


def _text_and_expected(value: Any, expected: Any) -> tuple[str, Any]:
    text = getattr(value, "text", value)
    if expected is None:
        expected = getattr(value, "expected_output", None)
    if not isinstance(text, str):
        text = json.dumps(text) if text is not None else ""
    return text, expected


def _expected_text(expected: Any) -> str | None:
    if expected is None:
        return None
    if isinstance(expected, str):
        return expected
    if isinstance(expected, dict) and isinstance(expected.get("content"), str):
        return str(expected["content"])
    return json.dumps(expected)


# --------------------------------------------------------------------------- MathEquivalence

_ABS_TOL = 1e-9
_REL_TOL = 1e-6
_MAX_MATH_LEN = 4096
_MAX_MATH_DEPTH = 64

_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\b")
_ANSWER_LINE_RE = re.compile(
    r"(?:the\s+final\s+answer\s+is\s*[:=]?|final\s+answer\s*[:=]|the\s+answer\s+is\s*[:=]?|answer\s*[:=])\s*([^\r\n]+)",
    re.IGNORECASE,
)
_UNWRAP_CMD_RE = re.compile(
    r"\\(?:text|textbf|textit|textrm|textsf|texttt|mathrm|mathbf|mathit|mathcal|mathbb|mathfrak|operatorname|mbox|hbox)\b"
)
_SIZING_CMD_RE = re.compile(
    r"\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|left|right|biggl|biggr|Biggl|Biggr|bigl|bigr|Bigl|Bigr|bigg|Bigg|big|Big|quad|qquad|limits|nolimits)\b"
)
# In round brackets a compact literal pair takes precedence over digit
# grouping. A three-digit group followed by arithmetic, as in (1,000*2),
# belongs to the scalar. A space after the comma always separates coordinates.
_COMPACT_PAIR_RE = re.compile(
    r"\s*(?:[+-]\s*)?(?:√\s*)?\d{1,3},"
    r"(?:[1-9]\d{2}(?:\.\d|[eE][+-]?\d)|\d{3}(?:\.\d+)?(?:[eE][+-]?\d+)?\s*$|"
    r"\d{3}\s*\\frac\{\s*\d+\s*\}\{\s*\d+\s*\})"
)
_UNICODE_ROOT_RE = re.compile(r"√\s*((?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)")
# A comma following an exponent separates values, as in (1e-2,300).
_THOUSANDS_RE = re.compile(r"(?<![\d.])(?<!\d[eE])(?<!\d[eE][+-])([1-9]\d{0,2}(?:,\d{3})+)(?!\d)")
_MATH_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_LATEX_IDENT_RE = re.compile(r"^\\([A-Za-z]+)")
_ALPHA_RUN_RE = re.compile(r"^[A-Za-z]+")
_BASE_RADIX_RE = re.compile(r"^[+-]?[0-9A-Za-z]+_\{?\d+\}?$")
_SUB_BRACES_RE = re.compile(r"_\{(\d+)\}")
_LEADING_ASSIGN_RE = re.compile(r"^[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*([^=]+)$")
_LATEX_UNIT_RE = re.compile(
    r"^([\s\S]+?)\s*\\(?:text|textrm|textsf|mathrm|mbox|hbox)\s*\{\s*[A-Za-z][A-Za-z\s/^0-9.-]*\}\s*$"
)
_PLAIN_UNIT_RE = re.compile(
    r"^([\s\S]*[\d})%])\s+[A-Za-z]{2,}(?:\s*/\s*[A-Za-z]+)?(?:\s*\^\s*\{?\d+\}?)?\s*$"
)

_KNOWN_FUNCS = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "csc",
        "sec",
        "cot",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "ln",
        "log",
        "exp",
        "abs",
        "sqrt",
        "frac",
        "binom",
    }
)
_KNOWN_CONSTS = frozenset({"pi", "infty", "infinity"})


def _approx_equal(a: float, b: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= _ABS_TOL + _REL_TOL * max(abs(a), abs(b))


def _complex_approx_equal(a: complex, b: complex) -> bool:
    return _approx_equal(a.real, b.real) and _approx_equal(a.imag, b.imag)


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
    last: str | None = None
    n = len(text)
    for match in _BOXED_RE.finditer(text):
        pos = match.end()
        while pos < n and text[pos].isspace():
            pos += 1
        if pos < n and text[pos] == "{":
            group = _read_brace_group(text, pos)
            if group is not None:
                last = group[0]
        elif pos < n:
            rest = re.match(r"^([^\s,;]+)", text[pos:])
            if rest:
                token = re.sub(r"[.,;]+$", "", rest.group(1))
                if token:
                    last = token
    return last


def extract_math_answer(text: str) -> str:
    """Extract the final answer from ``\\boxed{...}``, ``#### ...``, or final-line fallback."""
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed.strip()

    hash_idx = text.rfind("####")
    if hash_idx >= 0:
        tail = text[hash_idx + 4 :].strip()
        first_line = re.split(r"\r?\n", tail, maxsplit=1)[0].strip()
        if first_line:
            return first_line

    matches = list(_ANSWER_LINE_RE.finditer(text))
    if matches:
        last_ans = matches[-1].group(1).strip()
        if last_ans:
            return last_ans

    lines = [line.strip() for line in re.split(r"\r?\n", text) if line.strip()]
    return lines[-1] if lines else ""


def _unwrap_latex_commands(text: str) -> str:
    out = text
    for _ in range(6):
        changed = False
        parts: list[str] = []
        cursor = 0
        pos_search = 0
        n = len(out)
        while True:
            match = _UNWRAP_CMD_RE.search(out, pos_search)
            if match is None:
                break
            pos = match.end()
            while pos < n and out[pos].isspace():
                pos += 1
            group = _read_brace_group(out, pos)
            if group is None:
                pos_search = match.end()
                continue
            parts.append(out[cursor : match.start()])
            parts.append(group[0])
            cursor = group[1]
            pos_search = group[1]
            changed = True
        if not changed:
            break
        parts.append(out[cursor:])
        out = "".join(parts)
    return out


def _read_latex_arg(text: str, start: int) -> tuple[str, int] | None:
    pos = start
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n:
        return None
    if text[pos] == "{":
        return _read_brace_group(text, pos)
    if text[pos] == "\\":
        m = re.match(r"^\\[A-Za-z]+", text[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
    return text[pos], pos + 1


def _normalize_latex_shorthand(text: str, depth: int = 0) -> str:
    if depth > 16:
        return text
    out = re.sub(r"\\(?:d|t|c)frac(?![A-Za-z])", r"\\frac", text)

    res: list[str] = []
    i = 0
    n = len(out)
    while i < n:
        if out.startswith("\\frac", i) and not (i + 5 < n and out[i + 5].isascii() and out[i + 5].isalpha()):
            a = _read_latex_arg(out, i + 5)
            b = _read_latex_arg(out, a[1]) if a is not None else None
            if a is not None and b is not None:
                na = _normalize_latex_shorthand(a[0], depth + 1)
                nb = _normalize_latex_shorthand(b[0], depth + 1)
                res.append(f"\\frac{{{na}}}{{{nb}}}")
                i = b[1]
                continue
        res.append(out[i])
        i += 1
    out = "".join(res)

    res = []
    i = 0
    n = len(out)
    while i < n:
        if out.startswith("\\sqrt", i) and not (i + 5 < n and out[i + 5].isascii() and out[i + 5].isalpha()):
            pos = i + 5
            opt = ""
            while pos < n and out[pos].isspace():
                pos += 1
            if pos < n and out[pos] == "[":
                close = out.find("]", pos)
                if close >= 0:
                    opt = out[pos : close + 1]
                    pos = close + 1
            arg = _read_latex_arg(out, pos)
            if arg is not None:
                n_arg = _normalize_latex_shorthand(arg[0], depth + 1)
                res.append(f"\\sqrt{opt}{{{n_arg}}}")
                i = arg[1]
                continue
        res.append(out[i])
        i += 1
    return "".join(res)


def _expand_mixed_numbers(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    boundary_chars = set(",[]{}()+-*/=^")
    while i < n:
        prev = text[i - 1] if i > 0 else ""
        if i == 0 or prev.isspace() or prev in boundary_chars:
            m = re.match(r"^(\d+)\s*\\frac(?=\{)", text[i:])
            if m:
                whole = m.group(1)
                frac_start = i + len(m.group(0))
                num = _read_brace_group(text, frac_start)
                den = _read_brace_group(text, num[1]) if num is not None else None
                if num is not None and den is not None and num[0].strip().isdigit() and den[0].strip().isdigit():
                    out.append(f"({whole}+\\frac{{{num[0]}}}{{{den[0]}}})")
                    i = den[1]
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


_REPEATING_DEC_RE = re.compile(r"(\d*)\.(\d*)\\(?:overline|bar)\{(\d+)\}")


def _expand_repeating_decimals(s: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        whole_s, nonrep, rep = m.group(1) or "0", m.group(2) or "", m.group(3)
        whole = int(whole_s)
        denom = (10 ** len(rep) - 1) * (10 ** len(nonrep))
        nonrep_val = int(nonrep) if nonrep else 0
        combined = int(nonrep + rep)
        num = whole * denom + (combined - nonrep_val)
        return f"\\frac{{{num}}}{{{denom}}}"

    return _REPEATING_DEC_RE.sub(_repl, s)


def _outer_pair(side: str) -> tuple[str, str, str] | None:
    """Return opening delimiters, coordinates and closing delimiters for one pair."""
    if side.count(",") != 1 or side[0] not in "([" or side[-1] not in ")]":
        return None
    # Bars are local to a group: the conditional bar in P(A|B) cannot
    # start an absolute value around a comma outside the parentheses.
    stack: list[tuple[int, bool]] = []
    start = end = None
    for i, ch in enumerate(side):
        if ch in "([{":
            stack.append((i, False))
        elif ch == "|" and stack:
            opening, in_absolute = stack[-1]
            stack[-1] = (opening, not in_absolute)
        elif ch == "," and stack:
            start, in_absolute = stack[-1]
            if in_absolute:
                return None
        elif ch in ")]}":
            if not stack:
                return None
            if stack.pop()[0] == start:
                end = i
    if stack or start is None or end is None or side[start] not in "([" or side[end] not in ")]":
        return None
    coords = side[start + 1:end]
    if not all(part.strip() for part in coords.split(",")):
        return None
    # Only enclosing parentheses are redundant. Preserve the shape of [(x,y)].
    before = "".join(side[:start].split())
    after = "".join(side[end + 1:].split())
    if before.strip("([") or after.strip(")]"):
        return None
    if not before.strip("(") and not after.strip(")"):
        before = after = ""
    return before + side[start], coords, side[end] + after


def _normalize_numbers(side: str) -> str:
    # Only the innermost delimiters classify the comma. Wrapping a
    # parenthesized expression in a list must not change its value.
    pair = _outer_pair(side.strip())
    if pair:
        side = "".join(pair)
    if not pair or (pair[0][-1] == "(" and pair[2][0] == ")" and not _COMPACT_PAIR_RE.match(pair[1])):
        side = _THOUSANDS_RE.sub(lambda m: m[0].replace(",", ""), side)
    # A Unicode radical takes a whole numeric token, unlike TeX shorthand. End
    # its argument before postfix operators or a following fraction.
    return _UNICODE_ROOT_RE.sub(r"\\sqrt{\1}", side).replace("√", "\\sqrt ")


def _normalize_math_raw(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"^\*\*([\s\S]*)\*\*$", r"\1", s).strip()
    s = re.sub(r"^`([\s\S]*)`$", r"\1", s).strip()
    s = re.sub(r"\\\[|\\\]|\\\(|\\\)", "", s)
    s = s.replace("$$", "").replace("\\$", "").replace("$", "")
    s = _SIZING_CMD_RE.sub("", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = _expand_repeating_decimals(s)
    s = _unwrap_latex_commands(s)
    s = re.sub(r"[.;]+$", "", s.strip()).strip()
    s = (
        s.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00d7", "*")
        .replace("\u00b7", "*")
        .replace("\u00f7", "/")
        .replace("\u03c0", "\\pi")
        .replace("\u221e", "\\infty")
    )
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = s.replace("\\%", "%")
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ\b", "", s)
    s = re.sub(r"\\circ\b", "", s)
    s = s.replace("\u00b0", "")
    s = re.sub(r"\b(?:degrees?|deg)\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\\le\b", r"\\leq", s)
    s = re.sub(r"\\ge\b", r"\\geq", s)
    s = re.sub(r"\\ne\b", r"\\neq", s)
    s = _normalize_latex_shorthand(s)
    s = "=".join(_normalize_numbers(side) for side in s.split("="))
    s = _expand_mixed_numbers(s)
    return s.strip()


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
        i += 1
    parts.append(s[start:].strip())
    return parts


def _unwrap_outer_brackets(s: str) -> tuple[str, str, str] | None:
    if len(s) < 2:
        return None
    if s.startswith("\\{") and s.endswith("\\}"):
        depth = 0
        i = 0
        n = len(s)
        while i < n:
            if s.startswith("\\{", i):
                depth += 1
                i += 2
                continue
            if s.startswith("\\}", i):
                depth -= 1
                if depth == 0 and i < n - 2:
                    return None
                i += 2
                continue
            i += 1
        if depth == 0:
            return "\\{", "\\}", s[2:-2].strip()
    open_ch, close_ch = s[0], s[-1]
    valid_pair = (
        (open_ch == "(" and close_ch in ")]")
        or (open_ch == "[" and close_ch in ")]")
        or (open_ch == "{" and close_ch == "}")
    )
    if not valid_pair:
        return None
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and i < n - 1:
                return None
        i += 1
    return (open_ch, close_ch, s[1:-1].strip()) if depth == 0 else None


_MathToken = tuple[str, Any]


def _tokenize_math(expr: str) -> list[_MathToken] | None:
    tokens: list[_MathToken] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and expr[i + 1].isdigit()):
            m = _MATH_NUM_RE.match(expr[i:])
            if not m:
                return None
            tokens.append(("num", float(m.group(0))))
            i += len(m.group(0))
            continue
        if ch == "\\":
            m = _LATEX_IDENT_RE.match(expr[i:])
            if not m:
                return None
            tokens.append(("ident", m.group(1)))
            i += len(m.group(0))
            continue
        if ch.isascii() and ch.isalpha():
            m = _ALPHA_RUN_RE.match(expr[i:])
            word = m.group(0) if m else ch
            if word in _KNOWN_FUNCS or word in _KNOWN_CONSTS:
                tokens.append(("ident", word))
            else:
                for letter in word:
                    tokens.append(("ident", letter))
            i += len(word)
            continue
        if ch in "+-*/^_()[]{}!%|":
            tokens.append(("op", ch))
            i += 1
            continue
        return None
    return tokens


def _c_div(a: complex, b: complex) -> complex | None:
    denom = b.real * b.real + b.imag * b.imag
    if denom == 0.0:
        return None
    out = complex((a.real * b.real + a.imag * b.imag) / denom, (a.imag * b.real - a.real * b.imag) / denom)
    return out if math.isfinite(out.real) and math.isfinite(out.imag) else None


def _c_pow(base: complex, exp: complex) -> complex | None:
    if abs(exp.imag) > 1e-12:
        return None
    p = exp.real
    if abs(base.imag) < 1e-12:
        if base.real >= 0.0:
            try:
                v = math.pow(base.real, p)
            except (ValueError, OverflowError):
                return None
            return complex(v, 0.0) if math.isfinite(v) else None
        if float(p).is_integer():
            try:
                v = math.pow(base.real, p)
            except (ValueError, OverflowError):
                return None
            return complex(v, 0.0) if math.isfinite(v) else None
        if p != 0.0:
            inv = 1.0 / p
            if abs(inv - round(inv)) < 1e-9 and abs(round(inv)) % 2 == 1:
                try:
                    v = -math.pow(-base.real, p)
                except (ValueError, OverflowError):
                    return None
                return complex(v, 0.0) if math.isfinite(v) else None
    r = math.hypot(base.real, base.imag)
    if r == 0.0:
        return complex(0.0, 0.0) if p > 0.0 else None
    theta = math.atan2(base.imag, base.real)
    try:
        rp = math.pow(r, p)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(rp):
        return None
    return complex(rp * math.cos(p * theta), rp * math.sin(p * theta))


def _factorial(val: float) -> float | None:
    if not math.isfinite(val) or not float(val).is_integer():
        return None
    n = int(val)
    if n < 0 or n > 170:
        return None
    return float(math.factorial(n))


def _extract_free_vars(tokens: Sequence[_MathToken]) -> set[str]:
    return {
        str(val)
        for kind, val in tokens
        if kind == "ident" and val not in _KNOWN_FUNCS and val not in _KNOWN_CONSTS and val not in ("i", "e")
    }


def _eval_tokens(tokens: Sequence[_MathToken], env: Mapping[str, float]) -> complex | None:
    pos = 0
    depth = 0
    n_toks = len(tokens)

    def peek() -> _MathToken | None:
        return tokens[pos] if pos < n_toks else None

    def match_op(op: str) -> bool:
        nonlocal pos
        if pos < n_toks and tokens[pos][0] == "op" and tokens[pos][1] == op:
            pos += 1
            return True
        return False

    def starts_implicit_mul(t: _MathToken | None) -> bool:
        if t is None:
            return False
        if t[0] in ("num", "ident"):
            return True
        return t[0] == "op" and t[1] in ("(", "{")

    def parse_expr() -> complex | None:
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

    def parse_term() -> complex | None:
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
                if right is None:
                    return None
                q = _c_div(left, right)
                if q is None:
                    return None
                left = q
            elif starts_implicit_mul(peek()):
                right = parse_power()
                if right is None:
                    return None
                left = left * right
            else:
                break
        return left

    def parse_unary() -> complex | None:
        sign = 1.0
        while True:
            if match_op("+"):
                continue
            if match_op("-"):
                sign = -sign
                continue
            break
        v = parse_power()
        if v is None:
            return None
        return v if sign == 1.0 else complex(-v.real, -v.imag)

    def parse_power() -> complex | None:
        nonlocal depth
        depth += 1
        if depth > _MAX_MATH_DEPTH:
            depth -= 1
            return None
        try:
            base = parse_postfix()
            if base is None:
                return None
            if match_op("^"):
                exp = parse_unary()
                if exp is None:
                    return None
                base = _c_pow(base, exp)
            return base
        finally:
            depth -= 1

    def parse_postfix() -> complex | None:
        val = parse_primary()
        if val is None:
            return None
        while True:
            if match_op("%"):
                val = complex(val.real / 100.0, val.imag / 100.0)
            elif match_op("!"):
                if abs(val.imag) > 1e-12:
                    return None
                f = _factorial(val.real)
                if f is None:
                    return None
                val = complex(f, 0.0)
            else:
                break
        return val

    def parse_group_arg() -> complex | None:
        if match_op("{"):
            v = parse_expr()
            return v if (v is not None and match_op("}")) else None
        if match_op("("):
            v = parse_expr()
            return v if (v is not None and match_op(")")) else None
        return parse_unary()

    def parse_subscript() -> complex | None:
        if match_op("{"):
            v = parse_expr()
            return v if (v is not None and match_op("}")) else None
        if match_op("("):
            v = parse_expr()
            return v if (v is not None and match_op(")")) else None
        return parse_primary()

    def apply_real_func(name: str, arg: complex) -> complex | None:
        if name == "abs":
            return complex(math.hypot(arg.real, arg.imag), 0.0)
        if name == "sqrt":
            return _c_pow(arg, complex(0.5, 0.0))
        if abs(arg.imag) > 1e-12:
            return None
        x = arg.real
        try:
            if name == "sin":
                v = math.sin(x)
            elif name == "cos":
                v = math.cos(x)
            elif name == "tan":
                v = math.tan(x)
            elif name == "csc":
                s = math.sin(x)
                if s == 0.0:
                    return None
                v = 1.0 / s
            elif name == "sec":
                c = math.cos(x)
                if c == 0.0:
                    return None
                v = 1.0 / c
            elif name == "cot":
                t = math.tan(x)
                if t == 0.0:
                    return None
                v = 1.0 / t
            elif name == "arcsin":
                v = math.asin(x)
            elif name == "arccos":
                v = math.acos(x)
            elif name == "arctan":
                v = math.atan(x)
            elif name == "sinh":
                v = math.sinh(x)
            elif name == "cosh":
                v = math.cosh(x)
            elif name == "tanh":
                v = math.tanh(x)
            elif name == "ln":
                v = math.log(x)
            elif name == "log":
                v = math.log10(x)
            elif name == "exp":
                v = math.exp(x)
            else:
                return None
        except (ValueError, OverflowError, ZeroDivisionError):
            return None
        return complex(v, 0.0) if math.isfinite(v) else None

    def parse_primary() -> complex | None:
        nonlocal pos
        t = peek()
        if t is None:
            return None
        kind, val = t
        if kind == "num":
            pos += 1
            return complex(float(val), 0.0)
        if kind == "op" and val == "(":
            pos += 1
            inner = parse_expr()
            return inner if (inner is not None and match_op(")")) else None
        if kind == "op" and val == "{":
            pos += 1
            inner = parse_expr()
            return inner if (inner is not None and match_op("}")) else None
        if kind == "op" and val == "|":
            pos += 1
            inner = parse_expr()
            if inner is None or not match_op("|"):
                return None
            return complex(math.hypot(inner.real, inner.imag), 0.0)
        if kind == "ident":
            pos += 1
            name = str(val)
            if name == "pi":
                return complex(math.pi, 0.0)
            if name == "e":
                return complex(math.e, 0.0)
            if name == "i":
                return complex(0.0, 1.0)
            if name == "frac":
                num = parse_group_arg()
                den = parse_group_arg() if num is not None else None
                return _c_div(num, den) if (num is not None and den is not None) else None
            if name == "binom":
                n_val = parse_group_arg()
                k_val = parse_group_arg() if n_val is not None else None
                if n_val is None or k_val is None or abs(n_val.imag) > 1e-12 or abs(k_val.imag) > 1e-12:
                    return None
                nf = _factorial(n_val.real)
                kf = _factorial(k_val.real)
                diff = _factorial(n_val.real - k_val.real)
                if nf is None or kf is None or diff is None:
                    return None
                return complex(nf / (kf * diff), 0.0)
            if name == "sqrt":
                root = complex(2.0, 0.0)
                if match_op("["):
                    r = parse_expr()
                    if r is None or not match_op("]"):
                        return None
                    root = r
                arg = parse_group_arg()
                if arg is None:
                    return None
                inv = _c_div(complex(1.0, 0.0), root)
                return _c_pow(arg, inv) if inv is not None else None
            if name in _KNOWN_FUNCS:
                log_base: complex | None = None
                if name == "log" and match_op("_"):
                    log_base = parse_subscript()
                    if log_base is None:
                        return None
                func_pow: complex | None = None
                if match_op("^"):
                    func_pow = parse_unary()
                    if func_pow is None:
                        return None
                if name == "log" and log_base is None and match_op("_"):
                    log_base = parse_subscript()
                    if log_base is None:
                        return None
                arg = parse_group_arg()
                if arg is None:
                    return None
                if name == "log" and log_base is not None:
                    if abs(arg.imag) > 1e-12 or abs(log_base.imag) > 1e-12:
                        return None
                    if arg.real <= 0.0 or log_base.real <= 0.0 or log_base.real == 1.0:
                        return None
                    try:
                        v = math.log(arg.real) / math.log(log_base.real)
                    except (ValueError, OverflowError, ZeroDivisionError):
                        return None
                    base = complex(v, 0.0) if math.isfinite(v) else None
                else:
                    base = apply_real_func(name, arg)
                if base is None:
                    return None
                return _c_pow(base, func_pow) if func_pow is not None else base
            bound = env.get(name)
            if bound is not None:
                return complex(bound, 0.0)
            return None
        return None

    result = parse_expr()
    if result is None or pos != n_toks:
        return None
    if not (math.isfinite(result.real) and math.isfinite(result.imag)):
        return None
    return result


def _math_atom_equal(a: str, b: str) -> bool:
    if not a or not b:
        return False
    ca = re.sub(r"\s+", "", a)
    cb = re.sub(r"\s+", "", b)
    if ca == cb:
        return True
    if re.fullmatch(r"[A-Za-z]{2,}", ca) and re.fullmatch(r"[A-Za-z]{2,}", cb):
        return ca.lower() == cb.lower()
    if _BASE_RADIX_RE.fullmatch(ca) or _BASE_RADIX_RE.fullmatch(cb):
        return _SUB_BRACES_RE.sub(r"_\1", ca).lower() == _SUB_BRACES_RE.sub(r"_\1", cb).lower()
    if "\\pm" in a or "\\pm" in b:
        a_plus, a_minus = a.replace("\\pm", "+"), a.replace("\\pm", "-")
        b_plus, b_minus = b.replace("\\pm", "+"), b.replace("\\pm", "-")
        return (_math_atom_equal(a_plus, b_plus) and _math_atom_equal(a_minus, b_minus)) or (
            _math_atom_equal(a_plus, b_minus) and _math_atom_equal(a_minus, b_plus)
        )

    def norm_inf(x: str) -> str:
        x = re.sub(r"^\+", "", x)
        x = re.sub(r"^\\+", r"\\", x)
        return re.sub(r"\\infty|\binfinity\b|\binf\b", "INF", x, flags=re.IGNORECASE)

    if "INF" in norm_inf(ca) or "INF" in norm_inf(cb):
        return norm_inf(ca) == norm_inf(cb)

    ta = _tokenize_math(a)
    tb = _tokenize_math(b)
    if ta is None or tb is None:
        return False
    vars_a = _extract_free_vars(ta)
    vars_b = _extract_free_vars(tb)
    all_vars = vars_a | vars_b
    if not all_vars:
        va = _eval_tokens(ta, {})
        vb = _eval_tokens(tb, {})
        return va is not None and vb is not None and _complex_approx_equal(va, vb)
    var_list = sorted(all_vars)
    for trial in range(4):
        env = {v: 1.7320508075 + 0.4142135623 * idx + 0.2718281828 * trial for idx, v in enumerate(var_list)}
        va = _eval_tokens(ta, env)
        vb = _eval_tokens(tb, env)
        if va is None or vb is None or not _complex_approx_equal(va, vb):
            return False
    return True


def _strip_leading_assignment(s: str) -> str:
    m = _LEADING_ASSIGN_RE.match(s)
    return m.group(1).strip() if m else s


def _unordered_list_equal(a: Sequence[str], b: Sequence[str], depth: int) -> bool:
    if len(a) != len(b) or len(a) > 12:
        return False
    used = [False] * len(b)
    for item_a in a:
        found = False
        for j, item_b in enumerate(b):
            if not used[j] and _math_equal_normalized(item_a, item_b, depth + 1):
                used[j] = True
                found = True
                break
        if not found:
            return False
    return True


def _math_equal_normalized(a: str, b: str, depth: int = 0) -> bool:
    if not a or not b or depth > _MAX_MATH_DEPTH:
        return False
    a_has_eq = "=" in a
    b_has_eq = "=" in b
    if a_has_eq != b_has_eq:
        sa = _strip_leading_assignment(a)
        sb = _strip_leading_assignment(b)
        if sa != a or sb != b:
            return _math_equal_normalized(sa, sb, depth + 1)
        return False
    if a_has_eq and b_has_eq:
        a_parts = a.split("=")
        b_parts = b.split("=")
        if len(a_parts) == 2 and len(b_parts) == 2:
            a0, a1 = a_parts[0].strip(), a_parts[1].strip()
            b0, b1 = b_parts[0].strip(), b_parts[1].strip()
            return (
                _math_equal_normalized(a0, b0, depth + 1) and _math_equal_normalized(a1, b1, depth + 1)
            ) or (
                _math_equal_normalized(a0, b1, depth + 1) and _math_equal_normalized(a1, b0, depth + 1)
            )

    ba = _unwrap_outer_brackets(a)
    bb = _unwrap_outer_brackets(b)
    if ba is not None and bb is not None and ba[0] in ("\\{", "{") and bb[0] in ("\\{", "{"):
        return _unordered_list_equal(_split_top_level_commas(ba[2]), _split_top_level_commas(bb[2]), depth)
    if ba is not None and bb is not None and ba[0] in ("(", "["):
        pa = _split_top_level_commas(ba[2])
        pb = _split_top_level_commas(bb[2])
        if len(pa) > 1 or len(pb) > 1 or ba[0] != "(" or ba[1] != ")":
            if ba[0] != bb[0] or ba[1] != bb[1] or len(pa) != len(pb):
                return False
            return all(_math_equal_normalized(el_a, el_b, depth + 1) for el_a, el_b in zip(pa, pb))

    list_a = _split_top_level_commas(a)
    list_b = _split_top_level_commas(b)
    if len(list_a) == 1 and "\\pm" in list_a[0]:
        list_a = [list_a[0].replace("\\pm", "+", 1).strip(), list_a[0].replace("\\pm", "-", 1).strip()]
    if len(list_b) == 1 and "\\pm" in list_b[0]:
        list_b = [list_b[0].replace("\\pm", "+", 1).strip(), list_b[0].replace("\\pm", "-", 1).strip()]
    if len(list_a) > 1 or len(list_b) > 1:
        if len(list_a) != len(list_b):
            return False
        return _unordered_list_equal(list_a, list_b, depth)

    return _math_atom_equal(a, b)


def _strip_trailing_unit(raw: str) -> str | None:
    trimmed = re.sub(r"[.;]+$", "", raw.strip()).strip()
    m = _LATEX_UNIT_RE.match(trimmed)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = _PLAIN_UNIT_RE.match(trimmed)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return None


def math_equivalence_matches(output: str, reference: str | None) -> bool:
    """MATH-500 mathematical equivalence matching the server's ``mathEquivalenceMatches``."""
    if reference is None:
        return False
    raw_got = extract_math_answer(output)
    raw_want = extract_math_answer(reference)
    if not raw_got or not raw_want or len(raw_got) > _MAX_MATH_LEN or len(raw_want) > _MAX_MATH_LEN:
        return False
    got = _normalize_math_raw(raw_got)
    want = _normalize_math_raw(raw_want)
    if not got or not want:
        return False
    if _math_equal_normalized(got, want):
        return True
    stripped_got = _strip_trailing_unit(raw_got)
    stripped_want = _strip_trailing_unit(raw_want)
    if (stripped_got is not None) != (stripped_want is not None):
        next_got = _normalize_math_raw(stripped_got) if stripped_got is not None else got
        next_want = _normalize_math_raw(stripped_want) if stripped_want is not None else want
        if next_got and next_want:
            return _math_equal_normalized(next_got, next_want)
    return False


# --------------------------------------------------------------------------- IFEval

_ABBREVIATIONS_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|Inc|Ltd|Co|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)
_SENTENCE_TERMINATORS = frozenset({".", "!", "?", "\u2026"})
_TRAILING_CLOSERS = frozenset({'"', "'", "\u201d", "\u2019", ")", "]"})
_CONSTRAINED_OPTIONS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")

_SCRIPT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kn", re.compile(r"[\u0C80-\u0CFF]")),
    ("pa", re.compile(r"[\u0A00-\u0A7F]")),
    ("gu", re.compile(r"[\u0A80-\u0AFF]")),
    ("te", re.compile(r"[\u0C00-\u0C7F]")),
    ("ta", re.compile(r"[\u0B80-\u0BFF]")),
    ("th", re.compile(r"[\u0E00-\u0E7F]")),
    ("bn", re.compile(r"[\u0980-\u09FF]")),
    ("ko", re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF]")),
    ("he", re.compile(r"[\u0590-\u05FF]")),
    ("el", re.compile(r"[\u0370-\u03FF]")),
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_HAN_RE = re.compile(r"[\u4E00-\u9FFF]")
_LATIN_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")

_STOPWORDS: dict[str, frozenset[str]] = {
    "hi": frozenset(["है", "हैं", "के", "में", "की", "और", "को", "से", "पर", "एक", "था", "नहीं", "यह", "कि", "करने", "लिए", "साथ", "किया", "इस", "होता"]),
    "mr": frozenset(["आहे", "आहेत", "नाही", "आणि", "च्या", "मध्ये", "पासून", "पण", "त्या", "ती", "तो", "हे", "केले", "करून", "असून", "किंवा", "येथे", "होते", "असे", "साठी"]),
    "ne": frozenset(["छ", "छन्", "थियो", "र", "को", "मा", "गर्न", "गरेको", "हुन", "तथा", "भने", "यो", "लागि", "पनि", "नै", "बाट", "हो", "गर्छन्", "थिए", "भएको"]),
    "ar": frozenset(["في", "من", "على", "إلى", "هذا", "هذه", "التي", "الذي", "عن", "مع", "أن", "إن", "كان", "لا", "ما", "هو", "هي", "كما", "بعد", "بين"]),
    "fa": frozenset(["است", "در", "از", "این", "برای", "می", "را", "که", "به", "با", "یک", "ها", "های", "بود", "شود", "کرد", "آن", "تا", "هم", "خود"]),
    "ur": frozenset(["ہے", "ہیں", "اور", "میں", "کا", "کی", "کے", "کو", "سے", "پر", "یہ", "ایک", "تھا", "نہیں", "کہ", "بھی", "اس", "ہوتا", "لئے", "کرنے"]),
    "ru": frozenset(["и", "в", "не", "на", "что", "это", "для", "как", "из", "по", "или", "быть", "он", "она", "они", "мы", "вы", "но", "так", "все"]),
    "bg": frozenset(["че", "за", "на", "от", "да", "не", "са", "се", "ще", "като", "това", "един", "или", "който", "които", "също", "може", "при", "след", "така"]),
    "uk": frozenset(["і", "в", "на", "що", "це", "для", "як", "з", "по", "або", "він", "вона", "вони", "але", "та", "до", "від", "про", "при", "які"]),
    "en": frozenset(["the", "and", "is", "of", "to", "in", "that", "it", "for", "on", "with", "as", "are", "this", "was", "have", "from", "not", "you", "your", "hello", "yes", "please", "thanks", "thank", "good", "morning", "what", "how", "why", "where", "when", "who", "would", "should", "about", "there", "their", "they", "she", "but", "my"]),
    "de": frozenset(["der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "für", "auf", "zu", "den", "von", "sich", "des", "dem", "im", "auch", "wie", "guten", "morgen", "abend", "danke", "bitte", "nein", "gut", "sehr", "ich", "wir", "haben", "sein", "werden", "kann", "sind", "oder", "aber", "wenn", "noch", "nur", "schon", "mehr", "über", "heute", "welt", "tschüss", "tschuss"]),
    "fi": frozenset(["ja", "on", "ei", "että", "hän", "ole", "ovat", "mutta", "kuin", "myös", "se", "oli", "kun", "niin", "tai", "sen", "voi", "sekä", "jos", "he", "moi", "terve", "kiitos", "hyvä", "hyvää", "huomenta", "päivää", "minä", "sinä", "maailma", "ystävä"]),
    "it": frozenset(["che", "il", "la", "di", "un", "una", "per", "con", "non", "sono", "della", "degli", "nel", "nella", "del", "dei", "gli", "anche", "come", "questo", "ciao", "buongiorno", "buonasera", "grazie", "prego", "bene", "molto", "amici", "tutto", "tutti", "siamo", "essere", "avere", "oggi", "questa", "questi", "queste", "dove", "perché", "perche"]),
    "pt": frozenset(["que", "de", "do", "da", "em", "um", "uma", "para", "com", "não", "por", "mais", "como", "são", "dos", "das", "seu", "sua", "foi", "está", "olá", "ola", "obrigado", "obrigada", "bom", "boa", "sim", "tarde", "noite", "muito", "tudo", "você", "voce", "nós", "eles", "agora", "também", "tambem", "fazer", "isso", "onde"]),
    "sw": frozenset(["na", "ya", "wa", "kwa", "ni", "katika", "la", "za", "ili", "au", "kama", "kuwa", "hii", "hayo", "watu", "sana", "pia", "lakini", "kutoka", "baada", "habari", "jambo", "asante", "karibu", "nzuri", "sawa", "mimi", "wewe", "yeye", "sisi", "wao", "rafiki"]),
    "es": frozenset(["el", "la", "de", "que", "y", "en", "los", "las", "por", "para", "con", "del", "una", "un", "es", "son", "como", "más", "pero", "este", "hola", "buenos", "buenas", "días", "dias", "tardes", "noches", "gracias", "amigo", "amigos", "amiga", "muy", "todos", "estoy", "eres", "soy", "nosotros", "ustedes", "ellos", "ella", "aquí", "aqui", "ahora", "también", "tambien", "puede", "hacer", "tengo", "tiene", "donde", "cuando", "cómo", "qué", "adios", "adiós", "mundo"]),
    "fr": frozenset(["le", "la", "les", "de", "des", "du", "et", "est", "dans", "pour", "pas", "que", "une", "un", "avec", "sur", "qui", "sont", "mais", "plus", "bonjour", "bonsoir", "salut", "merci", "beaucoup", "oui", "bien", "très", "tres", "vous", "nous", "je", "cette", "aussi", "tout", "toujours", "être", "etre", "avoir", "faire", "ici", "monde", "ami", "amis"]),
    "vi": frozenset(["và", "của", "là", "trong", "có", "được", "cho", "các", "một", "không", "những", "người", "này", "với", "từ", "để", "về", "như", "khi", "đã"]),
    "nl": frozenset(["de", "het", "een", "van", "en", "in", "is", "op", "te", "dat", "die", "voor", "met", "zijn", "niet", "aan", "ook", "als", "maar", "om", "goedemorgen", "goedendag", "bedankt", "alsjeblieft", "goed", "heel", "jij", "wij", "jullie", "zij", "hebben", "bent", "wereld", "vriend", "vrienden", "vandaag", "waar", "wanneer", "hoe"]),
    "pl": frozenset(["i", "w", "na", "z", "do", "nie", "się", "że", "jest", "to", "o", "od", "po", "za", "jak", "ale", "przez", "dla", "tym", "są", "cześć", "czesc", "dzień", "dzien", "dobry", "dziękuję", "dziekuje", "proszę", "prosze", "dobrze", "bardzo", "jestem", "świat", "przyjaciel"]),
    "tr": frozenset(["ve", "bir", "bu", "için", "ile", "da", "de", "olan", "olarak", "daha", "çok", "en", "gibi", "ama", "ne", "var", "her", "kadar", "sonra", "ancak", "merhaba", "selam", "teşekkür", "tesekkur", "evet", "hayır", "hayir", "güzel", "guzel", "iyi", "günler", "gunler", "dünya", "dunya", "arkadaş", "arkadas"]),
    "sv": frozenset(["och", "att", "det", "som", "en", "på", "är", "av", "för", "med", "till", "den", "har", "de", "inte", "om", "ett", "men", "från", "kan", "hej", "hallå", "tack", "morgon", "bra", "mycket", "jag", "världen", "vän", "här", "idag"]),
    "id": frozenset(["yang", "dan", "di", "dari", "untuk", "dengan", "ini", "itu", "pada", "adalah", "tidak", "dalam", "ke", "juga", "atau", "akan", "oleh", "sebagai", "bisa", "ada", "halo", "selamat", "pagi", "siang", "malam", "terima", "kasih", "baik", "saya", "kamu", "kita", "kami", "mereka", "teman", "dunia"]),
}


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_alnum_unicode(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "N")


def _is_word_char(ch: str) -> bool:
    return ch == "_" or _is_alnum_unicode(ch)


def _is_letter_or_mark(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "M")


def _extract_unicode_words(text: str, *, allow_digits: bool = True) -> list[str]:
    pred = _is_alnum_unicode if allow_digits else _is_letter
    words: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if pred(text[i]):
            start = i
            while i < n and pred(text[i]):
                i += 1
            while i + 1 < n and text[i] in ("'", "\u2019") and pred(text[i + 1]):
                i += 1
                while i < n and pred(text[i]):
                    i += 1
            words.append(text[start:i])
        else:
            i += 1
    return words


def _extract_lang_words(text: str) -> list[str]:
    lower = text.lower()
    words: list[str] = []
    i = 0
    n = len(lower)
    while i < n:
        if _is_letter_or_mark(lower[i]):
            start = i
            while i < n and _is_letter_or_mark(lower[i]):
                i += 1
            words.append(lower[start:i])
        else:
            i += 1
    return words


def _check_relation(actual: int, threshold: float, relation: Any) -> bool:
    rel = relation.strip().lower() if isinstance(relation, str) else "at least"
    if rel == "less than":
        return actual < threshold
    return actual >= threshold


def _kw_num(val: Any, fallback: float = 0.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return fallback
    return float(val)


def _kw_str(val: Any, fallback: str = "") -> str:
    return val if isinstance(val, str) else fallback


def _kw_str_list(val: Any) -> list[str]:
    return [x for x in val if isinstance(x, str)] if isinstance(val, list) else []


def _count_words(text: str) -> int:
    return len(_extract_unicode_words(text, allow_digits=True))


def _count_sentences(text: str) -> int:
    cleaned = _ABBREVIATIONS_RE.sub(lambda m: m.group(0)[:-1], text.strip())
    cleaned = re.sub(r"(\d)\.(\d)", r"\1_\2", cleaned)
    if not cleaned:
        return 0
    count = 0
    seg_start = 0
    i = 0
    n = len(cleaned)
    while i < n:
        if cleaned[i] in _SENTENCE_TERMINATORS:
            punct_start = i
            while i < n and cleaned[i] in _SENTENCE_TERMINATORS:
                i += 1
            while i < n and cleaned[i] in _TRAILING_CLOSERS:
                i += 1
            if i == n or cleaned[i].isspace():
                segment = cleaned[seg_start:punct_start].strip()
                if any(_is_alnum_unicode(ch) for ch in segment):
                    count += 1
                while i < n and cleaned[i].isspace():
                    i += 1
                seg_start = i
                continue
        else:
            i += 1
    if seg_start < n:
        tail = cleaned[seg_start:].strip()
        if any(_is_alnum_unicode(ch) for ch in tail):
            count += 1
    return count


def _score_stopwords(words: Sequence[str], candidates: Sequence[str]) -> str:
    best_lang = candidates[0] if candidates else "en"
    best_score = -1
    for lang in candidates:
        sw = _STOPWORDS.get(lang)
        if sw is None:
            continue
        score = sum(1 for w in words if w in sw)
        if score > best_score:
            best_score = score
            best_lang = lang
    return best_lang


def detect_language(text: str) -> str:
    """Lightweight deterministic language detector matching the server's ``detectLanguage``."""
    trimmed = text.strip()
    if not trimmed:
        return "unknown"

    max_unique = 0
    unique_lang: str | None = None
    for lang, pat in _SCRIPT_RULES:
        c = len(pat.findall(trimmed))
        if c > max_unique:
            max_unique = c
            unique_lang = lang

    deva = len(_DEVANAGARI_RE.findall(trimmed))
    arab = len(_ARABIC_RE.findall(trimmed))
    cyrl = len(_CYRILLIC_RE.findall(trimmed))
    kana = len(_KANA_RE.findall(trimmed))
    han = len(_HAN_RE.findall(trimmed))
    latin = len(_LATIN_RE.findall(trimmed))

    buckets = [
        ("unique", max_unique),
        ("deva", deva),
        ("arab", arab),
        ("cyrl", cyrl),
        ("cjk", kana + han),
        ("latin", latin),
    ]
    buckets.sort(key=lambda b: b[1], reverse=True)
    top_kind, top_count = buckets[0]
    if top_count == 0:
        return "unknown"

    words = _extract_lang_words(trimmed)

    if top_kind == "unique" and unique_lang is not None:
        return unique_lang
    if top_kind == "cjk":
        return "ja" if kana > 0 else "zh"
    if top_kind == "deva":
        if "\u0933" in trimmed:
            return "mr"
        return _score_stopwords(words, ("hi", "mr", "ne"))
    if top_kind == "arab":
        if re.search(r"[ٹڈڑںےہھ]", trimmed):
            return "ur"
        if len(re.findall(r"[پچژگ]", trimmed)) >= 2:
            return "fa"
        return _score_stopwords(words, ("ar", "fa", "ur"))
    if top_kind == "cyrl":
        if re.search(r"[іїєґ]", trimmed, re.IGNORECASE):
            return "uk"
        bg_hard = len(re.findall(r"ъ", trimmed, re.IGNORECASE))
        ru_unique = len(re.findall(r"[ыэё]", trimmed, re.IGNORECASE))
        if bg_hard > ru_unique and bg_hard >= 2:
            return "bg"
        if ru_unique >= 2:
            return "ru"
        return _score_stopwords(words, ("ru", "bg", "uk"))

    if re.search(r"[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỷỹ]", trimmed, re.IGNORECASE):
        return "vi"

    latin_candidates = ("en", "de", "fi", "it", "pt", "sw", "es", "fr", "nl", "pl", "tr", "sv", "id")
    best_lang = "unknown"
    best_score = 0.0
    for lang in latin_candidates:
        sw = _STOPWORDS.get(lang, frozenset())
        score = float(sum(1 for w in words if w in sw))
        if lang == "de" and re.search(r"[äöüß]", trimmed, re.IGNORECASE):
            score += 1.5
        if lang == "fi" and re.search(r"[äö]", trimmed, re.IGNORECASE) and "ß" not in trimmed:
            score += 1.0
        if lang == "pt" and re.search(r"[ãõç]", trimmed, re.IGNORECASE):
            score += 2.0
        if lang == "es" and re.search(r"[ñ¿¡]", trimmed, re.IGNORECASE):
            score += 2.0
        if lang == "fr" and re.search(r"[œç]", trimmed, re.IGNORECASE):
            score += 1.5
        if lang == "pl" and re.search(r"[ąćęłńśźż]", trimmed, re.IGNORECASE):
            score += 2.5
        if lang == "tr" and re.search(r"[ğĞıİŞşçÇöÖüÜ]", trimmed):
            score += 2.5
        if lang == "sv" and re.search(r"å", trimmed, re.IGNORECASE):
            score += 2.0
        if score > best_score:
            best_score = score
            best_lang = lang
    return best_lang


def _check_no_comma(output: str, _kw: Mapping[str, Any]) -> bool:
    return "," not in output


def _check_number_highlighted_sections(output: str, kw: Mapping[str, Any]) -> bool:
    min_hl = _kw_num(kw.get("num_highlights"), 1)
    count = 0
    for m in re.finditer(r"\*\*([^*\n]+)\*\*|\*([^*\n]+)\*", output):
        inner = (m.group(1) or m.group(2) or "").strip()
        if inner:
            count += 1
    return count >= min_hl


def _check_number_bullet_lists(output: str, kw: Mapping[str, Any]) -> bool:
    expected = _kw_num(kw.get("num_bullets"), 1)
    stars = len(re.findall(r"^[ \t]*\*[ \t]+\S.*$", output, re.MULTILINE))
    dashes = len(re.findall(r"^[ \t]*-[ \t]+\S.*$", output, re.MULTILINE))
    return stars + dashes == expected


def _check_json_format(output: str, _kw: Mapping[str, Any]) -> bool:
    candidate = output.strip()
    candidate = re.sub(r"^```(?:json|JSON)?\s*\r?\n?", "", candidate)
    candidate = re.sub(r"\r?\n?```\s*$", "", candidate).strip()
    if not candidate:
        return False
    try:
        json.loads(candidate)
    except ValueError:
        return False
    return True


def _check_title(output: str, _kw: Mapping[str, Any]) -> bool:
    for m in re.finditer(r"<<([^\n<>]+)>>", output):
        if m.group(1).strip():
            return True
    return False


def _check_multiple_sections(output: str, kw: Mapping[str, Any]) -> bool:
    raw_splitter = kw.get("section_spliter")
    if raw_splitter is None:
        raw_splitter = kw.get("section_splitter")
    splitter = _kw_str(raw_splitter, "SECTION").strip()
    min_sections = _kw_num(kw.get("num_sections"), 1)
    if not splitter:
        return False
    matches = re.findall(rf"\s?{re.escape(splitter)}\s?\d+\s?", output)
    return len(matches) >= min_sections


def _check_constrained_response(output: str, _kw: Mapping[str, Any]) -> bool:
    trimmed = output.strip()
    return any(opt in trimmed for opt in _CONSTRAINED_OPTIONS)


def _check_number_placeholders(output: str, kw: Mapping[str, Any]) -> bool:
    min_ph = _kw_num(kw.get("num_placeholders"), 1)
    return len(re.findall(r"\[[^\[\]]+\]", output)) >= min_ph


def _check_postscript(output: str, kw: Mapping[str, Any]) -> bool:
    marker = _kw_str(kw.get("postscript_marker"), "P.S.").strip()
    if not marker:
        return False
    lower = output.lower()
    upper = marker.upper()
    if upper in ("P.P.S", "P.P.S."):
        return bool(re.search(r"p\.\s?p\.\s?s\.?", lower, re.IGNORECASE))
    if upper in ("P.S.", "P.S"):
        return bool(re.search(r"p\.\s?s\.", lower, re.IGNORECASE))
    return marker.lower() in lower


def _check_keywords_existence(output: str, kw: Mapping[str, Any]) -> bool:
    keywords = _kw_str_list(kw.get("keywords"))
    if not keywords:
        return True
    lower = output.lower()
    return all((not k.strip()) or (k.strip().lower() in lower) for k in keywords)


def _check_keyword_frequency(output: str, kw: Mapping[str, Any]) -> bool:
    keyword = _kw_str(kw.get("keyword")).strip()
    freq = _kw_num(kw.get("frequency"), 1)
    if not keyword:
        return False
    matches = re.findall(re.escape(keyword), output, re.IGNORECASE)
    return _check_relation(len(matches), freq, kw.get("relation"))


def _check_forbidden_words(output: str, kw: Mapping[str, Any]) -> bool:
    forbidden = _kw_str_list(kw.get("forbidden_words"))
    n = len(output)
    for word in forbidden:
        trimmed = word.strip()
        if not trimmed:
            continue
        pat = re.compile(re.escape(trimmed), re.IGNORECASE)
        for m in pat.finditer(output):
            before_ok = m.start() == 0 or not _is_word_char(output[m.start() - 1])
            after_ok = m.end() == n or not _is_word_char(output[m.end()])
            if before_ok and after_ok:
                return False
    return True


def _check_letter_frequency(output: str, kw: Mapping[str, Any]) -> bool:
    letter = _kw_str(kw.get("letter")).lower()
    freq = _kw_num(kw.get("let_frequency"), 1)
    if not letter:
        return False
    count = output.lower().count(letter) if len(letter) == 1 else sum(1 for ch in output.lower() if ch == letter)
    return _check_relation(count, freq, kw.get("let_relation"))


def _check_number_words(output: str, kw: Mapping[str, Any]) -> bool:
    return _check_relation(_count_words(output), _kw_num(kw.get("num_words"), 0), kw.get("relation"))


def _check_number_sentences(output: str, kw: Mapping[str, Any]) -> bool:
    return _check_relation(_count_sentences(output), _kw_num(kw.get("num_sentences"), 0), kw.get("relation"))


def _check_number_paragraphs(output: str, kw: Mapping[str, Any]) -> bool:
    expected = _kw_num(kw.get("num_paragraphs"), 1)
    raw = re.split(r"\s?\*\*\*\s?", output)
    valid_count = len(raw)
    for i, part in enumerate(raw):
        if not part.strip():
            if i == 0 or i == len(raw) - 1:
                valid_count -= 1
            else:
                return False
    return valid_count == expected


def _check_nth_paragraph_first_word(output: str, kw: Mapping[str, Any]) -> bool:
    expected_paras = _kw_num(kw.get("num_paragraphs"), 1)
    nth = int(_kw_num(kw.get("nth_paragraph"), 1))
    first_word = _kw_str(kw.get("first_word")).strip().lower()
    if not first_word or nth < 1:
        return False
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", output.strip()) if p.strip()]
    if len(paragraphs) != expected_paras or nth > len(paragraphs):
        return False
    target = paragraphs[nth - 1]
    tokens = target.split()
    if not tokens:
        return False
    first_token = re.sub(r'^["\'“”‘’(\[]+|["\'“”‘’.,!?;:)\]]+$', "", tokens[0]).lower()
    return first_token == first_word


def _check_english_capital(output: str, _kw: Mapping[str, Any]) -> bool:
    if not re.search(r"[A-Za-z]", output):
        return False
    return output == output.upper()


def _check_english_lowercase(output: str, _kw: Mapping[str, Any]) -> bool:
    if not re.search(r"[A-Za-z]", output):
        return False
    return output == output.lower()


def _check_capital_word_frequency(output: str, kw: Mapping[str, Any]) -> bool:
    words = _extract_unicode_words(output, allow_digits=False)
    cap_count = sum(1 for w in words if w == w.upper() and w != w.lower())
    return _check_relation(cap_count, _kw_num(kw.get("capital_frequency"), 1), kw.get("capital_relation"))


def _check_end_checker(output: str, kw: Mapping[str, Any]) -> bool:
    phrase = re.sub(r'^"+|"+$', "", _kw_str(kw.get("end_phrase")).strip()).strip().lower()
    if not phrase:
        return False
    cleaned = re.sub(r'^"+|"+$', "", output.strip()).strip().lower()
    return cleaned.endswith(phrase)


def _check_quotation(output: str, _kw: Mapping[str, Any]) -> bool:
    trimmed = output.strip()
    return len(trimmed) > 1 and trimmed.startswith('"') and trimmed.endswith('"')


def _check_repeat_prompt(output: str, kw: Mapping[str, Any]) -> bool:
    prompt = _kw_str(kw.get("prompt_to_repeat")).strip().lower()
    if not prompt:
        return False
    return output.strip().lower().startswith(prompt)


def _check_two_responses(output: str, _kw: Mapping[str, Any]) -> bool:
    raw = output.split("******")
    valid: list[str] = []
    for i, part in enumerate(raw):
        trimmed = part.strip()
        if not trimmed:
            if i != 0 and i != len(raw) - 1:
                return False
        else:
            valid.append(trimmed)
    return len(valid) == 2 and valid[0] != valid[1]


def _check_response_language(output: str, kw: Mapping[str, Any]) -> bool:
    expected = _kw_str(kw.get("language")).strip().lower()
    if not expected:
        return False
    return detect_language(output) == expected


_IFEVAL_VERIFIERS: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "punctuation:no_comma": _check_no_comma,
    "detectable_format:number_highlighted_sections": _check_number_highlighted_sections,
    "detectable_format:number_bullet_lists": _check_number_bullet_lists,
    "detectable_format:json_format": _check_json_format,
    "detectable_format:title": _check_title,
    "detectable_format:multiple_sections": _check_multiple_sections,
    "detectable_format:constrained_response": _check_constrained_response,
    "detectable_content:number_placeholders": _check_number_placeholders,
    "detectable_content:postscript": _check_postscript,
    "keywords:existence": _check_keywords_existence,
    "keywords:frequency": _check_keyword_frequency,
    "keywords:forbidden_words": _check_forbidden_words,
    "keywords:letter_frequency": _check_letter_frequency,
    "length_constraints:number_words": _check_number_words,
    "length_constraints:number_sentences": _check_number_sentences,
    "length_constraints:number_paragraphs": _check_number_paragraphs,
    "length_constraints:nth_paragraph_first_word": _check_nth_paragraph_first_word,
    "change_case:english_capital": _check_english_capital,
    "change_case:english_lowercase": _check_english_lowercase,
    "change_case:capital_word_frequency": _check_capital_word_frequency,
    "startend:end_checker": _check_end_checker,
    "startend:quotation": _check_quotation,
    "combination:repeat_prompt": _check_repeat_prompt,
    "combination:two_responses": _check_two_responses,
    "language:response_language": _check_response_language,
}


def verify_ifeval_instruction(instruction_id: str, output: str, kwargs: Mapping[str, Any] | None = None) -> bool:
    """Evaluate one IFEval instruction ID against ``output``."""
    if not output.strip():
        return False
    fn = _IFEVAL_VERIFIERS.get(instruction_id)
    if fn is None:
        return False
    return fn(output, kwargs or {})


def ifeval_score(output: str, reference: str | None) -> float:
    """Score ``output`` against an IFEval JSON spec in ``reference`` (returns ``satisfied / total``)."""
    if reference is None:
        return 0.0
    try:
        parsed = json.loads(reference)
    except ValueError:
        return 0.0
    if not isinstance(parsed, Mapping):
        return 0.0
    raw_ids = parsed.get("instruction_id_list")
    if not isinstance(raw_ids, list) or not raw_ids:
        return 0.0
    ids = [str(x) for x in raw_ids]
    raw_kwargs = parsed.get("kwargs")
    kw_list = raw_kwargs if isinstance(raw_kwargs, list) else []
    satisfied = 0
    for i, inst_id in enumerate(ids):
        kw_raw = kw_list[i] if i < len(kw_list) else None
        kw: Mapping[str, Any] = kw_raw if isinstance(kw_raw, Mapping) else {}
        if verify_ifeval_instruction(inst_id, output, kw):
            satisfied += 1
    return _round4(satisfied / len(ids))


# --------------------------------------------------------------------------- Validator classes


class Validator:
    """A server-side check. Calling it scores locally with the same rules (1.0 or 0.0)."""

    kind = "validator"
    validator: str = ""
    default_name: str = "validator"

    def to_wire_item(self, name: str | None = None, weight: float = 1.0) -> dict[str, Any]:
        """The ``EvalRubricItem`` for this check."""
        return {"name": name or self.default_name, "kind": "validator", "validator": self.validator, "weight": weight}

    def __call__(self, output: Any, expected: Any = None) -> float:  # pragma: no cover - overridden
        """Score ``output`` (a string or a trajectory) locally."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"validators.{type(self).__name__}()"


class JSON(Validator):
    """1.0 when the output after any leading reasoning parses as JSON."""

    validator = "json"
    default_name = "valid_json"

    def __call__(self, output: Any, expected: Any = None) -> float:
        """Score ``output`` locally."""
        text, _ = _text_and_expected(output, expected)
        return 1.0 if _parses_as_json(_json_answer(text)) else 0.0


_MAX_JSON_DEPTH = 127


# Unicode White_Space, as used by Rust str::trim (Python also strips U+001C–U+001F).
_UNICODE_WHITESPACE = " \t\n\r\v\f\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


def _json_members(pairs: list[tuple[str, Any]]) -> list[Any]:
    # Keep every key and value, including overwritten members, at one container level.
    return [item for pair in pairs for item in pair]


def _check_json_number(token: str) -> None:
    # Validate the range without retaining a float per element of a large numeric array.
    if not math.isfinite(float(token)):
        raise ValueError("JSON number out of range")


def _parses_as_json(text: str) -> bool:
    """Check serde_json's depth, finite number and Unicode constraints."""
    try:
        parsed = json.loads(
            text, object_pairs_hook=_json_members, parse_int=_check_json_number,
            parse_float=_check_json_number, parse_constant=_check_json_number,
        )
    except (ValueError, RecursionError):
        return False

    # One iterator per container, including a synthetic root for scalar inputs.
    stack = [iter((parsed,))]
    while stack:
        for node in stack[-1]:
            if isinstance(node, list):
                if len(stack) > _MAX_JSON_DEPTH:
                    return False
                stack.append(iter(node))
                break
            if isinstance(node, str) and re.search(r"[\ud800-\udfff]", node):
                return False
        else:
            stack.pop()
    return True


def _json_answer(text: str) -> str:
    """Like the Rust scorer, skip whitespace only when removing leading think blocks."""
    start = 0
    while True:
        after_block = start > 0
        while start < len(text) and text[start] in _UNICODE_WHITESPACE:
            start += 1
        if not text.startswith("<think>", start):
            return text[start:] if after_block else text
        end = text.find("</think>", start)
        if end == -1:
            return ""
        start = end + len("</think>")


def _json_fenced_valid(text: str) -> bool:
    text = _json_answer(text).strip(_UNICODE_WHITESPACE)
    if not text:
        return False
    if text.startswith("```"):
        match = _JSON_FENCE_OPEN_RE.match(text)
        if match is None or not text.endswith("```"):
            return False
        body = text[match.end() : -3].rstrip(" \t")
        if not body.endswith("\n"):
            return False
        text = body.strip(_UNICODE_WHITESPACE)
    return _parses_as_json(text)


class JSONFenced(Validator):
    """1.0 for bare JSON or a single JSON block with a closing fence on its own line."""

    validator = "json_fenced"
    default_name = "valid_json_fenced"

    def __call__(self, output: Any, expected: Any = None) -> float:
        """Score ``output`` locally."""
        text, _ = _text_and_expected(output, expected)
        return 1.0 if _json_fenced_valid(text) else 0.0


class NonEmpty(Validator):
    """1.0 when the trimmed output is not empty."""

    validator = "non_empty"
    default_name = "non_empty"

    def __call__(self, output: Any, expected: Any = None) -> float:
        """Score ``output`` locally."""
        text, _ = _text_and_expected(output, expected)
        return 1.0 if text.strip() else 0.0


class ExactMatch(Validator):
    """1.0 when the trimmed output equals the record's expected answer (0.0 if it has none)."""

    validator = "exact_match"
    default_name = "exact_match"

    def __call__(self, output: Any, expected: Any = None) -> float:
        """Score ``output`` locally against ``expected`` (or the trajectory's ``expected_output``)."""
        text, exp = _text_and_expected(output, expected)
        ref = _expected_text(exp)
        if ref is None:
            return 0.0
        return 1.0 if _strip_for_reference(text, ref).strip() == ref.strip() else 0.0


_THINK_CLOSE_LINE = re.compile(r"^[ \t]*</think>[ \t]*\r?$", re.MULTILINE)


def _raw_answer(text: str, reference: str) -> str:
    """Extract a raw completion's answer for local and hosted graders.

    A closing line is a boundary on its own. An inline closing tag is
    literal unless the reference also uses the prompt-opened trace format.
    """
    if not text.lstrip().startswith("<think>"):
        boundary = _THINK_CLOSE_LINE.search(text)
        if boundary:
            text = text[boundary.end():].lstrip()
        elif not reference.lstrip().startswith("<think>") and reference.partition("</think>")[2].strip():
            suffix = text.partition("</think>")[2].lstrip()
            if suffix:
                text = suffix
    answer = _strip_leading_think(text).strip()
    return "" if answer.startswith("<think>") else answer


class MathEquivalence(Validator):
    """Mathematical equivalence check for MATH-500 style answers (``\\boxed{...}``), local and server-side."""

    validator = "math_equivalence"
    default_name = "math_equivalence"

    def __call__(self, output: Any, expected: Any = None) -> float:
        """Score ``output`` locally with the same MATH-500 equivalence grader the server runs."""
        text, exp = _text_and_expected(output, expected)
        ref = _expected_text(exp)
        if not ref:
            return 0.0
        return float(math_equivalence_matches(_raw_answer(text, ref), _raw_answer(ref, ref)))


class IFEval(Validator):
    """Verifier for Google IFEval instruction-following constraints (returns ``satisfied/total``), local and server-side."""

    validator = "ifeval"
    default_name = "ifeval"

    def __call__(self, output: Any, expected: Any = None) -> float:
        """Score ``output`` locally against the IFEval constraint spec in ``expected``."""
        text, exp = _text_and_expected(output, expected)
        ref = _expected_text(exp)
        return ifeval_score(_strip_for_reference(text, ref), ref)


class Regex(Validator):
    """1.0 when ``pattern`` matches the output (JavaScript syntax; flags from ``imsu``)."""

    kind = "regex"
    default_name = "regex"

    def __init__(self, pattern: str, flags: str = "") -> None:
        if not pattern:
            raise ValueError("Regex needs a non-empty pattern.")
        if len(pattern) > 256:
            raise ValueError(f"Regex patterns are limited to 256 characters, got {len(pattern)}.")
        if not re.fullmatch(r"[imsu]{0,4}", flags):
            raise ValueError(f"Regex flags must come from 'imsu', got {flags!r}.")
        if _PY_ONLY_REGEX.search(pattern):
            raise ValueError(
                f"Pattern {pattern!r} uses Python-only regex syntax ((?P<name>...), \\A, \\Z, inline (?x)...); "
                "the server evaluates JavaScript regexes. Use (?<name>...), ^ and $ instead."
            )
        self.pattern = pattern
        self.flags = flags
        py_flags = 0
        if "i" in flags:
            py_flags |= re.IGNORECASE
        if "m" in flags:
            py_flags |= re.MULTILINE
        if "s" in flags:
            py_flags |= re.DOTALL
        try:
            self._compiled: re.Pattern[str] | None = re.compile(
                pattern.replace("(?<", "(?P<").replace("(?P<=", "(?<=").replace("(?P<!", "(?<!"), py_flags
            )
        except re.error:
            self._compiled = None  # valid JS but not Python: the server still evaluates it

    def to_wire_item(self, name: str | None = None, weight: float = 1.0) -> dict[str, Any]:
        """The ``EvalRubricItem`` for this check."""
        item: dict[str, Any] = {"name": name or self.default_name, "kind": "regex", "pattern": self.pattern, "weight": weight}
        if self.flags:
            item["flags"] = self.flags
        return item

    def __call__(self, output: Any, expected: Any = None) -> float:
        """Score ``output`` locally (best effort: Python's regex engine approximates JavaScript's)."""
        if self._compiled is None:
            raise ValueError(f"Pattern {self.pattern!r} cannot be evaluated locally; the server evaluates it in evals.")
        text, _ = _text_and_expected(output, expected)
        return 1.0 if self._compiled.search(text[:16384]) else 0.0

    def __repr__(self) -> str:
        return f"validators.Regex({self.pattern!r}" + (f", flags={self.flags!r})" if self.flags else ")")


def _unavailable(name: str) -> NotAvailableInV0Error:
    return NotAvailableInV0Error(
        f"validators.{name}",
        "the v0 server has no such validator (built-ins: JSON, JSONFenced, NonEmpty, ExactMatch, Regex, MathEquivalence, IFEval).",
        alternative=f"Write the check as a Python function and use Scorer('{name.lower()}', fn=your_check); "
        "it runs in your process during evals.",
    )


def SQL(*args: Any, **kwargs: Any) -> Validator:
    """Not available in v0 (no server-side SQL parser)."""
    raise _unavailable("SQL")


def TypeScriptAST(*args: Any, **kwargs: Any) -> Validator:
    """Not available in v0 (no server-side TypeScript parser)."""
    raise _unavailable("TypeScriptAST")


def NumericMatch(*args: Any, **kwargs: Any) -> Validator:
    """Not available in v0."""
    raise _unavailable("NumericMatch")


def JSONSchema(*args: Any, **kwargs: Any) -> Validator:
    """Not available in v0."""
    raise _unavailable("JSONSchema")


# Lower-case aliases kept from the 0.1 SDK.
def json_valid() -> Validator:
    """Alias of :class:`JSON`."""
    return JSON()


def json_fenced() -> Validator:
    """Alias of :class:`JSONFenced`."""
    return JSONFenced()


def non_empty() -> Validator:
    """Alias of :class:`NonEmpty`."""
    return NonEmpty()


def exact_match() -> Validator:
    """Alias of :class:`ExactMatch`."""
    return ExactMatch()


def regex(pattern: str, flags: str = "") -> Validator:
    """Alias of :class:`Regex`."""
    return Regex(pattern, flags)


def math_equivalence() -> Validator:
    """Alias of :class:`MathEquivalence`."""
    return MathEquivalence()


def ifeval() -> Validator:
    """Alias of :class:`IFEval`."""
    return IFEval()
