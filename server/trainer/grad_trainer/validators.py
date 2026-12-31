"""Deterministic reward validators for managed verifiable RL (GRPO).

Semantics match ``server/rust/src/evals/scoring.rs`` so
training rewards and server-side evaluation scores agree.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, DecimalException, localcontext
from typing import Any

from .errors import RecipeConfigError

GRPO_VALIDATORS: tuple[str, ...] = (
    "exact_match",
    "contains",
    "math_equivalence",
    "final_number",
    "choice",
    "json",
    "json_fenced",
    "non_empty",
    "regex",
)
VALIDATOR_ALIASES: dict[str, str] = {
    "math": "math_equivalence",
    "json_valid": "json",
}
ANSWER_VALIDATORS = frozenset({"choice", "math_equivalence", "final_number"})
PROMPT_ONLY_VALIDATORS: frozenset[str] = frozenset({"json", "json_fenced", "non_empty", "regex"})
MAX_REGEX_PATTERN_LENGTH = 256
_MAX_SCORED_CHARS = 16_384
_ABS_TOL = 1e-9
_REL_TOL = 1e-6
_MAX_MATH_DEPTH = 48
_MAX_MATH_LEN = 4096  # Same extracted-answer limit as the SDK and server evals.

_NUMBER_RE = re.compile(r"(?<!\d)-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
# The possessive *+ repeats match the same text as plain ones here, without cubic backtracking
# over a long run of asterisks or spaces after "Answer".
_LABELED_CHOICE_RE = re.compile(
    r"""
    (?P<example>
        # Keep conclusions like "In this example, the answer is C".
        (?i:
            \b(?:for|as\s++an)\s++example\b | \be\.g\.
          | \bexample\b(?:[ \t]*+[:：]|[ \t]++(?:is|was|of)\b)
          | (?m:^[ \t]*+example\b)
        )
        [\s(:：,*]*+
        # A fenced answer can have a language tag on the opening line.
        (?:(?:`{3,}+|~{3,}+)(?:[\w+.-]++[ \t]*+\r?\n)?[\s*]*+)?
        (?i:the\s++)?
    )?
    # A directional opener can touch the cue. A straight quote after a
    # word can instead close a phrase such as "for example".
    (?:(?P<label_quote>[‘“]|(?<!\w)['"`])(?(example)[\s*]*+|[ \t*]*+)(?i:the[ \t]++)?)?
    \b(?i:(?P<final>final\s++)?answer\b(?:\s++is\b)?)
    \**+\s*+[:：]?\**+\s*+
    (?:(?P<quote>['"`‘“])\s*+(?:(?i:answer)\s*+[:：]\s*+)?)?  # Final answer is "C" or "Answer: C".
    (?:
        (?P<bold>\*\*)?\((?P<parenthesized>[A-Pa-p])\)(?(bold)\*\*)
      | \**+(?P<bare>
            [A-HJ-P]
          | I(?!\s++[a-z]|['’][a-z])               # Exclude "I think" and "I'm".
          | [a-p]
        )\b
    )
    """,
    re.VERBOSE,
)
_BARE_CHOICE_RE = re.compile(r"\(?([A-Pa-p])[).:\s]*")
_LEADING_CHOICE_RE = re.compile(r"\(?([A-P])[).:]")
_CHOICE_QUOTES = {"'": "'", '"': '"', "`": "`", "‘": "’", "“": "”"}
_OPTION_MARKER_RE = re.compile(r"(?:^|[\s;])\(?([A-P])([).:])")
_CHOICE_DIRECTIVE = "answer with the letter of the correct option,"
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
_MIXED_FRAC_RE = re.compile(r"(^|[\s(\[{+\-*/=,])(\d+)\s*\\frac\{(\d+)\}\{(\d+)\}")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_SHORTHAND_CMD_RE = re.compile(r"\\(?:frac|sqrt)(?![A-Za-z])")
_EQUALS_RE = re.compile(r"(?<![<>!=])=(?!=)")
# Degree marks after a number, as in 30^\circ, 30\circ, 30° and 30 degrees; \circ after anything but
# a digit is composition, as in (f+g)\circ h. The wrapped form goes before unwrapping, since 30\text{degrees} becomes 30degrees.
_AFTER_NUMBER = r"(?<=[\d})])\s*+"
_AFTER_DIGIT = r"(?<=\d)\s*+"
_WRAPPED_DEGREE_RE = re.compile(_AFTER_NUMBER + r"\\(?:text|textrm|mathrm|mbox)\s*+\{\s*+(?i:degrees?|deg)\s*+\}[\s.;]*+$")
_DEGREE_RE = re.compile(
    r"\^\s*+(?:\{\s*+\\circ\s*+\}|\\circ\b)|°|" + _AFTER_DIGIT + r"\\circ(?![A-Za-z])|" + _AFTER_NUMBER + r"\b(?i:degrees?|deg)\s*+$"
)
_LEADING_ASSIGN_RE = re.compile(r"[A-Za-z](?:_\{?[A-Za-z0-9]++\}?)?\s*+=([^=]++)")
_MATH_NUM_RE = re.compile(r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
# Allow numeric coefficients like 1E3x, but leave identifiers like x_1E3 intact.
_TUPLE_NUMBER_RE = re.compile(r"(?<![\w.])" + _MATH_NUM_RE.pattern)
_LATEX_IDENT_RE = re.compile(r"\\([A-Za-z]+)")
_ALPHA_RUN_RE = re.compile(r"[A-Za-z]+")


# Unicode White_Space, as used by Rust str::trim (Python also strips U+001C–U+001F).
JSON_WHITESPACE = " \t\n\r\v\f\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


def answer_text(reply: str, *, in_reasoning: bool = False, whitespace: str | None = None) -> str | None:
    """Skip leading reasoning blocks, returning None if generation stopped inside one.

    Qwen3.5+ can open the first block in the prompt. Scan by offset to avoid
    repeatedly copying the tail of a reply containing many short blocks.
    """
    start = 0
    while True:
        after_block = start > 0
        while start < len(reply) and (reply[start].isspace() if whitespace is None else reply[start] in whitespace):
            start += 1
        if not in_reasoning and not reply.startswith("<think>", start):
            return reply[start:] if after_block else reply
        end = reply.find("</think>", start)
        if end == -1:
            return None
        start = end + len("</think>")
        in_reasoning = False


def answer_reference(ref: str) -> str | None:
    """Extract the answer from a written target or a raw score-mode completion.

    The rollout template does not tell us how an independent target was written.
    A standalone closing line ends a trace even if no answer follows it.
    An inline mention like "4 occurrences of </think>" keeps its number.
    """
    prefix, delimiter, suffix = ref.partition("</think>")
    standalone = not prefix.rpartition("\n")[2].strip()
    partial = bool(delimiter and (standalone or suffix.strip())) and not ref.lstrip().startswith("<think>")
    return answer_text(ref, in_reasoning=partial)


_JSON_FENCE_OPEN_RE = re.compile(r"^```(?:[ \t]*json)?[ \t]*\r?\n", re.IGNORECASE | re.ASCII)
_MAX_JSON_DEPTH = 127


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


def json_fenced_valid(output: str) -> bool:
    """Return True if output is valid JSON or a single ```/```json fenced block of valid JSON.

    Leading ``<think>...</think>`` blocks are ignored. The closing fence must be on its own line.
    """
    unwrapped = answer_text(output, whitespace=JSON_WHITESPACE)
    if unwrapped is None:
        return False
    text = unwrapped.strip(JSON_WHITESPACE)
    if not text:
        return False
    if text.startswith("```"):
        match = _JSON_FENCE_OPEN_RE.match(text)
        if match is None or not text.endswith("```"):
            return False
        body = text[match.end() : -3].rstrip(" \t")
        if not body.endswith("\n"):
            return False
        text = body.strip(JSON_WHITESPACE)
    return _parses_as_json(text)


def normalize_validator(name: str | None) -> str:
    """Resolve a GRPO validator name (including aliases) or raise ``RecipeConfigError``."""
    raw = "exact_match" if name is None else str(name).strip().lower()
    canonical = VALIDATOR_ALIASES.get(raw, raw)
    if canonical not in GRPO_VALIDATORS:
        raise RecipeConfigError(
            f"Unknown GRPO validator '{name}'. Supported: {', '.join(GRPO_VALIDATORS)} (aliases: math, json_valid)."
        )
    return canonical


def _last_number(text: str) -> Decimal | None:
    tail = text.rsplit("####", 1)[-1]
    matches = _NUMBER_RE.findall(tail)
    if not matches:
        return None
    # Keep tiny exponents and long integers distinct instead of rounding through float.
    return Decimal(matches[-1].replace(",", ""))


def final_number_matches(output: str, reference: str | None) -> bool:
    """GSM8K-style: the final number (after ``####`` when present) matches ``reference``."""
    if reference is None:
        return False
    # Matching numbers can straddle a power of ten. Allow a carry and the
    # six-place tolerance beyond the input digits, independent of caller settings.
    precision = max(len(output), len(reference)) + 8
    try:
        with localcontext(Context(prec=precision, Emin=MIN_EMIN, Emax=MAX_EMAX)):
            want = _last_number(reference)
            got = _last_number(output)
            if want is None or got is None:
                return False
            if want == got:
                return True
            # Keep the absolute cap for ordinary answers. Below one, scale it down
            # so zero or an answer off by an order of magnitude cannot earn credit.
            return abs(want - got) < Decimal("1e-6") * min(1, abs(want))
    except DecimalException:  # Exponent outside the decimal arithmetic range.
        return False


def _lowercase_choice(match: re.Match[str]) -> bool:
    """A lowercase word like 'a' needs a line ending or a matching closing quote."""
    text = match.string
    end = match.end()
    while end < len(text) and text[end] in " \t*.!?":
        end += 1
    # A quote before the label may close an earlier phrase. A bare answer
    # at line end is still valid unless a quote was opened after the label.
    if not match.group("quote") and (end == len(text) or text[end] in "\r\n"):
        return True
    opening = match.group("quote") or match.group("label_quote")
    return bool(opening and text.startswith(_CHOICE_QUOTES[opening], end) and not text[end + 1:end + 2].isalnum())


def _inside_choice_code(prefix: str, suffix: str) -> bool:
    """Check for a code span or fence surrounding a standalone directive."""
    fence = ""
    paragraph_start = offset = 0
    for raw in prefix.splitlines(keepends=True):
        offset += len(raw)
        line = raw.strip()
        if fence:
            if line.startswith(fence) and not line.strip(fence[0]):
                fence = ""
                paragraph_start = offset
        elif not line:
            paragraph_start = offset
        elif opener := re.match(r"`{3,}|~{3,}", line):
            # A backtick fence cannot have backticks in its info string.
            # In particular, a self-contained code span doesn't open a fence.
            if line[0] == "~" or "`" not in line[opener.end():]:
                fence = opener[0]
    if fence:
        return True

    # A span ends at the next run of its own width. Backslashes and runs of
    # other widths are literal inside it, even if the sample uses backticks.
    closing = re.match(r"""[ \t)*.'"`’”!?]++""", suffix)
    if not closing or "`" not in closing[0]:
        return False
    prefix = prefix[paragraph_start:]
    # Index the last possible closer so unmatched runs don't hide a later span.
    last_run = {len(run[0]): run.start() for run in re.finditer(r"`+", prefix + "\n" + closing[0])}
    span_width = 0
    for run in re.finditer(r"`+", prefix):
        width = len(run[0])
        if span_width:
            if width == span_width:
                span_width = 0
            continue
        # Outside a span an odd number of backslashes escapes the first tick.
        pos = run.start()
        while pos and prefix[pos - 1] == "\\":
            pos -= 1
        width -= (run.start() - pos) % 2
        if last_run.get(width, -1) > run.start():
            span_width = width
    return bool(span_width)


def _option_start(marker: re.Match[str]) -> int:
    """Return the boundary before a label, skipping indentation and a possible parenthesis."""
    pos = marker.start(1)
    while pos and marker.string[pos - 1] in "( \t":
        pos -= 1
    return pos


def _option_mention(text: str, pos: int) -> bool:
    # "option B." is prose even if B is emphasized.
    return bool(re.search(r"\b(?:option|choice)$", text[max(0, pos - 7):pos], re.I))


def _echoed_options(text: str, standalone_directive: bool) -> bool:
    """Distinguish a list of options from a leading answer that mentions another choice."""
    labels = _OPTION_MARKER_RE.finditer(text)
    first = next(labels, None)
    if first is None or first.start() != 0:
        return False
    # A standalone benchmark directive can follow a single copied option.
    # Inside a Markdown quotation, require independent evidence of a list.
    prefix, _, last_line = text.rstrip().rpartition("\n")
    last_line = last_line.strip().lower()
    if standalone_directive:
        return True
    intro = last_line.removesuffix(_CHOICE_DIRECTIVE)
    # A colon may belong to a wrapped option ("Dear\nSir:"). Look through
    # closing Markdown for sentence punctuation, excluding abbreviated titles.
    quoted_directive = False
    if prefix and intro != last_line and intro.rstrip().endswith((":", "：")):
        prior = prefix.rstrip(""" \t\r\n*_~`'"’”)""")
        quoted_directive = prior.endswith((".", "!", "?")) and not re.search(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.$", prior)
        # A reference such as "with C. Smith" can also end an explanation.
        if not quoted_directive and re.search(r"\b(?:directions|instructions|prompt)\b", intro):
            quoted_directive = bool(re.search(r"\b(?:with|by|from|to) [A-Z]\. [A-Z]\w+$", prior))
    inline_directive = intro[-1:].isspace() and not quoted_directive
    line_end = text.find("\n")
    second = ord(first[1]) + 1
    seen_second = False
    for marker in labels:
        pos = _option_start(marker)
        if pos and text[pos - 1] in ";\r\n":
            return True
        # Only infer a flattened list from markers on the first line.
        # Initials in later explanatory prose should not erase a choice.
        if line_end != -1 and marker.start(1) > line_end:
            continue
        if marker[2] != first[2]:
            continue
        if _option_mention(text, pos):
            continue
        tail = text[marker.end():marker.end() + 4]
        initials = marker[2] == "." and re.match(r"[A-Z]\.", tail)
        # An option can wrap before the directive. Ambiguous initials like
        # "B.C." need the directive on the same line as the markers.
        if inline_directive and ord(marker[1]) == second and (not initials or not prefix):
            return True
        if initials and not re.match(r"[A-Z]\.", tail[2:]):
            continue
        if seen_second and ord(marker[1]) == second + 1:
            return True
        if ord(marker[1]) == second:
            if first[1] == "A" and not initials:
                if not quoted_directive:
                    return True
                # A quoted instruction is weak evidence. Look for parallel
                # labels ("New York B. Los Angeles"), excluding attributions
                # such as "By B. Smith" and "I agree with B. Smith".
                if not seen_second and intro.rstrip() in ("example:", "example："):
                    left = text[first.end():pos].strip()
                    right = text[marker.end():line_end].strip()
                    if (
                        right and "," not in right and left.lower() not in ("by", "per")
                        and len(left.split()) in (1, len(right.split()))
                    ):
                        return True
            seen_second = True
    return False


def _explained_choice(suffix: str) -> re.Match[str] | None:
    """Accept one explained choice, excluding a repeated list of options."""
    leading = _LEADING_CHOICE_RE.match(suffix)
    if not leading or not suffix[leading.end():leading.end() + 1].isspace():
        return None
    # Option labels can have emphasis around the letter or its punctuation.
    rest = suffix[leading.end():].replace("*", "").replace("_", "")
    word = re.compile(r"\s*(\S+)")
    first_word = word.match(rest)
    ends_in_label = _option_mention(rest, len(rest.rstrip(".!? ")))
    previous = ord(leading[1])
    for marker in _OPTION_MARKER_RE.finditer(rest):
        pos = _option_start(marker)
        boundary = pos > 0 and rest[pos - 1] in ";\r\n"
        sequential = ord(marker[1]) == previous + 1
        if marker[2] == "." and re.match(r"[A-Z]\.", rest[marker.end():marker.end() + 2]):
            # A wrapped abbreviation like "Washington,\nD.C." is not
            # another item. A sequential label like "A. Canada\nB.U.S." is.
            if not (boundary and sequential):
                continue
            prior = pos
            while prior and rest[prior - 1].isspace():
                prior -= 1
            if prior and rest[prior - 1] == "," and previous == ord(leading[1]):
                # Allow one line-wrapped abbreviation, not a series of
                # consecutive labels like "A. Canada, B.U.S., C.U.K.".
                previous = ord(marker[1])
                continue
        if not boundary and _option_mention(rest, pos):
            # A mention can end a sentence. Infer two parallel phrases
            # only if they share an opening word and a label at the end.
            if not (sequential and ends_in_label):
                continue
            next_word = word.match(rest, marker.end())
            if not first_word or not next_word or first_word[1] != next_word[1]:
                continue
        return None
    return leading


def choice_matches(output: str, reference: str | None) -> bool:
    """Match ``reference`` against a choice, preferring the last explicit final answer."""
    if reference is None:
        return False
    want = reference.strip().upper()
    if not want:
        return False
    text = output.strip().replace("\r\n", "\n").replace("\r", "\n")
    first = final = None
    example_start = example_end = 0
    for match in _LABELED_CHOICE_RE.finditer(text):
        bare_letter = match.group("bare")
        if bare_letter and bare_letter.islower() and not _lowercase_choice(match):
            continue
        if match.group("example"):
            example_start, example_end = match.span()
            continue
        letter = match.group("parenthesized") or bare_letter
        if match.group("final"):
            final = letter
        elif first is None:
            first = letter
    chosen = final or first
    if chosen is not None:
        return chosen.upper() == want
    if example_end:
        # A leading choice may be the first option of an echoed question.
        prefix, tail = text[:example_start], text[example_end:]
        suffix = tail.lstrip(""" \t\r\n)*.'"`~’”!?""")
        before, _, line = prefix.rstrip().rpartition("\n")
        directive = line.strip().lower() == _CHOICE_DIRECTIVE
        quoted = directive and _inside_choice_code(before, tail)
        # The directive can be quoted while the actual answer is outside
        # its closing fence. Check the boundary at the answer itself.
        start = len(text) - len(suffix)
        # A closing fence must occupy a complete line of its own.
        line_start = text.rfind("\n", 0, start) + 1
        inside = quoted and _inside_choice_code(text[:line_start], suffix)
        bare = None if inside else _BARE_CHOICE_RE.fullmatch(suffix)
        if bare is None and directive and not inside and "\n" in text[example_end:start]:
            bare = _explained_choice(suffix)
        if bare is None and not _echoed_options(prefix, directive and not quoted):
            bare = _LEADING_CHOICE_RE.match(text)
    else:
        bare = _BARE_CHOICE_RE.fullmatch(text) or _LEADING_CHOICE_RE.match(text)
    return bare is not None and bare.group(1).upper() == want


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
    rules, and the scan from an older group reads the same braces as a scan from a newer one.
    Text outside any group is not scanned for braces."""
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
    while upcoming is not None:
        # Each scan starts at a \boxed{ and stops where it closes; the text up to the next one is skipped.
        opened, depth = upcoming, 0
        upcoming = next_brace_start()
        for match in _BRACE_TOKEN_RE.finditer(text, opened):
            token = match.group()
            if token == "{":
                depth += 1
                while upcoming is not None and upcoming < match.start():
                    upcoming = next_brace_start()
                if upcoming == match.start():
                    opened, depth = upcoming, 1
                    upcoming = next_brace_start()
            elif token == "}":
                depth -= 1
                if depth == 0:
                    if best is None or opened > best[0]:
                        best = (opened, match.start())
                    break
        else:
            break  # the newest group never closes, and every later \boxed was read on the way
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


def _brace_pairs(text: str) -> dict[int, int]:
    """Where each ``{`` of ``text`` closes (the index after its ``}``), found in one pass."""
    pairs: dict[int, int] = {}
    stack: list[int] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            pairs[stack.pop()] = i + 1
        i += 1
    return pairs


def _latex_arg(text: str, pos: int, pairs: dict[int, int]) -> tuple[str, int] | None:
    """One TeX argument at ``pos``: a brace group, a command or a single letter or digit."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text):
        return None
    if text[pos] == "{":
        end = pairs.get(pos)
        return (text[pos + 1 : end - 1], end) if end is not None else None
    if text[pos] == "\\" and (m := _LATEX_CMD_RE.match(text, pos)):
        return m[0], m.end()
    # A letter or digit, as in \frac43; anything else, such as \frac(4)(2), is left as written.
    ch = text[pos]
    return (ch, pos + 1) if ch.isdecimal() or ch.isascii() and ch.isalpha() else None


def _brace_shorthand(text: str, depth: int = 0) -> str:
    """Brace every ``\\frac`` and ``\\sqrt`` argument, as evals do. TeX takes one token as an
    unbraced argument, so ``\\frac43`` is 4/3, ``\\frac\\pi12`` is 2pi and ``\\sqrt23`` is 3 sqrt(2).
    One pass, left to right, so each argument is normalized once however deeply they nest."""
    if depth > 16 or "\\" not in text:
        return text
    pairs = _brace_pairs(text)
    out: list[str] = []
    i = 0
    next_bracket = None  # the "]" that closes \sqrt[n]; one search serves every \sqrt[ before it
    while (m := _SHORTHAND_CMD_RE.search(text, i)) is not None:
        pos = m.end()
        index = ""
        if m[0] == "\\sqrt":
            k = pos
            while k < len(text) and text[k].isspace():
                k += 1
            if k < len(text) and text[k] == "[":
                if next_bracket is None or 0 <= next_bracket < k:
                    next_bracket = text.find("]", k)
                if next_bracket >= 0:
                    index, pos = text[k : next_bracket + 1], next_bracket + 1
        args = []
        while len(args) < (2 if m[0] == "\\frac" else 1) and (arg := _latex_arg(text, pos, pairs)) is not None:
            args.append(arg[0])
            pos = arg[1]
        if len(args) < (2 if m[0] == "\\frac" else 1):
            out.append(text[i : m.end()])
            i = m.end()
            continue
        out.append(text[i : m.start()] + m[0] + index + "".join(f"{{{_brace_shorthand(a.strip(), depth + 1)}}}" for a in args))
        i = pos
    out.append(text[i:])
    return "".join(out)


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


def _normalize_math(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"^\*\*(.*)\*\*$", r"\1", s).strip()
    s = re.sub(r"^`(.*)`$", r"\1", s).strip()
    s = re.sub(r"\\\[|\\\]|\\\(|\\\)", "", s)
    s = s.replace("$$", "").replace("\\$", "").replace("$", "")
    s = _SIZING_CMD_RE.sub("", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = _WRAPPED_DEGREE_RE.sub("", s).strip() or s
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
    ):
        s = s.replace(src, dst)
    s = _DEGREE_RE.sub("", s).strip() or s  # a bare "degrees" is still an answer
    s = re.sub(r"\\(?:d|t|c)frac(?![A-Za-z])", r"\\frac", s)
    s = _brace_shorthand(s)
    s = "=".join(_normalize_numbers(side) for side in s.split("="))
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = s.replace("\\%", "%")
    s = _MIXED_FRAC_RE.sub(r"\1(\2+\\frac{\3}{\4})", s)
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
            if m is None:  # a digit \d does not match, such as a superscript
                return None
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
    unary_depth = 0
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
        # Exponents and unbraced \frac and \sqrt arguments nest through here, not parse_expr.
        nonlocal unary_depth
        unary_depth += 1
        if unary_depth > _MAX_MATH_DEPTH:
            unary_depth -= 1
            return None
        try:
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
        finally:
            unary_depth -= 1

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


def _strip_leading_assignment(s: str) -> str:
    m = _LEADING_ASSIGN_RE.fullmatch(s)
    return m[1].strip() if m else s


def math_equivalence_matches(output: str, reference: str | None) -> bool:
    """Math equivalence for GSM8K (``####``) and MATH-500 (``\\boxed{...}``) answers."""
    if reference is None:
        return False
    got_raw = extract_math_answer(output)
    want_raw = extract_math_answer(reference)
    if len(got_raw) > _MAX_MATH_LEN or len(want_raw) > _MAX_MATH_LEN:
        return False
    got = _normalize_math(got_raw)
    want = _normalize_math(want_raw)
    if ("=" in got) != ("=" in want):  # "x = 5" against "5"
        got, want = _strip_leading_assignment(got), _strip_leading_assignment(want)
    elif got.count("=") == want.count("=") == 1 and _EQUALS_RE.search(got) and _EQUALS_RE.search(want):
        # "x = 1/2" against "x = 0.5", either way round; the variables' case must match.
        (g0, g1), (w0, w1) = got.split("="), want.split("=")
        return any(
            _math_equal(a0, b0, fold_case=False) and _math_equal(a1, b1, fold_case=False)
            for (a0, a1), (b0, b1) in (((g0, g1), (w0, w1)), ((g0, g1), (w1, w0)))
        )
    return _math_equal(got, want)


def _endpoint_value(text: str) -> str:
    """Canonicalize infinity without changing the case of symbolic coordinates."""
    text = text.strip()
    if re.fullmatch(r"[+-]?\s*(?:∞|\\infty|infinity|inf)", text, re.IGNORECASE):
        return "-∞" if text.startswith("-") else "∞"
    return text


def _math_equal(got: str, want: str, fold_case: bool = True) -> bool:
    got, want = got.strip(), want.strip()
    if not got or not want:
        return False
    got_pair, want_pair = _outer_pair(got), _outer_pair(want)
    if got_pair is not None or want_pair is not None:
        if not got_pair or not want_pair or got_pair[0] != want_pair[0] or got_pair[2] != want_pair[2]:
            return False
        # A pair contains exactly one comma. Its two scalar endpoints retain variable case.
        return all(
            _math_equal(_endpoint_value(a), _endpoint_value(b), fold_case=False)
            for a, b in zip(got_pair[1].split(","), want_pair[1].split(","))
        )
    # Keep symbols case-sensitive in literal tuples, but normalize the E
    # of numeric tokens before dropping whitespace between tokens.
    if got.startswith(("(", "[")) and got.endswith((")", "]")) and "," in got:
        fold_case = False
        got = _TUPLE_NUMBER_RE.sub(lambda m: m[0].lower(), got)
        want = _TUPLE_NUMBER_RE.sub(lambda m: m[0].lower(), want)
    bare_got, bare_want = re.sub(r"\s+", "", got), re.sub(r"\s+", "", want)
    if bare_got == bare_want or fold_case and bare_got.lower() == bare_want.lower():
        return True
    got_val = _eval_math(got)
    want_val = _eval_math(want)
    if got_val is not None and want_val is not None:
        return abs(got_val - want_val) <= _ABS_TOL + _REL_TOL * max(abs(got_val), abs(want_val))
    return False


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
        return canonical, lambda output, _ref: 1.0 if compiled.search(output[:_MAX_SCORED_CHARS]) else 0.0
    if pattern is not None:
        raise RecipeConfigError(f"validator_pattern only applies when validator='regex' (got '{canonical}').")
    if canonical == "exact_match":
        return canonical, lambda output, ref: 1.0 if ref is not None and output.strip() == ref.strip() else 0.0
    if canonical == "contains":
        return canonical, lambda output, ref: 1.0 if ref is not None and ref.strip() and ref.strip() in output else 0.0
    if canonical == "json":
        return canonical, lambda output, _ref: 1.0 if _parses_as_json(answer_text(output, whitespace=JSON_WHITESPACE) or "") else 0.0
    if canonical == "json_fenced":
        return canonical, lambda output, _ref: 1.0 if json_fenced_valid(output) else 0.0
    if canonical == "non_empty":
        return canonical, lambda output, _ref: 1.0 if output.strip() else 0.0
    if canonical == "final_number":
        return canonical, lambda output, ref: 1.0 if final_number_matches(output, ref) else 0.0
    if canonical == "choice":
        return canonical, lambda output, ref: 1.0 if choice_matches(output, ref) else 0.0
    return canonical, lambda output, ref: 1.0 if math_equivalence_matches(output, ref) else 0.0
