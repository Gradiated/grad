/**
 * A number: commas only as thousands separators ("1,018", not the list
 * "2,3,5"), and a minus only as a sign (not the dash of a range, "3-5").
 */
const NUMBER = /(?<!\d)-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)/g;

const lastNumber = (text: string): number | null => {
  const marked = text.split("####");
  const tail = marked.length > 1 ? (marked[marked.length - 1] as string) : text;
  const matches = tail.match(NUMBER);
  const last = matches?.[matches.length - 1];
  if (last === undefined) return null;
  const value = Number(last.replace(/,/g, ""));

  return Number.isFinite(value) ? value : null;
};

/** GSM8K-style: the final number (after `####` when present) equals the reference. */
export const finalNumberMatches = (
  output: string,
  reference: string | null,
): boolean => {
  if (reference === null) return false;
  const want = lastNumber(reference);
  const got = lastNumber(output);

  return want !== null && got !== null && Math.abs(want - got) < 1e-6;
};

/**
 * "Answer: C", "The answer is (b)", "**D**": a letter in parentheses may be
 * lower case, a bare one must be a capital ("the answer is a bit…" names no
 * option), and a bare "I" followed by a word is the pronoun ("Answer: I
 * think B").
 */
const CHOICE_PATTERNS = [
  /(?:[Aa]nswer|ANSWER)(?:\s+is)?\**\s*[:：]?\**\s*(?:\(([A-Pa-p])\)|\**([A-HJ-P]|I(?!\s+[a-z]|['’]))\b)/,
  /^\s*\(?([A-Pa-p])[).:\s]*$/,
  /^\s*\(?([A-P])[).:]/,
];

/** Multiple choice: the chosen letter ("Answer: C", "(C)", "C.") equals the reference. */
export const choiceMatches = (
  output: string,
  reference: string | null,
): boolean => {
  if (reference === null) return false;
  const want = reference.trim().toUpperCase();
  for (const pattern of CHOICE_PATTERNS) {
    const match = pattern.exec(output);
    const letter = match?.[1] ?? match?.[2];
    if (letter) return letter.toUpperCase() === want;
  }

  return false;
};

// -- MATH-500 mathematical equivalence ----------------------------------------

interface Complex {
  re: number;
  im: number;
}

const ABS_TOL = 1e-9;
const REL_TOL = 1e-6;
const MAX_MATH_LEN = 4096;
const MAX_MATH_DEPTH = 64;

const approxEqual = (a: number, b: number): boolean => {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;

  return (
    Math.abs(a - b) <= ABS_TOL + REL_TOL * Math.max(Math.abs(a), Math.abs(b))
  );
};

const complexApproxEqual = (a: Complex, b: Complex): boolean =>
  approxEqual(a.re, b.re) && approxEqual(a.im, b.im);

/** Reads a balanced `{...}` group starting at `start` (pointing at `{`). */
const readBraceGroup = (
  text: string,
  start: number,
): { content: string; end: number } | null => {
  if (text[start] !== "{") return null;
  let depth = 0;
  for (let i = start; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length) {
      i += 1;
      continue;
    }
    if (ch === "{") depth += 1;
    else if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        return { content: text.slice(start + 1, i), end: i + 1 };
      }
    }
  }

  return null;
};

/** Finds the last `\boxed{...}` or `\fbox{...}` with arbitrary brace nesting. */
const extractLastBoxed = (text: string): string | null => {
  let last: string | null = null;
  const re = /\\(?:boxed|fbox)\b/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(text)) !== null) {
    let pos = match.index + match[0].length;
    while (pos < text.length && /\s/.test(text[pos] as string)) pos += 1;
    if (text[pos] === "{") {
      const group = readBraceGroup(text, pos);
      if (group) last = group.content;
    } else if (pos < text.length) {
      const rest = text.slice(pos).match(/^([^\s,;]+)/);
      const token = rest?.[1]?.replace(/[.,;]+$/, "");
      if (token) last = token;
    }
  }

  return last;
};

/** Extracts the final answer from `\boxed{...}`, `#### ...`, or final line fallback. */
export const extractMathAnswer = (text: string): string => {
  const boxed = extractLastBoxed(text);
  if (boxed !== null) return boxed.trim();

  const hashIdx = text.lastIndexOf("####");
  if (hashIdx >= 0) {
    const tail = text.slice(hashIdx + 4).trim();
    const firstLine = tail.split(/\r?\n/)[0]?.trim() ?? "";
    if (firstLine) return firstLine;
  }

  const answerMatches = [
    ...text.matchAll(
      /(?:the\s+final\s+answer\s+is\s*[:=]?|final\s+answer\s*[:=]|the\s+answer\s+is\s*[:=]?|answer\s*[:=])\s*([^\r\n]+)/gi,
    ),
  ];
  const lastAnswer = answerMatches.at(-1)?.[1]?.trim();
  if (lastAnswer) return lastAnswer;

  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  return lines.at(-1) ?? "";
};

/** Replaces `\cmd{inner}` with `inner` (or drops `\color{...}`), handling nested braces. */
const unwrapLatexCommands = (input: string): string => {
  const unwrapRe =
    /\\(?:text|textbf|textit|textrm|textsf|texttt|mathrm|mathbf|mathit|mathcal|mathbb|mathfrak|operatorname|mbox|hbox)\b/g;
  let out = input;
  for (let pass = 0; pass < 6; pass += 1) {
    let changed = false;
    let next = "";
    let cursor = 0;
    unwrapRe.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = unwrapRe.exec(out)) !== null) {
      let pos = match.index + match[0].length;
      while (pos < out.length && /\s/.test(out[pos] as string)) pos += 1;
      const group = readBraceGroup(out, pos);
      if (!group) continue;
      next += out.slice(cursor, match.index) + group.content;
      cursor = group.end;
      unwrapRe.lastIndex = group.end;
      changed = true;
    }
    if (!changed) break;
    out = next + out.slice(cursor);
  }

  return out;
};

/** Reads one LaTeX argument: `{...}`, `\cmd`, or a single char. */
const readLatexArg = (
  text: string,
  start: number,
): { arg: string; end: number } | null => {
  let pos = start;
  while (pos < text.length && /\s/.test(text[pos] as string)) pos += 1;
  if (pos >= text.length) return null;
  if (text[pos] === "{") {
    const group = readBraceGroup(text, pos);
    return group ? { arg: group.content, end: group.end } : null;
  }
  if (text[pos] === "\\") {
    const m = /^\\[A-Za-z]+/.exec(text.slice(pos));
    if (m) return { arg: m[0], end: pos + m[0].length };
  }

  return { arg: text[pos] as string, end: pos + 1 };
};

/** Normalizes shorthand `\frac12`, `\frac 1 2`, `\sqrt2` into braced forms (recursively). */
const normalizeLatexShorthand = (input: string, depth = 0): string => {
  if (depth > 16) return input;
  let out = input.replace(/\\(?:d|t|c)frac(?![A-Za-z])/g, "\\frac");

  // Normalize \frac arguments into \frac{a}{b}
  let res = "";
  let i = 0;
  while (i < out.length) {
    if (out.startsWith("\\frac", i) && !/[A-Za-z]/.test(out[i + 5] ?? "")) {
      const a = readLatexArg(out, i + 5);
      const b = a ? readLatexArg(out, a.end) : null;
      if (a && b) {
        const na = normalizeLatexShorthand(a.arg, depth + 1);
        const nb = normalizeLatexShorthand(b.arg, depth + 1);
        res += `\\frac{${na}}{${nb}}`;
        i = b.end;
        continue;
      }
    }
    res += out[i];
    i += 1;
  }
  out = res;

  // Normalize \sqrt without braces (\sqrt2 -> \sqrt{2}, \sqrt[3]8 -> \sqrt[3]{8})
  res = "";
  i = 0;
  while (i < out.length) {
    if (out.startsWith("\\sqrt", i) && !/[A-Za-z]/.test(out[i + 5] ?? "")) {
      let pos = i + 5;
      let opt = "";
      while (pos < out.length && /\s/.test(out[pos] as string)) pos += 1;
      if (out[pos] === "[") {
        const close = out.indexOf("]", pos);
        if (close >= 0) {
          opt = out.slice(pos, close + 1);
          pos = close + 1;
        }
      }
      const arg = readLatexArg(out, pos);
      if (arg) {
        const nArg = normalizeLatexShorthand(arg.arg, depth + 1);
        res += `\\sqrt${opt}{${nArg}}`;
        i = arg.end;
        continue;
      }
    }
    res += out[i];
    i += 1;
  }

  return res;
};

/** Converts mixed numbers like `2\frac{1}{3}` or `-1 \frac{1}{2}` into `(2+\frac{1}{3})`. */
const expandMixedNumbers = (input: string): string => {
  let out = "";
  let i = 0;
  while (i < input.length) {
    const prev = i > 0 ? (input[i - 1] as string) : "";
    const boundary = i === 0 || /[\s(,[\]{}+\-*/=^]/.test(prev);
    if (boundary) {
      const m = /^(\d+)\s*\\frac(?=\{)/.exec(input.slice(i));
      if (m) {
        const whole = m[1] as string;
        const fracStart = i + m[0].length;
        const num = readBraceGroup(input, fracStart);
        const den = num ? readBraceGroup(input, num.end) : null;
        if (
          num &&
          den &&
          /^\d+$/.test(num.content.trim()) &&
          /^\d+$/.test(den.content.trim())
        ) {
          out += `(${whole}+\\frac{${num.content}}{${den.content}})`;
          i = den.end;
          continue;
        }
      }
    }
    out += input[i];
    i += 1;
  }

  return out;
};

const normalizeMathRaw = (raw: string): string => {
  let s = raw.trim();

  // Strip surrounding markdown bold/code wrappers
  s = s.replace(/^\*\*([\s\S]*)\*\*$/, "$1").trim();
  s = s.replace(/^`([\s\S]*)`$/, "$1").trim();

  // Strip LaTeX math delimiters
  s = s.replace(/\\\[|\\\]|\\\(|\\\)/g, "");
  s = s.replace(/\$\$/g, "");
  s = s.replace(/\\\$/g, "");
  s = s.replace(/\$/g, "");

  // Strip sizing & spacing commands
  s = s.replace(
    /\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|left|right|biggl|biggr|Biggl|Biggr|bigl|bigr|Bigl|Bigr|bigg|Bigg|big|Big|quad|qquad|limits|nolimits)\b/g,
    "",
  );
  s = s.replace(/\\[,;:! ]/g, " ");

  // Unwrap \text{...}, \mathrm{...}, etc.
  s = unwrapLatexCommands(s);

  // Strip trailing sentence punctuation
  s = s
    .trim()
    .replace(/[.;]+$/, "")
    .trim();

  // Normalize unicode symbols and LaTeX aliases
  s = s
    .replace(/[−–—]/g, "-")
    .replace(/×/g, "*")
    .replace(/·/g, "*")
    .replace(/÷/g, "/")
    .replace(/π/g, "\\pi")
    .replace(/∞/g, "\\infty")
    .replace(/√/g, "\\sqrt")
    .replace(/\\(?:cdot|times)\b/g, "*")
    .replace(/\\div\b/g, "/")
    .replace(/\\%/g, "%")
    .replace(/\^\s*\{\s*\\circ\s*\}/g, "")
    .replace(/\^\s*\\circ\b/g, "")
    .replace(/\\circ\b/g, "")
    .replace(/°/g, "")
    .replace(/\b(?:degrees?|deg)\s*$/i, "")
    .replace(/\\le\b/g, "\\leq")
    .replace(/\\ge\b/g, "\\geq")
    .replace(/\\ne\b/g, "\\neq");

  s = normalizeLatexShorthand(s);
  s = expandMixedNumbers(s);

  // Strip thousands separators in numbers like 1,000 or 12,345,678, without
  // collapsing compact intervals/tuples like [0,100] or (1,200).
  const isCompactPair =
    /^[([\s]*-?\d{1,3},\d{3}[\s)\]]+$/.test(s) &&
    /^[(\[]/.test(s) &&
    /[)\]]$/.test(s);
  if (!isCompactPair) {
    s = s.replace(/(?<![\d.])([1-9]\d{0,2}(?:,\d{3})+)(?!\d)/g, (m) =>
      m.replace(/,/g, ""),
    );
  }

  return s.trim();
};

/** Splits `s` on top-level commas (outside `()`, `[]`, `{}`). */
const splitTopLevelCommas = (s: string): string[] => {
  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (ch === "\\" && i + 1 < s.length) {
      i += 1;
      continue;
    }
    if (ch === "(" || ch === "[" || ch === "{") depth += 1;
    else if (ch === ")" || ch === "]" || ch === "}")
      depth = Math.max(0, depth - 1);
    else if (ch === "," && depth === 0) {
      parts.push(s.slice(start, i).trim());
      start = i + 1;
    }
  }
  parts.push(s.slice(start).trim());

  return parts;
};

/** Checks if `s` is wrapped in a single matching outer bracket pair `( ... )`, `[ ... ]`, `( ... ]`, `[ ... )`. */
const unwrapOuterBrackets = (
  s: string,
): { open: string; close: string; inner: string } | null => {
  if (s.length < 2) return null;
  if (s.startsWith("\\{") && s.endsWith("\\}")) {
    let depth = 0;
    for (let i = 0; i < s.length; i += 1) {
      if (s.startsWith("\\{", i)) {
        depth += 1;
        i += 1;
      } else if (s.startsWith("\\}", i)) {
        depth -= 1;
        if (depth === 0 && i < s.length - 2) return null;
        i += 1;
      }
    }
    if (depth === 0) {
      return { open: "\\{", close: "\\}", inner: s.slice(2, -2).trim() };
    }
  }

  const open = s[0] as string;
  const close = s[s.length - 1] as string;
  const validPair =
    (open === "(" && (close === ")" || close === "]")) ||
    (open === "[" && (close === "]" || close === ")")) ||
    (open === "{" && close === "}");
  if (!validPair) return null;

  let depth = 0;
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (ch === "\\" && i + 1 < s.length) {
      i += 1;
      continue;
    }
    if (ch === "(" || ch === "[" || ch === "{") depth += 1;
    else if (ch === ")" || ch === "]" || ch === "}") {
      depth -= 1;
      if (depth === 0 && i < s.length - 1) return null;
    }
  }

  return depth === 0 ? { open, close, inner: s.slice(1, -1).trim() } : null;
};

// -- Recursive-descent mathematical expression evaluator ----------------------

type MathToken =
  | { kind: "num"; value: number }
  | { kind: "ident"; value: string }
  | { kind: "op"; value: string };

const KNOWN_FUNCS = new Set([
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
]);

const KNOWN_CONSTS = new Set(["pi", "infty", "infinity"]);

const tokenizeMath = (expr: string): MathToken[] | null => {
  const tokens: MathToken[] = [];
  let i = 0;
  while (i < expr.length) {
    const ch = expr[i] as string;
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (/\d/.test(ch) || (ch === "." && /\d/.test(expr[i + 1] ?? ""))) {
      const m = /^(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?/.exec(expr.slice(i));
      if (!m) return null;
      tokens.push({ kind: "num", value: Number(m[0]) });
      i += m[0].length;
      continue;
    }
    if (ch === "\\") {
      const m = /^\\([A-Za-z]+)/.exec(expr.slice(i));
      if (!m) return null;
      tokens.push({ kind: "ident", value: m[1] as string });
      i += m[0].length;
      continue;
    }
    if (/[A-Za-z]/.test(ch)) {
      const m = /^[A-Za-z]+/.exec(expr.slice(i));
      const word = m?.[0] ?? ch;
      if (KNOWN_FUNCS.has(word) || KNOWN_CONSTS.has(word)) {
        tokens.push({ kind: "ident", value: word });
        i += word.length;
      } else {
        // Split multi-letter variable runs like `xy` into `x`, `y` for implicit multiplication
        for (const letter of word) {
          tokens.push({ kind: "ident", value: letter });
        }
        i += word.length;
      }
      continue;
    }
    if ("+-*/^_()[]{}!%|".includes(ch)) {
      tokens.push({ kind: "op", value: ch });
      i += 1;
      continue;
    }

    return null;
  }

  return tokens;
};

const cAdd = (a: Complex, b: Complex): Complex => ({
  re: a.re + b.re,
  im: a.im + b.im,
});
const cSub = (a: Complex, b: Complex): Complex => ({
  re: a.re - b.re,
  im: a.im - b.im,
});
const cMul = (a: Complex, b: Complex): Complex => ({
  re: a.re * b.re - a.im * b.im,
  im: a.re * b.im + a.im * b.re,
});
const cDiv = (a: Complex, b: Complex): Complex | null => {
  const denom = b.re * b.re + b.im * b.im;
  if (denom === 0) return null;

  return {
    re: (a.re * b.re + a.im * b.im) / denom,
    im: (a.im * b.re - a.re * b.im) / denom,
  };
};
const cPow = (base: Complex, exp: Complex): Complex | null => {
  if (Math.abs(exp.im) > 1e-12) return null;
  const p = exp.re;
  if (Math.abs(base.im) < 1e-12) {
    if (base.re >= 0) {
      const v = Math.pow(base.re, p);
      return Number.isFinite(v) ? { re: v, im: 0 } : null;
    }
    if (Number.isInteger(p)) {
      const v = Math.pow(base.re, p);
      return Number.isFinite(v) ? { re: v, im: 0 } : null;
    }
    // Odd root of negative real (e.g. (-8)^(1/3) = -2)
    const inv = 1 / p;
    if (
      Math.abs(inv - Math.round(inv)) < 1e-9 &&
      Math.abs(Math.round(inv)) % 2 === 1
    ) {
      const v = -Math.pow(-base.re, p);
      return Number.isFinite(v) ? { re: v, im: 0 } : null;
    }
  }
  const r = Math.hypot(base.re, base.im);
  if (r === 0) return p > 0 ? { re: 0, im: 0 } : null;
  const theta = Math.atan2(base.im, base.re);
  const rp = Math.pow(r, p);
  if (!Number.isFinite(rp)) return null;

  return { re: rp * Math.cos(p * theta), im: rp * Math.sin(p * theta) };
};

const factorial = (n: number): number | null => {
  if (!Number.isInteger(n) || n < 0 || n > 170) return null;
  let acc = 1;
  for (let k = 2; k <= n; k += 1) acc *= k;

  return acc;
};

const extractFreeVars = (tokens: readonly MathToken[]): Set<string> => {
  const vars = new Set<string>();
  for (const tok of tokens) {
    if (
      tok.kind === "ident" &&
      !KNOWN_FUNCS.has(tok.value) &&
      !KNOWN_CONSTS.has(tok.value) &&
      tok.value !== "i" &&
      tok.value !== "e"
    ) {
      vars.add(tok.value);
    }
  }

  return vars;
};

const evalTokens = (
  tokens: readonly MathToken[],
  env: ReadonlyMap<string, number>,
): Complex | null => {
  let pos = 0;
  let depth = 0;
  const enter = (): boolean => {
    depth += 1;
    return depth <= MAX_MATH_DEPTH;
  };
  const leave = (): void => {
    depth -= 1;
  };

  const peek = (): MathToken | undefined => tokens[pos];
  const consume = (): MathToken | undefined => {
    const t = tokens[pos];
    pos += 1;
    return t;
  };
  const matchOp = (op: string): boolean => {
    const t = peek();
    if (t?.kind === "op" && t.value === op) {
      pos += 1;
      return true;
    }
    return false;
  };

  const startsImplicitMul = (t: MathToken | undefined): boolean => {
    if (!t) return false;
    if (t.kind === "num" || t.kind === "ident") return true;
    return t.kind === "op" && (t.value === "(" || t.value === "{");
  };

  const parseExpr = (): Complex | null => {
    if (!enter()) return null;
    try {
      let left = parseTerm();
      if (!left) return null;
      while (true) {
        if (matchOp("+")) {
          const right = parseTerm();
          if (!right) return null;
          left = cAdd(left, right);
        } else if (matchOp("-")) {
          const right = parseTerm();
          if (!right) return null;
          left = cSub(left, right);
        } else {
          break;
        }
      }

      return left;
    } finally {
      leave();
    }
  };

  const parseTerm = (): Complex | null => {
    let left = parseUnary();
    if (!left) return null;
    while (true) {
      if (matchOp("*")) {
        const right = parseUnary();
        if (!right) return null;
        left = cMul(left, right);
      } else if (matchOp("/")) {
        const right = parseUnary();
        if (!right) return null;
        const q = cDiv(left, right);
        if (!q) return null;
        left = q;
      } else if (startsImplicitMul(peek())) {
        const right = parsePower();
        if (!right) return null;
        left = cMul(left, right);
      } else {
        break;
      }
    }

    return left;
  };

  const parseUnary = (): Complex | null => {
    let sign = 1;
    while (true) {
      if (matchOp("+")) continue;
      if (matchOp("-")) {
        sign = -sign;
        continue;
      }
      break;
    }
    const v = parsePower();
    if (!v) return null;

    return sign === 1 ? v : { re: -v.re, im: -v.im };
  };

  const parsePower = (): Complex | null => {
    if (!enter()) return null;
    try {
      let base = parsePostfix();
      if (!base) return null;
      if (matchOp("^")) {
        const exp = parseUnary();
        if (!exp) return null;
        base = cPow(base, exp);
      }

      return base;
    } finally {
      leave();
    }
  };

  const parsePostfix = (): Complex | null => {
    let val = parsePrimary();
    if (!val) return null;
    while (true) {
      if (matchOp("%")) {
        val = { re: val.re / 100, im: val.im / 100 };
      } else if (matchOp("!")) {
        if (Math.abs(val.im) > 1e-12) return null;
        const f = factorial(val.re);
        if (f === null) return null;
        val = { re: f, im: 0 };
      } else {
        break;
      }
    }

    return val;
  };

  const parseGroupArg = (): Complex | null => {
    if (matchOp("{")) {
      const v = parseExpr();
      return v && matchOp("}") ? v : null;
    }
    if (matchOp("(")) {
      const v = parseExpr();
      return v && matchOp(")") ? v : null;
    }

    return parseUnary();
  };

  const parseSubscript = (): Complex | null => {
    if (matchOp("{")) {
      const v = parseExpr();
      return v && matchOp("}") ? v : null;
    }
    if (matchOp("(")) {
      const v = parseExpr();
      return v && matchOp(")") ? v : null;
    }

    return parsePrimary();
  };

  const applyRealFunc = (name: string, arg: Complex): Complex | null => {
    if (name === "abs") return { re: Math.hypot(arg.re, arg.im), im: 0 };
    if (name === "sqrt") return cPow(arg, { re: 0.5, im: 0 });
    if (Math.abs(arg.im) > 1e-12) return null;
    const x = arg.re;
    let v: number;
    switch (name) {
      case "sin":
        v = Math.sin(x);
        break;
      case "cos":
        v = Math.cos(x);
        break;
      case "tan":
        v = Math.tan(x);
        break;
      case "csc":
        v = 1 / Math.sin(x);
        break;
      case "sec":
        v = 1 / Math.cos(x);
        break;
      case "cot":
        v = 1 / Math.tan(x);
        break;
      case "arcsin":
        v = Math.asin(x);
        break;
      case "arccos":
        v = Math.acos(x);
        break;
      case "arctan":
        v = Math.atan(x);
        break;
      case "sinh":
        v = Math.sinh(x);
        break;
      case "cosh":
        v = Math.cosh(x);
        break;
      case "tanh":
        v = Math.tanh(x);
        break;
      case "ln":
        v = Math.log(x);
        break;
      case "log":
        v = Math.log10(x);
        break;
      case "exp":
        v = Math.exp(x);
        break;
      default:
        return null;
    }

    return Number.isFinite(v) ? { re: v, im: 0 } : null;
  };

  const parsePrimary = (): Complex | null => {
    const t = peek();
    if (!t) return null;

    if (t.kind === "num") {
      consume();
      return { re: t.value, im: 0 };
    }
    if (t.kind === "op" && t.value === "(") {
      consume();
      const inner = parseExpr();
      return inner && matchOp(")") ? inner : null;
    }
    if (t.kind === "op" && t.value === "{") {
      consume();
      const inner = parseExpr();
      return inner && matchOp("}") ? inner : null;
    }
    if (t.kind === "op" && t.value === "|") {
      consume();
      const inner = parseExpr();
      if (!inner || !matchOp("|")) return null;
      return { re: Math.hypot(inner.re, inner.im), im: 0 };
    }
    if (t.kind === "ident") {
      consume();
      const name = t.value;
      if (name === "pi") return { re: Math.PI, im: 0 };
      if (name === "e") return { re: Math.E, im: 0 };
      if (name === "i") return { re: 0, im: 1 };
      if (name === "frac") {
        const num = parseGroupArg();
        const den = num ? parseGroupArg() : null;
        return num && den ? cDiv(num, den) : null;
      }
      if (name === "binom") {
        const nVal = parseGroupArg();
        const kVal = nVal ? parseGroupArg() : null;
        if (
          !nVal ||
          !kVal ||
          Math.abs(nVal.im) > 1e-12 ||
          Math.abs(kVal.im) > 1e-12
        ) {
          return null;
        }
        const nf = factorial(nVal.re);
        const kf = factorial(kVal.re);
        const diff = factorial(nVal.re - kVal.re);
        return nf !== null && kf !== null && diff !== null
          ? { re: nf / (kf * diff), im: 0 }
          : null;
      }
      if (name === "sqrt") {
        let root: Complex = { re: 2, im: 0 };
        if (matchOp("[")) {
          const r = parseExpr();
          if (!r || !matchOp("]")) return null;
          root = r;
        }
        const arg = parseGroupArg();
        if (!arg) return null;
        const inv = cDiv({ re: 1, im: 0 }, root);
        return inv ? cPow(arg, inv) : null;
      }
      if (KNOWN_FUNCS.has(name)) {
        // Support \log_2(8), \log_2^2(8), and \sin^2(x)
        let logBase: Complex | null = null;
        if (name === "log" && matchOp("_")) {
          logBase = parseSubscript();
          if (!logBase) return null;
        }
        let funcPow: Complex | null = null;
        if (matchOp("^")) {
          funcPow = parseUnary();
          if (!funcPow) return null;
        }
        if (name === "log" && !logBase && matchOp("_")) {
          logBase = parseSubscript();
          if (!logBase) return null;
        }
        const arg = parseGroupArg();
        if (!arg) return null;
        let base: Complex | null;
        if (name === "log" && logBase) {
          if (Math.abs(arg.im) > 1e-12 || Math.abs(logBase.im) > 1e-12) {
            return null;
          }
          if (arg.re <= 0 || logBase.re <= 0 || logBase.re === 1) {
            return null;
          }
          const v = Math.log(arg.re) / Math.log(logBase.re);
          base = Number.isFinite(v) ? { re: v, im: 0 } : null;
        } else {
          base = applyRealFunc(name, arg);
        }
        if (!base) return null;
        return funcPow ? cPow(base, funcPow) : base;
      }
      const bound = env.get(name);
      if (bound !== undefined) return { re: bound, im: 0 };
      return null;
    }

    return null;
  };

  const result = parseExpr();
  if (!result || pos !== tokens.length) return null;

  return result;
};

const canonicalString = (s: string): string => s.replace(/\s+/g, "");

/** Compares two normalized atomic math expressions (scalars, complex, symbolic, words). */
const mathAtomEqual = (a: string, b: string): boolean => {
  if (!a || !b) return false;
  const ca = canonicalString(a);
  const cb = canonicalString(b);
  if (ca === cb) return true;

  // Pure word answers (e.g. "Evelyn" vs "evelyn") match case-insensitively
  if (/^[A-Za-z]{2,}$/.test(ca) && /^[A-Za-z]{2,}$/.test(cb)) {
    return ca.toLowerCase() === cb.toLowerCase();
  }

  // Base-radix notation (e.g. 52_8 vs 52_{8}): compare canonically, never as plain 52
  const baseRe = /^[+-]?[0-9A-Za-z]+_\{?\d+\}?$/;
  if (baseRe.test(ca) || baseRe.test(cb)) {
    const stripSubBraces = (x: string) =>
      x.replace(/_\{(\d+)\}/g, "_$1").toLowerCase();
    return stripSubBraces(ca) === stripSubBraces(cb);
  }

  // Handle \pm expressions by comparing both +/- branches
  if (a.includes("\\pm") || b.includes("\\pm")) {
    const aPlus = a.replace(/\\pm/g, "+");
    const aMinus = a.replace(/\\pm/g, "-");
    const bPlus = b.replace(/\\pm/g, "+");
    const bMinus = b.replace(/\\pm/g, "-");
    if (
      (mathAtomEqual(aPlus, bPlus) && mathAtomEqual(aMinus, bMinus)) ||
      (mathAtomEqual(aPlus, bMinus) && mathAtomEqual(aMinus, bPlus))
    ) {
      return true;
    }
    return false;
  }

  // Infinity handling
  const normInf = (x: string) =>
    x
      .replace(/^\+/, "")
      .replace(/^\\+/, "\\")
      .replace(/\\infty|infinity/gi, "INF");
  if (normInf(ca).includes("INF") || normInf(cb).includes("INF")) {
    return normInf(ca) === normInf(cb);
  }

  const ta = tokenizeMath(a);
  const tb = tokenizeMath(b);
  if (!ta || !tb) return false;

  const varsA = extractFreeVars(ta);
  const varsB = extractFreeVars(tb);
  if (varsA.size === 0 && varsB.size === 0) {
    const empty = new Map<string, number>();
    const va = evalTokens(ta, empty);
    const vb = evalTokens(tb, empty);
    if (va && vb) return complexApproxEqual(va, vb);
    return false;
  }

  // Symbolic equivalence check via deterministic multi-point probing (Schwartz-Zippel)
  if (varsA.size === varsB.size && [...varsA].every((v) => varsB.has(v))) {
    const varList = [...varsA].sort();
    for (let trial = 0; trial < 4; trial += 1) {
      const env = new Map<string, number>();
      varList.forEach((v, idx) => {
        env.set(v, 1.7320508075 + 0.4142135623 * idx + 0.2718281828 * trial);
      });
      const va = evalTokens(ta, env);
      const vb = evalTokens(tb, env);
      if (!va || !vb || !complexApproxEqual(va, vb)) return false;
    }
    return true;
  }

  return false;
};

/** Strips a leading `var =` from a single assignment when comparing against a plain RHS. */
const stripLeadingAssignment = (s: string): string => {
  const m = /^[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*([^=]+)$/.exec(s);
  return m?.[1]?.trim() ?? s;
};

/** Unordered multiset equality using `mathEqualNormalized` (n <= 12). */
const unorderedListEqual = (
  a: readonly string[],
  b: readonly string[],
  depth: number,
): boolean => {
  if (a.length !== b.length || a.length > 12) return false;
  const used = new Array<boolean>(b.length).fill(false);
  for (const itemA of a) {
    let found = false;
    for (let j = 0; j < b.length; j += 1) {
      if (!used[j] && mathEqualNormalized(itemA, b[j] as string, depth + 1)) {
        used[j] = true;
        found = true;
        break;
      }
    }
    if (!found) return false;
  }

  return true;
};

const mathEqualNormalized = (a: string, b: string, depth = 0): boolean => {
  if (!a || !b || depth > MAX_MATH_DEPTH) return false;

  // Strip one-sided variable assignment like "x = 5" vs "5"
  const aHasEq = a.includes("=");
  const bHasEq = b.includes("=");
  if (aHasEq !== bHasEq) {
    const sa = stripLeadingAssignment(a);
    const sb = stripLeadingAssignment(b);
    if (sa !== a || sb !== b) {
      return mathEqualNormalized(sa, sb, depth + 1);
    }

    return false;
  }
  if (aHasEq && bHasEq) {
    const [aL, ...aRest] = a.split("=");
    const [bL, ...bRest] = b.split("=");
    if (aRest.length === 1 && bRest.length === 1) {
      const a0 = (aL ?? "").trim();
      const a1 = (aRest[0] ?? "").trim();
      const b0 = (bL ?? "").trim();
      const b1 = (bRest[0] ?? "").trim();
      return (
        (mathEqualNormalized(a0, b0, depth + 1) &&
          mathEqualNormalized(a1, b1, depth + 1)) ||
        (mathEqualNormalized(a0, b1, depth + 1) &&
          mathEqualNormalized(a1, b0, depth + 1))
      );
    }
  }

  const ba = unwrapOuterBrackets(a);
  const bb = unwrapOuterBrackets(b);

  // Set notation \{...\} or {...} with commas: unordered comparison
  if (
    ba &&
    bb &&
    (ba.open === "\\{" || ba.open === "{") &&
    (bb.open === "\\{" || bb.open === "{")
  ) {
    const pa = splitTopLevelCommas(ba.inner);
    const pb = splitTopLevelCommas(bb.inner);
    return unorderedListEqual(pa, pb, depth);
  }

  // Tuples and intervals: brackets must match and order matters
  if (ba && bb && (ba.open === "(" || ba.open === "[")) {
    const pa = splitTopLevelCommas(ba.inner);
    const pb = splitTopLevelCommas(bb.inner);
    if (pa.length > 1 || pb.length > 1 || ba.open !== "(" || ba.close !== ")") {
      if (
        ba.open !== bb.open ||
        ba.close !== bb.close ||
        pa.length !== pb.length
      ) {
        return false;
      }
      return pa.every((el, idx) =>
        mathEqualNormalized(el, pb[idx] as string, depth + 1),
      );
    }
  }

  // Bare comma-separated lists (e.g. "1, -2" vs "-2, 1" or "3, 5, 7")
  const listA = splitTopLevelCommas(a);
  const listB = splitTopLevelCommas(b);
  if (listA.length > 1 || listB.length > 1) {
    if (listA.length !== listB.length) return false;
    return unorderedListEqual(listA, listB, depth);
  }

  return mathAtomEqual(a, b);
};

/** Strips a trailing unit suffix (e.g. `\text{ cm}`, ` cm`, ` m/s`) when preceded by a math expression. */
const stripTrailingUnit = (raw: string): string | null => {
  const trimmed = raw
    .trim()
    .replace(/[.;]+$/, "")
    .trim();
  const latexUnit =
    /^([\s\S]+?)\s*\\(?:text|textrm|textsf|mathrm|mbox|hbox)\s*\{\s*[A-Za-z][A-Za-z\s/^0-9.-]*\}\s*$/.exec(
      trimmed,
    );
  if (latexUnit?.[1]?.trim()) {
    return latexUnit[1].trim();
  }
  const plainUnit =
    /^([\s\S]*[\d})%])\s+[A-Za-z]{2,}(?:\s*\/\s*[A-Za-z]+)?(?:\s*\^\s*\{?\d+\}?)?\s*$/.exec(
      trimmed,
    );
  if (plainUnit?.[1]?.trim()) {
    return plainUnit[1].trim();
  }

  return null;
};

/**
 * MATH-500 style mathematical equivalence: extracts `\boxed{...}` (handling nested braces),
 * `#### ...`, or final-line answers, normalizes LaTeX, and compares fractions, radicals,
 * `\pi`/trig constants, percentages, degrees, complex numbers, tuples/intervals/sets, and
 * symbolic expressions.
 */
export const mathEquivalenceMatches = (
  output: string,
  reference: string | null,
): boolean => {
  if (reference === null) return false;
  const rawGot = extractMathAnswer(output);
  const rawWant = extractMathAnswer(reference);
  if (
    !rawGot ||
    !rawWant ||
    rawGot.length > MAX_MATH_LEN ||
    rawWant.length > MAX_MATH_LEN
  ) {
    return false;
  }
  const got = normalizeMathRaw(rawGot);
  const want = normalizeMathRaw(rawWant);
  if (!got || !want) return false;
  if (mathEqualNormalized(got, want)) return true;

  // Retry when exactly one side carries a trailing unit suffix (e.g. `5\text{ cm}` vs `5`),
  // never equating two different explicit units (`5 cm` vs `5 m`).
  const strippedGot = stripTrailingUnit(rawGot);
  const strippedWant = stripTrailingUnit(rawWant);
  if ((strippedGot !== null) !== (strippedWant !== null)) {
    const nextGot = strippedGot !== null ? normalizeMathRaw(strippedGot) : got;
    const nextWant =
      strippedWant !== null ? normalizeMathRaw(strippedWant) : want;
    if (nextGot && nextWant) {
      return mathEqualNormalized(nextGot, nextWant);
    }
  }

  return false;
};
