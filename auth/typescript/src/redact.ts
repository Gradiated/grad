/**
 * Masking credentials in logs (spec/fixtures/auth/redaction.json), in one
 * left-to-right pass without regular expressions: every candidate is
 * decided from its runs once and then skipped, so hostile text costs linear
 * time.
 */

const TOKEN_PREFIXES = ["grada_", "gradr_", "grado_"] as const;

const isTokenChar = (c: number): boolean =>
  (c >= 48 && c <= 57) || // 0-9
  (c >= 65 && c <= 90) || // A-Z
  (c >= 97 && c <= 122) || // a-z
  c === 46 || // .
  c === 95 || // _
  c === 45; // -

const isB64url = (c: number): boolean => c !== 46 && isTokenChar(c);
const isUpper = (c: number): boolean => c >= 65 && c <= 90;
const isLowerHex = (c: number): boolean =>
  (c >= 48 && c <= 57) || (c >= 97 && c <= 102);

/** The end of the run of `accept` characters starting at `from`. */
const runEnd = (
  text: string,
  from: number,
  accept: (c: number) => boolean,
): number => {
  let at = from;
  while (at < text.length && accept(text.charCodeAt(at))) at += 1;
  return at;
};

/** `text` with every Gradiated credential masked, its prefix kept (`grada_***`; a bare JWT becomes `jwt_***`). */
export const redactCredentials = (text: string): string => {
  let out = "";
  let copied = 0;
  let at = 0;

  const mask = (start: number, end: number, replacement: string) => {
    out += text.slice(copied, start) + replacement;
    copied = end;
    at = end;
  };

  while (at < text.length) {
    const c = text.charCodeAt(at);
    if (c === 103 && text.startsWith("grad", at)) {
      const prefix = TOKEN_PREFIXES.find((p) => text.startsWith(p, at));
      if (prefix) {
        const end = runEnd(text, at + prefix.length, isTokenChar);
        if (end - (at + prefix.length) >= 20) mask(at, end, `${prefix}***`);
        else at = Math.max(end, at + 1);
        continue;
      }
      if (text.startsWith("grad_", at)) {
        const from = at + 5;
        const end = runEnd(text, from, isB64url);
        let hex = end - from >= 48;
        for (let i = from; hex && i < from + 48; i += 1) {
          hex = isLowerHex(text.charCodeAt(i));
        }
        let upper = false;
        if (!hex && end - from >= 43) {
          for (let i = from; !upper && i < from + 43; i += 1) {
            upper = isUpper(text.charCodeAt(i));
          }
        }
        if (hex || upper) mask(at, end, "grad_***");
        else at = Math.max(end, at + 1);
        continue;
      }
    }
    if (
      c === 101 &&
      text.startsWith("eyJ", at) &&
      (at === 0 || !isB64url(text.charCodeAt(at - 1)))
    ) {
      const first = runEnd(text, at + 3, isB64url);
      let end = -1;
      if (first - at - 3 >= 8 && text.startsWith(".eyJ", first)) {
        const second = runEnd(text, first + 4, isB64url);
        if (second - first - 4 >= 8 && text.charCodeAt(second) === 46) {
          const third = runEnd(text, second + 1, isB64url);
          if (third - second - 1 >= 8) end = third;
        }
      }
      if (end > 0) mask(at, end, "jwt_***");
      else at = first;
      continue;
    }
    at += 1;
  }

  return out + text.slice(copied);
};
