/**
 * Masking credentials in logs (spec/fixtures/auth/redaction.json). Every
 * position is a candidate start and overlapping matches mask their union,
 * so a credential inside another candidate's run is still found. Linear
 * time: the end of each character run is computed in one backward pass, so
 * each position is tested in constant time.
 */
const isTokenChar = (c) => (c >= 48 && c <= 57) || // 0-9
    (c >= 65 && c <= 90) || // A-Z
    (c >= 97 && c <= 122) || // a-z
    c === 46 || // .
    c === 95 || // _
    c === 45; // -
const isB64url = (c) => c !== 46 && isTokenChar(c);
const isLowerHex = (c) => (c >= 48 && c <= 57) || (c >= 97 && c <= 102);
const isUpper = (c) => c >= 65 && c <= 90;
const TOKEN_PREFIXES = ["grada_", "gradr_", "grado_"];
/** `text` with every Gradiated credential masked, its prefix kept (`grada_***`; a bare JWT becomes `jwt_***`). */
export const redactCredentials = (text) => {
    // Every credential starts with "grad" or "eyJ": nothing to scan (or allocate) otherwise.
    if (!text.includes("grad") && !text.includes("eyJ"))
        return text;
    const n = text.length;
    // runEnd[i]: where the run of such characters starting at i ends (i when
    // text[i] is not one); nextUpper[i]: the first upper-case letter at or after i.
    const tokenEnd = new Int32Array(n + 1);
    const b64End = new Int32Array(n + 1);
    const hexEnd = new Int32Array(n + 1);
    const nextUpper = new Int32Array(n + 1);
    tokenEnd[n] = b64End[n] = hexEnd[n] = nextUpper[n] = n;
    for (let i = n - 1; i >= 0; i -= 1) {
        const c = text.charCodeAt(i);
        tokenEnd[i] = isTokenChar(c) ? tokenEnd[i + 1] : i;
        b64End[i] = isB64url(c) ? b64End[i + 1] : i;
        hexEnd[i] = isLowerHex(c) ? hexEnd[i + 1] : i;
        nextUpper[i] = isUpper(c) ? i : nextUpper[i + 1];
    }
    /** The masked span starting at `at` and its replacement, or null. */
    const matchAt = (at) => {
        const c = text.charCodeAt(at);
        if (c === 103 && text.startsWith("grad", at)) {
            const prefix = TOKEN_PREFIXES.find((p) => text.startsWith(p, at));
            if (prefix) {
                const end = tokenEnd[at + prefix.length];
                return end - at - prefix.length >= 20 ? [end, `${prefix}***`] : null;
            }
            if (text.startsWith("grad_", at)) {
                const from = at + 5;
                const end = b64End[from];
                const hex = hexEnd[from] - from >= 48;
                const cloud = end - from >= 43 && nextUpper[from] < from + 43;
                return hex || cloud ? [end, "grad_***"] : null;
            }
            return null;
        }
        if (c === 101 && text.startsWith("eyJ", at)) {
            const first = b64End[at + 3];
            if (first - at - 3 < 8 || !text.startsWith(".eyJ", first))
                return null;
            const second = b64End[first + 4];
            if (second - first - 4 < 8 || text.charCodeAt(second) !== 46)
                return null;
            const third = b64End[second + 1];
            return third - second - 1 >= 8 ? [third, "jwt_***"] : null;
        }
        return null;
    };
    let out = "";
    let copied = 0;
    /** The span being masked: its start, end and replacement. */
    let start = -1;
    let end = -1;
    let label = "";
    for (let at = 0; at < n; at += 1) {
        const match = matchAt(at);
        if (!match)
            continue;
        if (start >= 0 && at < end) {
            end = Math.max(end, match[0]);
            continue;
        }
        if (start >= 0) {
            out += text.slice(copied, start) + label;
            copied = end;
        }
        [start, end, label] = [at, match[0], match[1]];
    }
    if (start >= 0) {
        out += text.slice(copied, start) + label;
        copied = end;
    }
    return out + text.slice(copied);
};
