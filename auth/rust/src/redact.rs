//! Masking credentials in logs (spec/fixtures/auth/redaction.json). Every
//! position is a candidate start and overlapping matches mask their union,
//! so a credential inside another candidate's run is still found. Linear
//! time: the end of each byte run is computed in one backward pass, so each
//! position is tested in constant time.

const TOKEN_PREFIXES: [&str; 3] = ["grada_", "gradr_", "grado_"];

fn is_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
}

fn is_b64url(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

fn is_lower_hex(byte: u8) -> bool {
    byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
}

/// `text` with every Gradiated credential masked, its prefix kept
/// (`grada_***`, `grad_***`; a bare JWT becomes `jwt_***`).
pub fn redact_credentials(text: &str) -> String {
    let bytes = text.as_bytes();
    // Every credential starts with "grad" or "eyJ": nothing to scan (or allocate) otherwise.
    if !contains(bytes, b"grad") && !contains(bytes, b"eyJ") {
        return text.to_owned();
    }
    // u32 indices: 16 bytes of tables per input byte, not 32.
    if u32::try_from(bytes.len()).is_ok_and(|n| n < u32::MAX) {
        redact_with::<u32>(text)
    } else {
        redact_with::<usize>(text)
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// An index into the text: `u32` for texts under 4 GiB, `usize` beyond.
trait Index: Copy {
    fn new(i: usize) -> Self;
    fn get(self) -> usize;
}

impl Index for u32 {
    fn new(i: usize) -> Self {
        i as u32
    }
    fn get(self) -> usize {
        self as usize
    }
}

impl Index for usize {
    fn new(i: usize) -> Self {
        i
    }
    fn get(self) -> usize {
        self
    }
}

fn redact_with<I: Index>(text: &str) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    // run_end[i]: where the run of such bytes starting at i ends (i when
    // bytes[i] is not one); next_upper[i]: the first upper-case letter at or after i.
    let mut token_end_t = vec![I::new(n); n + 1];
    let mut b64_end_t = vec![I::new(n); n + 1];
    let mut hex_end_t = vec![I::new(n); n + 1];
    let mut next_upper_t = vec![I::new(n); n + 1];
    for i in (0..n).rev() {
        let b = bytes[i];
        let here = I::new(i);
        token_end_t[i] = if is_token(b) {
            token_end_t[i + 1]
        } else {
            here
        };
        b64_end_t[i] = if is_b64url(b) { b64_end_t[i + 1] } else { here };
        hex_end_t[i] = if is_lower_hex(b) {
            hex_end_t[i + 1]
        } else {
            here
        };
        next_upper_t[i] = if b.is_ascii_uppercase() {
            here
        } else {
            next_upper_t[i + 1]
        };
    }
    let token_end = |i: usize| token_end_t[i].get();
    let b64_end = |i: usize| b64_end_t[i].get();
    let hex_end = |i: usize| hex_end_t[i].get();
    let next_upper = |i: usize| next_upper_t[i].get();

    let match_at = |at: usize| -> Option<(usize, &'static str)> {
        let rest = &bytes[at..];
        if rest.starts_with(b"grad") {
            if let Some(prefix) = TOKEN_PREFIXES
                .iter()
                .find(|p| rest.starts_with(p.as_bytes()))
            {
                let end = token_end(at + prefix.len());
                return (end - at - prefix.len() >= 20).then_some((end, prefix_mask(prefix)));
            }
            if rest.starts_with(b"grad_") {
                let from = at + 5;
                let end = b64_end(from);
                let hex = hex_end(from) - from >= 48;
                let cloud = end - from >= 43 && next_upper(from) < from + 43;
                return (hex || cloud).then_some((end, "grad_***"));
            }
            return None;
        }
        if rest.starts_with(b"eyJ") {
            let first = b64_end(at + 3);
            if first - at - 3 < 8 || !bytes[first..].starts_with(b".eyJ") {
                return None;
            }
            let second = b64_end(first + 4);
            if second - first - 4 < 8 || bytes.get(second) != Some(&b'.') {
                return None;
            }
            let third = b64_end(second + 1);
            return (third - second > 8).then_some((third, "jwt_***"));
        }
        None
    };

    let mut out = String::with_capacity(n);
    let mut copied = 0;
    // The span being masked: start, end and replacement. Spans start at
    // ASCII bytes and end before or at one, so they are char boundaries.
    let mut span: Option<(usize, usize, &str)> = None;
    for at in 0..n {
        let Some((end, label)) = match_at(at) else {
            continue;
        };
        match &mut span {
            Some((_, span_end, _)) if at < *span_end => *span_end = (*span_end).max(end),
            _ => {
                if let Some((start, span_end, label)) = span {
                    out.push_str(&text[copied..start]);
                    out.push_str(label);
                    copied = span_end;
                }
                span = Some((at, end, label));
            }
        }
    }
    if let Some((start, end, label)) = span {
        out.push_str(&text[copied..start]);
        out.push_str(label);
        copied = end;
    }
    out.push_str(&text[copied..]);

    out
}

fn prefix_mask(prefix: &str) -> &'static str {
    match prefix {
        "grada_" => "grada_***",
        "gradr_" => "gradr_***",
        _ => "grado_***",
    }
}
