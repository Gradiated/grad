const PATTERNS: ReadonlyArray<[RegExp, string]> = [
  // Access, refresh and retired OAuth tokens, wherever they appear.
  [/\b(grad[aor]_)[A-Za-z0-9._-]{20,}/g, "$1***"],
  // API keys: self-hosted (48 hex) and Cloud (43 base64url, which has an
  // upper-case letter or a digit, unlike a metric or table name).
  [/\bgrad_[0-9a-f]{48}\b/g, "grad_***"],
  [
    /\bgrad_(?=[A-Za-z0-9_-]{0,42}[A-Z0-9])[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])/g,
    "grad_***",
  ],
  // Bare JWTs.
  [
    /\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}/g,
    "jwt_***",
  ],
];

/** `text` with every Gradiated credential masked (spec/fixtures/auth/redaction.json). */
export const redactCredentials = (text: string): string =>
  PATTERNS.reduce((out, [re, sub]) => out.replace(re, sub), text);
