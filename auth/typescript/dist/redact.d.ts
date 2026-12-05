/**
 * Masking credentials in logs (spec/fixtures/auth/redaction.json). Every
 * position is a candidate start and overlapping matches mask their union,
 * so a credential inside another candidate's run is still found. Linear
 * time: the end of each character run is computed in one backward pass, so
 * each position is tested in constant time.
 */
/** `text` with every Gradiated credential masked, its prefix kept (`grada_***`; a bare JWT becomes `jwt_***`). */
export declare const redactCredentials: (text: string) => string;
