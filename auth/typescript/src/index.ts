/**
 * Gradiated access tokens (docs/AUTH_TOKENS.md in Gradiated/gradiated):
 *
 * - `parseBearer` / `classifyToken`: the request's credential and its kind;
 * - `createVerifier` over a shared `createJwksCache`: a `grada_` token to a
 *   `Principal`, or an `AuthError` (401 `invalid_token`, 503 `keys_unavailable`);
 * - `createTokenEndpoint` with a `ClientAuthentication` (`publicClient`,
 *   `kubernetesServiceAccount`), `createServiceTokens` (client credentials
 *   and token exchange, cached) and `createLoginSession` (a user's refresh
 *   token, rotated under a lock, and an access token per resource);
 * - `redactCredentials` for logs.
 *
 * Membership, route policy and scopes stay with each service. The test
 * vectors every implementation passes ship in `vectors/auth/`.
 */
export {
  ACCESS_TOKEN_PREFIX,
  API_KEY_PREFIX,
  classifyToken,
  parseBearer,
  REFRESH_TOKEN_PREFIX,
  type Bearer,
  type ClassifiedToken,
  type HeaderSource,
  type TokenKind,
} from "./bearer.js";
export {
  ACCESS_TOKEN_TYPE,
  createServiceTokens,
  createTokenEndpoint,
  DEVICE_CODE_GRANT,
  expiresAt,
  KUBERNETES_ASSERTION_TYPE,
  kubernetesServiceAccount,
  OAuthError,
  publicClient,
  quiet,
  TOKEN_EXCHANGE_GRANT,
  tokenExp,
  type ClientAuthentication,
  type ServiceTokens,
  type ServiceTokensOptions,
  type TokenEndpoint,
  type TokenEndpointOptions,
  type TokenResponse,
} from "./client.js";
export { AuthError, type InvalidReason } from "./errors.js";
export {
  createJwksCache,
  JwksError,
  MAX_JWKS_BYTES,
  parseJwks,
  staticJwks,
  type Jwks,
  type JwksCache,
  type JwksCacheOptions,
  type JwksSource,
} from "./jwks.js";
export {
  configLockDir,
  LOCK_STALE_MS,
  LOCK_TIMEOUT_MS,
  lockHost,
  withLockDir,
  type LockOptions,
} from "./lock.js";
export {
  createLoginSession,
  LoginRequired,
  type LoginSession,
  type LoginSessionOptions,
  type LoginStore,
  type StoredAccess,
  type StoredLogin,
} from "./login.js";
export { redactCredentials } from "./redact.js";
export {
  ACCESS_TOKEN_TYP,
  createVerifier,
  MAX_JSON_DEPTH,
  MAX_TOKEN_BYTES,
  hasScope,
  type Principal,
  type Verifier,
  type VerifierOptions,
} from "./verifier.js";
