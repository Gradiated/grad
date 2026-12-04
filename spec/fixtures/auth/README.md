# Auth test vectors

Every Gradiated auth library passes these. The libraries are `@gradiated/auth` (auth/typescript), `gradiated-auth` (auth/rust), and the Python and Go SDK clients for anything they parse. The services that import them are the product API, MCP, gateway, proxy and grad-server.

They implement the token standard in [`docs/AUTH_TOKENS.md`](https://github.com/Gradiated/gradiated/blob/main/docs/AUTH_TOKENS.md) (Gradiated/gradiated), §3 and §4.

`scripts/auth-vectors.mjs` generates them with fresh test keys and throws the private halves away, so regenerating replaces every token. The packages ship a copy at `vectors/auth/*.json`, and CI checks that the copy matches this directory.

Every file has `version` (now `1`) and `description`. A breaking change to the format or the rules bumps `version`.

## `jwks.json`

- `trusted`: the key set a verifier uses (the JWKS). It holds the current key `vec-current` and the previous one `vec-rotated`; both verify.
- `untrusted`: a third P-256 key, `vec-other`. No verifier knows it; the negative cases sign with it.

All keys are ES256 (P-256), `use: "sig"`.

## `tokens.json`: verifying an access token

```json
{
  "issuer": "https://api.gradiated.com",
  "audiences": {
    "training": "https://api.gradiated.com",
    "inference": "https://api.gradiated.com/inference",
    "api": "https://mcp.gradiated.com/mcp",
    "internal": "https://api.gradiated.com/internal"
  },
  "skew_seconds": 60,
  "max_lifetime_seconds": 600,
  "cases": [
    {
      "name": "user_training",
      "description": "…",
      "now": 1764849060,
      "audience": "training",
      "token": "grada_eyJ…",
      "expect": {"valid": true, "principal": {…}}
    },
    {"name": "expired", "now": 1764849060, "audience": "training", "token": "grada_eyJ…", "expect": {"valid": false, "reason": "expired"}}
  ]
}
```

To check a case, configure a verifier with `issuer`, the case's audience URI (`audiences[case.audience]`), `trusted` as its key set, a 60 s skew and a 600 s maximum lifetime. Pin its clock to `now` (Unix seconds). Then verify `token`, the whole bearer, prefix included.

A valid token yields `expect.principal`:

```json
{
  "kind": "user",
  "sub": "0198ae5a-…",
  "ws": "0198ae5a-…",
  "org": "0198ae5a-…",
  "scopes": ["training", "offline_access"],
  "client_id": "grad-cli",
  "act": null,
  "jti": "jti-vector",
  "iat": 1764849000,
  "exp": 1764849600
}
```

- `kind` is `user` or `service`.
- `ws` and `org` are `null` for services.
- `scopes` is the space-separated `scope` claim, split.
- `act` is `{"sub": "service:<name>"}` on a delegated token, otherwise `null`.
- `client_id` and `jti` are `null` when absent.

A refused token yields `expect.reason`. A library must refuse every invalid case and report the same reason. The checks run in this order, and the first failure is the reason:

| Step | Check | Reason |
| --- | --- | --- |
| 1 | `gradr_…`: refresh tokens are never bearers | `refresh_token` |
| 2 | anything not starting `grada_`: a bare JWT, `grad_`, `grado_` | `missing_prefix` |
| 3 | three base64url segments (the signature may be empty), a JSON-object header and payload, no `crit` | `malformed` |
| 4 | header `alg` exactly `ES256` | `alg` |
| 5 | header `typ` exactly `at+jwt` | `typ` |
| 6 | header `kid` a string | `kid` |
| 7 | `kid` in the key set, after at most one refetch | `unknown_key` |
| 8 | the ES256 signature (JOSE `r‖s`, 64 bytes) | `signature` |
| 9 | `iss` exactly the issuer | `iss` |
| 10 | `aud` exactly the audience, or a one-element array of it | `aud` |
| 11 | `exp` and `iat` numbers, `nbf` a number if present | `claims` |
| 12 | `exp + skew > now` | `expired` |
| 13 | `iat - skew <= now`, and `nbf - skew <= now` if present | `not_yet_valid` |
| 14 | `iat < exp` and `exp - iat <= max_lifetime` (never `exp - now`) | `lifetime` |
| 15 | the subject (below) | `claims` |
| 16 | `act` (below) | `act` |

Step 15, the subject:

- `sub` is a UUID: a user. The token needs UUID `ws` and `org`.
- `sub` is `service:<name>`, where the name matches `[a-z][a-z0-9-]{0,62}`: a service. The token must carry no `ws` and no `org`; a service names the workspace per request.
- Anything else is refused, `user:<id>` included.
- `scope`, if present, is a string.
- `client_id`, if present, is a string.

Step 16, `act`: when present, only on a user token, an object whose `sub` is `service:<name>` and which has no nested `act`.

What the library doesn't decide: whether a route takes users, services or delegated tokens, which scope it needs, and whether the user is still a member of `ws` (§4 step 6, at most 15 s cached). Services decide those on the principal.

A key-set outage isn't a vector, because no set was ever fetched. It is a separate error (keys unavailable, 503), not one of these reasons.

## `bearer.json`: finding the credential in a request

```json
{"name": "authorization_wins_over_x_api_key", "headers": {"authorization": "Bearer grada_eyJ…", "x-api-key": "grad_…"}, "expect": {"kind": "access", "secret": "eyJ…"}}
```

Header names are case-insensitive. The rules:

1. If an `Authorization` header is present, even an empty one, it is the credential.
   - It must be `Bearer <token>`: a case-insensitive scheme, one token, surrounding spaces ignored. Anything else is `{"kind": "invalid", "reason": "malformed_authorization"}`.
   - `x-api-key` is then ignored.
2. Without `Authorization`, a non-blank `x-api-key` (trimmed) is the credential.
3. Neither: `{"kind": "none"}`.

The token's prefix decides the kind:

| Prefix | `kind` | `secret` |
| --- | --- | --- |
| `grada_` | `access` | the JWT, without the prefix |
| `gradr_` | `refresh` | the whole token. The service answers 401 `invalid_token` before any lookup |
| `grad_` | `api_key` | the whole token, unchanged: it is hashed as is |
| anything else | `unknown` | the whole token. The standard answers 401; a service with other credentials (grad's workers) may check them |

`grada_` or `gradr_` with nothing after the prefix is `{"kind": "invalid", "reason": "malformed_token"}`.

## `redaction.json`: masking credentials in logs

```json
{"name": "access", "text": "token=grada_eyJ… done", "expect": "token=grada_*** done"}
```

- Mask `grada_…`, `gradr_…` and `grado_…` wherever they appear, keeping the prefix.
- Mask `grad_` API keys: 48 hex characters (self-hosted) or 43 base64url characters with at least one upper-case letter or digit (Cloud). Metric and table names like `grad_job_oldest_queued_age_seconds` stay.
- Mask bare JWTs as `jwt_***`.
