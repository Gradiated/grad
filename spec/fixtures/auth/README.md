# Auth test vectors

Every Gradiated auth library passes these. The libraries are `@gradiated/auth` (auth/typescript), `gradiated-auth` (auth/rust), and the Python and Go SDK clients for anything they parse. The services that import them are the product API, MCP, gateway, proxy and grad-server.

They implement the token standard in [`docs/AUTH_TOKENS.md`](https://github.com/Gradiated/gradiated/blob/main/docs/AUTH_TOKENS.md) (Gradiated/gradiated), §3 and §4.

`scripts/auth-vectors.mjs` generates them with fresh test keys and throws the private halves away, so regenerating replaces every token. The packages ship a copy at `vectors/auth/*.json`, and CI checks that the copy matches this directory.

Every file has `version` (now `1`) and `description`. A breaking change to the format or the rules bumps `version`.

## `jwks.json`

- `trusted`: the key set a verifier uses (the JWKS). It holds the current key `vec-current` and the previous one `vec-rotated`; both verify.
- `untrusted`: a third P-256 key, `vec-other`. No verifier knows it; the negative cases sign with it.

All keys are ES256 (P-256), `use: "sig"`.

`documents` are JWKS documents a key set must parse to `expect.kids` (the usable keys, in any order) or refuse whole with `expect.error`:

- `malformed`: not an object with a `keys` array.
- `too_large`: over `max_document_bytes` (262144), or more than 32 keys.
- `duplicate_kid`: two keys with one `kid`, whatever their types.
- `no_signing_key`: no usable key, which includes an empty set.

A key is usable when:
- `kid` is a non-empty string;
- `kty` is `EC` and `crv` is `P-256`;
- `alg` is absent or exactly `ES256`, and `use` is absent or exactly `sig`;
- it has no `d`;
- `x` and `y` are 32-byte base64url values that form a point on the curve.

Other keys are skipped. A cache that fetches a refused document keeps its last good set.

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
| 3 | at most 8192 bytes; three canonical unpadded base64url segments (the signature may be empty); header and payload are JSON objects in valid UTF-8 with no lone surrogate, no non-finite number and at most 32 levels of nesting (the object itself is level 1); no `crit` | `malformed` |
| 4 | header `alg` exactly `ES256` | `alg` |
| 5 | header `typ` exactly `at+jwt` | `typ` |
| 6 | header `kid` a non-empty string | `kid` |
| 7 | `kid` in the key set, after at most one refetch | `unknown_key` |
| 8 | the ES256 signature (JOSE `r‖s`, 64 bytes) | `signature` |
| 9 | `iss` exactly the issuer | `iss` |
| 10 | `aud` exactly the audience, or a one-element array of it | `aud` |
| 11 | `exp` and `iat` whole numbers from 0 to 2^53 - 1, and `nbf` the same if present (`null` is present) | `claims` |
| 12 | `exp + skew > now` | `expired` |
| 13 | `iat - skew <= now`, and `nbf - skew <= now` if present | `not_yet_valid` |
| 14 | `iat < exp` and `exp - iat <= max_lifetime` (never `exp - now`) | `lifetime` |
| 15 | the subject (below) | `claims` |
| 16 | `act` (below) | `act` |

Step 15, the subject. UUIDs are canonical: 36 characters, lower-case, hyphenated. Upper-case, unhyphenated, braced and `urn:uuid:` forms are refused.

- `sub` is a UUID: a user. The token needs UUID `ws` and `org`.
- `sub` is `service:<name>`, where the name matches `[a-z][a-z0-9-]{0,62}`: a service. The token must carry no `ws` and no `org`; a service names the workspace per request.
- Anything else is refused, `user:<id>` included.
- `scope`, if present, is a string.
- `client_id` is a non-empty string: every token names the client that obtained it (the gateway's usage events need it).
- `jti` is reported only when it is a string.

Step 16, `act`: when present, only on a user token, an object whose `sub` is `service:<name>` and which has no nested `act`. Other fields in `act` are ignored.

ECDSA signatures are malleable: the high-S form `(r, n - s)` of a valid signature verifies too (`signature_high_s`). Never key anything (a cache, a replay check) on a token's raw text; use `jti` or the claims.

Duplicate JSON keys resolve last-wins (`user_aud_duplicate_key_last_wins`). The token is signed, so this is harmless.

What the library doesn't decide: whether a route takes users, services or delegated tokens, which scope it needs, and whether the user is still a member of `ws` (§4 step 6, at most 15 s cached). Services decide those on the principal.

A key-set outage isn't a vector, because no set was ever fetched. It is a separate error (keys unavailable, 503), not one of these reasons.

## `bearer.json`: finding the credential in a request

```json
{"name": "authorization_wins_over_x_api_key", "headers": {"authorization": "Bearer grada_eyJ…", "x-api-key": "grad_…"}, "expect": {"kind": "access", "secret": "eyJ…"}}
```

Header names are case-insensitive. A header value in a vector is a string, or an array for a header sent several times. The rules:

1. If an `Authorization` header is present, even an empty one, it is the credential, and no other header is read.
   - Sent more than once, holding a byte outside visible ASCII, space and tab, or not `Bearer <token>` is `{"kind": "invalid", "reason": "malformed_authorization"}`. The scheme is case-insensitive and is separated from the token by spaces or tabs. Surrounding spaces and tabs are ignored, and nothing else (not a BOM).
   - A present but unreadable `Authorization` never falls back to another header.
2. Without `Authorization`, `x-api-key` and the gateway's `x-gradiated-api-key` are read the same way.
   - Each one, if present, must be sent once and hold only visible ASCII, spaces and tabs; otherwise the result is `malformed_authorization`.
   - Each is trimmed of spaces and tabs, and a blank one counts as absent.
   - If both are present with different values, the result is `{"kind": "invalid", "reason": "conflicting_credentials"}`. Otherwise the present one is the credential.
3. Neither: `{"kind": "none"}`.

A token with whitespace, a control character or a comma inside it is `malformed_token`. The gateway's own extraction of `grad_` keys refuses any conflict among all three headers. It is stricter, and it is unchanged; these rules are what the libraries apply.

The token's prefix decides the kind:

| Prefix | `kind` | `secret` |
| --- | --- | --- |
| `grada_` | `access` | the JWT, without the prefix |
| `gradr_` | `refresh` | the whole token. The service answers 401 `invalid_token` before any lookup |
| `grad_` | `api_key` | the whole token, unchanged: it is hashed as is |
| anything else | `unknown` | the whole token. The standard answers 401; a service with other credentials (grad's workers) may check them |

`grada_` or `gradr_` with nothing after the prefix is `{"kind": "invalid", "reason": "malformed_token"}`. Prefixes are case-sensitive: `GRADA_…` is `unknown`.

### `classify`: one bare token

`bearer.json` also holds `classify`, cases for `classify_token` called directly on a token, with no header rules:

```json
{"name": "no_break_space", "token": "grad_…\u00a0", "expect": {"kind": "api_key", "secret": "grad_…\u00a0"}}
```

A token is `malformed_token` when it is empty, is only a `grada_` or `gradr_` prefix, or holds a character at or below U+0020 (ASCII space and the ASCII controls), U+007F or a comma. Only ASCII counts: U+00A0, U+0085, U+2028, U+3000 and U+FEFF are characters of the token like any other. Requests never reach these, because the header rules refuse anything outside visible ASCII first, but every library answers a direct call the same way.

## `redaction.json`: masking credentials in logs

```json
{"name": "access", "text": "token=grada_eyJ… done", "expect": "token=grada_*** done"}
```

Every position is a candidate start; overlapping matches mask their union, under the first match's prefix. Nothing is skipped, so a credential inside a failed candidate's run is still found. It runs in linear time: the end of each character run is computed in one backward pass, so each position is tested in constant time.

- `grada_`, `gradr_` or `grado_` **anywhere** (no word boundary: `%20grada_…` and `\ngradr_…` are masked), followed by at least 20 of `[A-Za-z0-9._-]`: the run becomes `***`, and the prefix is kept.
- `grad_` anywhere, followed by a run of `[A-Za-z0-9_-]`. The whole run becomes `***` when either:
  - the run's first 48 characters are lower-case hex (a self-hosted key); or
  - its first 43 characters include an upper-case letter (a Cloud key: 43 random base64url characters).

  Metric and table names like `grad_job_oldest_queued_age_seconds` stay. Upper case, not digits, tells a key apart: metric names have digits.
- A bare JWT: `eyJ` anywhere, then at least 8 base64url characters, a `.`, `eyJ` and at least 8 more, a `.`, and at least 8 more. All three segments become `jwt_***`.

`timing` cases repeat `repeat` up to `bytes` (1 MiB) of text, which must be masked within `max_ms` (50 ms in an optimized build). That pins linear time against adversarial input.

## The config lock: one protocol for every client

The CLI and the TypeScript, Python, Go and Rust SDKs all keep the login in the same config file (`~/.config/grad/config.json` or `GRAD_CONFIG`), and they refresh it under one lock, so a rotated refresh token is never lost to a concurrent refresh. There are no vectors for the lock. These rules are the contract between the implementations, and each one's tests run a holder against the others.

**Paths.** The lock is the directory `<config>.lock.d`. The other paths beside it are `<config>.lock.d.break`, held while a stale lock is being removed, and `<config>.lock.d.gone-<hex>` (and `<config>.lock.d.break.gone-<hex>`), where a removal moves a directory aside before deleting it.

**Owner file.** `<dir>/owner`, UTF-8, four lines each ending in `\n`:

```
<nonce>        32 lowercase hex characters, random per acquisition
<pid>          decimal process id
<host>         see below
<time>         milliseconds since the Unix epoch (informational only)
```

`<host>` is the host name. On Linux it is followed by `#pidns=<inode>`, the inode number of `/proc/self/ns/pid` in decimal. If that file can't be read, the suffix is `#pidns=?`. An owner file that is missing, unreadable, or has an empty nonce or a pid that isn't a number counts as no owner.

**Acquire** (block up to `LOCK_TIMEOUT`):

1. `mkdir <config>.lock.d` with mode 0700. If that succeeds, create `owner` with exclusive create (`O_CREAT|O_EXCL`), write it, then read it back.
   - If the read-back nonce is ours, the lock is held.
   - If the exclusive create failed, another process wrote its owner first: lost race, go to 3.
   - If there is no owner file, the directory was moved away under us: `rmdir` the path (it succeeds only on an empty directory), then go to 3.
2. If the `mkdir` failed because the directory exists and the lock is **stale** (below), take it over (below).
3. If the deadline has passed, fail with a timeout. Otherwise sleep 25–75 ms (random) and go to 1.

**Stale.** A lock directory or a `.break` directory is stale when either of these holds:
- its owner's `<host>` equals ours exactly, ours carries a namespace (`#pidns=<inode>`, not `?`, or a platform without PID namespaces), and the owner's pid no longer exists (`kill(pid, 0)` fails with ESRCH; EPERM means it exists);
- the directory's mtime is `LOCK_STALE` or more in the past, whatever its owner.

A pid is never trusted across hosts or PID namespaces. With the same hostname but different namespaces (a container with host networking, pod containers sharing a volume), only age applies.

**Take over** a lock judged stale with owner `seen` (or with no owner):

1. Acquire `<config>.lock.d.break` exactly as the lock is acquired in step 1, without waiting. If it exists and is stale by the same rules, remove it with *remove if same* (below), using the owner just read, then return to the wait loop. If it exists and isn't stale, return to the wait loop.
2. Holding `.break`, read the lock's owner again. Continue only if it is still `seen` (the same nonce, or still no owner) and the lock is still stale. Then *remove if same* with `seen`.
3. Release `.break` with *remove if same* and our own nonce. Return to the wait loop: the takeover never holds the lock itself; the next `mkdir` competes like any other.

**Remove if same** (`dir`, expected owner nonce or none):

1. `rename(dir, dir + ".gone-" + 16 random hex)`. If that fails, stop: someone else moved or removed it.
2. Read the owner of the moved directory.
   - If it is the expected one (the same nonce, or no owner when none was expected), delete the moved directory recursively.
   - Otherwise it belongs to someone else, who took the path between our check and our rename. If `dir` doesn't exist, rename the moved directory back. If it does exist, delete the moved directory.

**Release** is *remove if same* with our own nonce. A holder whose lock was taken over (it held past `LOCK_STALE`) therefore never deletes its successor's lock: it moves the successor's directory aside, sees the other nonce, and puts it back.

**Timings.**

| Name | Value | Meaning |
| --- | --- | --- |
| `LOCK_STALE` | 60 s | The age after which any lock or `.break` is stale. It is longer than any token request, because a holder only reads, refreshes and writes. |
| `LOCK_TIMEOUT` | 90 s | How long acquire waits before failing. It is longer than `LOCK_STALE`, so a crashed holder on another host never makes a waiter fail. |
| Wait | 25–75 ms | Random sleep between attempts. |

A holder that needs longer than `LOCK_STALE` (a request that stalled, a machine that slept) may lose the lock to a waiter. Any HTTP request made under the lock has a total deadline well inside `LOCK_STALE`.

**What it guarantees.**
- At most one holder at a time, as long as no holder or taker stalls for `LOCK_STALE` or longer.
- A paused taker can't remove a live lock or a fresh `.break`, because *remove if same* checks the owner after the move.
- **Remaining window, accepted:** a third process can `mkdir` the lock in the microseconds between a mistaken move and the move back. The move back then fails, and two processes believe they hold the lock. This needs a stalled taker and a third racing process at once. The worst outcome is one refresh-token rotation lost, which forces one `grad login`.

The NFS caveat: staleness compares the directory's mtime with the local clock. On a network filesystem with clock skew, age-based staleness is off by the skew.
