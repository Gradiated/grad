# @gradiated/auth

Gradiated access tokens for services and clients: finding the credential in a request, verifying `grada_` access tokens against the product API's JWKS, and the OAuth clients (refresh-token rotation, client credentials, token exchange). The standard is [`docs/AUTH_TOKENS.md`](https://github.com/Gradiated/gradiated/blob/main/docs/AUTH_TOKENS.md) in Gradiated/gradiated. The Rust crate `gradiated-auth` (`auth/rust`) has the same verifying API.

The package has no runtime dependencies and needs Node 20 or later.

## Installing: internal, not published

`@gradiated/auth` isn't on npm (`"private": true`), because it is internal to Gradiated's services.
- **In this repository**, grad-server uses it by path: `"@gradiated/auth": "link:../../auth/typescript"`.
- **Elsewhere** (the product API, MCP), add a git dependency pinned to a full grad commit. grad is public, so no token is needed:

  ```json
  "@gradiated/auth": "github:Gradiated/grad#<full commit sha>&path:auth/typescript"
  ```

  pnpm builds a git-hosted package through its `prepare` script (`tsc`). It installs the package's devDependencies for that, then installs `dist/`. With pnpm 10, allow the build once in the consuming workspace:

  ```json
  "pnpm": { "onlyBuiltDependencies": ["@gradiated/auth"] }
  ```

  After that, `pnpm install --frozen-lockfile` works the same in CI and in Docker builds. Move the pin by changing the sha. The lockfile records the commit, so the build is reproducible.

The SDKs carry the client half (login, refresh, the config lock, the token endpoint) themselves. `@gradiated/grad` contains a checked copy of `client.ts`, `login.ts` and `lock.ts`, so SDK users never install this package.

## Services: verify a request

```ts
import { AuthError, createJwksCache, createVerifier, parseBearer } from "@gradiated/auth";

// One key cache per process, shared by every verifier of the issuer.
const jwks = createJwksCache({ url: "http://api.gradiated.svc:3001/api/auth/jwks" });
await jwks.prefetch();

const verifier = createVerifier({
  issuer: "https://api.gradiated.com",
  audience: "https://api.gradiated.com/inference", // this service's resource URI
  jwks,
});

const bearer = parseBearer(request.headers);
switch (bearer.kind) {
  case "api_key":
    return checkApiKey(bearer.secret); // grad_…: your key lookup, unchanged; the whole key
  case "access": {
    try {
      const principal = await verifier.verify(`grada_${bearer.secret}`);
      // principal.kind "user" | "service", sub, ws, org, scopes, act, clientId (always set), jti, iat, exp.
      // Yours: the route's policy (users, services, act.sub), its scope
      // (hasScope), and the membership of a user in ws, cached at most 15 s.
    } catch (error) {
      if (error instanceof AuthError && error.code === "keys_unavailable") return 503;
      return 401; // error.reason: expired, aud, signature, …
    }
  }
  case "refresh": return 401; // refresh tokens are never bearers: answer before any lookup
  case "unknown": // other credentials of your own, or 401
  case "none":
  case "invalid": return 401;
}
```

`createVerifier` checks, in this order: the `grada_` prefix, the JWT's shape (8 KiB at most, canonical base64url, valid UTF-8, JSON nested at most 32 deep), `alg` exactly ES256, `typ` exactly `at+jwt`, `kid`, the key and the signature, `iss`, `aud`, `exp` (60 s skew), `iat` and `nbf`, the lifetime `exp - iat` ≤ 600, the subject and `act`. A refused token throws `AuthError` with `code: "invalid_token"` and the first failing `reason`. If the key set can't be fetched, it throws `code: "keys_unavailable"`. Messages never contain the token.

The JWKS cache:
- fetches on first use, or at start with `prefetch()`;
- refreshes every 10 minutes in the background, and 30 s after a failure;
- refetches for an unknown `kid` at most every 30 s, with one fetch at a time;
- keeps the last good set when a fetch fails, or when a document is refused: empty, no usable key, a duplicate `kid`, over 256 KiB or 32 keys;
- while no set has ever been fetched, fetches at most every 30 s.

For tests, `staticJwks(set)` stands in for it.

`redactCredentials(text)` masks every token form for logs.

## Services: tokens of your own

```ts
import { createServiceTokens, createTokenEndpoint, kubernetesServiceAccount } from "@gradiated/auth";

const tokens = createServiceTokens({
  endpoint: createTokenEndpoint({
    url: process.env.GRAD_CLOUD_TOKEN_URL!,
    auth: kubernetesServiceAccount("service:grad", "/var/run/secrets/gradiated/token-endpoint/token"),
  }),
});

const billing = await tokens.token("https://api.gradiated.com/internal", "billing:check");
const delegated = await tokens.exchange(userAccessToken, "https://api.gradiated.com/internal", "models:deploy");
```

Tokens are cached until a minute before they expire, per resource and scope. Exchanges are also cached per subject token. Concurrent callers share one request. A `ClientAuthentication` is any function that adds the client's identity to the token request's form; `publicClient(id)` and `kubernetesServiceAccount(id, file)` are built in. The service-account file is re-read on every request because the kubelet rotates it. Refusals and failures throw `OAuthError` with the RFC 6749 `error` and `transient`.

## Clients: a user's login

```ts
import { configLockDir, createLoginSession, createTokenEndpoint, publicClient, withLockDir } from "@gradiated/auth";

const session = createLoginSession({
  store: { load, save, lock: (fn) => withLockDir(configLockDir(configPath), fn) },
  endpoint: createTokenEndpoint({ url: tokenUrl, auth: publicClient("grad-cli") }),
});
const training = await session.accessToken("https://api.gradiated.com");
const inference = await session.accessToken("https://api.gradiated.com/inference");
```

The session keeps one access token per resource and reuses it until a minute before it expires.

When the token is about to expire, the session first re-reads the store, because another process may already have refreshed it. If it still needs a refresh, it takes the store's lock, reads the store again, spends the refresh token for that resource, and saves the rotated refresh token together with the new access token.

If the refresh is refused (`invalid_grant`) but the stored token changed meanwhile, the session retries once with the stored token. Otherwise it throws `LoginRequired`, and the user runs `grad login`.

`save` must replace the login atomically (write a temporary file, then rename it), because `load` also runs outside the lock. If `save` fails after a refresh, the session keeps the rotated login in memory, uses it, and saves it with the next refresh. `forget(resource)` marks the last token handed out as refused, so the next call refreshes instead of reusing it.

`withLockDir(configLockDir(configPath), fn)` is the cross-process lock that every Gradiated client takes around a refresh: the CLI and the TypeScript, Python, Go and Rust SDKs. The protocol is written down once, in [`spec/fixtures/auth/README.md`](../../spec/fixtures/auth/README.md#the-config-lock-one-protocol-for-every-client):
- `mkdir <config>.lock.d`, then an owner file (nonce, pid, host with its PID namespace) created exclusively and read back.
- A crashed holder's lock is taken over at once. That requires its pid to be gone, on the same host, in the same PID namespace. Any lock or `.break` 60 s old is taken over too.
- A takeover holds `.break`, which has an owner of its own. Removing a lock or a `.break` moves it aside, checks that it is still the one judged stale, and puts it back if it isn't. Release works the same way, so a paused taker or a late holder never removes someone else's lock.
- A waiter gives up after 90 s.

The token endpoint's 30 s reuse window still covers a race with a client that doesn't take the lock.

`TokenResponse` objects, and the logins the session saves, never print a token through `util.inspect` or `console.log`. `JSON.stringify` is left alone, so stores can still persist them.

## Test vectors

`vectors/auth/*.json` in the package are the vectors every Gradiated auth library passes. Load them from the pinned version: `@gradiated/auth/vectors/auth/tokens.json`. Their format is in [`spec/fixtures/auth/README.md`](https://github.com/Gradiated/grad/blob/main/spec/fixtures/auth/README.md).
