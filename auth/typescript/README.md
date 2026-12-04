# @gradiated/auth

Gradiated access tokens for services, server-side only: finding the credential in a request, verifying `grada_` access tokens against the product API's JWKS, redaction, and a service's own tokens (client credentials and token exchange). The standard is [`docs/AUTH_TOKENS.md`](https://github.com/Gradiated/gradiated/blob/main/docs/AUTH_TOKENS.md) in Gradiated/gradiated. The Rust crate `gradiated-auth` (`auth/rust`) has the same verifying API.

The package has no runtime dependencies and needs Node 20 or later.

## Installing: internal, not published

`@gradiated/auth` isn't on npm (`"private": true`), because it is internal to Gradiated's services.
- **In this repository**, grad-server uses it by path: `"@gradiated/auth": "link:../../auth/typescript"`.
- **Elsewhere** (the product API, MCP), vendor the `pnpm pack` tarball of a pinned grad commit and depend on it with `file:`. grad is public, so no token is needed:

  ```sh
  git -C grad checkout <full commit sha>
  pnpm -C grad/auth/typescript pack --pack-destination vendor/   # gradiated-auth-0.0.0.tgz
  ```

  ```json
  "@gradiated/auth": "file:vendor/gradiated-auth-<grad sha>.tgz"
  ```

  `dist/` is committed and checked against a fresh build in CI, so the tarball holds the build, and installing needs no build step and no devDependencies. The tarball is reproducible: it holds only `package.json`, `README.md`, `dist/` and `vectors/`, so CI can repack the pinned commit and compare the bytes.
  - Don't use a git dependency with a subdirectory (`github:Gradiated/grad#<sha>&path:auth/typescript`). pnpm 10.34 drops `&path:` from the lockfile's resolution. A frozen install from a clean store then extracts the whole repository, without the package's `dist/`.

  After changing `src/`, run `pnpm -C auth/typescript build` and commit `dist/` with it.

User logins, refresh tokens and the config lock belong to the `grad` CLI alone. The SDKs take API keys only.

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

Tokens are cached until a minute before they expire, per resource and scope. Exchanges are also cached per subject token. Concurrent callers share one request. Ask for one scope per request, because the product refuses a client-credentials request with none or several. A `ClientAuthentication` is any function that adds the client's identity to the token request's form; `kubernetesServiceAccount(id, file)` is built in. The service-account file is re-read on every request because the kubelet rotates it. Refusals and failures throw `OAuthError` with the RFC 6749 `error` and `transient`.

`TokenResponse` objects never print a token through `util.inspect` or `console.log`. `JSON.stringify` is left alone.

## Test vectors

`vectors/auth/*.json` in the package are the vectors every Gradiated auth library passes. Load them from the pinned version: `@gradiated/auth/vectors/auth/tokens.json`. Their format is in [`spec/fixtures/auth/README.md`](https://github.com/Gradiated/grad/blob/main/spec/fixtures/auth/README.md).
