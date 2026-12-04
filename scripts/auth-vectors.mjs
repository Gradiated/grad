#!/usr/bin/env node
/**
 * Writes spec/fixtures/auth/: the test vectors every Gradiated auth library
 * (auth/typescript, auth/rust, the Python and Go SDK clients) must pass.
 * The format and the rules are in spec/fixtures/auth/README.md; the token
 * standard is docs/AUTH_TOKENS.md in Gradiated/gradiated.
 *
 * Keys are generated fresh on every run and their private halves are not
 * kept: regenerating replaces every token. Only node:crypto is used.
 *
 *   node scripts/auth-vectors.mjs
 */
import { createHmac, generateKeyPairSync, sign } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const OUT = resolve(
  dirname(fileURLToPath(import.meta.url)),
  "../spec/fixtures/auth",
);

const ISSUER = "https://api.gradiated.com";
const AUDIENCES = {
  training: "https://api.gradiated.com",
  inference: "https://api.gradiated.com/inference",
  api: "https://mcp.gradiated.com/mcp",
  internal: "https://api.gradiated.com/internal",
};
const NOW = 1_764_849_060;
const USER = "0198ae5a-2529-7c1a-801b-dc9d5f876a95";
const ORG = "0198ae5a-2529-7c1a-801b-dc9d5f876a93";
const WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";

const p256 = () => generateKeyPairSync("ec", { namedCurve: "P-256" });
const keys = {
  current: { kid: "vec-current", pair: p256() },
  rotated: { kid: "vec-rotated", pair: p256() },
  other: { kid: "vec-other", pair: p256() },
};
const rsa = generateKeyPairSync("rsa", { modulusLength: 2048 });
const ed = generateKeyPairSync("ed25519");

const jwk = ({ kid, pair }) => ({
  ...pair.publicKey.export({ format: "jwk" }),
  kid,
  alg: "ES256",
  use: "sig",
});

const b64 = (value) => Buffer.from(JSON.stringify(value)).toString("base64url");

/** A compact JWT: `header` over the defaults, signed per its `alg`. */
const jwt = (claims, header = {}, key = keys.current) => {
  const head = { alg: "ES256", typ: "at+jwt", kid: key.kid, ...header };
  for (const [k, v] of Object.entries(head)) if (v === undefined) delete head[k];
  const input = `${b64(head)}.${b64(claims)}`;
  const data = Buffer.from(input);
  const signature =
    head.alg === "none"
      ? Buffer.alloc(0)
      : head.alg === "EdDSA"
        ? sign(null, data, ed.privateKey)
        : head.alg === "RS256"
          ? sign("sha256", data, rsa.privateKey)
          : head.alg === "HS256"
            ? createHmac("sha256", JSON.stringify(jwk(keys.current)))
                .update(input)
                .digest()
            : sign("sha256", data, {
                key: key.pair.privateKey,
                dsaEncoding: "ieee-p1363",
              });

  return `${input}.${signature.toString("base64url")}`;
};

const drop = (object, ...names) => {
  const copy = { ...object };
  for (const name of names) delete copy[name];
  return copy;
};

const base = (audience, claims = {}) => ({
  iss: ISSUER,
  aud: AUDIENCES[audience],
  iat: NOW - 60,
  exp: NOW + 540,
  jti: "jti-vector",
  ...claims,
});

const user = (audience, claims = {}) =>
  base(audience, {
    sub: USER,
    client_id: "grad-cli",
    azp: "grad-cli",
    org: ORG,
    ws: WS,
    scope: audience === "inference" ? "inference" : "training offline_access",
    sid: "sid-vector",
    ...claims,
  });

const service = (audience, scope, name = "service:grad", claims = {}) =>
  base(audience, { sub: name, client_id: name, azp: name, scope, ...claims });

const delegated = (scope, claims = {}) =>
  user("internal", {
    client_id: "service:grad",
    azp: "service:grad",
    act: { sub: "service:grad" },
    scope,
    ...claims,
  });

const access = (token) => `grada_${token}`;

/** The principal a library returns for valid `claims` (see the README). */
const principal = (claims) => {
  const isUser = !claims.sub.startsWith("service:");
  return {
    kind: isUser ? "user" : "service",
    sub: claims.sub,
    ws: isUser ? claims.ws : null,
    org: isUser ? claims.org : null,
    scopes: (claims.scope ?? "").split(" ").filter(Boolean),
    client_id: claims.client_id ?? null,
    act: claims.act ? { sub: claims.act.sub } : null,
    jti: claims.jti ?? null,
    iat: claims.iat,
    exp: claims.exp,
  };
};

const tokenCases = [];
const valid = (name, description, audience, claims, extra = {}) =>
  tokenCases.push({
    name,
    description,
    now: NOW,
    audience,
    token: access(jwt(claims, extra.header, extra.key)),
    expect: { valid: true, principal: principal(claims) },
    ...(extra.now !== undefined ? { now: extra.now } : {}),
  });
const invalid = (name, description, audience, token, reason, now = NOW) =>
  tokenCases.push({
    name,
    description,
    now,
    audience,
    token,
    expect: { valid: false, reason },
  });

// Valid tokens.
valid("user_training", "A user's access token for grad (auth code or device flow).", "training", user("training"));
valid("user_inference", "A user's access token for the gateway.", "inference", user("inference"));
valid(
  "user_training_and_inference_scopes",
  "A training token whose scope also lists inference (the resources share scopes): valid; the verifier checks aud, the service checks its scope.",
  "training",
  user("training", { scope: "training inference offline_access" }),
);
valid("user_rotated_key", "Signed by the previous key, still in the JWKS during its grace period.", "training", user("training"), { key: keys.rotated });
valid("user_expired_within_skew", "Expired 60 s ago: exactly at the edge of the 60 s skew, still valid.", "training", user("training", { iat: NOW - 659, exp: NOW - 59 }));
valid("user_iat_within_skew", "Issued 60 s in the future: within the skew.", "training", user("training", { iat: NOW + 60, exp: NOW + 600 }));
valid("user_lifetime_600", "exp - iat = 600, the maximum.", "training", user("training", { iat: NOW - 10, exp: NOW + 590 }));
valid("user_aud_array_of_one", "aud as a one-element array.", "training", user("training", { aud: [AUDIENCES.training] }));
valid("user_no_scope", "No scope claim: an empty scope list (the service decides).", "training", drop(user("training"), "scope"));
valid("service_training", "A client-credentials token of service:inference for grad's internal listener: no org, no ws.", "training", service("training", "artifacts:read", "service:inference"));
valid("service_internal", "grad's client-credentials token for the product's internal routes.", "internal", service("internal", "billing:prices billing:check"));
valid("service_inference_eval", "grad's eval token for the gateway; the workspace goes in X-Gradiated-Workspace.", "inference", service("inference", "inference:eval"));
valid("delegated_internal", "A token-exchange token: the user's sub, org and ws, act service:grad.", "internal", delegated("models:deploy", { iat: NOW - 30, exp: NOW + 240 }));

// Wrong credential type or shape.
const good = jwt(user("training"));
const [gh, gp, gs] = good.split(".");
invalid("bare_jwt", "A valid token without grada_.", "training", good, "missing_prefix");
invalid("grado_token", "The retired opaque OAuth token.", "training", "grado_2YqXbH3nVt0Lw9QeKs8mRfA1cZ7uJp4D", "missing_prefix");
invalid("refresh_as_bearer", "A refresh token is never a bearer.", "training", "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK", "refresh_token");
invalid("api_key", "An API key is not an access token (it goes to the key lookup).", "training", "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw", "missing_prefix");
invalid("empty_after_prefix", "The prefix alone.", "training", "grada_", "malformed");
invalid("not_a_jwt", "The prefix and garbage.", "training", "grada_not-a-jwt", "malformed");
invalid("two_segments", "Two segments.", "training", `grada_${gh}.${gp}`, "malformed");
invalid("header_not_json", "A header that is not JSON.", "training", `grada_${Buffer.from("nope").toString("base64url")}.${gp}.${gs}`, "malformed");

// Header.
invalid("alg_none", "alg none.", "training", access(jwt(user("training"), { alg: "none" })), "alg");
invalid("alg_hs256", "HS256 keyed with the public JWK (algorithm confusion).", "training", access(jwt(user("training"), { alg: "HS256" })), "alg");
invalid("alg_rs256", "RS256 under the published kid.", "training", access(jwt(user("training"), { alg: "RS256" })), "alg");
invalid("alg_eddsa", "EdDSA under the published kid.", "training", access(jwt(user("training"), { alg: "EdDSA" })), "alg");
invalid("alg_missing", "No alg.", "training", access(jwt(user("training"), { alg: undefined })), "alg");
invalid("typ_missing", "No typ: not an RFC 9068 access token.", "training", access(jwt(user("training"), { typ: undefined })), "typ");
invalid("typ_jwt", "typ JWT: an ID token or another JWT signed by the same keys.", "training", access(jwt(user("training"), { typ: "JWT" })), "typ");
invalid("kid_missing", "No kid.", "training", access(jwt(user("training"), { kid: undefined })), "kid");
invalid("crit_header", "A crit header: refused, no extensions are understood.", "training", access(jwt(user("training"), { crit: ["exp"] })), "malformed");

// Key and signature.
invalid("unknown_kid", "A kid the JWKS does not have.", "training", access(jwt(user("training"), { kid: "vec-unknown" })), "unknown_key");
invalid("other_key", "Signed by a key outside the JWKS under its own kid.", "training", access(jwt(user("training"), {}, keys.other)), "unknown_key");
invalid("other_key_published_kid", "Signed by a key outside the JWKS under the published kid.", "training", access(jwt(user("training"), { kid: keys.current.kid }, keys.other)), "signature");
invalid("tampered_payload", "The payload changed after signing.", "training", `grada_${gh}.${b64({ ...user("training"), ws: "0198ae5a-2529-7c1a-801b-dc9d5f876a99" })}.${gs}`, "signature");
invalid("tampered_signature", "One signature byte flipped.", "training", (() => {
  const sig = Buffer.from(gs, "base64url");
  sig[10] ^= 0x01;
  return `grada_${gh}.${gp}.${sig.toString("base64url")}`;
})(), "signature");
invalid("signature_der", "An ES256 signature in DER instead of the JOSE r||s form.", "training", (() => {
  const der = sign("sha256", Buffer.from(`${gh}.${gp}`), keys.current.pair.privateKey);
  return `grada_${gh}.${gp}.${der.toString("base64url")}`;
})(), "signature");

// Issuer and audience.
invalid("wrong_iss", "Another issuer.", "training", access(jwt(user("training", { iss: "https://evil.example" }))), "iss");
invalid("iss_trailing_slash", "The issuer with a trailing slash: iss is compared exactly.", "training", access(jwt(user("training", { iss: `${ISSUER}/` }))), "iss");
invalid("wrong_aud", "An inference token at grad.", "training", access(jwt(user("inference"))), "aud");
invalid("aud_short_name", "Today's short audience name; audiences are resource URIs.", "training", access(jwt(user("training", { aud: "training" }))), "aud");
invalid("aud_array_of_two", "Two audiences, ours among them.", "training", access(jwt(user("training", { aud: [AUDIENCES.training, AUDIENCES.inference] }))), "aud");
invalid("aud_missing", "No aud.", "training", access(jwt(drop(user("training"), "aud"))), "aud");

// Times.
invalid("expired", "Expired 61 s ago: beyond the skew.", "training", access(jwt(user("training", { iat: NOW - 661, exp: NOW - 61 }))), "expired");
invalid("not_yet_valid_iat", "Issued 61 s in the future.", "training", access(jwt(user("training", { iat: NOW + 61, exp: NOW + 600 }))), "not_yet_valid");
invalid("not_yet_valid_nbf", "nbf 120 s in the future.", "training", access(jwt(user("training", { nbf: NOW + 120 }))), "not_yet_valid");
invalid("lifetime_601", "exp - iat = 601.", "training", access(jwt(user("training", { iat: NOW - 1, exp: NOW + 600 }))), "lifetime");
invalid("lifetime_long_in_last_minutes", "A one-hour token in its last 5 minutes: exp - now is small, exp - iat is not.", "training", access(jwt(user("training", { iat: NOW - 3300, exp: NOW + 300 }))), "lifetime");
invalid("exp_before_iat", "exp before iat.", "training", access(jwt(user("training", { iat: NOW, exp: NOW - 10 }))), "lifetime");
invalid("iat_missing", "No iat.", "training", access(jwt(drop(user("training"), "iat"))), "claims");
invalid("exp_missing", "No exp.", "training", access(jwt(drop(user("training"), "exp"))), "claims");
invalid("exp_string", "exp as a string.", "training", access(jwt(user("training", { exp: String(NOW + 540) }))), "claims");

// Claims.
invalid("sub_missing", "No sub.", "training", access(jwt(drop(user("training"), "sub"))), "claims");
invalid("sub_legacy_user_prefix", "Today's user:<id>; users are bare UUIDs.", "training", access(jwt(user("training", { sub: `user:${USER}` }))), "claims");
invalid("sub_malformed", "A sub that is neither a UUID nor service:<name>.", "training", access(jwt(user("training", { sub: "admin" }))), "claims");
invalid("sub_service_uppercase", "service:<name> is lower-case.", "training", access(jwt(service("training", "x", "service:Grad"))), "claims");
invalid("ws_missing", "A user token without ws.", "training", access(jwt(drop(user("training"), "ws"))), "claims");
invalid("ws_not_uuid", "A user token whose ws is not a UUID.", "training", access(jwt(user("training", { ws: "../other" }))), "claims");
invalid("org_missing", "A user token without org.", "training", access(jwt(drop(user("training"), "org"))), "claims");
invalid("service_with_ws", "A service token carrying ws: services name the workspace per request.", "training", access(jwt(service("training", "artifacts:read", "service:inference", { ws: WS, org: ORG }))), "claims");
invalid("scope_not_string", "scope as an array.", "training", access(jwt(user("training", { scope: ["training"] }))), "claims");
invalid("act_nested", "Nested act is refused.", "internal", access(jwt(delegated("models:deploy", { act: { sub: "service:grad", act: { sub: "service:inference" } } }))), "act");
invalid("act_not_service", "act.sub must be service:<name>.", "internal", access(jwt(delegated("models:deploy", { act: { sub: USER } }))), "act");
invalid("act_on_service_token", "A service token cannot be delegated.", "internal", access(jwt(service("internal", "billing:check", "service:grad", { act: { sub: "service:inference" } }))), "act");

const bearerCases = [
  { name: "authorization_access", headers: { authorization: `Bearer grada_${good}` }, expect: { kind: "access", secret: good } },
  { name: "authorization_api_key", description: "An API key passes through unchanged, prefix included.", headers: { authorization: "Bearer grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "api_key", secret: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" } },
  { name: "authorization_self_hosted_key", headers: { authorization: `Bearer grad_${"0a".repeat(24)}` }, expect: { kind: "api_key", secret: `grad_${"0a".repeat(24)}` } },
  { name: "authorization_refresh", description: "Recognised so the service answers 401 invalid_token before any lookup.", headers: { authorization: "Bearer gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK" }, expect: { kind: "refresh", secret: "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK" } },
  { name: "authorization_unknown", description: "Any other bearer: the service decides (the standard says 401; grad-server also has worker tokens).", headers: { authorization: `Bearer ${good}` }, expect: { kind: "unknown", secret: good } },
  { name: "authorization_scheme_case", headers: { authorization: "bearer grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "api_key", secret: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" } },
  { name: "header_name_case", headers: { Authorization: "Bearer grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "api_key", secret: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" } },
  { name: "authorization_extra_spaces", headers: { authorization: "Bearer   grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw  " }, expect: { kind: "api_key", secret: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" } },
  { name: "authorization_wins_over_x_api_key", description: "Authorization first, whatever x-api-key says (the PR #202 finding).", headers: { authorization: `Bearer grada_${good}`, "x-api-key": "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "access", secret: good } },
  { name: "unrecognised_authorization_still_wins", description: "An Authorization header the service does not accept is never replaced by x-api-key.", headers: { authorization: "Bearer something-else", "x-api-key": "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "unknown", secret: "something-else" } },
  { name: "malformed_authorization_still_wins", headers: { authorization: "Basic dXNlcjpwYXNz", "x-api-key": "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "empty_authorization_still_wins", headers: { authorization: "", "x-api-key": "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "bearer_without_token", headers: { authorization: "Bearer " }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "bearer_two_tokens", headers: { authorization: "Bearer grad_a grad_b" }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "x_api_key_alone", headers: { "x-api-key": "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" }, expect: { kind: "api_key", secret: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" } },
  { name: "x_api_key_access", description: "The prefix decides the kind, whichever header carried it.", headers: { "x-api-key": `grada_${good}` }, expect: { kind: "access", secret: good } },
  { name: "x_api_key_trimmed", headers: { "X-Api-Key": "  grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw " }, expect: { kind: "api_key", secret: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw" } },
  { name: "x_api_key_empty", headers: { "x-api-key": "  " }, expect: { kind: "none" } },
  { name: "none", headers: {}, expect: { kind: "none" } },
  { name: "access_prefix_only", headers: { authorization: "Bearer grada_" }, expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "refresh_prefix_only", headers: { authorization: "Bearer gradr_" }, expect: { kind: "invalid", reason: "malformed_token" } },
];

const redactionCases = [
  { name: "access", text: `token=grada_${good} done`, expect: "token=grada_*** done" },
  { name: "refresh", text: "refresh gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK used", expect: "refresh gradr_*** used" },
  { name: "cloud_api_key", text: "key grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw.", expect: "key grad_***." },
  { name: "self_hosted_api_key", text: `key=grad_${"0a".repeat(24)}`, expect: "key=grad_***" },
  { name: "bare_jwt", text: `jwt ${good}`, expect: "jwt jwt_***" },
  { name: "retired_oauth", text: "grado_2YqXbH3nVt0Lw9QeKs8mRfA1cZ7uJp4D", expect: "grado_***" },
  { name: "metric_name", text: "grad_job_oldest_queued_age_seconds_bucket", expect: "grad_job_oldest_queued_age_seconds_bucket" },
  { name: "short_identifier", text: "grad_server grad_auth_reader", expect: "grad_server grad_auth_reader" },
];

const header = (file) => ({
  version: 1,
  description: `Gradiated auth test vectors (${file}): see README.md. Generated by scripts/auth-vectors.mjs; test-only keys whose private halves were discarded.`,
});

mkdirSync(OUT, { recursive: true });
const write = (file, body) =>
  writeFileSync(resolve(OUT, file), `${JSON.stringify({ ...header(file), ...body }, null, 2)}\n`);

write("jwks.json", {
  trusted: { keys: [jwk(keys.current), jwk(keys.rotated)] },
  untrusted: { keys: [jwk(keys.other)] },
});
write("tokens.json", {
  issuer: ISSUER,
  audiences: AUDIENCES,
  skew_seconds: 60,
  max_lifetime_seconds: 600,
  cases: tokenCases,
});
write("bearer.json", { cases: bearerCases });
write("redaction.json", { cases: redactionCases });
console.log(
  `wrote ${tokenCases.length} token, ${bearerCases.length} bearer and ${redactionCases.length} redaction vectors to ${OUT}`,
);
