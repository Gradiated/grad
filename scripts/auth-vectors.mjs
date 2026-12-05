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

/** A JWT over exact payload bytes (for JSON no object literal can express). */
const jwtRaw = (payload, header = {}, key = keys.current) => {
  const head = { alg: "ES256", typ: "at+jwt", kid: key.kid, ...header };
  const input = `${b64(head)}.${Buffer.from(payload).toString("base64url")}`;
  const signature = sign("sha256", Buffer.from(input), {
    key: key.pair.privateKey,
    dsaEncoding: "ieee-p1363",
  });
  return `${input}.${signature.toString("base64url")}`;
};

/** The P-256 group order: (r, n - s) verifies as (r, s) does. */
const P256_N = BigInt(
  "0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
);
const highS = (token) => {
  const [h, p, s] = token.split(".");
  const sig = Buffer.from(s, "base64url");
  const sValue = BigInt(`0x${sig.subarray(32).toString("hex")}`);
  const flipped = (P256_N - sValue).toString(16).padStart(64, "0");
  return `${h}.${p}.${Buffer.concat([sig.subarray(0, 32), Buffer.from(flipped, "hex")]).toString("base64url")}`;
};

/** The same signature bytes, its last base64url character's unused bits set. */
const nonCanonical = (token) => {
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  const last = token.at(-1);
  const index = alphabet.indexOf(last);
  return `${token.slice(0, -1)}${alphabet[index | 1]}`;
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
valid("user_expired_within_skew", "Expired 59 s ago: within the 60 s skew, still valid.", "training", user("training", { iat: NOW - 659, exp: NOW - 59 }));
valid("user_iat_within_skew", "Issued 60 s in the future: within the skew.", "training", user("training", { iat: NOW + 60, exp: NOW + 600 }));
valid("user_lifetime_600", "exp - iat = 600, the maximum.", "training", user("training", { iat: NOW - 10, exp: NOW + 590 }));
valid("user_aud_array_of_one", "aud as a one-element array.", "training", user("training", { aud: [AUDIENCES.training] }));
valid("user_no_scope", "No scope claim: an empty scope list (the service decides).", "training", drop(user("training"), "scope"));
valid("service_training", "A client-credentials token of service:inference for grad's internal listener: no org, no ws.", "training", service("training", "artifacts:read", "service:inference"));
valid("service_internal", "grad's client-credentials token for the product's internal routes.", "internal", service("internal", "billing:prices billing:check"));
valid("service_inference_eval", "grad's eval token for the gateway; the workspace goes in X-Gradiated-Workspace.", "inference", service("inference", "inference:eval"));
valid("delegated_internal", "A token-exchange token: the user's sub, org and ws, act service:grad.", "internal", delegated("models:deploy", { iat: NOW - 30, exp: NOW + 240 }));

valid("user_aud_duplicate_key_last_wins", "Two aud keys in the payload: JSON's last value wins (the token is signed, so this is harmless).", "training", user("training"));
tokenCases.at(-1).token = access(
  jwtRaw(
    JSON.stringify(user("training")).replace(
      '"aud":',
      `"aud":${JSON.stringify(AUDIENCES.inference)},"aud":`,
    ),
  ),
);
valid("service_name_63", "A service name of 63 characters, the maximum.", "training", service("training", "artifacts:read", `service:${"s".repeat(63)}`));
valid("jti_number", "jti as a number: audit only, reported as null.", "training", user("training", { jti: 7 }));
tokenCases.at(-1).expect.principal.jti = null;
valid("act_extra_fields", "act with fields beside sub: only act.sub counts.", "internal", delegated("models:deploy", { act: { sub: "service:grad", note: "x" }, exp: NOW + 240 }));
valid("nesting_32", "Nesting 32 deep (the payload object is depth 1): the maximum.", "training", user("training", { deep: JSON.parse(`${"[".repeat(31)}${"]".repeat(31)}`) }));
{
  const signed = jwt(user("training"));
  tokenCases.push({
    name: "signature_high_s",
    description: "The high-S form (r, n - s) of a valid signature verifies too: ECDSA is malleable, so nothing may be keyed on a token's raw text.",
    now: NOW,
    audience: "training",
    token: access(highS(signed)),
    expect: { valid: true, principal: principal(user("training")) },
  });
}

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

invalid("double_prefix", "grada_ twice: the prefix is stripped once.", "training", `grada_${access(good)}`, "malformed");
invalid("trailing_newline", "A trailing newline.", "training", `${access(good)}\n`, "malformed");
invalid("too_long", "A bearer over 8192 bytes is refused before it is decoded.", "training", access(jwt(user("training", { pad: "x".repeat(8200) }))), "malformed");
invalid("signature_non_canonical", "The signature's last base64url character carries set unused bits: only canonical base64url is accepted.", "training", access(nonCanonical(good)), "malformed");
invalid("payload_padded", "A padded (=) segment.", "training", `grada_${gh}.${gp}=.${gs}`, "malformed");
invalid("nesting_33", "Nesting 33 deep: past the 32-level limit.", "training", access(jwt(user("training", { deep: JSON.parse(`${"[".repeat(32)}${"]".repeat(32)}`) }))), "malformed");
invalid("lone_surrogate", "A lone UTF-16 surrogate escape in a claim.", "training", access(jwtRaw(JSON.stringify(user("training")).replace('"jti":"jti-vector"', '"jti":"\\ud800"'))), "malformed");
invalid("invalid_utf8", "Bytes that are not UTF-8 in a claim.", "training", (() => {
  const text = Buffer.from(JSON.stringify(user("training")));
  const at = text.indexOf("jti-vector");
  text[at + 4] = 0xff;
  text[at + 5] = 0xfe;
  return access(jwtRaw(text));
})(), "malformed");
invalid("exp_huge", "exp 1e400: not a finite number.", "training", access(jwtRaw(JSON.stringify(user("training")).replace(`"exp":${NOW + 540}`, '"exp":1e400'))), "malformed");

// Header.
invalid("alg_none", "alg none.", "training", access(jwt(user("training"), { alg: "none" })), "alg");
invalid("alg_hs256", "HS256 keyed with the public JWK (algorithm confusion).", "training", access(jwt(user("training"), { alg: "HS256" })), "alg");
invalid("alg_rs256", "RS256 under the published kid.", "training", access(jwt(user("training"), { alg: "RS256" })), "alg");
invalid("alg_eddsa", "EdDSA under the published kid.", "training", access(jwt(user("training"), { alg: "EdDSA" })), "alg");
invalid("alg_missing", "No alg.", "training", access(jwt(user("training"), { alg: undefined })), "alg");
invalid("typ_missing", "No typ: not an RFC 9068 access token.", "training", access(jwt(user("training"), { typ: undefined })), "typ");
invalid("typ_jwt", "typ JWT: an ID token or another JWT signed by the same keys.", "training", access(jwt(user("training"), { typ: "JWT" })), "typ");
invalid("kid_missing", "No kid.", "training", access(jwt(user("training"), { kid: undefined })), "kid");
invalid("kid_empty", "kid \"\".", "training", access(jwt(user("training"), { kid: "" })), "kid");
invalid("kid_number", "kid as a number.", "training", access(jwt(user("training"), { kid: 1 })), "kid");
invalid("alg_not_string", "alg as an array.", "training", access(jwt(user("training"), { alg: ["ES256"] })), "alg");
invalid("alg_lower_case", "alg es256: compared exactly.", "training", access(jwt(user("training"), { alg: "es256" })), "alg");
invalid("typ_upper_case", "typ AT+JWT: compared exactly.", "training", access(jwt(user("training"), { typ: "AT+JWT" })), "typ");
invalid("typ_media_type", "typ application/at+jwt: compared exactly.", "training", access(jwt(user("training"), { typ: "application/at+jwt" })), "typ");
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
invalid("signature_zero", "An all-zero signature.", "training", `grada_${gh}.${gp}.${Buffer.alloc(64).toString("base64url")}`, "signature");
invalid("embedded_jwk", "A header carrying its own jwk (and jku), signed by that other key under the published kid: header keys are ignored.", "training", access(jwt(user("training"), { kid: keys.current.kid, jwk: jwk(keys.other), jku: "https://evil.example/jwks" }, keys.other)), "signature");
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
invalid("aud_empty_array", "aud [].", "training", access(jwt(user("training", { aud: [] }))), "aud");
invalid("aud_number_array", "aud [5].", "training", access(jwt(user("training", { aud: [5] }))), "aud");
invalid("iss_missing", "No iss.", "training", access(jwt(drop(user("training"), "iss"))), "iss");

// Times.
invalid("expired", "Expired 61 s ago: beyond the skew.", "training", access(jwt(user("training", { iat: NOW - 661, exp: NOW - 61 }))), "expired");
invalid("expired_at_skew_edge", "exp exactly 60 s ago: exp + skew <= now, expired.", "training", access(jwt(user("training", { iat: NOW - 660, exp: NOW - 60 }))), "expired");
invalid("iat_equals_exp", "iat == exp.", "training", access(jwt(user("training", { iat: NOW, exp: NOW }))), "lifetime");
invalid("exp_fraction", "exp with a fraction: dates are whole seconds.", "training", access(jwt(user("training", { exp: NOW + 540.5 }))), "claims");
invalid("exp_2_pow_63", "exp 2^63: past the 2^53 - 1 date range.", "training", access(jwtRaw(JSON.stringify(user("training")).replace(`"exp":${NOW + 540}`, '"exp":9223372036854775808'))), "claims");
invalid("exp_negative", "A negative exp.", "training", access(jwt(user("training", { iat: -700, exp: -100 }))), "claims");
invalid("nbf_null", "nbf null.", "training", access(jwt(user("training", { nbf: null }))), "claims");
invalid("nbf_string", "nbf as a string.", "training", access(jwt(user("training", { nbf: String(NOW) }))), "claims");
invalid("iat_string", "iat as a string.", "training", access(jwt(user("training", { iat: String(NOW - 60) }))), "claims");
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
invalid("sub_upper_case_uuid", "UUIDs are canonical lower case.", "training", access(jwt(user("training", { sub: USER.toUpperCase() }))), "claims");
invalid("ws_upper_case_uuid", "UUIDs are canonical lower case.", "training", access(jwt(user("training", { ws: WS.toUpperCase() }))), "claims");
invalid("sub_simple_uuid", "A UUID without hyphens.", "training", access(jwt(user("training", { sub: USER.replaceAll("-", "") }))), "claims");
invalid("sub_braced_uuid", "A braced UUID.", "training", access(jwt(user("training", { sub: `{${USER}}` }))), "claims");
invalid("sub_urn_uuid", "A urn:uuid: UUID.", "training", access(jwt(user("training", { sub: `urn:uuid:${USER}` }))), "claims");
invalid("service_name_64", "A service name of 64 characters.", "training", access(jwt(service("training", "x", `service:${"s".repeat(64)}`))), "claims");
invalid("service_name_empty", "service: with no name.", "training", access(jwt(service("training", "x", "service:"))), "claims");
invalid("service_ws_null", "A service token with ws: null (present).", "training", access(jwt(service("training", "x", "service:grad", { ws: null }))), "claims");
invalid("client_id_null", "client_id null.", "training", access(jwt(user("training", { client_id: null }))), "claims");
invalid("client_id_missing", "No client_id: every token names the client that obtained it (usage events need it).", "training", access(jwt(drop(user("training"), "client_id"))), "claims");
invalid("client_id_empty", "client_id \"\".", "training", access(jwt(user("training", { client_id: "" }))), "claims");
invalid("payload_bom", "A payload that starts with a byte-order mark is not JSON.", "training", access(jwtRaw(Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from(JSON.stringify(user("training")))]))), "malformed");
invalid("ws_not_uuid", "A user token whose ws is not a UUID.", "training", access(jwt(user("training", { ws: "../other" }))), "claims");
invalid("org_missing", "A user token without org.", "training", access(jwt(drop(user("training"), "org"))), "claims");
invalid("service_with_ws", "A service token carrying ws: services name the workspace per request.", "training", access(jwt(service("training", "artifacts:read", "service:inference", { ws: WS, org: ORG }))), "claims");
invalid("scope_not_string", "scope as an array.", "training", access(jwt(user("training", { scope: ["training"] }))), "claims");
invalid("act_nested", "Nested act is refused.", "internal", access(jwt(delegated("models:deploy", { act: { sub: "service:grad", act: { sub: "service:inference" } } }))), "act");
invalid("act_not_service", "act.sub must be service:<name>.", "internal", access(jwt(delegated("models:deploy", { act: { sub: USER } }))), "act");
invalid("act_empty", "act {}.", "internal", access(jwt(delegated("models:deploy", { act: {}, exp: NOW + 240 }))), "act");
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
  { name: "bearer_alone", headers: { authorization: "Bearer" }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "bearer_tab", headers: { authorization: "Bearer\tKEY" }, expect: { kind: "api_key", secret: "KEY" } },
  { name: "authorization_twice", description: "Several Authorization values are refused, whatever they hold.", headers: { authorization: ["Bearer KEY", "Bearer KEY"] }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "authorization_non_ascii", description: "A byte outside visible ASCII, space and tab: refused, never a fall back to x-api-key.", headers: { authorization: "Bearer KEY\u00e9", "x-api-key": "KEY" }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "authorization_bom", description: "Only spaces and tabs are trimmed.", headers: { authorization: "\ufeffBearer KEY" }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "x_api_key_refresh", headers: { "x-api-key": "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK" }, expect: { kind: "refresh", secret: "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK" } },
  { name: "x_api_key_access_prefix_only", headers: { "x-api-key": "grada_" }, expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "x_api_key_with_scheme", description: "x-api-key holds a bare token: whitespace inside it is malformed.", headers: { "x-api-key": "Bearer KEY" }, expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "x_api_key_twice", headers: { "x-api-key": ["KEY", "KEY"] }, expect: { kind: "invalid", reason: "malformed_authorization" } },
  { name: "prefix_upper_case", description: "Prefixes are case-sensitive.", headers: { authorization: "Bearer GRADA_abc" }, expect: { kind: "unknown", secret: "GRADA_abc" } },
  { name: "x_gradiated_api_key_alone", description: "The gateway's x-gradiated-api-key reads as x-api-key does.", headers: { "x-gradiated-api-key": "KEY" }, expect: { kind: "api_key", secret: "KEY" } },
  { name: "x_gradiated_api_key_same_as_x_api_key", headers: { "x-gradiated-api-key": "KEY", "x-api-key": "KEY" }, expect: { kind: "api_key", secret: "KEY" } },
  { name: "x_gradiated_api_key_conflict", description: "x-api-key and x-gradiated-api-key with different values are refused.", headers: { "x-gradiated-api-key": "KEY", "x-api-key": "grad_other" }, expect: { kind: "invalid", reason: "conflicting_credentials" } },
  { name: "authorization_wins_over_x_gradiated_api_key", description: "Authorization first; the others are not read (the gateway's own grad_ extraction, which refuses any conflict among the three, is stricter and unchanged).", headers: { authorization: `Bearer grada_${good}`, "x-gradiated-api-key": "KEY" }, expect: { kind: "access", secret: good } },
  { name: "token_with_comma", description: "A comma never belongs to a token (a joined repeated header).", headers: { "x-api-key": "KEY," }, expect: { kind: "invalid", reason: "malformed_token" } },
].map((c) => JSON.parse(JSON.stringify(c).replaceAll("KEY", "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw")));

// classify_token on a bare token (no header rules): only ASCII counts as
// whitespace or control; any other character is part of the token.
const classifyCases = [
  { name: "access", token: "grada_abc.def.ghi", expect: { kind: "access", secret: "abc.def.ghi" } },
  { name: "refresh", token: "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK", expect: { kind: "refresh", secret: "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK" } },
  { name: "api_key", token: "KEY", expect: { kind: "api_key", secret: "KEY" } },
  { name: "unknown", token: "wkr_0123", expect: { kind: "unknown", secret: "wkr_0123" } },
  { name: "empty", token: "", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "access_prefix_only", token: "grada_", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "refresh_prefix_only", token: "gradr_", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "space", token: "KEY x", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "tab", token: "KEY\t", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "newline", token: "grada_abc\n", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "carriage_return", token: "KEY\r", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "vertical_tab", token: "KEY\u000b", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "form_feed", token: "KEY\u000c", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "nul", token: "KEY\u0000", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "unit_separator", token: "KEY\u001f", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "delete", token: "KEY\u007f", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "comma", token: "KEY,", expect: { kind: "invalid", reason: "malformed_token" } },
  { name: "no_break_space", description: "Not ASCII: part of the token.", token: "KEY\u00a0", expect: { kind: "api_key", secret: "KEY\u00a0" } },
  { name: "next_line", description: "U+0085 is a C1 control, not ASCII: part of the token.", token: "gradr_abc\u0085", expect: { kind: "refresh", secret: "gradr_abc\u0085" } },
  { name: "line_separator", token: "grada_abc\u2028", expect: { kind: "access", secret: "abc\u2028" } },
  { name: "byte_order_mark", description: "A leading BOM hides the prefix.", token: "\ufeffgrada_abc", expect: { kind: "unknown", secret: "\ufeffgrada_abc" } },
  { name: "ideographic_space", token: "KEY\u3000", expect: { kind: "api_key", secret: "KEY\u3000" } },
].map((c) => JSON.parse(JSON.stringify(c).replaceAll("KEY", "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw")));

const redactionCases = [
  { name: "access", text: `token=grada_${good} done`, expect: "token=grada_*** done" },
  { name: "refresh", text: "refresh gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK used", expect: "refresh gradr_*** used" },
  { name: "cloud_api_key", text: "key grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw.", expect: "key grad_***." },
  { name: "self_hosted_api_key", text: `key=grad_${"0a".repeat(24)}`, expect: "key=grad_***" },
  { name: "bare_jwt", text: `jwt ${good}`, expect: "jwt jwt_***" },
  { name: "retired_oauth", text: "grado_2YqXbH3nVt0Lw9QeKs8mRfA1cZ7uJp4D", expect: "grado_***" },
  { name: "metric_name", text: "grad_job_oldest_queued_age_seconds_bucket", expect: "grad_job_oldest_queued_age_seconds_bucket" },
  { name: "short_identifier", text: "grad_server grad_auth_reader", expect: "grad_server grad_auth_reader" },
  { name: "url_encoded", text: "q=%20grada_eyJhbGciOiJFUzI1NiJ9.e30.c2ln and %3Dgradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK", expect: "q=%20grada_*** and %3Dgradr_***" },
  { name: "json_escaped", text: "line\\ngradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK", expect: "line\\ngradr_***" },
  { name: "after_word_character", text: "xgrad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw", expect: "xgrad_***" },
  { name: "key_followed_by_dash", text: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw-suffix ok", expect: "grad_*** ok" },
  { name: "key_followed_by_underscore", text: "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw_x ok", expect: "grad_*** ok" },
  { name: "metric_with_digits", text: "grad_http_request_duration_seconds_bucket_le_0_5_9", expect: "grad_http_request_duration_seconds_bucket_le_0_5_9" },
  { name: "short_access_token_kept", text: "grada_short", expect: "grada_short" },
  { name: "token_inside_key_lookalike", description: "A token inside a failed or matched candidate's run is still masked: candidates are tested at every position.", text: `grad_x_grada_${good}`, expect: "grad_***" },
  { name: "token_after_metric_prefix", description: "Overlapping candidates mask their union, under the first one's prefix.", text: `grad_server_grada_${good} end`, expect: "grad_*** end" },
  { name: "refresh_inside_jwt_lookalike", text: "eyJfoo_gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK", expect: "eyJfoo_gradr_***" },
  { name: "key_inside_jwt_lookalike", text: "eyJgrad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw", expect: "eyJgrad_***" },
  { name: "hex_key_after_grad", text: `grad_grad_${"0a".repeat(24)}`, expect: "grad_grad_***" },
  { name: "jwt_after_word_character", text: `%20${good} and x${good}`, expect: "%20jwt_*** and xjwt_***" },
];

// Linear time: 1 MiB of adversarial text, masked within max_ms.
const timingCases = [
  { name: "jwt_lookalikes", repeat: "-eyJaaaaaaaa", bytes: 1 << 20, max_ms: 50 },
  { name: "key_prefixes", repeat: "-grad_", bytes: 1 << 20, max_ms: 50 },
  { name: "token_prefixes", repeat: "xgrada_a.", bytes: 1 << 20, max_ms: 50 },
  { name: "jwt_two_segments", repeat: "eyJaaaaaaaaa.eyJbbbbbbbbb-", bytes: 1 << 20, max_ms: 50 },
];

const header = (file) => ({
  version: 1,
  description: `Gradiated auth test vectors (${file}): see README.md. Generated by scripts/auth-vectors.mjs; test-only keys whose private halves were discarded.`,
});

mkdirSync(OUT, { recursive: true });
const write = (file, body) =>
  writeFileSync(resolve(OUT, file), `${JSON.stringify({ ...header(file), ...body }, null, 2)}\n`);

const p384 = generateKeyPairSync("ec", { namedCurve: "P-384" });
const offCurve = { ...jwk(keys.current), kid: "off-curve" };
offCurve.y = offCurve.x;
const documents = [
  { name: "trusted", document: { keys: [jwk(keys.current), jwk(keys.rotated)] }, expect: { kids: ["vec-current", "vec-rotated"] } },
  { name: "unusable_keys_skipped", description: "Keys that cannot verify ES256 are skipped; the rest are used.", document: { keys: [
    jwk(keys.current),
    { ...p384.publicKey.export({ format: "jwk" }), kid: "p384" },
    { ...rsa.publicKey.export({ format: "jwk" }), kid: "rsa" },
    { ...ed.publicKey.export({ format: "jwk" }), kid: "ed" },
    { ...jwk(keys.rotated), kid: "alg-rs256", alg: "RS256" },
    { ...jwk(keys.rotated), kid: "alg-number", alg: 5 },
    { ...jwk(keys.rotated), kid: "use-enc", use: "enc" },
    { ...jwk(keys.rotated), kid: "private", d: keys.rotated.pair.privateKey.export({ format: "jwk" }).d },
    offCurve,
    { ...jwk(keys.rotated), kid: "" },
    { ...jwk(keys.rotated), kid: 7 },
    { ...jwk(keys.rotated), kid: "short-x", x: "AAAA" },
  ] }, expect: { kids: ["vec-current"] } },
  { name: "duplicate_kid", description: "Two keys under one kid, whatever their types: the document is refused whole.", document: { keys: [jwk(keys.current), { ...jwk(keys.rotated), kid: "vec-current" }] }, expect: { error: "duplicate_kid" } },
  { name: "duplicate_kid_mixed_types", document: { keys: [jwk(keys.current), { ...p384.publicKey.export({ format: "jwk" }), kid: "dup" }, { ...rsa.publicKey.export({ format: "jwk" }), kid: "dup" }] }, expect: { error: "duplicate_kid" } },
  { name: "empty", description: "No keys: refused, so a cache keeps its last good set.", document: { keys: [] }, expect: { error: "no_signing_key" } },
  { name: "no_usable_key", document: { keys: [{ ...p384.publicKey.export({ format: "jwk" }), kid: "p384" }] }, expect: { error: "no_signing_key" } },
  { name: "not_a_key_set", document: { keys: "nope" }, expect: { error: "malformed" } },
  { name: "too_many_keys", description: "More than 32 keys.", document: { keys: Array.from({ length: 33 }, (_, i) => ({ ...jwk(keys.current), kid: `k${i}` })) }, expect: { error: "too_large" } },
];

write("jwks.json", {
  trusted: { keys: [jwk(keys.current), jwk(keys.rotated)] },
  untrusted: { keys: [jwk(keys.other)] },
  max_document_bytes: 262144,
  documents,
});
write("tokens.json", {
  issuer: ISSUER,
  audiences: AUDIENCES,
  skew_seconds: 60,
  max_lifetime_seconds: 600,
  cases: tokenCases,
});
write("bearer.json", { cases: bearerCases, classify: classifyCases });
write("redaction.json", { cases: redactionCases, timing: timingCases });
console.log(
  `wrote ${tokenCases.length} token, ${bearerCases.length} bearer and ${redactionCases.length} redaction vectors to ${OUT}`,
);
