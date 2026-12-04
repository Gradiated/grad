import { verify as cryptoVerify } from "node:crypto";

import { ACCESS_TOKEN_PREFIX, REFRESH_TOKEN_PREFIX } from "./bearer.js";
import { invalid, type AuthError } from "./errors.js";
import { createJwksCache, type JwksCache } from "./jwks.js";

/** The required header `typ` of an access token (RFC 9068). */
export const ACCESS_TOKEN_TYP = "at+jwt";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SERVICE = /^service:[a-z][a-z0-9-]{0,62}$/;
const SEGMENT = /^[A-Za-z0-9_-]+$/;
/** A signature segment may be empty (`alg: none`): the `alg` check refuses it. */
const SIGNATURE = /^[A-Za-z0-9_-]*$/;

/**
 * Who a valid access token speaks for (docs/AUTH_TOKENS.md §4). A user's
 * token names its workspace and organization; a service's names neither (a
 * service names the workspace per request). `act` marks a delegated token:
 * `sub` is the user, `act.sub` the service acting for them.
 */
export interface Principal {
  kind: "user" | "service";
  /** The user's UUID, or `service:<name>`. */
  sub: string;
  ws: string | null;
  org: string | null;
  scopes: string[];
  clientId: string | null;
  act: { sub: string } | null;
  jti: string | null;
  /** Unix seconds. */
  iat: number;
  exp: number;
}

export interface VerifierOptions {
  /** `iss`, compared exactly (e.g. https://api.gradiated.com). */
  issuer: string;
  /** This service's resource URI: `aud` must be exactly it. */
  audience: string;
  /** The shared key cache, or a JWKS URL (one cache per verifier). */
  jwks: JwksCache | string;
  /** Milliseconds since the epoch (default `Date.now`). */
  now?: () => number;
  /** Tolerated clock skew in seconds (default 60). */
  skewSeconds?: number;
  /** The longest lifetime, `exp - iat`, in seconds (default 600). */
  maxLifetimeSeconds?: number;
}

export interface Verifier {
  /**
   * The principal of a bearer token (`grada_` + JWT, as presented). Throws
   * `AuthError`: `invalid_token` (401) with the reason, or
   * `keys_unavailable` (503).
   */
  verify(token: string): Promise<Principal>;
}

const json = (segment: string): Record<string, unknown> | null => {
  if (!SEGMENT.test(segment)) return null;
  try {
    const value = JSON.parse(
      Buffer.from(segment, "base64url").toString("utf8"),
    ) as unknown;
    return value && typeof value === "object" && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
};

const isNumber = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

const fail = (reason: Parameters<typeof invalid>[0]): never => {
  throw invalid(reason);
};

/** The subject and the delegation, checked: steps 15 and 16. */
const principalOf = (claims: Record<string, unknown>): Principal => {
  const { sub, ws, org, scope, client_id: clientId, act, jti } = claims;
  if (typeof sub !== "string") return fail("claims");
  if (scope !== undefined && typeof scope !== "string") return fail("claims");
  if (clientId !== undefined && typeof clientId !== "string") {
    return fail("claims");
  }
  let kind: Principal["kind"];
  if (UUID.test(sub)) {
    if (typeof ws !== "string" || !UUID.test(ws)) return fail("claims");
    if (typeof org !== "string" || !UUID.test(org)) return fail("claims");
    kind = "user";
  } else if (SERVICE.test(sub)) {
    if (ws !== undefined || org !== undefined) return fail("claims");
    kind = "service";
  } else {
    return fail("claims");
  }

  let actor: Principal["act"] = null;
  if (act !== undefined) {
    const value = act as Record<string, unknown> | null;
    if (
      kind !== "user" ||
      !value ||
      typeof value !== "object" ||
      Array.isArray(value) ||
      typeof value.sub !== "string" ||
      !SERVICE.test(value.sub) ||
      value.act !== undefined
    ) {
      return fail("act");
    }
    actor = { sub: value.sub };
  }

  return {
    kind,
    sub,
    ws: kind === "user" ? (ws as string) : null,
    org: kind === "user" ? (org as string) : null,
    scopes: typeof scope === "string" ? scope.split(" ").filter(Boolean) : [],
    clientId: typeof clientId === "string" ? clientId : null,
    act: actor,
    jti: typeof jti === "string" ? jti : null,
    iat: claims.iat as number,
    exp: claims.exp as number,
  };
};

/**
 * One issuer and one audience (docs/AUTH_TOKENS.md §4 steps 2-5, and the
 * claim shapes of §4): ES256 only, `typ: at+jwt`, `iss` and `aud` exact,
 * `exp` and `iat` within the skew, `exp - iat` at most the lifetime. Route
 * policy (users, services, `act`), scopes and membership are the caller's.
 */
export const createVerifier = (options: VerifierOptions): Verifier => {
  const now = options.now ?? Date.now;
  const skew = options.skewSeconds ?? 60;
  const maxLifetime = options.maxLifetimeSeconds ?? 600;
  const keys =
    typeof options.jwks === "string"
      ? createJwksCache({ url: options.jwks, now })
      : options.jwks;

  return {
    verify: async (token) => {
      if (token.startsWith(REFRESH_TOKEN_PREFIX)) fail("refresh_token");
      if (!token.startsWith(ACCESS_TOKEN_PREFIX)) fail("missing_prefix");
      const parts = token.slice(ACCESS_TOKEN_PREFIX.length).split(".");
      if (parts.length !== 3) return fail("malformed");
      const [rawHeader, rawPayload, rawSignature] = parts as [
        string,
        string,
        string,
      ];
      const header = json(rawHeader);
      const claims = json(rawPayload);
      if (!header || !claims || !SIGNATURE.test(rawSignature)) {
        return fail("malformed");
      }
      if (header.crit !== undefined) fail("malformed");
      if (header.alg !== "ES256") fail("alg");
      if (header.typ !== ACCESS_TOKEN_TYP) fail("typ");
      if (typeof header.kid !== "string") fail("kid");

      const key = await keys.keyFor(header.kid as string);
      if (!key) return fail("unknown_key");
      const signature = Buffer.from(rawSignature, "base64url");
      let signed = false;
      try {
        signed =
          signature.length === 64 &&
          cryptoVerify(
            "sha256",
            Buffer.from(`${rawHeader}.${rawPayload}`, "ascii"),
            { key, dsaEncoding: "ieee-p1363" },
            signature,
          );
      } catch {
        signed = false;
      }
      if (!signed) fail("signature");

      if (claims.iss !== options.issuer) fail("iss");
      const aud = Array.isArray(claims.aud) ? claims.aud : [claims.aud];
      if (aud.length !== 1 || aud[0] !== options.audience) fail("aud");
      const { exp, iat, nbf } = claims;
      if (!isNumber(exp) || !isNumber(iat)) return fail("claims");
      if (nbf !== undefined && !isNumber(nbf)) fail("claims");
      const nowS = now() / 1000;
      if (exp + skew <= nowS) fail("expired");
      if (iat - skew > nowS || (isNumber(nbf) && nbf - skew > nowS)) {
        fail("not_yet_valid");
      }
      if (exp <= iat || exp - iat > maxLifetime) fail("lifetime");

      return principalOf(claims);
    },
  };
};

/** Whether the principal's scopes include `scope`. */
export const hasScope = (principal: Principal, scope: string): boolean =>
  principal.scopes.includes(scope);

export type { AuthError };
