import { verify } from "node:crypto";

import { AuthError, type JwksCache } from "@gradiated/auth";

import type { Clock } from "../clock.js";
import { ApiError } from "../errors.js";

/**
 * grad's own JWT helpers. Access tokens (`grada_`) are verified by
 * @gradiated/auth; what stays here is today's bare JWTs from the product,
 * for the cut-over only (docs/AUTH_TOKENS.md §7):
 *
 * - user (console and `grad login`) training JWTs on the public API, until
 *   step 1b (GRAD_CLOUD_LEGACY_USER_JWTS=false, then this path goes);
 * - service JWTs on the internal listener, until step 4.
 */

/** The `aud` of today's bare JWTs from the product. */
export const LEGACY_SERVICE_AUDIENCE = "training";

export const authUnavailable = (detail: string) =>
  new ApiError(
    503,
    "auth_unavailable",
    "Authentication service unavailable",
    detail,
  );

/** A token is a JWT when it is three base64url segments, the first a JSON header. */
export const looksLikeJwt = (token: string): boolean =>
  /^eyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/.test(token);

/** A base64url JSON object segment (a JWT header or payload, unverified), or null. */
export const b64json = (segment: string): Record<string, unknown> | null => {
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

/** Whether a JWT claims (unverified) to come from `issuer`. */
export const issuedBy = (token: string, issuer: string): boolean =>
  b64json(token.split(".")[1] ?? "")?.iss === issuer;

export interface LegacyVerifier {
  /** The claims of a valid legacy JWT, or null. Throws 503 when the keys are unavailable. */
  verify(token: string): Promise<Record<string, unknown> | null>;
}

export interface LegacyServiceClaims {
  /** `service:<name>`. */
  sub: string;
  ws: string;
  scopes: string[];
}

export interface LegacyServiceVerifier {
  /** The claims of a valid legacy service JWT, or null. Throws 503 when the keys are unavailable. */
  verify(token: string): Promise<LegacyServiceClaims | null>;
}

const SERVICE_SUB = /^service:[a-z][a-z0-9-]{0,62}$/;

/**
 * Today's bare JWTs (`signTrainingToken`, `signServiceToken` in the
 * product): ES256 over the product's keys (the shared cache), `iss` exact,
 * `aud` training, `exp` with 60 s skew, `iat` required and at most 60 s
 * ahead, and `exp - iat` at most 600 s.
 */
export const createLegacyVerifier = (options: {
  keys: JwksCache;
  issuer: string;
  clock: Clock;
}): LegacyVerifier => ({
  verify: async (token) => {
    if (!looksLikeJwt(token)) return null;
    const [rawHeader, rawPayload, rawSignature] = token.split(".") as [
      string,
      string,
      string,
    ];
    const header = b64json(rawHeader);
    if (
      !header ||
      header.alg !== "ES256" ||
      typeof header.kid !== "string" ||
      header.crit !== undefined
    ) {
      return null;
    }
    let key;
    try {
      key = await options.keys.keyFor(header.kid);
    } catch (error) {
      if (error instanceof AuthError) {
        throw authUnavailable(
          "Could not fetch the Gradiated Cloud signing keys; retry shortly.",
        );
      }
      throw error;
    }
    const signature = Buffer.from(rawSignature, "base64url");
    let signed = false;
    try {
      signed =
        key !== null &&
        signature.length === 64 &&
        verify(
          "sha256",
          Buffer.from(`${rawHeader}.${rawPayload}`, "ascii"),
          { key, dsaEncoding: "ieee-p1363" },
          signature,
        );
    } catch {
      signed = false;
    }
    if (!signed) return null;

    const claims = b64json(rawPayload);
    if (!claims) return null;
    const now = options.clock.now().getTime() / 1000;
    const aud = Array.isArray(claims.aud) ? claims.aud : [claims.aud];
    const { exp, iat } = claims;
    if (
      claims.iss !== options.issuer ||
      aud.length !== 1 ||
      aud[0] !== LEGACY_SERVICE_AUDIENCE ||
      typeof exp !== "number" ||
      typeof iat !== "number" ||
      exp + 60 <= now ||
      iat - 60 > now ||
      exp <= iat ||
      exp - iat > 600
    ) {
      return null;
    }

    return claims;
  },
});

/** Today's service JWTs: a legacy JWT with `sub` service:<name>, `ws`, and `scopes` an array. */
export const createLegacyServiceVerifier = (options: {
  keys: JwksCache;
  issuer: string;
  clock: Clock;
}): LegacyServiceVerifier => {
  const legacy = createLegacyVerifier(options);

  return {
    verify: async (token) => {
      const claims = await legacy.verify(token);
      const { sub, ws, scopes } = claims ?? {};
      if (
        typeof sub !== "string" ||
        !SERVICE_SUB.test(sub) ||
        typeof ws !== "string" ||
        !Array.isArray(scopes)
      ) {
        return null;
      }

      return {
        sub,
        ws,
        scopes: scopes.filter((s): s is string => typeof s === "string"),
      };
    },
  };
};
