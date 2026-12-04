import {
  createJwksCache,
  createVerifier,
  type JwksCache,
  type Verifier,
} from "@gradiated/auth";

import { createLegacyServiceVerifier } from "../../src/cloud/jwt.js";
import type { ManualClock } from "./clock.js";

/** grad's verifier of access tokens over a JWKS URL, on the test clock (@gradiated/auth). */
export const accessVerifier = (options: {
  jwksUrl: string;
  issuer: string;
  clock: ManualClock;
  audience?: string;
  keys?: JwksCache;
}): Verifier => {
  const now = () => options.clock.now().getTime();

  return createVerifier({
    issuer: options.issuer,
    audience: options.audience ?? options.issuer,
    jwks: options.keys ?? createJwksCache({ url: options.jwksUrl, now }),
    now,
  });
};

/** Today's bare service JWTs, over the same JWKS URL. */
export const legacyVerifier = (options: {
  jwksUrl: string;
  issuer: string;
  clock: ManualClock;
}) =>
  createLegacyServiceVerifier({
    keys: createJwksCache({
      url: options.jwksUrl,
      now: () => options.clock.now().getTime(),
    }),
    issuer: options.issuer,
    clock: options.clock,
  });
