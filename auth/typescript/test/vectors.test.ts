import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import {
  AuthError,
  createVerifier,
  parseBearer,
  redactCredentials,
  staticJwks,
  type Jwks,
  type Principal,
} from "../src/index.js";

const load = <T>(file: string): T =>
  JSON.parse(
    readFileSync(new URL(`../vectors/auth/${file}`, import.meta.url), "utf8"),
  ) as T;

interface TokenCase {
  name: string;
  description: string;
  now: number;
  audience: string;
  token: string;
  expect:
    | {
        valid: true;
        principal: Omit<Principal, "clientId"> & { client_id: string | null };
      }
    | { valid: false; reason: string };
}

const jwks = load<{ version: number; trusted: Jwks; untrusted: Jwks }>(
  "jwks.json",
);
const tokens = load<{
  version: number;
  issuer: string;
  audiences: Record<string, string>;
  skew_seconds: number;
  max_lifetime_seconds: number;
  cases: TokenCase[];
}>("tokens.json");
const bearer = load<{
  version: number;
  cases: Array<{
    name: string;
    headers: Record<string, string>;
    expect: Record<string, string>;
  }>;
}>("bearer.json");
const redaction = load<{
  version: number;
  cases: Array<{ name: string; text: string; expect: string }>;
}>("redaction.json");

describe("spec/fixtures/auth vectors", () => {
  it("reads version 1 of every file", () => {
    for (const file of [jwks, tokens, bearer, redaction]) {
      expect(file.version).toBe(1);
    }
    expect(tokens.cases.length).toBeGreaterThan(50);
  });

  it("ships the same vectors as spec/fixtures/auth", () => {
    for (const file of [
      "jwks.json",
      "tokens.json",
      "bearer.json",
      "redaction.json",
    ]) {
      expect(
        readFileSync(
          new URL(`../vectors/auth/${file}`, import.meta.url),
          "utf8",
        ),
        file,
      ).toBe(
        readFileSync(
          new URL(`../../../spec/fixtures/auth/${file}`, import.meta.url),
          "utf8",
        ),
      );
    }
  });

  it.each(tokens.cases.map((c) => [c.name, c] as const))(
    "token: %s",
    async (_name, c) => {
      const verifier = createVerifier({
        issuer: tokens.issuer,
        audience: tokens.audiences[c.audience] as string,
        jwks: staticJwks(jwks.trusted),
        now: () => c.now * 1000,
        skewSeconds: tokens.skew_seconds,
        maxLifetimeSeconds: tokens.max_lifetime_seconds,
      });
      const outcome = await verifier.verify(c.token).then(
        (principal) => ({ principal }),
        (error: unknown) => ({ error }),
      );
      if (c.expect.valid) {
        expect(outcome, c.description).toHaveProperty("principal");
        const { client_id: clientId, ...rest } = c.expect.principal;
        expect((outcome as { principal: Principal }).principal).toEqual({
          ...rest,
          clientId,
        });
      } else {
        const error = (outcome as { error?: unknown }).error;
        expect(error, c.description).toBeInstanceOf(AuthError);
        expect(error).toMatchObject({
          code: "invalid_token",
          reason: c.expect.reason,
        });
        // Messages never carry token text.
        const secret = c.token.slice(6, 30);
        if (secret) expect((error as Error).message).not.toContain(secret);
      }
    },
  );

  it.each(bearer.cases.map((c) => [c.name, c] as const))(
    "bearer: %s",
    (_name, c) => {
      expect(parseBearer(c.headers)).toEqual(c.expect);
      expect(parseBearer(new Headers(c.headers))).toEqual(c.expect);
    },
  );

  it.each(redaction.cases.map((c) => [c.name, c] as const))(
    "redaction: %s",
    (_name, c) => {
      expect(redactCredentials(c.text)).toBe(c.expect);
    },
  );
});
