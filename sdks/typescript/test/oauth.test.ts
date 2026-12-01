import { chmod, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AuthenticationError, Grad, GradUsageError } from "../src/index.js";

const isoAt = (ms: number): string => new Date(ms).toISOString().replace(/\.\d{3}Z$/, "Z");

describe("OAuth 2.1 profile resolution and auto-refresh", () => {
  let dir = "";
  let cfgPath = "";
  const savedEnv: Record<string, string | undefined> = {};

  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), "grad-ts-oauth-"));
    cfgPath = join(dir, "config.json");
    for (const key of ["GRADIATED_API_KEY", "GRAD_API_KEY", "GRADIATED_BASE_URL", "GRADIATED_PROFILE"]) {
      savedEnv[key] = process.env[key];
      delete process.env[key];
    }
  });

  afterEach(async () => {
    for (const [key, val] of Object.entries(savedEnv)) {
      if (val === undefined) delete process.env[key];
      else process.env[key] = val;
    }
    await rm(dir, { recursive: true, force: true });
  });

  const writeConfig = async (data: unknown): Promise<void> => {
    await writeFile(cfgPath, `${JSON.stringify(data, null, 2)}\n`, "utf8");
    await chmod(cfgPath, 0o600);
  };

  const oauthProfile = (overrides: Record<string, unknown> = {}): Record<string, unknown> => ({
    base_url: "https://api.test",
    access_token: "at_initial",
    refresh_token: "rt_initial",
    expires_at: "2099-01-01T00:00:00Z",
    token_endpoint: "https://auth.test/oauth/token",
    revocation_endpoint: "https://auth.test/oauth/revoke",
    oauth_client_id: "grad-cli",
    oauth_resource: "https://api.test",
    oauth_scope: "training offline_access",
    trainer_key: "preserve_me",
    ...overrides,
  });

  it("authenticates with OAuth-only profile and enforces precedence & base_url binding", async () => {
    await writeConfig({
      version: 1,
      profiles: { cloud: oauthProfile() },
    });

    const seenAuth: (string | null)[] = [];
    const okFetch: typeof fetch = async (_input, init) => {
      seenAuth.push(new Headers(init?.headers).get("authorization"));
      return new Response(JSON.stringify({ data: [] }), { status: 200, headers: { "content-type": "application/json" } });
    };

    const g1 = new Grad({ profile: "cloud", configPath: cfgPath, fetch: okFetch });
    await g1.models.list();
    expect(seenAuth.at(-1)).toBe("Bearer at_initial");

    // Bound to profile's base_url: never leaked to another host.
    const gOther = new Grad({ profile: "cloud", baseURL: "https://other.example", configPath: cfgPath, fetch: okFetch });
    await expect(gOther.models.list()).rejects.toThrow(/belongs to https:\/\/api\.test/);

    // GRAD_API_KEY env fallback beats OAuth profile token.
    process.env.GRAD_API_KEY = "grad_alt_env";
    const gAlt = new Grad({ profile: "cloud", configPath: cfgPath, fetch: okFetch });
    await gAlt.models.list();
    expect(seenAuth.at(-1)).toBe("Bearer grad_alt_env");
    expect((await gAlt.config()).apiKeySource).toBe("env");

    // GRADIATED_API_KEY beats GRAD_API_KEY and OAuth.
    process.env.GRADIATED_API_KEY = "grad_primary_env";
    const gPri = new Grad({ profile: "cloud", configPath: cfgPath, fetch: okFetch });
    await gPri.models.list();
    expect(seenAuth.at(-1)).toBe("Bearer grad_primary_env");

    // Explicit apiKey beats everything.
    const gArg = new Grad({ profile: "cloud", apiKey: "grad_explicit", configPath: cfgPath, fetch: okFetch });
    await gArg.models.list();
    expect(seenAuth.at(-1)).toBe("Bearer grad_explicit");
    expect((await gArg.config()).apiKeySource).toBe("option");
  });

  it("refreshes pre-expiry within 60s and persists rotated refresh_token atomically with 0600 permissions", async () => {
    const nowMs = Date.parse("2026-11-30T12:00:00Z");
    await writeConfig({
      version: 1,
      profiles: {
        default: oauthProfile({ expires_at: isoAt(nowMs + 30_000) }),
        other: { base_url: "https://other.test", api_key: "grad_keep_other" },
      },
    });

    let seenForm: URLSearchParams | undefined;
    let seenTokenAuth: string | null = null;
    let seenApiAuth: string | null = null;

    const client = new Grad({
      configPath: cfgPath,
      now: () => nowMs,
      fetch: async (input, init) => {
        const url = String(input);
        const headers = new Headers(init?.headers);
        if (url === "https://auth.test/oauth/token") {
          seenTokenAuth = headers.get("authorization");
          seenForm = new URLSearchParams(String(init?.body ?? ""));
          return new Response(
            JSON.stringify({
              access_token: "at_refreshed",
              refresh_token: "rt_rotated",
              expires_in: 3600,
              scope: "training offline_access read",
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        seenApiAuth = headers.get("authorization");
        return new Response(JSON.stringify({ data: [] }), { status: 200, headers: { "content-type": "application/json" } });
      },
    });

    expect(await client.models.list()).toEqual([]);
    expect(seenTokenAuth).toBeNull();
    expect(seenForm?.get("grant_type")).toBe("refresh_token");
    expect(seenForm?.get("refresh_token")).toBe("rt_initial");
    expect(seenForm?.get("client_id")).toBe("grad-cli");
    expect(seenForm?.get("resource")).toBe("https://api.test");
    expect(seenApiAuth).toBe("Bearer at_refreshed");

    if (process.platform !== "win32") {
      const mode = (await stat(cfgPath)).mode & 0o777;
      expect(mode).toBe(0o600);
    }
    const saved = JSON.parse(await readFile(cfgPath, "utf8")) as {
      version: number;
      profiles: Record<string, Record<string, unknown>>;
    };
    expect(saved.version).toBe(1);
    expect(saved.profiles.other?.api_key).toBe("grad_keep_other");
    expect(saved.profiles.default?.trainer_key).toBe("preserve_me");
    expect(saved.profiles.default?.access_token).toBe("at_refreshed");
    expect(saved.profiles.default?.refresh_token).toBe("rt_rotated");
    expect(saved.profiles.default?.expires_at).toBe(isoAt(nowMs + 3_600_000));
    expect(saved.profiles.default?.oauth_scope).toBe("training offline_access read");
  });

  it("retries once on 401 after refreshing and stops if the retry also returns 401", async () => {
    const nowMs = Date.parse("2026-11-30T12:00:00Z");
    await writeConfig({ profiles: { default: oauthProfile({ expires_at: isoAt(nowMs + 3_600_000) }) } });

    let apiCalls = 0;
    let refreshCalls = 0;
    const client = new Grad({
      configPath: cfgPath,
      now: () => nowMs,
      fetch: async (input, init) => {
        const url = String(input);
        const headers = new Headers(init?.headers);
        if (url === "https://auth.test/oauth/token") {
          refreshCalls += 1;
          return new Response(JSON.stringify({ access_token: "at_v2", expires_in: 3600 }), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        apiCalls += 1;
        if (headers.get("authorization") === "Bearer at_initial") {
          return new Response(JSON.stringify({ code: "unauthorized", detail: "expired" }), {
            status: 401,
            headers: { "content-type": "application/problem+json" },
          });
        }
        expect(headers.get("authorization")).toBe("Bearer at_v2");
        return new Response(JSON.stringify({ data: [] }), { status: 200, headers: { "content-type": "application/json" } });
      },
    });
    expect(await client.models.list()).toEqual([]);
    expect(apiCalls).toBe(2);
    expect(refreshCalls).toBe(1);

    // Second 401 after refresh does NOT trigger a second refresh.
    await writeConfig({ profiles: { default: oauthProfile({ expires_at: isoAt(nowMs + 3_600_000) }) } });
    let apiCalls2 = 0;
    let refreshCalls2 = 0;
    const client2 = new Grad({
      configPath: cfgPath,
      now: () => nowMs,
      fetch: async (input) => {
        if (String(input) === "https://auth.test/oauth/token") {
          refreshCalls2 += 1;
          return new Response(JSON.stringify({ access_token: "at_bad", expires_in: 3600 }), {
            status: 200,
            headers: { "content-type": "application/json" },
          });
        }
        apiCalls2 += 1;
        return new Response(JSON.stringify({ code: "unauthorized", detail: "revoked" }), {
          status: 401,
          headers: { "content-type": "application/problem+json" },
        });
      },
    });
    await expect(client2.models.list()).rejects.toBeInstanceOf(AuthenticationError);
    expect(apiCalls2).toBe(2);
    expect(refreshCalls2).toBe(1);
  });

  it("deduplicates concurrent refreshes with a single in-flight request", async () => {
    const nowMs = Date.parse("2026-11-30T12:00:00Z");
    await writeConfig({ profiles: { default: oauthProfile({ expires_at: isoAt(nowMs - 5_000) }) } });

    let refreshCount = 0;
    const client = new Grad({
      configPath: cfgPath,
      now: () => nowMs,
      fetch: async (input, init) => {
        const url = String(input);
        const headers = new Headers(init?.headers);
        if (url === "https://auth.test/oauth/token") {
          refreshCount += 1;
          await new Promise((r) => setTimeout(r, 25));
          return new Response(
            JSON.stringify({ access_token: "at_dedup", refresh_token: "rt_dedup", expires_in: 3600 }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        expect(headers.get("authorization")).toBe("Bearer at_dedup");
        return new Response(JSON.stringify({ data: [] }), { status: 200, headers: { "content-type": "application/json" } });
      },
    });

    const results = await Promise.all(Array.from({ length: 6 }, () => client.models.list()));
    expect(results).toHaveLength(6);
    expect(refreshCount).toBe(1);
  });

  it("maps refresh rejection (invalid_grant) to AuthenticationError", async () => {
    const nowMs = Date.parse("2026-11-30T12:00:00Z");
    await writeConfig({ profiles: { default: oauthProfile({ expires_at: isoAt(nowMs - 5_000) }) } });

    const client = new Grad({
      configPath: cfgPath,
      now: () => nowMs,
      fetch: async () =>
        new Response(JSON.stringify({ error: "invalid_grant", error_description: "token revoked" }), {
          status: 400,
          headers: { "content-type": "application/json" },
        }),
    });

    const err = await client.models.list().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(AuthenticationError);
    expect((err as AuthenticationError).code).toBe("invalid_grant");
    expect((err as AuthenticationError).message).toContain("grad login");

    // Sanity check GradUsageError on unknown profile remains intact.
    const bad = new Grad({ profile: "nope", configPath: cfgPath, fetch: async () => new Response() });
    await expect(bad.models.list()).rejects.toBeInstanceOf(GradUsageError);
  });

  it("serializes concurrent refreshes across independent clients via sibling lockfile and adopts disk tokens", async () => {
    const nowMs = Date.parse("2026-11-30T12:00:00Z");
    await writeConfig({
      profiles: {
        default: oauthProfile({
          access_token: "at_v1",
          refresh_token: "rt_v1",
          expires_at: isoAt(nowMs - 10_000),
        }),
      },
    });

    const usedRts = new Set<string>();
    let refreshCount = 0;
    let revoked = false;
    const strictFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url === "https://auth.test/oauth/token") {
        const form = new URLSearchParams(String(init?.body ?? ""));
        const rt = form.get("refresh_token") ?? "";
        if (usedRts.has(rt) || revoked) {
          revoked = true;
          return new Response(
            JSON.stringify({ error: "invalid_grant", error_description: "refresh token reuse detected" }),
            { status: 400, headers: { "content-type": "application/json" } },
          );
        }
        usedRts.add(rt);
        refreshCount += 1;
        await new Promise((r) => setTimeout(r, 80));
        return new Response(
          JSON.stringify({ access_token: "at_v2", refresh_token: "rt_v2", expires_in: 3600 }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      const auth = new Headers(init?.headers).get("authorization");
      if (revoked || auth !== "Bearer at_v2") {
        return new Response(JSON.stringify({ code: "unauthorized" }), { status: 401 });
      }
      return new Response(JSON.stringify({ data: [] }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    };

    const clientA = new Grad({ configPath: cfgPath, now: () => nowMs, fetch: strictFetch });
    const clientB = new Grad({ configPath: cfgPath, now: () => nowMs, fetch: strictFetch });
    const clientC = new Grad({ configPath: cfgPath, now: () => nowMs, fetch: strictFetch });

    const results = await Promise.all([clientA.models.list(), clientB.models.list(), clientC.models.list()]);
    expect(results).toHaveLength(3);
    expect(revoked).toBe(false);
    expect(refreshCount).toBe(1);

    // If a client holds stale rt_v1 in memory and disk already rotated to expired (at_v2, rt_v2),
    // it adopts rt_v2 from disk before POSTing so rt_v1 is never replayed.
    const clientStale = new Grad({ configPath: cfgPath, now: () => nowMs + 7_200_000, fetch: strictFetch });
    // Force clientStale to resolve config while config still has rt_v1, then simulate another process rotating to rt_v2.
    await writeConfig({
      profiles: {
        default: oauthProfile({
          access_token: "at_old",
          refresh_token: "rt_old",
          expires_at: isoAt(nowMs + 7_200_000 - 10_000),
        }),
      },
    });
    const observedRts: string[] = [];
    const clientAdopt = new Grad({
      configPath: cfgPath,
      now: () => nowMs + 7_200_000,
      fetch: async (input, init) => {
        if (String(input) === "https://auth.test/oauth/token") {
          const rt = new URLSearchParams(String(init?.body ?? "")).get("refresh_token") ?? "";
          observedRts.push(rt);
          return new Response(
            JSON.stringify({ access_token: "at_v3", refresh_token: "rt_v3", expires_in: 3600 }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        return new Response(JSON.stringify({ data: [] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      },
    });
    await clientAdopt.config();
    await writeConfig({
      profiles: {
        default: oauthProfile({
          access_token: "at_mid_expired",
          refresh_token: "rt_mid",
          expires_at: isoAt(nowMs + 7_200_000 - 5_000),
        }),
      },
    });
    await clientAdopt.models.list();
    expect(observedRts).toEqual(["rt_mid"]);
    void clientStale;
  });
});
