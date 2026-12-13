import {
  createHash,
  generateKeyPairSync,
  randomBytes,
  randomUUID,
  createPublicKey,
  sign as signWith,
  verify as verifyWith,
  type KeyObject,
} from "node:crypto";
import { createServer, type IncomingMessage, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import pg from "pg";

/**
 * Test double for Gradiated Cloud, the product side of every contract in
 * docs/CLOUD_MODE.md, as real servers so grad's Cloud adapters run unmodified:
 *
 * - key and member lookup functions in a throwaway Postgres database
 *   (`authDatabaseUrl`), filled with `addKey` and `addMember`;
 * - the product API's JWKS (ES256) and its tokens: `grada_` access tokens
 *   for users and services (docs/AUTH_TOKENS.md §4) and today's bare
 *   service JWTs (`aud` training) for grad's internal listener;
 * - billing on the internal listener: the price list (ETag), the balance
 *   check and usage-event ingest (deduplicated by event_id, amounts checked);
 * - the inference gateway's chat completions (eval lane headers recorded,
 *   proxied to an OpenAI-compatible upstream) and eval-only Versions;
 * - `training/traces:pull` for the `gradiated` source;
 * - the token endpoint (`/api/auth/oauth2/token`) for `service:grad`:
 *   client credentials and RFC 8693 token exchange, the client
 *   authenticated by its service-account token (`serviceAccountToken`).
 *
 * `/_control/*` routes drive it from any language (keys, tokens, balances,
 * gateway records).
 */

export interface FakeKey {
  workspace_id: string;
  role?: "admin" | "member";
  status?: "active" | "suspended";
  scopes?: string[] | null;
  organization_slug?: string;
  expires_at?: Date | null;
}

export interface FakeMember {
  workspace_id: string;
  user_id?: string;
  organization_id?: string;
  organization_slug?: string;
  workspace_name?: string | null;
  role?: string;
  status?: "active" | "suspended";
}

export interface FakeDeployedModel {
  id: string;
  name: string;
  production_version_id: string | null;
  versions: Array<
    Record<string, unknown> & { id: string; name: string; artifact: string }
  >;
}

export interface FakeUsageEvent {
  event_id: string;
  workspace_id: string;
  product: string;
  sku: string;
  quantity: number;
  amount_nano_usd: number;
  price_version: string;
  occurred_at: string;
  subject_id: string;
  tags: Record<string, string>;
}

export interface GatewayCall {
  model: string;
  workspace: string | null;
  source: string | null;
  eval_id: string | null;
}

export interface LoggedRequest {
  method: string;
  path: string;
  body: Record<string, unknown>;
}

export interface FakeCloudApi {
  url: string;
  /** The bearer grad sends to the internal listener (CLOUD_SERVICE_TOKEN). */
  serviceToken: string;
  /** GRAD_CLOUD_JWKS_URL / GRAD_CLOUD_JWT_ISSUER. */
  jwksUrl: string;
  issuer: string;
  /** GRAD_CLOUD_BILLING_URL / GRAD_CLOUD_PRICES_URL. */
  billingUrl: string;
  pricesUrl: string;
  /** GRAD_CLOUD_GATEWAY_URL / GRAD_CLOUD_GATEWAY_TOKEN. */
  gatewayUrl: string;
  gatewayToken: string;
  /** GRAD_CLOUD_AUTH_DATABASE_URL (null without `databaseUrl`). */
  authDatabaseUrl: string | null;
  /** Adds (or replaces) an API key in the test database. */
  addKey(token: string, key: FakeKey): Promise<void>;
  /** Removes it from the test database (revoked, member removed, org suspended...). */
  removeKey(token: string): Promise<void>;
  /** Adds (or replaces) a membership in the test database; returns the user id. */
  addMember(member: FakeMember): Promise<string>;
  /** Removes the user from the workspace. */
  removeMember(userId: string, workspaceId: string): Promise<void>;
  /**
   * Signs a bare JWT (ES256) with the current signing key: legacy claims
   * (`aud` training, 5 minutes) under `claims`; `header` overrides the JOSE
   * header (`alg`, `typ`, `kid`).
   */
  signJwt(
    claims: Record<string, unknown>,
    kid?: string,
    header?: Record<string, unknown>,
  ): string;
  /** `grada_` + an access token (`typ: at+jwt`, the training audience, 10 minutes) with `claims` on top. */
  accessToken(
    claims: Record<string, unknown>,
    header?: Record<string, unknown>,
  ): string;
  /** A new member of `workspace` with `role` and their access token for grad. */
  consoleToken(
    workspace: string,
    role?: "admin" | "member",
    extra?: Record<string, unknown>,
  ): Promise<string>;
  /** A client-credentials access token of `service` (no user, no workspace). */
  serviceAccessToken(
    scopes: string[],
    extra?: Record<string, unknown>,
    service?: string,
  ): string;
  /** Today's bare service JWT for grad's internal listener. */
  serviceJwt(workspace: string, scopes: string[]): string;
  /** GRAD_CLOUD_TOKEN_URL. */
  tokenUrl: string;
  /** The projected service-account token the token endpoint accepts for service:grad. */
  serviceAccountToken: string;
  /** Token requests in order, client_assertion included. */
  tokenRequests: Array<Record<string, string>>;
  /** Which credential each internal channel request carried. */
  channelCredentials: Array<{ path: string; kind: "static" | "token" }>;
  /** The next channel request with a service access token gets 401 (calls stack). */
  refuseNextChannelToken(): void;
  /** The product's internal deploy routes: user id → role (default admin). */
  deployRoles: Map<string, "admin" | "member">;
  /** workspace → model name → the served model and its versions. */
  deployedModels: Map<string, Map<string, FakeDeployedModel>>;
  /** The claims of each delegated token the deploy routes accepted, in order. */
  deployCalls: Array<{
    method: string;
    path: string;
    claims: Record<string, unknown>;
  }>;
  /** The next publish's qualification outcome (default passed). */
  setQualification(outcome: "passed" | "pending" | "rejected"): void;
  /** Adds a signing key (the JWKS keeps the previous one); returns its kid. */
  rotateSigningKey(): string;
  /** workspace → remaining balance in nano-USD; missing: unlimited. */
  balances: Map<string, number>;
  /** Workspaces billing answers `suspended` for. */
  suspended: Set<string>;
  /** Accepted usage events, deduplicated by event_id. */
  usageEvents: FakeUsageEvent[];
  /** Publishes a new price list version (old ones stay valid for ingest). */
  setPrices(version: string, skus: Record<string, number>): void;
  gatewayCalls: GatewayCall[];
  /** Eval-only Versions published for grad (`training/eval-versions`). */
  evalVersions: Array<{
    workspace_id: string;
    artifact_id: string;
    model: string;
  }>;
  /** workspace → gateway trace and score rows (training/traces:pull). */
  gatewayRecords: Map<string, Record<string, unknown>[]>;
  requests: LoggedRequest[];
  /** The next `count` requests to `path` (or any internal path) return HTTP `status`. */
  failNext(count: number, status?: number, path?: string): void;
  /** The next `count` requests to `path` are processed, then answered 503 (a lost ack). */
  dropAckNext(count: number, path: string): void;
  /** Ends every injected fault (failNext, dropAckNext, respondOnce, latency). */
  clearFaults(): void;
  /** Delay every internal response by `ms`. */
  setLatency(ms: number): void;
  /** Override the JSON body returned for the next request to `path`. */
  respondOnce(path: string, status: number, body: unknown): void;
  callsTo(path: string): LoggedRequest[];
  close(): Promise<void>;
}

export interface FakeCloudOptions {
  serviceToken?: string;
  /** Test Postgres URL with CREATEDB for the isolated product database. */
  databaseUrl?: string;
  /** Where gateway chat completions are forwarded (fake-openai); unset: echo. */
  gatewayUpstream?: string;
  /** The first price list: SKU → nano-USD per million tokens. */
  prices?: Record<string, number>;
  /** The clock tokens are issued on (default: the system clock). */
  clock?: { now(): Date };
}

export const FAKE_ORG_ID = "00000000-0000-4000-8000-00000000000a";
const ORG_ID = FAKE_ORG_ID;
export const FAKE_ORG_SLUG = "acme";

const readJson = async (
  req: IncomingMessage,
): Promise<Record<string, unknown>> => {
  const chunks: Buffer[] = [];
  for await (const chunk of req) chunks.push(chunk as Buffer);
  const text = Buffer.concat(chunks).toString("utf8");
  if (
    req.headers["content-type"]?.startsWith("application/x-www-form-urlencoded")
  ) {
    return Object.fromEntries(new URLSearchParams(text));
  }

  return text ? (JSON.parse(text) as Record<string, unknown>) : {};
};

const b64url = (value: unknown): string =>
  Buffer.from(JSON.stringify(value)).toString("base64url");

/** Billing's rounding: round_half_up(quantity × price / 10^6). */
const amountOf = (quantity: number, nanoPerMtok: number): number =>
  Number((BigInt(quantity) * BigInt(nanoPerMtok) + 500_000n) / 1_000_000n);

// The client qualifies both functions with public. Give each fixture its own
// database so concurrent suites never share functions or modify public in Grad.
const createAuthDatabase = async (databaseUrl: string) => {
  const name = `fake_product_${randomBytes(8).toString("hex")}`;
  const url = new URL(databaseUrl);
  url.pathname = "/" + name;
  url.searchParams.delete("database");
  // Exercise explicit schema qualification even if public is off the path.
  url.searchParams.set("options", "-c search_path=pg_catalog");
  const admin = new pg.Pool({ connectionString: databaseUrl, max: 1 });
  const pool = new pg.Pool({ connectionString: url.toString(), max: 2 });
  const drop = async () => {
    try {
      await pool.end();
      await admin.query(`DROP DATABASE "${name}"`);
    } finally {
      await admin.end();
    }
  };

  try {
    await admin.query(`CREATE DATABASE "${name}" TEMPLATE template0`);
  } catch (error) {
    await admin.end();
    throw error;
  }

  try {
    await pool.query(`
      CREATE TABLE public.api_keys (
        digest bytea PRIMARY KEY, id uuid NOT NULL, org_id uuid NOT NULL,
        org_slug text NOT NULL, workspace_id uuid NOT NULL, user_id uuid NOT NULL,
        role text NOT NULL, status text NOT NULL, scopes text[], expires_at timestamptz);
      CREATE TABLE public.members (
        user_id uuid NOT NULL, workspace_id uuid NOT NULL, organization_id uuid NOT NULL,
        organization_slug text NOT NULL, workspace_name text, role text NOT NULL,
        status text NOT NULL, PRIMARY KEY (user_id, workspace_id));
      CREATE FUNCTION public.grad_lookup_member_v1(uuid, uuid)
      RETURNS SETOF public.members LANGUAGE sql STABLE STRICT AS $$
        SELECT * FROM public.members WHERE user_id = $1 AND workspace_id = $2
      $$;
      CREATE FUNCTION public.grad_lookup_key_v1(bytea)
      RETURNS TABLE(api_key_id uuid, workspace_id uuid, org_id uuid, org_slug text,
                    user_id uuid, actor text, role text, status text, scopes text[], expires_at timestamptz)
      LANGUAGE sql STABLE STRICT AS $$
        SELECT k.id, k.workspace_id, k.org_id, k.org_slug, k.user_id,
               'key:' || k.id, k.role, k.status, k.scopes, k.expires_at
          FROM public.api_keys AS k WHERE k.digest = $1
      $$;
    `);
  } catch (error) {
    await drop();
    throw error;
  }

  return {
    url: url.toString(),
    add: async (token: string, key: FakeKey) => {
      await pool.query(
        `INSERT INTO public.api_keys VALUES ($1, $2, $3, $4, $5, $6, $7, $10, $8, $9)
         ON CONFLICT (digest) DO UPDATE SET workspace_id = EXCLUDED.workspace_id,
           role = EXCLUDED.role, status = EXCLUDED.status, scopes = EXCLUDED.scopes,
           expires_at = EXCLUDED.expires_at`,
        [
          createHash("sha256").update(token).digest(),
          randomUUID(),
          ORG_ID,
          key.organization_slug ?? FAKE_ORG_SLUG,
          key.workspace_id,
          randomUUID(),
          key.role ?? "admin",
          key.scopes ?? null,
          key.expires_at ?? null,
          key.status ?? "active",
        ],
      );
    },
    addMember: async (member: FakeMember): Promise<string> => {
      const userId = member.user_id ?? randomUUID();
      await pool.query(
        `INSERT INTO public.members VALUES ($1, $2, $3, $4, $5, $6, $7)
         ON CONFLICT (user_id, workspace_id) DO UPDATE SET
           organization_id = EXCLUDED.organization_id, role = EXCLUDED.role,
           status = EXCLUDED.status, workspace_name = EXCLUDED.workspace_name`,
        [
          userId,
          member.workspace_id,
          member.organization_id ?? ORG_ID,
          member.organization_slug ?? FAKE_ORG_SLUG,
          member.workspace_name ?? null,
          member.role ?? "admin",
          member.status ?? "active",
        ],
      );

      return userId;
    },
    removeMember: async (userId: string, workspaceId: string) => {
      await pool.query(
        `DELETE FROM public.members WHERE user_id = $1 AND workspace_id = $2`,
        [userId, workspaceId],
      );
    },
    remove: async (token: string) => {
      await pool.query(`DELETE FROM public.api_keys WHERE digest = $1`, [
        createHash("sha256").update(token).digest(),
      ]);
    },
    drop,
  };
};

export const startFakeCloudApi = async (
  options: FakeCloudOptions = {},
): Promise<FakeCloudApi> => {
  const serviceToken = options.serviceToken ?? "svc_test_token";
  const gatewayToken = "gw_test_token";
  const auth = options.databaseUrl
    ? await createAuthDatabase(options.databaseUrl)
    : null;

  const signingKeys: Array<{ kid: string; key: KeyObject; jwk: object }> = [];
  const rotateSigningKey = (): string => {
    const { privateKey, publicKey } = generateKeyPairSync("ec", {
      namedCurve: "P-256",
    });
    const kid = `k${signingKeys.length + 1}-${randomBytes(3).toString("hex")}`;
    signingKeys.push({
      kid,
      key: privateKey,
      jwk: {
        ...publicKey.export({ format: "jwk" }),
        kid,
        alg: "ES256",
        use: "sig",
      },
    });
    // The JWKS holds the current and the previous key.
    if (signingKeys.length > 2) signingKeys.shift();

    return kid;
  };
  rotateSigningKey();

  const priceVersions = new Map<string, Record<string, number>>();
  let currentPrices = "pv_1";
  priceVersions.set(currentPrices, { ...(options.prices ?? {}) });

  const balances = new Map<string, number>();
  const suspended = new Set<string>();
  const usageEvents: FakeUsageEvent[] = [];
  const gatewayCalls: GatewayCall[] = [];
  const evalVersions: FakeCloudApi["evalVersions"] = [];
  const requests: LoggedRequest[] = [];
  const gatewayRecords = new Map<string, Record<string, unknown>[]>();
  const failures: Array<{ remaining: number; status: number; path?: string }> =
    [];
  const canned = new Map<string, Array<{ status: number; body: unknown }>>();
  const droppedAcks = new Map<string, number>();
  let latencyMs = 0;
  let url = "";

  const nowSeconds = () =>
    Math.floor((options.clock?.now().getTime() ?? Date.now()) / 1000);

  const sign = (
    header: Record<string, unknown>,
    claims: Record<string, unknown>,
  ): string => {
    const key =
      signingKeys.find((k) => k.kid === header.kid) ??
      (signingKeys.at(-1) as (typeof signingKeys)[number]);
    // An unknown `kid` is signed with the current key but keeps its name.
    const head = b64url({ alg: "ES256", kid: key.kid, ...header });
    const body = b64url(claims);
    const signature = signWith("sha256", Buffer.from(`${head}.${body}`), {
      key: key.key,
      dsaEncoding: "ieee-p1363",
    });

    return `${head}.${body}.${signature.toString("base64url")}`;
  };

  const signJwt: FakeCloudApi["signJwt"] = (claims, kid, header = {}) => {
    const now = nowSeconds();

    return sign(
      { typ: "JWT", ...(kid ? { kid } : {}), ...header },
      {
        iss: url,
        aud: "training",
        iat: now,
        exp: now + 300,
        jti: randomUUID(),
        ...claims,
      },
    );
  };
  const accessToken: FakeCloudApi["accessToken"] = (claims, header = {}) => {
    const now = nowSeconds();

    return `grada_${sign(
      { typ: "at+jwt", ...header },
      {
        iss: url,
        aud: url,
        client_id: "grad-cli",
        azp: "grad-cli",
        scope: "training offline_access",
        iat: now,
        exp: now + 600,
        jti: randomUUID(),
        ...claims,
      },
    )}`;
  };
  const consoleToken: FakeCloudApi["consoleToken"] = async (
    workspace,
    role = "admin",
    extra = {},
  ) => {
    if (!auth)
      throw new Error("startFakeCloudApi needs databaseUrl for members");
    const userId = await auth.addMember({ workspace_id: workspace, role });

    // As the product's console signer (gradiated #208,
    // routes/training-tokens.ts): client_id and azp gradiated-console, scope
    // training only, ten minutes.
    return accessToken({
      sub: userId,
      ws: workspace,
      org: ORG_ID,
      client_id: "gradiated-console",
      azp: "gradiated-console",
      scope: "training",
      ...extra,
    });
  };
  const serviceAccessToken: FakeCloudApi["serviceAccessToken"] = (
    scopes,
    extra = {},
    service = "service:inference",
  ) =>
    accessToken({
      sub: service,
      client_id: service,
      azp: service,
      scope: scopes.join(" "),
      ...extra,
    });
  const serviceJwt = (workspace: string, scopes: string[]) =>
    signJwt({ sub: "service:inference", ws: workspace, org: ORG_ID, scopes });

  /** The claims of one of our access tokens (without grada_), or null. */
  const verifiedAccess = (token: string): Record<string, unknown> | null => {
    const [head, body, signature] = token.split(".");
    if (!head || !body || !signature) return null;
    const header = JSON.parse(
      Buffer.from(head, "base64url").toString(),
    ) as Record<string, unknown>;
    const key = signingKeys.find((k) => k.kid === header.kid);
    if (!key || header.alg !== "ES256" || header.typ !== "at+jwt") return null;
    const ok = verifyWith(
      "sha256",
      Buffer.from(`${head}.${body}`),
      {
        key: createPublicKey(key.key),
        dsaEncoding: "ieee-p1363",
      },
      Buffer.from(signature, "base64url"),
    );
    if (!ok) return null;
    const claims = JSON.parse(
      Buffer.from(body, "base64url").toString(),
    ) as Record<string, unknown>;

    return claims.iss === url && Number(claims.exp) > nowSeconds()
      ? claims
      : null;
  };

  const tokenRequests: Array<Record<string, string>> = [];
  const SA_TOKEN = "k8s-projected-sa-token-for-grad-server";
  // service:grad's client-credentials scopes, one per request, on the
  // internal resource only. models:* come only by token exchange; there is no
  // inference resource and no traces:pull yet.
  const SERVICE_SCOPES: Record<string, string[]> = {
    internal: [
      "billing:check",
      "billing:usage",
      "billing:prices",
      "integrations:resolve",
    ],
  };
  // Only first-party clients' user tokens are exchanged.
  const FIRST_PARTY = ["grad-cli", "gradiated-console"];
  const DELEGATED_SCOPES = ["models:deploy", "models:read"];

  const deployRoles = new Map<string, "admin" | "member">();
  const deployedModels = new Map<string, Map<string, FakeDeployedModel>>();
  const deployCalls: FakeCloudApi["deployCalls"] = [];
  let qualification: "passed" | "pending" | "rejected" = "passed";
  const DEPLOY_ROUTE =
    /^\/api\/internal\/v1\/training\/workspaces\/([^/]+)\/(member|tasks\/([^/]+)(?:\/(versions|production)(?:\/([^/]+))?)?)$/;

  /** The product's internal deploy routes: delegated tokens from service:grad only (docs/AUTH_TOKENS.md step 2). */
  const deployRoute = (
    method: string,
    path: string,
    authorization: string | undefined,
    body: Record<string, unknown>,
  ): [number, unknown] | null => {
    const match = DEPLOY_ROUTE.exec(path);
    if (!match) return null;
    const problem = (status: number, code: string): [number, unknown] => [
      status,
      {
        type: `https://gradiated.com/problems/${code}`,
        title: code,
        status,
        detail: `fake: ${code}`,
        code,
      },
    ];
    const bearer = /^Bearer (grada_\S+)$/.exec(authorization ?? "")?.[1];
    const claims = bearer ? verifiedAccess(bearer.slice(6)) : null;
    if (!claims || claims.aud !== `${url}/internal`) {
      return problem(401, "unauthenticated");
    }
    const act = claims.act as { sub?: unknown; act?: unknown } | undefined;
    if (!act || act.sub !== "service:grad" || act.act !== undefined) {
      return problem(403, "forbidden");
    }
    const ws = decodeURIComponent(match[1] ?? "");
    if (claims.ws !== ws) return problem(404, "not_found");
    const scopes = String(claims.scope ?? "").split(" ");
    const write = method !== "GET";
    if (!scopes.includes(write ? "models:deploy" : "models:read")) {
      return problem(403, "insufficient_scope");
    }
    deployCalls.push({ method, path, claims });
    const role = deployRoles.get(String(claims.sub)) ?? "admin";
    if (match[2] === "member") {
      return [
        200,
        {
          user_id: claims.sub,
          role,
          workspace_id: ws,
          workspace_name: "Fake workspace",
          organization_id: ORG_ID,
          organization_name: "Acme",
          organization_slug: FAKE_ORG_SLUG,
        },
      ];
    }
    if (write && role !== "admin") return problem(403, "forbidden");
    const models =
      deployedModels.get(ws) ?? new Map<string, FakeDeployedModel>();
    deployedModels.set(ws, models);
    const name = decodeURIComponent(match[3] ?? "");
    const model = models.get(name);
    const kind = match[4];
    const once = canned.get(path)?.shift();
    if (once) return [once.status, once.body];

    if (method === "GET" && !kind) {
      if (!model) return problem(404, "not_found");
      const { versions: _versions, ...task } = model;
      return [200, task];
    }
    if (method === "GET" && kind === "versions" && match[5]) {
      const ref = decodeURIComponent(match[5]);
      const version = model?.versions.find(
        (v) => v.id === ref || v.name === ref,
      );
      return version ? [200, version] : problem(404, "not_found");
    }
    if (method === "POST" && kind === "versions" && !match[5]) {
      const artifact = String(body.artifact ?? "");
      if (!/^[^@]+@[^@]+$/.test(artifact))
        return problem(422, "validation_error");
      const served = model ?? {
        id: randomUUID(),
        name,
        production_version_id: null,
        versions: [],
      };
      models.set(name, served);
      const existing = served.versions.find((v) => v.artifact === artifact);
      if (existing) return [200, existing];
      const version = {
        id: randomUUID(),
        name:
          typeof body.name === "string"
            ? body.name
            : (artifact.split("@")[1] as string),
        task: name,
        artifact,
        status: qualification === "passed" ? "available" : "pending",
        is_production: false,
        adapter: { format: "lora", source: { artifact_id: artifact } },
        qualification: { outcome: qualification },
      };
      served.versions.push(version);
      return [201, version];
    }
    if (method === "PUT" && kind === "production" && !match[5]) {
      if (!model) return problem(404, "not_found");
      const ref = String(body.version_id ?? "");
      const version = model.versions.find(
        (v) => v.id === ref || v.name === ref,
      );
      if (!version) return problem(404, "not_found");
      model.production_version_id = version.id;
      const { versions: _versions, ...task } = model;
      return [200, task];
    }
    return problem(405, "method_not_allowed");
  };

  /** The scope each internal channel's service token must carry (docs/AUTH_TOKENS.md step 4). */
  const CHANNEL_SCOPES: Record<string, string> = {
    "/api/internal/v1/billing/prices": "billing:prices",
    "/api/internal/v1/billing/check": "billing:check",
    "/api/internal/v1/billing/usage-events": "billing:usage",
  };
  const scopeFor = (path: string): string | undefined =>
    CHANNEL_SCOPES[path] ??
    (/^\/api\/internal\/v1\/training\/workspaces\/[^/]+\/integrations(\/|$)/.test(
      path,
    )
      ? "integrations:resolve"
      : undefined);
  const channelCredentials: FakeCloudApi["channelCredentials"] = [];
  let refuseTokens = 0;

  /** The static token, or service:grad's access token with the channel's scope (beside it, as the product does). */
  const channelCredential = (
    path: string,
    authorization: string | undefined,
  ): "static" | "token" | null => {
    if (authorization === `Bearer ${serviceToken}`) return "static";
    if (refuseTokens > 0 && authorization?.startsWith("Bearer grada_")) {
      refuseTokens -= 1;
      return null;
    }
    const bearer = /^Bearer grada_(\S+)$/.exec(authorization ?? "")?.[1];
    const claims = bearer ? verifiedAccess(bearer) : null;
    const scope = scopeFor(path);
    if (
      !claims ||
      !scope ||
      claims.aud !== `${url}/internal` ||
      claims.sub !== "service:grad" ||
      claims.act !== undefined ||
      !String(claims.scope ?? "")
        .split(" ")
        .includes(scope)
    ) {
      return null;
    }
    return "token";
  };

  /** The product's token endpoint, for service:grad only. */
  const tokenEndpoint = (form: Record<string, string>): [number, unknown] => {
    tokenRequests.push(form);
    const oauthError = (error: string, status = 400): [number, unknown] => [
      status,
      { error, error_description: `fake: ${error}` },
    ];
    if (
      form.client_id !== "service:grad" ||
      form.client_assertion_type !==
        "urn:gradiated:params:oauth:client-assertion-type:kubernetes-service-account" ||
      form.client_assertion !== SA_TOKEN
    ) {
      return oauthError("invalid_client", 401);
    }
    const audience = form.resource === `${url}/internal` ? "internal" : null;
    if (!audience) return oauthError("invalid_target");
    const scopes = (form.scope ?? "").split(" ").filter(Boolean);
    const now = nowSeconds();

    if (form.grant_type === "client_credentials") {
      if (
        scopes.length !== 1 ||
        !scopes.every((s) => SERVICE_SCOPES[audience]?.includes(s))
      ) {
        return oauthError("invalid_scope");
      }
      return [
        200,
        {
          access_token: serviceAccessToken(
            scopes,
            {
              aud: form.resource,
            },
            "service:grad",
          ),
          token_type: "Bearer",
          expires_in: 600,
          scope: scopes.join(" "),
        },
      ];
    }
    if (form.grant_type === "urn:ietf:params:oauth:grant-type:token-exchange") {
      if (
        form.subject_token_type !==
        "urn:ietf:params:oauth:token-type:access_token"
      ) {
        return oauthError("invalid_request");
      }
      const subject = verifiedAccess(form.subject_token ?? "");
      if (
        !subject ||
        subject.aud !== url ||
        typeof subject.ws !== "string" ||
        subject.act !== undefined ||
        !FIRST_PARTY.includes(String(subject.client_id))
      ) {
        return oauthError("invalid_grant");
      }
      if (
        audience !== "internal" ||
        scopes.length === 0 ||
        !scopes.every((s) => DELEGATED_SCOPES.includes(s))
      ) {
        return oauthError("invalid_scope");
      }
      const exp = Math.min(Number(subject.exp), now + 300);
      return [
        200,
        {
          access_token: accessToken({
            sub: subject.sub,
            org: subject.org,
            ws: subject.ws,
            act: { sub: "service:grad" },
            client_id: "service:grad",
            azp: "service:grad",
            aud: form.resource,
            scope: scopes.join(" "),
            iat: now,
            exp,
          }),
          token_type: "Bearer",
          expires_in: exp - now,
          issued_token_type: "urn:ietf:params:oauth:token-type:access_token",
          scope: scopes.join(" "),
        },
      ];
    }
    return oauthError("unsupported_grant_type");
  };

  const ingest = (body: Record<string, unknown>): [number, unknown] => {
    const events = (
      Array.isArray(body.events) ? body.events : []
    ) as FakeUsageEvent[];
    if (events.length === 0 || events.length > 500) {
      return [422, { code: "invalid_batch", detail: "1-500 events" }];
    }
    let duplicates = 0;
    for (const event of events) {
      const price = priceVersions.get(event.price_version)?.[event.sku];
      if (
        price === undefined ||
        amountOf(event.quantity, price) !== event.amount_nano_usd
      ) {
        return [422, { code: "price_mismatch", event_id: event.event_id }];
      }
      const seen = usageEvents.find((e) => e.event_id === event.event_id);
      if (seen && JSON.stringify(seen) !== JSON.stringify(event)) {
        return [409, { code: "event_conflict", event_id: event.event_id }];
      }
    }
    for (const event of events) {
      if (usageEvents.some((e) => e.event_id === event.event_id)) {
        duplicates += 1;
        continue;
      }
      usageEvents.push(event);
      const balance = balances.get(event.workspace_id);
      if (balance !== undefined) {
        balances.set(event.workspace_id, balance - event.amount_nano_usd);
      }
    }

    return [200, { accepted: events.length - duplicates, duplicates }];
  };

  const internal = (
    path: string,
    body: Record<string, unknown>,
  ): [number, unknown] => {
    const ws = String(body.workspace_id ?? "");
    switch (path) {
      case "/api/internal/v1/billing/check": {
        if (suspended.has(ws))
          return [200, { allowed: false, reason: "suspended" }];
        const balance = balances.get(ws);
        const estimate = Number(body.estimated_amount_nano_usd ?? 0);
        if (ws === "ws_unknown") return [404, { detail: "unknown workspace" }];
        const allowed =
          balance === undefined ||
          (estimate > 0 ? balance >= estimate : balance > 0);
        return [
          200,
          allowed
            ? { allowed: true }
            : { allowed: false, reason: "insufficient_balance" },
        ];
      }
      case "/api/internal/v1/billing/usage-events":
        return ingest(body);
      case "/api/internal/v1/training/eval-versions": {
        const artifactId = String(body.artifact_id ?? "");
        const [name, version] = artifactId.split("@");
        if (!name || !version) return [422, { detail: "not name@version" }];
        const model = `${FAKE_ORG_SLUG}/${name}/${version}`;
        evalVersions.push({ workspace_id: ws, artifact_id: artifactId, model });
        return [200, { model, eval_only: true }];
      }
      case "/api/internal/v1/training/traces:pull": {
        // The cursor is opaque to grad: here, the ingestion offset already read.
        const rows = gatewayRecords.get(ws) ?? [];
        const filter = (body.filter ?? {}) as { models?: string[] };
        const offset =
          body.cursor === null || body.cursor === undefined
            ? 0
            : Number(body.cursor);
        const limit = Math.max(1, Math.min(500, Number(body.limit ?? 500)));
        const page = rows.slice(offset, offset + limit).filter((r) => {
          const model = (r.metadata as { model?: string } | undefined)?.model;
          return (
            r.type !== "trace" ||
            !filter.models ||
            filter.models.includes(String(model))
          );
        });
        const next = Math.min(rows.length, offset + limit);
        return [
          200,
          { records: page, cursor: String(next), has_more: next < rows.length },
        ];
      }
      default:
        return [404, { detail: `unknown internal route ${path}` }];
    }
  };

  const control = async (
    path: string,
    body: Record<string, unknown>,
  ): Promise<[number, unknown]> => {
    const ws = String(body.workspace_id ?? "");
    switch (path) {
      case "/_control/gateway-records": {
        const list = gatewayRecords.get(ws) ?? [];
        list.push(...((body.records ?? []) as Record<string, unknown>[]));
        gatewayRecords.set(ws, list);
        return [200, { records: list.length }];
      }
      case "/_control/keys":
        if (!auth) return [501, { detail: "no auth database" }];
        if (body.remove === true) await auth.remove(String(body.token));
        else await auth.add(String(body.token), body as unknown as FakeKey);
        return [200, {}];
      case "/_control/console-token":
        return [
          200,
          {
            token: await consoleToken(
              ws,
              body.role === "member" ? "member" : "admin",
            ),
          },
        ];
      case "/_control/service-access-token":
        return [
          200,
          {
            token: serviceAccessToken(
              (body.scopes ?? []) as string[],
              {},
              typeof body.service === "string" ? body.service : undefined,
            ),
          },
        ];
      case "/_control/service-token":
        return [
          200,
          { token: serviceJwt(ws, (body.scopes ?? []) as string[]) },
        ];
      case "/_control/balance":
        if (body.nano_usd === null) balances.delete(ws);
        else balances.set(ws, Number(body.nano_usd));
        return [200, {}];
      case "/_control/usage-events":
        return [200, { events: usageEvents }];
      default:
        return [404, { detail: `unknown control route ${path}` }];
    }
  };

  const gateway = async (
    req: IncomingMessage,
    body: Record<string, unknown>,
  ): Promise<[number, unknown]> => {
    if (req.headers.authorization !== `Bearer ${gatewayToken}`) {
      return [401, { error: { message: "invalid gateway credential" } }];
    }
    const header = (name: string) => {
      const value = req.headers[name];
      return typeof value === "string" ? value : null;
    };
    gatewayCalls.push({
      model: String(body.model ?? ""),
      workspace: header("x-gradiated-workspace"),
      source: header("x-gradiated-source"),
      eval_id: header("x-gradiated-eval-id"),
    });
    if (!header("x-gradiated-workspace")) {
      return [400, { error: { message: "X-Gradiated-Workspace is required" } }];
    }
    if (!options.gatewayUpstream) {
      return [
        200,
        {
          choices: [{ message: { role: "assistant", content: "ok" } }],
          usage: { prompt_tokens: 1, completion_tokens: 1 },
        },
      ];
    }
    const upstream = await fetch(
      `${options.gatewayUpstream}/chat/completions`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Grad-Workspace": header("x-gradiated-workspace") ?? "",
        },
        body: JSON.stringify(body),
      },
    );

    return [upstream.status, (await upstream.json()) as unknown];
  };

  const server: Server = createServer((req, res) => {
    void (async () => {
      const [path = "/"] = (req.url ?? "/").split("?");
      const method = req.method ?? "GET";
      const body: Record<string, unknown> = await readJson(req).catch(
        () => ({}),
      );
      requests.push({ method, path, body });

      const send = (status: number, payload: unknown, headers = {}) => {
        const write = () => {
          res.writeHead(status, {
            "Content-Type": "application/json",
            ...headers,
          });
          res.end(status === 304 ? undefined : JSON.stringify(payload));
        };
        if (latencyMs > 0 && path.startsWith("/api/"))
          setTimeout(write, latencyMs);
        else write();
      };

      const failure = failures.find(
        (f) => f.remaining > 0 && (!f.path || f.path === path),
      );

      try {
        // The JWKS is public; failNext with its path takes it down.
        if (path === "/api/auth/jwks") {
          if (failure?.path === path) {
            failure.remaining -= 1;
            return send(failure.status, { detail: "injected failure" });
          }
          return send(200, { keys: signingKeys.map((k) => k.jwk) });
        }
        if (path === "/api/auth/oauth2/token" && method === "POST") {
          if (failure?.path === path) {
            failure.remaining -= 1;
            return send(failure.status, { error: "server_error" });
          }
          const [status, payload] = tokenEndpoint(
            body as Record<string, string>,
          );
          return send(status, payload);
        }
        const deploy = deployRoute(
          method,
          path,
          req.headers.authorization,
          body,
        );
        if (deploy) {
          if (failure?.path === path) {
            failure.remaining -= 1;
            return send(
              failure.status,
              { detail: "injected failure" },
              failure.status === 503 ? { "Retry-After": "7" } : {},
            );
          }
          return send(deploy[0], deploy[1]);
        }
        if (path.startsWith("/_control/")) {
          const [status, payload] = await control(path, body);
          return send(status, payload);
        }
        if (path === "/gateway/v1/chat/completions") {
          const [status, payload] = await gateway(req, body);
          return send(status, payload);
        }
        const credential = channelCredential(path, req.headers.authorization);
        if (!credential) {
          return send(401, { detail: "invalid service token" });
        }
        channelCredentials.push({ path, kind: credential });
        if (failure) {
          failure.remaining -= 1;
          return send(failure.status, { detail: "injected failure" });
        }
        const once = canned.get(path)?.shift();
        if (once) return send(once.status, once.body);

        if (path === "/api/internal/v1/billing/prices" && method === "GET") {
          const etag = `"${currentPrices}"`;
          if (req.headers["if-none-match"] === etag)
            return send(304, null, { ETag: etag });
          return send(
            200,
            {
              price_version: currentPrices,
              product: "training",
              placeholder: false,
              effective_at: new Date(0).toISOString(),
              skus: Object.entries(priceVersions.get(currentPrices) ?? {}).map(
                ([sku, price]) => ({
                  sku,
                  unit: "token",
                  price_nano_usd_per_mtok: price,
                }),
              ),
            },
            { ETag: etag },
          );
        }
        if (method !== "POST") return send(405, { detail: "POST only" });
        const [status, payload] = internal(path, body);
        const drops = droppedAcks.get(path) ?? 0;
        if (drops > 0) {
          droppedAcks.set(path, drops - 1);
          return send(503, { detail: "injected lost ack" });
        }
        return send(status, payload);
      } catch (error) {
        return send(500, {
          detail: error instanceof Error ? error.message : String(error),
        });
      }
    })();
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  url = `http://127.0.0.1:${port}`;

  return {
    url,
    serviceToken,
    jwksUrl: `${url}/api/auth/jwks`,
    issuer: url,
    billingUrl: `${url}/api/internal/v1/billing`,
    pricesUrl: `${url}/api/internal/v1/billing/prices?product=training`,
    gatewayUrl: `${url}/gateway/v1`,
    gatewayToken,
    authDatabaseUrl: auth?.url ?? null,
    addKey: async (token, key) => {
      if (!auth)
        throw new Error("startFakeCloudApi needs databaseUrl for keys");
      await auth.add(token, key);
    },
    removeKey: async (token) => {
      await auth?.remove(token);
    },
    addMember: async (member) => {
      if (!auth)
        throw new Error("startFakeCloudApi needs databaseUrl for members");
      return auth.addMember(member);
    },
    removeMember: async (userId, workspaceId) => {
      await auth?.removeMember(userId, workspaceId);
    },
    signJwt,
    accessToken,
    consoleToken,
    serviceAccessToken,
    serviceJwt,
    tokenUrl: `${url}/api/auth/oauth2/token`,
    channelCredentials,
    refuseNextChannelToken: () => {
      refuseTokens += 1;
    },
    deployRoles,
    deployedModels,
    deployCalls,
    setQualification: (outcome) => {
      qualification = outcome;
    },
    serviceAccountToken: SA_TOKEN,
    tokenRequests,
    rotateSigningKey,
    balances,
    suspended,
    usageEvents,
    setPrices: (version, skus) => {
      priceVersions.set(version, { ...skus });
      currentPrices = version;
    },
    gatewayCalls,
    evalVersions,
    gatewayRecords,
    requests,
    failNext: (count, status = 503, path) =>
      failures.push({ remaining: count, status, ...(path ? { path } : {}) }),
    clearFaults: () => {
      failures.length = 0;
      canned.clear();
      droppedAcks.clear();
      latencyMs = 0;
    },
    dropAckNext: (count, path) => {
      droppedAcks.set(path, count);
    },
    setLatency: (ms) => {
      latencyMs = ms;
    },
    respondOnce: (path, status, body) => {
      const list = canned.get(path) ?? [];
      list.push({ status, body });
      canned.set(path, list);
    },
    callsTo: (path) => requests.filter((r) => r.path === path),
    close: async () => {
      await new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      });
      await auth?.drop();
    },
  };
};
