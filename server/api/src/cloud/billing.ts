import { z } from "zod";

import {
  UsageRefusedError,
  type BillingAdapter,
  type UsageEvent,
} from "../adapters.js";
import {
  MemoryCacheBackend,
  ReadThroughCache,
  type CacheBackend,
} from "../cache/index.js";
import { nanoUsd } from "../catalog.js";
import type { Clock } from "../clock.js";
import { log } from "../telemetry/log.js";
import { metrics } from "../telemetry/metrics.js";
import {
  cloudRequest,
  detailOf,
  isOk,
  type CloudResponse,
  type CloudBearer,
} from "./http.js";
import {
  billingUnavailable,
  pricesUnavailable,
  type CloudPrices,
} from "./prices.js";

/**
 * Gradiated Cloud billing: the balance check at create time and at every
 * heartbeat (cached 30 s per workspace), and the usage push. Prices come
 * from the versioned price list; past its stale limit, new work is refused.
 */
interface CloudBillingOptions {
  /** `GRAD_CLOUD_BILLING_URL`: `<base>/check` and `<base>/usage-events`. */
  baseUrl: string;
  /** The bearer for the balance check (scope billing:check). */
  token: CloudBearer;
  /** The bearer for usage events (scope billing:usage); default `token`. */
  usageToken?: CloudBearer | undefined;
  prices: CloudPrices;
  clock: Clock;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
  /** How long a heartbeat's balance answer is reused (default 30 s). */
  continueCacheMs?: number;
  /** Shared cache backend for `canContinue` across replicas (defaults to memory). */
  cacheBackend?: CacheBackend | undefined;
  /** Evals call the gateway (GRAD_CLOUD_GATEWAY_URL), which bills their tokens. */
  gatewayBillsEvals?: boolean;
}

const counted = (
  op: "start" | "continue",
  result: "allowed" | "refused" | "error",
): void => {
  metrics.billingChecks.inc({ op, result });
};

const REASONS: Record<string, string> = {
  insufficient_balance:
    "The workspace's balance does not cover this job's estimated cost; top up in the Gradiated console, then retry.",
  suspended: "The organization is suspended; contact Gradiated support.",
};

export const createCloudBilling = (
  options: CloudBillingOptions,
): BillingAdapter => {
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? 10_000;
  const continueCacheMs = options.continueCacheMs ?? 30_000;
  const CachedContinueSchema = z.object({ allowed: z.boolean() });
  const continueCache = new ReadThroughCache<{ allowed: boolean }>({
    namespace: "cloud-billing-continue",
    backend:
      options.cacheBackend ?? new MemoryCacheBackend({ clock: options.clock }),
    clock: options.clock,
    ttlMs: continueCacheMs,
    validate: (raw) => {
      const parsed = CachedContinueSchema.safeParse(raw);

      return parsed.success ? parsed.data : undefined;
    },
  });

  const post = (path: string, body: unknown): Promise<CloudResponse> =>
    cloudRequest(fetchFn, `${options.baseUrl}${path}`, {
      token:
        path === "/usage-events"
          ? (options.usageToken ?? options.token)
          : options.token,
      body,
      timeoutMs,
    });

  const check = async (workspaceId: string, estimatedUsd: number) =>
    post("/check", {
      workspace_id: workspaceId,
      estimated_amount_nano_usd: nanoUsd(Math.max(0, estimatedUsd)),
    });

  return {
    gatewayBillsEvals: options.gatewayBillsEvals ?? false,

    checkCanStartRun: async (workspaceId, estimatedCostUsd) => {
      if (!options.prices.fresh()) {
        // A due poll now (shared with any other in flight); within the
        // backoff after a failure, answer 503 without asking again.
        await options.prices.refresh();
        if (!options.prices.fresh()) throw pricesUnavailable();
      }
      let res: CloudResponse;
      try {
        res = await check(workspaceId, estimatedCostUsd);
      } catch (error) {
        counted("start", "error");
        log("warn", "cloud billing check failed", { error });
        throw billingUnavailable(
          "Could not reach Gradiated Cloud billing; retry shortly.",
        );
      }
      if (res.status === 404) {
        counted("start", "refused");
        return {
          allowed: false,
          reason: "Gradiated Cloud billing does not know this workspace.",
        };
      }
      if (!isOk(res.status)) {
        counted("start", "error");
        throw billingUnavailable(
          `The Gradiated Cloud balance check returned HTTP ${res.status}${detailOf(res)}.`,
        );
      }
      if (res.json.allowed === true) {
        counted("start", "allowed");
        return { allowed: true };
      }
      counted("start", "refused");
      const reason = String(res.json.reason ?? "insufficient_balance");

      return { allowed: false, reason: REASONS[reason] ?? reason };
    },

    canContinue: async (workspaceId) => {
      const entry = await continueCache.get(workspaceId, async () => {
        let allowed = true;
        try {
          const res = await check(workspaceId, 0);
          // A billing outage never stops running work.
          allowed = !isOk(res.status) || res.json.allowed !== false;
          counted(
            "continue",
            !isOk(res.status) ? "error" : allowed ? "allowed" : "refused",
          );
        } catch {
          allowed = true;
          counted("continue", "error");
        }

        return { allowed };
      });

      return entry?.allowed ?? true;
    },

    pushUsage: async (events: readonly UsageEvent[]) => {
      const res = await post("/usage-events", { events });
      if (isOk(res.status)) return;
      const code = typeof res.json.code === "string" ? res.json.code : "";
      const eventId =
        typeof res.json.event_id === "string" ? res.json.event_id : undefined;
      const message = `Gradiated Cloud usage ingest returned HTTP ${res.status}${code ? ` ${code}` : ""}${eventId ? ` (${eventId})` : ""}${detailOf(res)}`;
      // 422/409: refused for good (a replay is refused again). Anything else
      // is transient and retried.
      if (res.status === 422 || res.status === 409) {
        throw new UsageRefusedError(
          message,
          code || `http_${res.status}`,
          eventId,
        );
      }
      throw new Error(message);
    },
  };
};
