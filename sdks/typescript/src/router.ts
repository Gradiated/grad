export type RouterPolicyKind = "utility" | "threshold";

export interface RouterPolicyConfig {
  candidates: readonly string[];
  route_order?: readonly string[] | undefined;
  fallback_model: string;
  policy?: RouterPolicyKind | undefined;
  lambda?: number | null | undefined;
  threshold?: number | null | undefined;
  temperature?: number | undefined;
  temperatures?: Record<string, number> | undefined;
  pricing?: Record<string, number> | null | undefined;
  max_quality_drop?: number | null | undefined;
  calibrated?: boolean | undefined;
  [key: string]: unknown;
}

/** Observed scores per candidate in [0, 1]; booleans count as 1 and 0. */
export type RouterEvalScores = Record<string, number | boolean>;

export type RouterEvalRow =
  | { probs: Record<string, number>; scores: RouterEvalScores }
  | readonly [Record<string, number>, RouterEvalScores];

export interface RouterDecision {
  /** The candidate the policy selected. */
  choice: string;
  /** The chosen candidate's calibrated success probability. */
  confidence: number;
  /** Each offered candidate's calibrated success probability; independent, not a distribution. */
  probabilities: Record<string, number>;
}

export interface RouterRouteOptions {
  lambda?: number | null | undefined;
  threshold?: number | null | undefined;
  costs?: Record<string, number> | undefined;
}

export interface RouterSweepOptions {
  costs?: Record<string, number> | undefined;
  maxQualityDrop?: number | undefined;
  maxPoints?: number | undefined;
}

export interface RouterChooseLambdaOptions {
  maxQualityDrop: number;
  costs?: Record<string, number> | undefined;
}

export interface RouterEvalSummary {
  quality: number | null;
  routedQuality: number | null;
  fallbackQuality: number | null;
  qualityDrop: number | null;
  offloadRate: number | null;
  costSavingsPct: number | null;
  routedShares: Record<string, number>;
}

export interface RouterParetoPoint {
  policy: RouterPolicyKind;
  lambda: number | null;
  threshold: number | null;
  quality: number;
  routedQuality: number;
  fallbackQuality: number;
  qualityDrop: number;
  offloadRate: number;
  costSavingsPct: number | null;
  routedShares: Record<string, number>;
}

interface UnpackedRow {
  probs: Record<string, number>;
  scores: Record<string, number>;
}

interface SweepEvent {
  bp: number;
  rowIndex: number;
  model: string;
}

const sigmoid = (x: number): number => {
  if (x >= 0) {
    return 1 / (1 + Math.exp(-x));
  }
  const z = Math.exp(x);
  return z / (1 + z);
};

const round12 = (x: number): number => Math.round(x * 1e12) / 1e12;

const assertPositiveFinite = (value: unknown, name: string): number => {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    throw new Error(`${name} must be a positive finite number.`);
  }
  return value;
};

const assertNonNegativeFinite = (value: unknown, name: string): number => {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a non-negative finite number.`);
  }
  return value;
};

const normalizeCosts = (costs: Record<string, number>): Record<string, number> => {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(costs)) {
    out[k] = assertNonNegativeFinite(v, `pricing[${k}]`);
  }
  return out;
};

const numericScores = (scores: RouterEvalScores): Record<string, number> =>
  Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, typeof v === "boolean" ? Number(v) : v]));

const unpackRows = (rows: readonly RouterEvalRow[]): UnpackedRow[] =>
  rows.map((row) => {
    if (Array.isArray(row)) {
      return { probs: row[0], scores: numericScores(row[1]) };
    }
    const obj = row as { probs: Record<string, number>; scores: RouterEvalScores };
    return { probs: obj.probs, scores: numericScores(obj.scores) };
  });

const readNum = (record: Record<string, number>, key: string, label: string): number => {
  const val = record[key];
  if (val === undefined) {
    throw new Error(`Missing ${label} for candidate '${key}'.`);
  }
  return val;
};

const routeThreshold = (
  probs: Record<string, number>,
  order: readonly string[],
  fallback: string,
  threshold: number,
): string => {
  for (const model of order) {
    if (readNum(probs, model, "probability") >= threshold) {
      return model;
    }
  }
  return fallback;
};

const isBetterUtilityCandidate = (
  cand: string,
  best: string,
  probs: Record<string, number>,
  costs: Record<string, number>,
  lam: number,
  fallback: string,
  orderIdx: ReadonlyMap<string, number>,
  orderLen: number,
): boolean => {
  const cCost = readNum(costs, cand, "cost");
  const bCost = readNum(costs, best, "cost");
  const cUtil = readNum(probs, cand, "probability") - lam * cCost;
  const bUtil = readNum(probs, best, "probability") - lam * bCost;
  if (cUtil !== bUtil) return cUtil > bUtil;
  if (cCost !== bCost) return cCost < bCost;
  const cFb = cand === fallback ? 1 : 0;
  const bFb = best === fallback ? 1 : 0;
  if (cFb !== bFb) return cFb > bFb;
  return (orderIdx.get(cand) ?? orderLen) < (orderIdx.get(best) ?? orderLen);
};

const routeUtility = (
  probs: Record<string, number>,
  order: readonly string[],
  fallback: string,
  costs: Record<string, number>,
  lam: number | null,
): string => {
  if (lam === null) {
    return fallback;
  }

  const pool = [...order, fallback];
  const orderIdx = new Map<string, number>(order.map((m, i) => [m, i]));
  let best = pool[0]!;
  for (let i = 1; i < pool.length; i += 1) {
    const cand = pool[i]!;
    if (isBetterUtilityCandidate(cand, best, probs, costs, lam, fallback, orderIdx, order.length)) {
      best = cand;
    }
  }
  return best;
};

const promptUpperEnvelope = (
  probs: Record<string, number>,
  pool: readonly string[],
  costs: Record<string, number>,
  fallback: string,
  orderIdx: ReadonlyMap<string, number>,
): Array<{ model: string; start: number }> => {
  const bestAtCost = new Map<number, string>();
  for (const m of pool) {
    const c = readNum(costs, m, "cost");
    const prev = bestAtCost.get(c);
    if (prev === undefined) {
      bestAtCost.set(c, m);
      continue;
    }
    const mp = readNum(probs, m, "probability");
    const pp = readNum(probs, prev, "probability");
    const mFb = m === fallback ? 1 : 0;
    const pFb = prev === fallback ? 1 : 0;
    const mIdx = orderIdx.get(m) ?? pool.length;
    const pIdx = orderIdx.get(prev) ?? pool.length;
    if (mp > pp || (mp === pp && (mFb > pFb || (mFb === pFb && mIdx < pIdx)))) {
      bestAtCost.set(c, m);
    }
  }

  const sortedCosts = [...bestAtCost.keys()].sort((a, b) => b - a);
  const stack: Array<{ model: string; start: number }> = [];
  for (const c of sortedCosts) {
    const m = bestAtCost.get(c)!;
    const mp = readNum(probs, m, "probability");
    while (stack.length > 0) {
      const top = stack[stack.length - 1]!;
      const x = (readNum(probs, top.model, "probability") - mp) / (readNum(costs, top.model, "cost") - c);
      if (x <= 0 || x <= top.start) {
        stack.pop();
      } else {
        break;
      }
    }
    let start = 0;
    if (stack.length > 0) {
      const top = stack[stack.length - 1]!;
      start = (readNum(probs, top.model, "probability") - mp) / (readNum(costs, top.model, "cost") - c);
    }
    stack.push({ model: m, start });
  }
  return stack;
};

const utilitySweepPoints = (
  rows: readonly UnpackedRow[],
  order: readonly string[],
  fallback: string,
  costs: Record<string, number>,
  candidates: readonly string[],
): RouterParetoPoint[] => {
  const pool = [...order, fallback];
  const orderIdx = new Map<string, number>(order.map((m, i) => [m, i]));
  const n = rows.length;
  const fallbackCost = readNum(costs, fallback, "cost");
  let fallbackQSum = 0;
  for (const row of rows) {
    fallbackQSum += readNum(row.scores, fallback, "score");
  }
  const fallbackQ = fallbackQSum / n;

  const neverShares: Record<string, number> = {};
  for (const m of candidates) {
    neverShares[m] = m === fallback ? 1 : 0;
  }

  const points: RouterParetoPoint[] = [
    {
      policy: "utility",
      lambda: null,
      threshold: null,
      quality: fallbackQ,
      routedQuality: fallbackQ,
      fallbackQuality: fallbackQ,
      qualityDrop: 0,
      offloadRate: 0,
      costSavingsPct: fallbackCost > 0 ? 0 : null,
      routedShares: neverShares,
    },
  ];

  const current: string[] = [];
  const events: SweepEvent[] = [];
  for (let i = 0; i < n; i += 1) {
    const env = promptUpperEnvelope(rows[i]!.probs, pool, costs, fallback, orderIdx);
    current.push(env[0]!.model);
    for (let j = 1; j < env.length; j += 1) {
      const step = env[j]!;
      if (Number.isFinite(step.start) && step.start > 0) {
        events.push({ bp: step.start, rowIndex: i, model: step.model });
      }
    }
  }
  events.sort((a, b) => a.bp - b.bp);

  const uniqueBps: number[] = [];
  for (const ev of events) {
    if (uniqueBps.length === 0 || uniqueBps[uniqueBps.length - 1] !== ev.bp) {
      uniqueBps.push(ev.bp);
    }
  }

  const lambdas: number[] = [0];
  for (let i = 0; i < uniqueBps.length - 1; i += 1) {
    const a = uniqueBps[i]!;
    const b = uniqueBps[i + 1]!;
    const mid = 0.5 * (a + b);
    if (a < mid && mid < b) {
      lambdas.push(mid);
    }
  }
  if (uniqueBps.length > 0) {
    lambdas.push(uniqueBps[uniqueBps.length - 1]! * 1.01 + 1e-9);
  }

  let routedQSum = 0;
  let costSum = 0;
  let offloaded = 0;
  const counts: Record<string, number> = {};
  for (const m of candidates) {
    counts[m] = 0;
  }
  for (let i = 0; i < n; i += 1) {
    const m = current[i]!;
    routedQSum += readNum(rows[i]!.scores, m, "score");
    costSum += readNum(costs, m, "cost");
    if (m !== fallback) offloaded += 1;
    counts[m] = (counts[m] ?? 0) + 1;
  }

  let evIdx = 0;
  for (const lam of lambdas) {
    while (evIdx < events.length && events[evIdx]!.bp < lam) {
      const ev = events[evIdx]!;
      const oldM = current[ev.rowIndex]!;
      if (oldM !== ev.model) {
        const scores = rows[ev.rowIndex]!.scores;
        routedQSum += readNum(scores, ev.model, "score") - readNum(scores, oldM, "score");
        costSum += readNum(costs, ev.model, "cost") - readNum(costs, oldM, "cost");
        offloaded += (ev.model !== fallback ? 1 : 0) - (oldM !== fallback ? 1 : 0);
        counts[oldM] = (counts[oldM] ?? 0) - 1;
        counts[ev.model] = (counts[ev.model] ?? 0) + 1;
        current[ev.rowIndex] = ev.model;
      }
      evIdx += 1;
    }

    const meanQ = offloaded === 0 ? fallbackQ : routedQSum / n;
    const meanC = offloaded === 0 ? fallbackCost : costSum / n;
    const drop = offloaded === 0 ? 0 : (fallbackQSum - routedQSum) / n;
    const savings = fallbackCost > 0 ? 1 - meanC / fallbackCost : null;
    const shares: Record<string, number> = {};
    for (const m of candidates) {
      shares[m] = (counts[m] ?? 0) / n;
    }

    points.push({
      policy: "utility",
      lambda: lam,
      threshold: null,
      quality: meanQ,
      routedQuality: meanQ,
      fallbackQuality: fallbackQ,
      qualityDrop: drop,
      offloadRate: offloaded / n,
      costSavingsPct: savings,
      routedShares: shares,
    });
  }

  return points;
};

const paretoFrontier = (
  points: readonly RouterParetoPoint[],
  useCost: boolean,
  maxPoints?: number,
): RouterParetoPoint[] => {
  if (points.length === 0) {
    return [];
  }

  const valueOf = (pt: RouterParetoPoint): number =>
    useCost && pt.costSavingsPct !== null ? pt.costSavingsPct : pt.offloadRate;

  const ordered = [...points].sort((a, b) => {
    const da = round12(a.qualityDrop);
    const db = round12(b.qualityDrop);
    if (da !== db) return da - db;
    const va = round12(valueOf(a));
    const vb = round12(valueOf(b));
    if (va !== vb) return vb - va;
    const na = a.lambda === null && a.threshold === null ? 0 : 1;
    const nb = b.lambda === null && b.threshold === null ? 0 : 1;
    if (na !== nb) return na - nb;
    const la = a.lambda ?? -1;
    const lb = b.lambda ?? -1;
    if (la !== lb) return la - lb;
    const ta = a.threshold ?? Number.POSITIVE_INFINITY;
    const tb = b.threshold ?? Number.POSITIVE_INFINITY;
    return tb - ta;
  });

  const frontier: RouterParetoPoint[] = [];
  let bestVal = Number.NEGATIVE_INFINITY;
  for (const pt of ordered) {
    const val = valueOf(pt);
    if (frontier.length === 0 || val > bestVal + 1e-12) {
      const last = frontier[frontier.length - 1];
      if (last !== undefined && Math.abs(pt.qualityDrop - last.qualityDrop) <= 1e-12) {
        frontier[frontier.length - 1] = pt;
      } else {
        frontier.push(pt);
      }
      bestVal = val;
    }
  }

  if (maxPoints !== undefined && frontier.length > maxPoints) {
    if (maxPoints <= 1) {
      return frontier.slice(0, maxPoints);
    }
    const idxSet = new Set<number>();
    for (let i = 0; i < maxPoints; i += 1) {
      idxSet.add(Math.round((i * (frontier.length - 1)) / (maxPoints - 1)));
    }
    return [...idxSet].sort((a, b) => a - b).map((i) => frontier[i]!);
  }

  return frontier;
};

export class RouterPolicy {
  readonly candidates: readonly string[];
  readonly routeOrder: readonly string[];
  readonly fallbackModel: string;
  readonly policy: RouterPolicyKind;
  readonly lambda: number | null;
  readonly threshold: number | null;
  readonly temperature: number;
  readonly temperatures: Readonly<Record<string, number>>;
  readonly pricing: Readonly<Record<string, number>> | null;
  readonly maxQualityDrop: number | null;
  readonly calibrated: boolean;
  readonly config: Readonly<RouterPolicyConfig>;

  private constructor(params: {
    candidates: readonly string[];
    routeOrder: readonly string[];
    fallbackModel: string;
    policy: RouterPolicyKind;
    lambda: number | null;
    threshold: number | null;
    temperature: number;
    temperatures: Record<string, number>;
    pricing: Record<string, number> | null;
    maxQualityDrop: number | null;
    calibrated: boolean;
    config: RouterPolicyConfig;
  }) {
    this.candidates = params.candidates;
    this.routeOrder = params.routeOrder;
    this.fallbackModel = params.fallbackModel;
    this.policy = params.policy;
    this.lambda = params.lambda;
    this.threshold = params.threshold;
    this.temperature = params.temperature;
    this.temperatures = params.temperatures;
    this.pricing = params.pricing;
    this.maxQualityDrop = params.maxQualityDrop;
    this.calibrated = params.calibrated;
    this.config = params.config;
  }

  static fromConfig(config: RouterPolicyConfig): RouterPolicy {
    if (!Array.isArray(config.candidates) || config.candidates.length === 0) {
      throw new Error("router_config must include a non-empty 'candidates' list.");
    }
    const candidates = config.candidates.map(String);
    if (typeof config.fallback_model !== "string" || config.fallback_model.length === 0) {
      throw new Error("router_config must include 'fallback_model'.");
    }
    const fallbackModel = config.fallback_model;
    if (!candidates.includes(fallbackModel)) {
      throw new Error(`fallback_model '${fallbackModel}' must be in candidates.`);
    }

    const routeOrder =
      config.route_order !== undefined
        ? config.route_order.map(String)
        : candidates.filter((m) => m !== fallbackModel);

    const policyRaw = config.policy ?? "threshold";
    if (policyRaw !== "utility" && policyRaw !== "threshold") {
      throw new Error(`Unsupported router policy '${String(policyRaw)}'; expected 'utility' or 'threshold'.`);
    }

    const temperature = assertPositiveFinite(config.temperature ?? 1.0, "temperature");
    const temperatures: Record<string, number> = {};
    for (const m of candidates) {
      temperatures[m] = temperature;
    }
    if (config.temperatures !== undefined) {
      for (const [m, t] of Object.entries(config.temperatures)) {
        temperatures[m] = assertPositiveFinite(t, `temperatures[${m}]`);
      }
    }

    const lambda =
      config.lambda !== undefined && config.lambda !== null
        ? assertNonNegativeFinite(config.lambda, "lambda")
        : null;

    let threshold: number | null = null;
    if (config.threshold !== undefined && config.threshold !== null) {
      if (typeof config.threshold !== "number" || !Number.isFinite(config.threshold)) {
        throw new Error("threshold must be a finite number or null.");
      }
      threshold = config.threshold;
    }

    const pricing =
      config.pricing !== undefined && config.pricing !== null ? normalizeCosts(config.pricing) : null;

    const maxQualityDrop =
      config.max_quality_drop !== undefined && config.max_quality_drop !== null
        ? Number(config.max_quality_drop)
        : null;

    return new RouterPolicy({
      candidates,
      routeOrder,
      fallbackModel,
      policy: policyRaw,
      lambda,
      threshold,
      temperature,
      temperatures,
      pricing,
      maxQualityDrop,
      calibrated: Boolean(config.calibrated ?? false),
      config: { ...config },
    });
  }

  private effectiveCosts(costs?: Record<string, number>): Record<string, number> | null {
    if (costs !== undefined) {
      return normalizeCosts(costs);
    }
    return this.pricing ? { ...this.pricing } : null;
  }

  private requireCompleteCosts(costs?: Record<string, number>): Record<string, number> {
    const eff = this.effectiveCosts(costs);
    if (eff === null) {
      throw new Error("Utility routing requires per-candidate pricing/costs.");
    }
    const pool = [...this.routeOrder, this.fallbackModel];
    const missing = pool.filter((m) => eff[m] === undefined);
    if (missing.length > 0) {
      throw new Error(`Missing costs for candidates: ${missing.join(", ")}.`);
    }
    return eff;
  }

  probabilities(logits: readonly number[] | Record<string, number>): Record<string, number> {
    const out: Record<string, number> = {};
    if (Array.isArray(logits)) {
      if (logits.length !== this.candidates.length) {
        throw new Error(`Expected ${this.candidates.length} logits, got ${logits.length}.`);
      }
      for (let i = 0; i < this.candidates.length; i += 1) {
        const m = this.candidates[i]!;
        const t = this.temperatures[m] ?? this.temperature;
        out[m] = sigmoid(logits[i]! / t);
      }
      return out;
    }

    const map = logits as Record<string, number>;
    for (const m of this.candidates) {
      const z = readNum(map, m, "logit");
      const t = this.temperatures[m] ?? this.temperature;
      out[m] = sigmoid(z / t);
    }
    return out;
  }

  route(probs: Record<string, number>, opts?: RouterRouteOptions): string {
    const hasLam = opts?.lambda !== undefined;
    const hasTh = opts?.threshold !== undefined;
    if (hasLam && hasTh) {
      throw new Error("Pass at most one of lambda or threshold.");
    }

    if (hasTh) {
      if (opts.threshold === null) {
        return this.fallbackModel;
      }
      return routeThreshold(probs, this.routeOrder, this.fallbackModel, opts.threshold!);
    }

    if (hasLam) {
      if (opts.lambda === null) {
        return this.fallbackModel;
      }
      const lam = assertNonNegativeFinite(opts.lambda, "lambda");
      const effCosts = this.requireCompleteCosts(opts.costs);
      return routeUtility(probs, this.routeOrder, this.fallbackModel, effCosts, lam);
    }

    return this.routeConfigured(probs, this.routeOrder, this.fallbackModel, opts?.costs);
  }

  private routeConfigured(
    probs: Record<string, number>,
    order: readonly string[],
    fallback: string,
    costs?: Record<string, number>,
  ): string {
    if (this.policy === "utility") {
      if (this.lambda === null) {
        return fallback;
      }
      const effCosts = this.effectiveCosts(costs);
      if (effCosts === null) {
        return fallback;
      }
      const missing = [...order, fallback].filter((m) => effCosts[m] === undefined);
      if (missing.length > 0) {
        throw new Error(`Missing costs for candidates: ${missing.join(", ")}.`);
      }
      return routeUtility(probs, order, fallback, effCosts, this.lambda);
    }

    if (this.threshold === null) {
      return fallback;
    }
    return routeThreshold(probs, order, fallback, this.threshold);
  }

  /**
   * Apply the configured policy to raw head logits, optionally over a subset of candidates.
   *
   * `probabilities` holds each allowed candidate's calibrated success probability (independent,
   * not a distribution) in the order given; `confidence` is the chosen candidate's. With `allowed`
   * a strict subset, the policy runs over `routeOrder` restricted to it; the fallback stays
   * `fallbackModel` when allowed, otherwise it is the allowed candidate with the highest probability
   * (ties: lower price, then candidate order). Matches `grad.RouterPolicy.decide` and Gradiated
   * Cloud's router runtime (spec/fixtures/router_policy.json).
   */
  decide(logits: readonly number[] | Record<string, number>, opts?: { allowed?: readonly string[] }): RouterDecision {
    const probs = this.probabilities(logits);
    const names = opts?.allowed !== undefined ? opts.allowed.map(String) : [...this.candidates];
    if (names.length === 0) {
      throw new Error("allowed must name at least one candidate.");
    }
    if (new Set(names).size !== names.length) {
      throw new Error("allowed must not repeat a candidate.");
    }
    const unknown = names.filter((m) => probs[m] === undefined);
    if (unknown.length > 0) {
      throw new Error(`Unknown candidates ${unknown.join(", ")}; this router was trained on ${this.candidates.join(", ")}.`);
    }

    const offered = new Set(names);
    let choice: string;
    if (offered.size === this.candidates.length) {
      choice = this.route(probs);
    } else if (names.length === 1) {
      choice = names[0]!;
    } else {
      let fallback = this.fallbackModel;
      if (!offered.has(fallback)) {
        const price = this.pricing ?? {};
        const index = (m: string): number => this.candidates.indexOf(m);
        fallback = names.reduce((best, m) => {
          const [pm, pb] = [probs[m]!, probs[best]!];
          if (pm !== pb) return pm > pb ? m : best;
          const [cm, cb] = [price[m] ?? 0, price[best] ?? 0];
          if (cm !== cb) return cm < cb ? m : best;
          return index(m) < index(best) ? m : best;
        });
      }
      const order = this.routeOrder.filter((m) => offered.has(m) && m !== fallback);
      choice = this.routeConfigured(probs, order, fallback);
    }

    const probabilities: Record<string, number> = {};
    for (const m of names) {
      probabilities[m] = probs[m]!;
    }
    return { choice, confidence: probs[choice]!, probabilities };
  }

  evaluate(rows: readonly RouterEvalRow[], opts?: RouterRouteOptions): RouterEvalSummary {
    const unpacked = unpackRows(rows);
    const emptyShares: Record<string, number> = {};
    for (const m of this.candidates) {
      emptyShares[m] = 0;
    }
    if (unpacked.length === 0) {
      return {
        quality: null,
        routedQuality: null,
        fallbackQuality: null,
        qualityDrop: null,
        offloadRate: null,
        costSavingsPct: null,
        routedShares: emptyShares,
      };
    }

    const effCosts = this.effectiveCosts(opts?.costs);
    const pool = [...this.routeOrder, this.fallbackModel];
    const hasAllCosts = effCosts !== null && pool.every((m) => effCosts[m] !== undefined);

    let routedQ = 0;
    let fallbackQ = 0;
    let deltas = 0;
    let offloaded = 0;
    let routedCost = 0;
    const counts: Record<string, number> = { ...emptyShares };

    const routeOpts: RouterRouteOptions = {
      ...(opts?.lambda !== undefined ? { lambda: opts.lambda } : {}),
      ...(opts?.threshold !== undefined ? { threshold: opts.threshold } : {}),
      ...(effCosts !== null ? { costs: effCosts } : {}),
    };

    for (const row of unpacked) {
      const chosen = this.route(row.probs, routeOpts);
      const chosenScore = readNum(row.scores, chosen, "score");
      const fbScore = readNum(row.scores, this.fallbackModel, "score");
      routedQ += chosenScore;
      fallbackQ += fbScore;
      deltas += fbScore - chosenScore;
      if (chosen !== this.fallbackModel) offloaded += 1;
      counts[chosen] = (counts[chosen] ?? 0) + 1;
      if (hasAllCosts && effCosts !== null) {
        routedCost += readNum(effCosts, chosen, "cost");
      }
    }

    const n = unpacked.length;
    const meanQ = routedQ / n;
    const meanFb = fallbackQ / n;
    let savings: number | null = null;
    if (hasAllCosts && effCosts !== null) {
      const fbCost = readNum(effCosts, this.fallbackModel, "cost");
      if (fbCost > 0) {
        savings = 1 - routedCost / n / fbCost;
      }
    }

    const shares: Record<string, number> = {};
    for (const m of this.candidates) {
      shares[m] = (counts[m] ?? 0) / n;
    }

    return {
      quality: meanQ,
      routedQuality: meanQ,
      fallbackQuality: meanFb,
      qualityDrop: deltas / n,
      offloadRate: offloaded / n,
      costSavingsPct: savings,
      routedShares: shares,
    };
  }

  sweep(rows: readonly RouterEvalRow[], opts?: RouterSweepOptions): RouterParetoPoint[] {
    const unpacked = unpackRows(rows);
    if (unpacked.length === 0) {
      return [];
    }

    const effCosts = this.effectiveCosts(opts?.costs);
    let rawPoints: RouterParetoPoint[];
    let useCost: boolean;

    if (this.policy === "utility") {
      const completeCosts = this.requireCompleteCosts(opts?.costs);
      rawPoints = utilitySweepPoints(unpacked, this.routeOrder, this.fallbackModel, completeCosts, this.candidates);
      useCost = true;
    } else {
      const thSet = new Set<number>([Number.POSITIVE_INFINITY]);
      for (const row of unpacked) {
        for (const m of this.routeOrder) {
          thSet.add(readNum(row.probs, m, "probability"));
        }
      }
      const thresholds = [...thSet].sort((a, b) => b - a);
      rawPoints = thresholds.map((th) => {
        const res = this.evaluate(unpacked, {
          threshold: th === Number.POSITIVE_INFINITY ? null : th,
          ...(effCosts !== null ? { costs: effCosts } : {}),
        });
        return {
          policy: "threshold",
          lambda: null,
          threshold: th === Number.POSITIVE_INFINITY ? null : th,
          quality: res.quality!,
          routedQuality: res.routedQuality!,
          fallbackQuality: res.fallbackQuality!,
          qualityDrop: res.qualityDrop!,
          offloadRate: res.offloadRate!,
          costSavingsPct: res.costSavingsPct,
          routedShares: res.routedShares,
        };
      });
      useCost = effCosts !== null;
    }

    let frontier = paretoFrontier(rawPoints, useCost, opts?.maxPoints);
    if (opts?.maxQualityDrop !== undefined) {
      const limit = opts.maxQualityDrop + 1e-12;
      frontier = frontier.filter((pt) => pt.qualityDrop <= limit);
    }
    return frontier;
  }

  chooseLambda(rows: readonly RouterEvalRow[], opts: RouterChooseLambdaOptions): number | null {
    const unpacked = unpackRows(rows);
    const completeCosts = this.requireCompleteCosts(opts.costs);
    if (unpacked.length === 0 || readNum(completeCosts, this.fallbackModel, "cost") <= 0) {
      return null;
    }

    let bestLam: number | null = null;
    let bestSavings = 0;
    let bestDrop = 0;
    const points = utilitySweepPoints(unpacked, this.routeOrder, this.fallbackModel, completeCosts, this.candidates);

    for (const pt of points) {
      if (pt.lambda === null) continue;
      if (pt.qualityDrop > opts.maxQualityDrop + 1e-12) continue;
      if (pt.costSavingsPct === null || pt.costSavingsPct <= 1e-12) continue;

      if (bestLam === null || pt.costSavingsPct > bestSavings + 1e-12) {
        bestLam = pt.lambda;
        bestSavings = pt.costSavingsPct;
        bestDrop = pt.qualityDrop;
      } else if (Math.abs(pt.costSavingsPct - bestSavings) <= 1e-12) {
        if (
          pt.qualityDrop < bestDrop - 1e-12 ||
          (Math.abs(pt.qualityDrop - bestDrop) <= 1e-12 && pt.lambda < bestLam)
        ) {
          bestLam = pt.lambda;
          bestSavings = pt.costSavingsPct;
          bestDrop = pt.qualityDrop;
        }
      }
    }

    return bestLam;
  }
}
