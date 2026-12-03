import { createHash } from "node:crypto";

import type {
  DatasetRecord,
  PlanRunRequest,
  RouterPlanSummary,
} from "./contracts.js";
import { promptMessages, rescaleRouterScore } from "./records.js";
import { promptTokens, type RenderOptions } from "./render.js";

const MIN_RECOMMENDED_FOLD_GROUPS = 30;
const SESSION_SKEW_THRESHOLD = 0.25;
const TRUNCATION_SHARE_THRESHOLD = 0.05;

const hashFraction = (key: string, seed: number): number =>
  createHash("sha256").update(`${seed}:${key}`).digest().readUInt32BE(0) /
  0x1_0000_0000;

interface GroupState {
  key: string;
  sessionIds: Set<string>;
  obs: Map<string, number[]>;
  costs: Map<string, number[]>;
  tokens: number;
}

interface ModelAccum {
  records: number;
  groups: number;
  scoreSum: number;
  missingCostRecords: number;
  hasObservedCost: boolean;
}

const percentile = (sorted: readonly number[], p: number): number => {
  if (sorted.length === 0) return 0;
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.floor((sorted.length - 1) * p)),
  );

  return sorted[idx] ?? 0;
};

const formatPct = (count: number, total: number): string =>
  total > 0 ? `${((count / total) * 100).toFixed(1)}%` : "0.0%";

const extractObserved = (
  record: DatasetRecord,
  candidatesSet: ReadonlySet<string>,
  rubric: string | undefined,
  scoreRange: readonly number[] | undefined,
): {
  observed: Array<[string, number]>;
  modelField: string | null;
  hasNumericCost: boolean;
} => {
  const scores = record.scores ?? {};
  const rawModel = record.metadata?.model;
  const hasNumericCost =
    typeof record.metrics?.cost_usd === "number" &&
    Number.isFinite(record.metrics.cost_usd);

  if (typeof rawModel === "string" && rawModel.trim()) {
    const model = rawModel.trim().toLowerCase();
    const entries = Object.entries(scores);
    let value: number | undefined;
    if (rubric !== undefined) value = scores[rubric];
    else if (entries.length === 1) value = entries[0]?.[1];

    if (value === undefined || !candidatesSet.has(model)) {
      return { observed: [], modelField: model, hasNumericCost };
    }

    return {
      observed: [[model, rescaleRouterScore(value, scoreRange)]],
      modelField: model,
      hasNumericCost,
    };
  }

  const observed: Array<[string, number]> = [];
  for (const [k, v] of Object.entries(scores)) {
    const m = k.trim().toLowerCase();
    if (candidatesSet.has(m))
      observed.push([m, rescaleRouterScore(v, scoreRange)]);
  }

  return { observed, modelField: null, hasNumericCost };
};

const collectSideGroups = (
  records: readonly DatasetRecord[],
  candidates: readonly string[],
  candidatesSet: ReadonlySet<string>,
  rubric: string | undefined,
  scoreRange: readonly number[] | undefined,
  labelled: boolean,
  groupKeyOf: (record: DatasetRecord) => string,
  renderOptions: RenderOptions,
  perModel: Map<string, ModelAccum>,
): { groups: GroupState[]; missingCostRecords: number } => {
  const groups = new Map<string, GroupState>();
  const charDiv4Options: RenderOptions = {
    ...renderOptions,
    charsPerToken: 4,
  };
  let missingCostRecords = 0;

  for (const record of records) {
    const prompt = promptMessages(record);
    if (prompt.length === 0) continue;

    if (labelled) {
      const key = groupKeyOf(record);
      let group = groups.get(key);
      if (!group) {
        const obs = new Map<string, number[]>();
        for (const m of candidates) obs.set(m, []);
        group = {
          key,
          sessionIds: new Set(),
          obs,
          costs: new Map(),
          tokens: promptTokens(prompt, charDiv4Options),
        };
        groups.set(key, group);
      }
      if (
        typeof record.session_id === "string" &&
        record.session_id.length > 0
      ) {
        group.sessionIds.add(record.session_id);
      }
      continue;
    }

    const { observed, modelField, hasNumericCost } = extractObserved(
      record,
      candidatesSet,
      rubric,
      scoreRange,
    );
    if (observed.length === 0) continue;

    const key = groupKeyOf(record);
    let group = groups.get(key);
    if (!group) {
      group = {
        key,
        sessionIds: new Set(),
        obs: new Map(),
        costs: new Map(),
        tokens: promptTokens(prompt, charDiv4Options),
      };
      groups.set(key, group);
    }
    if (typeof record.session_id === "string" && record.session_id.length > 0) {
      group.sessionIds.add(record.session_id);
    }

    if (!hasNumericCost) missingCostRecords += 1;

    for (const [model, value] of observed) {
      const arr = group.obs.get(model);
      if (arr) arr.push(value);
      else group.obs.set(model, [value]);

      const acc = perModel.get(model);
      if (acc) {
        acc.records += 1;
        if (!hasNumericCost) acc.missingCostRecords += 1;
        if (modelField === model && hasNumericCost) {
          acc.hasObservedCost = true;
          const cost = record.metrics!.cost_usd as number;
          const costArr = group.costs.get(model);
          if (costArr) costArr.push(cost);
          else group.costs.set(model, [cost]);
        }
      }
    }
  }

  return { groups: [...groups.values()], missingCostRecords };
};

const resolveFallbackModel = (
  requested: string | undefined,
  candidates: readonly string[],
  trainGroups: readonly GroupState[],
  allGroups: readonly GroupState[],
  labelled: boolean,
): string => {
  if (requested) return requested.trim().toLowerCase();
  if (labelled) return candidates[candidates.length - 1] ?? candidates[0] ?? "";

  const basis = trainGroups.length > 0 ? trainGroups : allGroups;
  const meanQuality = (model: string): number => {
    let sum = 0;
    let count = 0;
    for (const g of basis) {
      const obs = g.obs.get(model);
      if (obs && obs.length > 0) {
        sum += obs.reduce((a, b) => a + b, 0) / obs.length;
        count += 1;
      }
    }

    return count > 0 ? sum / count : -1;
  };

  let best = candidates[0] ?? "";
  let bestScore = meanQuality(best);
  for (let i = 1; i < candidates.length; i += 1) {
    const model = candidates[i] as string;
    const score = meanQuality(model);
    if (score > bestScore || (score === bestScore && model > best)) {
      best = model;
      bestScore = score;
    }
  }

  return best;
};

/**
 * Computes router pre-flight data health summary and actionable warnings from
 * the already-sampled records (zero extra object-store reads), matching
 * `router.py` grouping, fallback resolution, and two-fold eval splitting.
 */
export const analyzeRouterPlan = (input: {
  recipe: PlanRunRequest["recipe"];
  candidates: readonly string[];
  allRecords: readonly DatasetRecord[];
  trainRecords: readonly DatasetRecord[];
  evalRecords: readonly DatasetRecord[];
  splitStrategy?: "by_session" | "by_group" | "random";
  splitSeed: number;
  maxSeqLen: number;
  renderOptions: RenderOptions;
  scale: number;
  groupKeyOf: (record: DatasetRecord) => string;
}): { summary: RouterPlanSummary; warnings: string[] } => {
  const {
    recipe,
    allRecords,
    trainRecords,
    evalRecords,
    splitStrategy = "by_session",
    splitSeed,
    maxSeqLen,
    renderOptions,
    scale,
    groupKeyOf,
  } = input;
  const candidates = input.candidates.map((m) => m.trim().toLowerCase());
  const candidatesSet = new Set(candidates);
  const labelled = Array.isArray(recipe.rubric);
  const rubric = typeof recipe.rubric === "string" ? recipe.rubric : undefined;
  const sampled = scale > 1;
  const scaled = (n: number): number => Math.round(n * scale);

  const perModelAccum = new Map<string, ModelAccum>(
    candidates.map((m) => [
      m,
      {
        records: 0,
        groups: 0,
        scoreSum: 0,
        missingCostRecords: 0,
        hasObservedCost: false,
      },
    ]),
  );

  const trainSide = collectSideGroups(
    trainRecords,
    candidates,
    candidatesSet,
    rubric,
    recipe.score_range,
    labelled,
    groupKeyOf,
    renderOptions,
    perModelAccum,
  );
  const evalSide = collectSideGroups(
    evalRecords,
    candidates,
    candidatesSet,
    rubric,
    recipe.score_range,
    labelled,
    groupKeyOf,
    renderOptions,
    perModelAccum,
  );
  const allGroups = [...trainSide.groups, ...evalSide.groups];

  const fallbackModel = resolveFallbackModel(
    recipe.fallback,
    candidates,
    trainSide.groups,
    allGroups,
    labelled,
  );

  let rawCompleteGroups = 0;
  let rawMissingFallbackGroups = 0;
  const tokenLengths: number[] = [];

  for (const g of allGroups) {
    tokenLengths.push(g.tokens);
    if (labelled) {
      rawCompleteGroups += 1;
      for (const m of candidates) {
        const acc = perModelAccum.get(m);
        if (acc) {
          acc.groups += 1;
          acc.records += 1;
        }
      }
      continue;
    }

    let complete = true;
    for (const m of candidates) {
      const obs = g.obs.get(m);
      if (obs && obs.length > 0) {
        const acc = perModelAccum.get(m);
        if (acc) {
          acc.groups += 1;
          acc.scoreSum += obs.reduce((a, b) => a + b, 0) / obs.length;
        }
      } else {
        complete = false;
      }
    }
    if (complete) rawCompleteGroups += 1;
    if (!(g.obs.get(fallbackModel)?.length ?? 0)) {
      rawMissingFallbackGroups += 1;
    }
  }

  // Match splits.py::two_folds on evalGroups.
  let rawSelectionGroups = 0;
  let rawHeldoutGroups = 0;
  for (const g of evalSide.groups) {
    const sessionId =
      g.sessionIds.size === 1
        ? (g.sessionIds.values().next().value as string)
        : null;
    const foldKey =
      splitStrategy === "by_session" && sessionId !== null ? sessionId : g.key;
    if (hashFraction(foldKey, splitSeed + 1) < 0.5) rawSelectionGroups += 1;
    else rawHeldoutGroups += 1;
  }
  if (rawSelectionGroups === 0 && rawHeldoutGroups > 0) {
    rawSelectionGroups = rawHeldoutGroups;
    rawHeldoutGroups = 0;
  }

  const explicitPricing = new Set(
    Object.keys(recipe.pricing ?? {}).map((m) => m.trim().toLowerCase()),
  );
  const unpriced = labelled
    ? []
    : candidates.filter(
        (m) =>
          !explicitPricing.has(m) &&
          !(perModelAccum.get(m)?.hasObservedCost ?? false),
      );
  const allCandidatesPriced = unpriced.length === 0;

  // Session skew across observed records.
  const sessionCounts = new Map<string, number>();
  let totalWithSession = 0;
  for (const record of allRecords) {
    if (typeof record.session_id === "string" && record.session_id.length > 0) {
      sessionCounts.set(
        record.session_id,
        (sessionCounts.get(record.session_id) ?? 0) + 1,
      );
      totalWithSession += 1;
    }
  }
  let sessionSkew: RouterPlanSummary["session_skew"] = null;
  if (sessionCounts.size > 0) {
    let maxCount = 0;
    for (const count of sessionCounts.values()) {
      if (count > maxCount) maxCount = count;
    }
    sessionSkew = {
      unique_sessions: sessionCounts.size,
      top_session_share: Number((maxCount / totalWithSession).toFixed(4)),
      max_session_records: scaled(maxCount),
    };
  }

  tokenLengths.sort((a, b) => a - b);
  const rawTruncatedGroups = tokenLengths.filter((t) => t > maxSeqLen).length;

  const totalGroups = scaled(allGroups.length);
  const completeGroups = scaled(rawCompleteGroups);
  const partialGroups = Math.max(0, totalGroups - completeGroups);
  const missingFallbackGroups = scaled(rawMissingFallbackGroups);
  const missingCostRecords = labelled
    ? 0
    : scaled(trainSide.missingCostRecords + evalSide.missingCostRecords);
  const estimatedTruncatedGroups = scaled(rawTruncatedGroups);

  const splitCounts = {
    train_groups: scaled(trainSide.groups.length),
    selection_groups: scaled(rawSelectionGroups),
    heldout_groups: scaled(rawHeldoutGroups),
  };

  const perModel: RouterPlanSummary["per_model"] = {};
  for (const m of candidates) {
    const acc = perModelAccum.get(m)!;
    perModel[m] = {
      records: scaled(acc.records),
      groups: scaled(acc.groups),
      mean_score:
        !labelled && acc.groups > 0
          ? Number((acc.scoreSum / acc.groups).toFixed(6))
          : null,
      missing_cost_records: labelled ? 0 : scaled(acc.missingCostRecords),
    };
  }

  const summary: RouterPlanSummary = {
    sampled,
    total_groups: totalGroups,
    complete_groups: completeGroups,
    partial_groups: partialGroups,
    fallback_model: fallbackModel,
    missing_fallback_groups: missingFallbackGroups,
    missing_cost_records: missingCostRecords,
    all_candidates_priced: allCandidatesPriced,
    per_model: perModel,
    split_counts: splitCounts,
    session_skew: sessionSkew,
    estimated_prompt_tokens: {
      p50: percentile(tokenLengths, 0.5),
      p95: percentile(tokenLengths, 0.95),
      max: tokenLengths.length > 0 ? (tokenLengths.at(-1) as number) : 0,
      estimated_truncated_groups: estimatedTruncatedGroups,
      max_seq_len: maxSeqLen,
      truncation_side: "left",
      estimation_method: "chars_div_4",
    },
  };

  const warnings: string[] = [];

  if (!labelled && missingFallbackGroups > 0) {
    warnings.push(
      `${missingFallbackGroups} of ${totalGroups} prompt groups (${formatPct(missingFallbackGroups, totalGroups)}) are missing a score for fallback model '${fallbackModel}'; groups without the fallback model cannot be used for calibration or Pareto evaluation.`,
    );
  }

  if (!labelled && partialGroups > 0) {
    warnings.push(
      `${partialGroups} of ${totalGroups} prompt groups (${formatPct(partialGroups, totalGroups)}) have incomplete candidate coverage (missing scores for at least one candidate model); only complete groups are used for threshold calibration and Pareto evaluation.`,
    );
  }

  if (!labelled && !allCandidatesPriced) {
    warnings.push(
      `No per-request serving price for ${unpriced.join(", ")} (pass recipe.pricing, or log metrics.cost_usd on your records): cost-aware routing falls back to an offload-only threshold and cost_savings_pct is null.`,
    );
  }

  if (
    splitCounts.selection_groups < MIN_RECOMMENDED_FOLD_GROUPS ||
    splitCounts.heldout_groups < MIN_RECOMMENDED_FOLD_GROUPS
  ) {
    warnings.push(
      `Router held-out calibration/evaluation folds are small (${splitCounts.selection_groups} selection groups, ${splitCounts.heldout_groups} held-out groups; recommend at least ${MIN_RECOMMENDED_FOLD_GROUPS} each). Add more scored prompt groups or raise split.eval_fraction.`,
    );
  }

  if (
    sessionSkew !== null &&
    sessionSkew.unique_sessions >= 2 &&
    sessionSkew.top_session_share > SESSION_SKEW_THRESHOLD
  ) {
    warnings.push(
      `Severe session skew: the top session accounts for ${formatPct(sessionSkew.top_session_share, 1)} of records (${sessionSkew.max_session_records} records across ${sessionSkew.unique_sessions} unique sessions), which may skew calibration or evaluation.`,
    );
  }

  if (
    totalGroups > 0 &&
    estimatedTruncatedGroups / totalGroups > TRUNCATION_SHARE_THRESHOLD
  ) {
    warnings.push(
      `Estimated prompt truncation affects ${estimatedTruncatedGroups} of ${totalGroups} prompt groups (${formatPct(estimatedTruncatedGroups, totalGroups)}) at max_seq_len=${maxSeqLen} (heuristic chars/4; router prompts are left-truncated).`,
    );
  }

  return { summary, warnings };
};
