import type { EvalGateResult, EvalModelSummary } from "../../contracts.js";
import type { EvalRecord, EvalScoreRow } from "../../store/types.js";
import { combineScores } from "./scoring.js";
import { bootstrapMeanCI, computePassAtK } from "./stats.js";

const round4 = (value: number): number => Number(value.toFixed(4));

/** Minimum paired tasks required before a regression gate is evaluated (design §14). */
export const MIN_GATE_PAIRED_TASKS = 30;

interface TaskCell {
  samples: number[];
  tokens: number;
  cost: number;
  errors: number;
}

/** A model's running totals, task by task in task order. */
interface ModelTotals {
  /** Each task's score (the mean of its samples), in task order. */
  scores: number[];
  /** Score minus the baseline's, for the tasks both answered. */
  diffs: number[];
  passAtK: Map<number, number>;
  scorerSums: Map<string, number>;
  scorerCounts: Map<string, number>;
  turnSum: number;
  turnCount: number;
  tokens: number;
  cost: number;
  errors: number;
}

type EvalRun = Pick<
  EvalRecord,
  | "id"
  | "models"
  | "baseline"
  | "rubric"
  | "samples"
  | "pass_threshold"
  | "judge_models"
  | "model_targets"
> &
  Partial<Pick<EvalRecord, "baseline_eval" | "gate">>;

/**
 * Aggregates per-sample outputs into combined scores and per-model
 * summaries: bootstrap 95% CI over task scores, unbiased pass@k, and a
 * paired bootstrap diff against the baseline (in-eval `baseline` or
 * external `baselineScores` from `baseline_eval`) over the tasks both
 * models answered. Outputs are added a page at a time in (task, model,
 * sample) order (`listScoreRows`), so memory is a few numbers per task,
 * not the outputs.
 */
export const createEvalAggregator = (
  evalRun: EvalRun,
  baselineScores?: ReadonlyMap<string, number>,
) => {
  const ks = [...new Set([1, evalRun.samples])];
  const totals = new Map<string, ModelTotals>(
    evalRun.models.map((m) => [
      m,
      {
        scores: [],
        diffs: [],
        passAtK: new Map(ks.map((k) => [k, 0])),
        scorerSums: new Map(),
        scorerCounts: new Map(),
        turnSum: 0,
        turnCount: 0,
        tokens: 0,
        cost: 0,
        errors: 0,
      },
    ]),
  );
  let task: number | null = null;
  let taskId: string | null = null;
  let cells = new Map<string, TaskCell>();
  let totalCost = 0;
  let count = 0;

  /** Folds the current task's cells into the models' totals. */
  const closeTask = () => {
    const scoreOf = (cell: TaskCell) =>
      round4(cell.samples.reduce((a, b) => a + b, 0) / cell.samples.length);
    const externalBase =
      baselineScores && taskId !== null
        ? baselineScores.get(taskId)
        : undefined;
    const baseCell =
      !baselineScores && evalRun.baseline && totals.has(evalRun.baseline)
        ? cells.get(evalRun.baseline)
        : undefined;
    const base =
      externalBase !== undefined
        ? externalBase
        : baseCell
          ? scoreOf(baseCell)
          : undefined;
    for (const [model, t] of totals) {
      const cell = cells.get(model);
      if (!cell) continue;
      const score = scoreOf(cell);
      t.scores.push(score);
      if (
        base !== undefined &&
        (baselineScores !== undefined || model !== evalRun.baseline)
      ) {
        t.diffs.push(score - base);
      }
      for (const k of ks) {
        const passes = cell.samples.map((s) => s >= evalRun.pass_threshold);
        t.passAtK.set(k, (t.passAtK.get(k) ?? 0) + computePassAtK(passes, k));
      }
      t.tokens += cell.tokens;
      t.cost += cell.cost;
      t.errors += cell.errors;
    }
    cells = new Map();
  };

  return {
    /** Adds the next outputs; returns each one's combined rubric score (0 for a failed generation). */
    add: (
      outputs: readonly EvalScoreRow[],
    ): Array<{ id: string; score: number }> =>
      outputs.map((output) => {
        if (output.task_index !== task) {
          closeTask();
          task = output.task_index;
          taskId = output.task_id;
        }
        const cell = cells.get(output.model) ?? {
          samples: [],
          tokens: 0,
          cost: 0,
          errors: 0,
        };
        cells.set(output.model, cell);

        const score = output.answered
          ? combineScores(evalRun.rubric, output.scores)
          : 0;
        const modelTotals = totals.get(output.model);
        if (modelTotals) {
          for (const [name, value] of Object.entries(output.scores)) {
            if (typeof value === "number" && Number.isFinite(value)) {
              modelTotals.scorerSums.set(
                name,
                (modelTotals.scorerSums.get(name) ?? 0) + value,
              );
              modelTotals.scorerCounts.set(
                name,
                (modelTotals.scorerCounts.get(name) ?? 0) + 1,
              );
            }
          }
          if (
            typeof output.turns === "number" &&
            Number.isFinite(output.turns)
          ) {
            modelTotals.turnSum += output.turns;
            modelTotals.turnCount += 1;
          }
        }
        cell.samples.push(score);
        cell.tokens += output.prompt_tokens + output.completion_tokens;
        cell.cost += output.cost_usd;
        if (output.error !== null) cell.errors += 1;
        totalCost += output.cost_usd;
        count += 1;

        return { id: output.id, score };
      }),

    finish: (): {
      summary: EvalModelSummary[];
      gate: EvalGateResult | null;
      totalCostUsd: number;
      generated: number;
    } => {
      closeTask();
      const summary = evalRun.models.map(
        (model, modelIndex): EvalModelSummary => {
          const t = totals.get(model) as ModelTotals;
          const tasks = t.scores.length;
          const ci = bootstrapMeanCI(t.scores, 42 + modelIndex);
          const passAtK: Record<string, number> = {};
          for (const k of ks) {
            passAtK[`pass@${k}`] =
              tasks > 0 ? round4((t.passAtK.get(k) ?? 0) / tasks) : 0;
          }
          const diff =
            t.diffs.length > 0
              ? bootstrapMeanCI(t.diffs, 1000 + modelIndex)
              : null;
          const priced =
            evalRun.model_targets[model] !== undefined &&
            evalRun.model_targets[model].price_per_million_tokens !== null;

          const byScorer: Record<string, number> = {};
          for (const [name, sum] of t.scorerSums) {
            const cnt = t.scorerCounts.get(name) ?? 0;
            if (cnt > 0) byScorer[name] = round4(sum / cnt);
          }

          return {
            model,
            overall: ci.mean,
            ci_low: ci.ci_low,
            ci_high: ci.ci_high,
            pass_at_k: passAtK,
            vs_baseline: diff && {
              delta: diff.mean,
              ci_low: diff.ci_low,
              ci_high: diff.ci_high,
            },
            tasks,
            errors: t.errors,
            tokens_per_task: tasks > 0 ? round4(t.tokens / tasks) : 0,
            cost_per_1k_tasks_usd:
              priced && tasks > 0 ? round4((t.cost / tasks) * 1000) : null,
            ...(Object.keys(byScorer).length > 0
              ? { by_scorer: byScorer }
              : {}),
            ...(t.turnCount > 0
              ? { mean_turns: round4(t.turnSum / t.turnCount) }
              : {}),
          };
        },
      );

      let gate: EvalGateResult | null = null;
      if (evalRun.gate) {
        const gatedModels =
          baselineScores !== undefined
            ? evalRun.models
            : evalRun.models.filter((m) => m !== evalRun.baseline);
        const byModel = new Map(summary.map((s) => [s.model, s]));
        let pairedTasks = gatedModels.length > 0 ? Number.POSITIVE_INFINITY : 0;
        let minDetectableDrop: number | null = null;
        for (const m of gatedModels) {
          const n = totals.get(m)?.diffs.length ?? 0;
          if (n < pairedTasks) pairedTasks = n;
          const vb = byModel.get(m)?.vs_baseline;
          if (vb) {
            const halfWidth = round4((vb.ci_high - vb.ci_low) / 2);
            minDetectableDrop =
              minDetectableDrop === null
                ? halfWidth
                : Math.max(minDetectableDrop, halfWidth);
          }
        }
        if (!Number.isFinite(pairedTasks)) pairedTasks = 0;

        const regressed: string[] = [];
        let passed: boolean | null = null;
        const minRequired =
          evalRun.gate.rule === "significant" ? MIN_GATE_PAIRED_TASKS : 1;
        if (pairedTasks >= minRequired && gatedModels.length > 0) {
          for (const m of gatedModels) {
            const vb = byModel.get(m)?.vs_baseline;
            if (!vb) continue;
            const bad =
              evalRun.gate.rule === "significant"
                ? vb.ci_high < -evalRun.gate.max_drop
                : vb.delta < -evalRun.gate.max_drop;
            if (bad) regressed.push(m);
          }
          passed = regressed.length === 0;
        }
        gate = {
          max_drop: evalRun.gate.max_drop,
          rule: evalRun.gate.rule,
          passed,
          regressed,
          paired_tasks: pairedTasks,
          min_detectable_drop: minDetectableDrop,
        };
      }

      return {
        summary,
        gate,
        totalCostUsd: Number(totalCost.toFixed(6)),
        generated: count,
      };
    },
  };
};
