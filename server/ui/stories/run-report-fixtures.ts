// Router and decision run reports and held-out examples for stories and tests, shaped to the
// run-report contract (docs/RUN_REPORTS.md) as the server sends them (snake_case wire JSON).
// Deterministic: the same seed draws the same run.

type Wire = Record<string, unknown>;

const rng = (seed: number) => () => {
  seed = (seed * 1664525 + 1013904223) % 4294967296;
  return seed / 4294967296;
};

const round = (v: number, d = 4) => Math.round(v * 10 ** d) / 10 ** d;

export const ROUTER_CANDIDATES = ["claude-sonnet-5-5", "claude-opus-5-5"] as const;
export const ROUTER_FALLBACK = "claude-opus-5-5";
const PRICES: Record<string, number> = { "claude-sonnet-5-5": 0.012, "claude-opus-5-5": 0.06 };

const PROMPTS = [
  "Write a SQL query for monthly revenue by plan, excluding refunded invoices.",
  "Summarize this support thread in two sentences for the account manager.",
  "Refactor this React component so the list virtualizes past 1,000 rows.",
  "Translate the release notes below into German, keeping product names in English.",
  "Why does my Kubernetes pod restart with exit code 137 every few hours?",
  "Draft a polite reply declining the partnership, leaving the door open for next year.",
  "Prove that the sum of the first n odd numbers is n².",
  "Classify these 40 tickets by product area and list the three most common issues.",
  "Explain the difference between optimistic and pessimistic locking with an example.",
  "Plan a 3-day itinerary in Lisbon for a family with two kids under 10.",
  "Find the bug: the retry loop below never backs off after the first failure.",
  "Write unit tests for the date-range parser, covering DST transitions.",
];

const curve = (random: () => number, epochs: number, best: number, start: number, floor: number) =>
  Array.from({ length: epochs }, (_, i) => {
    const e = i + 1;
    const train = floor - 0.03 + (start - floor) * Math.exp(-e / 5) - e * 0.0009 + (random() - 0.5) * 0.004;
    const sel = floor + (start - floor) * Math.exp(-e / 5) + Math.max(0, e - best) * 0.0016 + (random() - 0.5) * 0.006;
    return { epoch: e, train_loss: round(train), selection_loss: round(sel) };
  });

const bins = (random: () => number, total: number, skew = 0.04): Wire[] =>
  Array.from({ length: 10 }, (_, i) => {
    const lo = i / 10;
    const mid = lo + 0.05;
    const count = Math.max(0, Math.round(total * (0.03 + 0.17 * mid * mid) * (0.8 + random() * 0.4)));
    return { lo: round(lo, 1), hi: round(lo + 0.1, 1), count, mean_predicted: count ? round(mid + (random() - 0.5) * 0.04) : null, mean_observed: count ? round(Math.min(1, Math.max(0, mid - skew + (random() - 0.5) * 0.08))) : null };
  });

// ------------------------------------------------------------ router

/** A finished router run's eval_report: §2 of the contract plus the shared core. */
export const routerEvalReport = (opts: { seed?: number; reportPrompts?: number } = {}): Wire => {
  const random = rng(opts.seed ?? 3);
  const report = opts.reportPrompts ?? 412;
  const lrs = [3e-4, 1e-3];
  const curves = [
    { lr: 3e-4, epochs: curve(random, 31, 23, 0.69, 0.47) },
    { lr: 1e-3, epochs: curve(random, 22, 14, 0.69, 0.452) },
  ];
  const frontier = Array.from({ length: 18 }, (_, i) => {
    const offload = round(i / 17, 3);
    const savings = round(offload * 0.8, 3);
    const quality = round(0.884 - 0.012 * offload - 0.11 * offload ** 4, 4);
    return { policy: "utility", lambda: round(4 - i * 0.22, 3), threshold: null, routed_quality: quality, quality_drop: round(0.884 - quality, 4), offload_rate: offload, cost_savings_pct: savings, routed_shares: { "claude-sonnet-5-5": offload, "claude-opus-5-5": round(1 - offload, 3) } };
  });
  return {
    metric_name: "eval_loss",
    metric_mode: "min",
    selected_step: 1,
    best_step: 1,
    final_step: 1,
    train_records: 4120,
    eval_records: 1030,
    eval_examples: report,
    selection_examples: 409,
    eval_loss: 0.4518,
    selection_eval_loss: 0.4466,
    candidates: [...ROUTER_CANDIDATES],
    fallback_model: ROUTER_FALLBACK,
    fallback_quality: 0.884,
    routes_any_traffic: true,
    pareto_summary: { policy: "utility", lambda: 1.36, target_max_drop: 0.02, routed_quality: 0.8705, quality_drop: 0.0135, quality_drop_ci95: [0.0042, 0.0198], offload_rate: 0.62, cost_savings_pct: 0.41, ece: 0.031, threshold: null, temperature: 1.08 },
    pareto_curve: frontier,
    candidate_breakdown: {
      "claude-sonnet-5-5": { routed_share: 0.62, routed_count: Math.round(report * 0.62), mean_quality: 0.861, routed_quality: 0.902, mean_cost_usd: PRICES["claude-sonnet-5-5"], mean_predicted_prob: 0.853, temperature: 1.11, ece: 0.034 },
      "claude-opus-5-5": { routed_share: 0.38, routed_count: Math.round(report * 0.38), mean_quality: 0.884, routed_quality: 0.826, mean_cost_usd: PRICES["claude-opus-5-5"], mean_predicted_prob: 0.879, temperature: 1.05, ece: 0.029 },
    },
    baselines: {
      fallback: { quality: 0.884, mean_cost_usd: 0.06 },
      router: { quality: 0.8705, mean_cost_usd: 0.0354, quality_drop: 0.0135, offload_rate: 0.62, cost_savings_pct: 0.41 },
      oracle: { quality: 0.912, mean_cost_usd: 0.0238, quality_drop: -0.028, offload_rate: 0.75, cost_savings_pct: 0.603 },
    },
    truncation_stats: { total_prompts: 5150, truncated_prompts: 37, truncated_pct: 0.0072, p50_tokens: 812, p95_tokens: 5230, max_tokens: 21480 },
    head_fit: { head_lr: 1e-3, head_best_epoch: 14, head_epochs_run: 22, head_selection_bce: 0.4466, head_fit_seconds: 3.1 },
    router: {
      version: 1,
      backbone: { model: "qwen/qwen3.5-2b", revision: "15852e8c16360a2fea060d615a32b45270f8a8fc", layer: 12, frozen: true, max_seq_len: 8192 },
      head: { kind: "mlp", hidden: 256, activation: "gelu_erf", layer_norm_eps: 1e-5 },
      data: { records: 5172, prompts: { train: 3296, selection: 409, report }, skipped: { no_prompt: 0, unscored: 18, not_a_candidate: 4 }, masked_pairs: 141, complete_report_prompts: report - 9 },
      training: { lr_grid: lrs, lr: 1e-3, best_epoch: 14, epochs_run: 22, max_epochs: 100, patience: 8, early_stopped: true, curves },
      calibration: { all: bins(random, report * 2), candidates: Object.fromEntries(ROUTER_CANDIDATES.map((m) => [m, bins(random, report)])) },
    },
    warnings: [],
  };
};

/** `count` held-out router examples with labels and predictions. */
export const routerExamples = (count: number, seed = 5): Wire[] => {
  const random = rng(seed);
  return Array.from({ length: count }, (_, i) => {
    const hard = random();
    const sonnet = random() < 0.2 && i % 7 === 3 ? null : hard > 0.75 ? (random() < 0.45 ? 1 : 0) : random() < 0.92 ? 1 : 0;
    const opus = hard > 0.75 ? (random() < 0.8 ? 1 : 0) : random() < 0.94 ? 1 : 0;
    const pS = round(Math.min(0.99, Math.max(0.02, (hard > 0.75 ? 0.45 : 0.9) + (random() - 0.5) * 0.25)), 3);
    const pO = round(Math.min(0.99, Math.max(0.05, (hard > 0.75 ? 0.78 : 0.93) + (random() - 0.5) * 0.15)), 3);
    const pick = pS - 0.012 * 4 >= pO - 0.06 * 4 + 0.08 ? "claude-sonnet-5-5" : pS > 0.8 ? "claude-sonnet-5-5" : ROUTER_FALLBACK;
    const scores: Record<string, number> = { "claude-opus-5-5": opus };
    if (sonnet !== null) scores["claude-sonnet-5-5"] = sonnet;
    const complete = sonnet !== null;
    const oracle = complete ? (sonnet! >= opus ? "claude-sonnet-5-5" : ROUTER_FALLBACK) : null;
    const prompt = PROMPTS[i % PROMPTS.length]!;
    return {
      id: `e${i}`,
      record_id: `rec_${(0x3a00 + i * 37).toString(16)}`,
      session_id: null,
      fold: "report",
      messages: [
        ...(i % 3 === 0 ? [{ role: "system", content: "You are a careful senior engineer. Answer concisely." }] : []),
        { role: "user", content: i % 11 === 5 ? `${prompt}\n\n${"Context line from the attached document. ".repeat(60)}` : prompt },
      ],
      truncated: i % 11 === 5,
      router: {
        scores,
        probabilities: { "claude-sonnet-5-5": pS, "claude-opus-5-5": pO },
        pick,
        oracle,
        quality_kept: complete ? scores[pick]! >= opus : pick === ROUTER_FALLBACK ? true : null,
        cheaper: pick !== ROUTER_FALLBACK,
      },
      decision: null,
    };
  });
};

// ------------------------------------------------------------ decision

export const DECISION_QUESTIONS: Record<string, { type: "noul" | "choice" | "score"; text: string; options: string[]; option_text?: Record<string, string> }> = {
  escalate: { type: "noul", text: "Does this ticket need a human right now?", options: ["true", "false"] },
  category: { type: "choice", text: "Which team should handle it?", options: ["billing", "technical", "account"], option_text: { billing: "Charges, refunds, invoices", technical: "Something is broken", account: "Login, access, settings" } },
  urgency: { type: "score", text: "How urgent is it?", options: ["1", "2", "3", "4", "5"] },
};

const TICKETS = [
  "I was charged twice for the November invoice. Please refund the duplicate.",
  "The export button returns a 500 error since this morning; our month-end close is blocked.",
  "How do I add a second admin to our workspace?",
  "SSO login loops back to the sign-in page for everyone in our org.",
  "Can you send a copy of last year's invoices with our VAT number on them?",
  "The API is returning 429s even though we're well below our plan's limit.",
  "Please delete my account and all associated data.",
  "Dashboard charts load slowly when the date range is over 90 days.",
];

const confusion = (random: () => number, labels: string[], n: number, acc: number) => {
  const matrix = labels.map(() => labels.map(() => 0));
  for (let k = 0; k < n; k++) {
    const t = Math.floor(random() * labels.length);
    const p = random() < acc ? t : Math.floor(random() * labels.length);
    matrix[t]![p]! += 1;
  }
  return { labels, matrix };
};

/** A finished decision run's eval_report: §3 of the contract plus #63's per-question heads. */
export const decisionEvalReport = (opts: { seed?: number } = {}): Wire => {
  const random = rng(opts.seed ?? 9);
  const questions: Wire = {};
  const heads: Wire = {};
  for (const [name, q] of Object.entries(DECISION_QUESTIONS)) {
    const n = name === "urgency" ? 540 : 720;
    const report = Math.round(n * 0.12);
    const labels = q.type === "noul" ? ["true", "false"] : q.options;
    const share = labels.map((_, i) => (q.type === "score" ? [0.1, 0.25, 0.35, 0.2, 0.1][i]! : q.type === "noul" ? [0.28, 0.72][i]! : [0.45, 0.35, 0.2][i]!));
    const counts = (total: number) => Object.fromEntries(labels.map((l, i) => [l, Math.round(total * share[i]!)]));
    const acc = q.type === "noul" ? 0.91 : q.type === "choice" ? 0.87 : 0.62;
    const zeroShot = q.type === "noul" ? 0.81 : q.type === "choice" ? 0.74 : 0.41;
    const curves = ["residual", "cold"].flatMap((init) =>
      [3e-4, 1e-3].map((lr) => {
        const start = init === "residual" ? 0.58 : 1.1;
        const epochs = [{ epoch: 0, train_loss: round(start + 0.02), selection_loss: round(start) }, ...curve(random, init === "residual" ? 24 : 30, init === "residual" ? 12 : 18, start, init === "residual" ? 0.31 : 0.36)];
        return { init, lr, epochs };
      }),
    );
    questions[name] = {
      type: q.type,
      text: q.text,
      options: q.options,
      ...(q.option_text ? { option_text: q.option_text } : {}),
      examples: { train: n, selection: report, report },
      labels: { train: counts(n), report: counts(report) },
      training: { init: "residual", lr: 1e-3, best_epoch: 12, epochs_run: 24, patience: 12, early_stopped: true, zero_shot_selection_loss: 0.58, selection_loss: 0.31, curves },
      calibration: bins(random, report, 0.02),
    };
    const cm = confusion(random, labels, report, acc);
    heads[name] = {
      type: q.type,
      examples: report,
      accuracy: acc,
      ece: round(0.02 + random() * 0.03, 3),
      temperature: round(0.9 + random() * 0.3, 3),
      nll: round(0.3 + random() * 0.2, 3),
      init: "residual",
      lr: 1e-3,
      ...(q.type === "noul" ? { brier: 0.071, auroc: 0.947 } : { macro_f1: round(acc - 0.03, 3), confusion_matrix: cm, per_option: Object.fromEntries(labels.map((l, i) => [l, { precision: round(acc - 0.05 + random() * 0.1, 3), recall: round(acc - 0.05 + random() * 0.1, 3), f1: round(acc - 0.04 + random() * 0.08, 3), support: cm.matrix[i]!.reduce((a, b) => a + b, 0) }])) }),
      ...(q.type === "score" ? { mae: 0.41, qwk: 0.78 } : {}),
      zero_shot: { accuracy: zeroShot, ...(q.type === "noul" ? { auroc: 0.88 } : { macro_f1: round(zeroShot - 0.05, 3) }) },
    };
  }
  return {
    metric_name: "eval_loss",
    metric_mode: "min",
    selected_step: 1,
    best_step: 1,
    final_step: 1,
    train_records: 720,
    eval_records: 180,
    eval_examples: 86,
    selection_examples: 88,
    eval_loss: 0.334,
    ece: 0.031,
    heads,
    decision: {
      version: 1,
      backbone: { model: "gradiated/linden-1", revision: "eba925a94f6308f486334be5669399bd620f8fce", serving_revision: "ca21f84254e58d108e49747deefe08ceb3dfe939", frozen: true, max_seq_len: 8192 },
      head: { kind: "residual_mlp", hidden: 256 },
      data: { records: 906, skipped: { unanswered: 4, too_long: 2 } },
      questions,
    },
    warnings: [],
  };
};

export const decisionExamples = (count: number, seed = 13): Wire[] => {
  const random = rng(seed);
  return Array.from({ length: count }, (_, i) => {
    const answers: Wire = {};
    for (const [name, q] of Object.entries(DECISION_QUESTIONS)) {
      if (name === "urgency" && i % 4 === 3) continue;
      const labels = q.type === "noul" ? ["true", "false"] : q.options;
      const gold = Math.floor(random() * labels.length);
      const right = random() < (q.type === "score" ? 0.65 : 0.88);
      const pred = right ? gold : (gold + 1) % labels.length;
      const conf = round(right ? 0.6 + random() * 0.38 : 0.4 + random() * 0.3, 3);
      const probs = Object.fromEntries(labels.map((l, k) => [l, round(k === pred ? conf : (1 - conf) / (labels.length - 1), 3)]));
      const value = (k: number) => (q.type === "noul" ? labels[k] === "true" : labels[k]!);
      answers[name] = { gold: value(gold), predicted: value(pred), probabilities: probs, confidence: conf, correct: right, ...(q.type === "score" ? { expected: round(labels.reduce((s, _, k) => s + k * probs[labels[k]!]!, 0), 3) } : {}) };
    }
    return {
      id: `d${i}`,
      record_id: `rec_t${(0x900 + i * 13).toString(16)}`,
      session_id: null,
      fold: "report",
      messages: [{ role: "user", content: TICKETS[i % TICKETS.length]! }],
      truncated: false,
      router: null,
      decision: { answers },
    };
  });
};

// ------------------------------------------------------------ the examples endpoint

/** `GET /v1/runs/{id}/examples` over a fixed list, filtered like the server (services/run-examples.ts). */
export const examplesPage = (runId: string, all: Wire[] | null, url: URL, fallback: string | null): Wire => {
  if (!all) return { run_id: runId, available: false, total: 0, data: [], next_cursor: null };
  const q = url.searchParams.get("q")?.toLowerCase();
  const filter = url.searchParams.get("filter");
  const question = url.searchParams.get("question");
  const cls = url.searchParams.get("class");
  const limit = Number(url.searchParams.get("limit") ?? 50);
  const start = Number(url.searchParams.get("cursor") ?? 0);
  type Ans = { gold: unknown; correct: boolean; confidence: number };
  const matching = all.filter((e) => {
    const messages = e.messages as { content: string }[];
    if (q && !messages.some((m) => m.content.toLowerCase().includes(q)) && !String(e.record_id ?? "").toLowerCase().includes(q)) return false;
    const r = e.router as { pick: string; oracle: string | null; quality_kept: boolean | null } | null;
    const answers = ((e.decision as { answers: Record<string, Ans> } | null)?.answers ?? {}) as Record<string, Ans>;
    if (question || cls || filter === "wrong" || filter === "low_confidence") {
      const picked = question ? (answers[question] ? [answers[question]] : []) : Object.values(answers);
      if (!picked.length) return false;
      if (cls && !picked.some((a) => String(a.gold) === cls)) return false;
      if (filter === "wrong") return picked.some((a) => !a.correct);
      if (filter === "low_confidence") return picked.some((a) => a.confidence < 0.6);
      return true;
    }
    if (!filter) return true;
    if (!r) return false;
    if (filter === "disagree") return r.oracle !== null && r.pick !== r.oracle;
    if (filter === "cheap") return r.pick !== fallback;
    if (filter === "strong") return r.pick === fallback;
    if (filter === "quality_lost") return r.quality_kept === false;
    return false;
  });
  const data = matching.slice(start, start + limit);
  return { run_id: runId, available: true, total: matching.length, data, next_cursor: start + data.length < matching.length ? String(start + data.length) : null };
};
