import type { EvalRubricItem } from "./contracts.js";

/**
 * The built-in benchmarks (`datasets.from_benchmark`): Hugging Face datasets
 * at a pinned revision, turned into chat records by the trainer
 * (`grad_trainer/benchmarks.py`), with the rubric that scores them. An eval
 * on a benchmark dataset without a rubric uses this one.
 */
interface Benchmark {
  repo: string;
  config: string;
  split: string;
  revision: string;
  rows: number;
  rubric: EvalRubricItem[];
}

const answer = (
  name: string,
  validator: "final_number" | "choice" | "math_equivalence" | "ifeval",
): EvalRubricItem[] => [{ name, kind: "validator", weight: 1, validator }];

export const BENCHMARKS = {
  gsm8k: {
    repo: "openai/gsm8k",
    config: "main",
    split: "test",
    revision: "740312add88f781978c0658806c59bc2815b9866",
    rows: 1319,
    rubric: answer("gsm8k_answer", "final_number"),
  },
  mmlu: {
    repo: "cais/mmlu",
    config: "all",
    split: "test",
    revision: "c30699e8356da336a370243923dbaf21066bb9fe",
    rows: 14042,
    rubric: answer("mmlu_answer", "choice"),
  },
  mmlu_pro: {
    repo: "TIGER-Lab/MMLU-Pro",
    config: "default",
    split: "test",
    revision: "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    rows: 12032,
    rubric: answer("mmlu_pro_answer", "choice"),
  },
  arc_challenge: {
    repo: "allenai/ai2_arc",
    config: "ARC-Challenge",
    split: "test",
    revision: "210d026faf9955653af8916fad021475a3f00453",
    rows: 1172,
    rubric: answer("arc_answer", "choice"),
  },
  arc_easy: {
    repo: "allenai/ai2_arc",
    config: "ARC-Easy",
    split: "test",
    revision: "210d026faf9955653af8916fad021475a3f00453",
    rows: 2376,
    rubric: answer("arc_easy_answer", "choice"),
  },
  hellaswag: {
    repo: "Rowan/hellaswag",
    config: "default",
    split: "validation",
    revision: "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    rows: 10042,
    rubric: answer("hellaswag_answer", "choice"),
  },
  winogrande: {
    repo: "allenai/winogrande",
    config: "winogrande_xl",
    split: "validation",
    revision: "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
    rows: 1267,
    rubric: answer("winogrande_answer", "choice"),
  },
  truthfulqa_mc1: {
    repo: "truthfulqa/truthful_qa",
    config: "multiple_choice",
    split: "validation",
    revision: "741b8276f2d1982aa3d5b832d3ee81ed3b896490",
    rows: 817,
    rubric: answer("truthfulqa_mc1_answer", "choice"),
  },
  boolq: {
    repo: "google/boolq",
    config: "default",
    split: "validation",
    revision: "35b264d03638db9f4ce671b711558bf7ff0f80d5",
    rows: 3270,
    rubric: answer("boolq_answer", "choice"),
  },
  openbookqa: {
    repo: "allenai/openbookqa",
    config: "main",
    split: "test",
    revision: "388097ea7776314e93a529163e0fea805b8a6454",
    rows: 500,
    rubric: answer("openbookqa_answer", "choice"),
  },
  commonsense_qa: {
    repo: "tau/commonsense_qa",
    config: "default",
    split: "validation",
    revision: "94630fe30dad47192a8546eb75f094926d47e155",
    rows: 1221,
    rubric: answer("commonsense_qa_answer", "choice"),
  },
  math500: {
    repo: "HuggingFaceH4/MATH-500",
    config: "default",
    split: "test",
    revision: "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    rows: 500,
    rubric: answer("math500_answer", "math_equivalence"),
  },
  ifeval: {
    repo: "google/IFEval",
    config: "default",
    split: "train",
    revision: "966cd89545d6b6acfd7638bc708b98261ca58e84",
    rows: 541,
    rubric: answer("ifeval_instructions", "ifeval"),
  },
} as const satisfies Record<string, Benchmark>;

type BenchmarkName = keyof typeof BENCHMARKS;

export const BENCHMARK_NAMES = Object.keys(BENCHMARKS) as [
  BenchmarkName,
  ...BenchmarkName[],
];

/** The `hf` import source a benchmark import runs as (the worker applies the transform). */
export const benchmarkSource = (
  name: BenchmarkName,
  limit: number | undefined,
): Record<string, unknown> => {
  const b = BENCHMARKS[name];

  return {
    kind: "hf",
    repo: b.repo,
    config: b.config,
    split: b.split,
    revision: b.revision,
    columns: {},
    benchmark: name,
    ...(limit !== undefined ? { limit } : {}),
  };
};

/** Dataset metadata a committed benchmark import sets: what it is and how to score it. */
export const benchmarkMetadata = (
  source: Record<string, unknown>,
): Record<string, unknown> | null => {
  const name = source.benchmark;
  if (typeof name !== "string" || !(name in BENCHMARKS)) return null;
  const b = BENCHMARKS[name as BenchmarkName];

  return {
    benchmark: {
      name,
      repo: b.repo,
      config: b.config,
      split: b.split,
      revision: b.revision,
    },
    rubric: b.rubric,
  };
};
