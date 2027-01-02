// AUTO-GENERATED from spec/openapi.yaml by scripts/generate-sdks.mjs. DO NOT EDIT.
const rules: [boolean, RegExp][] = [
  [true, new RegExp("^(v1/artifact-imports|v1/artifacts|v1/base-models|v1/datasets|v1/environments|v1/evals|v1/imports|v1/projects|v1/runs|v1/trainers|v1/usage|v1/whoami|v1/workers)$")],
  [false, new RegExp("^(v1/evals/plan)$")],
  [true, new RegExp("^(v1/runs/counts)$")],
  [false, new RegExp("^(v1/runs/plan)$")],
  [true, new RegExp("^(v1/usage/summary|v1/artifact-imports/[A-Za-z0-9._~-]+|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?|v1/checkpoints/[A-Za-z0-9._~-]+|v1/datasets/[A-Za-z0-9._~-]+|v1/environments/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?|v1/evals/[A-Za-z0-9._~-]+|v1/imports/[A-Za-z0-9._~-]+|v1/media/[A-Za-z0-9._~-]+|v1/runs/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?/download|v1/artifacts/[A-Za-z0-9._~-]+((@|%40)[A-Za-z0-9._~-]+)?/download-url|v1/datasets/[A-Za-z0-9._~-]+/records|v1/datasets/[A-Za-z0-9._~-]+/versions|v1/device-checkpoints/[A-Za-z0-9._~-]+/download|v1/evals/[A-Za-z0-9._~-]+/failures|v1/evals/[A-Za-z0-9._~-]+/outputs|v1/evals/[A-Za-z0-9._~-]+/results|v1/runs/[A-Za-z0-9._~-]+/checkpoints|v1/runs/[A-Za-z0-9._~-]+/events|v1/runs/[A-Za-z0-9._~-]+/examples|v1/runs/[A-Za-z0-9._~-]+/metrics|v1/trainers/[A-Za-z0-9._~-]+/ops|v1/trainers/[A-Za-z0-9._~-]+/sessions|v1/trainers/[A-Za-z0-9._~-]+/snapshots)$")],
  [false, new RegExp("^(v1/trainers/[A-Za-z0-9._~-]+/ops/wait)$")],
  [true, new RegExp("^(v1/datasets/[A-Za-z0-9._~-]+/exports/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+/ops/[A-Za-z0-9._~-]+|v1/trainers/[A-Za-z0-9._~-]+/ops/[A-Za-z0-9._~-]+/stream|v1/trainers/[A-Za-z0-9._~-]+/sessions/[A-Za-z0-9._~-]+/trajectories)$")],
];

export const allowsLoginRedirect = (path: string): boolean =>
  rules.find(([, pattern]) => pattern.test(path))?.[0] ?? false;
