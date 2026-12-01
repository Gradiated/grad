import path from "node:path";
import type { z } from "@hono/zod-openapi";

import type {
  ChatMessage,
  EvalOutputInputSchema,
  EvalTrajectory,
  RemoteEnvironmentOptions,
  TrainerJob,
} from "../contracts.js";
import { errorMessage } from "../errors.js";
import {
  extractRuntimeTasks,
  packTarGz,
  type RuntimeEnvironmentTask,
} from "../services/environment-archive.js";
import { InferenceOutage } from "../services/evals/inference.js";
import {
  renderTrajectoryTranscript,
  scoreOutput,
  type ScoringContext,
} from "../services/evals/scoring.js";
import type { ChatCompletionClient } from "../services/evals/types.js";

type EvalJob = NonNullable<TrainerJob["eval"]>;
type OutputInput = z.input<typeof EvalOutputInputSchema>;

const MAX_TOOL_OUTPUT_CHARS = 16_384;
const DEFAULT_MAX_TURNS = 20;
const DEFAULT_SEARCH_EXCLUDES = [
  "node_modules",
  ".git",
  "dist",
  "build",
  ".next",
  "coverage",
  ".venv",
  "__pycache__",
] as const;

export interface SandboxdConfig {
  baseUrl: string;
  token?: string | undefined;
  fetchImpl?: typeof fetch | undefined;
}

interface SandboxExecResult {
  exit_code: number;
  stdout: string;
  stderr: string;
  duration_s: number;
  timed_out: boolean;
}

interface SandboxClient {
  create(body: Record<string, unknown>): Promise<{ id: string }>;
  exec(
    sandboxId: string,
    body: {
      command: string | string[];
      cwd?: string | undefined;
      env?: Record<string, string> | undefined;
      timeout_s?: number | undefined;
    },
  ): Promise<SandboxExecResult>;
  uploadArchive(
    sandboxId: string,
    dest: string,
    tarGzBytes: Uint8Array,
  ): Promise<void>;
  readFile(sandboxId: string, filePath: string): Promise<Uint8Array | null>;
  writeFile(
    sandboxId: string,
    filePath: string,
    data: Uint8Array,
  ): Promise<void>;
  createProxy(
    sandboxId: string,
    body: { target_url: string; token?: string | undefined },
  ): Promise<{ sandbox_url: string }>;
  delete(sandboxId: string): Promise<void>;
}

const createSandboxClient = (
  config: SandboxdConfig,
  workspaceId?: string | undefined,
): SandboxClient => {
  const baseUrl = config.baseUrl.trim().replace(/\/+$/, "");
  const fetchImpl = config.fetchImpl ?? globalThis.fetch;

  const baseHeaders = (): Record<string, string> => ({
    ...(config.token ? { Authorization: `Bearer ${config.token}` } : {}),
    ...(workspaceId ? { "X-Grad-Workspace": workspaceId } : {}),
  });

  const request = async (
    method: string,
    urlPath: string,
    init: {
      body?: BodyInit | undefined;
      headers?: Record<string, string> | undefined;
      allow404?: boolean | undefined;
      timeoutMs?: number | undefined;
    } = {},
  ): Promise<Response> => {
    const res = await fetchImpl(`${baseUrl}${urlPath}`, {
      method,
      headers: { ...baseHeaders(), ...init.headers },
      ...(init.body !== undefined ? { body: init.body } : {}),
      signal: AbortSignal.timeout(init.timeoutMs ?? 300_000),
    });
    if (init.allow404 && res.status === 404) return res;
    if (!res.ok) {
      const detail = (await res.text().catch(() => "")).slice(0, 400);
      throw new Error(
        `grad-sandboxd ${method} ${urlPath} failed (HTTP ${res.status}): ${detail}`,
      );
    }

    return res;
  };

  return {
    create: async (body) => {
      const res = await request("POST", "/v1/sandboxes", {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const json = (await res.json()) as { id?: unknown };
      if (typeof json.id !== "string" || !json.id) {
        throw new Error("grad-sandboxd POST /v1/sandboxes returned no id.");
      }

      return { id: json.id };
    },

    exec: async (sandboxId, body) => {
      const res = await request(
        "POST",
        `/v1/sandboxes/${encodeURIComponent(sandboxId)}/exec`,
        {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          timeoutMs: Math.max(60_000, ((body.timeout_s ?? 60) + 30) * 1000),
        },
      );

      return (await res.json()) as SandboxExecResult;
    },

    uploadArchive: async (sandboxId, dest, tarGzBytes) => {
      await request(
        "POST",
        `/v1/sandboxes/${encodeURIComponent(sandboxId)}/archive/upload?dest=${encodeURIComponent(dest)}`,
        {
          headers: { "Content-Type": "application/gzip" },
          body: Buffer.from(tarGzBytes),
        },
      );
    },

    readFile: async (sandboxId, filePath) => {
      const res = await request(
        "GET",
        `/v1/sandboxes/${encodeURIComponent(sandboxId)}/files?path=${encodeURIComponent(filePath)}`,
        { allow404: true },
      );
      if (res.status === 404) return null;

      return new Uint8Array(await res.arrayBuffer());
    },

    writeFile: async (sandboxId, filePath, data) => {
      await request(
        "PUT",
        `/v1/sandboxes/${encodeURIComponent(sandboxId)}/files?path=${encodeURIComponent(filePath)}`,
        {
          headers: { "Content-Type": "application/octet-stream" },
          body: Buffer.from(data),
        },
      );
    },

    createProxy: async (sandboxId, body) => {
      const res = await request(
        "POST",
        `/v1/sandboxes/${encodeURIComponent(sandboxId)}/proxy`,
        {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
      );
      const json = (await res.json()) as { sandbox_url?: unknown };
      if (typeof json.sandbox_url !== "string" || !json.sandbox_url) {
        throw new Error(
          `grad-sandboxd POST /v1/sandboxes/${sandboxId}/proxy returned no sandbox_url.`,
        );
      }

      return { sandbox_url: json.sandbox_url };
    },

    delete: async (sandboxId) => {
      await request(
        "DELETE",
        `/v1/sandboxes/${encodeURIComponent(sandboxId)}`,
        { allow404: true, timeoutMs: 30_000 },
      );
    },
  };
};

const BASH_TOOL: Record<string, unknown> = {
  type: "function",
  function: {
    name: "bash",
    description: "Run a shell command inside the sandbox.",
    parameters: {
      type: "object",
      properties: {
        command: { type: "string", description: "Shell command to run." },
        timeout_s: {
          type: "number",
          description: "Optional command timeout in seconds.",
        },
      },
      required: ["command"],
    },
  },
};

const CODING_TOOLS: ReadonlyArray<Record<string, unknown>> = [
  BASH_TOOL,
  {
    type: "function",
    function: {
      name: "read_file",
      description:
        "Read up to limit lines starting at 1-indexed line offset from a file in the sandbox.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "Path to the file to read." },
          offset: {
            type: "integer",
            description: "1-indexed starting line number (default 1).",
          },
          limit: {
            type: "integer",
            description: "Maximum number of lines to return (default 200).",
          },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "write_file",
      description: "Write UTF-8 text content to a file inside the sandbox.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "Path to the file to write." },
          content: { type: "string", description: "Full file contents." },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "edit_file",
      description:
        "Replace one exact occurrence of old_string with new_string in a file.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "Path to the file to edit." },
          old_string: { type: "string", description: "Exact text to replace." },
          new_string: { type: "string", description: "Replacement text." },
        },
        required: ["path", "old_string", "new_string"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "list_files",
      description: "List files in a directory inside the sandbox.",
      parameters: {
        type: "object",
        properties: {
          path: {
            type: "string",
            description: "Directory path (defaults to workdir).",
          },
        },
      },
    },
  },
  {
    type: "function",
    function: {
      name: "grep",
      description: "Search for a text pattern across files in the sandbox.",
      parameters: {
        type: "object",
        properties: {
          pattern: { type: "string", description: "Search pattern." },
          path: {
            type: "string",
            description: "Directory or file path (defaults to workdir).",
          },
        },
        required: ["pattern"],
      },
    },
  },
];

const resolveSandboxPath = (workdir: string, rawPath: string): string => {
  const trimmed = rawPath.trim();
  if (!trimmed) return workdir;

  return trimmed.startsWith("/")
    ? path.posix.normalize(trimmed)
    : path.posix.normalize(`${workdir}/${trimmed}`);
};

export const truncateToolOutput = (
  text: string,
  max = MAX_TOOL_OUTPUT_CHARS,
): string => {
  if (text.length <= max) return text;
  const half = Math.max(64, Math.floor(max / 2) - 40);
  const omitted = text.length - 2 * half;

  return `${text.slice(0, half)}\n... [${omitted} characters omitted] ...\n${text.slice(-half)}`;
};

const truncate = truncateToolOutput;

const shellQuote = (value: string): string =>
  `'${value.replace(/'/g, "'\\''")}'`;

const executeToolCall = async (
  sandbox: SandboxClient,
  sandboxId: string,
  workdir: string,
  name: string,
  rawArgs: string,
): Promise<string> => {
  let args: Record<string, unknown>;
  try {
    const parsed = JSON.parse(rawArgs || "{}") as unknown;
    args =
      parsed && typeof parsed === "object" && !Array.isArray(parsed)
        ? (parsed as Record<string, unknown>)
        : {};
  } catch {
    return `Error: invalid JSON arguments for tool '${name}'.`;
  }

  try {
    if (name === "bash") {
      const command = typeof args.command === "string" ? args.command : "";
      if (!command.trim()) return "Error: command must be a non-empty string.";
      const timeoutS =
        typeof args.timeout_s === "number" && args.timeout_s > 0
          ? Math.min(300, args.timeout_s)
          : 60;
      const res = await sandbox.exec(sandboxId, {
        command,
        cwd: workdir,
        timeout_s: timeoutS,
      });
      const combined = [res.stdout, res.stderr].filter(Boolean).join("\n");

      return truncate(
        `exit_code=${res.exit_code}${res.timed_out ? " (timed_out)" : ""}\n${combined}`.trim(),
      );
    }

    if (name === "read_file") {
      const target = resolveSandboxPath(workdir, String(args.path ?? ""));
      const bytes = await sandbox.readFile(sandboxId, target);
      if (bytes === null) return `Error: file not found: ${target}`;
      const text = Buffer.from(bytes).toString("utf8");
      const lines =
        text === "" ? [] : text.replace(/\r?\n$/, "").split(/\r?\n/);
      const total = lines.length;
      const rawOffset =
        typeof args.offset === "number" && Number.isFinite(args.offset)
          ? Math.trunc(args.offset)
          : 1;
      const rawLimit =
        typeof args.limit === "number" && Number.isFinite(args.limit)
          ? Math.trunc(args.limit)
          : 200;
      const start = Math.max(1, rawOffset);
      const count = Math.max(1, rawLimit);
      const end = start + count - 1;
      const slice = lines.slice(start - 1, end);
      let body = slice.map((line, i) => `${start + i}: ${line}`).join("\n");
      if (end < total) {
        body += `\n... (${total - end} more lines; total ${total} lines)`;
      }

      return truncate(body || "(empty file)");
    }

    if (name === "write_file") {
      const target = resolveSandboxPath(workdir, String(args.path ?? ""));
      const content = String(args.content ?? "");
      await sandbox.writeFile(sandboxId, target, Buffer.from(content, "utf8"));

      return `Wrote ${Buffer.byteLength(content, "utf8")} bytes to ${target}.`;
    }

    if (name === "edit_file") {
      const target = resolveSandboxPath(workdir, String(args.path ?? ""));
      const oldStr = String(args.old_string ?? "");
      const newStr = String(args.new_string ?? "");
      if (!oldStr) {
        return "Error: old_string must be non-empty.";
      }
      const bytes = await sandbox.readFile(sandboxId, target);
      if (bytes === null) return `Error: file not found: ${target}`;
      const existing = Buffer.from(bytes).toString("utf8");
      const occurrences = existing.split(oldStr).length - 1;
      if (occurrences === 0) {
        return `Error: old_string not found in ${target}.`;
      }
      if (occurrences > 1) {
        return `Error: old_string matched ${occurrences} times in ${target}; include more surrounding context.`;
      }
      const next = existing.replace(oldStr, () => newStr);
      await sandbox.writeFile(sandboxId, target, Buffer.from(next, "utf8"));

      return `Updated ${target} (1 replacement).`;
    }

    if (name === "list_files") {
      const target = resolveSandboxPath(
        workdir,
        typeof args.path === "string" ? args.path : workdir,
      );
      const pruneExpr = DEFAULT_SEARCH_EXCLUDES.map(
        (d) => `-name ${shellQuote(d)}`,
      ).join(" -o ");
      const res = await sandbox.exec(sandboxId, {
        command: `find ${shellQuote(target)} -maxdepth 3 \\( ${pruneExpr} \\) -prune -o -not -path '*/.*' -print 2>/dev/null | sort | head -n 200`,
        cwd: workdir,
        timeout_s: 30,
      });

      return truncate(res.stdout || res.stderr || "(empty)");
    }

    if (name === "grep") {
      const pattern = String(args.pattern ?? "");
      if (!pattern) return "Error: pattern must be non-empty.";
      const target = resolveSandboxPath(
        workdir,
        typeof args.path === "string" ? args.path : workdir,
      );
      const excludeFlags = DEFAULT_SEARCH_EXCLUDES.map(
        (d) => `--exclude-dir=${shellQuote(d)}`,
      ).join(" ");
      const res = await sandbox.exec(sandboxId, {
        command: `grep -rn --binary-files=without-match -E ${excludeFlags} -- ${shellQuote(pattern)} ${shellQuote(target)} 2>/dev/null | head -n 200`,
        cwd: workdir,
        timeout_s: 30,
      });

      return truncate(res.stdout || "(no matches)");
    }

    return `Error: unknown tool '${name}'.`;
  } catch (error) {
    return `Error executing '${name}': ${errorMessage(error)}`;
  }
};

const coerceScoreValue = (value: unknown): number | null => {
  if (typeof value === "boolean") return value ? 1 : 0;
  if (
    typeof value === "number" &&
    Number.isFinite(value) &&
    value >= 0 &&
    value <= 1
  ) {
    return value;
  }

  return null;
};

/**
 * Strict `reward.json` parser matching Python SDK `parse_reward_json`:
 * - Bare scalar in `[0, 1]` (or boolean) -> `{ reward, scores: { reward } }`.
 * - Object with `reward` (scalar in `[0, 1]`) and/or `scores` (`{ [name]: number in [0, 1] }`):
 *   `metadata`, `metrics`, and arbitrary sibling counters (e.g. `tests_passed`, `tests_failed`,
 *   `tests_total`, durations) are NEVER flattened or clamped into `scores`.
 */
export const parseRewardJson = (
  parsed: unknown,
): { reward: number; scores: Record<string, number> } | null => {
  const scalar = coerceScoreValue(parsed);
  if (scalar !== null) {
    return { reward: scalar, scores: { reward: scalar } };
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return null;
  }

  const obj = parsed as Record<string, unknown>;
  const hasReward = Object.prototype.hasOwnProperty.call(obj, "reward");
  const hasScores = Object.prototype.hasOwnProperty.call(obj, "scores");
  if (!hasReward && !hasScores) {
    return null;
  }

  const scores: Record<string, number> = {};
  if (
    obj.scores &&
    typeof obj.scores === "object" &&
    !Array.isArray(obj.scores)
  ) {
    for (const [key, val] of Object.entries(
      obj.scores as Record<string, unknown>,
    )) {
      const coerced = coerceScoreValue(val);
      if (coerced !== null) {
        scores[key] = coerced;
      }
    }
  }

  const topReward = hasReward ? coerceScoreValue(obj.reward) : null;
  if (topReward !== null) {
    scores.reward = topReward;
  }

  const entries = Object.values(scores);
  if (entries.length === 0) {
    return null;
  }

  const reward =
    scores.reward !== undefined
      ? scores.reward
      : entries.reduce((a, b) => a + b, 0) / entries.length;
  scores.reward = reward;

  return { reward, scores };
};

const parseVerifierReward = async (
  sandbox: SandboxClient,
  sandboxId: string,
  exitCode: number,
): Promise<{ reward: number; scores: Record<string, number> }> => {
  const jsonBytes = await sandbox.readFile(
    sandboxId,
    "/logs/verifier/reward.json",
  );
  if (jsonBytes !== null) {
    try {
      const parsed = JSON.parse(
        Buffer.from(jsonBytes).toString("utf8"),
      ) as unknown;
      const strict = parseRewardJson(parsed);
      if (strict !== null) return strict;
    } catch {
      // Fall through to reward.txt / exit code.
    }
  }

  const txtBytes = await sandbox.readFile(
    sandboxId,
    "/logs/verifier/reward.txt",
  );
  if (txtBytes !== null) {
    const firstLine =
      Buffer.from(txtBytes).toString("utf8").trim().split(/\r?\n/, 1)[0] ?? "";
    const num = Number.parseFloat(firstLine.trim());
    if (Number.isFinite(num) && num >= 0 && num <= 1) {
      return { reward: num, scores: { reward: num } };
    }
  }

  const reward = exitCode === 0 ? 1 : 0;

  return { reward, scores: { reward } };
};

const buildCreateSandboxPayload = async (
  ev: EvalJob,
  task: RuntimeEnvironmentTask,
  model: string,
  taskIndex: number,
  sampleIndex: number,
  envOptions: RemoteEnvironmentOptions | null | undefined,
): Promise<Record<string, unknown>> => {
  const effectiveTimeout =
    envOptions?.timeout_s ??
    Math.max(task.agentTimeoutS + task.verifierTimeoutS, 60);

  const spec: Record<string, unknown> = {
    cpu: task.cpus,
    memory_mb: task.memoryMb,
    disk_mb: task.diskMb,
    ...(task.shmSizeMb !== null ? { shm_size_mb: task.shmSizeMb } : {}),
    gpu: task.gpu,
    network: task.network,
    egress_allowlist: task.egressAllowlist,
    env: task.env,
    workdir: task.workdir,
    timeout_s: effectiveTimeout,
    labels: {
      grad_eval_id: ev.id,
      grad_task: task.name,
    },
  };

  if (task.image) {
    spec.image = task.image;
  } else if (task.requiresCompose && task.composeYaml !== null) {
    spec.compose_yaml = task.composeYaml;
    if (task.environmentFiles.size > 0) {
      spec.compose_files_tar_b64 = (
        await packTarGz(task.environmentFiles, task.environmentFileModes)
      ).toString("base64");
    }
    if (task.primaryService) {
      spec.primary_service = task.primaryService;
    }
  } else if (task.environmentFiles.size > 0) {
    spec.dockerfile_tar_b64 = (
      await packTarGz(task.environmentFiles, task.environmentFileModes)
    ).toString("base64");
    if (task.dockerfilePath && task.dockerfilePath !== "Dockerfile") {
      spec.dockerfile_path = task.dockerfilePath;
    }
  } else {
    spec.image = "python:3.12-slim";
  }

  return {
    spec,
    driver: envOptions?.driver ?? "auto",
    ttl_s: effectiveTimeout + 120,
    rollout_id: `${ev.id}:${model}:${taskIndex}:${sampleIndex}`,
  };
};

export interface RemoteEnvRolloutInput {
  ev: EvalJob;
  task: RuntimeEnvironmentTask;
  taskIndex: number;
  model: string;
  sampleIndex: number;
  sandboxd: SandboxdConfig;
  modelClient: ChatCompletionClient;
  scoringCtx: ScoringContext;
  halted: () => boolean;
}

/**
 * Downloads and parses a remote environment bundle from its presigned URL.
 */
export const loadRemoteEnvironmentTasks = async (
  bundleUrl: string,
  options: {
    name: string;
    defaultSpec?: Record<string, unknown> | undefined;
    limit?: number | null | undefined;
    fetchImpl?: typeof fetch | undefined;
  },
): Promise<RuntimeEnvironmentTask[]> => {
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const res = await fetchImpl(bundleUrl, {
    signal: AbortSignal.timeout(120_000),
  });
  if (!res.ok) {
    throw new Error(
      `Failed to download environment bundle (HTTP ${res.status}).`,
    );
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  const tasks = await extractRuntimeTasks(bytes, {
    name: options.name,
    defaultSpec: options.defaultSpec,
  });

  return options.limit !== undefined && options.limit !== null
    ? tasks.slice(0, options.limit)
    : tasks;
};

/**
 * Executes a single `(model, task, sample)` rollout against `grad-sandboxd`:
 * 1. Provisions a sandbox strictly from `environment/` (excluding `tests/` and `solution/`).
 * 2. Runs the multi-turn agent tool loop (or `harness_cmd`) against `GRAD_INFERENCE_BASE_URL`.
 * 3. Only AFTER rollout completion, uploads `tests/` to `/tests`, runs `/tests/test.sh`,
 *    and reads `/logs/verifier/reward.json` (fallback `reward.txt`, then exit code).
 * 4. Always destroys the sandbox in `finally`.
 */
export const runRemoteEnvRollout = async (
  input: RemoteEnvRolloutInput,
): Promise<OutputInput> => {
  const {
    ev,
    task,
    taskIndex,
    model,
    sampleIndex,
    sandboxd,
    modelClient,
    scoringCtx,
    halted,
  } = input;

  const target = ev.model_targets[model];
  const envOptions = ev.environment_options;
  const maxTurns = envOptions?.max_turns ?? DEFAULT_MAX_TURNS;
  const toolProfile = envOptions?.tools ?? "coding";
  const toolSchemas = toolProfile === "bash" ? [BASH_TOOL] : CODING_TOOLS;

  const initialPrompt: ChatMessage[] = [
    {
      role: "system",
      content: `You are an autonomous software engineering agent working inside an isolated sandbox at ${task.workdir}. Use the provided tools to inspect the workspace, implement the solution, and verify your work. When finished, provide a concise final summary.`,
    },
    { role: "user", content: task.instruction },
  ];

  const base: OutputInput = {
    model,
    task_index: taskIndex,
    task_id: task.name,
    sample_index: sampleIndex,
    record: {
      id: task.name,
      messages: initialPrompt,
    },
    input: initialPrompt,
    output: null,
    expected_output: null,
    scores: {},
    error: null,
    prompt_tokens: 0,
    completion_tokens: 0,
    judge_tokens: {},
  };

  if (!target) {
    return {
      ...base,
      error: `No inference model target resolved for '${model}'.`,
    };
  }

  const sandbox = createSandboxClient(sandboxd, ev.workspace_id);
  let sandboxId: string | null = null;

  try {
    const created = await sandbox.create(
      await buildCreateSandboxPayload(
        ev,
        task,
        model,
        taskIndex,
        sampleIndex,
        envOptions,
      ),
    );
    sandboxId = created.id;

    const messages: ChatMessage[] = [...initialPrompt];
    let turns = 0;
    let promptTokens = 0;
    let completionTokens = 0;
    let finalOutput = "";
    let finishReason = "stop";
    let rolloutError: string | null = null;

    if (envOptions?.harness_cmd) {
      turns = 1;
      await sandbox.writeFile(
        sandboxId,
        "/tmp/grad_instruction.md",
        Buffer.from(task.instruction, "utf8"),
      );

      const harnessEnv: Record<string, string> = {
        GRAD_TASK_NAME: task.name,
        GRAD_TASK_INSTRUCTION_FILE: "/tmp/grad_instruction.md",
        GRAD_MODEL: target.inference_model,
      };
      const clientBaseUrl = modelClient.baseUrl?.trim() ?? "";
      const envBaseUrl = process.env.GRAD_INFERENCE_BASE_URL?.trim() ?? "";
      const inferenceBaseUrl = clientBaseUrl || envBaseUrl;
      const inferenceApiKey = clientBaseUrl
        ? modelClient.apiKey?.trim() || undefined
        : process.env.GRAD_INFERENCE_API_KEY?.trim() || undefined;
      if (inferenceBaseUrl) {
        const proxy = await sandbox.createProxy(sandboxId, {
          target_url: inferenceBaseUrl,
          ...(inferenceApiKey ? { token: inferenceApiKey } : {}),
        });
        harnessEnv.OPENAI_BASE_URL = proxy.sandbox_url;
        harnessEnv.ANTHROPIC_BASE_URL = proxy.sandbox_url;
        harnessEnv.OPENAI_API_KEY = "grad-proxy";
        harnessEnv.ANTHROPIC_API_KEY = "grad-proxy";
      }

      const harnessRes = await sandbox.exec(sandboxId, {
        command: envOptions.harness_cmd,
        cwd: task.workdir,
        env: harnessEnv,
        timeout_s: envOptions.timeout_s ?? task.agentTimeoutS,
      });
      finalOutput = [harnessRes.stdout, harnessRes.stderr]
        .filter(Boolean)
        .join("\n")
        .trim();
      messages.push({ role: "assistant", content: finalOutput });
      finishReason = harnessRes.timed_out
        ? "timeout"
        : harnessRes.exit_code === 0
          ? "stop"
          : "error";
    } else {
      for (let turn = 0; turn < maxTurns; turn += 1) {
        if (halted()) {
          finishReason = "cancelled";
          break;
        }
        turns += 1;
        const reply = await modelClient.complete({
          model: target.inference_model,
          workspace: ev.workspace_id,
          evalId: ev.id,
          messages,
          temperature: ev.temperature,
          max_tokens: ev.max_tokens,
          tools: toolSchemas,
        });
        promptTokens += reply.usage.prompt_tokens;
        completionTokens += reply.usage.completion_tokens;

        const toolCalls = reply.tool_calls;
        if (!toolCalls || toolCalls.length === 0) {
          finalOutput = reply.text;
          messages.push({ role: "assistant", content: reply.text });
          finishReason = "stop";
          break;
        }

        messages.push({
          role: "assistant",
          content: reply.text || null,
          tool_calls: toolCalls as unknown as Array<Record<string, unknown>>,
        });

        for (const call of toolCalls) {
          if (halted()) {
            finishReason = "cancelled";
            break;
          }
          const resultText = await executeToolCall(
            sandbox,
            sandboxId,
            task.workdir,
            call.function.name,
            call.function.arguments,
          );
          messages.push({
            role: "tool",
            tool_call_id: call.id,
            name: call.function.name,
            content: resultText,
          });
        }

        if (turn === maxTurns - 1) {
          finishReason = "max_turns";
          finalOutput = reply.text;
        }
      }
    }

    // Anti-cheating holdback: upload `tests/` ONLY AFTER the model rollout ends.
    if (task.testsFiles.size > 0) {
      const testsArchive = await packTarGz(
        task.testsFiles,
        task.testsFileModes,
      );
      await sandbox.uploadArchive(sandboxId, "/tests", testsArchive);
    }

    await sandbox
      .writeFile(sandboxId, "/logs/verifier/.keep", new Uint8Array())
      .catch(() => undefined);

    const verifyRes = await sandbox.exec(sandboxId, {
      command: "mkdir -p /logs/verifier && bash /tests/test.sh",
      cwd: task.workdir,
      timeout_s: task.verifierTimeoutS,
    });

    const verified = await parseVerifierReward(
      sandbox,
      sandboxId,
      verifyRes.exit_code,
    );

    const trajectory: EvalTrajectory = {
      messages: messages as unknown as Array<Record<string, unknown>>,
      turns,
      finish_reason: finishReason,
      error: rolloutError,
    };

    const extraRubric = ev.rubric.filter((item) => item.kind !== "code");
    const scores: Record<string, number> = { ...verified.scores };
    let judgeTokens: Record<string, number> = {};
    const errors: string[] = [];

    if (extraRubric.length > 0) {
      const transcript = renderTrajectoryTranscript(trajectory, finalOutput);
      const extraScored = await scoreOutput(
        extraRubric,
        { prompt: initialPrompt, output: transcript, reference: null },
        scoringCtx,
      );
      Object.assign(scores, extraScored.scores);
      judgeTokens = extraScored.judgeTokens;
      errors.push(...extraScored.errors);
    }

    return {
      ...base,
      output: finalOutput,
      scores,
      error: errors.length > 0 ? errors.join("; ").slice(0, 2000) : null,
      prompt_tokens: promptTokens,
      completion_tokens: completionTokens,
      judge_tokens: judgeTokens,
      trajectory,
    };
  } catch (error) {
    if (error instanceof InferenceOutage) throw error;

    return {
      ...base,
      error: errorMessage(error).slice(0, 2000),
    };
  } finally {
    if (sandboxId) {
      await sandbox.delete(sandboxId).catch(() => undefined);
    }
  }
};
