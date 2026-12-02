type ProblemStatus =
  | 400
  | 401
  | 403
  | 404
  | 409
  | 410
  | 413
  | 422
  | 429
  | 500
  | 501
  | 502
  | 503;

/**
 * Domain error rendered by the global error handler as
 * `application/problem+json`. Services throw these; routes stay thin.
 */
export class ApiError extends Error {
  constructor(
    readonly status: ProblemStatus,
    readonly code: string,
    readonly title: string,
    readonly detail: string,
    /** Seconds for a Retry-After header (429s a client should simply retry). */
    readonly retryAfterS?: number,
    /** Extra problem fields (`used_by`, `integrations`). */
    readonly extra?: Record<string, unknown>,
  ) {
    super(detail);
    this.name = "ApiError";
  }
}

export const notFound = (resource: string, id: string): ApiError =>
  new ApiError(
    404,
    `${resource}_not_found`,
    `${resource[0]?.toUpperCase() ?? ""}${resource.slice(1).replace(/_/g, " ")} not found`,
    `${resource.replace(/_/g, " ")} '${id}' was not found.`,
  );

export const conflict = (code: string, detail: string): ApiError =>
  new ApiError(409, code, "Conflict", detail);

export const invalid = (code: string, detail: string): ApiError =>
  new ApiError(422, code, "Unprocessable request", detail);

export const forbidden = (code: string, detail: string): ApiError =>
  new ApiError(403, code, "Forbidden", detail);

/** 403 for a caller without the scope a route or action needs. */
export const insufficientScope = (
  detail: string,
  code = "forbidden",
): ApiError => new ApiError(403, code, "Insufficient scope", detail);

export const unavailable = (code: string, detail: string): ApiError =>
  new ApiError(501, code, "Not available on this server", detail);

export const unauthorized = (detail: string): ApiError =>
  new ApiError(401, "unauthorized", "Authentication required", detail);

export const validationFailed = (detail: string): ApiError =>
  new ApiError(422, "validation_error", "Validation failed", detail);

/** Edit distance counting a swap of neighbours as one edit; inputs are short (field names, model ids). */
const editDistance = (a: string, b: string): number => {
  const d = Array.from({ length: a.length + 1 }, (_, i) =>
    Array.from({ length: b.length + 1 }, (_, j) =>
      i === 0 ? j : j === 0 ? i : 0,
    ),
  );
  const at = (i: number, j: number) => d[i]?.[j] ?? 0;
  for (let i = 1; i <= a.length; i += 1) {
    for (let j = 1; j <= b.length; j += 1) {
      const row = d[i] ?? [];
      row[j] = Math.min(
        at(i - 1, j) + 1,
        at(i, j - 1) + 1,
        at(i - 1, j - 1) + (a[i - 1] === b[j - 1] ? 0 : 1),
      );
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        row[j] = Math.min(at(i, j), at(i - 2, j - 2) + 1);
      }
    }
  }

  return at(a.length, b.length);
};

/**
 * The option closest to `word` when it is a plausible typo of it. Options
 * may be `[candidate, compared]` pairs, so a nested field suggests its path
 * (`adapter.merge_on_export`) but is matched by its own name.
 */
export const closest = (
  word: string,
  options: Iterable<string | readonly [string, string]>,
): string | undefined => {
  const norm = (s: string) => s.trim().toLowerCase().replace(/-/g, "_");
  const want = norm(word);
  let best: { option: string; d: number } | undefined;
  for (const option of options) {
    const [candidate, compared] =
      typeof option === "string" ? [option, option] : option;
    const target = norm(compared);
    // A cut-short name (`max_cost` for `max_cost_usd`) is one edit away.
    const d =
      want.length >= 3 && target.startsWith(want)
        ? Math.min(1, editDistance(want, target))
        : editDistance(want, target);
    if (!best || d < best.d) best = { option: candidate, d };
  }

  return best && best.d <= Math.max(1, Math.floor(want.length / 3))
    ? best.option
    : undefined;
};

interface Issue {
  path: PropertyKey[];
  message: string;
  code?: string;
  expected?: unknown;
  /** unrecognized_keys: the keys the object does not declare. */
  keys?: string[];
  /** invalid_union: each option's issues, relative to the union. */
  errors?: ReadonlyArray<ReadonlyArray<Issue>>;
}

/**
 * A nullable field (`z.union([schema, z.null()])`) that fails reports the
 * schema's own issues under the field's path, not the union's bare
 * "Invalid input".
 */
const unwrapNullable = (issue: Issue): Issue[] => {
  const options = issue.code === "invalid_union" ? issue.errors : undefined;
  const real = options?.filter(
    (o) => !(o.length === 1 && o[0]?.expected === "null"),
  );
  if (!options || real?.length !== 1 || real.length === options.length) {
    return [issue];
  }

  return (real[0] ?? []).flatMap((inner) =>
    unwrapNullable({ ...inner, path: [...issue.path, ...inner.path] }),
  );
};

const isUnknownField = (issue: Issue): boolean =>
  issue.code === "unrecognized_keys";

/**
 * A zod error's issues as `path: message; ...` (`root` names an empty path),
 * unknown fields first. One unknown key is named in its path
 * (`recipe.adapter.merge_on_exprot: unknown field; did you mean ...`).
 */
export const issuesOf = (
  error: { issues: ReadonlyArray<Issue> },
  root = "",
): string => {
  const issues = error.issues.flatMap(unwrapNullable);

  return [
    ...issues.filter(isUnknownField),
    ...issues.filter((i) => !isUnknownField(i)),
  ]
    .slice(0, 20)
    .map((i) => {
      const path =
        isUnknownField(i) && i.keys?.length === 1
          ? [...i.path, ...i.keys]
          : i.path;

      return `${path.map(String).join(".") || root}: ${i.message}`;
    })
    .join("; ");
};

/**
 * 422 for a request body that fails its schema: `unknown_field` when it has
 * a field the endpoint doesn't take (usually a typo, which would otherwise
 * train with the default), else `validation_error`.
 */
export const bodyInvalid = (error: {
  issues: ReadonlyArray<Issue>;
}): ApiError =>
  error.issues.some(isUnknownField)
    ? new ApiError(
        422,
        "unknown_field",
        "Unknown field",
        issuesOf(error, "body"),
      )
    : validationFailed(issuesOf(error, "body"));

/** The token of an `Authorization: Bearer <token>` header. */
export const parseBearer = (header: string | undefined): string | undefined =>
  header?.match(/^Bearer\s+(\S+)$/i)?.[1];

export const errorMessage = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

/**
 * Whether a failure may pass on retry: anything but an ApiError (storage,
 * KMS, a database timeout), or a 503. ApiErrors are the job's own problem.
 */
export const isTransient = (error: unknown): boolean =>
  !(error instanceof ApiError) || error.status === 503;

/** 403: Gradiated Cloud suspended or deleted the workspace. */
export const workspaceInactive = (state: string): ApiError =>
  state === "deleted"
    ? forbidden(
        "workspace_deleted",
        "This workspace was deleted; its data is being removed.",
      )
    : forbidden(
        "workspace_suspended",
        "This workspace is suspended, so it cannot start new jobs; running jobs stop at their next checkpoint. Contact the workspace's admin or Gradiated support.",
      );

/** 429: the workspace already has `limit` queued jobs (GRAD_MAX_QUEUED_PER_WORKSPACE). */
export const queueLimit = (limit: number): ApiError =>
  new ApiError(
    429,
    "queue_limit",
    "Too many queued jobs",
    `This workspace already has ${limit} queued jobs (runs, imports and evals), the most it may queue at once. Wait for some to start, or cancel queued ones, then retry.`,
  );
