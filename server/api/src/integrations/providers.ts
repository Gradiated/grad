import {
  isRemovedProvider,
  providerRemovedMessage,
  type CredentialField,
  type Credentials,
  type IntegrationProvider,
  type StoredIntegrationProvider,
} from "../contracts.js";
import { invalid } from "../errors.js";
import { assertSafeExternalUrl } from "../secret-hosts.js";

/** What a provider's integration takes, and how its credentials are used. */
interface ProviderSpec {
  /** Credential fields, in the order a prompt asks for them. */
  fields: readonly CredentialField[];
  /** Fields that may be left out (MLflow servers without auth). */
  optional: readonly CredentialField[];
  /** The public host; null: the integration must name one. */
  defaultHost: string | null;
  /** The host can't be changed (the HF Hub). */
  fixedHost?: boolean;
}

export const PROVIDER_SPECS: Readonly<
  Record<IntegrationProvider, ProviderSpec>
> = {
  langfuse: {
    fields: ["public_key", "secret_key"],
    optional: [],
    defaultHost: "https://cloud.langfuse.com",
  },
  langsmith: {
    fields: ["api_key"],
    optional: [],
    defaultHost: "https://api.smith.langchain.com",
  },
  braintrust: {
    fields: ["api_key"],
    optional: [],
    defaultHost: "https://api.braintrust.dev",
  },
  posthog: {
    fields: ["personal_api_key"],
    optional: [],
    defaultHost: "https://us.posthog.com",
  },
  huggingface: {
    fields: ["token"],
    optional: [],
    defaultHost: "https://huggingface.co",
    fixedHost: true,
  },
  wandb: {
    fields: ["api_key"],
    optional: [],
    defaultHost: "https://api.wandb.ai",
  },
  mlflow: { fields: ["token"], optional: ["token"], defaultHost: null },
};

/**
 * The provider of an integration grad can use; 422
 * integration_provider_removed for one of a provider it dropped.
 */
export const supportedProvider = (record: {
  name: string;
  provider: StoredIntegrationProvider;
}): IntegrationProvider => {
  if (!isRemovedProvider(record.provider)) return record.provider;
  throw invalid(
    "integration_provider_removed",
    `${providerRemovedMessage(record.provider)} Integration '${record.name}' can't be used or changed; remove it with 'grad integrations rm ${record.name}' (after removing the sources that use it).`,
  );
};

/** The integration's base URL: normalised `host`, else the provider's public one. */
export const integrationHost = (
  provider: IntegrationProvider,
  host: string | null | undefined,
  options: { blockPrivate: boolean },
): string => {
  const spec = PROVIDER_SPECS[provider];
  if (host === null || host === undefined || host.trim() === "") {
    if (spec.defaultHost) return spec.defaultHost;
    throw invalid(
      "integration_host_required",
      "An mlflow integration needs a host: the tracking URI of your MLflow server.",
    );
  }
  const value = host.trim().replace(/\/+$/, "");
  assertSafeExternalUrl(
    value,
    "integration_host_invalid",
    "The integration host",
    options,
  );
  if (spec.fixedHost && value !== spec.defaultHost) {
    throw invalid(
      "integration_host_invalid",
      `A ${provider} integration always uses ${spec.defaultHost}; leave host out.`,
    );
  }

  return value;
};

/** The one host an integration's credentials may be sent to (`host[:port]`). */
export const allowedHostsOf = (host: string): string[] => [
  new URL(host).host.toLowerCase(),
];

/**
 * Validates `credentials` for `provider`: no foreign fields, and (unless
 * `partial`) every required one present.
 */
export const checkCredentials = (
  provider: IntegrationProvider,
  credentials: Credentials,
  partial = false,
): Credentials => {
  const spec = PROVIDER_SPECS[provider];
  const out: Credentials = {};
  for (const [field, value] of Object.entries(credentials)) {
    if (value === undefined) continue;
    if (!spec.fields.includes(field as CredentialField)) {
      throw invalid(
        "integration_credentials_invalid",
        `A ${provider} integration takes ${describeFields(provider)}, not '${field}'.`,
      );
    }
    out[field as CredentialField] = value;
  }
  if (!partial) {
    const missing = spec.fields.filter(
      (f) => !spec.optional.includes(f) && out[f] === undefined,
    );
    if (missing.length > 0) {
      throw invalid(
        "integration_credentials_invalid",
        `A ${provider} integration needs credentials ${missing.map((f) => `'${f}'`).join(" and ")}.`,
      );
    }
  }

  return out;
};

const describeFields = (provider: IntegrationProvider): string => {
  const spec = PROVIDER_SPECS[provider];
  if (spec.fields.length === 0) return "no credentials";

  return spec.fields
    .map((f) => `'${f}'${spec.optional.includes(f) ? " (optional)" : ""}`)
    .join(" and ");
};

/**
 * The single value a worker receives: Langfuse's `PUBLIC:SECRET`, else the
 * provider's one key. Null without credentials.
 */
export const wireValue = (
  provider: IntegrationProvider,
  credentials: Credentials,
): string | null => {
  if (provider === "langfuse") {
    return credentials.public_key && credentials.secret_key
      ? `${credentials.public_key}:${credentials.secret_key}`
      : null;
  }
  const field = PROVIDER_SPECS[provider].fields[0];

  return (field && credentials[field]) || null;
};

/** The typed credentials a stored wire value holds (the inverse of wireValue). */
export const credentialsOf = (
  provider: IntegrationProvider,
  value: string | null,
): Credentials => {
  if (value === null || value === "") return {};
  if (provider === "langfuse") {
    const at = value.indexOf(":");
    return at < 0
      ? { secret_key: value }
      : { public_key: value.slice(0, at), secret_key: value.slice(at + 1) };
  }
  const field = PROVIDER_SPECS[provider].fields[0];

  return field ? { [field]: value } : {};
};

/** One cheap authenticated request that tells whether the credentials work. */
export const probeRequest = (
  provider: IntegrationProvider,
  host: string,
  credentials: Credentials,
): { url: string; init: RequestInit } => {
  const bearer = (token: string | undefined): Record<string, string> =>
    token ? { Authorization: `Bearer ${token}` } : {};
  const basic = (user: string, password: string) => ({
    Authorization: `Basic ${Buffer.from(`${user}:${password}`).toString("base64")}`,
  });
  const get = (path: string, headers: Record<string, string>) => ({
    url: `${host}${path}`,
    init: {
      method: "GET",
      headers: { Accept: "application/json", ...headers },
    },
  });

  switch (provider) {
    case "langfuse":
      return get(
        "/api/public/projects",
        basic(credentials.public_key ?? "", credentials.secret_key ?? ""),
      );
    case "langsmith":
      return get("/api/v1/sessions?limit=1", {
        "x-api-key": credentials.api_key ?? "",
      });
    case "braintrust":
      return get("/v1/project?limit=1", bearer(credentials.api_key));
    case "posthog":
      return get("/api/users/@me/", bearer(credentials.personal_api_key));
    case "huggingface":
      return get("/api/whoami-v2", bearer(credentials.token));
    case "wandb":
      return {
        url: `${host}/graphql`,
        init: {
          method: "POST",
          headers: {
            Accept: "application/json",
            "Content-Type": "application/json",
            ...basic("api", credentials.api_key ?? ""),
          },
          body: JSON.stringify({ query: "query { viewer { id } }" }),
        },
      };
    case "mlflow":
      return get(
        "/api/2.0/mlflow/experiments/search?max_results=1",
        bearer(credentials.token),
      );
  }
};
