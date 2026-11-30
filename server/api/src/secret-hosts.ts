import { isIP } from "node:net";

import type { LoggerSpec, SourceProviderKind } from "./contracts.js";
import { invalid } from "./errors.js";

/**
 * Where a workspace secret may be sent. Each secret carries `allowed_hosts`,
 * set with its value (so changing it needs `secrets:write`), and every use
 * (a source, an HF import, a run logger) sends it only to one of those hosts.
 * Without the binding, a key that may create sources could point one at a
 * host it controls and receive any secret's plaintext.
 */

/** A provider's public API host when a source gives none. */
export const PROVIDER_DEFAULT_HOSTS: Readonly<
  Partial<Record<SourceProviderKind, string>>
> = {
  langfuse: "https://cloud.langfuse.com",
  langsmith: "https://api.smith.langchain.com",
  braintrust: "https://api.braintrust.dev",
  posthog: "https://us.posthog.com",
};

export const HF_HOST = "huggingface.co";
const WANDB_DEFAULT_HOST = "https://api.wandb.ai";

/** Where a run logger sends its secret: the W&B host or the MLflow server. */
export const loggerUrl = (logger: LoggerSpec): string =>
  logger.kind === "wandb"
    ? (logger.host ?? WANDB_DEFAULT_HOST)
    : logger.tracking_uri;

/**
 * `allowed_hosts` of a secret set without one: the public hosts of the
 * providers grad talks to. A secret for a self-hosted tool (Phoenix, a
 * self-hosted Langfuse, MLflow, W&B server) must name its host.
 */
const DEFAULT_SECRET_HOSTS: readonly string[] = [
  "cloud.langfuse.com",
  "us.cloud.langfuse.com",
  "api.smith.langchain.com",
  "eu.api.smith.langchain.com",
  "api.braintrust.dev",
  "us.posthog.com",
  "eu.posthog.com",
  "app.phoenix.arize.com",
  HF_HOST,
  "api.wandb.ai",
];

const HOST_RE =
  /^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*(:\d{1,5})?$/;

const METADATA_HOSTNAMES = new Set([
  "metadata.google.internal",
  "metadata.goog",
  "instance-data",
]);

/** Always blocked everywhere: unspecified, link-local, and cloud metadata IPs. */
const isAlwaysBlockedIpv4 = (
  a: number,
  b: number,
  c: number,
  d: number,
): boolean =>
  a === 0 || // 0.0.0.0/8 unspecified
  (a === 169 && b === 254) || // 169.254.0.0/16 link-local & AWS/GCP/Azure IMDS
  (a === 100 && b === 100 && c === 100 && d === 200); // Alibaba Cloud IMDS

/** Also blocked in Cloud multi-tenant mode: loopback, RFC 1918, and CGNAT. */
const isPrivateIpv4 = (a: number, b: number): boolean =>
  a === 10 || // 10.0.0.0/8 RFC 1918
  (a === 100 && b >= 64 && b <= 127) || // 100.64.0.0/10 CGNAT / Tailscale
  a === 127 || // 127.0.0.0/8 loopback
  (a === 172 && b >= 16 && b <= 31) || // 172.16.0.0/12 RFC 1918
  (a === 192 && b === 168); // 192.168.0.0/16 RFC 1918

/** Expands a canonical IPv6 address (from WHATWG URL) into 8 16-bit groups. */
const parseIpv6Groups = (addr: string): number[] | null => {
  const [head, tail, extra] = addr.split("::");
  if (extra !== undefined) return null;
  const parsePart = (part: string): number[] | null => {
    if (part === "") return [];
    const out: number[] = [];
    for (const seg of part.split(":")) {
      if (!/^[0-9a-f]{1,4}$/.test(seg)) return null;
      out.push(Number.parseInt(seg, 16));
    }
    return out;
  };
  const left = parsePart(head ?? "");
  const right = tail !== undefined ? parsePart(tail) : [];
  if (!left || !right) return null;
  const fill = 8 - left.length - right.length;
  if (tail === undefined ? fill !== 0 : fill < 0) return null;
  return [...left, ...Array<number>(fill).fill(0), ...right];
};

const isBlockedIpv6 = (addr: string, blockPrivate: boolean): boolean => {
  const g = parseIpv6Groups(addr);
  if (!g) return true;
  const [g0, g1, g2, g3, g4, g5, g6, g7] = g as [
    number,
    number,
    number,
    number,
    number,
    number,
    number,
    number,
  ];
  const allZeroPrefix =
    g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0;
  // :: (unspecified) is always blocked; ::1 (loopback) is blocked in Cloud mode.
  if (allZeroPrefix && g5 === 0 && g6 === 0) {
    if (g7 === 0) return true;
    if (g7 === 1) return blockPrivate;
  }
  // fe80::/10 (link-local) and fd00:ec2::254 (AWS IPv6 IMDS) are always blocked.
  if ((g0 & 0xffc0) === 0xfe80) return true;
  if (
    g0 === 0xfd00 &&
    g1 === 0x0ec2 &&
    g2 === 0 &&
    g3 === 0 &&
    g4 === 0 &&
    g5 === 0 &&
    g6 === 0 &&
    g7 === 0x0254
  ) {
    return true;
  }
  // fc00::/7 (ULA) is blocked in Cloud mode.
  if (blockPrivate && (g0 & 0xfe00) === 0xfc00) return true;
  // ::ffff:0:0/96 (IPv4-mapped), ::/96 (IPv4-compatible), ::ffff:0:0:0/96 (IPv4-translated),
  // 64:ff9b::/96 & 64:ff9b:1::/48 (NAT64), and 2002::/16 (6to4).
  const embedded =
    (allZeroPrefix && (g5 === 0xffff || g5 === 0)) ||
    (g0 === 0 &&
      g1 === 0 &&
      g2 === 0 &&
      g3 === 0 &&
      g4 === 0xffff &&
      g5 === 0) ||
    (g0 === 0x0064 &&
      g1 === 0xff9b &&
      (g2 === 0 || g2 === 1) &&
      g3 === 0 &&
      g4 === 0 &&
      g5 === 0)
      ? ([g6, g7] as const)
      : g0 === 0x2002
        ? ([g1, g2] as const)
        : null;
  if (embedded) {
    const [hi, lo] = embedded;
    const a = hi >> 8;
    const b = hi & 0xff;
    const c = lo >> 8;
    const d = lo & 0xff;
    return (
      isAlwaysBlockedIpv4(a, b, c, d) || (blockPrivate && isPrivateIpv4(a, b))
    );
  }
  return false;
};

/**
 * Always rejects unspecified, link-local, and cloud metadata addresses;
 * with `blockPrivate`, also rejects loopback and RFC 1918/CGNAT/ULA addresses.
 */
const isBlockedHostname = (hostname: string, blockPrivate = false): boolean => {
  const host = hostname
    .toLowerCase()
    .replace(/^\[|\]$/g, "")
    .replace(/\.+$/, "");
  if (!host || METADATA_HOSTNAMES.has(host)) return true;
  if (blockPrivate && (host === "localhost" || host.endsWith(".localhost"))) {
    return true;
  }
  const ipKind = isIP(host);
  if (ipKind === 4) {
    const [a, b, c, d] = host.split(".").map(Number) as [
      number,
      number,
      number,
      number,
    ];
    return (
      isAlwaysBlockedIpv4(a, b, c, d) || (blockPrivate && isPrivateIpv4(a, b))
    );
  }
  if (ipKind === 6) return isBlockedIpv6(host, blockPrivate);
  return false;
};

/**
 * Validates a user-supplied external endpoint URL (source host, run logger):
 * must be http(s), carry no embedded credentials, and not target blocked
 * metadata/link-local addresses (or private/loopback networks in Cloud mode).
 */
export const assertSafeExternalUrl = (
  raw: string,
  code: string,
  label: string,
  options: { blockPrivate?: boolean } = {},
): void => {
  if (!raw || /[\u0000-\u001f\u007f\s]/.test(raw)) {
    throw invalid(code, `${label} must be a valid http(s) URL, got '${raw}'.`);
  }
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw invalid(code, `${label} must be a valid http(s) URL, got '${raw}'.`);
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw invalid(code, `${label} must be an http(s) URL, got '${raw}'.`);
  }
  if (url.username || url.password) {
    throw invalid(
      code,
      `${label} must not embed credentials in the URL; store them in a workspace secret instead.`,
    );
  }
  if (isBlockedHostname(url.hostname, options.blockPrivate ?? false)) {
    throw invalid(
      code,
      `${label} cannot target link-local, cloud metadata, or blocked internal addresses ('${url.hostname}').`,
    );
  }
};

/** `host[:port]` of an http(s) URL or bare host, lowercased; null when invalid or blocked. */
const hostOf = (value: string, blockPrivate = false): string | null => {
  const raw = value.trim();
  const hasScheme = raw.includes("://");
  try {
    const url = new URL(hasScheme ? raw : `https://${raw}`);
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    if (url.username || url.password) return null;
    if (!hasScheme && (url.pathname !== "/" || url.search || url.hash)) {
      return null;
    }
    if (isBlockedHostname(url.hostname, blockPrivate)) return null;
    const host = url.host.toLowerCase();

    return HOST_RE.test(host) || /^\[[0-9a-f:.]+\](:\d+)?$/.test(host)
      ? host
      : null;
  } catch {
    return null;
  }
};

/** Normalised, de-duplicated `allowed_hosts`; 422 for an entry that is no host. */
export const normaliseAllowedHosts = (
  hosts: readonly string[] | undefined,
  options: { blockPrivate?: boolean } = {},
): string[] => {
  if (hosts === undefined) return [...DEFAULT_SECRET_HOSTS];
  const out = new Set<string>();
  for (const value of hosts) {
    const host = hostOf(value, options.blockPrivate ?? false);
    if (host === null) {
      throw invalid(
        "secret_host_invalid",
        `allowed_hosts entries are hosts such as 'langfuse.example.com' or 'mlflow.internal:5000' (or URLs); '${value}' is neither.`,
      );
    }
    out.add(host);
  }

  return [...out].sort();
};

/** 422 secret_host_not_allowed unless `secret` may be sent to `url`'s host. */
export const assertSecretHost = (
  secret: { name: string; allowed_hosts: readonly string[] },
  url: string,
  use: string,
  options: { blockPrivate?: boolean } = {},
): void => {
  const host = hostOf(url, options.blockPrivate ?? false);
  if (host !== null && secret.allowed_hosts.includes(host)) return;
  throw invalid(
    "secret_host_not_allowed",
    `Secret '${secret.name}' may only be sent to ${secret.allowed_hosts.length > 0 ? secret.allowed_hosts.join(", ") : "no host"}, not to ${host ?? url} (${use}). Someone with secrets:write can allow it: 'grad secrets set ${secret.name} --allowed-host ${host ?? "HOST"}'.`,
  );
};
