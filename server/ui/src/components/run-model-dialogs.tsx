import { useEffect, useRef, useState, type ReactNode } from "react";

import type { Artifact, DecisionQuestionReport, Run } from "@sdk/generated/models.js";

import { IconClose, IconDownload } from "./icons.js";
import { Command, CopyButton, ErrorBanner, Segmented } from "./ui.js";
import { useApi } from "../lib/api.js";
import { bytes, pct } from "../lib/format.js";
import {
  decisionGo,
  decisionPython,
  decisionReportOf,
  decisionRust,
  decisionTypeScript,
  deployCommand,
  deployName,
  routerCandidates,
  routerFallback,
  routerGo,
  routerPython,
  routerRust,
  routerTypeScript,
  SHOW_SDK_SNIPPETS,
  type ModelShape,
} from "../lib/run-report.js";
import { Link } from "../lib/router.js";
import { openUrl } from "../pages/artifacts.js";

type Language = "python" | "typescript" | "go" | "rust";

const LANGUAGES: { value: Language; label: string }[] = [
  { value: "python", label: "Python" },
  { value: "typescript", label: "TypeScript" },
  { value: "go", label: "Go" },
  { value: "rust", label: "Rust" },
];

const INSTALL: Record<Language, string> = {
  python: "pip install grad-sdk",
  typescript: "npm install @gradiated/grad zod",
  go: "go get github.com/Gradiated/grad/sdks/go@latest",
  rust: ["cargo add grad-sdk --rename grad", "cargo add schemars serde_json", "cargo add serde --features derive"].join("\n"),
};

const ROUTER_CODE: Record<Language, (model: string, candidates: string[], fallback?: string | null) => string> = {
  python: routerPython,
  typescript: routerTypeScript,
  go: routerGo,
  rust: routerRust,
};

const DECISION_CODE: Record<Language, (model: string, questions: Record<string, DecisionQuestionReport>) => string> = {
  python: decisionPython,
  typescript: decisionTypeScript,
  go: decisionGo,
  rust: decisionRust,
};

const LARGE_DOWNLOAD = 2 * 1024 ** 3;

/** Modal keyboard handling: initial focus, Escape to close, Tab wrap inside dialog, and opener restoration on close. */
const useModalDialog = (onClose: () => void) => {
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const cb = useRef(onClose);
  cb.current = onClose;
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        cb.current();
        return;
      }
      if (e.key !== "Tab" || !dialogRef.current) return;
      const all = [...dialogRef.current.querySelectorAll<HTMLElement>("button:not(:disabled), input, select, textarea, a[href], [tabindex]:not([tabindex='-1'])")];
      const first = all[0];
      const last = all[all.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last?.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first?.focus();
      }
    };
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);
  return { dialogRef, closeRef };
};

export const DownloadRunArtifactDialog = ({
  run,
  shape,
  artifact,
  onClose,
}: {
  run: Run;
  shape: ModelShape;
  artifact: Artifact;
  onClose: () => void;
}) => {
  const { client } = useApi();
  const { dialogRef, closeRef } = useModalDialog(onClose);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const breakdown = Object.entries(run.evalReport?.candidateBreakdown ?? {});
  const questions = Object.entries(decisionReportOf(run.evalReport)?.questions ?? {});
  const ref = `${artifact.name}@${artifact.version}`;

  const download = async () => {
    setBusy(true);
    setError(null);
    try {
      openUrl((await client.getArtifactDownloadUrl(artifact.id)).url);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={dialogRef} className="dialog dialog-wide model-dialog" role="dialog" aria-modal="true" aria-labelledby="download-dialog-title">
        <div className="dialog-head">
          <div>
            <h2 id="download-dialog-title">Download weights</h2>
            <p className="small muted">Run it on your own infrastructure.</p>
          </div>
          <button ref={closeRef} type="button" className="btn ghost sm icon" onClick={onClose} aria-label="Close">
            <IconClose />
          </button>
        </div>

        <dl className="dialog-meta">
          <div>
            <dt>Base model</dt>
            <dd className="mono">{artifact.baseModel}</dd>
          </div>
          <div>
            <dt>Size</dt>
            <dd className="num">{bytes(artifact.sizeBytes)}</dd>
          </div>
          <div>
            <dt>Artifact</dt>
            <dd className="group">
              <Link className="link mono" href={`/artifacts/${encodeURIComponent(artifact.id)}`} onClick={onClose}>
                {ref}
              </Link>
              <CopyButton text={artifact.id} label="Copy artifact id" />
            </dd>
          </div>
          <div>
            <dt>Format</dt>
            <dd className="mono">{artifact.format ?? "—"}</dd>
          </div>
        </dl>

        {shape === "router" && breakdown.length > 0 && (
          <div className="stack-sm">
            <div className="section-label">Routes between</div>
            <ul className="dialog-list">
              {breakdown.map(([model, stats]) => (
                <li key={model}>
                  <span className="mono">{model}</span>
                  <span className="small muted num">
                    {stats.routedShare !== null && stats.routedShare !== undefined ? `${pct(stats.routedShare, 0)} of traffic` : ""}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {shape === "decision" && questions.length > 0 && (
          <div className="stack-sm">
            <div className="section-label">Answers</div>
            <ul className="dialog-list">
              {questions.map(([name, q]) => (
                <li key={name}>
                  <span>{q.text ?? name}</span>
                  <span className="mono small faint">{name}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="stack-sm">
          <div className="section-label">CLI</div>
          <Command cmd={`grad artifacts download ${ref} --output ./${artifact.name}`} />
        </div>

        <ErrorBanner error={error} />

        <div className="actions">
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
          <button
            type="button"
            className="btn primary"
            disabled={busy}
            title={artifact.sizeBytes > LARGE_DOWNLOAD ? "Large artifact: the CLI download is faster and verifies the checksum" : undefined}
            onClick={() => void download()}
          >
            {busy ? <span className="spinner" /> : <IconDownload />}
            {busy ? "Preparing…" : "Download"}
          </button>
        </div>
      </div>
    </div>
  );
};

const Step = ({ n, title, children }: { n: number; title: string; children: ReactNode }) => (
  <li className="deploy-step">
    <p className="deploy-step-title">
      <span className="muted num">{n}.</span> {title}
    </p>
    {children}
  </li>
);

export const DeployRunDialog = ({ run, shape, onClose }: { run: Run; shape: ModelShape; onClose: () => void }) => {
  const { dialogRef, closeRef } = useModalDialog(onClose);
  const [lang, setLang] = useState<Language>("python");
  const name = deployName(run);
  const decision = decisionReportOf(run.evalReport);
  const code = !SHOW_SDK_SNIPPETS
    ? null
    : shape === "router"
      ? ROUTER_CODE[lang](name, routerCandidates(run), routerFallback(run))
      : decision
        ? DECISION_CODE[lang](name, decision.questions)
        : null;

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={dialogRef} className="dialog dialog-wide model-dialog" role="dialog" aria-modal="true" aria-labelledby="deploy-dialog-title">
        <div className="dialog-head">
          <div className="deploy-dialog-head-left">
            <h2 id="deploy-dialog-title">Deploy {run.name}</h2>
            {SHOW_SDK_SNIPPETS && <Segmented label="Language" value={lang} onChange={setLang} options={LANGUAGES} />}
          </div>
          <button ref={closeRef} type="button" className="btn ghost sm icon" onClick={onClose} aria-label="Close">
            <IconClose />
          </button>
        </div>

        <p className="small muted">Publishes this artifact on Gradiated Cloud as a live model version. Self-hosting? Use Download to serve it locally.</p>

        <ol className="deploy-steps">
          <Step n={1} title="Deploy with the CLI">
            <Command cmd={deployCommand(run)} />
          </Step>
          {SHOW_SDK_SNIPPETS && (
            <>
              <Step n={2} title="Install the SDK">
                <div className="code-wrap">
                  <pre className="code" tabIndex={0}>
                    {INSTALL[lang]}
                  </pre>
                  <CopyButton text={INSTALL[lang]} label="Copy install command" />
                </div>
              </Step>
              {code && (
                <Step n={3} title="Call it">
                  <div className="code-wrap">
                    <pre className="code" tabIndex={0}>
                      {code}
                    </pre>
                    <CopyButton text={code} label="Copy code" />
                  </div>
                </Step>
              )}
            </>
          )}
        </ol>

        <div className="actions">
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
