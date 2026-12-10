import { useId, useState, type ReactNode } from "react";

/** A lightweight, theme-aware SVG scatter/line chart for report data (frontier, reliability diagram). */

export interface XYPoint {
  x: number;
  y: number;
  /** Relative marker size (e.g. a bin's example count). */
  weight?: number;
  label?: string | undefined;
  /** Rich tooltip heading and key-value rows on hover. */
  tooltipTitle?: string | undefined;
  tooltipRows?: [string, string][] | undefined;
}

export interface XYSeries {
  label: string;
  points: XYPoint[];
  color: string;
  line?: boolean;
  dashed?: boolean;
  markers?: boolean;
}

export interface XYMark {
  x: number;
  y: number;
  label: string;
  color: string;
  /** Optional text drawn below the dot directly inside the chart (e.g. candidate model names). */
  textLabel?: string;
  radius?: number;
  /** Whether to include this mark in the legend below the chart (default true). */
  inLegend?: boolean;
  tooltipTitle?: string | undefined;
  tooltipRows?: [string, string][] | undefined;
}

export interface XYChartProps {
  title: string;
  series: XYSeries[];
  marks?: XYMark[];
  /** Horizontal reference lines, e.g. a quality floor. */
  hlines?: { y: number; label: string; color: string }[];
  /** Draws y = x (calibration). */
  diagonal?: boolean;
  xDomain: [number, number];
  yDomain: [number, number];
  xTicks?: number[];
  yTicks?: number[];
  xScale?: "linear" | "log";
  xLabel: string;
  yLabel: string;
  formatX: (v: number) => string;
  formatY: (v: number) => string;
  /** Wider aspect ratio for full-width charts like Cost vs score. */
  wide?: boolean;
  empty?: ReactNode;
}

const PAD = { l: 50, r: 20, t: 16, b: 36 };

const defaultTicks = ([lo, hi]: [number, number], n = 4): number[] => Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);

interface HoverState {
  px: number;
  py: number;
  title?: string | undefined;
  rows: [string, string][];
}

export const XYChart = (props: XYChartProps) => {
  const clip = useId();
  const [hover, setHover] = useState<HoverState | null>(null);
  const W = props.wide ? 920 : 420;
  const H = props.wide ? 260 : 230;
  const [x0, x1] = props.xDomain;
  const [y0, y1] = props.yDomain;
  const isLog = props.xScale === "log" && x0 > 0 && x1 > x0;
  const sx = (x: number) => {
    if (isLog) {
      const clamped = Math.max(x0, x);
      const frac = (Math.log10(clamped) - Math.log10(x0)) / (Math.log10(x1) - Math.log10(x0) || 1);
      return PAD.l + frac * (W - PAD.l - PAD.r);
    }
    return PAD.l + ((x - x0) / (x1 - x0 || 1)) * (W - PAD.l - PAD.r);
  };
  const sy = (y: number) => H - PAD.b - ((y - y0) / (y1 - y0 || 1)) * (H - PAD.t - PAD.b);
  const xTicks = props.xTicks ?? defaultTicks(props.xDomain);
  const yTicks = props.yTicks ?? defaultTicks(props.yDomain);
  const hasData = props.series.some((s) => s.points.length > 0);
  const maxWeight = Math.max(1, ...props.series.flatMap((s) => s.points.map((p) => p.weight ?? 1)));
  const legendMarks = (props.marks ?? []).filter((m) => m.inLegend !== false);
  const showLegend = legendMarks.length > 0 || props.series.length > 1 || (props.hlines?.length ?? 0) > 0;

  const hoverPoint = (x: number, y: number, title: string | undefined, rows: [string, string][] | undefined, fallbackLabel?: string) => {
    const px = sx(x);
    const py = sy(y);
    setHover({
      px,
      py,
      title: title ?? fallbackLabel,
      rows: rows ?? [
        [props.xLabel, props.formatX(x)],
        [props.yLabel, props.formatY(y)],
      ],
    });
  };

  return (
    <figure className={`xy-chart${props.wide ? " xy-chart-wide" : ""}`} onMouseLeave={() => setHover(null)}>
      <div className="xy-stage">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.title}>
          <defs>
            <clipPath id={clip}>
              <rect x={PAD.l} y={PAD.t} width={W - PAD.l - PAD.r} height={H - PAD.t - PAD.b} />
            </clipPath>
          </defs>
          {yTicks.map((t) => (
            <g key={`y${t}`}>
              <line className="xy-grid" x1={PAD.l} x2={W - PAD.r} y1={sy(t)} y2={sy(t)} />
              <text className="xy-tick" x={PAD.l - 7} y={sy(t) + 3.5} textAnchor="end">
                {props.formatY(t)}
              </text>
            </g>
          ))}
          {xTicks.map((t) => (
            <text key={`x${t}`} className="xy-tick" x={sx(t)} y={H - PAD.b + 15} textAnchor="middle">
              {props.formatX(t)}
            </text>
          ))}
          <text className="xy-axis" x={(PAD.l + W - PAD.r) / 2} y={H - 4} textAnchor="middle">
            {props.xLabel}
          </text>
          <text className="xy-axis" x={12} y={(PAD.t + H - PAD.b) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(PAD.t + H - PAD.b) / 2})`}>
            {props.yLabel}
          </text>
          <g clipPath={`url(#${clip})`}>
            {props.diagonal && <line className="xy-diagonal" x1={sx(Math.max(x0, y0))} y1={sy(Math.max(x0, y0))} x2={sx(Math.min(x1, y1))} y2={sy(Math.min(x1, y1))} />}
            {props.hlines?.map((h) => (
              <line key={h.label} x1={PAD.l} x2={W - PAD.r} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color} strokeDasharray="4 4" strokeWidth={1}>
                <title>{h.label}</title>
              </line>
            ))}
            {props.series.map((s) =>
              s.line && s.points.length > 1 ? (
                <polyline key={`l-${s.label}`} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? "5 4" : undefined} points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")} />
              ) : null,
            )}
            {props.series.map((s) =>
              s.points.map((p, i) => {
                const visible = s.markers !== false;
                const r = visible ? 2.5 + 3.0 * Math.sqrt((p.weight ?? 1) / maxWeight) : 4;
                return (
                  <g
                    key={`${s.label}-${i}`}
                    tabIndex={0}
                    onMouseEnter={() => hoverPoint(p.x, p.y, p.tooltipTitle, p.tooltipRows, p.label)}
                    onMouseLeave={() => setHover(null)}
                    onFocus={() => hoverPoint(p.x, p.y, p.tooltipTitle, p.tooltipRows, p.label)}
                    onBlur={() => setHover(null)}
                  >
                    {visible && (
                      <circle cx={sx(p.x)} cy={sy(p.y)} r={r} fill="var(--panel)" stroke={s.color} strokeWidth={1.75}>
                        <title>{p.label ?? `${props.formatX(p.x)}, ${props.formatY(p.y)}`}</title>
                      </circle>
                    )}
                    <circle cx={sx(p.x)} cy={sy(p.y)} r={Math.max(8, r + 4)} fill="transparent" className="xy-hit">
                      <title>{p.label ?? `${props.formatX(p.x)}, ${props.formatY(p.y)}`}</title>
                    </circle>
                  </g>
                );
              }),
            )}
            {props.marks?.map((m) => (
              <g
                key={m.label}
                tabIndex={0}
                onMouseEnter={() => hoverPoint(m.x, m.y, m.tooltipTitle ?? m.label, m.tooltipRows)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => hoverPoint(m.x, m.y, m.tooltipTitle ?? m.label, m.tooltipRows)}
                onBlur={() => setHover(null)}
              >
                <circle cx={sx(m.x)} cy={sy(m.y)} r={m.radius ?? 5.5} fill={m.color} stroke="var(--panel)" strokeWidth={1.75}>
                  <title>{m.label}</title>
                </circle>
                <circle cx={sx(m.x)} cy={sy(m.y)} r={10} fill="transparent" className="xy-hit">
                  <title>{m.label}</title>
                </circle>
              </g>
            ))}
          </g>
          {/* Draw mark text labels outside the clipPath so edge model names never clip. */}
          {props.marks?.map((m) =>
            m.textLabel ? (
              <text key={`lbl-${m.label}`} className="xy-mark-label" x={sx(m.x)} y={sy(m.y) + (m.radius ?? 5.5) + 12} textAnchor="middle">
                {m.textLabel}
              </text>
            ) : null,
          )}
        </svg>
        {hover && (
          <div
            className="xy-tooltip"
            style={{
              left: `${Math.min(Math.max((hover.px / W) * 100, 12), 88)}%`,
              top: `${Math.max((hover.py / H) * 100 - 4, 4)}%`,
            }}
          >
            {hover.title && <div className="xy-tooltip-title">{hover.title}</div>}
            {hover.rows.map(([k, v]) => (
              <div key={k} className="xy-tooltip-row">
                <span className="muted">{k}</span>
                <span className="mono num">{v}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      {showLegend && (
        <figcaption className="chart-legend">
          {props.series.map((s) => (
            <span key={s.label} className="key">
              <span className={`swatch${s.dashed ? " dashed" : ""}`} style={{ borderColor: s.color }} />
              {s.label}
            </span>
          ))}
          {legendMarks.map((m) => (
            <span key={m.label} className="key">
              <span className="dot" style={{ background: m.color }} />
              {m.label}
            </span>
          ))}
          {props.hlines?.map((h) => (
            <span key={h.label} className="key">
              <span className="swatch dashed" style={{ borderColor: h.color }} />
              {h.label}
            </span>
          ))}
        </figcaption>
      )}
      {!hasData && <div className="chart-empty">{props.empty ?? "No data"}</div>}
    </figure>
  );
};

/** Empty chart frame matching the cloud console's training placeholder: dashed rules, centered label and axis titles. */
export const EmptyChart = ({ label, xLabel, yLabel }: { label: string; xLabel?: string; yLabel?: string }) => (
  <div className="empty-chart" role="status">
    <div className="empty-chart-grid" aria-hidden="true">
      {[0, 1, 2, 3, 4].map((i) => (
        <div key={i} className="empty-chart-rule" />
      ))}
    </div>
    <p className="empty-chart-label">{label}</p>
    {xLabel && <p className="empty-chart-x">{xLabel}</p>}
    {yLabel && <p className="empty-chart-y">{yLabel}</p>}
  </div>
);
