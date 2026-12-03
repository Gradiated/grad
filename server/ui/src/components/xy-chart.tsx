import { useId, type ReactNode } from "react";

/** A small, static SVG scatter/line chart for report data (a frontier, a reliability diagram). */

export interface XYPoint {
  x: number;
  y: number;
  /** Relative marker size (e.g. a bin's example count). */
  weight?: number;
  label?: string;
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
  xLabel: string;
  yLabel: string;
  formatX: (v: number) => string;
  formatY: (v: number) => string;
  empty?: ReactNode;
}

const W = 360;
const H = 220;
const PAD = { l: 44, r: 12, t: 12, b: 34 };

const ticks = ([lo, hi]: [number, number], n = 4): number[] => Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);

export const XYChart = (props: XYChartProps) => {
  const clip = useId();
  const [x0, x1] = props.xDomain;
  const [y0, y1] = props.yDomain;
  const sx = (x: number) => PAD.l + ((x - x0) / (x1 - x0 || 1)) * (W - PAD.l - PAD.r);
  const sy = (y: number) => H - PAD.b - ((y - y0) / (y1 - y0 || 1)) * (H - PAD.t - PAD.b);
  const hasData = props.series.some((s) => s.points.length > 0);
  const maxWeight = Math.max(1, ...props.series.flatMap((s) => s.points.map((p) => p.weight ?? 1)));
  return (
    <figure className="xy-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.title}>
        <defs>
          <clipPath id={clip}>
            <rect x={PAD.l} y={PAD.t} width={W - PAD.l - PAD.r} height={H - PAD.t - PAD.b} />
          </clipPath>
        </defs>
        {ticks(props.yDomain).map((t) => (
          <g key={`y${t}`}>
            <line className="xy-grid" x1={PAD.l} x2={W - PAD.r} y1={sy(t)} y2={sy(t)} />
            <text className="xy-tick" x={PAD.l - 6} y={sy(t) + 3} textAnchor="end">
              {props.formatY(t)}
            </text>
          </g>
        ))}
        {ticks(props.xDomain).map((t) => (
          <text key={`x${t}`} className="xy-tick" x={sx(t)} y={H - PAD.b + 14} textAnchor="middle">
            {props.formatX(t)}
          </text>
        ))}
        <text className="xy-axis" x={(PAD.l + W - PAD.r) / 2} y={H - 4} textAnchor="middle">
          {props.xLabel}
        </text>
        <text className="xy-axis" x={10} y={(PAD.t + H - PAD.b) / 2} textAnchor="middle" transform={`rotate(-90 10 ${(PAD.t + H - PAD.b) / 2})`}>
          {props.yLabel}
        </text>
        <g clipPath={`url(#${clip})`}>
          {props.diagonal && <line className="xy-diagonal" x1={sx(x0)} y1={sy(y0)} x2={sx(x1)} y2={sy(y1)} />}
          {props.hlines?.map((h) => (
            <line key={h.label} x1={PAD.l} x2={W - PAD.r} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color} strokeDasharray="4 4" strokeWidth={1}>
              <title>{h.label}</title>
            </line>
          ))}
          {props.series.map((s) =>
            s.line && s.points.length > 1 ? (
              <polyline key={`l-${s.label}`} fill="none" stroke={s.color} strokeWidth={1.75} strokeDasharray={s.dashed ? "5 4" : undefined} points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")} />
            ) : null,
          )}
          {props.series.map((s) =>
            s.markers === false
              ? null
              : s.points.map((p, i) => (
                  <circle key={`${s.label}-${i}`} cx={sx(p.x)} cy={sy(p.y)} r={2.5 + 3.5 * Math.sqrt((p.weight ?? 1) / maxWeight)} fill="var(--panel)" stroke={s.color} strokeWidth={1.5}>
                    <title>{p.label ?? `${props.formatX(p.x)}, ${props.formatY(p.y)}`}</title>
                  </circle>
                )),
          )}
          {props.marks?.map((m) => (
            <g key={m.label}>
              <circle cx={sx(m.x)} cy={sy(m.y)} r={5.5} fill={m.color} stroke="var(--panel)" strokeWidth={1.5}>
                <title>{m.label}</title>
              </circle>
            </g>
          ))}
        </g>
      </svg>
      {(props.marks?.length || props.series.length > 1 || props.hlines?.length) && (
        <figcaption className="chart-legend">
          {props.series.map((s) => (
            <span key={s.label} className="key">
              <span className={`swatch${s.dashed ? " dashed" : ""}`} style={{ borderColor: s.color }} />
              {s.label}
            </span>
          ))}
          {props.marks?.map((m) => (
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
