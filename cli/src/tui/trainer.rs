//! Full-screen live watcher for an interactive trainer (`grad runs watch <ID>`).
//!
//! Reuses the palette, layout primitives, and terminal lifecycle from [`super`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use grad_sdk::{Client, Error as SdkError, ListParams, Trainer, TrainerOp, TrainerStatus};
use ratatui::layout::{Constraint, Layout, Margin, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Sparkline};
use ratatui::Frame;
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};

use crate::commands::train::{fmt_duration, parse_ts};
use crate::commands::trainers::{op_duration, op_outcome};
use crate::output::{compact, num, thousands, usd, CliError};

use super::{
    bar, bold, dim, fatal, fg, kv, modal, now_epoch, panel, row, sep, short_err, width_of, Action,
    Link, Term, Tone, ACCENT, BAD, EVAL, GOOD, SPINNER, WARN,
};

/// How watching a trainer ended.
pub enum WatchOutcome {
    /// The trainer reached a terminal status (`closed` or `failed`).
    Finished(Trainer),
    /// The user pressed `q`, `Esc`, or Ctrl-C.
    Detached(Trainer),
    /// `--timeout` elapsed first.
    TimedOut(Trainer),
}

/// Live activity phase derived from trainer state, `sample_queue`, and `pending_ops`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainerPhase {
    pub label: String,
    pub tone: Tone,
    pub spinning: bool,
}

pub fn is_terminal(status: &TrainerStatus) -> bool {
    matches!(status, TrainerStatus::Closed | TrainerStatus::Failed)
}

pub fn trainer_phase(t: &Trainer) -> TrainerPhase {
    match t.status {
        TrainerStatus::Failed => TrainerPhase {
            label: "Failed".into(),
            tone: Tone::Bad,
            spinning: false,
        },
        TrainerStatus::Closed => TrainerPhase {
            label: "Closed".into(),
            tone: Tone::Quiet,
            spinning: false,
        },
        TrainerStatus::Parked => TrainerPhase {
            label: "Paused ($0/hr)".into(),
            tone: Tone::Warn,
            spinning: false,
        },
        TrainerStatus::Queued => TrainerPhase {
            label: t.queue_message.clone().unwrap_or_else(|| "Queued".into()),
            tone: Tone::Warn,
            spinning: true,
        },
        TrainerStatus::Loading => TrainerPhase {
            label: "Loading model".into(),
            tone: Tone::Plain,
            spinning: true,
        },
        TrainerStatus::Ready => {
            if t.closing {
                TrainerPhase {
                    label: "Closing (draining ops)".into(),
                    tone: Tone::Warn,
                    spinning: true,
                }
            } else if t.sample_queue.running > 0 || t.sample_queue.queued > 0 {
                TrainerPhase {
                    label: format!(
                        "Sampling · {} running, {} queued",
                        t.sample_queue.running, t.sample_queue.queued
                    ),
                    tone: Tone::Plain,
                    spinning: true,
                }
            } else if t.pending_ops > 0 {
                let step_label = match t.total_steps {
                    Some(tot) => format!("step {} / {}", thousands(t.step), thousands(tot)),
                    None => format!("step {}", thousands(t.step)),
                };
                TrainerPhase {
                    label: format!("Training ({step_label})"),
                    tone: Tone::Plain,
                    spinning: true,
                }
            } else {
                let step_label = match t.total_steps {
                    Some(tot) => format!("step {} / {}", thousands(t.step), thousands(tot)),
                    None => format!("step {}", thousands(t.step)),
                };
                TrainerPhase {
                    label: format!("Ready · idle ({step_label})"),
                    tone: Tone::Good,
                    spinning: false,
                }
            }
        }
        TrainerStatus::Other(ref s) => TrainerPhase {
            label: s.clone(),
            tone: Tone::Plain,
            spinning: false,
        },
    }
}

/// One metric series plotted as a sparkline in the TUI.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricSeries {
    pub name: String,
    pub values: Vec<f64>,
    pub color: Color,
}

fn color_for_metric(name: &str) -> Color {
    match name {
        "loss" => ACCENT,
        "mean_reward" | "reward" => GOOD,
        "entropy" => EVAL,
        "kl_sample_train" | "kl" | "clip_fraction" => WARN,
        _ => ACCENT,
    }
}

/// Extract ordered (oldest -> newest) sparkline series from trainer ops and client-logged metrics.
pub fn extract_metric_series(t: &Trainer, ops: &[TrainerOp]) -> Vec<MetricSeries> {
    let mut by_key: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut push = |k: &str, v: Option<f64>| {
        if let Some(x) = v.filter(|x| x.is_finite()) {
            by_key.entry(k.to_string()).or_default().push(x);
        }
    };

    // Ops come newest-first from the API; reverse for chronological order.
    for op in ops.iter().rev() {
        let Some(r) = &op.result else { continue };
        match op.r#type.as_str() {
            "forward_backward" | "forward" => {
                push("loss", r.loss);
                if let Some(lm) = &r.metrics {
                    push("entropy", lm.entropy);
                    push("kl_sample_train", lm.kl_sample_train);
                    push("clip_fraction", lm.clip_fraction);
                }
            }
            "optim_step" => {
                push("grad_norm", r.grad_norm);
                push("lr", r.lr);
            }
            _ => {}
        }
    }

    // Client-logged scalar metrics are already oldest-first.
    if let Some(points) = &t.logged_metrics {
        for pt in points {
            for (k, v) in &pt.metrics {
                if v.is_finite() {
                    by_key.entry(k.clone()).or_default().push(*v);
                }
            }
        }
    }

    const PRIORITY: &[&str] = &[
        "loss",
        "mean_reward",
        "entropy",
        "kl_sample_train",
        "mean_turns",
        "clip_fraction",
        "grad_norm",
        "lr",
    ];
    let mut ordered = Vec::new();
    for key in PRIORITY {
        if let Some(values) = by_key.remove(*key) {
            if !values.is_empty() {
                ordered.push(MetricSeries {
                    name: (*key).to_string(),
                    values,
                    color: color_for_metric(key),
                });
            }
        }
    }
    for (key, values) in by_key {
        if !values.is_empty() {
            let color = color_for_metric(&key);
            ordered.push(MetricSeries {
                name: key,
                values,
                color,
            });
        }
    }
    ordered
}

/// View state of one watched trainer.
pub struct TrainerModel {
    pub trainer: Trainer,
    pub ops: Vec<TrainerOp>,
    started: i64,
    now: i64,
    tick: usize,
    link: Link,
    pub help: bool,
}

impl TrainerModel {
    pub fn new(trainer: Trainer, ops: Vec<TrainerOp>, now: i64) -> Self {
        let started = parse_ts(&trainer.created_at).unwrap_or(now);
        Self {
            trainer,
            ops,
            started,
            now,
            tick: 0,
            link: Link::Live,
            help: false,
        }
    }

    pub fn tick(&mut self, now: i64) {
        self.now = now;
        self.tick = self.tick.wrapping_add(1);
    }

    pub fn apply(&mut self, trainer: Trainer, ops: Vec<TrainerOp>) {
        self.trainer = trainer;
        self.ops = ops;
        self.link = Link::Live;
    }

    pub fn link(&mut self, err: Option<String>) {
        self.link = match err {
            None => Link::Live,
            Some(e) => Link::Down(e),
        };
    }

    pub fn key(&mut self, code: KeyCode, mods: KeyModifiers) -> Action {
        if mods.contains(KeyModifiers::CONTROL) && code == KeyCode::Char('c') {
            return Action::Detach;
        }
        if self.help {
            if matches!(
                code,
                KeyCode::Char('?') | KeyCode::Esc | KeyCode::Char('q') | KeyCode::Enter
            ) {
                self.help = false;
            }
            return Action::None;
        }
        match code {
            KeyCode::Char('q') | KeyCode::Esc => Action::Detach,
            KeyCode::Char('?') | KeyCode::Char('h') => {
                self.help = true;
                Action::None
            }
            _ => Action::None,
        }
    }
}

fn elapsed(m: &TrainerModel) -> i64 {
    let end = m
        .trainer
        .closed_at
        .as_deref()
        .and_then(parse_ts)
        .filter(|_| is_terminal(&m.trainer.status))
        .unwrap_or(m.now);
    (end - m.started).max(0)
}

fn header(f: &mut Frame, a: Rect, b: Rect, m: &TrainerModel) {
    let t = &m.trainer;
    let left_top = Line::from(vec![
        Span::styled(t.name.clone(), bold()),
        Span::raw("  "),
        Span::styled(t.id.clone(), dim()),
    ]);
    let right_top = Line::from(kv(
        "created",
        format!("{} UTC", crate::output::when(&t.created_at)),
    ));
    row(f, a, left_top, right_top);

    let mut cfg = kv("mode", t.mode.as_str().to_string());
    cfg.push(Span::raw("   "));
    cfg.extend(kv("model", t.model.clone()));
    cfg.push(Span::raw("   "));
    cfg.extend(kv(
        "adapter",
        t.adapter.rank.map_or_else(
            || t.adapter.kind.as_str().to_owned(),
            |rank| format!("{} r={rank}", t.adapter.kind.as_str()),
        ),
    ));
    let right_bot = Line::from(kv("elapsed", fmt_duration(elapsed(m))));
    row(f, b, Line::from(cfg), right_bot);
}

fn phase_row(f: &mut Frame, area: Rect, m: &TrainerModel) {
    let t = &m.trainer;
    let p = trainer_phase(t);
    let icon = if p.spinning {
        Span::styled(
            SPINNER[m.tick % SPINNER.len()],
            if p.tone == Tone::Plain {
                fg(ACCENT)
            } else {
                p.tone.style()
            },
        )
    } else {
        match t.status {
            TrainerStatus::Failed => Span::styled("✗", fg(BAD)),
            TrainerStatus::Closed => Span::styled("■", dim()),
            TrainerStatus::Parked => Span::styled("○", fg(WARN)),
            _ => Span::styled("●", p.tone.style()),
        }
    };
    let label_style = match p.tone {
        Tone::Plain | Tone::Warn => bold(),
        tone => tone.style().add_modifier(Modifier::BOLD),
    };
    let mut left = vec![icon, Span::raw(" "), Span::styled(p.label, label_style)];
    if let (TrainerStatus::Failed, Some(err)) = (&t.status, &t.error) {
        left.push(sep());
        left.push(Span::styled(err.clone(), fg(BAD)));
    } else if t.status == TrainerStatus::Parked && area.width >= 80 {
        left.push(sep());
        left.push(Span::styled(crate::output::PARKED_DETAIL, dim()));
    }
    let sq = &t.sample_queue;
    let parked_quiet = t.status == TrainerStatus::Parked
        && sq.running == 0
        && sq.queued == 0
        && t.pending_ops == 0;
    let right = if area.width >= 88 && (!parked_quiet || area.width >= 118) {
        Line::from(vec![
            Span::styled("samples ", dim()),
            Span::styled(
                format!("{} running, {} queued", sq.running, sq.queued),
                if sq.running > 0 || sq.queued > 0 {
                    fg(ACCENT)
                } else {
                    Style::new()
                },
            ),
            sep(),
            Span::styled("ops ", dim()),
            Span::raw(format!("{} pending", t.pending_ops)),
        ])
    } else {
        Line::from(vec![
            Span::styled("ops ", dim()),
            Span::raw(format!("{}", t.pending_ops)),
        ])
    };
    row(f, area, Line::from(left), right);
}

fn token_spans(t: &Trainer) -> Vec<Span<'static>> {
    match (t.usage.prompt_tokens, t.usage.sampled_tokens) {
        (Some(p), Some(s)) if p > 0 || s > 0 => vec![
            Span::raw(compact(t.usage.tokens)),
            Span::styled(
                format!(" tok ({} in, {} gen)", compact(p), compact(s)),
                dim(),
            ),
        ],
        _ => vec![
            Span::raw(compact(t.usage.tokens)),
            Span::styled(" tokens", dim()),
        ],
    }
}

fn gauges(m: &TrainerModel, width: u16, suffixes: bool) -> [Line<'static>; 2] {
    let t = &m.trainer;
    let step_val = match t.total_steps {
        Some(tot) if tot > 0 => format!("{} / {}", thousands(t.step), thousands(tot)),
        _ => thousands(t.step),
    };
    let step_ratio = t
        .total_steps
        .filter(|tot| *tot > 0)
        .map(|tot| t.step as f64 / tot as f64);
    let step_fill = if t.status == TrainerStatus::Closed {
        fg(GOOD)
    } else {
        fg(ACCENT)
    };
    let step_suffix = if suffixes { token_spans(t) } else { Vec::new() };

    let cap = (t.max_cost_usd > 0.0).then_some(t.max_cost_usd);
    let cost_val = match cap {
        Some(c) => format!("{} / {}", usd(t.usage.cost_usd), usd(c)),
        None => usd(t.usage.cost_usd),
    };
    let cost_ratio = cap.map(|c| t.usage.cost_usd / c);
    let near = cap.is_some_and(|c| t.usage.cost_usd >= 0.9 * c);
    let cost_fill = if near { fg(WARN) } else { Style::new() };
    let cost_suffix = if suffixes && t.reserved_cost_usd > 0.0 {
        vec![
            Span::styled("reserved ", dim()),
            Span::raw(usd(t.reserved_cost_usd)),
        ]
    } else {
        Vec::new()
    };

    let vw = step_val.len().max(cost_val.len()) + 3;
    let sw = width_of(&step_suffix).max(width_of(&cost_suffix));
    let fixed = 6 + vw + 6 + if sw > 0 { 3 + sw } else { 0 };
    let bw = (width as usize).saturating_sub(fixed).min(50);

    let render = |label: &'static str,
                  val: String,
                  ratio: Option<f64>,
                  fill: Style,
                  suffix: Vec<Span<'static>>| {
        let mut spans = vec![
            Span::styled(format!("{:<6}", label), dim()),
            Span::raw(format!("{:<vw$}", val, vw = vw)),
        ];
        match ratio.filter(|_| bw >= 6) {
            Some(x) => {
                spans.extend(bar(x, bw, fill));
                spans.push(Span::styled(
                    format!("{:>5.0}%", (x * 100.0).clamp(0.0, 100.0).floor()),
                    dim(),
                ));
            }
            None if !suffix.is_empty() => spans.push(Span::raw(" ".repeat(bw + 6))),
            None => {}
        }
        if !suffix.is_empty() {
            spans.push(Span::raw("   "));
            spans.extend(suffix);
        }
        Line::from(spans)
    };

    [
        render("step", step_val, step_ratio, step_fill, step_suffix),
        render("cost", cost_val, cost_ratio, cost_fill, cost_suffix),
    ]
}

fn scale_sparkline(values: &[f64], max_points: usize) -> Vec<u64> {
    if values.is_empty() || max_points == 0 {
        return Vec::new();
    }
    let slice = if values.len() > max_points {
        &values[values.len() - max_points..]
    } else {
        values
    };
    let min = slice.iter().copied().fold(f64::INFINITY, f64::min);
    let max = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = max - min;
    slice
        .iter()
        .map(|v| {
            if span <= 1e-12 {
                50
            } else {
                (((v - min) / span).clamp(0.0, 1.0) * 99.0).round() as u64 + 1
            }
        })
        .collect()
}

fn draw_spark_card(f: &mut Frame, area: Rect, series: &MetricSeries) {
    let last = series.values.last().copied().unwrap_or(0.0);
    let min = series.values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = series
        .values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let title = format!("{}  {}", series.name, num(last));
    let block = panel(&title);
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.height == 0 || inner.width == 0 {
        return;
    }
    if inner.height == 1 {
        let data = scale_sparkline(&series.values, inner.width as usize);
        f.render_widget(
            Sparkline::default()
                .data(&data)
                .max(100)
                .style(fg(series.color)),
            inner,
        );
        return;
    }
    let [meta, spark] = Layout::vertical([Constraint::Length(1), Constraint::Min(1)]).areas(inner);
    let bounds = Line::from(vec![
        Span::styled(format!("min {}  max {}", num(min), num(max)), dim()),
        Span::styled(format!("  ({} pts)", series.values.len()), dim()),
    ]);
    f.render_widget(Paragraph::new(bounds), meta);
    let data = scale_sparkline(&series.values, spark.width as usize);
    f.render_widget(
        Sparkline::default()
            .data(&data)
            .max(100)
            .style(fg(series.color)),
        spark,
    );
}

fn draw_metrics(f: &mut Frame, area: Rect, m: &TrainerModel) {
    let series = extract_metric_series(&m.trainer, &m.ops);
    if series.is_empty() {
        let block = panel("Metrics");
        let inner = block.inner(area);
        f.render_widget(block, area);
        f.render_widget(
            Paragraph::new(Line::styled(
                "Waiting for training ops or client-logged metrics…",
                dim(),
            )),
            inner,
        );
        return;
    }
    let shown: Vec<&MetricSeries> = series.iter().take(4).collect();
    match shown.len() {
        1 => draw_spark_card(f, area, shown[0]),
        2 => {
            let [a, b] =
                Layout::horizontal([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)]).areas(area);
            draw_spark_card(f, a, shown[0]);
            draw_spark_card(f, b, shown[1]);
        }
        _ => {
            if area.height >= 8 && area.width >= 60 {
                let [top, bot] =
                    Layout::vertical([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)])
                        .areas(area);
                let [tl, tr] =
                    Layout::horizontal([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)])
                        .areas(top);
                draw_spark_card(f, tl, shown[0]);
                draw_spark_card(f, tr, shown[1]);
                if shown.len() == 3 {
                    draw_spark_card(f, bot, shown[2]);
                } else {
                    let [bl, br] =
                        Layout::horizontal([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)])
                            .areas(bot);
                    draw_spark_card(f, bl, shown[2]);
                    draw_spark_card(f, br, shown[3]);
                }
            } else {
                let [a, b] = Layout::horizontal([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)])
                    .areas(area);
                draw_spark_card(f, a, shown[0]);
                draw_spark_card(f, b, shown[1]);
            }
        }
    }
}

fn draw_ops(f: &mut Frame, area: Rect, m: &TrainerModel) {
    let block = panel("Recent Ops");
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    if m.ops.is_empty() {
        f.render_widget(Paragraph::new(Line::styled("No ops yet.", dim())), inner);
        return;
    }
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(inner.height as usize);
    lines.push(Line::from(vec![
        Span::styled(format!("{:<6}", "seq"), dim()),
        Span::styled(format!("{:<18}", "type"), dim()),
        Span::styled(format!("{:<9}", "status"), dim()),
        Span::styled(format!("{:<9}", "tokens"), dim()),
        Span::styled(format!("{:<8}", "took"), dim()),
        Span::styled("result", dim()),
    ]));
    let max_rows = inner.height.saturating_sub(1) as usize;
    for op in m.ops.iter().take(max_rows) {
        let seq = op.seq.map_or_else(|| "-".into(), |s| s.to_string());
        let st_str = op.status.as_str();
        let st_style = match st_str {
            "running" => fg(ACCENT),
            "queued" => fg(WARN),
            "failed" => fg(BAD),
            _ => dim(),
        };
        let toks = if op.usage.tokens > 0 {
            compact(op.usage.tokens)
        } else {
            "-".into()
        };
        let dur = op_duration(op);
        let outcome = op_outcome(op);
        let out_style = if op.error.is_some() {
            fg(BAD)
        } else {
            Style::new()
        };
        lines.push(Line::from(vec![
            Span::styled(format!("{:<6}", seq), dim()),
            Span::raw(format!("{:<18}", op.r#type.as_str())),
            Span::styled(format!("{:<9}", st_str), st_style),
            Span::raw(format!("{:<9}", toks)),
            Span::styled(format!("{:<8}", dur), dim()),
            Span::styled(outcome, out_style),
        ]));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

fn footer(f: &mut Frame, area: Rect, m: &TrainerModel) {
    let left = Line::from(vec![
        Span::styled("q", bold()),
        Span::styled(" detach  ", dim()),
        Span::styled("?", bold()),
        Span::styled(" help", dim()),
    ]);
    let right = match &m.link {
        _ if is_terminal(&m.trainer.status) => Line::default(),
        Link::Live => Line::from(vec![
            Span::styled("● ", fg(GOOD)),
            Span::styled("live", dim()),
        ]),
        Link::Polling => Line::from(vec![
            Span::styled("● ", fg(WARN)),
            Span::styled("polling", dim()),
        ]),
        Link::Down(_) => Line::from(vec![
            Span::styled("● ", fg(WARN)),
            Span::styled("reconnecting", dim()),
        ]),
    };
    row(f, area, left, right);
}

fn help_modal(f: &mut Frame, area: Rect, m: &TrainerModel) {
    let r = modal(f, area, 58, 9);
    let k = |key: &'static str, what: &'static str| {
        Line::from(vec![
            Span::styled(format!("{:<10}", key), bold()),
            Span::raw(what),
        ])
    };
    let lines = vec![
        k(
            "q  Ctrl-C",
            "detach; the trainer keeps running on the server",
        ),
        k("?", "show or hide this help"),
        Line::raw(""),
        Line::styled("Reattach any time with", dim()),
        Line::from(Span::styled(
            format!("  grad runs watch {}", m.trainer.id),
            fg(ACCENT),
        )),
    ];
    f.render_widget(Paragraph::new(lines).block(panel("Keys")), r);
}

/// Render one frame of the trainer TUI (pure, snapshot/test friendly).
pub fn draw(f: &mut Frame, m: &TrainerModel) {
    let area = f.area();
    if area.width < 20 || area.height < 6 {
        return;
    }
    if area.width >= 72 && area.height >= 18 {
        let inner = area.inner(Margin::new(1, 0));
        let [head, cfg, _, phase, _, step, cost, _, body, foot] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(8),
            Constraint::Length(1),
        ])
        .areas(inner);
        header(f, head, cfg, m);
        phase_row(f, phase, m);
        let [g1, g2] = gauges(m, step.width, true);
        f.render_widget(Paragraph::new(g1), step);
        f.render_widget(Paragraph::new(g2), cost);
        let metrics_h = (body.height / 2).clamp(4, 10);
        let [metrics_area, ops_area] =
            Layout::vertical([Constraint::Length(metrics_h), Constraint::Min(4)]).areas(body);
        draw_metrics(f, metrics_area, m);
        draw_ops(f, ops_area, m);
        footer(f, foot, m);
    } else {
        let [head, phase, step, cost, metrics_area, foot] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(1),
        ])
        .areas(area);
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(m.trainer.name.clone(), bold()),
                Span::raw("  "),
                Span::styled(m.trainer.model.clone(), dim()),
            ])),
            head,
        );
        phase_row(f, phase, m);
        let [g1, g2] = gauges(m, step.width, false);
        f.render_widget(Paragraph::new(g1), step);
        f.render_widget(Paragraph::new(g2), cost);
        draw_metrics(f, metrics_area, m);
        footer(f, foot, m);
    }
    if m.help {
        help_modal(f, area, m);
    }
}

enum Msg {
    Update(Box<Trainer>, Vec<TrainerOp>),
    Link(Option<String>),
    Fatal(Box<SdkError>),
    Input(Event),
}

async fn pump_trainer(c: Client, id: String, tx: UnboundedSender<Msg>) {
    loop {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        if tx.is_closed() {
            return;
        }
        match c.trainers().get(&id).await {
            Ok(t) => {
                let ops = c
                    .trainers()
                    .ops(
                        &id,
                        &ListParams {
                            limit: Some(100),
                            cursor: None,
                        },
                    )
                    .await
                    .map(|p| p.data)
                    .unwrap_or_default();
                let done = is_terminal(&t.status);
                if tx.send(Msg::Update(Box::new(t), ops)).is_err() {
                    return;
                }
                if done {
                    return;
                }
            }
            Err(e) if fatal(&e) => {
                let _ = tx.send(Msg::Fatal(Box::new(e)));
                return;
            }
            Err(e) => {
                if tx.send(Msg::Link(Some(short_err(&e)))).is_err() {
                    return;
                }
            }
        }
    }
}

/// Watch `trainer` full-screen until it finishes (`closed`/`failed`), the user detaches, or `timeout`.
pub async fn watch(
    c: &Client,
    trainer: &Trainer,
    initial_ops: Vec<TrainerOp>,
    timeout: Duration,
) -> Result<WatchOutcome, CliError> {
    let mut term = Term::enter()?;
    let (tx, mut rx) = unbounded_channel::<Msg>();
    let poller = tokio::spawn(pump_trainer(c.clone(), trainer.id.clone(), tx.clone()));
    let stop = Arc::new(AtomicBool::new(false));
    let input = {
        let (tx, stop) = (tx.clone(), stop.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                if let Ok(true) = event::poll(Duration::from_millis(100)) {
                    match event::read() {
                        Ok(ev) => {
                            if tx.send(Msg::Input(ev)).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        })
    };
    let mut model = TrainerModel::new(trainer.clone(), initial_ops, now_epoch());
    let mut ticker = tokio::time::interval(Duration::from_millis(200));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let deadline = Instant::now() + timeout;
    let result = loop {
        if let Err(e) = term.draw_with(|f| draw(f, &model)) {
            break Err(CliError::from(e));
        }
        if is_terminal(&model.trainer.status) {
            break Ok(WatchOutcome::Finished(model.trainer.clone()));
        }
        let first = tokio::select! {
            _ = ticker.tick() => None,
            msg = rx.recv() => msg,
        };
        model.tick(now_epoch());
        if Instant::now() >= deadline {
            break Ok(WatchOutcome::TimedOut(model.trainer.clone()));
        }
        let mut next = first;
        let mut out = None;
        while let Some(msg) = next.take() {
            match msg {
                Msg::Update(t, ops) => {
                    let done = is_terminal(&t.status);
                    model.apply(*t, ops);
                    if done {
                        out = Some(Ok(WatchOutcome::Finished(model.trainer.clone())));
                    }
                }
                Msg::Link(e) => model.link(e),
                Msg::Fatal(e) => out = Some(Err(CliError::from(*e))),
                Msg::Input(Event::Key(k)) if k.kind != KeyEventKind::Release => {
                    if model.key(k.code, k.modifiers) == Action::Detach {
                        out = Some(Ok(WatchOutcome::Detached(model.trainer.clone())));
                    }
                }
                Msg::Input(_) => {}
            }
            if out.is_some() {
                break;
            }
            next = rx.try_recv().ok();
        }
        if let Some(o) = out {
            let _ = term.draw_with(|f| draw(f, &model));
            break o;
        }
    };
    stop.store(true, Ordering::SeqCst);
    poller.abort();
    let _ = input.join();
    drop(term);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use serde_json::json;

    fn sample_trainer() -> Trainer {
        serde_json::from_value(json!({
            "id": "trn_1a2b3c4d5e6f7a8b9c0d1e2f",
            "name": "grpo-math-qwen3-8b",
            "model": "qwen/qwen3-8b",
            "mode": "train",
            "adapter": { "kind": "lora", "rank": 32, "alpha": 64 },
            "status": "ready",
            "step": 42,
            "total_steps": 100,
            "next_seq": 129,
            "pending_ops": 1,
            "closing": false,
            "sample_queue": { "running": 4, "queued": 8 },
            "usage": {
                "tokens": 2450000,
                "prompt_tokens": 1800000,
                "sampled_tokens": 650000,
                "cost_usd": 2.94
            },
            "max_cost_usd": 20.0,
            "reserved_cost_usd": 0.45,
            "price_per_million_tokens": 1.2,
            "created_at": "2026-11-30T10:00:00Z",
            "logged_metrics": [
                { "step": 10, "metrics": { "mean_reward": 0.25, "mean_turns": 3.4 }, "timestamp": "2026-11-30T10:05:00Z" },
                { "step": 20, "metrics": { "mean_reward": 0.48, "mean_turns": 2.9 }, "timestamp": "2026-11-30T10:10:00Z" },
                { "step": 42, "metrics": { "mean_reward": 0.72, "mean_turns": 2.3 }, "timestamp": "2026-11-30T10:20:00Z" }
            ]
        }))
        .unwrap()
    }

    fn sample_ops() -> Vec<TrainerOp> {
        serde_json::from_value(json!([
            {
                "id": "op_3",
                "trainer_id": "trn_1a2b3c4d5e6f7a8b9c0d1e2f",
                "seq": 128,
                "lane": "train",
                "type": "optim_step",
                "status": "done",
                "result": { "type": "optim_step", "step": 42, "grad_norm": 0.42, "lr": 0.0001 },
                "usage": { "tokens": 0, "cost_usd": 0.0 },
                "started_at": "2026-11-30T10:19:58Z",
                "finished_at": "2026-11-30T10:19:59Z"
            },
            {
                "id": "op_2",
                "trainer_id": "trn_1a2b3c4d5e6f7a8b9c0d1e2f",
                "seq": 127,
                "lane": "train",
                "type": "forward_backward",
                "status": "done",
                "result": {
                    "type": "forward_backward",
                    "loss": 0.85,
                    "metrics": { "tokens": 16000, "trained_tokens": 4000, "token_accuracy": 0.8, "entropy": 0.61, "kl_sample_train": 0.012 }
                },
                "usage": { "tokens": 16000, "cost_usd": 0.02 },
                "started_at": "2026-11-30T10:19:50Z",
                "finished_at": "2026-11-30T10:19:55Z"
            },
            {
                "id": "op_1",
                "trainer_id": "trn_1a2b3c4d5e6f7a8b9c0d1e2f",
                "seq": 126,
                "lane": "train",
                "type": "forward_backward",
                "status": "done",
                "result": {
                    "type": "forward_backward",
                    "loss": 1.25,
                    "metrics": { "tokens": 16000, "trained_tokens": 4000, "token_accuracy": 0.7, "entropy": 0.78, "kl_sample_train": 0.018 }
                },
                "usage": { "tokens": 16000, "cost_usd": 0.02 },
                "started_at": "2026-11-30T10:19:40Z",
                "finished_at": "2026-11-30T10:19:45Z"
            }
        ]))
        .unwrap()
    }

    fn render_to_string(m: &TrainerModel, w: u16, h: u16) -> String {
        let backend = TestBackend::new(w, h);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| draw(f, m)).unwrap();
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..h {
            for x in 0..w {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn phase_labels_cover_sampling_training_parked_and_closed() {
        let mut t = sample_trainer();
        assert_eq!(trainer_phase(&t).label, "Sampling · 4 running, 8 queued");

        t.sample_queue.running = 0;
        t.sample_queue.queued = 0;
        assert_eq!(trainer_phase(&t).label, "Training (step 42 / 100)");

        t.pending_ops = 0;
        assert_eq!(trainer_phase(&t).label, "Ready · idle (step 42 / 100)");

        t.status = TrainerStatus::Parked;
        assert_eq!(trainer_phase(&t).label, "Paused ($0/hr)");

        t.status = TrainerStatus::Closed;
        assert_eq!(trainer_phase(&t).label, "Closed");
    }

    #[test]
    fn renders_paused_copy_and_detail_for_parked_trainer() {
        let now = parse_ts("2026-11-30T10:25:00Z").unwrap();
        let mut t = sample_trainer();
        t.status = TrainerStatus::Parked;
        t.sample_queue.running = 0;
        t.sample_queue.queued = 0;
        t.pending_ops = 0;
        let m = TrainerModel::new(t, vec![], now);

        let wide = render_to_string(&m, 110, 24);
        assert!(wide.contains("Paused ($0/hr)"), "{wide}");
        assert!(
            wide.contains("Idle — state saved, no GPU held; resumes on next op"),
            "{wide}"
        );
    }

    #[test]
    fn extracts_op_and_logged_metric_series_in_priority_order() {
        let t = sample_trainer();
        let ops = sample_ops();
        let series = extract_metric_series(&t, &ops);
        let names: Vec<&str> = series.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "loss",
                "mean_reward",
                "entropy",
                "kl_sample_train",
                "mean_turns",
                "grad_norm",
                "lr"
            ]
        );
        // Oldest -> newest ordering verified.
        assert_eq!(series[0].values, vec![1.25, 0.85]);
        assert_eq!(series[1].values, vec![0.25, 0.48, 0.72]);
    }

    #[test]
    fn renders_wide_and_compact_live_trainer_tui_on_test_backend() {
        let now = parse_ts("2026-11-30T10:25:00Z").unwrap();
        let m = TrainerModel::new(sample_trainer(), sample_ops(), now);

        let wide = render_to_string(&m, 110, 28);
        assert!(wide.contains("grpo-math-qwen3-8b"), "{wide}");
        assert!(wide.contains("Sampling · 4 running, 8 queued"), "{wide}");
        assert!(wide.contains("42 / 100"), "{wide}");
        assert!(wide.contains("$2.94 / $20.00"), "{wide}");
        assert!(wide.contains("loss"), "{wide}");
        assert!(wide.contains("mean_reward"), "{wide}");
        assert!(wide.contains("entropy"), "{wide}");
        assert!(wide.contains("kl_sample_train"), "{wide}");
        assert!(wide.contains("Recent Ops"), "{wide}");
        assert!(wide.contains("forward_backward"), "{wide}");

        let compact = render_to_string(&m, 64, 14);
        assert!(compact.contains("grpo-math-qwen3-8b"), "{compact}");
        assert!(
            compact.contains("Sampling · 4 running, 8 queued"),
            "{compact}"
        );
    }
}
