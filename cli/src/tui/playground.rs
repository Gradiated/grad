//! Full-screen interactive playground opened after `grad deploy` in an interactive terminal.
//!
//! Lets you chat directly with your freshly deployed model (with live SSE streaming, TTFT and
//! tok/s telemetry, starter prompts, slash commands, and a live deployment inspector), then press
//! `Esc` to exit cleanly and print the copyable curl / Python instructions on the primary screen.
//!
//! Reuses the native-ANSI palette and terminal lifecycle from [`super`] so light and dark themes
//! both work cleanly (`NO_COLOR=1` drops colors).

use std::collections::VecDeque;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers,
};
use crossterm::execute;
use ratatui::layout::{Constraint, Layout, Margin, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding, Paragraph};
use ratatui::Frame;
use serde_json::{json, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;
use unicode_width::UnicodeWidthChar;

use crate::output::{clean_error_text, compact, CliError, CliResult};

use super::{
    bold, dim, fg, kv, modal, panel, row, sep, Term, Tone, ACCENT, BAD, EVAL, GOOD, SPINNER, WARN,
};

const DEFAULT_TEMPERATURE: f64 = 0.7;
const DEFAULT_MAX_TOKENS: u32 = 512;
const WIDE_THRESHOLD: u16 = 96;
const TICK_MS: u64 = 80;
const TOAST_TICKS: u64 = 45; // ~3.6s

/// Whether previous reasoning can be rendered on a plain assistant turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningReplay {
    Never,
    WithAnswer,
    Always,
}

/// Deployment details and credentials handed to the interactive playground.
#[derive(Debug, Clone)]
pub struct PlaygroundConfig {
    pub served: String,
    pub call_as: String,
    pub version: String,
    pub status: String,
    pub artifact_id: String,
    pub format: String,
    pub base_model: String,
    pub endpoint: String,
    pub chat_template_kwargs: Option<Value>,
    pub replay_reasoning: ReasoningReplay,
    pub preserve_whitespace: bool,
    pub auth_token: Option<String>,
    pub auth_is_api_key: bool,
    pub curl: String,
    pub python: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    Notice,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TurnStats {
    pub ttft_ms: Option<u64>,
    pub total_ms: u64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: u64,
    pub tok_per_sec: Option<f64>,
    pub stopped: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    pub reasoning: String,
    pub streaming: bool,
    pub stats: Option<TurnStats>,
    pub tone: Tone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnippetTab {
    Curl,
    Python,
}

/// Text composer with UTF-8-safe cursor editing and sent-prompt history.
#[derive(Debug, Clone, Default)]
pub struct InputBuffer {
    pub text: String,
    /// Byte index into `text` (always on a UTF-8 char boundary).
    pub cursor: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    draft: String,
}

impl InputBuffer {
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set(&mut self, value: String) {
        self.cursor = value.len();
        self.text = value;
        self.history_idx = None;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
    }

    pub fn insert_char(&mut self, ch: char) {
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
        self.history_idx = None;
    }

    pub fn insert_str(&mut self, s: &str) {
        self.text.insert_str(self.cursor, s);
        self.cursor += s.len();
        self.history_idx = None;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = self.prev_boundary(self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
        self.history_idx = None;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        let next = self.next_boundary(self.cursor);
        self.text.drain(self.cursor..next);
        self.history_idx = None;
    }

    pub fn delete_word_back(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prefix = &self.text[..self.cursor];
        let trimmed = prefix.trim_end_matches(|c: char| c.is_whitespace());
        let cut = trimmed
            .rfind(|c: char| c.is_whitespace())
            .map(|idx| idx + trimmed[idx..].chars().next().map_or(1, char::len_utf8))
            .unwrap_or(0);
        self.text.drain(cut..self.cursor);
        self.cursor = cut;
        self.history_idx = None;
    }

    pub fn move_left(&mut self) {
        self.cursor = self.prev_boundary(self.cursor);
    }

    pub fn move_right(&mut self) {
        self.cursor = self.next_boundary(self.cursor);
    }

    pub fn move_home(&mut self) {
        self.cursor = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor = self.text.len();
    }

    pub fn push_history(&mut self, prompt: String) {
        if !prompt.is_empty() && self.history.last().map(String::as_str) != Some(prompt.as_str()) {
            self.history.push(prompt);
        }
        self.history_idx = None;
        self.draft.clear();
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.text = self.history[next_idx].clone();
        self.cursor = self.text.len();
    }

    pub fn history_next(&mut self) {
        let Some(idx) = self.history_idx else {
            return;
        };
        if idx + 1 >= self.history.len() {
            self.history_idx = None;
            self.text = std::mem::take(&mut self.draft);
            self.cursor = self.text.len();
        } else {
            let next = idx + 1;
            self.history_idx = Some(next);
            self.text = self.history[next].clone();
            self.cursor = self.text.len();
        }
    }

    fn prev_boundary(&self, pos: usize) -> usize {
        if pos == 0 {
            return 0;
        }
        self.text[..pos]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn next_boundary(&self, pos: usize) -> usize {
        if pos >= self.text.len() {
            return self.text.len();
        }
        let ch = self.text[pos..].chars().next().unwrap();
        pos + ch.len_utf8()
    }
}

/// Intent emitted by key handling for the async driver loop.
#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    None,
    Send(String),
    StopGeneration,
    CopySnippet(SnippetTab),
    Exit,
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub tone: Tone,
    pub text: String,
    pub expires_at_tick: u64,
}

#[derive(Debug, Clone)]
pub struct ActiveStream {
    stopping: bool,
    pub id: u64,
    pub started_at: Instant,
    pub first_token_at: Option<Instant>,
    pub est_tokens: u64,
}

/// Pure view state for the playground TUI.
pub struct Model {
    pub cfg: PlaygroundConfig,
    pub messages: Vec<ChatMessage>,
    pub input: InputBuffer,
    pub starter_prompts: Vec<String>,
    pub temperature: f64,
    pub max_tokens: u32,
    pub system_prompt: Option<String>,
    pub show_sidebar: bool,
    pub show_help: bool,
    pub show_thinking: bool,
    pub snippet_tab: SnippetTab,
    pub follow: bool,
    pub scroll_from_top: u16,
    pub last_chat_lines: u16,
    pub last_chat_height: u16,
    pub tick: u64,
    pub next_gen_id: u64,
    pub active: Option<ActiveStream>,
    pub supports_streaming: bool,
    pub toast: Option<Toast>,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub completed_turns: u64,
    pub ttft_sum_ms: u64,
    pub ttft_count: u64,
    pub speed_sum: f64,
    pub speed_count: u64,
}

impl Model {
    pub fn new(cfg: PlaygroundConfig) -> Self {
        let starter_prompts = default_starter_prompts(&cfg);
        Self {
            cfg,
            messages: Vec::new(),
            input: InputBuffer::default(),
            starter_prompts,
            temperature: DEFAULT_TEMPERATURE,
            max_tokens: DEFAULT_MAX_TOKENS,
            system_prompt: None,
            show_sidebar: true,
            show_help: false,
            show_thinking: true,
            snippet_tab: SnippetTab::Curl,
            follow: true,
            scroll_from_top: 0,
            last_chat_lines: 0,
            last_chat_height: 0,
            tick: 0,
            next_gen_id: 1,
            active: None,
            supports_streaming: true,
            toast: None,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            completed_turns: 0,
            ttft_sum_ms: 0,
            ttft_count: 0,
            speed_sum: 0.0,
            speed_count: 0,
        }
    }

    pub fn is_streaming(&self) -> bool {
        self.active.is_some()
    }

    fn is_stopping(&self) -> bool {
        self.active.as_ref().is_some_and(|stream| stream.stopping)
    }

    pub fn short_model_name(&self) -> &str {
        self.cfg
            .served
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.cfg.served)
    }

    pub fn set_toast(&mut self, tone: Tone, text: impl Into<String>) {
        self.toast = Some(Toast {
            tone,
            text: text.into(),
            expires_at_tick: self.tick + TOAST_TICKS,
        });
    }

    pub fn on_tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        if self
            .toast
            .as_ref()
            .is_some_and(|t| self.tick >= t.expires_at_tick)
        {
            self.toast = None;
        }
    }

    pub fn start_turn(&mut self, prompt: String, now: Instant) -> u64 {
        self.messages.push(ChatMessage {
            role: Role::User,
            content: prompt,
            reasoning: String::new(),
            streaming: false,
            stats: None,
            tone: Tone::Plain,
        });
        self.messages.push(ChatMessage {
            role: Role::Assistant,
            content: String::new(),
            reasoning: String::new(),
            streaming: true,
            stats: None,
            tone: Tone::Plain,
        });
        let id = self.next_gen_id;
        self.next_gen_id = self.next_gen_id.wrapping_add(1);
        self.active = Some(ActiveStream {
            stopping: false,
            id,
            started_at: now,
            first_token_at: None,
            est_tokens: 0,
        });
        self.follow = true;
        id
    }

    pub fn append_delta(&mut self, id: u64, content: &str, reasoning: &str, now: Instant) {
        let Some(active) = self.active.as_mut().filter(|a| a.id == id) else {
            return;
        };
        if active.first_token_at.is_none() && (!content.is_empty() || !reasoning.is_empty()) {
            active.first_token_at = Some(now);
        }
        let added_chars = content.chars().count() + reasoning.chars().count();
        if added_chars > 0 {
            active.est_tokens = active
                .est_tokens
                .saturating_add(added_chars.div_ceil(4) as u64);
        }
        if let Some(msg) = self
            .messages
            .iter_mut()
            .rev()
            .find(|m| m.role == Role::Assistant && m.streaming)
        {
            msg.content.push_str(content);
            msg.reasoning.push_str(reasoning);
        }
    }

    pub fn finish_turn(
        &mut self,
        id: u64,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        stopped: bool,
        now: Instant,
    ) {
        if self.active.as_ref().is_none_or(|a| a.id != id) {
            return;
        }
        let Some(active) = self.active.take() else {
            return;
        };
        let total_ms = now.saturating_duration_since(active.started_at).as_millis() as u64;
        let ttft_ms = active
            .first_token_at
            .map(|t| t.saturating_duration_since(active.started_at).as_millis() as u64);

        let msg_opt = self
            .messages
            .iter_mut()
            .rev()
            .find(|m| m.role == Role::Assistant && m.streaming);

        let fallback_est = msg_opt
            .as_ref()
            .map(|m| estimate_tokens(&m.content) + estimate_tokens(&m.reasoning))
            .unwrap_or(active.est_tokens);
        let comp = completion_tokens.unwrap_or(fallback_est.max(active.est_tokens));

        let gen_ms = match active.first_token_at {
            Some(first) => {
                let d = now.saturating_duration_since(first).as_millis() as u64;
                if d >= 20 {
                    d
                } else {
                    total_ms.max(1)
                }
            }
            None => total_ms.max(1),
        };
        let tok_per_sec = if comp > 0 && gen_ms > 0 {
            Some((comp as f64) / (gen_ms as f64 / 1000.0))
        } else {
            None
        };

        if let Some(msg) = msg_opt {
            msg.streaming = false;
            msg.stats = Some(TurnStats {
                ttft_ms,
                total_ms,
                prompt_tokens,
                completion_tokens: comp,
                tok_per_sec,
                stopped,
            });
        }

        self.completed_turns = self.completed_turns.saturating_add(1);
        if let Some(p) = prompt_tokens {
            self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(p);
        }
        self.total_completion_tokens = self.total_completion_tokens.saturating_add(comp);
        if let Some(t) = ttft_ms {
            self.ttft_sum_ms = self.ttft_sum_ms.saturating_add(t);
            self.ttft_count = self.ttft_count.saturating_add(1);
        }
        if let Some(s) = tok_per_sec {
            self.speed_sum += s;
            self.speed_count = self.speed_count.saturating_add(1);
        }
    }

    pub fn fail_turn(&mut self, id: u64, error: String) {
        if self.active.as_ref().is_none_or(|a| a.id != id) {
            return;
        }
        self.active = None;
        if let Some(last) = self.messages.last() {
            if last.role == Role::Assistant
                && last.streaming
                && last.content.is_empty()
                && last.reasoning.is_empty()
            {
                self.messages.pop();
            }
        }
        if let Some(msg) = self
            .messages
            .iter_mut()
            .rev()
            .find(|m| m.role == Role::Assistant && m.streaming)
        {
            msg.streaming = false;
        }
        self.messages.push(ChatMessage {
            role: Role::Notice,
            content: error,
            reasoning: String::new(),
            streaming: false,
            stats: None,
            tone: Tone::Bad,
        });
        self.follow = true;
    }

    pub fn push_notice(&mut self, tone: Tone, text: impl Into<String>) {
        self.messages.push(ChatMessage {
            role: Role::Notice,
            content: text.into(),
            reasoning: String::new(),
            streaming: false,
            stats: None,
            tone,
        });
        self.follow = true;
    }

    /// Send completed pairs and the current prompt. Failed and cancelled turns
    /// stay visible locally, but neither their partial answers nor their reasoning
    /// are reliable conversation history.
    pub fn api_messages(&self) -> Vec<Value> {
        let mut out = Vec::new();
        if let Some(sys) = &self.system_prompt {
            out.push(json!({"role": "system", "content": sys}));
        }
        let mut pending_user: Option<&str> = None;
        for msg in &self.messages {
            match msg.role {
                Role::User => {
                    pending_user = Some(&msg.content);
                }
                Role::Assistant if !msg.streaming => {
                    let user = pending_user.take();
                    if msg.stats.as_ref().is_none_or(|stats| stats.stopped) {
                        continue;
                    }
                    // Preserve literal whitespace answers, but don't treat padding
                    // around a reasoning-only response as a visible answer.
                    let has_reasoning = !msg.reasoning.trim().is_empty();
                    let has_answer = !msg.content.trim().is_empty()
                        || (self.cfg.preserve_whitespace
                            && msg.reasoning.is_empty()
                            && !msg.content.is_empty());
                    let replay_reasoning = has_reasoning
                        && match self.cfg.replay_reasoning {
                            ReasoningReplay::Never => false,
                            ReasoningReplay::WithAnswer => has_answer,
                            ReasoningReplay::Always => true,
                        };
                    if !has_answer && !replay_reasoning {
                        // Omit the pair together. The template would render an empty
                        // assistant turn, and a lone prompt breaks role alternation.
                        continue;
                    }
                    if let Some(user_text) = user {
                        out.push(json!({"role": "user", "content": user_text}));
                        let mut reply = json!({"role": "assistant", "content": msg.content});
                        if replay_reasoning {
                            reply["reasoning_content"] = json!(msg.reasoning);
                        }
                        out.push(reply);
                    }
                }
                Role::Assistant if msg.streaming => {
                    if let Some(user_text) = pending_user.take() {
                        out.push(json!({"role": "user", "content": user_text}));
                    }
                }
                _ => {}
            }
        }
        if let Some(user_text) = pending_user {
            out.push(json!({"role": "user", "content": user_text}));
        }
        out
    }

    fn apply_stream_batch(
        &mut self,
        first: Option<StreamEvent>,
        events: &mut UnboundedReceiver<StreamEvent>,
    ) {
        let Some(event) = first else {
            // The request owns every sender. Closure after the queue drains
            // means the worker exited without reporting a terminal result.
            if let Some(active) = &self.active {
                self.fail_turn(
                    active.id,
                    "Chat request ended unexpectedly. Use /retry to try again.".into(),
                );
            }
            return;
        };
        self.apply_stream_event(event);
        // Batch the current backlog without starving keyboard events.
        for _ in 0..events.len() {
            let Ok(queued) = events.try_recv() else { break };
            self.apply_stream_event(queued);
        }
    }

    fn apply_stream_event(&mut self, event: StreamEvent) {
        match event {
            StreamEvent::Delta {
                id,
                content,
                reasoning,
            } => {
                self.append_delta(id, &content, &reasoning, Instant::now());
            }
            StreamEvent::Done {
                id,
                prompt_tokens,
                completion_tokens,
                stopped,
            } => {
                if self.active.as_ref().is_some_and(|active| active.id == id) {
                    self.finish_turn(
                        id,
                        prompt_tokens,
                        completion_tokens,
                        stopped,
                        Instant::now(),
                    );
                    if stopped {
                        self.set_toast(
                            Tone::Warn,
                            "Stopped · not in history. Esc again to exit and show snippets.",
                        );
                    }
                }
            }
            StreamEvent::Failed { id, error } => self.fail_turn(id, error),
            StreamEvent::StreamingUnsupported => self.supports_streaming = false,
        }
    }

    /// Handle one keyboard event and return an action for the driver loop.
    pub fn handle_key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }

        // Ctrl-C always exits immediately.
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            return Action::Exit;
        }

        // Help modal captures Esc / ? / q / Enter.
        if self.show_help {
            if matches!(
                key.code,
                KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') | KeyCode::Enter
            ) {
                self.show_help = false;
            }
            return Action::None;
        }

        match key.code {
            KeyCode::Esc => {
                if let Some(stream) = &mut self.active {
                    stream.stopping = true;
                    return Action::StopGeneration;
                }
                return Action::Exit;
            }
            KeyCode::F(1) => {
                self.show_help = true;
                return Action::None;
            }
            KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.input.is_empty() {
                    return Action::Exit;
                }
                self.input.delete();
                return Action::None;
            }
            KeyCode::Char('i') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.show_sidebar = !self.show_sidebar;
                return Action::None;
            }
            KeyCode::Char('t') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.snippet_tab = match self.snippet_tab {
                    SnippetTab::Curl => SnippetTab::Python,
                    SnippetTab::Python => SnippetTab::Curl,
                };
                return Action::None;
            }
            KeyCode::Char('l') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.clear_chat();
                return Action::None;
            }
            KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.move_home();
                return Action::None;
            }
            KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.move_end();
                return Action::None;
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.clear();
                return Action::None;
            }
            KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.delete_word_back();
                return Action::None;
            }
            KeyCode::Char('j') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.insert_char('\n');
                return Action::None;
            }
            KeyCode::PageUp => {
                self.scroll_up(6);
                return Action::None;
            }
            KeyCode::PageDown => {
                self.scroll_down(6);
                return Action::None;
            }
            KeyCode::Enter => {
                if key.modifiers.contains(KeyModifiers::SHIFT)
                    || key.modifiers.contains(KeyModifiers::ALT)
                {
                    self.input.insert_char('\n');
                    return Action::None;
                }
                return self.submit_input();
            }
            KeyCode::Tab => {
                if self.input.is_empty() && !self.starter_prompts.is_empty() {
                    self.input.set(self.starter_prompts[0].clone());
                } else if self.input.text.starts_with('/') {
                    self.complete_slash_command();
                }
                return Action::None;
            }
            KeyCode::Left => {
                self.input.move_left();
                return Action::None;
            }
            KeyCode::Right => {
                self.input.move_right();
                return Action::None;
            }
            KeyCode::Home => {
                self.input.move_home();
                return Action::None;
            }
            KeyCode::End => {
                self.input.move_end();
                return Action::None;
            }
            KeyCode::Up => {
                if key.modifiers.contains(KeyModifiers::ALT)
                    || key.modifiers.contains(KeyModifiers::CONTROL)
                {
                    self.scroll_up(1);
                } else {
                    self.input.history_prev();
                }
                return Action::None;
            }
            KeyCode::Down => {
                if key.modifiers.contains(KeyModifiers::ALT)
                    || key.modifiers.contains(KeyModifiers::CONTROL)
                {
                    self.scroll_down(1);
                } else {
                    self.input.history_next();
                }
                return Action::None;
            }
            KeyCode::Backspace => {
                self.input.backspace();
                return Action::None;
            }
            KeyCode::Delete => {
                self.input.delete();
                return Action::None;
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.input.is_empty() {
                    if c == '?' {
                        self.show_help = true;
                        return Action::None;
                    }
                    if self.messages.is_empty() && !self.is_streaming() {
                        if let Some(idx) = match c {
                            '1' => Some(0),
                            '2' => Some(1),
                            '3' => Some(2),
                            _ => None,
                        } {
                            if let Some(prompt) = self.starter_prompts.get(idx).cloned() {
                                self.input.push_history(prompt.clone());
                                return Action::Send(prompt);
                            }
                        }
                    }
                }
                self.input.insert_char(c);
                return Action::None;
            }
            _ => {}
        }
        Action::None
    }

    fn scroll_up(&mut self, lines: u16) {
        let max_scroll = self.last_chat_lines.saturating_sub(self.last_chat_height);
        let current = if self.follow {
            max_scroll
        } else {
            self.scroll_from_top.min(max_scroll)
        };
        let next = current.saturating_sub(lines);
        self.scroll_from_top = next;
        self.follow = next >= max_scroll;
    }

    fn scroll_down(&mut self, lines: u16) {
        let max_scroll = self.last_chat_lines.saturating_sub(self.last_chat_height);
        if self.follow {
            return;
        }
        let next = self.scroll_from_top.saturating_add(lines).min(max_scroll);
        self.scroll_from_top = next;
        if next >= max_scroll {
            self.follow = true;
        }
    }

    fn clear_chat(&mut self) {
        if self.is_streaming() {
            self.set_toast(Tone::Warn, "Stop the active response first (Esc)");
            return;
        }
        self.messages.clear();
        self.scroll_from_top = 0;
        self.follow = true;
        self.set_toast(Tone::Quiet, "Conversation cleared");
    }

    fn complete_slash_command(&mut self) {
        const COMMANDS: [&str; 10] = [
            "/clear",
            "/copy",
            "/exit",
            "/help",
            "/info",
            "/key ",
            "/max-tokens ",
            "/retry",
            "/system ",
            "/temp ",
        ];
        let typed = self.input.text.trim();
        let matches: Vec<&str> = COMMANDS
            .iter()
            .copied()
            .filter(|cmd| cmd.starts_with(typed))
            .collect();
        if matches.len() == 1 {
            self.input.set(matches[0].to_string());
        }
    }

    fn submit_input(&mut self) -> Action {
        let raw = self.input.text.trim().to_string();
        if raw.is_empty() {
            return Action::None;
        }
        if raw.starts_with('/') {
            self.input.clear();
            return self.handle_slash_command(&raw);
        }
        if self.is_streaming() {
            self.set_toast(
                Tone::Warn,
                "Wait for the reply to finish or press Esc to stop",
            );
            return Action::None;
        }
        self.input.clear();
        self.input.push_history(raw.clone());
        Action::Send(raw)
    }

    fn handle_slash_command(&mut self, raw: &str) -> Action {
        let (cmd, rest) = match raw.split_once(char::is_whitespace) {
            Some((c, r)) => (c, r.trim()),
            None => (raw, ""),
        };
        match cmd {
            "/exit" | "/quit" | "/q" => Action::Exit,
            "/help" | "/?" => {
                self.show_help = true;
                Action::None
            }
            "/clear" | "/reset" => {
                self.clear_chat();
                Action::None
            }
            "/info" => {
                self.show_sidebar = !self.show_sidebar;
                self.set_toast(
                    Tone::Quiet,
                    if self.show_sidebar {
                        "Inspector panel shown"
                    } else {
                        "Inspector panel hidden"
                    },
                );
                Action::None
            }
            "/copy" => {
                let tab = match rest {
                    "python" | "py" => SnippetTab::Python,
                    "curl" => SnippetTab::Curl,
                    _ => self.snippet_tab,
                };
                Action::CopySnippet(tab)
            }
            "/thinking" => {
                self.show_thinking = !self.show_thinking;
                self.set_toast(
                    Tone::Quiet,
                    if self.show_thinking {
                        "Reasoning display enabled"
                    } else {
                        "Reasoning display hidden"
                    },
                );
                Action::None
            }
            "/temp" | "/temperature" => {
                if rest.is_empty() {
                    self.set_toast(
                        Tone::Plain,
                        format!(
                            "temperature = {:.2}  (use /temp 0.0..2.0)",
                            self.temperature
                        ),
                    );
                } else if let Ok(v) = rest.parse::<f64>() {
                    if v.is_finite() && (0.0..=2.0).contains(&v) {
                        self.temperature = v;
                        self.set_toast(Tone::Good, format!("Temperature set to {:.2}", v));
                    } else {
                        self.set_toast(Tone::Warn, "Temperature must be between 0.0 and 2.0");
                    }
                } else {
                    self.set_toast(Tone::Warn, "Usage: /temp <0.0-2.0>");
                }
                Action::None
            }
            "/max-tokens" | "/max" => {
                if rest.is_empty() {
                    self.set_toast(
                        Tone::Plain,
                        format!("max_tokens = {}  (use /max-tokens <n>)", self.max_tokens),
                    );
                } else if let Ok(v) = rest.parse::<u32>() {
                    if (1..=32_768).contains(&v) {
                        self.max_tokens = v;
                        self.set_toast(Tone::Good, format!("max_tokens set to {}", v));
                    } else {
                        self.set_toast(Tone::Warn, "max_tokens must be between 1 and 32768");
                    }
                } else {
                    self.set_toast(Tone::Warn, "Usage: /max-tokens <1-32768>");
                }
                Action::None
            }
            "/system" => {
                if rest.is_empty() {
                    match &self.system_prompt {
                        Some(s) => self.push_notice(Tone::Plain, format!("System prompt: {s}")),
                        None => self.set_toast(
                            Tone::Quiet,
                            "No system prompt set (use /system <text> or /system off)",
                        ),
                    }
                } else if matches!(rest, "off" | "none" | "clear") {
                    self.system_prompt = None;
                    self.set_toast(Tone::Quiet, "System prompt cleared");
                } else {
                    self.system_prompt = Some(rest.to_string());
                    self.set_toast(Tone::Good, "System prompt updated");
                }
                Action::None
            }
            "/key" => {
                if rest.is_empty() {
                    self.set_toast(Tone::Warn, "Usage: /key grad_...");
                } else {
                    self.cfg.auth_token = Some(rest.to_string());
                    self.cfg.auth_is_api_key = true;
                    self.set_toast(
                        Tone::Good,
                        "API key set for this playground session (not saved to disk)",
                    );
                }
                Action::None
            }
            "/retry" => {
                if self.is_streaming() {
                    self.set_toast(Tone::Warn, "Wait for the current response or press Esc");
                    return Action::None;
                }
                // Drop trailing notices / last assistant reply and resend the last user prompt.
                while self.messages.last().is_some_and(|m| m.role != Role::User) {
                    self.messages.pop();
                }
                if let Some(user) = self.messages.pop() {
                    Action::Send(user.content)
                } else {
                    self.set_toast(Tone::Quiet, "Nothing to retry yet");
                    Action::None
                }
            }
            _ => {
                self.set_toast(
                    Tone::Warn,
                    format!("Unknown command {cmd} — type /help for commands"),
                );
                Action::None
            }
        }
    }
}

fn default_starter_prompts(cfg: &PlaygroundConfig) -> Vec<String> {
    let lower = format!("{} {}", cfg.served, cfg.artifact_id).to_ascii_lowercase();
    if lower.contains("yoda") {
        vec![
            "Explain why small fine-tuned models beat frontier models.".into(),
            "How do I deploy a model to production?".into(),
            "Give me advice on debugging a tricky bug.".into(),
        ]
    } else {
        vec![
            "Hello! Introduce yourself in one sentence.".into(),
            "Explain what you were trained to help with.".into(),
            "Give me a quick example of what you do best.".into(),
        ]
    }
}

fn estimate_tokens(text: &str) -> u64 {
    let chars = text.chars().count();
    if chars == 0 {
        0
    } else {
        chars.div_ceil(4) as u64
    }
}

// ---------------------------------------------------------------- rendering

/// Render one frame of the deploy playground. Pure and deterministic (tested via `TestBackend`).
pub fn draw(f: &mut Frame, m: &Model) {
    let area = f.area();
    if area.width < 20 || area.height < 8 {
        f.render_widget(
            Paragraph::new(Line::styled("Terminal too small for playground", dim())),
            area,
        );
        return;
    }

    let inner = area.inner(Margin::new(1, 0));
    let wide = inner.width >= WIDE_THRESHOLD && m.show_sidebar;
    let composer_h = composer_height(&m.input.text, inner.width.saturating_sub(4));

    let [head1, head2, gap, body, composer, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(5),
        Constraint::Length(composer_h),
        Constraint::Length(1),
    ])
    .areas(inner);

    draw_header(f, head1, head2, m);
    let _ = gap;

    if wide {
        let side_w = (inner.width / 3).clamp(30, 42);
        let [chat_area, side_area] =
            Layout::horizontal([Constraint::Min(40), Constraint::Length(side_w)])
                .spacing(1)
                .areas(body);
        draw_chat_panel(f, chat_area, m);
        draw_sidebar(f, side_area, m);
    } else {
        draw_chat_panel(f, body, m);
    }

    draw_composer(f, composer, m);
    draw_footer(f, foot, m, wide);

    if m.show_help {
        draw_help_modal(f, area, m);
    }
}

fn draw_header(f: &mut Frame, r1: Rect, r2: Rect, m: &Model) {
    let (badge_icon, badge_text, badge_color) = match m.cfg.status.as_str() {
        "production" => ("✓", "live in production", GOOD),
        _ => ("✓", "tested on serving", ACCENT),
    };
    let left1 = Line::from(vec![
        Span::styled(badge_icon, fg(badge_color).add_modifier(Modifier::BOLD)),
        Span::raw(" "),
        Span::styled(m.cfg.served.clone(), bold()),
        Span::raw("  "),
        Span::styled(badge_text, fg(badge_color)),
    ]);
    let right1 = Line::from(vec![
        Span::styled("grad", fg(ACCENT).add_modifier(Modifier::BOLD)),
        Span::styled(" playground", dim()),
    ]);
    row(f, r1, left1, right1);

    let mut left2 = vec![
        Span::styled("  version ", dim()),
        Span::raw(m.cfg.version.clone()),
    ];
    if !m.cfg.base_model.is_empty() {
        left2.push(sep());
        left2.push(Span::styled(m.cfg.format.clone(), dim()));
        left2.push(Span::styled(" · ", dim()));
        left2.push(Span::styled(m.cfg.base_model.clone(), dim()));
    }
    let right2 = if let Some(active) = &m.active {
        let elapsed = active.started_at.elapsed().as_secs_f64();
        let spin = SPINNER[(m.tick as usize) % SPINNER.len()];
        let mut spans = vec![
            Span::styled(spin, fg(ACCENT)),
            Span::raw(" "),
            Span::styled("streaming", fg(ACCENT)),
        ];
        if active.est_tokens > 0 && elapsed > 0.05 {
            spans.push(Span::styled(
                format!(" · {:.0} tok/s", active.est_tokens as f64 / elapsed),
                dim(),
            ));
        }
        spans.push(Span::styled(format!(" · {:.1}s", elapsed), dim()));
        Line::from(spans)
    } else {
        let mut spans = vec![
            Span::styled("●", fg(GOOD)),
            Span::raw(" "),
            Span::styled("ready", dim()),
            Span::styled(format!("  ·  temp {:.1}", m.temperature), dim()),
        ];
        if m.cfg.auth_is_api_key && m.cfg.auth_token.is_none() {
            spans = vec![
                Span::styled("▲", fg(WARN)),
                Span::raw(" "),
                Span::styled("no API key (/key)", fg(WARN)),
            ];
        }
        Line::from(spans)
    };
    row(f, r2, Line::from(left2), right2);
}

fn draw_chat_panel(f: &mut Frame, area: Rect, m: &Model) {
    let mut title_spans = vec![
        Span::styled(" Chat ", bold()),
        Span::styled("─ ", dim()),
        Span::styled(m.cfg.call_as.clone(), fg(ACCENT)),
        Span::raw(" "),
    ];
    if m.system_prompt.is_some() {
        title_spans.push(Span::styled("· sys ", fg(EVAL)));
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(if m.is_streaming() { fg(ACCENT) } else { dim() })
        .title(Line::from(title_spans))
        .padding(Padding::horizontal(1));

    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width == 0 || inner.height == 0 {
        return;
    }

    if m.messages.is_empty() {
        draw_welcome(f, inner, m);
        return;
    }

    let lines = build_chat_lines(m, inner.width as usize);
    let total = lines.len().min(u16::MAX as usize) as u16;
    let visible = inner.height;
    let max_scroll = total.saturating_sub(visible);
    let offset = if m.follow {
        max_scroll
    } else {
        m.scroll_from_top.min(max_scroll)
    };

    f.render_widget(Paragraph::new(lines).scroll((offset, 0)), inner);

    // Subtle scroll indicator when user scrolled up into history.
    if !m.follow && offset < max_scroll && inner.height >= 2 {
        let pill = Line::from(vec![Span::styled(
            format!(" ↓ {} more lines (PgDn) ", max_scroll - offset),
            fg(ACCENT).add_modifier(Modifier::REVERSED),
        )]);
        let w = (pill.width() as u16).min(inner.width);
        let pill_area = Rect {
            x: inner.x + inner.width.saturating_sub(w),
            y: inner.y + inner.height - 1,
            width: w,
            height: 1,
        };
        f.render_widget(Paragraph::new(pill), pill_area);
    }
}

fn draw_welcome(f: &mut Frame, area: Rect, m: &Model) {
    let width = area.width as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled("✦ ", fg(ACCENT).add_modifier(Modifier::BOLD)),
        Span::styled(
            format!("{} is live and ready to chat", m.cfg.served),
            bold(),
        ),
    ]));
    lines.push(Line::from(vec![Span::styled(
        "  Send a message below to test your deployed model live.",
        dim(),
    )]));

    if !m.cfg.auth_is_api_key {
        lines.push(Line::from(Span::styled(
            "  Signed in with grad login",
            dim(),
        )));
    }

    lines.push(Line::default());
    lines.push(Line::from(vec![Span::styled(
        "  Try a starter prompt (press 1, 2, or 3 — or Tab to edit):",
        dim(),
    )]));
    lines.push(Line::default());

    for (idx, prompt) in m.starter_prompts.iter().enumerate() {
        let prefix = format!("   {}  ", idx + 1);
        let wrapped = wrap_text(prompt, width.saturating_sub(prefix.len() + 2).max(16));
        for (i, wline) in wrapped.into_iter().enumerate() {
            if i == 0 {
                lines.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled(
                        format!(" {} ", idx + 1),
                        fg(ACCENT).add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(" "),
                    Span::raw(wline),
                ]));
            } else {
                lines.push(Line::from(vec![Span::raw("      "), Span::raw(wline)]));
            }
        }
    }

    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled("  Press ", dim()),
        Span::styled("Esc", bold()),
        Span::styled(
            " any time to exit and print copyable curl & Python snippets.",
            dim(),
        ),
    ]));

    let pad_top = area.height.saturating_sub(lines.len() as u16) / 3;
    let target = Rect {
        x: area.x,
        y: area.y + pad_top,
        width: area.width,
        height: area.height.saturating_sub(pad_top),
    };
    f.render_widget(Paragraph::new(lines), target);
}

fn build_chat_lines(m: &Model, width: usize) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let content_w = width.saturating_sub(4).max(12);
    let model_label = m.short_model_name().to_string();

    for (idx, msg) in m.messages.iter().enumerate() {
        if idx > 0 {
            lines.push(Line::default());
        }
        match msg.role {
            Role::User => {
                lines.push(Line::from(vec![
                    Span::styled("▸ ", fg(GOOD).add_modifier(Modifier::BOLD)),
                    Span::styled("you", bold()),
                ]));
                for wline in wrap_text(&msg.content, content_w) {
                    lines.push(Line::from(vec![Span::raw("  "), Span::raw(wline)]));
                }
            }
            Role::Assistant => {
                let mut header = vec![
                    Span::styled("✦ ", fg(ACCENT).add_modifier(Modifier::BOLD)),
                    Span::styled(model_label.clone(), fg(ACCENT).add_modifier(Modifier::BOLD)),
                ];
                if msg.streaming {
                    let spin = SPINNER[(m.tick as usize) % SPINNER.len()];
                    header.push(Span::raw("  "));
                    header.push(Span::styled(spin, fg(ACCENT)));
                    if msg.content.is_empty() && msg.reasoning.is_empty() {
                        header.push(Span::styled(" thinking…", dim()));
                    }
                }
                lines.push(Line::from(header));

                let rail = if msg.streaming {
                    Span::styled("▎ ", fg(ACCENT))
                } else {
                    Span::styled("│ ", dim())
                };

                if m.show_thinking && !msg.reasoning.is_empty() {
                    lines.push(Line::from(vec![
                        rail.clone(),
                        Span::styled("reasoning", dim().add_modifier(Modifier::ITALIC)),
                    ]));
                    for wline in wrap_text(&msg.reasoning, content_w) {
                        lines.push(Line::from(vec![rail.clone(), Span::styled(wline, dim())]));
                    }
                    if !msg.content.is_empty() {
                        lines.push(Line::from(vec![rail.clone()]));
                    }
                }

                let wrapped = wrap_text(&msg.content, content_w);
                if wrapped.is_empty() && msg.streaming {
                    lines.push(Line::from(vec![
                        rail.clone(),
                        Span::styled("▍", fg(ACCENT)),
                    ]));
                } else {
                    let last_idx = wrapped.len().saturating_sub(1);
                    for (li, wline) in wrapped.into_iter().enumerate() {
                        let mut spans = vec![rail.clone(), Span::raw(wline)];
                        if msg.streaming && li == last_idx {
                            spans.push(Span::styled("▍", fg(ACCENT)));
                        }
                        lines.push(Line::from(spans));
                    }
                }

                if let Some(stats) = &msg.stats {
                    let mut meta = Vec::new();
                    if stats.stopped {
                        meta.push("stopped · not in history".into());
                    }
                    if let Some(ttft) = stats.ttft_ms {
                        meta.push(format!("{ttft}ms TTFT"));
                    }
                    if let Some(tps) = stats.tok_per_sec {
                        meta.push(format!("{tps:.1} tok/s"));
                    }
                    if let Some(p) = stats.prompt_tokens {
                        meta.push(format!("{} in · {} out tok", p, stats.completion_tokens));
                    } else if stats.completion_tokens > 0 {
                        meta.push(format!("~{} tok", stats.completion_tokens));
                    }
                    if !meta.is_empty() {
                        lines.push(Line::from(vec![
                            Span::raw("  "),
                            Span::styled(meta.join("  ·  "), dim()),
                        ]));
                    }
                }
            }
            Role::Notice => {
                let prefix = match msg.tone {
                    Tone::Bad => Span::styled("✗ ", fg(BAD).add_modifier(Modifier::BOLD)),
                    Tone::Warn => Span::styled("! ", fg(WARN).add_modifier(Modifier::BOLD)),
                    Tone::Good => Span::styled("✓ ", fg(GOOD).add_modifier(Modifier::BOLD)),
                    _ => Span::styled("• ", dim()),
                };
                let style = msg.tone.style();
                for (i, wline) in wrap_text(&msg.content, content_w).into_iter().enumerate() {
                    if i == 0 {
                        lines.push(Line::from(vec![prefix.clone(), Span::styled(wline, style)]));
                    } else {
                        lines.push(Line::from(vec![
                            Span::raw("  "),
                            Span::styled(wline, style),
                        ]));
                    }
                }
            }
        }
    }
    lines
}

fn draw_sidebar(f: &mut Frame, area: Rect, m: &Model) {
    let [deploy_box, session_box, snippet_box] = Layout::vertical([
        Constraint::Length(6),
        Constraint::Length(7),
        Constraint::Min(6),
    ])
    .areas(area);

    // 1. Deployment card
    let d_block = panel("Deployment");
    let d_inner = d_block.inner(deploy_box);
    f.render_widget(d_block, deploy_box);
    let max_val = d_inner.width.saturating_sub(9) as usize;
    let status_span = if m.cfg.status == "production" {
        Span::styled("● production", fg(GOOD))
    } else {
        Span::styled(format!("● {}", m.cfg.status), fg(ACCENT))
    };
    let d_lines = vec![
        Line::from(vec![Span::styled("status  ", dim()), status_span]),
        Line::from(vec![
            Span::styled("model   ", dim()),
            Span::styled(truncate_end(&m.cfg.call_as, max_val), fg(ACCENT)),
        ]),
        Line::from(kv("version", truncate_end(&m.cfg.version, max_val))),
        Line::from(kv(
            "base   ",
            truncate_end(
                if m.cfg.base_model.is_empty() {
                    &m.cfg.format
                } else {
                    &m.cfg.base_model
                },
                max_val,
            ),
        )),
    ];
    f.render_widget(Paragraph::new(d_lines), d_inner);

    // 2. Session stats & sampling params card
    let s_block = panel("Session");
    let s_inner = s_block.inner(session_box);
    f.render_widget(s_block, session_box);
    let avg_ttft = m
        .ttft_sum_ms
        .checked_div(m.ttft_count)
        .map_or_else(|| "-".into(), |ms| format!("{ms}ms"));
    let avg_tps = if m.speed_count > 0 {
        format!("{:.1} tok/s", m.speed_sum / m.speed_count as f64)
    } else {
        "-".into()
    };
    let tok_str = if m.total_prompt_tokens > 0 {
        format!(
            "{} in · {} out",
            compact(m.total_prompt_tokens as i64),
            compact(m.total_completion_tokens as i64)
        )
    } else if m.total_completion_tokens > 0 {
        format!("~{} out", compact(m.total_completion_tokens as i64))
    } else {
        "-".into()
    };
    let s_lines = vec![
        Line::from(kv("turns  ", m.completed_turns.to_string())),
        Line::from(kv("ttft   ", avg_ttft)),
        Line::from(kv("speed  ", avg_tps)),
        Line::from(kv("tokens ", tok_str)),
        Line::from(kv(
            "params ",
            truncate_end(
                &format!("temp {:.1} · max {}", m.temperature, m.max_tokens),
                max_val,
            ),
        )),
    ];
    f.render_widget(Paragraph::new(s_lines), s_inner);

    // 3. Quick-use snippet preview card
    let tab_label = match m.snippet_tab {
        SnippetTab::Curl => "curl",
        SnippetTab::Python => "python",
    };
    let q_block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(dim())
        .title(Line::from(vec![
            Span::styled(" Quick use ", bold()),
            Span::styled(format!("({tab_label} · ^T) "), dim()),
        ]))
        .padding(Padding::horizontal(1));
    let q_inner = q_block.inner(snippet_box);
    f.render_widget(q_block, snippet_box);

    let snip_w = q_inner.width as usize;
    let avail_h = q_inner.height.saturating_sub(2) as usize;
    let mut q_lines: Vec<Line<'static>> = match m.snippet_tab {
        SnippetTab::Curl => vec![
            Line::from(vec![
                Span::styled("POST ", fg(ACCENT).add_modifier(Modifier::BOLD)),
                Span::raw(truncate_end(
                    "/v1/chat/completions",
                    snip_w.saturating_sub(5),
                )),
            ]),
            Line::from(vec![
                Span::styled("model ", dim()),
                Span::styled(
                    truncate_end(&m.cfg.call_as, snip_w.saturating_sub(6)),
                    fg(ACCENT),
                ),
            ]),
            Line::from(vec![
                Span::styled("auth  ", dim()),
                Span::styled(
                    truncate_end("Bearer $GRADIATED_API_KEY", snip_w.saturating_sub(6)),
                    fg(WARN),
                ),
            ]),
        ],
        SnippetTab::Python => vec![
            Line::from(vec![
                Span::styled("from ", fg(EVAL)),
                Span::raw("openai "),
                Span::styled("import ", fg(EVAL)),
                Span::raw("OpenAI"),
            ]),
            Line::from(vec![
                Span::styled("client = ", dim()),
                Span::raw("OpenAI(…)"),
            ]),
            Line::from(vec![
                Span::styled("model=", dim()),
                Span::styled(
                    truncate_end(&format!("\"{}\"", m.cfg.call_as), snip_w.saturating_sub(6)),
                    fg(ACCENT),
                ),
            ]),
        ],
    };
    q_lines.truncate(avail_h);
    if q_inner.height >= 2 {
        while q_lines.len() < avail_h {
            q_lines.push(Line::default());
        }
        q_lines.push(Line::default());
        q_lines.push(Line::from(vec![
            Span::styled("Esc", fg(ACCENT).add_modifier(Modifier::BOLD)),
            Span::styled(" full snippets · ", dim()),
            Span::styled("/copy", bold()),
        ]));
    }
    f.render_widget(Paragraph::new(q_lines), q_inner);
}

fn matching_slash_hints(input: &str) -> String {
    const COMMANDS: [&str; 10] = [
        "/clear",
        "/copy",
        "/exit",
        "/help",
        "/info",
        "/key",
        "/max-tokens",
        "/retry",
        "/system",
        "/temp",
    ];
    let prefix = input.split_whitespace().next().unwrap_or("/");
    let hits: Vec<&str> = COMMANDS
        .iter()
        .copied()
        .filter(|c| c.starts_with(prefix))
        .take(5)
        .collect();
    if hits.is_empty() {
        "Tab complete · Enter run".into()
    } else {
        format!("{} · Tab complete", hits.join("  "))
    }
}

fn composer_height(text: &str, inner_width: u16) -> u16 {
    let w = inner_width.saturating_sub(2).max(10) as usize;
    let lines = wrap_composer_lines(text, text.len(), w).0.len();
    (lines.clamp(1, 4) as u16) + 2
}

fn draw_composer(f: &mut Frame, area: Rect, m: &Model) {
    let title = if m.is_stopping() {
        Line::styled(" Finishing reply… ", bold())
    } else if let Some(toast) = &m.toast {
        Line::from(vec![
            Span::styled(" Message ", bold()),
            Span::styled("─ ", dim()),
            Span::styled(toast.text.clone(), toast.tone.style()),
            Span::raw(" "),
        ])
    } else if m.input.text.starts_with('/') {
        let hints = matching_slash_hints(&m.input.text);
        Line::from(vec![
            Span::styled(" Command ", fg(ACCENT).add_modifier(Modifier::BOLD)),
            Span::styled(format!("─ {hints} "), dim()),
        ])
    } else {
        Line::from(vec![
            Span::styled(" Message ", bold()),
            Span::styled("─ Enter send · Ctrl-J newline · /help ", dim()),
        ])
    };

    let border_style = if m.is_streaming() { dim() } else { fg(ACCENT) };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(border_style)
        .title(title)
        .padding(Padding::horizontal(1));
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width < 3 || inner.height == 0 {
        return;
    }

    if m.input.is_empty() {
        let placeholder = if m.is_stopping() {
            "New input will be queued"
        } else if m.is_streaming() {
            "Generating… press Esc to stop"
        } else if m.messages.is_empty() {
            "Ask your model anything, or press 1-3 for a starter prompt…"
        } else {
            "Send a follow-up message, or press Esc to exit…"
        };
        let line = Line::from(vec![
            Span::styled("❯ ", fg(ACCENT).add_modifier(Modifier::BOLD)),
            Span::styled(" ", Style::new().add_modifier(Modifier::REVERSED)),
            Span::styled(placeholder, dim()),
        ]);
        f.render_widget(Paragraph::new(line), inner);
        return;
    }

    let text_w = inner.width.saturating_sub(2).max(8) as usize;
    let (wrapped, cursor_row) = wrap_composer_lines(&m.input.text, m.input.cursor, text_w);
    let visible_rows = inner.height as usize;
    let start_row = if cursor_row >= visible_rows {
        cursor_row + 1 - visible_rows
    } else {
        0
    };

    let mut rendered: Vec<Line<'static>> = Vec::new();
    for (idx, line_spans) in wrapped
        .into_iter()
        .enumerate()
        .skip(start_row)
        .take(visible_rows)
    {
        let mut spans = Vec::with_capacity(line_spans.len() + 1);
        if idx == 0 {
            spans.push(Span::styled("❯ ", fg(ACCENT).add_modifier(Modifier::BOLD)));
        } else {
            spans.push(Span::styled("  ", dim()));
        }
        spans.extend(line_spans);
        rendered.push(Line::from(spans));
    }
    f.render_widget(Paragraph::new(rendered), inner);
}

fn draw_footer(f: &mut Frame, area: Rect, m: &Model, wide: bool) {
    let left = if m.is_stopping() {
        Line::from(vec![
            Span::styled("Ctrl-C", bold()),
            Span::styled(" exit", dim()),
        ])
    } else if m.is_streaming() {
        Line::from(vec![
            Span::styled("Esc", bold()),
            Span::styled(" stop  ", dim()),
            Span::styled("Ctrl-C", bold()),
            Span::styled(" exit", dim()),
        ])
    } else {
        let mut spans = vec![
            Span::styled("Esc", bold()),
            Span::styled(" exit & show instructions  ", dim()),
            Span::styled("/clear", bold()),
            Span::styled(" reset  ", dim()),
            Span::styled("/temp", bold()),
            Span::styled("  ", dim()),
            Span::styled("/system", bold()),
            Span::styled("  ", dim()),
            Span::styled("/help", bold()),
        ];
        if wide {
            spans.push(Span::styled("  ", dim()));
            spans.push(Span::styled("^I", bold()));
            spans.push(Span::styled(" sidebar", dim()));
        }
        Line::from(spans)
    };
    let right = Line::from(vec![Span::styled("PgUp/PgDn scroll", dim())]);
    row(f, area, left, right);
}

fn draw_help_modal(f: &mut Frame, area: Rect, m: &Model) {
    let r = modal(f, area, 66, 20);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(fg(ACCENT))
        .title(Span::styled(" Playground Help ", bold()))
        .padding(Padding::horizontal(1));
    let inner = block.inner(r);
    f.render_widget(block, r);

    let k = |key: &'static str, what: &'static str| {
        Line::from(vec![
            Span::styled(
                format!("{:<16}", key),
                fg(ACCENT).add_modifier(Modifier::BOLD),
            ),
            Span::raw(what),
        ])
    };

    let lines = vec![
        Line::styled("Keys", bold()),
        k("Enter", "send message (Shift+Enter or Ctrl-J for newline)"),
        k("Esc", "stop streaming, or exit & print usage instructions"),
        k("1 / 2 / 3", "send a starter prompt (when chat is empty)"),
        k("Up / Down", "recall previous prompts"),
        k("PgUp / PgDn", "scroll conversation history"),
        k(
            "Ctrl-I / Ctrl-T",
            "toggle inspector sidebar / switch curl ↔ Python",
        ),
        Line::default(),
        Line::styled("Slash commands", bold()),
        k("/clear", "clear conversation history"),
        k("/retry", "regenerate the last response"),
        k(
            "/temp <0-2>",
            "set sampling temperature (current: see header)",
        ),
        k("/max-tokens <n>", "set max completion tokens"),
        k("/system <text>", "set system prompt (/system off to clear)"),
        k("/copy", "copy curl snippet to clipboard"),
        k("/key <grad_..>", "set API key for this playground session"),
        k("/exit", "exit and print full curl + Python instructions"),
        Line::default(),
        Line::styled(
            format!("Model: {}   (press Esc or Enter to close)", m.cfg.call_as),
            dim(),
        ),
    ];
    f.render_widget(Paragraph::new(lines), inner);
}

// ---------------------------------------------------------------- wrapping helpers

/// Wrap `text` cleanly to `max_width` display columns, preserving explicit newlines.
fn wrap_text(text: &str, max_width: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let max_width = max_width.max(4);
    let mut out = Vec::new();
    for raw_line in text.split('\n') {
        let raw_line = raw_line.trim_end_matches('\r');
        if raw_line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut cur_w = 0usize;
        for token in split_keep_spaces(raw_line) {
            let tok_w: usize = token.chars().map(|c| c.width().unwrap_or(0)).sum();
            if cur_w == 0 && tok_w <= max_width {
                current.push_str(token);
                cur_w = tok_w;
            } else if cur_w + tok_w <= max_width {
                current.push_str(token);
                cur_w += tok_w;
            } else if tok_w > max_width {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                    cur_w = 0;
                }
                for ch in token.chars() {
                    let cw = ch.width().unwrap_or(0);
                    if cur_w + cw > max_width && !current.is_empty() {
                        out.push(std::mem::take(&mut current));
                        cur_w = 0;
                    }
                    current.push(ch);
                    cur_w += cw;
                }
            } else {
                out.push(std::mem::take(&mut current));
                let trimmed = token.trim_start();
                current.push_str(trimmed);
                cur_w = trimmed.chars().map(|c| c.width().unwrap_or(0)).sum();
            }
        }
        out.push(current);
    }
    out
}

fn split_keep_spaces(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_space = false;
    for (idx, ch) in s.char_indices() {
        let sp = ch.is_whitespace();
        if idx > start && sp != in_space {
            parts.push(&s[start..idx]);
            start = idx;
        }
        in_space = sp;
    }
    if start < s.len() {
        parts.push(&s[start..]);
    }
    parts
}

/// Wrap composer text into display lines with an inverted cursor cell, returning `(lines, cursor_row)`.
fn wrap_composer_lines(
    text: &str,
    cursor_byte: usize,
    max_width: usize,
) -> (Vec<Vec<Span<'static>>>, usize) {
    let max_width = max_width.max(4);
    let mut rows: Vec<Vec<Span<'static>>> = vec![Vec::new()];
    let mut cur_w = 0usize;
    let mut cursor_row = 0usize;
    let mut cursor_drawn = false;

    for (idx, ch) in text.char_indices() {
        let is_cursor = idx == cursor_byte;
        if ch == '\n' {
            if is_cursor {
                rows.last_mut().unwrap().push(Span::styled(
                    " ",
                    Style::new().add_modifier(Modifier::REVERSED),
                ));
                cursor_row = rows.len() - 1;
                cursor_drawn = true;
            }
            rows.push(Vec::new());
            cur_w = 0;
            continue;
        }
        let cw = ch.width().unwrap_or(1).max(1);
        if cur_w + cw > max_width && cur_w > 0 {
            rows.push(Vec::new());
            cur_w = 0;
        }
        if is_cursor {
            rows.last_mut().unwrap().push(Span::styled(
                ch.to_string(),
                Style::new().add_modifier(Modifier::REVERSED),
            ));
            cursor_row = rows.len() - 1;
            cursor_drawn = true;
        } else {
            rows.last_mut().unwrap().push(Span::raw(ch.to_string()));
        }
        cur_w += cw;
    }

    if !cursor_drawn {
        if cur_w + 1 > max_width && cur_w > 0 {
            rows.push(Vec::new());
        }
        rows.last_mut().unwrap().push(Span::styled(
            " ",
            Style::new().add_modifier(Modifier::REVERSED),
        ));
        cursor_row = rows.len() - 1;
    }

    (rows, cursor_row)
}

fn truncate_end(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = s.chars().take(keep).collect();
    out.push('…');
    out
}

// ---------------------------------------------------------------- SSE & HTTP client

enum StreamEvent {
    Delta {
        id: u64,
        content: String,
        reasoning: String,
    },
    Done {
        id: u64,
        stopped: bool,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
    },
    Failed {
        id: u64,
        error: String,
    },
    StreamingUnsupported,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ParsedSseChunk {
    content: String,
    reasoning: String,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    finished: bool,
    error: Option<String>,
    done: bool,
}

fn generation_error(value: &Value) -> Option<String> {
    let has_error = match &value["error"] {
        Value::Null | Value::Bool(false) => false,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.trim().is_empty(),
        Value::Object(fields) => !fields.is_empty(),
        Value::Array(items) => !items.is_empty(),
        _ => true,
    };
    if has_error || value["object"] == "error" {
        return Some(clean_error_text(&value.to_string()));
    }
    match value["choices"][0]["finish_reason"].as_str() {
        Some("abort") => Some("The server aborted the generation.".into()),
        Some("error") => Some("The server reported a generation error.".into()),
        _ => None,
    }
}

fn chat_reasoning(message: &Value) -> Option<&str> {
    message["reasoning_content"]
        .as_str()
        .filter(|text| !text.is_empty())
        .or_else(|| message["reasoning"].as_str())
}

/// Parse the joined data fields of one chat completion event.
fn parse_sse_data(payload: &str) -> serde_json::Result<ParsedSseChunk> {
    let trimmed = payload.trim();
    if trimmed == "[DONE]" {
        return Ok(ParsedSseChunk {
            done: true,
            ..Default::default()
        });
    }
    let value: Value = serde_json::from_str(trimmed)?;
    let mut out = ParsedSseChunk {
        error: generation_error(&value),
        ..Default::default()
    };
    if let Some(choice) = value.get("choices").and_then(|c| c.get(0)) {
        out.finished = out.error.is_none()
            && choice["finish_reason"]
                .as_str()
                .is_some_and(|s| !s.is_empty());
        if let Some(delta) = choice.get("delta") {
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                out.content.push_str(c);
            }
            if let Some(r) = chat_reasoning(delta) {
                out.reasoning.push_str(r);
            }
        }
    }
    if let Some(usage) = value.get("usage").and_then(Value::as_object) {
        out.prompt_tokens = usage.get("prompt_tokens").and_then(Value::as_u64);
        out.completion_tokens = usage.get("completion_tokens").and_then(Value::as_u64);
    }
    Ok(out)
}

// Bound one unfinished event, not the length of the conversation or reply.
const MAX_CHAT_EVENT_BYTES: usize = 4 * 1024 * 1024;
const CHAT_HEARTBEATS: &[&str] = &["ping", "keep-alive", "heartbeat"];

#[derive(Default)]
struct ChatStreamDecoder {
    line: Vec<u8>,
    event: String,
    object_depth: usize,
    after_cr: bool,
}

impl ChatStreamDecoder {
    fn has_pending_data(&self) -> bool {
        // The socket may split the field name or stop just before the JSON.
        !self.event.is_empty()
            || (!self.line.is_empty() && b"data:".starts_with(&self.line))
            || self.line.strip_prefix(b"data:").is_some_and(|data| {
                let data = data.trim_ascii_start();
                data.is_empty() || data.starts_with(b"{")
            })
    }

    fn push(&mut self, byte: u8) -> Result<Option<ParsedSseChunk>, &'static str> {
        let after_cr = self.after_cr;
        self.after_cr = byte == b'\r';
        if after_cr && byte == b'\n' {
            return Ok(None);
        }
        if !matches!(byte, b'\r' | b'\n') {
            if self.line.len() + self.event.len() >= MAX_CHAT_EVENT_BYTES {
                return Err("Chat stream event exceeded 4 MiB.");
            }
            self.line.push(byte);
            return Ok(None);
        }
        let result = self.finish_line();
        self.line.clear();
        result
    }

    fn data_field(line: &[u8], pending: bool) -> Result<Option<&str>, &'static str> {
        let Some(raw) = line.strip_prefix(b"data:") else {
            return Ok(None);
        };
        let data = std::str::from_utf8(raw)
            .map_err(|_| "Invalid UTF-8 in chat stream.")?
            .trim();
        if pending && data == "[DONE]" {
            return Err("Incomplete JSON event in chat stream.");
        }
        // OpenAI chat events are JSON objects or [DONE]. Ignore keep-alives.
        if data.is_empty()
            || CHAT_HEARTBEATS.contains(&data)
            || (!pending && !data.starts_with('{') && data != "[DONE]")
        {
            return Ok(None);
        }
        Ok(Some(data))
    }

    fn finish_at_deadline(mut self) -> Result<Option<ParsedSseChunk>, &'static str> {
        // A local cutoff can split a UTF-8 character or a JSON token. Only
        // tolerate incomplete input, never a definite syntax error.
        if let Err(err) = std::str::from_utf8(&self.line) {
            if err.error_len().is_none() {
                self.line.truncate(err.valid_up_to());
            }
        }
        if let Some(data) = Self::data_field(&self.line, !self.event.is_empty())? {
            // Only the unterminated line can still become a heartbeat.
            if !CHAT_HEARTBEATS
                .iter()
                .any(|marker| marker.starts_with(data))
            {
                self.event.push_str(data);
            }
        }
        match parse_sse_data(&self.event) {
            Ok(chunk) => Ok(Some(chunk)),
            Err(err) if err.is_eof() => Ok(None),
            Err(_) => Err("Invalid JSON event in chat stream."),
        }
    }

    fn finish_line(&mut self) -> Result<Option<ParsedSseChunk>, &'static str> {
        if self.line.is_empty() && !self.event.is_empty() {
            return Err("Incomplete JSON event in chat stream.");
        }
        let Some(data) = Self::data_field(&self.line, !self.event.is_empty())? else {
            return Ok(None);
        };
        // A provider can omit blank separators. Scan each data line once,
        // then let serde validate the entire object when its outer brace closes.
        // SSE joins lines with a newline, which cannot occur inside a JSON string.
        let mut quoted = false;
        let mut bytes = data.bytes();
        while let Some(byte) = bytes.next() {
            match byte {
                b'\\' if quoted => {
                    bytes.next();
                }
                b'"' => quoted = !quoted,
                b'{' if !quoted => self.object_depth += 1,
                b'}' if !quoted => {
                    self.object_depth = self
                        .object_depth
                        .checked_sub(1)
                        .ok_or("Invalid JSON event in chat stream.")?;
                }
                _ => {}
            }
        }
        if quoted {
            return Err("Invalid JSON string in chat stream.");
        }
        self.event.push_str(data);
        if self.object_depth == 0 {
            let chunk =
                parse_sse_data(&self.event).map_err(|_| "Invalid JSON event in chat stream.")?;
            self.event.clear();
            return Ok(Some(chunk));
        }
        self.event.push('\n');
        Ok(None)
    }
}

type ChatLogin = std::sync::Arc<crate::oauth::InferenceSession>;

struct ChatRequest {
    oauth: Option<ChatLogin>,
    http: reqwest::Client,
    endpoint: String,
    chat_template_kwargs: Option<Value>,
    auth_token: Option<String>,
    model: String,
    messages: Vec<Value>,
    temperature: f64,
    max_tokens: u32,
    try_stream: bool,
    gen_id: u64,
    tx: UnboundedSender<StreamEvent>,
}

#[derive(Default)]
struct StreamProgress {
    finished: bool,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
}

async fn run_chat_request(req_cfg: ChatRequest, stop: oneshot::Receiver<()>) {
    let mut progress = StreamProgress::default();
    let id = req_cfg.gen_id;
    let tx = req_cfg.tx.clone();
    {
        // Once the provider finishes the choice, even Esc must wait for the
        // bounded trailer read. A late error still invalidates the answer.
        let (choice_finished, trailers) = oneshot::channel();
        let response = read_chat_response(req_cfg, &mut progress, choice_finished);
        tokio::pin!(response);
        tokio::select! {
            biased;
            _ = trailers => return response.await,
            _ = stop => {}
            _ = &mut response => return,
        }
    }
    let _ = tx.send(StreamEvent::Done {
        id,
        stopped: !progress.finished,
        prompt_tokens: progress.prompt_tokens,
        completion_tokens: progress.completion_tokens,
    });
}

async fn read_chat_response(
    req_cfg: ChatRequest,
    progress: &mut StreamProgress,
    choice_finished: oneshot::Sender<()>,
) {
    let ChatRequest {
        oauth,
        http,
        endpoint,
        chat_template_kwargs,
        auth_token,
        model,
        messages,
        temperature,
        max_tokens,
        try_stream,
        gen_id,
        tx,
    } = req_cfg;
    let auth_token = if let Some(login) = oauth.clone() {
        match login.token().await {
            Ok(token) => Some(token),
            Err(err) => {
                let error = match err.code.as_str() {
                    "inference_login_required"
                    | "invalid_grant"
                    | "invalid_target"
                    | "invalid_scope" => {
                        "Run grad login again to authorize inference, or use /key."
                    }
                    "inference_retry_later" | "invalid_inference_response" => {
                        "Wait ten seconds and use /retry."
                    }
                    _ => "Could not renew inference access. Check connectivity and use /retry.",
                };
                let _ = tx.send(StreamEvent::Failed {
                    id: gen_id,
                    error: error.into(),
                });
                return;
            }
        }
    } else {
        auth_token
    };
    let send_once = |stream: bool| {
        let mut body = json!({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        });
        if let Some(kwargs) = &chat_template_kwargs {
            body["chat_template_kwargs"] = kwargs.clone();
        }
        let mut req = http
            .post(&endpoint)
            .header("Accept", "text/event-stream, application/json")
            .json(&body);
        if let Some(tok) = &auth_token {
            req = req.bearer_auth(tok);
        }
        req.send()
    };

    let mut resp = match send_once(try_stream).await {
        Ok(r) => r,
        Err(err) => {
            let _ = tx.send(StreamEvent::Failed {
                id: gen_id,
                error: format!("Request failed: {err}"),
            });
            return;
        }
    };

    // Automatic fallback for servers (like `grad-dev-inference`) that reject `stream: true`.
    if try_stream && resp.status().as_u16() == 400 {
        let body = resp.text().await.unwrap_or_default();
        if body.to_ascii_lowercase().contains("stream") {
            let _ = tx.send(StreamEvent::StreamingUnsupported);
            resp = match send_once(false).await {
                Ok(r) => r,
                Err(err) => {
                    let _ = tx.send(StreamEvent::Failed {
                        id: gen_id,
                        error: format!("Request failed: {err}"),
                    });
                    return;
                }
            };
        } else {
            let _ = tx.send(StreamEvent::Failed {
                id: gen_id,
                error: format_http_error(400, &body, oauth.is_some()),
            });
            return;
        }
    }

    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        if matches!(status, 401 | 403) {
            if let (Some(login), Some(token)) = (&oauth, &auth_token) {
                login.invalidate(token).await;
            }
        }
        let body = resp.text().await.unwrap_or_default();
        let _ = tx.send(StreamEvent::Failed {
            id: gen_id,
            error: format_http_error(status, &body, oauth.is_some()),
        });
        return;
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if content_type.contains("text/event-stream") {
        let mut decoder = ChatStreamDecoder::default();
        let mut stream_error = None;

        // A finish_reason completes the choice. Allow trailing usage or errors,
        // but bound the wait even if a provider keeps sending heartbeats.
        let mut choice_finished = Some(choice_finished);
        let mut trailing_deadline = None;
        let mut extended = false;
        let mut drained_deadline = false;
        let mut handle_chunk = |chunk: ParsedSseChunk| {
            progress.prompt_tokens = chunk.prompt_tokens.or(progress.prompt_tokens);
            progress.completion_tokens = chunk.completion_tokens.or(progress.completion_tokens);
            if !chunk.content.is_empty() || !chunk.reasoning.is_empty() {
                let _ = tx.send(StreamEvent::Delta {
                    id: gen_id,
                    content: chunk.content,
                    reasoning: chunk.reasoning,
                });
            }
            if let Some(error) = chunk.error {
                stream_error = Some(error);
                return true;
            }
            progress.finished |= chunk.finished || chunk.done;
            chunk.done
        };

        'stream: loop {
            let next = match trailing_deadline {
                None => resp.chunk().await,
                Some(deadline) => tokio::select! {
                    biased;
                    // Take one ready chunk at the deadline. Continuous heartbeats
                    // must still yield to the timer on the next iteration.
                    result = resp.chunk(), if !drained_deadline => {
                        drained_deadline = tokio::time::Instant::now() >= deadline;
                        result
                    },
                    _ = tokio::time::sleep_until(deadline) => {
                        // Allow a split usage or error event to finish once.
                        // A trickle of bytes cannot keep moving the deadline.
                        if !extended && decoder.has_pending_data() {
                            extended = true;
                            drained_deadline = false;
                            trailing_deadline = Some(deadline + Duration::from_secs(1));
                            continue;
                        }
                        match decoder.finish_at_deadline() {
                            Ok(Some(chunk)) => { handle_chunk(chunk); }
                            Ok(None) => {}
                            Err(error) => stream_error = Some(error.into()),
                        }
                        break 'stream;
                    },
                },
            };
            let bytes = match next {
                Ok(bytes) => bytes,
                Err(err) => {
                    let _ = tx.send(StreamEvent::Failed {
                        id: gen_id,
                        error: format!("Stream interrupted: {err}"),
                    });
                    return;
                }
            };
            // At a real EOF, validate any pending data before completing.
            for &byte in bytes.as_deref().unwrap_or(b"\n\n") {
                match decoder.push(byte) {
                    Ok(Some(chunk)) => {
                        if chunk.finished && trailing_deadline.is_none() {
                            if let Some(finished) = choice_finished.take() {
                                let _ = finished.send(());
                            }
                            trailing_deadline =
                                Some(tokio::time::Instant::now() + Duration::from_secs(2));
                        }
                        if handle_chunk(chunk) {
                            break 'stream;
                        }
                    }
                    Ok(None) => {}
                    Err(error) => {
                        let _ = tx.send(StreamEvent::Failed {
                            id: gen_id,
                            error: error.into(),
                        });
                        return;
                    }
                }
            }
            if bytes.is_none() {
                break;
            }
        }
        if let Some(error) = stream_error {
            let _ = tx.send(StreamEvent::Failed { id: gen_id, error });
            return;
        }
        if !progress.finished {
            let _ = tx.send(StreamEvent::Failed {
                id: gen_id,
                error: "Stream ended before the completion marker.".into(),
            });
            return;
        }
        let _ = tx.send(StreamEvent::Done {
            id: gen_id,
            stopped: false,
            prompt_tokens: progress.prompt_tokens,
            completion_tokens: progress.completion_tokens,
        });
    } else {
        // Non-streaming JSON response
        let body: Value = match resp.json().await {
            Ok(v) => v,
            Err(err) => {
                let _ = tx.send(StreamEvent::Failed {
                    id: gen_id,
                    error: format!("Invalid JSON response: {err}"),
                });
                return;
            }
        };
        let msg = body
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"));
        let content = msg
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let reasoning = msg.and_then(chat_reasoning).unwrap_or_default().to_owned();
        if !content.is_empty() || !reasoning.is_empty() {
            let _ = tx.send(StreamEvent::Delta {
                id: gen_id,
                content,
                reasoning,
            });
        }
        if let Some(error) = generation_error(&body) {
            let _ = tx.send(StreamEvent::Failed { id: gen_id, error });
            return;
        }
        if !msg.is_some_and(Value::is_object) {
            let _ = tx.send(StreamEvent::Failed {
                id: gen_id,
                error: "Chat response is missing an assistant message.".into(),
            });
            return;
        }
        let prompt_tokens = body
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(Value::as_u64);
        let completion_tokens = body
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_u64);
        let _ = tx.send(StreamEvent::Done {
            id: gen_id,
            stopped: false,
            prompt_tokens,
            completion_tokens,
        });
    }
}

fn format_http_error(status: u16, body: &str, oauth: bool) -> String {
    let cleaned = clean_error_text(body);
    let detail = if cleaned.trim().is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {}", cleaned.trim())
    };
    match status {
        401 | 403 if oauth => format!("{detail}\nHint: Use /retry to renew access. If denied again, check workspace permissions or run grad login."),
        401 | 403 => format!(
            "{detail}\nHint: Inference requires a Gradiated API key (`grad_...`). Run `/key <your-key>` here, or press Esc to see curl/Python instructions."
        ),
        503 => format!(
            "{detail}\nHint: Serving may still be warming up the adapter. Wait a moment and run `/retry`."
        ),
        _ => detail,
    }
}

fn copy_to_clipboard(text: &str) -> bool {
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("pbcopy", &[])]
    } else {
        &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ]
    };
    for (bin, args) in candidates {
        if let Ok(mut child) = Command::new(bin)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                if stdin.write_all(text.as_bytes()).is_ok() {
                    drop(stdin);
                    if child.wait().is_ok_and(|s| s.success()) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

// ---------------------------------------------------------------- driver

struct BracketedPasteGuard;

impl BracketedPasteGuard {
    fn enter() -> Self {
        let _ = execute!(std::io::stdout(), EnableBracketedPaste);
        Self
    }
}

impl Drop for BracketedPasteGuard {
    fn drop(&mut self) {
        let _ = execute!(std::io::stdout(), DisableBracketedPaste);
    }
}

// Keep follow-ups in order until the worker has finalized history. Ctrl-C
// remains available even while waiting for a trailer.
async fn next_input(
    events: &mut UnboundedReceiver<Event>,
    deferred: &mut VecDeque<Event>,
    stopping: bool,
) -> Option<Event> {
    if !stopping {
        if let Some(event) = deferred.pop_front() {
            return Some(event);
        }
        return events.recv().await;
    }
    while let Some(event) = events.recv().await {
        if matches!(&event, Event::Key(key) if key.code == KeyCode::Char('c')
            && key.modifiers.contains(KeyModifiers::CONTROL) && key.kind != KeyEventKind::Release)
        {
            return Some(event);
        }
        // Repeated Esc belongs to the turn being stopped, never the next one.
        if matches!(&event, Event::Key(key) if key.code == KeyCode::Esc) {
            continue;
        }
        deferred.push_back(event);
    }
    None
}

/// Launch the interactive deploy playground on the alternate screen.
/// Returns cleanly once the user presses `Esc` / `Ctrl-C` / `/exit`, restoring the terminal.
pub async fn run(cfg: PlaygroundConfig, oauth: Option<ChatLogin>) -> CliResult<()> {
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(90))
        .build()
        .map_err(|e| CliError::general("http_client_error", e.to_string()))?;

    let mut term = Term::enter()?;
    let _paste_guard = BracketedPasteGuard::enter();
    let mut model = Model::new(cfg);

    let (ev_tx, mut ev_rx) = unbounded_channel::<Event>();
    let mut stream_rx = unbounded_channel::<StreamEvent>().1;

    // Dedicated blocking reader thread for crossterm keyboard/resize events.
    let stop_reader = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_reader_bg = stop_reader.clone();
    std::thread::spawn(move || {
        while !stop_reader_bg.load(std::sync::atomic::Ordering::Relaxed) {
            if event::poll(Duration::from_millis(40)).unwrap_or(false) {
                if let Ok(ev) = event::read() {
                    if ev_tx.send(ev).is_err() {
                        break;
                    }
                }
            }
        }
    });

    let mut stop_request: Option<oneshot::Sender<()>> = None;
    let mut ticker = tokio::time::interval(Duration::from_millis(TICK_MS));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // Paint initial frame and capture layout dimensions.
    draw_and_measure(&mut term, &mut model)?;

    let mut dirty = false;
    let mut deferred_input = VecDeque::new();
    loop {
        let stopping = model.is_stopping();
        tokio::select! {
            _ = ticker.tick() => {
                let had_toast = model.toast.is_some();
                model.on_tick();
                if model.is_streaming() || (had_toast && model.toast.is_none()) || dirty {
                    draw_and_measure(&mut term, &mut model)?;
                    dirty = false;
                }
            }
            Some(ev) = next_input(&mut ev_rx, &mut deferred_input, stopping) => {
                match ev {
                    Event::Key(key) => {
                        match model.handle_key(key) {
                            Action::None => {
                                dirty = true;
                            }
                            Action::Exit => break,
                            Action::StopGeneration => {
                                dirty = true;
                                if let Some(stop) = stop_request.take() {
                                    let _ = stop.send(());
                                }
                            }
                            Action::CopySnippet(tab) => {
                                let (label, snippet) = match tab {
                                    SnippetTab::Curl => ("curl", model.cfg.curl.as_str()),
                                    SnippetTab::Python => ("Python", model.cfg.python.as_str()),
                                };
                                if copy_to_clipboard(snippet) {
                                    model.set_toast(
                                        Tone::Good,
                                        format!("Copied {label} snippet to clipboard"),
                                    );
                                } else {
                                    model.set_toast(
                                        Tone::Warn,
                                        "Clipboard unavailable — press Esc to print snippets",
                                    );
                                }
                                dirty = true;
                            }
                            Action::Send(prompt) => {
                                let now = Instant::now();
                                let gen_id = model.start_turn(prompt, now);
                                let payload_messages = model.api_messages();
                                let (stream_tx, events) = unbounded_channel();
                                stream_rx = events;
                                let (stop, cancelled) = oneshot::channel();
                                stop_request = Some(stop);
                                tokio::spawn(run_chat_request(ChatRequest {
                                    http: http.clone(),
                                    endpoint: model.cfg.endpoint.clone(),
                                    chat_template_kwargs: model.cfg.chat_template_kwargs.clone(),
                                    oauth: if model.cfg.auth_is_api_key { None } else { oauth.clone() },
                                    auth_token: model.cfg.auth_token.clone(),
                                    model: model.cfg.call_as.clone(),
                                    messages: payload_messages,
                                    temperature: model.temperature,
                                    max_tokens: model.max_tokens,
                                    try_stream: model.supports_streaming,
                                    gen_id,
                                    tx: stream_tx,
                                }, cancelled));
                                dirty = true;
                            }
                        }
                    }
                    Event::Paste(text) => {
                        model.input.insert_str(&text);
                        dirty = true;
                    }
                    Event::Resize(_, _) => {
                        dirty = true;
                    }
                    _ => {}
                }
                if dirty {
                    draw_and_measure(&mut term, &mut model)?;
                    dirty = false;
                }
            }
            first = stream_rx.recv(), if model.is_streaming() => {
                model.apply_stream_batch(first, &mut stream_rx);
                if !model.is_streaming() {
                    stop_request = None;
                }
                draw_and_measure(&mut term, &mut model)?;
                dirty = false;
            }
        }
    }

    stop_reader.store(true, std::sync::atomic::Ordering::Relaxed);
    drop(term);
    Ok(())
}

fn draw_and_measure(term: &mut Term, m: &mut Model) -> std::io::Result<()> {
    let mut measured = (0u16, 0u16);
    term.draw_with(|f| {
        let area = f.area();
        if area.width >= 20 && area.height >= 8 {
            let inner = area.inner(Margin::new(1, 0));
            let wide = inner.width >= WIDE_THRESHOLD && m.show_sidebar;
            let composer_h = composer_height(&m.input.text, inner.width.saturating_sub(4));
            let body_h = inner.height.saturating_sub(4 + composer_h);
            let chat_w = if wide {
                let side_w = (inner.width / 3).clamp(30, 42);
                inner.width.saturating_sub(side_w + 1)
            } else {
                inner.width
            };
            let inner_chat_w = chat_w.saturating_sub(4) as usize;
            let inner_chat_h = body_h.saturating_sub(2);
            let total_lines = build_chat_lines(m, inner_chat_w)
                .len()
                .min(u16::MAX as usize) as u16;
            measured = (total_lines, inner_chat_h);
        }
        draw(f, m);
    })?;
    m.last_chat_lines = measured.0;
    m.last_chat_height = measured.1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn sample_config() -> PlaygroundConfig {
        PlaygroundConfig {
            served: "acme/yoda".into(),
            call_as: "acme/yoda".into(),
            version: "2026-12-14-1".into(),
            status: "production".into(),
            artifact_id: "yoda@2026-12-14-1".into(),
            format: "peft_lora".into(),
            base_model: "qwen/qwen3.5-0.8b".into(),
            endpoint: "https://api.gradiated.com/v1/chat/completions".into(),
            chat_template_kwargs: None,
            replay_reasoning: ReasoningReplay::Never,
            preserve_whitespace: false,
            auth_token: Some("grad_test_key".into()),
            auth_is_api_key: true,
            curl: "curl https://api.gradiated.com/v1/chat/completions \\\n  -H \"Authorization: Bearer $GRADIATED_API_KEY\" \\\n  -d '{\"model\":\"acme/yoda\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'".into(),
            python: "import os\nfrom openai import OpenAI\n\nclient = OpenAI(base_url=\"https://api.gradiated.com/v1\", api_key=os.environ[\"GRADIATED_API_KEY\"])\nreply = client.chat.completions.create(model=\"acme/yoda\", messages=[{\"role\": \"user\", \"content\": \"Hello\"}])\nprint(reply.choices[0].message.content)".into(),
        }
    }

    fn render_to_string(m: &Model, w: u16, h: u16) -> String {
        let backend = TestBackend::new(w, h);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| draw(f, m)).unwrap();
        let buf = terminal.backend().buffer();
        let mut lines = Vec::new();
        for y in 0..h {
            let mut row = String::new();
            for x in 0..w {
                row.push_str(buf[(x, y)].symbol());
            }
            lines.push(row.trim_end().to_string());
        }
        lines.join("\n")
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn renders_wide_welcome_screen_with_sidebar_and_yoda_starters() {
        let m = Model::new(sample_config());
        let screen = render_to_string(&m, 116, 28);
        assert!(
            screen.contains("✓ acme/yoda  live in production"),
            "{screen}"
        );
        assert!(screen.contains("grad playground"), "{screen}");
        assert!(
            screen.contains("acme/yoda is live and ready to chat"),
            "{screen}"
        );
        assert!(
            screen.contains("Explain why small fine-tuned models"),
            "{screen}"
        );
        assert!(screen.contains("Deployment"), "{screen}");
        assert!(screen.contains("Session"), "{screen}");
        assert!(screen.contains("Quick use"), "{screen}");
        assert!(screen.contains("Esc exit & show instructions"), "{screen}");
    }

    #[test]
    fn renders_compact_layout_without_sidebar_on_narrow_terminal() {
        let m = Model::new(sample_config());
        let screen = render_to_string(&m, 80, 24);
        assert!(screen.contains("✓ acme/yoda"), "{screen}");
        assert!(
            screen.contains("acme/yoda is live and ready to chat"),
            "{screen}"
        );
        assert!(
            !screen.contains("Quick use"),
            "sidebar should hide below 96 cols:\n{screen}"
        );
    }

    #[test]
    fn renders_streaming_and_completed_turns_with_metrics() {
        let mut m = Model::new(sample_config());
        let t0 = Instant::now();
        let id = m.start_turn("Why are small models good?".into(), t0);
        m.append_delta(
            id,
            "Fast and cheap, small models are.",
            "",
            t0 + Duration::from_millis(85),
        );

        let streaming = render_to_string(&m, 110, 26);
        assert!(
            streaming.contains("Why are small models good?"),
            "{streaming}"
        );
        assert!(
            streaming.contains("Fast and cheap, small models are."),
            "{streaming}"
        );
        assert!(streaming.contains("streaming"), "{streaming}");

        m.finish_turn(
            id,
            Some(18),
            Some(12),
            false,
            t0 + Duration::from_millis(325),
        );
        let done = render_to_string(&m, 110, 26);
        assert!(done.contains("85ms TTFT"), "{done}");
        assert!(done.contains("18 in · 12 out tok"), "{done}");
        assert!(done.contains("turns   1"), "{done}");
        assert!(done.contains("params  temp 0.7 · max 512"), "{done}");
        assert!(done.contains("POST /v1/chat/completions"), "{done}");
    }

    #[test]
    fn prior_reasoning_follows_the_playground_replay_setting() {
        for replay in [
            ReasoningReplay::Never,
            ReasoningReplay::WithAnswer,
            ReasoningReplay::Always,
        ] {
            let mut cfg = sample_config();
            cfg.replay_reasoning = replay;
            let mut model = Model::new(cfg);
            let now = Instant::now();
            let id = model.start_turn("first".into(), now);
            model.append_delta(id, "answer", "prior reasoning", now);
            model.finish_turn(id, None, None, false, now);
            let id = model.start_turn("second".into(), now);
            model.append_delta(id, "plain", "", now);
            model.finish_turn(id, None, None, false, now);
            model.start_turn("third".into(), now);

            let mut first_reply = json!({"role":"assistant", "content":"answer"});
            if replay != ReasoningReplay::Never {
                first_reply["reasoning_content"] = json!("prior reasoning");
            }
            assert_eq!(
                model.api_messages(),
                vec![
                    json!({"role":"user", "content":"first"}),
                    first_reply,
                    json!({"role":"user", "content":"second"}),
                    json!({"role":"assistant", "content":"plain"}),
                    json!({"role":"user", "content":"third"}),
                ]
            );
        }
    }

    #[test]
    fn whitespace_answers_follow_the_serving_template() {
        for (preserve, reasoning, replay) in
            [(false, "", false), (true, "", true), (true, " \n", false)]
        {
            let mut cfg = sample_config();
            cfg.preserve_whitespace = preserve;
            let mut m = Model::new(cfg);
            let now = Instant::now();
            let id = m.start_turn("send a newline".into(), now);
            m.append_delta(id, "\n", reasoning, now);
            m.finish_turn(id, None, None, false, now);
            let mut expected = Vec::new();
            if replay {
                expected.push(json!({"role":"user","content":"send a newline"}));
                expected.push(json!({"role":"assistant","content":"\n"}));
            }
            assert_eq!(m.api_messages(), expected);
        }
    }

    #[test]
    fn reasoning_only_history_requires_a_completed_turn_and_replay() {
        for preserve in [
            ReasoningReplay::Never,
            ReasoningReplay::WithAnswer,
            ReasoningReplay::Always,
        ] {
            let mut cfg = sample_config();
            cfg.replay_reasoning = preserve;
            let mut model = Model::new(cfg);
            let now = Instant::now();

            let id = model.start_turn("failed".into(), now);
            model.append_delta(id, "failed text", "incomplete", now);
            model.fail_turn(id, "connection lost".into());
            let id = model.start_turn("cancelled".into(), now);
            model.append_delta(id, "stopped text", "interrupted", now);
            model.finish_turn(id, None, None, true, now);
            let id = model.start_turn("question".into(), now);
            model.append_delta(id, "", "partial solution", now);
            model.finish_turn(id, None, Some(512), false, now);
            model.start_turn("continue".into(), now);

            let mut expected = Vec::new();
            if preserve == ReasoningReplay::Always {
                expected.push(json!({"role":"user", "content":"question"}));
                expected.push(json!({"role":"assistant", "content":"", "reasoning_content":"partial solution"}));
            }
            expected.push(json!({"role":"user", "content":"continue"}));
            assert_eq!(model.api_messages(), expected);
        }
    }

    #[tokio::test]
    async fn cancellation_defers_followups_in_order_but_allows_ctrl_c() {
        let (tx, mut rx) = unbounded_channel();
        let mut deferred = VecDeque::new();
        let followup = [Event::Paste("next".into()), Event::Key(key(KeyCode::Enter))];
        tx.send(Event::Key(key(KeyCode::Esc))).unwrap();
        for event in &followup {
            tx.send(event.clone()).unwrap();
        }
        tx.send(Event::Key(key(KeyCode::Esc))).unwrap();
        let exit = Event::Key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        tx.send(exit.clone()).unwrap();
        drop(tx);
        assert_eq!(next_input(&mut rx, &mut deferred, true).await, Some(exit));
        for event in followup {
            assert_eq!(next_input(&mut rx, &mut deferred, false).await, Some(event));
        }
        assert!(deferred.is_empty());
    }

    #[tokio::test]
    async fn worker_exit_drains_queued_completion_or_fails_the_turn() {
        for completed in [false, true] {
            let mut m = Model::new(sample_config());
            let id = m.start_turn("hi".into(), Instant::now());
            let (tx, mut rx) = unbounded_channel();
            tx.send(StreamEvent::Delta {
                id,
                content: "hello".into(),
                reasoning: String::new(),
            })
            .unwrap();
            if completed {
                tx.send(StreamEvent::Done {
                    id,
                    stopped: false,
                    prompt_tokens: Some(3),
                    completion_tokens: Some(2),
                })
                .unwrap();
            }
            drop(tx);
            assert_eq!(m.handle_key(key(KeyCode::Esc)), Action::StopGeneration);
            m.apply_stream_batch(rx.recv().await, &mut rx);
            if !completed {
                m.apply_stream_batch(rx.recv().await, &mut rx);
                assert!(m.messages.last().unwrap().content.contains("/retry"));
            }
            assert_eq!(m.handle_key(key(KeyCode::Esc)), Action::Exit);
            assert!(m.toast.is_none());
            assert_eq!(m.api_messages().is_empty(), !completed);
        }
    }

    #[test]
    fn key_handling_starter_prompts_slash_commands_and_esc() {
        let mut m = Model::new(sample_config());

        // Pressing '1' on empty chat sends starter prompt #1.
        let action = m.handle_key(key(KeyCode::Char('1')));
        assert_eq!(
            action,
            Action::Send("Explain why small fine-tuned models beat frontier models.".into())
        );

        // Esc while streaming stops generation first; Esc when idle exits.
        let t0 = Instant::now();
        let id = m.start_turn("hi".into(), t0);
        m.append_delta(id, "partial answer", "", t0);
        assert_eq!(m.handle_key(key(KeyCode::Esc)), Action::StopGeneration);
        for width in [32, 80] {
            let screen = render_to_string(&m, width, 24);
            assert!(screen.contains("Finishing reply"), "{screen}");
            assert!(!screen.contains("Esc to stop"));
        }
        m.apply_stream_event(StreamEvent::Done {
            id,
            stopped: true,
            prompt_tokens: None,
            completion_tokens: None,
        });
        assert!(render_to_string(&m, 80, 24).contains("Esc again to exit"));
        m.toast = None;
        for width in [32, 80] {
            let screen = render_to_string(&m, width, 24);
            assert!(screen.contains("partial answer"));
            assert!(screen.contains("stopped · not in history"), "{screen}");
        }
        assert_eq!(m.handle_key(key(KeyCode::Esc)), Action::Exit);

        // Slash commands update state cleanly.
        m.input.set("/temp 0.25".into());
        assert_eq!(m.handle_key(key(KeyCode::Enter)), Action::None);
        assert!((m.temperature - 0.25).abs() < 1e-6);

        m.input.set("/system Speak like Yoda".into());
        assert_eq!(m.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(m.system_prompt.as_deref(), Some("Speak like Yoda"));
        let api_msgs = m.api_messages();
        assert_eq!(api_msgs[0]["role"], "system");
        assert_eq!(api_msgs[0]["content"], "Speak like Yoda");

        m.input.set("/help".into());
        assert_eq!(m.handle_key(key(KeyCode::Enter)), Action::None);
        assert!(m.show_help);
        let help_screen = render_to_string(&m, 100, 26);
        assert!(help_screen.contains("Playground Help"), "{help_screen}");
        // Esc closes help modal without exiting playground.
        assert_eq!(m.handle_key(key(KeyCode::Esc)), Action::None);
        assert!(!m.show_help);
    }

    async fn chat_events(
        content_type: &'static str,
        body: String,
    ) -> tokio::sync::mpsc::UnboundedReceiver<StreamEvent> {
        let (endpoint, server) = crate::tui::tests::serve(vec![(200, content_type, body)]).await;
        let rx = chat_events_from(endpoint).await;
        server.await.unwrap();
        rx
    }

    async fn chat_events_from(
        endpoint: String,
    ) -> tokio::sync::mpsc::UnboundedReceiver<StreamEvent> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let (_stop, cancelled) = oneshot::channel();
        run_chat_request(test_chat_request(endpoint, tx), cancelled).await;
        rx
    }

    fn test_chat_request(endpoint: String, tx: UnboundedSender<StreamEvent>) -> ChatRequest {
        ChatRequest {
            oauth: None,
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
            endpoint,
            chat_template_kwargs: None,
            auth_token: None,
            model: "test".into(),
            messages: vec![json!({"role":"user","content":"question"})],
            temperature: 0.0,
            max_tokens: 512,
            try_stream: true,
            gen_id: 1,
            tx,
        }
    }

    async fn open_chat_stream(body: String) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            assert!(socket.read(&mut [0; 8192]).await.unwrap() > 0);
            let response =
                format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n{body}");
            socket.write_all(response.as_bytes()).await.unwrap();
            // Hold the response open until the client finishes.
            socket.read_to_end(&mut Vec::new()).await.unwrap();
        });
        (endpoint, server)
    }

    #[tokio::test]
    async fn escape_preserves_usage_and_waits_for_a_delayed_error_after_finish() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        for (reason, trailing_error) in [
            ("stop", true),
            ("stop", false),
            ("error", false),
            ("", false),
        ] {
            let choice = json!({"delta":{"content":"answer"}, "finish_reason":reason});
            let chunk =
                json!({"choices":[choice], "usage":{"prompt_tokens":35,"completion_tokens":12}});
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let (tx, mut rx) = unbounded_channel();
            let (stop, cancelled) = oneshot::channel();
            let worker = tokio::spawn(run_chat_request(test_chat_request(endpoint, tx), cancelled));
            let (mut socket, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
                .await
                .unwrap()
                .unwrap();
            assert!(
                tokio::time::timeout(Duration::from_secs(2), socket.read(&mut [0; 8192]))
                    .await
                    .unwrap()
                    .unwrap()
                    > 0
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {chunk}\n\ndata: "
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            let mut m = Model::new(sample_config());
            m.start_turn("question".into(), Instant::now());
            let delta = tokio::time::timeout(Duration::from_secs(2), rx.recv())
                .await
                .unwrap()
                .unwrap();
            m.apply_stream_event(delta);
            assert_eq!(m.handle_key(key(KeyCode::Esc)), Action::StopGeneration);
            let _ = stop.send(());
            if reason == "stop" {
                // The socket has sent only "data: " at the original deadline.
                // Advance the clock without sleeping through the grace window.
                tokio::time::pause();
                tokio::time::advance(Duration::from_millis(2100)).await;
                tokio::task::yield_now().await;
                assert!(!worker.is_finished());
                tokio::time::resume();
                let trailer = if trailing_error {
                    "{\"object\":\"error\"}\n\n"
                } else {
                    "{\"usage\":{\"completion_tokens\":18}}\n\ndata: [DONE]\n\n"
                };
                socket.write_all(trailer.as_bytes()).await.unwrap();
            }
            tokio::time::timeout(Duration::from_secs(1), worker)
                .await
                .unwrap()
                .unwrap();
            let terminal = rx.try_recv().unwrap();
            assert_eq!(
                matches!(terminal, StreamEvent::Failed { .. }),
                reason == "error" || trailing_error
            );
            m.apply_stream_event(terminal);
            assert!(rx.try_recv().is_err());
            assert!(!m.is_streaming());
            assert_eq!(
                m.api_messages().is_empty(),
                reason != "stop" || trailing_error
            );
            if reason.is_empty() || (reason == "stop" && !trailing_error) {
                assert_eq!(m.total_prompt_tokens, 35);
                assert_eq!(
                    m.total_completion_tokens,
                    if reason == "stop" { 18 } else { 12 }
                );
            }
        }
    }

    async fn finished_reply_with_trailer(trailer: &str) -> StreamEvent {
        let body = format!(
            "data: {{\"choices\":[{{\"finish_reason\":\"stop\"}}]}}\n\ndata: {{\"usage\":{{\"completion_tokens\":12}}}}\n\n{trailer}"
        );
        let (endpoint, server) = open_chat_stream(body).await;
        let mut rx = tokio::time::timeout(Duration::from_secs(6), chat_events_from(endpoint))
            .await
            .expect("playground waited for the server to disconnect");
        server.await.unwrap();
        rx.try_recv().unwrap()
    }

    #[test]
    fn only_a_pending_json_event_extends_the_deadline() {
        for line in [": keep-al", "event: ping", "data: ping", "data: pi"] {
            let decoder = ChatStreamDecoder {
                line: line.as_bytes().to_vec(),
                ..Default::default()
            };
            assert!(!decoder.has_pending_data(), "{line}");
        }
        for line in ["d", "data", "data:", "data: ", "data:  {"] {
            let decoder = ChatStreamDecoder {
                line: line.as_bytes().to_vec(),
                ..Default::default()
            };
            assert!(decoder.has_pending_data(), "{line}");
        }
        let mut decoder = ChatStreamDecoder::default();
        for &byte in br#"data: {"usage":{"completion_tokens":"# {
            assert!(decoder.push(byte).unwrap().is_none());
        }
        assert!(decoder.has_pending_data());
        let chunk = b"12}}\n"
            .iter()
            .find_map(|&byte| decoder.push(byte).unwrap())
            .unwrap();
        assert_eq!(chunk.completion_tokens, Some(12));
        assert!(!decoder.has_pending_data());
    }

    #[tokio::test]
    async fn finished_choice_keeps_usage_despite_an_incomplete_trailer() {
        let event = finished_reply_with_trailer(r#"data: {"metadata":"#).await;
        assert!(matches!(
            event,
            StreamEvent::Done {
                completion_tokens: Some(12),
                ..
            }
        ));
    }

    #[tokio::test]
    async fn deadline_rejects_malformed_unterminated_trailer() {
        let event = finished_reply_with_trailer(r#"data: {"object":"error","message":}"#).await;
        assert!(matches!(event, StreamEvent::Failed { .. }));
    }

    #[test]
    fn deadline_distinguishes_partial_data_from_invalid_or_complete_events() {
        let decode = |bytes: &[u8]| {
            let mut decoder = ChatStreamDecoder::default();
            for &byte in bytes {
                assert!(decoder.push(byte).unwrap().is_none());
            }
            decoder.finish_at_deadline()
        };
        assert_eq!(decode(b"data: {\"key\":\"\xe2\x82"), Ok(None));
        assert_eq!(decode(b"data: {\"usage\":\n"), Ok(None));
        for prefix in ["pi", "keep-al", "heartbea"] {
            let trailer = format!("data: {{\"usage\":\ndata: {prefix}");
            assert_eq!(decode(trailer.as_bytes()), Ok(None));
            assert!(decode(format!("{trailer}\n").as_bytes()).is_err());
        }
        assert!(decode(b"data: {\"usage\":\ndata: pings").is_err());
        assert!(decode(b"data: {\"usage\":bad\n").is_err());
        assert!(decode(b"data: {\"key\":\"\xff").is_err());
        assert!(decode(br#"data: {"object":"error"}"#)
            .unwrap()
            .unwrap()
            .error
            .is_some());
    }

    #[test]
    fn multiline_chat_objects_ignore_braces_and_escaped_quotes_in_strings() {
        let mut decoder = ChatStreamDecoder::default();
        let data = concat!(
            "data: {\"choices\":[\n",
            "data: ping\n",
            r#"data: {"delta":{"content":"} \" { \\ }"}}"#,
            "\n",
            "data: ],\"usage\":{\"completion_tokens\":5}\n",
            "data: }\n",
        );
        let mut chunks = data.bytes().filter_map(|b| decoder.push(b).unwrap());
        let chunk = chunks.next().unwrap();
        assert_eq!(chunk.content, "} \" { \\ }");
        assert_eq!(chunk.completion_tokens, Some(5));
        assert!(chunks.next().is_none());
    }

    #[test]
    fn chat_decoder_dispatches_before_eof_and_bounds_pending_bytes() {
        let mut decoder = ChatStreamDecoder::default();
        for byte in b": ignored \xff\n" {
            assert!(decoder.push(*byte).unwrap().is_none());
        }
        for byte in b"data: [DONE]" {
            assert!(decoder.push(*byte).unwrap().is_none());
        }
        assert!(decoder.push(b'\n').unwrap().unwrap().done);

        let mut decoder = ChatStreamDecoder {
            event: "x".repeat(MAX_CHAT_EVENT_BYTES - 1),
            ..Default::default()
        };
        assert!(decoder.push(b'a').unwrap().is_none());
        assert!(decoder.push(b'b').is_err());
    }

    #[tokio::test]
    async fn chat_falls_back_to_reasoning_when_reasoning_content_is_null() {
        let reply = json!({"reasoning_content":null,"reasoning":"step 1"});
        let chunk = json!({"choices":[{"delta":reply}]});
        for (mime, body) in [
            (
                "text/event-stream",
                format!("data: {chunk}\n\ndata: [DONE]\n\n"),
            ),
            (
                "application/json",
                json!({"choices":[{"message":reply}]}).to_string(),
            ),
        ] {
            let mut rx = chat_events(mime, body).await;
            assert!(
                matches!(rx.try_recv(), Ok(StreamEvent::Delta { reasoning, .. }) if reasoning == "step 1"),
                "{mime}"
            );
            assert!(matches!(rx.try_recv(), Ok(StreamEvent::Done { .. })));
        }
    }

    #[tokio::test]
    async fn empty_error_placeholders_do_not_fail_valid_replies() {
        for placeholder in [
            Value::Null,
            json!(false),
            json!(0),
            json!("  "),
            json!({}),
            json!([]),
        ] {
            let response = json!({
                "choices": [{"message":{"content":"ok"},"finish_reason":"stop"}],
                "error": placeholder
            });
            let mut rx = chat_events("application/json", response.to_string()).await;
            assert!(
                matches!(rx.try_recv(), Ok(StreamEvent::Delta {content, ..}) if content == "ok")
            );
            assert!(
                matches!(rx.try_recv(), Ok(StreamEvent::Done { .. })),
                "{placeholder}"
            );
        }
    }

    #[tokio::test]
    async fn placeholder_without_a_chat_message_is_not_a_completion() {
        let mut rx = chat_events(
            "application/json",
            json!({"error": {}, "message": "generation failed"}).to_string(),
        )
        .await;
        assert!(matches!(rx.try_recv(), Ok(StreamEvent::Failed { .. })));
    }

    #[tokio::test]
    async fn chat_heartbeats_do_not_swallow_consecutive_deltas() {
        let delta = r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#;
        let mut rx = chat_events(
            "text/event-stream",
            format!("data:\ndata:  \n{delta}\ndata: ping\n{delta}\ndata: [DONE]\n"),
        )
        .await;
        for _ in 0..2 {
            assert!(
                matches!(rx.try_recv(), Ok(StreamEvent::Delta {content, ..}) if content == "Hi")
            );
        }
        assert!(matches!(rx.try_recv(), Ok(StreamEvent::Done { .. })));
    }

    #[tokio::test]
    async fn incomplete_chat_events_fail_even_after_finish_reason() {
        let limit = r#"data: {"choices":[{"finish_reason":"length"}]}"#;
        for ending in ["\ndata: [DONE]\n", "\n\ndata: [DONE]\n", ""] {
            let mut rx = chat_events(
                "text/event-stream",
                format!("{limit}\ndata: {{\"choices\":[{ending}"),
            )
            .await;
            assert!(
                matches!(rx.try_recv(), Ok(StreamEvent::Failed { .. })),
                "{ending:?}"
            );
            assert!(rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn multiline_delta_is_dispatched_before_an_adjacent_error() {
        let mut rx = chat_events(
            "text/event-stream",
            concat!(
                "data: {\"choices\":[\n",
                "data: {\"delta\":{\"content\":\"partial\"}}\n",
                "data: ]}\n",
                "data: {\"object\":\"error\"}\n",
                "data: [DONE]\n",
            )
            .into(),
        )
        .await;
        assert!(
            matches!(rx.try_recv(), Ok(StreamEvent::Delta {content, ..}) if content == "partial")
        );
        assert!(matches!(rx.try_recv(), Ok(StreamEvent::Failed { .. })));
    }

    #[tokio::test]
    async fn chat_accepts_unseparated_data_lines_and_mixed_line_endings() {
        let delta = r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#;
        for sep in ["\n", "\r", "\r\n", "\n\r: heartbeat\n"] {
            let mut rx = chat_events(
                "text/event-stream",
                format!("{delta}{sep}data: [DONE]{sep}"),
            )
            .await;
            assert!(
                matches!(rx.try_recv(), Ok(StreamEvent::Delta {content, ..}) if content == "Hi"),
                "{sep:?}"
            );
            assert!(matches!(rx.try_recv(), Ok(StreamEvent::Done { .. })));
        }
        let mut rx = chat_events(
            "text/event-stream",
            "data: {\"object\":\"error\"}\ndata: [DONE]\n".into(),
        )
        .await;
        assert!(matches!(rx.try_recv(), Ok(StreamEvent::Failed { .. })));
    }

    #[tokio::test]
    async fn failed_generations_never_become_completed_history() {
        for failure in [
            json!({"object":"error","message":"generation failed","code":500}),
            json!({"error":{"message":"generation failed"}}),
            json!({"choices":[{"finish_reason":"abort"}]}),
            json!({"choices":[{"finish_reason":"error"}]}),
        ] {
            for (mime, body) in [
                (
                    "text/event-stream",
                    format!("data: {failure}\n\ndata: [DONE]\n\n"),
                ),
                ("application/json", failure.to_string()),
            ] {
                let mut rx = chat_events(mime, body).await;
                assert!(
                    matches!(rx.try_recv(), Ok(StreamEvent::Failed { .. })),
                    "{mime} {failure}"
                );
                assert!(rx.try_recv().is_err());
            }
        }
    }

    #[tokio::test]
    async fn final_delta_is_visible_before_failure() {
        let event = json!({"choices":[{"delta":{"content":"partial"},"finish_reason":"abort"}]});
        let mut rx = chat_events(
            "text/event-stream",
            format!("data: {event}\n\ndata: [DONE]\n\n"),
        )
        .await;
        assert!(
            matches!(rx.try_recv(), Ok(StreamEvent::Delta {content, ..}) if content == "partial")
        );
        assert!(matches!(rx.try_recv(), Ok(StreamEvent::Failed { .. })));
    }

    #[tokio::test]
    async fn reasoning_stream_requires_completion_and_keeps_trailing_usage() {
        let delta = r#"data: {"choices":[{"delta":{"reasoning_content":"partial"}}]}"#;
        let limit = r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#;
        let usage = r#"data: {"choices":[],"usage":{"completion_tokens":512}}"#;
        let error = r#"data: {"error":{"message":"generation failed"}}"#;
        let bare_error = r#"data: {"object":"error","message":"failed"}"#;
        for (ending, complete, expected_tokens) in [
            (format!("{limit}\n\ndata: [DONE]\n\n"), true, None),
            ("data: [DONE]".into(), true, None),
            (limit.replace("length", "stop"), true, None),
            (limit.replace("[{", "[{\r\ndata: "), true, None),
            (
                format!("{limit}\n\n{bare_error}\n\ndata: [DONE]\n\n"),
                false,
                None,
            ),
            (format!("{limit}\n\n{usage}\n\n"), true, Some(512)),
            (
                format!("{limit}\n\n{usage}\n\ndata: [DONE]\n\n"),
                true,
                Some(512),
            ),
            (format!("{error}\n\ndata: [DONE]\n\n"), false, None),
            (format!("{limit}\n\n{error}"), false, None),
            (limit.replace("length", "error"), false, None),
            (String::new(), false, None),
        ] {
            let mut rx = chat_events("text/event-stream", format!("{delta}\n\n{ending}")).await;
            assert!(
                matches!(rx.try_recv(), Ok(StreamEvent::Delta { reasoning, .. }) if reasoning == "partial")
            );
            match rx.try_recv().unwrap() {
                StreamEvent::Done {
                    completion_tokens, ..
                } if complete => {
                    assert_eq!(completion_tokens, expected_tokens);
                }
                StreamEvent::Failed { error, .. } if !complete => assert!(!error.is_empty()),
                _ => panic!("unexpected completion for {ending:?}"),
            }
            assert!(rx.try_recv().is_err());
        }
    }

    #[test]
    fn parses_openai_sse_chunks_and_done_marker() {
        let chunk = parse_sse_data(
            r#"{"id":"c1","choices":[{"delta":{"content":"Strong ","reasoning_content":"hmm"}}]}"#,
        )
        .unwrap();
        assert_eq!(chunk.content, "Strong ");
        assert_eq!(chunk.reasoning, "hmm");
        assert!(!chunk.done);

        let usage =
            parse_sse_data(r#"{"choices":[],"usage":{"prompt_tokens":14,"completion_tokens":29}}"#)
                .unwrap();
        assert_eq!(usage.prompt_tokens, Some(14));
        assert_eq!(usage.completion_tokens, Some(29));

        let done = parse_sse_data(" [DONE] ").unwrap();
        assert!(done.done);
    }

    #[test]
    fn slash_commands_clear_retry_key_and_snippet_toggle() {
        let mut m = Model::new(sample_config());
        let t0 = Instant::now();
        let id = m.start_turn("Hello Yoda".into(), t0);
        m.append_delta(id, "Hello, Padawan.", "", t0 + Duration::from_millis(50));
        m.finish_turn(
            id,
            Some(10),
            Some(6),
            false,
            t0 + Duration::from_millis(120),
        );

        // /retry pops last assistant + user turn and re-emits Send.
        m.input.set("/retry".into());
        assert_eq!(
            m.handle_key(key(KeyCode::Enter)),
            Action::Send("Hello Yoda".into())
        );
        assert!(m.messages.is_empty());

        // /key updates auth token in-memory and marks it as API key.
        m.cfg.auth_is_api_key = false;
        m.cfg.auth_token = None;
        m.input.set("/key grad_new_session_key".into());
        assert_eq!(m.handle_key(key(KeyCode::Enter)), Action::None);
        assert_eq!(m.cfg.auth_token.as_deref(), Some("grad_new_session_key"));
        assert!(m.cfg.auth_is_api_key);

        // Ctrl-T switches Quick use sidebar between curl and Python.
        assert_eq!(m.snippet_tab, SnippetTab::Curl);
        m.handle_key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert_eq!(m.snippet_tab, SnippetTab::Python);
        let py_screen = render_to_string(&m, 116, 26);
        assert!(py_screen.contains("Quick use (python · ^T)"), "{py_screen}");
        assert!(
            py_screen.contains("from openai import OpenAI"),
            "{py_screen}"
        );

        // /clear resets conversation cleanly.
        m.start_turn("temp".into(), t0);
        m.finish_turn(id + 1, None, None, false, t0);
        m.input.set("/clear".into());
        assert_eq!(m.handle_key(key(KeyCode::Enter)), Action::None);
        assert!(m.messages.is_empty());
    }

    #[test]
    fn stale_done_does_not_clear_active_turn_and_failed_turns_preserve_role_alternation() {
        let mut m = Model::new(sample_config());
        let t0 = Instant::now();

        // Turn 1 fails before any output arrives.
        let id1 = m.start_turn("first attempt".into(), t0);
        m.fail_turn(id1, "HTTP 503".into());

        // Turn 2 starts: stale Done(id1) must NOT clear Turn 2's active stream,
        // and api_messages must only send [user("second attempt")] (no duplicate user roles).
        let id2 = m.start_turn("second attempt".into(), t0);
        m.finish_turn(id1, None, None, false, t0);
        assert!(
            m.is_streaming(),
            "stale finish_turn must not clear active turn"
        );
        assert_eq!(m.active.as_ref().unwrap().id, id2);

        let msgs = m.api_messages();
        assert_eq!(msgs.len(), 1, "{msgs:?}");
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "second attempt");
    }
}
