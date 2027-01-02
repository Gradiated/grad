//! Short-lived, process-local capabilities for direct browser transfers.
//! Each ticket type has an independent registry. A write grant never authorizes a read.
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::http::StatusCode;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use uuid::Uuid;

use crate::error::{Problem, Result};

const TTL: Duration = Duration::from_secs(900);
const MAX_TICKETS: usize = 4096;

pub(super) fn timestamp(at: OffsetDateTime) -> Result<String> {
    at.format(&Rfc3339).map_err(|_| Problem::internal())
}

#[derive(Clone)]
pub(super) struct Tickets<T> {
    entries: Arc<Mutex<HashMap<String, (Instant, T)>>>,
}

impl<T: Clone> Tickets<T> {
    pub fn new() -> Self {
        Self {
            entries: Default::default(),
        }
    }

    pub fn issue(&self, value: T) -> Result<(String, String)> {
        self.issue_for(value, TTL)
    }

    pub fn issue_for(&self, value: T, ttl: Duration) -> Result<(String, String)> {
        let now = Instant::now();
        let expires_at = timestamp(OffsetDateTime::now_utc() + ttl)?;
        let mut tickets = self.entries.lock().map_err(|_| Problem::internal())?;
        tickets.retain(|_, (deadline, _)| *deadline > now);
        if tickets.len() >= MAX_TICKETS {
            return Err(Problem::new(
                StatusCode::TOO_MANY_REQUESTS,
                "too_many_tickets",
                "Too many transfer tickets",
                "Wait for outstanding transfer tickets to expire.",
            ));
        }
        let token = Uuid::new_v4().simple().to_string();
        tickets.insert(token.clone(), (now + ttl, value));
        Ok((token, expires_at))
    }

    pub fn resolve(&self, token: &str) -> Result<T> {
        self.entries
            .lock()
            .map_err(|_| Problem::internal())?
            .get(token)
            .filter(|(deadline, _)| *deadline > Instant::now())
            .map(|(_, value)| value.clone())
            .ok_or_else(|| {
                Problem::new(
                    StatusCode::FORBIDDEN,
                    "invalid_ticket",
                    "Invalid transfer ticket",
                    "Request a new transfer ticket.",
                )
            })
    }
}
