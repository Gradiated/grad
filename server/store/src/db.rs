//! Pooled PostgreSQL sessions whose statements are timed on
//! grad_db_query_duration_seconds and, when they fail, counted on
//! grad_db_query_errors_total. Neither type derefs to the driver, so no
//! statement sent through them can skip the metrics. The one the driver sends
//! itself, the ROLLBACK of a transaction dropped unfinished, isn't awaited, so
//! its outcome is unknown: as in the TypeScript server, it isn't counted.
//!
//! As in the TypeScript server, checkouts and transaction control (the BEGIN,
//! COMMIT, ROLLBACK and savepoints of `transaction`, `commit` and `rollback`,
//! and the `SET`s of `control`) are not queries. Unlike it, one that
//! fails is a failed query. A query whose caller stops waiting for it is
//! counted on grad_db_queries_cancelled_total instead, as its outcome is
//! unknown, unless a [`watchdog`] gave up on it: a watchdog that gives up is
//! one failed query, however many statements it had in flight, and their
//! connection, which stopped answering, is closed instead of pooled.
use deadpool_postgres::{
    tokio_postgres::{
        types::{ToSql, Type},
        Error, Row, SimpleQueryMessage, ToStatement,
    },
    Pool, PoolError,
};
use std::{
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub struct Client {
    session: Option<deadpool_postgres::Client>,
    /// Set when a watchdog gave up on one of its statements, so the
    /// connection stopped answering, or by `discard`: closed, not pooled.
    abandoned: AtomicBool,
    /// Set while the session's settings differ from the pool's: closed, not
    /// pooled, unless they are reset first.
    changed: AtomicBool,
}

pub struct Transaction<'a> {
    tx: deadpool_postgres::Transaction<'a>,
    abandoned: &'a AtomicBool,
}

/// A watchdog's verdict, seen by the statements it drops.
#[derive(Default)]
struct Cut {
    /// It gave up on the work it runs.
    fired: AtomicBool,
    /// A statement it dropped was counted as the failure.
    counted: AtomicBool,
    /// The watchdog this one runs inside, if any.
    outer: Option<Arc<Cut>>,
}

impl Cut {
    /// The innermost watchdog around a statement that gave up, if one did.
    fn fired(&self) -> Option<&Cut> {
        if self.fired.load(Ordering::Relaxed) {
            Some(self)
        } else {
            self.outer.as_deref()?.fired()
        }
    }
}

tokio::task_local! {
    static CUT_OFF: Arc<Cut>;
}

/// Bounds `work` for a database that stops answering, such as a stalled
/// connection that never reaches its statement_timeout. When it fires, the
/// statements or checkout in flight are one failed query.
pub(crate) async fn watchdog<T>(limit: Duration, work: impl Future<Output = T>) -> Option<T> {
    let cut = Arc::new(Cut {
        outer: CUT_OFF.try_with(Arc::clone).ok(),
        ..Cut::default()
    });
    let mut work = std::pin::pin!(CUT_OFF.scope(cut.clone(), work));
    let done = tokio::time::timeout(limit, work.as_mut()).await.ok();
    // `work` drops after this, inside its scope, where its statements see it.
    cut.fired.store(done.is_none(), Ordering::Relaxed);
    done
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Query,
    /// A checkout or transaction control: a query only when it fails.
    Control,
}

/// One statement, recorded once: when it finishes or when it is dropped.
struct InFlight<'a> {
    kind: Kind,
    start: Instant,
    done: bool,
    session: Option<&'a AtomicBool>,
}

impl InFlight<'_> {
    fn record(&mut self, failed: bool) {
        self.done = true;
        if failed || self.kind == Kind::Query {
            crate::metrics::record_query(self.start.elapsed(), failed);
        }
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let cut = CUT_OFF.try_with(|cut| {
            cut.fired()
                .map(|cut| cut.counted.swap(true, Ordering::Relaxed))
        });
        match cut {
            Ok(Some(counted)) => {
                if let Some(session) = self.session {
                    session.store(true, Ordering::Relaxed);
                }
                if counted {
                    self.done = true;
                } else {
                    self.record(true);
                }
            }
            _ if self.kind == Kind::Query => crate::metrics::record_cancelled(),
            _ => (),
        }
    }
}

async fn timed<T, E>(
    kind: Kind,
    session: Option<&AtomicBool>,
    statement: impl Future<Output = Result<T, E>>,
) -> Result<T, E> {
    let mut flight = InFlight {
        kind,
        start: Instant::now(),
        done: false,
        session,
    };
    let result = statement.await;
    flight.record(result.is_err());
    result
}

/// Every checkout failure is a failed query, as in the TypeScript server,
/// whose pool also failed a query that waited too long for a connection.
pub(crate) async fn checkout(pool: &Pool) -> Result<Client, PoolError> {
    let session = timed(Kind::Control, None, pool.get()).await?;
    Ok(Client {
        session: Some(session),
        abandoned: AtomicBool::new(false),
        changed: AtomicBool::new(false),
    })
}

const SESSION: &str = "a client keeps its session until it drops";

macro_rules! statements {
    ($($session:ty),+) => {$(
        impl $session {
            pub async fn query<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Vec<Row>, Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().query(statement, params)).await
            }

            pub async fn query_one<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Row, Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().query_one(statement, params)).await
            }

            pub async fn query_opt<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Option<Row>, Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().query_opt(statement, params)).await
            }

            pub async fn execute<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<u64, Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().execute(statement, params)).await
            }

            /// One round trip: the statement isn't prepared first.
            pub async fn query_typed(
                &self,
                statement: &str,
                params: &[(&(dyn ToSql + Sync), Type)],
            ) -> Result<Vec<Row>, Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().query_typed(statement, params)).await
            }

            pub async fn query_typed_one(
                &self,
                statement: &str,
                params: &[(&(dyn ToSql + Sync), Type)],
            ) -> Result<Row, Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().query_typed_one(statement, params)).await
            }

            pub async fn batch_execute(&self, query: &str) -> Result<(), Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().batch_execute(query)).await
            }

            pub async fn simple_query(&self, query: &str) -> Result<Vec<SimpleQueryMessage>, Error> {
                timed(Kind::Query, Some(self.flag()), self.driver().simple_query(query)).await
            }

            /// Transaction control and `SET`s.
            pub(crate) async fn control(&self, statements: &str) -> Result<(), Error> {
                timed(Kind::Control, Some(self.flag()), self.driver().batch_execute(statements)).await
            }
        }
    )+};
}

statements!(Client, Transaction<'_>);

impl Client {
    fn driver(&self) -> &deadpool_postgres::tokio_postgres::Client {
        self.session.as_ref().expect(SESSION)
    }

    fn flag(&self) -> &AtomicBool {
        &self.abandoned
    }

    pub async fn transaction(&mut self) -> Result<Transaction<'_>, Error> {
        let Self {
            session, abandoned, ..
        } = self;
        let session = session.as_mut().expect(SESSION);
        timed(Kind::Control, Some(abandoned), session.transaction())
            .await
            .map(|tx| Transaction { tx, abandoned })
    }

    /// Closes the session instead of returning it to the pool.
    pub fn discard(self) {
        self.abandoned.store(true, Ordering::Relaxed);
    }

    /// Closes the session when it drops, unless `pool_on_drop` comes first:
    /// for a session whose settings must not reach the pool.
    pub(crate) fn close_on_drop(&self) {
        self.changed.store(true, Ordering::Relaxed);
    }

    /// Pools the session again once its settings are reset, unless a
    /// watchdog found it stalled.
    pub(crate) fn pool_on_drop(&self) {
        self.changed.store(false, Ordering::Relaxed);
    }

    /// Whether the connection still answers: no watchdog gave up on it, and
    /// it isn't closed.
    pub(crate) fn answering(&self) -> bool {
        !self.abandoned.load(Ordering::Relaxed) && !self.driver().is_closed()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let close = *self.abandoned.get_mut() || *self.changed.get_mut();
        if let Some(session) = self.session.take().filter(|_| close) {
            drop(deadpool_postgres::Client::take(session));
        }
    }
}

impl<'a> Transaction<'a> {
    fn driver(&self) -> &deadpool_postgres::tokio_postgres::Transaction<'a> {
        &self.tx
    }

    fn flag(&self) -> &AtomicBool {
        self.abandoned
    }

    /// A savepoint: rolling it back keeps the enclosing transaction.
    pub async fn transaction(&mut self) -> Result<Transaction<'_>, Error> {
        let abandoned = self.abandoned;
        timed(Kind::Control, Some(abandoned), self.tx.transaction())
            .await
            .map(|tx| Transaction { tx, abandoned })
    }

    pub async fn commit(self) -> Result<(), Error> {
        let Self { tx, abandoned } = self;
        timed(Kind::Control, Some(abandoned), tx.commit()).await
    }

    pub async fn rollback(self) -> Result<(), Error> {
        let Self { tx, abandoned } = self;
        timed(Kind::Control, Some(abandoned), tx.rollback()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::recorded;
    use std::future::pending;

    async fn counts(work: impl Future) -> (u64, u64, u64) {
        recorded(work).await.0
    }

    async fn statement(kind: Kind, failed: bool) -> Result<(), ()> {
        timed(kind, None, async {
            if failed {
                Err(())
            } else {
                Ok(())
            }
        })
        .await
    }

    #[tokio::test(flavor = "current_thread")]
    async fn each_statement_is_recorded_once() {
        for (kind, failed, expected) in [
            (Kind::Query, false, (1, 0, 0)),
            (Kind::Query, true, (1, 1, 0)),
            (Kind::Control, false, (0, 0, 0)),
            (Kind::Control, true, (1, 1, 0)),
        ] {
            assert_eq!(counts(statement(kind, failed)).await, expected);
        }
        // A caller that goes away: the query is cancelled, not timed.
        let gone = tokio::time::timeout(
            Duration::ZERO,
            timed(Kind::Query, None, pending::<Result<(), ()>>()),
        );
        assert_eq!(counts(gone).await, (0, 0, 1));
        let gone = tokio::time::timeout(
            Duration::ZERO,
            timed(Kind::Control, None, pending::<Result<(), ()>>()),
        );
        assert_eq!(counts(gone).await, (0, 0, 0));
        // A watchdog that gives up: what was in flight failed, once.
        for kind in [Kind::Query, Kind::Control] {
            let stalled = watchdog(
                Duration::ZERO,
                timed(kind, None, pending::<Result<(), ()>>()),
            );
            assert_eq!(counts(stalled).await, (1, 1, 0));
        }
        // An outer watchdog that gives up fails what an inner one runs.
        let nested = watchdog(
            Duration::ZERO,
            watchdog(
                Duration::from_secs(60),
                timed(Kind::Query, None, pending::<Result<(), ()>>()),
            ),
        );
        assert_eq!(counts(nested).await, (1, 1, 0));
        // Statements sent together and stalled together are one failure.
        let both = watchdog(
            Duration::ZERO,
            futures_util::future::join(
                timed(Kind::Control, None, pending::<Result<(), ()>>()),
                timed(Kind::Query, None, pending::<Result<(), ()>>()),
            ),
        );
        assert_eq!(counts(both).await, (1, 1, 0));
        // A failed query and then a cleanup the watchdog gives up on are two
        // failures, each counted once.
        let lookup = watchdog(Duration::from_millis(20), async {
            let _ = statement(Kind::Query, true).await;
            timed(Kind::Control, None, pending::<Result<(), ()>>()).await
        });
        assert_eq!(counts(lookup).await, (2, 2, 0));
        // Firing between statements records nothing.
        assert_eq!(
            counts(watchdog(Duration::ZERO, pending::<()>())).await,
            (0, 0, 0)
        );
        assert_eq!(
            counts(watchdog(Duration::from_secs(1), async { 7 })).await,
            (0, 0, 0)
        );
    }

    #[tokio::test]
    async fn only_a_watchdog_abandons_a_session() {
        let session = AtomicBool::new(false);
        timed(Kind::Query, Some(&session), async { Ok::<_, ()>(()) })
            .await
            .unwrap();
        let gone = tokio::time::timeout(
            Duration::ZERO,
            timed(Kind::Query, Some(&session), pending::<Result<(), ()>>()),
        );
        assert!(gone.await.is_err());
        assert!(!session.load(Ordering::Relaxed));
        let cut = watchdog(
            Duration::ZERO,
            timed(Kind::Control, Some(&session), pending::<Result<(), ()>>()),
        );
        assert!(cut.await.is_none());
        assert!(session.load(Ordering::Relaxed));
    }
}
