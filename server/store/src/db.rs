//! Pooled PostgreSQL sessions whose statements are timed on
//! grad_db_query_duration_seconds and, when they fail, counted on
//! grad_db_query_errors_total. Neither type derefs to the driver, so no
//! statement sent through them can skip the metrics.
//!
//! As in the TypeScript server, checkouts and transaction control (the BEGIN,
//! COMMIT, ROLLBACK and savepoints of `transaction`, `commit` and `rollback`,
//! and the `SET LOCAL`s of `control`) are not queries. Unlike it, one that
//! fails is a failed query. A query whose caller goes away is observed for as
//! long as it ran, and is a failed query only if a [`watchdog`] gave up on it:
//! a client that disconnects is no database error.
use deadpool_postgres::{
    tokio_postgres::{types::ToSql, Error, Row, SimpleQueryMessage, ToStatement},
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

pub struct Client(deadpool_postgres::Client);

pub struct Transaction<'a>(deadpool_postgres::Transaction<'a>);

tokio::task_local! {
    /// Set when a watchdog gives up on the work it runs.
    static CUT_OFF: Arc<AtomicBool>;
}

/// Bounds `work` for a database that stops answering, such as a stalled
/// connection that never reaches its statement_timeout. The statement or
/// checkout in flight when it fires is a failed query.
pub(crate) async fn watchdog<T>(limit: Duration, work: impl Future<Output = T>) -> Option<T> {
    let cut = Arc::new(AtomicBool::new(false));
    let mut work = std::pin::pin!(CUT_OFF.scope(cut.clone(), work));
    let done = tokio::time::timeout(limit, work.as_mut()).await.ok();
    // `work` drops after this, inside its scope, where the statement sees the flag.
    cut.store(done.is_none(), Ordering::Relaxed);
    done
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Query,
    /// A checkout or transaction control: a query only when it fails.
    Control,
}

/// One statement, recorded once: when it finishes or when it is dropped.
struct InFlight {
    kind: Kind,
    start: Instant,
    done: bool,
}

impl InFlight {
    fn record(&mut self, failed: bool) {
        self.done = true;
        if failed || self.kind == Kind::Query {
            crate::metrics::record_query(self.start.elapsed(), failed);
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if !self.done {
            self.record(CUT_OFF.try_with(|cut| cut.load(Ordering::Relaxed)) == Ok(true));
        }
    }
}

async fn timed<T, E>(kind: Kind, statement: impl Future<Output = Result<T, E>>) -> Result<T, E> {
    let mut flight = InFlight {
        kind,
        start: Instant::now(),
        done: false,
    };
    let result = statement.await;
    flight.record(result.is_err());
    result
}

/// Every checkout failure is a failed query, as in the TypeScript server,
/// whose pool also failed a query that waited too long for a connection.
pub(crate) async fn checkout(pool: &Pool) -> Result<Client, PoolError> {
    timed(Kind::Control, pool.get()).await.map(Client)
}

macro_rules! statements {
    ($($session:ty),+) => {$(
        impl $session {
            pub async fn query<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Vec<Row>, Error> {
                timed(Kind::Query, self.0.query(statement, params)).await
            }

            pub async fn query_one<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Row, Error> {
                timed(Kind::Query, self.0.query_one(statement, params)).await
            }

            pub async fn query_opt<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Option<Row>, Error> {
                timed(Kind::Query, self.0.query_opt(statement, params)).await
            }

            pub async fn execute<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<u64, Error> {
                timed(Kind::Query, self.0.execute(statement, params)).await
            }

            pub async fn batch_execute(&self, query: &str) -> Result<(), Error> {
                timed(Kind::Query, self.0.batch_execute(query)).await
            }

            pub async fn simple_query(&self, query: &str) -> Result<Vec<SimpleQueryMessage>, Error> {
                timed(Kind::Query, self.0.simple_query(query)).await
            }

            /// Transaction control and `SET LOCAL`.
            pub(crate) async fn control(&self, statements: &str) -> Result<(), Error> {
                timed(Kind::Control, self.0.batch_execute(statements)).await
            }
        }
    )+};
}

statements!(Client, Transaction<'_>);

impl Client {
    pub async fn transaction(&mut self) -> Result<Transaction<'_>, Error> {
        timed(Kind::Control, self.0.transaction())
            .await
            .map(Transaction)
    }

    /// Closes the session instead of returning it to the pool.
    pub fn discard(self) {
        drop(deadpool_postgres::Client::take(self.0));
    }
}

impl Transaction<'_> {
    /// A savepoint: rolling it back keeps the enclosing transaction.
    pub async fn transaction(&mut self) -> Result<Transaction<'_>, Error> {
        timed(Kind::Control, self.0.transaction())
            .await
            .map(Transaction)
    }

    pub async fn commit(self) -> Result<(), Error> {
        timed(Kind::Control, self.0.commit()).await
    }

    pub async fn rollback(self) -> Result<(), Error> {
        timed(Kind::Control, self.0.rollback()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::RECORDED;
    use std::future::pending;

    async fn statement(kind: Kind, failed: bool) -> Result<(), ()> {
        timed(kind, async {
            if failed {
                Err(())
            } else {
                Ok(())
            }
        })
        .await
    }

    /// (queries, failures) that `work` records on this thread.
    async fn recorded(work: impl Future) -> (u64, u64) {
        let (n, e) = RECORDED.get();
        work.await;
        let (after_n, after_e) = RECORDED.get();
        (after_n - n, after_e - e)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn each_statement_is_recorded_once() {
        for (kind, failed, expected) in [
            (Kind::Query, false, (1, 0)),
            (Kind::Query, true, (1, 1)),
            (Kind::Control, false, (0, 0)),
            (Kind::Control, true, (1, 1)),
        ] {
            assert_eq!(recorded(statement(kind, failed)).await, expected);
        }
        // A caller that goes away: the query is observed, not failed.
        let gone = tokio::time::timeout(
            Duration::ZERO,
            timed(Kind::Query, pending::<Result<(), ()>>()),
        );
        assert_eq!(recorded(gone).await, (1, 0));
        let gone = tokio::time::timeout(
            Duration::ZERO,
            timed(Kind::Control, pending::<Result<(), ()>>()),
        );
        assert_eq!(recorded(gone).await, (0, 0));
        // A watchdog that gives up: what was in flight failed, once.
        for kind in [Kind::Query, Kind::Control] {
            let stalled = watchdog(Duration::ZERO, timed(kind, pending::<Result<(), ()>>()));
            assert_eq!(recorded(stalled).await, (1, 1));
        }
        // A failed query and then a cleanup the watchdog gives up on are two
        // failures, each counted once.
        let lookup = watchdog(Duration::from_millis(20), async {
            let _ = statement(Kind::Query, true).await;
            timed(Kind::Control, pending::<Result<(), ()>>()).await
        });
        assert_eq!(recorded(lookup).await, (2, 2));
        // Firing between statements records nothing.
        assert_eq!(
            recorded(watchdog(Duration::ZERO, pending::<()>())).await,
            (0, 0)
        );
        assert_eq!(
            recorded(watchdog(Duration::from_secs(1), async { 7 })).await,
            (0, 0)
        );
    }
}
