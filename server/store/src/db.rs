//! Pooled PostgreSQL sessions whose statements are timed on
//! grad_db_query_duration_seconds and, when they fail, counted on
//! grad_db_query_errors_total. Neither type derefs to the driver, so no
//! statement can skip the metrics. As in the TypeScript server, transaction
//! control is not a query: the BEGIN, COMMIT, ROLLBACK and savepoints that
//! `transaction`, `commit` and `rollback` send, and what `control` sends.
//! A statement whose caller goes away before it finishes is not counted: a
//! client that disconnects is no database error. A [`watchdog`] that fires is.
use deadpool_postgres::tokio_postgres::{
    types::ToSql, Error, Row, SimpleQueryMessage, ToStatement,
};
use std::{
    future::Future,
    time::{Duration, Instant},
};

pub struct Client(pub(crate) deadpool_postgres::Client);

pub struct Transaction<'a>(deadpool_postgres::Transaction<'a>);

/// Bounds `work` for a database that stops answering, such as a stalled
/// connection that never reaches its statement_timeout. Firing counts as a
/// failed query.
pub(crate) async fn watchdog<T>(limit: Duration, work: impl Future<Output = T>) -> Option<T> {
    let start = Instant::now();
    let done = tokio::time::timeout(limit, work).await.ok();
    if done.is_none() {
        crate::metrics::record_query(start.elapsed(), true);
    }
    done
}

async fn timed<T>(statement: impl Future<Output = Result<T, Error>>) -> Result<T, Error> {
    let start = Instant::now();
    let result = statement.await;
    crate::metrics::record_query(start.elapsed(), result.is_err());
    result
}

macro_rules! statements {
    ($($session:ty),+) => {$(
        impl $session {
            pub async fn query<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Vec<Row>, Error> {
                timed(self.0.query(statement, params)).await
            }

            pub async fn query_one<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Row, Error> {
                timed(self.0.query_one(statement, params)).await
            }

            pub async fn query_opt<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<Option<Row>, Error> {
                timed(self.0.query_opt(statement, params)).await
            }

            pub async fn execute<T: ?Sized + ToStatement>(
                &self,
                statement: &T,
                params: &[&(dyn ToSql + Sync)],
            ) -> Result<u64, Error> {
                timed(self.0.execute(statement, params)).await
            }

            pub async fn batch_execute(&self, query: &str) -> Result<(), Error> {
                timed(self.0.batch_execute(query)).await
            }

            pub async fn simple_query(&self, query: &str) -> Result<Vec<SimpleQueryMessage>, Error> {
                timed(self.0.simple_query(query)).await
            }

            /// Transaction control and `SET LOCAL`, outside the query metrics.
            pub(crate) async fn control(&self, statements: &str) -> Result<(), Error> {
                self.0.batch_execute(statements).await
            }
        }
    )+};
}

statements!(Client, Transaction<'_>);

impl Client {
    pub async fn transaction(&mut self) -> Result<Transaction<'_>, Error> {
        self.0.transaction().await.map(Transaction)
    }

    /// Closes the session instead of returning it to the pool.
    pub fn discard(self) {
        drop(deadpool_postgres::Client::take(self.0));
    }
}

impl Transaction<'_> {
    /// A savepoint: rolling it back keeps the enclosing transaction.
    pub async fn transaction(&mut self) -> Result<Transaction<'_>, Error> {
        self.0.transaction().await.map(Transaction)
    }

    pub async fn commit(self) -> Result<(), Error> {
        self.0.commit().await
    }

    pub async fn rollback(self) -> Result<(), Error> {
        self.0.rollback().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_watchdog_that_fires_is_a_failed_query() {
        let before = crate::metrics::queries();
        assert_eq!(watchdog(Duration::from_secs(1), async { 7 }).await, Some(7));
        assert!(watchdog(Duration::ZERO, std::future::pending::<()>())
            .await
            .is_none());
        // Other tests share the counters, so only a lower bound holds here.
        let after = crate::metrics::queries();
        assert!(after.errors > before.errors);
        assert!(after.duration.count > before.duration.count);
    }
}
