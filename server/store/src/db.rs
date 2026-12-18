//! Pooled PostgreSQL sessions whose statements are timed on
//! grad_db_query_duration_seconds and, when they fail, counted on
//! grad_db_query_errors_total. Neither type derefs to the driver, so no
//! statement can skip the metrics. As in the TypeScript server, the BEGIN,
//! COMMIT, ROLLBACK and savepoints that `transaction`, `commit` and `rollback`
//! send are not queries. A statement whose caller goes away before it finishes
//! is not counted: a client that disconnects is no database error.
use deadpool_postgres::tokio_postgres::{
    types::ToSql, Error, Row, SimpleQueryMessage, ToStatement,
};
use std::{future::Future, time::Instant};

pub struct Client(pub(crate) deadpool_postgres::Client);

pub struct Transaction<'a>(deadpool_postgres::Transaction<'a>);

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
