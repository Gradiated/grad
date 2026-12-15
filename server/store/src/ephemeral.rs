//! Notifications are hints. Subscribers always read the authoritative rows
//! again after a wakeup or a timeout, including after a Valkey reconnect.
use super::{Store, StoreError};
use redis::{
    aio::ConnectionManagerConfig, AsyncTypedCommands, Client, IntoConnectionInfo, ProtocolVersion,
    PushInfo, PushKind, TlsCertificates,
};
use std::{sync::Arc, time::Duration};
use tokio::sync::broadcast;

const CHANNEL: &str = "grad:v1:updates";

pub struct Updates {
    id: String,
    messages: broadcast::Receiver<Arc<str>>,
}

impl Updates {
    pub async fn wait(&mut self, timeout: Duration) {
        let _ = tokio::time::timeout(timeout, async {
            while let Ok(id) = self.messages.recv().await {
                if id.as_ref() == self.id {
                    break;
                }
            }
        })
        .await;
    }
}

fn valkey_error(error: redis::RedisError) -> StoreError {
    if error.kind() == redis::ErrorKind::AuthenticationFailed
        || matches!(error.code(), Some("NOAUTH" | "WRONGPASS" | "NOPERM"))
    {
        StoreError::ValkeyConfiguration
    } else {
        StoreError::Valkey
    }
}

impl Store {
    /// Never expose the URL or server-supplied errors in diagnostics.
    pub async fn with_redis(mut self, url: &str) -> Result<Self, StoreError> {
        let info = url
            .into_connection_info()
            .map_err(|_| StoreError::ValkeyConfiguration)?;
        let protocol = info
            .redis_settings()
            .clone()
            .set_protocol(ProtocolVersion::RESP3);
        let info = info.set_redis_settings(protocol);
        let client = match std::env::var_os("REDIS_CA_FILE").filter(|path| !path.is_empty()) {
            Some(path) if url.starts_with("rediss://") => {
                let root_cert = tokio::fs::read(path)
                    .await
                    .map_err(|_| StoreError::ValkeyConfiguration)?;
                Client::build_with_tls(
                    info,
                    TlsCertificates {
                        client_tls: None,
                        root_cert: Some(root_cert),
                    },
                )
            }
            _ => Client::open(info),
        }
        .map_err(|_| StoreError::ValkeyConfiguration)?;
        let messages = self.updates.clone();
        let config = ConnectionManagerConfig::new()
            .set_connection_timeout(Some(Duration::from_secs(2)))
            .set_response_timeout(Some(Duration::from_secs(2)))
            .set_number_of_retries(3)
            .set_automatic_resubscription()
            .set_push_sender(move |mut info: PushInfo| {
                if info.kind == PushKind::Message {
                    if let Some(redis::Value::BulkString(id)) = info.data.pop() {
                        if let Ok(id) = std::str::from_utf8(&id) {
                            let _ = messages.send(Arc::from(id));
                        }
                    }
                }
                Ok::<_, ()>(())
            });
        let mut connection = client
            .get_connection_manager_with_config(config)
            .await
            .map_err(valkey_error)?;
        connection.subscribe(CHANNEL).await.map_err(valkey_error)?;
        self.redis = Some((client, connection));
        self.check_valkey().await?;
        Ok(self)
    }

    pub(crate) fn redis(&self) -> Option<redis::aio::ConnectionManager> {
        self.redis.as_ref().map(|(_, manager)| manager.clone())
    }

    /// Test the path a replacement pod would use. An established connection
    /// can survive a policy change that blocks every new handshake.
    pub async fn probe_valkey(&self) -> Option<bool> {
        let (client, _) = self.redis.as_ref()?;
        let probe = async {
            let mut connection = client.get_multiplexed_async_connection().await?;
            connection.ping().await
        };
        Some(matches!(
            tokio::time::timeout(Duration::from_secs(3), probe).await,
            Ok(Ok(reply)) if reply == "PONG"
        ))
    }

    /// Bound a scrape even while the connection manager is reconnecting.
    pub async fn valkey_healthy(&self) -> Option<bool> {
        self.redis.as_ref()?;
        Some(matches!(
            tokio::time::timeout(Duration::from_millis(500), self.check_valkey()).await,
            Ok(Ok(()))
        ))
    }

    async fn check_valkey(&self) -> Result<(), StoreError> {
        if let Some(mut connection) = self.redis() {
            if connection.ping().await.map_err(valkey_error)? != "PONG" {
                return Err(StoreError::ValkeyConfiguration);
            }
        }
        Ok(())
    }

    pub fn updates(&self, id: &str) -> Updates {
        Updates {
            id: id.into(),
            messages: self.updates.subscribe(),
        }
    }

    // Only opaque IDs cross the bus. A lost notification must never turn a
    // committed job mutation into a failed request.
    pub(crate) async fn notify(&self, id: &str) {
        if let Some(mut connection) = self.redis() {
            let _ =
                tokio::time::timeout(Duration::from_millis(100), connection.publish(CHANNEL, id))
                    .await;
        } else {
            let _ = self.updates.send(Arc::from(id));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn notifications_cross_replica_connections() {
        let Ok(url) = std::env::var("GRAD_TEST_REDIS_URL") else {
            return;
        };
        let store = || Store::connect_lazy("postgres://localhost/unused").unwrap();
        let reader = store().with_redis(&url).await.unwrap();
        let writer = store().with_redis(&url).await.unwrap();
        assert_eq!(reader.probe_valkey().await, Some(true));
        let id = crate::new_id("run");
        let mut updates = reader.updates(&id);
        writer.notify("other").await;
        assert!(tokio::time::timeout(
            Duration::from_millis(50),
            updates.wait(Duration::from_secs(5))
        )
        .await
        .is_err());
        writer.notify(&id).await;
        tokio::time::timeout(Duration::from_secs(2), updates.wait(Duration::from_secs(5)))
            .await
            .unwrap();
    }
}
