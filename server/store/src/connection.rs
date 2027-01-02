use std::time::Duration;

use deadpool_postgres::{
    tokio_postgres::{config::SslMode, Config},
    Manager, Pool, Runtime,
};
use rustls::{
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    ClientConfig, RootCertStore,
};
use tokio_postgres_rustls::MakeRustlsConnect;
use url::Url;

use crate::StoreError;

pub(crate) const POOL_TIMEOUT: Duration = Duration::from_secs(10);

pub(crate) fn store_pools(url: &str) -> Result<(Pool, Pool), StoreError> {
    let (config, tls) = database_settings(url)?;
    // Both pools are lazy. Only encrypted writers open the extra connections.
    Ok((
        build(config.clone(), tls.clone(), 10)?,
        build(config, tls, 2)?,
    ))
}

pub(crate) fn pool(url: &str, max_size: usize) -> Result<Pool, StoreError> {
    let (config, tls) = database_settings(url)?;
    build(config, tls, max_size)
}

fn database_settings(url: &str) -> Result<(Config, MakeRustlsConnect), StoreError> {
    let ca = std::env::var("PGSSLROOTCERT")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let default_mode = std::env::var("PGSSLMODE").ok();
    settings(url, ca, default_mode.as_deref())
}

fn build(config: Config, tls: MakeRustlsConnect, max_size: usize) -> Result<Pool, StoreError> {
    let timeout = Some(POOL_TIMEOUT);
    Pool::builder(Manager::new(config, tls))
        .runtime(Runtime::Tokio1)
        .max_size(max_size)
        .wait_timeout(timeout)
        .recycle_timeout(timeout)
        .create_timeout(timeout)
        .build()
        .map_err(|_| StoreError::Configuration)
}

fn settings(
    url: &str,
    ca: Option<String>,
    default_mode: Option<&str>,
) -> Result<(Config, MakeRustlsConnect), StoreError> {
    let mut url = Url::parse(url).map_err(|_| StoreError::Configuration)?;
    if !matches!(url.scheme(), "postgres" | "postgresql") || url.fragment().is_some() {
        return Err(StoreError::Configuration);
    }
    let mut mode = None;
    let mut root = None;
    let mut cert = None;
    let mut key = None;
    let params: Vec<_> = url.query_pairs().into_owned().collect();
    url.set_query(None);
    for (name, value) in params {
        match name.as_str() {
            "sslrootcert" => root = Some(value),
            "sslcert" => cert = Some(value),
            "sslkey" => key = Some(value),
            "sslmode" => mode = Some(value),
            _ => {
                url.query_pairs_mut().append_pair(&name, &value);
            }
        }
    }
    let mut config: Config = url
        .as_str()
        .parse()
        .map_err(|_| StoreError::Configuration)?;
    // PGSSLROOTCERT must win even over an old "sslmode=disable" in a deployment URL.
    let mode = if ca.is_some() || root.is_some() || cert.is_some() {
        SslMode::Require
    } else {
        match mode.as_deref().or(default_mode) {
            // Match the previous server for URLs that did not opt in to TLS.
            None | Some("disable") => SslMode::Disable,
            Some("require" | "verify-ca" | "verify-full") => SslMode::Require,
            Some("prefer") => SslMode::Prefer,
            _ => return Err(StoreError::Configuration),
        }
    };
    config
        .ssl_mode(mode)
        .connect_timeout(Duration::from_secs(10));
    let mut roots = RootCertStore::empty();
    if let Some(path) = ca.or(root) {
        for entry in CertificateDer::pem_file_iter(path.trim()).map_err(|_| StoreError::Tls)? {
            roots
                .add(entry.map_err(|_| StoreError::Tls)?)
                .map_err(|_| StoreError::Tls)?;
        }
        if roots.is_empty() {
            return Err(StoreError::Tls);
        }
    } else {
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    }
    let builder =
        ClientConfig::builder_with_provider(rustls::crypto::ring::default_provider().into())
            .with_safe_default_protocol_versions()
            .map_err(|_| StoreError::Tls)?
            .with_root_certificates(roots);
    let tls = match (cert, key) {
        (None, None) => builder.with_no_client_auth(),
        (Some(cert), Some(key)) => {
            let certs = CertificateDer::pem_file_iter(cert)
                .map_err(|_| StoreError::Tls)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| StoreError::Tls)?;
            let key = PrivateKeyDer::from_pem_file(key).map_err(|_| StoreError::Tls)?;
            builder
                .with_client_auth_cert(certs, key)
                .map_err(|_| StoreError::Tls)?
        }
        _ => return Err(StoreError::Tls),
    };
    Ok((config, MakeRustlsConnect::new(tls)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_and_downgraded_settings() {
        for bad in [
            "bad",
            "https://example.com",
            "postgres://db?sslmode=no-verify",
            "postgres://db?sslkey=x",
            "postgres://db?unknown=z",
        ] {
            assert!(settings(bad, None, None).is_err());
        }
        assert!(matches!(
            settings(
                "postgres://db?sslmode=disable",
                Some("/missing".into()),
                None
            ),
            Err(StoreError::Tls)
        ));
    }

    #[test]
    fn tls_is_opt_in_and_explicit_url_options_take_precedence() {
        for (query, default_mode, expected) in [
            ("", None, SslMode::Disable),
            ("", Some("verify-full"), SslMode::Require),
            ("?sslmode=prefer", None, SslMode::Prefer),
            ("?sslmode=verify-full", Some("disable"), SslMode::Require),
            ("?sslmode=disable", Some("require"), SslMode::Disable),
        ] {
            let url = format!("postgres://db/grad{query}");
            let (config, _) = settings(&url, None, default_mode).unwrap();
            assert_eq!(config.get_ssl_mode(), expected);
        }
    }
}
