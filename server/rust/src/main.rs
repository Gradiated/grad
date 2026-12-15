mod postgres;

use std::{env, path::PathBuf, process::ExitCode};

use grad_server::{Config, ServerError};

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("grad-server: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn shutdown() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).expect("install SIGTERM listener");
        tokio::select! { _ = tokio::signal::ctrl_c() => (), _ = term.recv() => () }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

async fn local() -> Result<(), Box<dyn std::error::Error>> {
    let directory =
        PathBuf::from(env::var_os("GRAD_STORAGE_DIR").ok_or("Missing GRAD_STORAGE_DIR")?);
    let managed;
    let url = match env::var("GRAD_DATABASE_URL") {
        Ok(url) if !url.trim().is_empty() => url,
        Err(env::VarError::NotPresent) => {
            managed = postgres::Cluster::start(&directory.join("database")).await?;
            managed.url()
        }
        _ => return Err("Invalid GRAD_DATABASE_URL".into()),
    };
    let config = Config::local_from_env(url)?;
    grad_server::serve(config).await?;
    Ok(())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "migrate" => {
            let url = env::var("DATABASE_URL")
                .map_err(|_| ServerError::Configuration("DATABASE_URL is required"))?;
            let applied = grad_server::migrate(&url).await?;
            println!("{}", serde_json::json!({"applied":applied}));
            Ok(())
        }
        [cmd] if cmd == "local" => tokio::select! {
            biased;
            _ = shutdown() => Ok(()),
            result = local() => result,
        },
        [] => tokio::select! {
            _ = shutdown() => Ok(()),
            result = grad_server::serve(Config::from_env()?) => Ok(result?),
        },
        [cmd] if cmd == "--help" || cmd == "-h" => {
            println!("grad-server [migrate]\nSet DATABASE_URL and ADMIN_API_KEY_HASH to serve. The migration command only needs DATABASE_URL.");
            Ok(())
        }
        _ => Err(ServerError::Configuration("usage: grad-server [migrate]").into()),
    }
}
