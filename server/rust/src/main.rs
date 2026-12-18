#[cfg(unix)]
mod local_control;
mod postgres;
#[cfg(unix)]
mod valkey;

use std::{env, io::Write, path::PathBuf, process::ExitCode};

use grad_server::{Config, ServerError};

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(std::io::stderr().lock(), "grad-server: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn shutdown() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).expect("install SIGTERM listener");
        let mut hup = signal(SignalKind::hangup()).expect("install SIGHUP listener");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => (),
            _ = term.recv() => (),
            _ = hup.recv() => (),
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

async fn local() -> Result<(), Box<dyn std::error::Error>> {
    let directory =
        PathBuf::from(env::var_os("GRAD_STORAGE_DIR").ok_or("Missing GRAD_STORAGE_DIR")?);
    #[cfg(unix)]
    let control = local_control::Control::start(&directory)?;
    #[cfg(unix)]
    let stop = control.shutdown();
    #[cfg(not(unix))]
    let stop = shutdown();
    tokio::pin!(stop);
    let managed;
    let url = match env::var("GRAD_DATABASE_URL") {
        Ok(url) if !url.trim().is_empty() => url,
        Err(env::VarError::NotPresent) => {
            let db = directory.join("database");
            managed = tokio::select! {
                _ = &mut stop => return Ok(()),
                result = postgres::Cluster::start(&db) => result?,
            };
            managed.url()
        }
        _ => return Err("Invalid GRAD_DATABASE_URL".into()),
    };
    let config = Config::local_from_env(url)?;
    #[cfg(unix)]
    if config.redis_url.is_none() {
        return valkey::serve(config, &directory.join("valkey"), stop).await;
    }
    grad_server::serve(config, stop).await?;
    Ok(())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd,check] if cmd == "health" && matches!(check.as_str(),"live"|"ready") => {
            let port=env::var("PORT").unwrap_or_else(|_|"8787".into()).parse::<u16>()?;
            reqwest::Client::builder().no_proxy().timeout(std::time::Duration::from_secs(2)).build()?
                .get(format!("http://127.0.0.1:{port}/health/{check}")).send().await?.error_for_status()?;
            Ok(())
        }
        [cmd] if cmd == "migrate" => {
            let url = env::var("DATABASE_URL")
                .map_err(|_| ServerError::Configuration("DATABASE_URL is required"))?;
            let applied = grad_server::migrate(&url).await?;
            println!("{}", serde_json::json!({"applied":applied}));
            Ok(())
        }
        [cmd,flag,kinds] if cmd=="worker" && flag=="--kinds" && kinds=="eval"=> grad_server::evals::remote_worker(shutdown()).await,
        [cmd] if cmd == "local" => local().await,
        [] => Ok(grad_server::serve(Config::from_env()?,shutdown()).await?),
        [cmd] if cmd == "--help" || cmd == "-h" => {
            println!("grad-server [local | migrate | health live | health ready | worker --kinds eval]\nSet DATABASE_URL and ADMIN_API_KEY_HASH to serve. The migration command only needs DATABASE_URL.");
            Ok(())
        }
        _ => Err(ServerError::Configuration("usage: grad-server [local | migrate | health live | health ready | worker --kinds eval]").into()),
    }
}
