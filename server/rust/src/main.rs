#[cfg(unix)]
mod local_control;

use std::{env, io::Write, path::PathBuf, process::ExitCode};

use grad_server::{Config, ServerError};

#[tokio::main]
async fn main() -> ExitCode {
    exit_status(run().await, std::io::stderr())
}

fn exit_status(
    result: Result<(), Box<dyn std::error::Error>>,
    mut diagnostic: impl Write,
) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // The audit thread can still be blocked holding stderr after its deadline.
            if !matches!(
                error.downcast_ref::<ServerError>(),
                Some(ServerError::AuditDrain)
            ) {
                let _ = writeln!(diagnostic, "grad-server: {error}");
            }
            ExitCode::FAILURE
        }
    }
}

#[test]
fn incomplete_audit_drain_exits_without_writing_to_stderr() {
    let mut output = Vec::new();
    assert_eq!(
        exit_status(Err(ServerError::AuditDrain.into()), &mut output),
        ExitCode::FAILURE
    );
    assert!(output.is_empty());
    assert_eq!(
        exit_status(
            Err(ServerError::Configuration("missing").into()),
            &mut output
        ),
        ExitCode::FAILURE
    );
    assert_eq!(output, b"grad-server: missing\n");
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
    let port = env::var("PORT")?.parse::<u16>()?;
    let key = hex::decode(env::var("ADMIN_API_KEY_HASH")?)?
        .try_into()
        .map_err(|_| "Invalid local key")?;
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    // Execute the running image on Linux even after an installer unlinks
    // it. Reading the symlink via current_exe() would give a deleted path.
    #[cfg(target_os = "linux")]
    let supervisor = PathBuf::from("/proc/self/exe");
    #[cfg(not(target_os = "linux"))]
    let supervisor = env::current_exe()?;
    grad_server::workspace::serve(listener, directory, supervisor, key, stop).await?;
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
        [cmd] if cmd == "purge-versions" => {
            let url = env::var("DATABASE_URL").map_err(|_| ServerError::Configuration("DATABASE_URL is required"))?;
            grad_store::Store::connect(&url).await?.with_object_env()?.purge_versions().await?;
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
        [cmd] if cmd == "local-trainer" => {
            let root = env::var_os("GRAD_STORAGE_DIR").ok_or("Missing GRAD_STORAGE_DIR")?;
            Ok(grad_server::workspace::supervise(&PathBuf::from(root)).await?)
        }
        [] => Ok(grad_server::serve(Config::from_env()?,shutdown()).await?),
        [cmd] if cmd == "--help" || cmd == "-h" => {
            println!("grad-server [local | migrate | purge-versions | health live | health ready | worker --kinds eval]\nSet DATABASE_URL and ADMIN_API_KEY_HASH to serve. The migration command only needs DATABASE_URL.");
            Ok(())
        }
        _ => Err(ServerError::Configuration("usage: grad-server [local | migrate | purge-versions | health live | health ready | worker --kinds eval]").into()),
    }
}
