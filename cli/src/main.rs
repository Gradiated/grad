//! `grad`: the Gradiated command-line interface.
#![allow(clippy::result_large_err)]

mod agent;
mod cli;
mod commands;
mod direct;
mod docs;
mod local;
mod oauth;
mod output;
mod sdk_credential;
mod telemetry;
mod trainfile;
mod tui;

use clap::{CommandFactory, FromArgMatches};
use std::io::{IsTerminal, Write};
use std::process::ExitCode;

use cli::{Cli, Command};
use commands::Ctx;
use output::{print_error, print_error_styled, CliError, CliResult, Out};

async fn dispatch(cli: Cli, ctx: &Ctx) -> CliResult {
    use commands::*;
    match cli.command {
        Command::Docs { topic, action } => docs::run(&ctx.out, topic, action),
        Command::Tools { action } => agent::tools(ctx, action).await,
        Command::Login(a) => auth::login(ctx, a).await,
        Command::Logout => auth::logout(ctx).await,
        Command::Whoami => auth::whoami(ctx).await,
        Command::Config { action } => auth::config(ctx, action),
        Command::Models { action } => data::models(ctx, action).await,
        Command::Datasets { action } => data::datasets(ctx, action).await,
        Command::Run { command, project } => run::run(
            ctx,
            std::path::Path::new(&command[0]),
            &command[1..],
            project,
        ),
        Command::Fork {
            input,
            run,
            step,
            path,
            git_ref,
        } => {
            if input.name.starts_with("github.com/") {
                if run.is_some() || step.is_some() || input.library.source.is_some() {
                    return Err(CliError::usage(
                        "GitHub source forks accept --path, --ref and --out only.",
                    ));
                }
                library::github(ctx, input, path, git_ref)
            } else if path.is_some() || git_ref.is_some() {
                Err(CliError::usage(
                    "Use --path and --ref with github.com/OWNER/REPO.",
                ))
            } else {
                projects::fork(ctx, input, run, step).await
            }
        }
        Command::Status => projects::cache::status(ctx, None, "status"),
        Command::Pull { checkpoint } => projects::cache::status(ctx, checkpoint, "pull"),
        Command::Push { checkpoint } => projects::cache::status(ctx, Some(checkpoint), "push"),
        Command::Diff { reference } => projects::cache::diff(ctx, &reference),
        Command::Projects {
            action: cli::ProjectsCmd::List { workspace },
        } => projects::list(ctx, workspace).await,
        Command::Link { project } => projects::link(ctx, project).await,
        Command::Unlink => projects::unlink(ctx),
        Command::Papers { action } => library::papers(ctx, action),
        Command::Benchmarks {
            action: cli::BenchmarksCmd::Pull(a),
        } => library::pull(ctx, library::Resource::Benchmark, a),
        Command::Envs { action } => envs::envs(ctx, action).await,
        Command::Serve { bundle, port } => {
            direct::run(
                ctx,
                serde_json::json!({"action":"serve","bundle":bundle,"port":port}),
            )
            .await
        }
        Command::Train(a) => train::train(ctx, *a).await,
        Command::Runs { action } => train::runs(ctx, action).await,
        Command::Eval(a) => eval::eval(ctx, *a).await,
        Command::Evals { action } => eval::evals(ctx, action).await,
        Command::Artifacts { action } => artifacts::artifacts(ctx, action).await,
        Command::Deploy(a) => deploy::deploy(ctx, a).await,
        Command::Check(a) => check::check(ctx, a).await,
        Command::Checkpoints { action } => train::checkpoints(ctx, action).await,
        Command::Keys { action } => auth::keys(ctx, action).await,
        Command::Usage(a) => usage::usage(ctx, a).await,
        Command::Integrations { action } => integrations::integrations(ctx, action).await,
        Command::Sources { action } => sources::sources(ctx, action).await,
        Command::Ui(a) => ui::ui(ctx, a).await,
        Command::Doctor => doctor::doctor(ctx).await,
        Command::Local {
            action: Some(action),
            ..
        } => local::local(ctx, action).await,
        Command::Local {
            action: None,
            port,
            device,
        } => local::native(ctx, port, device).await,
        Command::Proxy(a) => proxy::proxy(ctx, a).await,
        Command::Telemetry { action } => telemetry::run_command(ctx, action),
        Command::Feedback(a) => feedback::feedback(ctx, a).await,
        Command::InternalSdkCredential => unreachable!(),
        Command::InternalTelemetrySend => {
            telemetry::run_detached_sender().await;
            Ok(())
        }
        Command::Completion { shell } => {
            // Into a buffer: clap_complete panics on a closed stdout (`grad completion zsh | head`).
            let mut script = Vec::new();
            clap_complete::generate(shell, &mut Cli::command(), "grad", &mut script);
            output::stdout(format_args!("{}", String::from_utf8_lossy(&script)));
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() == 2 && argv[1] == "__telemetry-send" {
        telemetry::close_inherited_fds();
        if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            rt.block_on(telemetry::run_detached_sender());
            rt.shutdown_timeout(std::time::Duration::from_millis(200));
        }
        return ExitCode::SUCCESS;
    }
    main_cli(argv)
}

#[tokio::main]
async fn main_cli(argv: Vec<String>) -> ExitCode {
    let json_requested = argv.iter().any(|a| a == "--json");
    let plain_requested = argv.iter().any(|a| a == "--plain")
        || std::env::var("GRAD_NO_TUI").ok().is_some_and(|v| {
            !v.is_empty()
                && !matches!(
                    v.to_ascii_lowercase().as_str(),
                    "0" | "false" | "f" | "no" | "n" | "off"
                )
        });
    let explicit_help = argv
        .iter()
        .skip(1)
        .any(|a| matches!(a.as_str(), "-h" | "--help" | "help"));
    let help_tty = if explicit_help {
        std::io::stdout().is_terminal()
    } else {
        std::io::stderr().is_terminal()
    };
    let help_color = !json_requested
        && !plain_requested
        && help_tty
        && !tui::inline::no_color()
        && std::env::var("TERM").map_or(true, |t| t != "dumb");

    let mut cmd = Cli::command().bin_name("grad");
    if plain_requested || json_requested {
        cmd = cmd.color(clap::ColorChoice::Never);
    }
    let root_help = cli::render_root_help(&cmd, tui::inline::Paint { color: help_color });
    cmd = cmd.override_help(root_help);

    let cli = match cmd
        .try_get_matches_from_mut(&argv)
        .and_then(|m| Cli::from_arg_matches(&m).map_err(|e| e.format(&mut cmd)))
    {
        Ok(c) => c,
        Err(e) => {
            use clap::error::ErrorKind;
            if matches!(
                e.kind(),
                ErrorKind::DisplayHelp
                    | ErrorKind::DisplayVersion
                    | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
            ) {
                if matches!(
                    e.kind(),
                    ErrorKind::DisplayHelp | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
                ) && e.render().to_string().contains(cli::G_LOGO[0])
                {
                    if e.use_stderr() {
                        let _ = writeln!(std::io::stderr());
                    } else {
                        let _ = writeln!(std::io::stdout());
                    }
                }
                let _ = e.print();
                let code = if matches!(
                    e.kind(),
                    ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
                ) {
                    output::EXIT_USAGE
                } else {
                    0
                };
                return ExitCode::from(code as u8);
            }
            if json_requested {
                let msg = e.render().to_string();
                // Clap puts missing argument names on the following lines.
                let detail = msg
                    .trim_start_matches("error: ")
                    .lines()
                    .take_while(|line| !line.trim().is_empty())
                    .map(str::trim)
                    .collect::<Vec<_>>()
                    .join(" ");
                print_error(
                    &CliError::usage(detail).hint("Run with --help for usage."),
                    true,
                );
                return ExitCode::from(output::EXIT_USAGE as u8);
            }
            if e.kind() == ErrorKind::MissingSubcommand
                && e.render()
                    .to_string()
                    .starts_with("error: 'grad' requires a subcommand")
            {
                let _ = writeln!(
                    std::io::stderr(),
                    "error: 'grad' requires a subcommand but one was not provided\n\nUsage: grad [OPTIONS] <COMMAND>\n\nFor more information, try '--help'."
                );
                return ExitCode::from(output::EXIT_USAGE as u8);
            }
            let _ = e.print();
            return ExitCode::from(output::EXIT_USAGE as u8);
        }
    };
    let json = cli.global.json
        || matches!(
            &cli.command,
            Command::Tools {
                action: cli::ToolsCmd::Call {
                    format: cli::ToolFormat::Json,
                    ..
                }
            }
        );
    let json_errors = json || argv.iter().any(|a| a == "--progress-jsonl");
    if matches!(cli.command, Command::InternalTelemetrySend) {
        telemetry::run_detached_sender().await;
        return ExitCode::SUCCESS;
    }

    if matches!(cli.command, Command::InternalSdkCredential) {
        let ctx = Ctx::new(cli.global, Out::new(true));
        let result = sdk_credential::issue(&ctx).await;
        oauth::drain_in_flight_refreshes().await;
        return if result.is_ok() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let plain = cli.global.plain;
    let mut global = cli.global.clone();
    if matches!(&cli.command, Command::Train(args) if args.cloud) && global.profile.is_none() {
        // Preserve environment-only authentication on machines without a saved login.
        let default = grad_sdk::config::DEFAULT_PROFILE;
        if grad_sdk::ConfigFile::default_path()
            .and_then(|path| grad_sdk::ConfigFile::load(&path).ok())
            .is_some_and(|file| file.profiles.contains_key(default))
        {
            global.profile = Some(default.into());
        }
    }
    let ctx = Ctx::new(global, Out::new(json));
    let started = std::time::Instant::now();
    let feedback_eligibility = commands::feedback::prompt_eligibility(&cli.command);
    let telemetry_session =
        telemetry::TelemetrySession::start(&cli.command, &cli.global, json, plain || json_errors);
    let notice_shown_this_run = telemetry_session
        .as_ref()
        .is_some_and(telemetry::TelemetrySession::shows_notice_only);
    let result = run_command(cli, &ctx).await;
    oauth::drain_in_flight_refreshes().await;
    let exit_code = match &result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if !e.silent {
                print_error_styled(e, json_errors, plain);
            }
            let code = if (1..=255).contains(&e.exit) {
                e.exit as u8
            } else {
                output::EXIT_ERROR as u8
            };
            ExitCode::from(code)
        }
    };
    if let Some(session) = telemetry_session {
        session.finish(started.elapsed(), &result);
    }
    let non_interactive = ctx.global.is_non_interactive();
    commands::feedback::maybe_solicit_feedback(
        feedback_eligibility,
        &result,
        json_errors,
        plain,
        non_interactive,
        notice_shown_this_run,
    );
    exit_code
}

#[cfg(not(unix))]
async fn run_command(cli: Cli, ctx: &Ctx) -> CliResult {
    tokio::select! {
        r = dispatch(cli, &ctx) => r,
        _ = tokio::signal::ctrl_c() => {
            let msg = commands::interrupt_message().unwrap_or_else(|| "interrupted".into());
            Err(CliError::interrupted(msg))
        }
    }
}

// Register before dispatch, including before the first child can start. Most
// commands can be cancelled immediately. Native runtimes must drain first.
#[cfg(unix)]
async fn run_command(cli: Cli, ctx: &Ctx) -> CliResult {
    use rustix::process::Signal;
    use tokio::signal::unix::{signal, SignalKind};

    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    let command = dispatch(cli, ctx);
    tokio::pin!(command);
    loop {
        let signal = tokio::select! {
            result = &mut command => return result,
            _ = interrupt.recv() => Signal::INT,
            _ = terminate.recv() => Signal::TERM,
        };
        if ctx.shutdown.send(signal).is_err() {
            if signal == Signal::TERM {
                return Err(CliError::silent_exit(143));
            }
            let msg = commands::interrupt_message().unwrap_or_else(|| "interrupted".into());
            return Err(CliError::interrupted(msg));
        }
    }
}
