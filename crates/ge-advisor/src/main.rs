//! Private writer, public read-only frontend, and offline operator commands.
mod commands;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use ge_store::{config::Config, db, pulse::Pulse};
use ge_web::{AppState, Clock, public};
use ge_wiki::ingest;
use rustix::process::{Resource, getrlimit, setrlimit};
use serde_json::{Value, json};
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::signal::unix::{SignalKind, signal};
use tracing::{
    Event, Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{
    Layer,
    filter::{LevelFilter, Targets},
    prelude::*,
};

#[derive(Parser)]
#[command(
    version,
    about = "GE Advisor. With no subcommand, serve the private app.",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(flatten)]
    run: Run,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Args, Default)]
struct Run {
    /// Serve an isolated database without making any Wiki requests.
    #[arg(long)]
    no_ingest: bool,
    #[command(flatten)]
    time: Time,
}

#[derive(Args, Default)]
struct Time {
    /// Freeze the clock at UTC Unix seconds. Implies --no-ingest for run.
    #[arg(long, value_parser = clap::value_parser!(i64).range(0..=jiff::Timestamp::MAX.as_second()))]
    now: Option<i64>,
}

impl Time {
    fn clock(&self) -> Clock {
        match self.now {
            Some(epoch) => Arc::new(move || epoch as f64),
            None => Arc::new(ge_web::wall_time),
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Serve the private app and run the only market ingester (default).
    Run(Run),
    /// Serve the account-aware frontend using an existing market database.
    Public(Time),
    /// Report data quality without creating or migrating a database.
    Quality(Time),
    /// Probe the loopback /healthz endpoint on GE_PORT or the supplied port.
    Healthcheck {
        #[arg(long)]
        port: Option<u16>,
    },
    /// Create, verify or restore a portable backup of the complete data set.
    Backup {
        operation: commands::Backup,
        directory: PathBuf,
        /// Run as root to hand a newly created /backup/set or restored /data to UID:GID.
        #[arg(long, value_name = "UID:GID")]
        owner: Option<commands::Owner>,
    },
    /// Save a one-time link to the historical owner's account.
    OwnerClaim {
        /// HTTPS origin. Defaults to an explicitly configured GE_PUBLIC_ORIGIN.
        #[arg(long)]
        origin: Option<String>,
        #[command(flatten)]
        destination: commands::Destination,
    },
    /// Save a recovery credential for a linked owner account.
    OwnerRecovery(commands::Destination),
}

fn main() -> ExitCode {
    let args = Cli::parse();
    match execute(args.command.unwrap_or(Command::Run(args.run))) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

fn execute(command: Command) -> Result<()> {
    match command {
        Command::Run(run) => serve(false, run),
        Command::Public(time) => serve(
            true,
            Run {
                time,
                no_ingest: true,
            },
        ),
        Command::Quality(time) => commands::report(&Config::from_env()?, time.clock()()),
        Command::Healthcheck { port } => {
            let port = match port {
                Some(port) => port,
                None => Config::from_env()?.port,
            };
            Builder::new_current_thread()
                .enable_all()
                .build()?
                .block_on(commands::healthcheck(port))
        }
        Command::Backup {
            operation,
            directory,
            owner,
        } => commands::backup(operation, &directory, owner),
        Command::OwnerClaim {
            origin,
            destination,
        } => {
            let origin = origin
                .or_else(|| std::env::var("GE_PUBLIC_ORIGIN").ok())
                .context("owner-claim requires --origin or GE_PUBLIC_ORIGIN")?;
            commands::owner(destination, Some(&origin))
        }
        Command::OwnerRecovery(destination) => commands::owner(destination, None),
    }
}

fn serve(public: bool, options: Run) -> Result<()> {
    let mut cfg = Config::from_env()?;
    configure_logging(&cfg.log_level, public)?;
    if public {
        if std::env::var_os("GE_PORT").is_none() {
            cfg.port = 8711;
        }
        // Open account databases, change streams and sockets can exceed a
        // container's soft limit well before the configured account capacity.
        let mut files = getrlimit(Resource::Nofile);
        files.current = files.maximum;
        setrlimit(Resource::Nofile, files).map_err(io::Error::from)?;
    }
    Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(server(cfg, public, options))
}

enum Site {
    Public(public::Public),
    Private(AppState, Option<ingest::Ingest>),
}

impl Site {
    async fn private(cfg: Config, clock: Clock, ingest: bool) -> Result<Self> {
        let pulse = Pulse::default();
        let startup = tokio::task::spawn_blocking(move || -> Result<_> {
            db::initialize_storage(&cfg)?;
            let now = clock() as i64;
            ge_ledger::ge_events::refresh(&db::account_connection(&cfg)?, Some(now))?;
            ge_screen::conversion_alerts::warm(&cfg, now)?;
            let worker = if ingest {
                let hourly = cfg.clone();
                let warm = Arc::new(move |now| {
                    ge_web::warm_hour_caches(&hourly, now).map_err(|e| e.to_string())
                });
                Some(ingest::start(&cfg, pulse.clone(), Some(warm))?)
            } else {
                None
            };
            let charts = worker.as_ref().map(ingest::Ingest::chart_client);
            Ok((AppState::private(cfg, clock, pulse, charts), worker))
        })
        .await??;
        let (state, worker) = startup;
        match state {
            Ok(state) => {
                state.prime();
                Ok(Self::Private(state, worker))
            }
            Err(error) => {
                if let Some(worker) = worker {
                    worker.shutdown().await?;
                }
                Err(error.into())
            }
        }
    }

    async fn writer_stopped(&mut self) {
        match self {
            Self::Private(_, Some(worker)) => worker.stopped().await,
            Self::Private(_, None) | Self::Public(_) => std::future::pending().await,
        }
    }

    async fn shutdown(self) -> Result<()> {
        match self {
            Self::Public(site) => site.shutdown().await,
            Self::Private(state, worker) => {
                if let Some(worker) = worker {
                    let (result, ()) = tokio::join!(worker.shutdown(), state.stop());
                    result?;
                } else {
                    state.stop().await;
                }
            }
        }
        Ok(())
    }
}

async fn server(cfg: Config, public: bool, options: Run) -> Result<()> {
    let mut term = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    // A conflicting listener must fail before storage initialization or ingestion.
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))
        .await
        .with_context(|| format!("could not bind {}:{}", cfg.host, cfg.port))?;
    let addr = listener.local_addr()?;
    let clock = options.time.clock();
    let ingest = !public && !options.no_ingest && options.time.now.is_none();
    let mut site = if public {
        Site::Public(public::start(cfg, clock).await?)
    } else {
        Site::private(cfg, clock, ingest).await?
    };
    let router = match &site {
        Site::Public(service) => service.router(),
        Site::Private(state, _) => state.router(),
    };

    let (stop, notified) = tokio::sync::oneshot::channel::<()>();
    let http = axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = notified.await;
        })
        .into_future();
    tokio::pin!(http);
    tracing::info!(event = "server_started", address = %addr, public, ingest);
    let mut writer_failed = false;
    let stopped = tokio::select! {
        result = &mut http => Some(result),
        _ = term.recv() => None,
        _ = interrupt.recv() => None,
        _ = site.writer_stopped() => {
            tracing::error!(target: "ge_wiki::ingest", event = "task_died", task = "ingest");
            writer_failed = true;
            None
        }
    };
    let _ = stop.send(());
    let drain = async {
        if let Some(result) = stopped {
            return result;
        }
        // A private SSE stream may stay open indefinitely. Limit only the
        // HTTP grace period. The writer and account workers must finish.
        tokio::time::timeout(Duration::from_secs(3), http)
            .await
            .unwrap_or(Ok(()))
    };
    let (drained, stopped) = tokio::join!(drain, site.shutdown());
    drained?;
    stopped?;
    // A healthcheck alone cannot trigger Compose's restart policy.
    anyhow::ensure!(!writer_failed, "market ingester stopped unexpectedly");
    tracing::info!(event = "server_stopped", public);
    Ok(())
}

// Preserve the existing flat JSON log shape. In particular 'ts' belongs to
// the market bucket, while 'time' identifies when the event was recorded.
struct JsonEvents {
    server_log: Option<public::LogLimit>,
}
impl JsonEvents {
    fn admit(&self, fields: &mut Value, now: i64) -> bool {
        let Some(limit) = &self.server_log else {
            return true;
        };
        let logger = fields["logger"].as_str().unwrap_or_default();
        if !logger.starts_with("ge_web::")
            || !matches!(fields["level"].as_str(), Some("WARNING" | "ERROR"))
        {
            return true;
        }
        let event = fields["event"].as_str().unwrap_or_default();
        let kind = fields["kind"].as_str().unwrap_or_default();
        let route = fields["route"].as_str().unwrap_or_default();
        let Some(held) = limit.admit(logger, &format!("{event}/{kind}/{route}"), now) else {
            return false;
        };
        if held > 0 {
            fields["suppressed"] = held.into();
        }
        true
    }
}

struct Fields(Value);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0[field.name()] = format!("{value:?}").into();
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0[field.name()] = value.into();
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0[field.name()] = value.into();
    }
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.0[field.name()] = value.into();
    }
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0[field.name()] = value.into();
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0[field.name()] = value.into();
    }
}

impl<S: Subscriber> Layer<S> for JsonEvents {
    fn on_event(&self, event: &Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let meta = event.metadata();
        let now = jiff::Timestamp::now();
        let mut fields = Fields(json!({
            "time":format!("{now:.3}").replace('Z', "+00:00"),
            "level":if meta.level() == &tracing::Level::WARN { "WARNING" } else { meta.level().as_str() },
            "logger":if meta.target() == "ge_wiki::ingest" { "ge_advisor.ingest" } else { meta.target() },
            "event":meta.name(),
        }));
        event.record(&mut fields);
        if fields.0["event"] == "mapping_unchanged" {
            fields.0["n_items"] = Value::Null;
        }
        if matches!(
            fields.0["event"].as_str(),
            Some("ua_blocked" | "task_died" | "backfill_skipped")
        ) {
            fields.0["level"] = "CRITICAL".into();
        }
        if self.admit(&mut fields.0, now.as_second()) {
            let _ = writeln!(io::stdout().lock(), "{}", fields.0);
        }
    }
}

fn configure_logging(level: &str, public: bool) -> Result<()> {
    let level = match level.to_ascii_uppercase().as_str() {
        "WARNING" => LevelFilter::WARN,
        "CRITICAL" => LevelFilter::ERROR,
        value => value.parse().context("invalid GE_LOG_LEVEL")?,
    };
    tracing_subscriber::registry()
        .with(Targets::new().with_target("ge_", level))
        .with(JsonEvents {
            server_log: public.then(public::LogLimit::default),
        })
        .init();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_warnings_keep_first_example_for_each_failure_kind() {
        let public = JsonEvents {
            server_log: Some(public::LogLimit::default()),
        };
        let private = JsonEvents { server_log: None };
        let row = |event, kind, error| json!({"level":"ERROR","logger":"ge_web::error","event":event,"kind":kind,"error":error});
        assert!(public.admit(&mut row("request_failed", "sqlite", "one"), 10));
        assert!(!public.admit(&mut row("request_failed", "sqlite", "two"), 11));
        assert!(!public.admit(&mut row("request_failed", "sqlite", "three"), 12));
        assert!(public.admit(&mut row("request_failed", "io", "other"), 13));
        assert!(public.admit(&mut row("another", "sqlite", "four"), 14));
        assert!(private.admit(&mut row("request_failed", "sqlite", "five"), 15));
        let mut next = row("request_failed", "sqlite", "six");
        assert!(public.admit(&mut next, 70));
        assert_eq!(next["suppressed"], 2);
    }
}
