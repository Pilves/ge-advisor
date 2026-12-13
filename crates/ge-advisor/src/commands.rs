//! One-shot commands. No server, background workers or Wiki client.
mod ownership;
pub use ownership::Owner;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, ValueEnum};
use ge_store::{accounts, config::Config, db, quality, storage_backup};
use std::fs::{File, remove_file};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

pub fn report(cfg: &Config, now: f64) -> Result<()> {
    ensure!(
        cfg.db_path.try_exists()?,
        "no database at {}",
        cfg.db_path.display()
    );
    let market = db::market_connection(cfg, true)
        .map_err(|e| anyhow::anyhow!("{e}; start the app once to migrate"))?;
    let pending = db::pending_migrations(&market)?;
    ensure!(
        pending.is_empty(),
        "database schema is behind (missing migrations {pending:?}): start the app once to migrate"
    );
    let report = quality::quality_report(&market, now, cfg)?;
    println!("{}", quality::render_text(&report, &cfg.display_tz)?);
    Ok(())
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Backup {
    Create,
    Verify,
    Restore,
}

pub fn backup(operation: Backup, directory: &Path, owner: Option<Owner>) -> Result<()> {
    match (operation, owner) {
        (Backup::Verify, Some(_)) => bail!("--owner requires backup create or restore"),
        (_, Some(owner)) => ownership::run(operation, directory, owner)?,
        (Backup::Create, None) => storage_backup::backup(&Config::from_env()?, directory)?,
        (Backup::Verify, None) => storage_backup::verify(directory)?,
        (Backup::Restore, None) => storage_backup::restore(&Config::from_env()?, directory)?,
    }
    if matches!(operation, Backup::Restore) {
        println!("Restored the verified market and account files");
    } else {
        println!("Verified backup set at {}", directory.display());
    }
    Ok(())
}

#[derive(Args)]
pub struct Destination {
    /// New mode-0600 file, or "-" to stream the credential alone to stdout.
    #[arg(long)]
    output: PathBuf,
    /// Override the registry next to GE_DB_PATH.
    #[arg(long)]
    registry: Option<PathBuf>,
}

pub fn owner(destination: Destination, origin: Option<&str>) -> Result<()> {
    let origin = origin
        .map(|raw| {
            ge_web::public::validated_origin(raw)
                .map(|(origin, _)| origin)
                .map_err(|_| {
                    anyhow::anyhow!("--origin must be an HTTPS origin for the one-time owner link")
                })
        })
        .transpose()?;
    let path = match destination.registry {
        Some(path) => path,
        None => accounts::registry_path(&Config::from_env()?),
    };
    ensure!(path.file_name().is_some(), "invalid account registry path");
    let registry = accounts::Registry::initialize(&std::path::absolute(path)?)?;
    let issue = |out: &mut dyn Write| -> Result<()> {
        let now = ge_web::wall_time() as i64;
        match origin {
            Some(origin) => writeln!(out, "{origin}/access#owner={}", registry.owner_claim(now)?)?,
            None => writeln!(out, "{}", registry.owner_recovery(now)?)?,
        }
        out.flush()?;
        Ok(())
    };
    let output = destination.output;
    if output == Path::new("-") {
        return issue(&mut io::stdout().lock());
    }
    // Reserve the destination before rotating a previous credential. O_EXCL
    // also refuses symlinks. Never print an issued credential in an error.
    let mut file = File::options()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&output)
        .context("could not create private owner credential file")?;
    if let Err(error) = issue(&mut file).and_then(|_| Ok(file.sync_all()?)) {
        let _ = remove_file(&output);
        return Err(error);
    }
    println!("Owner credential saved to the selected private file.");
    Ok(())
}

/// Docker probes only this process's loopback port. Bound both the amount read
/// and total time, including connection establishment, without following redirects.
pub async fn healthcheck(port: u16) -> Result<()> {
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut stream = TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).await?;
        stream
            .write_all(
                format!(
                    "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
        let mut status = String::new();
        BufReader::new(stream.take(1024))
            .read_line(&mut status)
            .await?;
        let mut parts = status.split_ascii_whitespace();
        if !status.ends_with("\r\n") || !matches!(parts.next(), Some("HTTP/1.1" | "HTTP/1.0")) {
            bail!("invalid healthcheck response");
        }
        ensure!(
            parts.next() == Some("200"),
            "unhealthy response from /healthz"
        );
        Ok(())
    })
    .await
    .context("healthcheck timed out")?
}
