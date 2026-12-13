//! Exercise the real executable. All storage is disposable. Only the test that
//! owns a loopback Wiki fixture supplies a valid API base.
use ge_core::model::{Gp, Ts};
use ge_store::{accounts, config::Config, db, market, quality};
use rustix::process::{Pid, Signal, kill_process};
use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::tempdir;

const NOW: i64 = 1_800_000_060;
const WAIT: Duration = Duration::from_secs(15);

fn config(root: &Path) -> Config {
    Config {
        db_path: root.join("market.db"),
        min_free_disk_bytes: 0,
        model_epoch: NOW - 7200,
        ..Config::default()
    }
}

fn program(root: &Path, args: &[&str]) -> Command {
    let cfg = config(root);
    let mut command = Command::new(env!("CARGO_BIN_EXE_ge-advisor"));
    command
        .env_clear()
        .env("GE_DB_PATH", cfg.db_path)
        .env("GE_MIN_FREE_DISK_BYTES", "0")
        .env("GE_API_BASE", "offline")
        .env("GE_MODEL_EPOCH", cfg.model_epoch.to_string())
        .env("GE_PUBLIC_ORIGIN", "https://game.test")
        .env("GE_PORT", "0")
        .env("TOKIO_WORKER_THREADS", "2")
        .args(args);
    command
}

fn finish(child: &mut Child) {
    let deadline = Instant::now() + WAIT;
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("executable failed to stop");
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn run(command: &mut Command, expected: bool) -> Output {
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    finish(&mut child);
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.success(),
        expected,
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn seed(cfg: &Config) {
    let market = db::market_connection(cfg, false).unwrap();
    market::upsert_latest(
        &market,
        &[market::LatestRow {
            item_id: 1,
            high: Some(Gp::try_from(20).unwrap()),
            high_time: Some(Ts(NOW - 1)),
            low: Some(Gp::try_from(15).unwrap()),
            low_time: Some(Ts(NOW - 2)),
        }],
        Ts(NOW),
    )
    .unwrap();
    market::set_poll_state(&market, "latest", Some(NOW), None, None).unwrap();
    for (period, step) in [("5m", 300), ("1h", 3600)] {
        market::upsert_buckets(
            &market,
            period,
            NOW - NOW % step - step,
            &[market::BucketRow {
                item_id: 1,
                avg_high: Some(20.0),
                high_vol: 10,
                avg_low: Some(15.0),
                low_vol: 8,
            }],
            Some(NOW),
            false,
        )
        .unwrap();
    }
}

#[test]
fn quality_is_frozen_and_read_only_even_on_missing_or_outdated_storage() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = config(root);
    let report = || program(root, &["quality", "--now", &NOW.to_string()]);
    let missing = run(&mut report(), false);
    assert!(String::from_utf8_lossy(&missing.stderr).contains("no database at"));
    assert!(!cfg.db_path.exists());
    let outdated = db::connect(&cfg.db_path).unwrap();
    let refused = run(&mut report(), false);
    assert!(String::from_utf8_lossy(&refused.stderr).contains("start the app once to migrate"));
    assert_eq!(db::version(&outdated).unwrap(), 0);
    assert!(!db::account_path(&cfg).exists());
    drop(outdated);
    db::initialize_storage(&cfg).unwrap();
    seed(&cfg);
    let conn = db::market_connection(&cfg, true).unwrap();
    let version = || {
        conn.query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0))
            .unwrap()
    };
    let before = version();
    let expected = quality::quality_report(&conn, NOW as f64, &cfg).unwrap();
    let text = quality::render_text(&expected, &cfg.display_tz).unwrap();
    assert_eq!(
        run(&mut report(), true).stdout,
        format!("{text}\n").as_bytes()
    );
    assert_eq!(version(), before);
}

#[test]
fn owner_commands_require_https_and_exclusive_files_or_explicit_stdout() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = config(root);
    let registry = accounts::registry_path(&cfg);
    let claim = |origin: &str| program(root, &["owner-claim", "--origin", origin, "--output"]);
    for bad in [
        "http://game.test",
        "https://user@game.test",
        "https://game.test/a",
        "https://game.test#x",
    ] {
        let out = run(claim(bad).arg("-"), false);
        assert!(out.stdout.is_empty());
        assert!(!registry.exists());
    }
    let file = root.join("credential");
    run(
        program(root, &["owner-recovery", "--output"]).arg(&file),
        false,
    );
    assert!(!file.exists());
    let out = run(claim("https://game.test/").arg(&file), true);
    assert_eq!(
        out.stdout,
        b"Owner credential saved to the selected private file.\n"
    );
    assert_eq!(
        fs::metadata(&file).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let original = fs::read_to_string(&file).unwrap();
    let token = original
        .trim_end()
        .strip_prefix("https://game.test/access#owner=")
        .unwrap();
    assert!(!token.is_empty());
    let refused = run(claim("https://game.test").arg(&file), false);
    assert!(refused.stdout.is_empty());
    assert!(!String::from_utf8_lossy(&refused.stderr).contains(token));
    assert_eq!(fs::read_to_string(&file).unwrap(), original);
    let reg = accounts::Registry::initialize(&registry).unwrap();
    let now = ge_web::wall_time() as i64;
    let creds = reg
        .connect(&cfg, &"a".repeat(64), "", token, None, now)
        .unwrap();
    let old = creds.session.unwrap();
    assert_eq!(reg.device(&old, now).unwrap().as_deref(), Some("default"));
    let recovery = run(
        program(root, &["owner-recovery", "--output", "-", "--registry"]).arg(&registry),
        true,
    );
    let line = String::from_utf8(recovery.stdout).unwrap();
    assert_eq!(line.lines().count(), 1);
    reg.redeem(line.trim_end(), "recovery", now).unwrap();
    assert!(reg.device(&old, now).unwrap().is_none());
    let streamed = run(
        claim("https://game.test")
            .arg("-")
            .arg("--registry")
            .arg(root.join("other.db")),
        true,
    );
    let link = String::from_utf8(streamed.stdout).unwrap();
    assert_eq!(link.lines().count(), 1);
    assert!(link.starts_with("https://game.test/access#owner="));
}

#[test]
fn backup_validates_inventory_and_only_restores_to_empty_storage() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let source = root.join("source");
    let restored = root.join("restore");
    let backup = root.join("snapshot");
    let cfg = config(&source);
    db::initialize_storage(&cfg).unwrap();
    seed(&cfg);
    let registry = accounts::Registry::initialize(&accounts::registry_path(&cfg)).unwrap();
    let session = registry
        .connect(&cfg, &"b".repeat(64), "", "", None, NOW)
        .unwrap()
        .session
        .unwrap();
    let visitor = registry.device(&session, NOW).unwrap().unwrap();
    run(program(&source, &["backup", "create"]).arg(&backup), true);
    run(program(root, &["backup", "verify"]).arg(&backup), true);
    run(program(&source, &["backup", "restore"]).arg(&backup), false);
    run(
        program(&restored, &["backup", "restore"]).arg(&backup),
        true,
    );
    let copy = config(&restored);
    let registry = accounts::Registry::initialize(&accounts::registry_path(&copy)).unwrap();
    assert_eq!(
        registry.device(&session, NOW).unwrap(),
        Some(visitor.clone())
    );
    let private = accounts::account_config(&copy, &visitor).unwrap();
    db::account_connection(&private).unwrap();
    assert!(
        ge_web::health(
            &db::market_connection(&copy, true).unwrap(),
            NOW as f64,
            &copy
        )
        .unwrap()
        .0
    );
    fs::write(backup.join("market.db"), "damaged").unwrap();
    run(program(root, &["backup", "verify"]).arg(&backup), false);
}

struct Running {
    child: Child,
    addr: SocketAddr,
    logs: Receiver<String>,
}
impl Drop for Running {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Running {
    fn start(command: &mut Command, public: bool, ingest: bool) -> Self {
        let mut child = command.stdout(Stdio::piped()).spawn().unwrap();
        let log = BufReader::new(child.stdout.take().unwrap());
        let (tx, logs) = mpsc::channel();
        thread::spawn(move || {
            for line in log.lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        let mut site = Self {
            child,
            addr: "127.0.0.1:0".parse().unwrap(),
            logs,
        };
        let row = site.event("server_started");
        assert_eq!(row["public"], public);
        assert_eq!(row["ingest"], ingest);
        site.addr = row["address"].as_str().unwrap().parse().unwrap();
        assert_eq!(site.addr.ip(), std::net::Ipv4Addr::LOCALHOST);
        site
    }
    fn event(&self, name: &str) -> Value {
        let deadline = Instant::now() + WAIT;
        loop {
            let line = self
                .logs
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
            let row: Value = serde_json::from_str(&line).unwrap();
            assert!(row["event"].is_string());
            assert!(row["level"].is_string());
            assert!(row["time"].as_str().unwrap().ends_with("+00:00"));
            if row["event"] == name {
                return row;
            }
        }
    }
    fn get(&self, path: &str) -> BufReader<TcpStream> {
        let mut socket = TcpStream::connect_timeout(&self.addr, WAIT).unwrap();
        socket.set_read_timeout(Some(WAIT)).unwrap();
        write!(socket, "GET {path} HTTP/1.1\r\nHost: game.test\r\nAccept: text/html\r\nConnection: close\r\n\r\n").unwrap();
        BufReader::new(socket)
    }
    fn stop(mut self) {
        kill_process(Pid::from_raw(self.child.id() as i32).unwrap(), Signal::TERM).unwrap();
        finish(&mut self.child);
        assert!(self.child.wait().unwrap().success());
        self.event("server_stopped");
    }
}

#[test]
fn private_and_public_share_health_and_stop_even_with_an_open_stream() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = config(root);
    let now = NOW.to_string();
    let private = Running::start(&mut program(root, &["run", "--now", &now]), false, false);
    let port = private.addr.port().to_string();
    assert!(db::account_path(&cfg).is_file());
    assert!(!root.join("market.db.ingest.lock").exists());
    let probe = || program(root, &["healthcheck", "--port", &port]);
    run(&mut probe(), false);
    seed(&cfg);
    run(&mut probe(), true);
    let market = db::market_connection(&cfg, true).unwrap();
    let version = || {
        market
            .query_row("PRAGMA data_version", [], |r| r.get::<_, i64>(0))
            .unwrap()
    };
    let before = version();
    let public = Running::start(&mut program(root, &["public", "--now", &now]), true, false);
    run(
        program(root, &["healthcheck"]).env("GE_PORT", public.addr.port().to_string()),
        true,
    );
    let mut response = String::new();
    public
        .get("/healthz")
        .read_to_string(&mut response)
        .unwrap();
    assert!(response.starts_with("HTTP/1.1 200"));
    assert!(!response.contains("last_error"));
    assert!(
        public
            .get("/flip")
            .lines()
            .next()
            .unwrap()
            .unwrap()
            .starts_with("HTTP/1.1 303")
    );
    public.stop();
    assert_eq!(version(), before);
    let mut stream = private.get("/flip/stream");
    let mut status = String::new();
    stream.read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 200"));
    private.stop();
    drop(stream);
}

#[test]
fn binding_precedes_storage_and_public_never_creates_a_market() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let held = TcpListener::bind("127.0.0.1:0").unwrap();
    let result = run(
        program(root, &[]).env("GE_PORT", held.local_addr().unwrap().port().to_string()),
        false,
    );
    assert!(String::from_utf8_lossy(&result.stderr).contains("could not bind"));
    run(&mut program(root, &["public"]), false);
    assert!(root.read_dir().unwrap().next().is_none());
    Running::start(&mut program(root, &["--no-ingest"]), false, false).stop();
}

#[test]
fn one_private_writer_uses_the_configured_user_agent_and_cancels_cleanly() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let wiki = TcpListener::bind("127.0.0.1:0").unwrap();
    wiki.set_nonblocking(true).unwrap();
    let local = |args: &[&str]| {
        let mut cmd = program(root, args);
        cmd.env(
            "GE_API_BASE",
            format!("http://{}", wiki.local_addr().unwrap()),
        )
        .env("GE_USER_AGENT", "GE Advisor loopback fixture");
        cmd
    };
    let site = Running::start(&mut local(&[]), false, true);
    let deadline = Instant::now() + WAIT;
    let mut request = loop {
        match wiki.accept() {
            Ok((socket, _)) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("missing local Wiki request: {e}"),
        }
    };
    request.set_read_timeout(Some(WAIT)).unwrap();
    let headers = BufReader::new(&request)
        .lines()
        .map(Result::unwrap)
        .take_while(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(headers.starts_with("GET /latest "), "{headers}");
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("user-agent: ge advisor loopback fixture")
    );
    let data = r#"{"data":{"1":{"high":20,"highTime":1800000001,"low":15,"lowTime":1800000002}}}"#;
    write!(request,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",data.len()).unwrap();
    let log = site.event("latest_fetched");
    assert_eq!(log["logger"], "ge_advisor.ingest");
    assert_eq!(log["n_items"], 1);
    assert!(log["duration_ms"].is_number());
    let duplicate = run(&mut local(&["run"]), false);
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("already has an ingester"));
    site.stop();
    let market = db::market_connection(&config(root), true).unwrap();
    assert_eq!(
        market
            .query_row("SELECT high FROM latest WHERE item_id=1", [], |r| r
                .get::<_, i64>(0))
            .unwrap(),
        20
    );
}

#[test]
fn healthcheck_times_out_even_after_a_successful_tcp_connect() {
    let dir = tempdir().unwrap();
    let silent = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = silent.local_addr().unwrap().port().to_string();
    let err = run(
        &mut program(dir.path(), &["healthcheck", "--port", &port]),
        false,
    );
    assert!(String::from_utf8_lossy(&err.stderr).contains("timed out"));
}

#[test]
fn streamed_owner_link_requires_an_explicit_trusted_origin() {
    let dir = tempdir().unwrap();
    let command = || program(dir.path(), &["owner-claim", "--output", "-"]);
    run(command().env_remove("GE_PUBLIC_ORIGIN"), false);
    run(
        command().env("GE_PUBLIC_ORIGIN", "https://game.test/path"),
        false,
    );
    assert!(!accounts::registry_path(&config(dir.path())).exists());
    let link = run(&mut command(), true);
    assert!(link.stderr.is_empty());
    let text = String::from_utf8(link.stdout).unwrap();
    assert!(text.starts_with("https://game.test/access#owner="));
    assert_eq!(text.lines().count(), 1);
}

#[test]
fn ownership_is_never_applied_to_an_arbitrary_path() {
    let dir = tempdir().unwrap();
    let command = |operation: &str, owner: &str| {
        let mut cmd = program(dir.path(), &["backup", operation]);
        cmd.arg(dir.path()).args(["--owner", owner]);
        cmd
    };
    for bad in [
        "alex:1",
        "1",
        "1:2:3",
        "1:4294967295",
        "+1:1",
        "4294967295:0",
    ] {
        let out = run(&mut command("create", bad), false);
        assert!(String::from_utf8_lossy(&out.stderr).contains("numeric UID:GID"));
    }
    for operation in ["create", "verify", "restore"] {
        run(&mut command(operation, "10001:10001"), false);
    }
    assert!(dir.path().read_dir().unwrap().next().is_none());
}

#[test]
fn unsafe_startup_configuration_never_opens_or_prunes_storage() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = config(root);
    db::initialize_storage(&cfg).unwrap();
    seed(&cfg);
    let market = db::market_connection(&cfg, true).unwrap();
    let unsafe_days = run(
        program(root, &["run"])
            .env("GE_RETENTION_5M_DAYS", "-1")
            .env("GE_BACKFILL_5M_DAYS", "-1"),
        false,
    );
    assert!(String::from_utf8_lossy(&unsafe_days.stderr).contains("must not be negative"));
    assert_eq!(
        market
            .query_row("SELECT count(*) FROM bucket_5m", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
    let bad_bytes = OsString::from_vec(vec![0xff]);
    run(
        program(root, &["quality", "--now", &NOW.to_string()]).env("UNRELATED", &bad_bytes),
        true,
    );
    let rejected = run(program(root, &["run"]).env("GE_DB_PATH", &bad_bytes), false);
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("Invalid value for GE_DB_PATH"));
    assert!(!root.join("market.db.ingest.lock").exists());
}

#[test]
fn operator_commands_reject_market_names_owned_by_sqlite_before_opening_databases() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    // Even non-server commands can initialize the credential registry.
    for stem in ["account-registry.db", "default.db"] {
        for suffix in ["", "-wal", "-shm", "-journal"] {
            let market = root.join(format!("{stem}{suffix}"));
            fs::write(&market, "retain").unwrap();
            let rejected = run(
                program(root, &["owner-claim", "--output", "-"])
                    .env("GE_DB_PATH", &market)
                    .env("GE_ACCOUNTS_DIR", root),
                false,
            );
            assert!(String::from_utf8_lossy(&rejected.stderr).contains("db_path conflicts"));
            assert_eq!(fs::read(&market).unwrap(), b"retain");
            fs::remove_file(market).unwrap();
        }
    }
    assert!(root.read_dir().unwrap().next().is_none());
}
