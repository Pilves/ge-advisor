//! Race the real account writer against a frozen render. Other cases
//! replay cached sections directly so clocks and deadlines are exact.
use super::*;
use std::sync::{Arc, mpsc};
use std::time::Duration;
use tempfile::TempDir;

const T: i64 = 1_794_916_800;
const NOW: i64 = T + 299;
const WHIP: i64 = 4151;
const DAGGER: i64 = 1205;

struct Site {
    state: AppState,
    conn: Connection,
    market: Connection,
    _dir: TempDir,
}
impl Site {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let cfg = Config {
            db_path: dir.path().join("market.db"),
            ..Config::default()
        };
        db::initialize_storage(&cfg)?;
        let market = db::market_connection(&cfg, false)?;
        for (id, name) in [(WHIP, "Whip"), (DAGGER, "Dagger"), (13190, "Bond")] {
            market.execute(
                "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES (?,?,1,70,?)",
                (id, name, T),
            )?;
            market.execute(
                "INSERT INTO bucket_1h VALUES (?,?,1100,400,1000,400)",
                [T - 3600, id],
            )?;
        }
        let conn = db::account_connection(&cfg)?;
        let state = AppState::private(cfg, Arc::new(|| NOW as f64), Pulse::default(), None)?;
        let site = Self {
            state,
            conn,
            market,
            _dir: dir,
        };
        site.prices(T - 900, 1100)?;
        site.prices(T - 600, 800)?;
        site.prices(T - 300, 1100)?;
        Ok(site)
    }

    fn prices(&self, ts: i64, whip: i64) -> Result<()> {
        for (id, price) in [(WHIP, whip), (DAGGER, 1100)] {
            self.market.execute(
                "INSERT INTO bucket_5m VALUES (?,?,?,400,1000,400)",
                [ts, id, price],
            )?;
        }
        self.market.execute(
            "INSERT INTO fetch_log VALUES ('5m',?,?,200,1500,0)",
            [ts, ts + 300],
        )?;
        Ok(())
    }

    fn save(&self, board: &Value) -> Result<()> {
        ge_bridge::save(
            &self.conn,
            board,
            board.int("saved_at"),
            Some(&self.state.cfg),
        )?;
        Ok(())
    }

    fn events(&self, events: &[Value], at: i64) -> Result<()> {
        ge_events::save(
            &self.conn,
            &json!({
                "from":0,"to":400,"anchor":"ab".repeat(32),"read_at":at*1000,
                "eof":true,"skipped":0,"events":events
            }),
            at,
            None,
        )?;
        Ok(())
    }

    fn common(&self) -> Result<Value> {
        Ok(
            json!({"ge":ge_bridge::load(&self.conn,NOW)?,"budget":{"source":"live","slots":1,"amount":30000},
            "market":{"age_s":599,"newest_ts":T-300,"stale":false},"params":settings::load_params("session")}),
        )
    }

    fn refresh(&self, served: &Served, query: &PlanQuery, now: i64) -> Result<Value> {
        let params = settings::load_params("session");
        let mut ctx = json!({});
        for part in served.parts.values() {
            extend(&mut ctx, part.context.clone());
        }
        let review = Review {
            conn: &self.conn,
            state: &self.state,
            now,
            served,
            query,
            params: &params,
        };
        let changed = review.refresh(&mut ctx, false, false)?;
        ctx["pending_changed"] = json!(changed || ctx.yes("pending_changed"));
        Ok(ctx)
    }
}

fn board(at: i64, cash: i64, occupied: i64) -> Value {
    let slots=(0..8).map(|i|{
        if i<occupied{order(i,13190,11_500_000,1)}
        else{json!({"state":"EMPTY","slot":i,"price":0,"qty":0,"filled":0,"spent":0,"item_id":0,"seen":true})}
    }).collect::<Vec<_>>();
    json!({"saved_at":at,"logged_in":true,"ge_loaded":true,"inventory_loaded":true,
        "inventory_cash":cash,"inventory":[],"bank_seen":at,"bank_cash":0,"bank_loaded":true,"slots":slots})
}

fn order(slot: i64, item: i64, price: i64, qty: i64) -> Value {
    json!({"state":"BUYING","slot":slot,"price":price,"qty":qty,"filled":0,"spent":0,
        "item_id":item,"seen":true,"collected_qty":0,"collected_gp":0})
}

fn served(entries: impl IntoIterator<Item = (&'static str, Value)>) -> Served {
    let parts = entries
        .into_iter()
        .map(|(name, context)| {
            (
                name,
                Arc::new(Part {
                    context,
                    computed_at: NOW,
                    ..Default::default()
                }),
            )
        })
        .collect();
    Served {
        parts,
        computed_at: NOW,
        fresh: false,
        generation: 7,
    }
}

fn placed(at: i64) -> Value {
    json!({"type":"placed","t":at*1000,"side":"buy","state":"BUYING","slot":7,
        "itemId":DAGGER,"price":73,"total":410,"done":0,"spent":0})
}

#[test]
fn placement_requires_a_newer_purse_unless_both_inputs_are_explicit() -> Result<()> {
    let site = Site::new()?;
    site.save(&board(NOW, 30_000, 7))?;
    let mut cached = site.common()?;
    cached["daylow"] = json!({"rows":[{"cost":27000}],"total":1});
    let mut served = served([("daylow", cached)]);
    served.fresh = true;
    site.events(&[placed(NOW + 1)], NOW + 2)?;
    for (cash, slots, wait) in [
        (None, None, true),
        (Some("30000"), None, true),
        (None, Some("1"), true),
        (Some("30000"), Some("1"), false),
    ] {
        let query = PlanQuery {
            budget: cash.map(str::to_owned),
            slots: slots.map(str::to_owned),
            ..Default::default()
        };
        let ctx = served_context(&site.state, &served, &["daylow"], NOW + 2, &query, false)?;
        for key in [
            "buy_snapshot_pending",
            "buy_funding_pending",
            "daylow_funding_pending",
            "pending_changed",
        ] {
            assert_eq!(ctx.yes(key), wait, "{key} for {query:?}");
        }
        assert_eq!(ctx["daylow"].list("rows").is_empty(), wait);
    }
    // A same-second snapshot cannot establish ordering against a placement.
    let mut confirmed = board(NOW + 1, 70, 7);
    confirmed["slots"][7] = order(7, DAGGER, 73, 410);
    site.save(&confirmed)?;
    let query = PlanQuery::default();
    let check = || served_context(&site.state, &served, &["daylow"], NOW + 4, &query, false);
    assert!(check()?.yes("buy_snapshot_pending"));
    confirmed["saved_at"] = json!(NOW + 3);
    site.save(&confirmed)?;
    assert!(!check()?.yes("buy_snapshot_pending"));
    Ok(())
}

#[test]
fn commit_while_the_worker_reads_still_invalidates_a_confirmed_purchase() -> Result<()> {
    let site = Site::new()?;
    site.save(&board(NOW, 30_000, 7))?;
    let cfg = site.state.cfg.clone();
    let (started, ready) = mpsc::channel();
    let (resume, go) = mpsc::channel();
    let worker = std::thread::spawn(move || -> Result<Served> {
        let mut parts = BTreeMap::new();
        compute(
            &cfg,
            &Pulse::default(),
            &PlanQuery::default(),
            &["strip", "sell", "daylow"],
            NOW,
            &mut |event| match event {
                Event::Expires(_) => {
                    started.send(()).unwrap();
                    go.recv_timeout(Duration::from_secs(30)).unwrap();
                }
                Event::Part(name, p) => {
                    parts.insert(name, Arc::new(p));
                }
            },
        )?;
        Ok(Served {
            parts,
            computed_at: NOW,
            fresh: false,
            generation: 9,
        })
    });
    ready.recv_timeout(Duration::from_secs(30)).unwrap();
    site.events(&[placed(NOW + 1)], NOW + 2)?;
    let mut latest = board(NOW + 3, 70, 7);
    latest["slots"][7] = order(7, DAGGER, 73, 410);
    site.save(&latest)?;
    resume.send(()).unwrap();
    let old = worker.join().unwrap()?;
    let ge = ge_bridge::load(&site.conn, NOW + 4)?;
    let status = ge_events::unconfirmed_buys(&site.conn, ge.as_ref(), NOW + 4)?;
    assert!(!status.waiting && status.changed.is_empty());
    for name in ["strip", "sell", "daylow"] {
        assert_eq!(old.parts[name].context["ge"]["saved_at"], NOW);
        let ctx = served_context(
            &site.state,
            &old,
            &[name],
            NOW + 4,
            &PlanQuery::default(),
            false,
        )?;
        assert!(
            ctx.yes("buy_snapshot_pending"),
            "{name} must not use the pre-purchase allowance"
        );
        assert!(ctx.yes("pending_changed"));
        assert_eq!(ctx["updating"][name]["generation"], 9);
        assert_eq!(ctx["market"]["age_s"], 603);
    }
    Ok(())
}

#[test]
fn later_fill_blocks_the_old_refund_only_while_unconfirmed() -> Result<()> {
    let site = Site::new()?;
    let mut active = board(NOW, 0, 7);
    active["slots"][7] = order(7, DAGGER, 73, 410);
    site.save(&active)?;
    let mut fill = placed(NOW + 1);
    extend(
        &mut fill,
        json!({"type":"fill","done":409,"spent":29857,"qty":409,"gp":29857}),
    );
    site.events(&[placed(NOW - 1), fill], NOW + 2)?;
    let mut cached = site.common()?;
    cached["budget"]["slots"] = 0.into();
    let mut old = served([("buy", cached)]);
    old.fresh = true;
    let check = || {
        served_context(
            &site.state,
            &old,
            &["buy"],
            NOW + 4,
            &PlanQuery::default(),
            false,
        )
    };
    assert!(check()?.yes("buy_snapshot_pending"));
    active["saved_at"] = json!(NOW + 3);
    extend(&mut active["slots"][7], json!({"filled":409,"spent":29857}));
    site.save(&active)?;
    assert!(!check()?.yes("buy_snapshot_pending"));
    Ok(())
}

fn ticket(id: i64, cost: i64, end: i64) -> Value {
    json!({"item_id":id,"bid":1000,"ask":1099,"cost":cost,"exit_until":end})
}

#[test]
fn live_plan_rechecks_purse_free_slots_and_reservations() -> Result<()> {
    let site = Site::new()?;
    site.save(&board(NOW, 30_000, 7))?;
    let mut buy = site.common()?;
    extend(
        &mut buy,
        json!({"buy_required_gp":29000,"rows":[ticket(DAGGER,29000,T+601)],
        "ideas":[],"volume_flips":[],"meta":{"plan_capital":29000}}),
    );
    let mut dip = site.common()?;
    extend(
        &mut dip,
        json!({"dip_required_gp":29760,"daylow":{"rows":[{"cost":29760}],"total":1}}),
    );
    let old = served([("buy", buy.clone()), ("daylow", dip.clone())]);
    let query = PlanQuery::default();
    for (i, (case, buy_paused, dip_paused)) in [
        ("ok", false, false),
        ("spent", true, true),
        ("unknown", true, true),
        ("occupied", true, true),
        ("reserved", true, true),
        ("smaller share", false, true),
        ("logged out", true, true),
    ]
    .into_iter()
    .enumerate()
    {
        let at = NOW + i as i64 + 1;
        let mut current = board(at, 30_000, 7);
        match case {
            "spent" => current["inventory_cash"] = 100.into(),
            "unknown" => current["inventory_loaded"] = false.into(),
            "occupied" => current = board(at, 30_000, 8),
            "reserved" => current["inventory"] = json!([{"item_id":WHIP,"qty":40}]),
            "smaller share" => current = board(at, 30_000, 6),
            "logged out" => current["logged_in"] = false.into(),
            _ => {}
        }
        site.save(&current)?;
        let ctx = site.refresh(&old, &query, at)?;
        assert_eq!(ctx.yes("buy_funding_pending"), buy_paused, "{case}");
        assert_eq!(ctx.yes("daylow_funding_pending"), dip_paused, "{case}");
        assert_eq!(ctx["daylow"].list("rows").is_empty(), dip_paused, "{case}");
        assert_eq!(
            ctx.yes("pending_changed"),
            buy_paused || dip_paused,
            "{case}"
        );
        assert_eq!(old.parts["daylow"].context["daylow"]["total"], 1);
    }
    buy["budget"]["source"] = "manual".into();
    dip["budget"]["source"] = "manual".into();
    let explicit = PlanQuery {
        budget: Some("30000".into()),
        slots: Some("1".into()),
        ..Default::default()
    };
    let manual = served([("buy", buy.clone()), ("daylow", dip)]);
    let check = site.refresh(&manual, &explicit, NOW + 10)?;
    assert!(!check.yes("daylow_funding_pending") && !check.yes("buy_funding_pending"));
    buy["budget"]["source"] = "live".into();
    buy["next_up"] = json!({"amount":30000,"source":"offer"});
    let next = served([("buy", buy)]);
    assert!(
        !site
            .refresh(&next, &query, NOW + 10)?
            .yes("buy_funding_pending")
    );
    Ok(())
}

#[test]
fn quote_revalidation_uses_causal_completed_buckets_and_reprices_the_budget() -> Result<()> {
    for change in ["clock", "market", "unrelated"] {
        let site = Site::new()?;
        let params = settings::load_params("session");
        let whip = ticket(WHIP, 20_000, T + 301);
        let dagger = ticket(DAGGER, 9_000, T + 601);
        let before = json!({"rows":[whip,dagger],"ideas":[whip,ticket(DAGGER,15_000,T+601)],
            "volume_flips":[ticket(WHIP,36_000,T+301)],"meta":{"plan_capital":29000},"buy_required_gp":36000});
        let mut ctx = before.clone();
        let refresh = |now, ctx: &mut Value| {
            refresh_quotes(&site.conn, &site.state, now, &before, ctx, &params)
        };
        assert!(!refresh(NOW, &mut ctx)?);
        if change != "clock" {
            site.prices(T, if change == "market" { 700 } else { 1100 })?;
            // The new bucket is in SQLite but has not closed yet.
            assert!(!refresh(NOW, &mut ctx)?);
        }
        let at = if change == "clock" { T + 301 } else { T + 300 };
        assert!(refresh(at, &mut ctx)?);
        assert_eq!(
            ctx["rows"].as_array().unwrap().last().unwrap()["item_id"],
            DAGGER
        );
        if change == "unrelated" {
            assert_eq!(ctx.list("rows").len(), 2);
            assert_eq!(ctx["rows"][0]["exit_until"], T + 901);
            assert_eq!(ctx["meta"]["plan_capital"], 29_000);
            assert_eq!(ctx["buy_required_gp"], 36_000);
            assert_eq!(ctx["withdrawn_buy_quotes"], json!([]));
        } else {
            for key in ["rows", "ideas", "volume_flips"] {
                assert!(
                    ctx.list(key).iter().all(|r| r["item_id"] == DAGGER),
                    "{key}, {change}"
                );
            }
            assert_eq!(ctx["meta"]["plan_capital"], 9_000);
            assert_eq!(ctx["buy_required_gp"], 15_000);
            assert_eq!(ctx["withdrawn_buy_quotes"], json!([[WHIP, 1000, 1099]]));
        }
        assert!(refresh(T + 4000, &mut ctx)?);
        assert_eq!(ctx["buy_required_gp"], 0);
        assert!(
            ctx.list("rows").is_empty()
                && ctx.list("ideas").is_empty()
                && ctx.list("volume_flips").is_empty()
        );
    }
    Ok(())
}

#[test]
fn cached_raise_reserves_all_replacements_and_rejects_changed_escrow() -> Result<()> {
    let site = Site::new()?;
    let mut original = board(NOW, 12_000, 0);
    original["slots"][0] = order(0, WHIP, 990, 1000);
    original["slots"][1] = order(1, DAGGER, 990, 1000);
    site.save(&original)?;
    let params = settings::load_params("session");
    let query = PlanQuery::default();
    let c = Cockpit::new(&site.conn, &site.state.cfg, NOW, &query, &params, None)?;
    let mut sell = c.section_context("sell", &site.state.pulse)?;
    let rows = sell["actions"].as_array_mut().unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        extend(row, json!({"action":"reprice","raise_cash":5500}));
    }
    let old = served([("sell", sell)]);
    for (i, (balance, remaining)) in [(11_000, 2), (10_999, 0), (12_000, 1)]
        .into_iter()
        .enumerate()
    {
        let at = NOW + i as i64 + 1;
        let mut next = original.clone();
        extend(&mut next, json!({"saved_at":at,"inventory_cash":balance}));
        if i == 2 {
            extend(&mut next["slots"][0], json!({"filled":1,"spent":990}));
        }
        site.save(&next)?;
        let ctx = site.refresh(&old, &query, at)?;
        assert!(ctx.yes("sell_verified"));
        assert_eq!(ctx.list("actions").len(), remaining);
        assert_eq!(ctx.yes("pending_changed"), i > 0);
        if remaining == 1 {
            assert_eq!(ctx["actions"][0]["slot"], 1)
        }
    }
    Ok(())
}

#[test]
fn keep_for_later_removes_watched_actions_and_recounts_shared_listing_slots() -> Result<()> {
    let site = Site::new()?;
    let mut ge = board(NOW, 30_000, 0);
    ge["slots"][0] = order(0, WHIP, 1000, 10);
    extend(
        &mut ge["slots"][0],
        json!({"state":"BOUGHT","filled":10,"spent":10000}),
    );
    ge["inventory"] = json!([{"item_id":WHIP,"qty":1000}]);
    site.save(&ge)?;
    let params = settings::load_params("session");
    let query = PlanQuery {
        slots: Some("2".into()),
        ..Default::default()
    };
    let c = Cockpit::new(&site.conn, &site.state.cfg, NOW, &query, &params, None)?;
    let mut sell = c.section_context("sell", &site.state.pulse)?;
    sell["fu_sells"] = json!([{"slot":{"item_id":WHIP}},{"slot":{"item_id":DAGGER}}]);
    let both = json!([{"item_id":WHIP},{"item_id":DAGGER}]);
    let bank = json!({"bank":{"rows":both}});
    let overnight = json!({"night":{"holds":both}});
    let night = c.section_context("night", &site.state.pulse)?;
    let morning = c.section_context("morning", &site.state.pulse)?;
    let old = served([
        ("sell", sell),
        ("bank", bank),
        ("overnight", overnight),
        ("night", night),
        ("morning", morning),
    ]);
    for (name, key) in [("night", "eos"), ("morning", "sod")] {
        let plan = &old.parts[name].context[key];
        assert_eq!(plan["held"][0]["item_id"], WHIP);
        assert_eq!(plan["collect"][0]["action"], "list");
        assert_eq!(plan["money"]["listing"], 1);
    }
    holding_watch::save(&site.conn, WHIP, NOW, &site.state.cfg)?;
    let ctx = site.refresh(&old, &query, NOW)?;
    assert!(ctx.yes("pending_changed") && ctx.yes("sell_verified"));
    assert_eq!(ctx.list("actions").len(), 1);
    assert_eq!(ctx["actions"][0]["action"], "collect");
    assert_eq!(ctx["actions"][0]["action_price"], Value::Null);
    assert_eq!(ctx["holdings"]["kept"][0]["item_id"], WHIP);
    assert_eq!(ctx["fu_sells"], json!([{"slot":{"item_id":DAGGER}}]));
    assert_eq!(ctx["night"]["holds"], json!([{"item_id":DAGGER}]));
    assert_eq!(ctx["bank"]["rows"], json!([{"item_id":DAGGER}]));
    for key in ["sod", "eos"] {
        assert_eq!(ctx[key]["held"], json!([]));
        assert_eq!(ctx[key]["collect"][0]["action"], "collect");
        assert_eq!(ctx[key]["collect"][0]["listing_qty"], 0);
        assert_eq!(ctx[key]["money"]["listing"], 0);
        assert_eq!(
            ctx[key]["money"]["slots"], 2,
            "preserve the what-if slot cap"
        );
    }
    holding_watch::release(&site.conn, WHIP)?;
    let restored = site.refresh(&old, &query, NOW)?;
    assert_eq!(restored["eos"]["collect"][0]["action"], "list");
    assert_eq!(restored["sod"]["held"][0]["item_id"], WHIP);
    assert_eq!(restored.list("actions").len(), 2);
    assert!(
        !restored.yes("pending_changed"),
        "revalidation must not mutate the frozen generation"
    );
    Ok(())
}

#[test]
fn new_market_sell_calls_can_revoke_an_older_checklist() -> Result<()> {
    let site = Site::new()?;
    let mut ge = board(NOW, 30_000, 0);
    ge["inventory"] = json!([{"item_id":WHIP,"qty":1000}]);
    site.save(&ge)?;
    let params = settings::load_params("session");
    let query = PlanQuery::default();
    let c = Cockpit::new(&site.conn, &site.state.cfg, NOW, &query, &params, None)?;
    let mut plan = json!({"total_slots":8,"money":{"staying":6,"leaving":0},"leftovers":1,
        "rows":[{"cost":500},{"cost":500}],"held":[],"open_buys":[],"collect":[],"sells":[]});
    assert!(
        !c.cached_checklist_fits(&plan, "open_buys")?,
        "the newly listable stack needs a slot"
    );
    plan["rows"] = json!([{"cost":500}]);
    assert!(c.cached_checklist_fits(&plan, "open_buys")?);
    plan["sells"] = json!([{"action":"cancel","slot":7}]);
    assert!(
        !c.cached_checklist_fits(&plan, "open_buys")?,
        "the planned cancellation no longer applies"
    );
    Ok(())
}

#[test]
fn checklist_revalidates_inventory_changes_but_ignores_a_repeated_observation() -> Result<()> {
    let site = Site::new()?;
    site.save(&board(NOW, 30_000, 0))?;
    let query = PlanQuery::default();
    let params = settings::load_params("session");
    let c = Cockpit::new(&site.conn, &site.state.cfg, NOW, &query, &params, None)?;
    let old = served([
        ("night", c.section_context("night", &site.state.pulse)?),
        ("morning", c.section_context("morning", &site.state.pulse)?),
    ]);
    site.save(&board(NOW + 1, 30_000, 0))?;
    let repeated = site.refresh(&old, &query, NOW + 1)?;
    assert!(!repeated.yes("pending_changed"));
    let mut next = board(NOW + 2, 30_000, 0);
    next["inventory"] = json!([{"item_id":WHIP,"qty":100}]);
    site.save(&next)?;
    let changed = site.refresh(&old, &query, NOW + 2)?;
    assert!(changed.yes("pending_changed"));
    assert!(changed.yes("night_funding_pending") && changed.yes("morning_funding_pending"));
    Ok(())
}

#[tokio::test]
async fn stale_checklist_hides_offers_at_the_exact_deadline() -> Result<()> {
    let site = Site::new()?;
    site.save(&board(NOW, 30_000, 0))?;
    let mut ctx = site.common()?;
    ctx["eos"] = json!({"schedule":{"buy_end_at":NOW+1},"sells":[],"held":[],"leftovers":0,
        "collect":[],"money":{"slots":8},"rows":[{"item_id":DAGGER}],"open_buys":[]});
    let mut old = served([("night", ctx)]);
    let query = PlanQuery::default();
    site.state.cache.start();
    let active = served_context(&site.state, &old, &["night"], NOW, &query, false)?;
    assert!(!active.yes("night_expired") && !active.yes("pending_changed"));
    site.save(&board(NOW + 1, 10, 0))?;
    let expired = served_context(&site.state, &old, &["night"], NOW + 1, &query, false)?;
    assert!(expired.yes("night_expired") && expired.yes("pending_changed"));
    assert!(
        !expired.yes("night_funding_pending"),
        "only show the review link after expiry"
    );
    old.fresh = true;
    let fresh = served_context(&site.state, &old, &["night"], NOW + 1, &query, false)?;
    assert!(fresh.yes("night_expired") && !fresh.yes("pending_changed"));
    assert_eq!(fresh["updating"], json!({}));
    site.state.cache.stop().await;
    Ok(())
}
mod http;
