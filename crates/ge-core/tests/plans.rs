//! Hand-worked cases shared with test_engine_score.py and test_overnight_rule.py.

use ge_core::features::{BUCKET_5M, HOUR};
use ge_core::model::{Bucket, Context, ItemData, Params, UpdateWindow};
use ge_core::{max_order, overnight_rule, score};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

const NOW: i64 = 1_794_916_800;
const NIGHT: i64 = 1_795_035_900;
const DAY: i64 = 86_400;

fn item() -> ItemData {
    let recent: Vec<_> = (0..12)
        .map(|k| {
            let j = (k % 2) as usize;
            Bucket {
                ts: NOW - (12 - k) * BUCKET_5M,
                avg_high: Some([1102.0, 1098.0][j]),
                high_vol: [500.0, 1000.0][j],
                avg_low: Some([1000.0, 1004.0][j]),
                low_vol: [1200.0, 800.0][j],
            }
        })
        .collect();
    let baseline = (0..337)
        .map(|k| {
            let j = (k % 4) as usize;
            Bucket {
                ts: NOW - (337 - k) * HOUR,
                avg_high: Some([1096.0, 1096.0, 1100.0, 1100.0][j]),
                high_vol: 8000.0,
                avg_low: Some([1000.0, 1004.0, 1000.0, 1004.0][j]),
                low_vol: 10000.0,
            }
        })
        .collect();
    ItemData {
        item_id: 1,
        name: "Thing".into(),
        buy_limit: Some(250),
        exempt: false,
        recent_ts: recent.iter().map(|b| b.ts).collect(),
        recent,
        limit_used: 100,
        baseline,
        baseline_ts: None,
        latest: None,
        capture: None,
        kappa: None,
        members: false,
        active_buy: false,
        held_inventory: false,
        buy_limit_group: None,
        limit_reset_at: None,
    }
}

fn context(now: i64, budget: i64) -> Context {
    Context {
        now,
        bankroll: budget,
        liquid: budget,
        slots: Some(8),
        ..Context::default()
    }
}

#[test]
fn ranking_quote_and_shown_amounts_agree_with_the_python_replay() {
    let data = item();
    let ctx = context(NOW, 14_000_000);
    let params = Params {
        trailing_flow_weight: 1.0,
        ..Params::default()
    };
    assert!(score::prefilter(&data, &params, Some(NOW)));
    let c = score::evaluate(&data, &params, &ctx);
    assert!(c.passed && c.flags.is_empty() && c.reasons.is_empty());
    assert_eq!(
        (c.bid, c.ask, c.unit_profit),
        (Some(1005), Some(1097), Some(71))
    );
    assert_eq!((c.qty, c.capital_tied, c.ep), (150, 150_750, 5751.0));
    let n = &c.numbers;
    assert_eq!(n["rank_bid"], 1003);
    assert_eq!(n["rank_ask"], 1099);
    assert_eq!(n["rank_ep"], 5804.25);
    assert_eq!(n["expected_sold_units"], 81);
    assert_eq!(n["expected_completed_qty"], 81.75);
    assert_eq!(n["recent_spread"], 97.73333333333323);
    assert_eq!(n["sigma_low"], 0.0059185707342162275);
    assert_eq!(n["cycle_h"], 0.15958605664488018);
    let (ranked, meta) = score::rank_plan(&[c], &params, &ctx, None, "session");
    assert!(ranked[0].selected);
    assert_eq!(meta["plan_profit_if_filled"], 10650);
    let flips = max_order::volume_flips(&ranked, &params, &ctx, 10);
    assert_eq!(flips[0]["cost"], 150_750);

    let blended = score::evaluate(&data, &Params::default(), &ctx);
    assert_eq!(blended.numbers["flow_scale_buy"], 0.9128711024182745);
    assert_eq!(blended.numbers["flow_scale_sell"], 0.9428091379434188);
    assert_eq!(blended.numbers["touch_sell"], 4500.0);
    assert_eq!(blended.numbers["touch_rate_sell"], 4242.641120745385);
}

#[test]
fn partial_history_and_expired_exit_evidence_stop_before_sizing() {
    let mut data = item();
    let ctx = context(NOW, 14_000_000);
    let params = Params::default();
    data.baseline_ts = Some(BTreeSet::new());
    let missing = score::evaluate(&data, &params, &ctx);
    assert_eq!(
        missing.reasons,
        ["hourly baseline is stale (inf hours old)"]
    );
    assert_eq!(missing.numbers["baseline_age_h"], "Infinity");
    assert!(!missing.numbers.contains_key("offer_qty"));
    data.recent.retain(|b| b.ts != NOW - 600);
    assert!(score::prefilter(&data, &params, Some(NOW + 300)));
    assert!(!score::prefilter(&data, &params, Some(NOW + 301)));
}

#[test]
fn weekly_window_follows_london_dst_and_excludes_endpoint() {
    let window = UpdateWindow::default();
    let utc = |s: &str| s.parse::<jiff::Timestamp>().unwrap().as_second();
    let summer = utc("2026-10-21T09:30:00Z");
    let winter = utc("2026-10-28T10:30:00Z");
    for start in [summer, winter] {
        assert!(!score::in_update_window(start, 0.5, &window));
        assert!(score::in_update_window(start, 0.75, &window));
    }
    let monday = UpdateWindow {
        weekday: 0,
        start: "00:30".into(),
        duration_h: 1.0,
        ..window
    };
    assert!(score::in_update_window(
        utc("2026-11-08T23:00:00Z"),
        2.0,
        &monday
    ));
}

fn overnight_item() -> ItemData {
    let t0 = NIGHT.div_euclid(HOUR) * HOUR;
    let baseline: Vec<_> = (1..=15 * 24)
        .rev()
        .map(|k| {
            let ts = t0 - k * HOUR;
            let low = if (ts - t0).rem_euclid(DAY) == 3 * HOUR {
                940.0
            } else {
                1000.0
            };
            Bucket {
                ts,
                avg_low: Some(low),
                low_vol: 5000.0,
                avg_high: Some(1100.0),
                high_vol: 5000.0,
            }
        })
        .collect();
    ItemData {
        item_id: 2,
        name: "Dip item".into(),
        buy_limit: Some(100_000),
        limit_used: 0,
        recent_ts: vec![],
        recent: vec![],
        baseline_ts: Some(baseline.iter().map(|b| b.ts).collect()),
        baseline,
        ..item()
    }
}

#[test]
fn overnight_excludes_future_prints_and_honors_existing_cash_commitments() {
    let mut data = overnight_item();
    let p = Params::overnight();
    let ctx = context(NIGHT, 20_000_000);
    let c = overnight_rule::evaluate(&data, &p, &ctx, None);
    assert!(c.passed);
    assert_eq!(
        (c.bid, c.ask, c.unit_profit),
        (Some(950), Some(1099), Some(128))
    );
    assert_eq!((c.qty, c.capital_tied, c.ep), (2631, 2_499_450, 128_000.0));
    assert_eq!(c.numbers["nights_used"], 14);
    assert_eq!(c.numbers["volume_spike"], 1.0);
    let ts = NIGHT.div_euclid(HOUR) * HOUR;
    data.baseline.push(Bucket {
        ts,
        avg_low: Some(1.0),
        low_vol: 1e9,
        avg_high: Some(9999.0),
        high_vol: 1.0,
    });
    data.baseline_ts.as_mut().unwrap().insert(ts);
    assert_eq!(overnight_rule::evaluate(&data, &p, &ctx, None), c);
    let broke = Context { liquid: 0, ..ctx };
    assert!(!overnight_rule::evaluate(&data, &p, &broke, None).passed);
    let standing = overnight_rule::evaluate(&data, &p, &broke, Some(37));
    assert_eq!((standing.qty, standing.ep), (37, 37.0 * 128.0));
}

#[test]
fn standing_bids_cannot_reuse_saturated_flow_or_an_ambiguous_expiry_hour() {
    let hours: Vec<_> = (0..8).map(|k| k * HOUR).collect();
    let bought = |flow: &[(i64, f64)], used, expiry| {
        let map: BTreeMap<_, _> = flow
            .iter()
            .map(|&(h, low_vol)| {
                let ts = h * HOUR;
                (
                    ts,
                    Bucket {
                        ts,
                        avg_high: Some(115.0),
                        high_vol: 100.0,
                        avg_low: Some(99.0),
                        low_vol,
                    },
                )
            })
            .collect();
        overnight_rule::night_bought(&map, &hours, 100, 200, 100, used, expiry)
    };
    assert_eq!(bought(&[(0, 2.0), (1, 3.0)], 0, 0), 1);
    assert_eq!(bought(&[(0, 504.0), (5, 1.0)], 0, 0), 100);
    assert_eq!(bought(&[(0, 5.0), (4, 500.0), (5, 500.0)], 0, 0), 101);
    assert_eq!(
        bought(&[(2, 100.0), (3, 500.0), (7, 500.0)], 80, 3 * HOUR),
        120
    );
    assert_eq!(
        overnight_rule::horizon_limit_qty(100, 80, NIGHT, NIGHT + 8 * HOUR, None),
        120
    );
}

proptest! {
    #[test]
    fn overnight_plans_preserve_per_slot_reservations(
        budget in 0i64..=1_000_000_000, slots in 1i64..=8,
        specs in prop::collection::vec((1i64..=50_000, 1i64..=10_000, 0i64..=12), 1..=40),
    ) {
        let ctx = Context { slots: Some(slots), ..context(NIGHT, budget) };
        let params = Params::overnight();
        let cash = max_order::slot_cash(&params, &ctx);
        let orders: Vec<_> = specs.iter().enumerate().map(|(i, &(bid, limit, family))| {
            let qty = limit.min(cash / bid);
            ge_core::model::Candidate {
                item_id: i as i64, bid: Some(bid), qty, passed: qty > 0, ep: limit as f64,
                capital_tied: qty * bid, unit_profit: Some(1), buy_limit_group: Some(family),
                ..Default::default()
            }
        }).collect();
        let (ranked, meta) = overnight_rule::plan(&orders, &params, &ctx, slots);
        let mut selected = BTreeSet::new();
        let mut total = 0;
        for c in ranked.into_iter().filter(|c| c.selected) {
            prop_assert!(selected.insert(max_order::selection_key(&c)));
            prop_assert!(c.capital_tied <= cash);
            total += c.capital_tied;
        }
        prop_assert!(total <= budget && selected.len() <= slots as usize);
        prop_assert_eq!(meta["plan_capital"].as_i64(), Some(total));
        prop_assert_eq!(meta["plan_selected"].as_u64(), Some(selected.len() as u64));
    }
}

#[test]
fn historical_capacity_ranking_is_separate_from_a_funded_plan() {
    // Older studies rank eight candidates after sizing with three cash slots.
    // Even an inconsistent slot argument must never overdraw a funded plan.
    let mut ctx = context(NOW, 300_000);
    ctx.slots = Some(3);
    let params = Params::session();
    let offers: Vec<_> = (1..=8)
        .map(|item_id| score::evaluate(&ItemData { item_id, ..item() }, &params, &ctx))
        .collect();
    let spent = |rows: &[ge_core::model::Candidate]| {
        rows.iter()
            .filter(|r| r.selected)
            .map(|r| r.capital_tied)
            .sum::<i64>()
    };
    let (funded, _) = max_order::plan(&offers, &params, &ctx, 8);
    let (projection, _) = max_order::rank_at_capacity(&offers, &params, &ctx);
    assert!(spent(&funded) > 0 && spent(&funded) <= ctx.liquid);
    assert!(spent(&projection) > ctx.liquid);
}

#[test]
fn consuming_plans_reuse_failed_records_in_order_and_exclude_them_from_the_budget() {
    let ctx = context(NOW, 14_000_000);
    let params = Params::session();
    let good = score::evaluate(&item(), &params, &ctx);
    assert!(good.passed);
    let offer = |id| ge_core::model::Candidate {
        item_id: id,
        ..good.clone()
    };
    let failed = |id| {
        let mut row = offer(id);
        row.passed = false;
        row.selected = true;
        row.reasons.push(format!("failed {id}"));
        row.numbers
            .insert("note".into(), "kept in original map".into());
        row
    };
    let mixed = vec![
        offer(8),
        failed(7),
        offer(3),
        failed(3),
        failed(1),
        offer(5),
    ];
    for mode in ["session", "overnight"] {
        let input = mixed.clone();
        let storage = input.as_ptr();
        let explanation = input[1].numbers["note"].as_str().unwrap().as_ptr();
        let (ranked, meta) = score::rank_plan_owned(input, &params, &ctx, Some(1), mode);
        assert_eq!(ranked.as_ptr(), storage);
        assert_eq!(
            ranked[3].numbers["note"].as_str().unwrap().as_ptr(),
            explanation
        );
        assert_eq!(
            ranked.iter().map(|c| c.item_id).collect::<Vec<_>>(),
            [3, 5, 8, 7, 3, 1]
        );
        assert_eq!(&ranked[3..], &[failed(7), failed(3), failed(1)]);
        assert_eq!(meta["plan_selected"], 1);
        assert_eq!(meta["plan_capital"], ranked[0].capital_tied);
        assert_eq!(
            (ranked, meta),
            score::rank_plan(&mixed, &params, &ctx, Some(1), mode)
        );
        for failures in [vec![], vec![failed(1), failed(1), failed(2)]] {
            let (ranked, meta) =
                score::rank_plan_owned(failures.clone(), &params, &ctx, Some(1), mode);
            assert_eq!(ranked, failures);
            assert_eq!(meta["plan_selected"], 0);
            assert_eq!(meta["plan_capital"], 0);
        }
    }
}
