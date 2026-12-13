use ge_core::{
    checkins::{self, Bar, DAYS, EMPTY, FEATURES, HISTORY, HOUR, Market, RECIPES},
    filters::TRADEABLE_BOND,
    visit_rank as rank, visit_sizes as sizes,
};
use proptest::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

fn chart() -> [Bar; HISTORY] {
    [Bar::from([90, 90, 100, 110, 150]); HISTORY]
}

fn market(item: i64, family: i64, limit: i64) -> Market {
    checkins::screen(
        item,
        family,
        Some(limit),
        false,
        &chart(),
        12,
        12,
        &["quartile"],
    )
    .unwrap()
    .pop()
    .unwrap()
}

#[test]
fn historical_fill_requires_integer_price_and_a_subsequent_visit() {
    let offer = market(9001, 9001, 1000);
    assert_eq!((offer.bid, offer.ask, offer.limit_qty), (90, 110, 180));
    assert!(
        offer
            .passages
            .iter()
            .all(|p| (p.supply, p.demand, p.mark) == (1200, 1800, 89))
    );
    let ticket = checkins::ticket(&offer, 120).unwrap();
    assert_eq!(
        (ticket.net, ticket.bought, ticket.completed),
        (18, DAYS as i64, DAYS as i64)
    );
    assert_eq!(ticket.rule, 90.0);
    assert_eq!(ticket.features.len(), FEATURES.len());
    assert!(checkins::ticket(&offer, 181).is_err());

    let mut bars = chart();
    bars[24..36].fill(Bar::from([90, 91, 100, 110, 150]));
    let path = checkins::passage(&bars, 24, 12, 12, false, "quartile").unwrap();
    assert_eq!((path.bid, path.supply), (90, 0));
    let before = checkins::passage(&bars, 34, 4, 8, false, "middle").unwrap();
    bars[38..46].fill(Bar::from([64, 65, 800, 400, 20]));
    let after = checkins::passage(&bars, 34, 4, 8, false, "middle").unwrap();
    assert_eq!(
        (before.bid, before.ask, before.supply),
        (after.bid, after.ask, after.supply)
    );
    assert_eq!(after.demand, 160);
    assert!(after.mark < before.mark);
    bars[46..].fill(EMPTY);
    assert_eq!(
        after,
        checkins::passage(&bars, 34, 4, 8, false, "middle").unwrap()
    );
}

#[test]
fn unsupported_items_stale_or_dislocated_charts_and_listing_age() {
    let screen = |item, limit, bars: &[Bar]| {
        checkins::screen(item, item, limit, false, bars, 4, 12, &RECIPES)
    };
    let mut bars = chart();
    assert!(screen(TRADEABLE_BOND, Some(100), &bars).unwrap().is_empty());
    assert!(screen(2, None, &bars).unwrap().is_empty());
    assert!(screen(2, Some(100), &bars[1..]).is_err());
    bars[HISTORY - 6..].fill(Bar::from([500, 500, 500, 600, 500]));
    assert!(screen(2, Some(100), &bars).unwrap().is_empty());
    for count in [4, 24, 168] {
        let mut bars = chart();
        bars[HISTORY - count..].fill(EMPTY);
        assert!(screen(2, Some(100), &bars).unwrap().is_empty());
    }
    for (age, exempt, ask) in [(0, false, 132), (1, false, 110), (0, true, 130)] {
        assert_eq!(
            checkins::reprice(&chart(), exempt, "middle", 130, age, 1),
            Ok(Some(ask))
        );
    }
    assert_eq!(checkins::reprice(&[], false, "middle", 130, 0, 1), Ok(None));
}

#[test]
fn varied_chart_matches_python_features_and_rates() {
    // Same deterministic integer bars and reference results from engine/checkins.py.
    let bars: Vec<_> = (0..HISTORY as i64)
        .map(|i| {
            Bar::from([
                91 + i % 7,
                91 + i % 7 + i % 2,
                300 + (i * 61) % 359,
                116 + i % 5,
                297 + (i * 79) % 503,
            ])
        })
        .collect();
    let offers = checkins::screen(10001, -10, Some(400), false, &bars, 10, 14, &RECIPES).unwrap();
    assert_eq!(offers.len(), 4);
    for (offer, (bid, ask, depth, rule)) in offers.iter().zip([
        (92, 119, 294, 87.05228179596308),
        (94, 118, 400, 91.90472042001751),
        (95, 117, 400, 83.62101963594104),
        (89, 117, 400, 0.0),
    ]) {
        assert_eq!((offer.bid, offer.ask, offer.limit_qty), (bid, ask, depth));
        assert_eq!(checkins::ticket(offer, 100).unwrap().rule, rule);
    }
    let ticket = checkins::ticket(&offers[0], 100).unwrap();
    assert_eq!(
        &ticket.features[27..32],
        &[
            0.24087732919254656,
            0.013784420159599384,
            0.10869565217391304,
            0.23850334448160532,
            0.2355072463768116
        ]
    );
}

fn model() -> Value {
    let mut heads = json!({});
    for key in rank::HEADS {
        heads[key] = json!({"base":0,"trees":vec![json!([[0,12,1,2],[0.001],[0.003]]);96]});
    }
    json!({"schema":rank::SCHEMA,"features":FEATURES.as_slice(),"heads":heads,"fit":{"cutoff":20,"last_target":19}})
}

#[test]
fn validated_tree_heads_only_and_agreement_can_veto_orders() {
    let mut raw = model();
    let model = rank::validate(&raw).unwrap();
    let ticket = checkins::ticket(&market(9001, 9001, 1000), 25).unwrap();
    assert!((rank::estimate(&ticket, &model).unwrap().stock - 0.096).abs() < 1e-14);
    assert!(
        rank::ranked([ticket], "agreement", Some(&model))
            .unwrap()
            .is_empty()
    );
    for bad in [
        json!([[0, 0, 1, 0], [1]]),
        json!([[0, null, 1, 2], [1], [2]]),
        json!([[false]]),
        json!([[0, 0, 1, 5], [2]]),
        json!([[35, 0, 1, 1], [1]]),
    ] {
        raw["heads"]["upside"]["trees"][0] = bad;
        assert!(rank::validate(&raw).is_err());
    }
}

#[test]
fn reset_windows_and_partial_allowances() {
    let pool = [
        market(101, -1, 50),
        market(102, -1, 50),
        market(103, 103, 50),
    ];
    let ranking = rank::ranked(rank::tickets(&pool, 100_000).unwrap(), "rule", None).unwrap();
    let mut caps = BTreeMap::from([(101, 50), (102, 50), (103, 50)]);
    for (hours, expected) in [(4, 50), (7, 50), (8, 100), (11, 100), (12, 150), (24, 150)] {
        for (mode, capital, max) in [
            ("spare", 100_000, expected),
            ("guarded", 100_000, expected.min(60)),
            ("spare", 28_800, expected.min(80)),
            ("single", 100_000, 50),
        ] {
            let limits = sizes::capacities(&pool, capital, hours * HOUR, mode).unwrap();
            assert_eq!(limits[&(101, "quartile".into())], (50, max));
        }
    }
    let bounds = sizes::capacities(&pool, 100_000, 12 * HOUR, "spare").unwrap();
    let allocate = |cash, caps: &BTreeMap<_, _>, mode| {
        sizes::allocate(&ranking, cash, 8, &BTreeSet::new(), caps, &bounds, mode)
            .unwrap()
            .into_iter()
            .map(|o| (o.ticket().item_id, o.qty))
            .collect::<Vec<_>>()
    };
    assert_eq!(allocate(90 * 170, &caps, "spare"), [(101, 120), (103, 50)]);
    assert_eq!(allocate(90 * 170, &caps, "priority"), [(101, 150)]);
    assert_eq!(
        allocate(90 * 120, &caps, "priority"),
        [(101, 50), (103, 50)]
    );
    caps.insert(101, 40);
    caps.insert(102, 40);
    assert_eq!(allocate(100_000, &caps, "spare"), [(103, 150), (101, 34)]);
    assert!(allocate(100_000, &BTreeMap::new(), "spare").is_empty());
}

proptest! {
    #[test]
    fn longer_bids_obey_cash_slots_families_and_existing_usage(cash in 0i64..100_001,free in 0i64..=8,allowance in 0i64..=50,seconds in 1i64..=86400,blocked in any::<bool>()) {
        let pool=[market(101,-1,50),market(102,-1,50),market(103,103,50)];
        let ranking=rank::ranked(rank::tickets(&pool,100_000).unwrap(),"rule",None).unwrap();
        let caps=BTreeMap::from([(101,allowance),(102,allowance),(103,50)]);
        let blocked=if blocked{BTreeSet::from([-1])}else{BTreeSet::new()};
        let base=rank::fund(&ranking,cash,free,&blocked,&caps).unwrap();
        for mode in sizes::MODES{
            let bounds=sizes::capacities(&pool,100_000,seconds,mode).unwrap();
            let rows=sizes::allocate(&ranking,cash,free,&blocked,&caps,&bounds,mode).unwrap();
            prop_assert!(rows.len()<=free as usize);
            prop_assert!(rows.iter().map(|o|o.cost()).sum::<i128>()<=cash.into());
            let mut used=blocked.clone();
            for order in &rows{
                prop_assert!(used.insert(order.ticket().family));
                prop_assert!(order.cost()<=25_000);
                prop_assert!(order.qty<=order.limit*sizes::windows(seconds).unwrap());
                let allowed=caps[&order.ticket().item_id];
                prop_assert!(order.qty<=allowed || allowed==order.limit);
            }
            if mode=="spare"{
                prop_assert!(rows.iter().map(|o|&o.choice).eq(&base));
            }
        }
    }
}
