//! Buy now, next-up offers, day lows and overnight planning. Price evidence,
//! exposure, test arms and published model are fixed for the duration of one
//! dashboard snapshot. An inexpensive strip refresh can avoid a screen entirely.
use super::*;
use ge_core::{
    features::{BUCKET_5M, BUCKETS_PER_HOUR},
    filters, idle_slots, max_order, ml_slot,
    model::Numbers,
    overnight, overnight_rule, overnight_signals, placement,
    positions::RECENT_S,
    pynum::{median, round, round_ndigits},
    score,
    tax::{break_even_ask, net_proceeds},
};
use ge_ledger::{bid_test, bridge_views, fill_record, lead};
use ge_screen::{conversion_alerts, ml_live};
use once_cell::unsync::OnceCell;
use std::sync::Arc;

const IDEA_ROWS: usize = 30;
const NEXT_UP_ROWS: i64 = 3;
const DIP_ROWS: usize = 3;
const DAYLOW_ROWS: usize = 5;
const SHARED_FLAGS: [&str; 3] = [
    "spread not persistent",
    filters::FLAG_SELLERS,
    filters::FLAG_EDGE_UNDER_MOVE,
];
const HISTORY_REASONS: [&str; 7] = [
    "short history",
    "hourly baseline",
    "too few baseline returns",
    "too few paired",
    "too few comparable",
    "too few usable exit",
    "too few recent market updates",
];

type Hour = (Option<f64>, Option<f64>);
type NextUp = (Vec<Candidate>, BTreeMap<i64, Option<f64>>);
type Key = (&'static str, i64);

#[derive(Default)]
pub(super) struct BuyCache {
    model: OnceCell<Option<Arc<ml_live::Model>>>,
    screen: OnceCell<(Vec<Candidate>, Value)>,
    next_up: OnceCell<NextUp>,
    test: OnceCell<Value>,
    arms: OnceCell<BTreeMap<i64, placement::Arm>>,
    volume_flips: OnceCell<Vec<Value>>,
    fill_record: OnceCell<Value>,
    lead_info: OnceCell<Value>,
    exposed: OnceCell<BTreeSet<Key>>,
    night: OnceCell<Value>,
    daylow: OnceCell<Value>,
}

/// A market-wide caveat belongs on the panel. Keep narrower warnings on
/// individual rows only when they identify fewer than half of the offers.
fn row_tags(rows: &mut [Value]) -> bool {
    let count = rows.len();
    let shared = SHARED_FLAGS.map(|prefix| {
        rows.iter()
            .filter(|row| {
                row.list("flags")
                    .iter()
                    .any(|f| f.as_str().is_some_and(|s| s.starts_with(prefix)))
            })
            .count()
    });
    let mut update = false;
    for row in rows {
        let tags = row
            .list("flags")
            .iter()
            .filter_map(Value::as_str)
            .filter(|flag| {
                if flag.starts_with(filters::FLAG_UPDATE_WINDOW) {
                    update = true;
                    return false;
                }
                SHARED_FLAGS
                    .iter()
                    .position(|&p| flag.starts_with(p))
                    .is_none_or(|i| 2 * shared[i] < count)
            })
            .map(Value::from)
            .collect();
        row["tags"] = Value::Array(tags);
    }
    update
}

fn next_up_budget(liquid: i64, ge: &Value, slots: i64) -> Result<Value> {
    let mut smallest = None;
    if ge.yes("ge_loaded") {
        for s in ge.list("slots") {
            if s.yes("seen") && s["state"] != "EMPTY" && s.int("slot") < slots {
                let gp = product(s.int("price"), s.int("qty"))?;
                if gp > 0 && smallest.is_none_or(|n| gp < n) {
                    smallest = Some(gp);
                }
            }
        }
    }
    let free = liquid.max(0);
    Ok(match smallest {
        Some(amount) if amount > free => json!({"amount": amount, "source": "offer"}),
        _ => json!({"amount": free, "source": "free"}),
    })
}

/// The SVG band uses equal x steps for hours with either side quoted. Use
/// the other side for a missing boundary and separate overlapping labels.
fn range_chart(series: &[Hour], bid: i64, ask: i64) -> Value {
    let points: Vec<_> = series
        .iter()
        .copied()
        .filter_map(|(hi, lo)| Some((hi.or(lo)?, lo.or(hi)?)))
        .collect();
    if points.len() < 2 {
        return json!({});
    }
    let mut low = bid.min(ask) as f64;
    let mut high = bid.max(ask) as f64;
    for &(hi, lo) in &points {
        low = low.min(hi).min(lo);
        high = high.max(hi).max(lo);
    }
    let pad = if high == low {
        1.0
    } else {
        (high - low) * 0.08
    };
    low -= pad;
    high += pad;
    let y = |v| round_ndigits(80.0 - (v - low) / (high - low) * 80.0, 1);
    let mut top = Vec::new();
    let mut bottom = Vec::new();
    for (i, &(hi, lo)) in points.iter().enumerate() {
        let x = round_ndigits(i as f64 / (points.len() - 1) as f64 * 240.0, 1);
        top.push(format!("{x:.1},{:.1}", y(hi)));
        bottom.push(format!("{x:.1},{:.1}", y(lo)));
    }
    let buy_y = y(bid as f64);
    let sell_y = y(ask as f64);
    let mut buy_pct = buy_y / 80.0 * 100.0;
    let mut sell_pct = sell_y / 80.0 * 100.0;
    if (buy_pct - sell_pct).abs() < 16.0 {
        (buy_pct, sell_pct) = (buy_pct.max(sell_pct + 16.0), sell_pct.min(buy_pct - 16.0));
    }
    json!({
        "top": top.join(" "), "bottom": bottom.join(" "),
        "band": top.iter().chain(bottom.iter().rev()).cloned().collect::<Vec<_>>().join(" "),
        "buy_y": buy_y, "sell_y": sell_y,
        "buy_pct": round_ndigits(buy_pct, 1), "sell_pct": round_ndigits(sell_pct, 1),
        "low": series.iter().filter_map(|x| x.1).reduce(f64::min).map(round),
        "high": series.iter().filter_map(|x| x.0).reduce(f64::max).map(round),
    })
}

/// Common offer format for the dashboard and the two checklists.
pub(super) fn offer_view(c: &Candidate, exempt: &BTreeSet<i64>) -> Result<Value> {
    let (Some(bid), Some(ask)) = (c.bid, c.ask) else {
        return Err(Error::Invalid("offer missing a quote".into()));
    };
    let n = &c.numbers;
    let profit = c.unit_profit.unwrap_or(0);
    let mut view = json!({
        "item_id": c.item_id, "name": c.name, "bid": bid, "ask": ask, "qty": c.qty,
        "unit_profit": profit, "tax": total(ask as i128 - bid as i128 - profit as i128)?,
        "break_even": break_even_ask(bid, exempt.contains(&c.item_id)),
        "profit_if_filled": n.get("profit_if_filled").cloned().unwrap_or(json!(product(c.qty, profit)?)),
        "ep": c.ep, "lead": c.ep, "sold": n.get("expected_sold_units"), "cost": c.capital_tied,
        "roi": if bid == 0 { 0.0 } else { profit as f64 / bid as f64 },
        "flags": c.flags, "numbers": n, "in_plan": c.selected,
        "quote_join": n.get("quote_join").cloned().unwrap_or(json!(0)),
    });
    for (key, source) in [
        ("buy_h", "buy_time_h"),
        ("sell_h", "sell_time_h"),
        ("vol_buy", "hourly_buy_vol"),
        ("vol_sell", "hourly_sell_vol"),
        ("limit_remaining", "limit_remaining"),
        ("buy_limit", "buy_limit"),
        ("bound", "quantity_bound"),
        ("slot_cash", "cash_per_slot"),
        ("completed", "expected_completed_qty"),
        ("unsold", "expected_unsold_qty"),
        ("score", "score"),
        ("fill_frequency", "fill_frequency"),
        ("nights", "nights_used"),
        ("bid_arm", "bid_arm"),
        ("control_bid", "control_bid"),
        ("bid_ref", "bid_ref"),
    ] {
        view[key] = n.get(source).cloned().unwrap_or_default();
    }
    Ok(view)
}

fn flip_view(f: &Value, exempt: &BTreeSet<i64>) -> Result<Value> {
    let bid = f.int("bid");
    let tax = total(f.int("ask") as i128 - bid as i128 - f.int("unit_profit") as i128)?;
    Ok(json!({
        "item_id": f["item_id"], "name": f["name"], "bid": bid, "ask": f["ask"],
        "qty": f["max_buy"], "unit_profit": f["unit_profit"], "tax": tax,
        "break_even": break_even_ask(bid, exempt.contains(&f.int("item_id"))),
        "profit_if_filled": f["quick_profit"], "ep": f["ep"], "lead": f["ep"],
        "cost": f["cost"], "roi": f["roi"], "buy_h": f["buy_time_h"],
        "sell_h": f["sell_time_h"], "vol_buy": f["hourly_buy_vol"],
        "vol_sell": f["hourly_sell_vol"], "limit_remaining": f["limit_remaining"],
        "buy_limit": f["buy_limit"], "bound": f["quantity_bound"], "flags": f["flags"],
        "in_plan": f["in_plan"], "bid_arm": f["bid_arm"], "control_bid": f["control_bid"],
        "bid_ref": f["bid_ref"], "quote_join": f.get("quote_join").cloned().unwrap_or(json!(0)),
    }))
}

fn dip_key(row: &screener::DipRow) -> Key {
    row.buy_limit_group
        .map_or(("item", row.item_id), |id| ("group", id))
}

fn dip_view(
    row: &screener::DipRow,
    cash: i64,
    exempt: bool,
    horizon_cap: Option<i64>,
) -> Result<Value> {
    let d = &row.dip;
    let left = (row.buy_limit - row.limit_used).max(0);
    let mut cap = horizon_cap.unwrap_or(left);
    let mut bound = "buy limit";
    if horizon_cap.is_some() {
        let sellable = (d.at_ask_units as f64
            * (overnight_signals::SELL_CAPTURE / overnight_signals::SELL_SHARE))
            as i64;
        if cap > left.max(sellable) {
            cap = left.max(sellable);
            bound = "sell volume";
        }
    }
    let qty = cap.min(cash.div_euclid(d.bid));
    let unit = net_proceeds(d.ask, exempt) - d.bid;
    let high = d.day_high.map(|h| net_proceeds(h - 1, exempt) - d.bid);
    Ok(json!({
        "item_id": row.item_id, "name": row.name, "bid": d.bid, "ask": d.ask,
        "qty": qty, "bound": if qty == cap { bound } else { "cash share" },
        "unit_profit": unit, "profit_if_filled": product(qty, unit)?, "cost": product(d.bid, qty)?,
        "depth": d.depth, "far_under_week": d.far_under_week(), "under_week": d.under_week(),
        "record": d.dips, "recovered": d.recovered, "at_ask_units": d.at_ask_units,
        "day_low": d.day_low, "day_high": d.day_high, "high_unit": high,
        "high_gp": high.map(|profit|product(qty, profit)).transpose()?,
        "limit_remaining": left, "buy_limit": row.buy_limit, "key": dip_key(row),
    }))
}

fn lead_view(profit: f64, tier: Option<i64>, info: &Value) -> Value {
    let raw = round(profit);
    let kept = info["kept"][lead::band_index(tier)]
        .as_f64()
        .expect("retained share");
    let range = [0, 1].map(|i: usize| info["range"][i].as_f64().expect("profit range"));
    let (lo, hi) = lead::lead_range(raw, range);
    json!({"lead":lead::shown(raw, kept), "lead_raw":raw, "kept":kept, "lead_lo":lo,
        "lead_hi":hi, "range_own":info["range_own"]})
}

fn fill_view(n: &Numbers, qty: i64, record: &Value) -> Option<Value> {
    let k = n.get("K")?.as_i64()?;
    if k == 0 {
        return None;
    }
    let buy = n.get("touch_buy")?.as_f64()?;
    let sell = n.get("touch_sell")?.as_f64()?;
    let leg = |side: &str, units, hours: &str| {
        fill_record::leg(record, side, fill_record::pace_h(qty, units, k))
            .unwrap_or_else(|| json!({"estimate_h":n.get(hours)}))
    };
    let instant_sells = n
        .get("hourly_buy_vol")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        * k as f64
        / BUCKETS_PER_HOUR as f64;
    let dip = fill_record::is_dip(buy, instant_sells).then(|| {
        let mut own = record["buy"]["dip"].clone();
        own["expected_bought"] = n.get("expected_bought_qty").cloned().unwrap_or_default();
        own
    });
    Some(
        json!({"buy":leg("buy",buy,"buy_time_h"), "sell":leg("sell",sell,"sell_time_h"), "dip":dip}),
    )
}

pub(super) fn positions(cands: &[Candidate], rows: &[Candidate]) -> BTreeMap<i64, i64> {
    let wanted: BTreeSet<_> = rows.iter().map(|r| r.item_id).collect();
    cands
        .iter()
        .filter(|c| c.passed)
        .enumerate()
        .filter(|(_, c)| wanted.contains(&c.item_id))
        .map(|(i, c)| (c.item_id, i as i64 + 1))
        .collect()
}

impl Cockpit<'_> {
    fn slots_total(&self) -> i64 {
        if self.params.members {
            self.params.slots
        } else {
            self.params.slots.min(3)
        }
    }

    pub(super) fn idle(&self) -> Result<Value> {
        if !self.ge.yes("slots_known")
            || !self.ge.yes("cash_known")
            || self.budget["source"] != "live"
            || self.budget.int("slots") <= 0
            || self.stale()
        {
            return Ok(Value::Null);
        }
        let empty: Vec<_> = self
            .ge
            .list("slots")
            .iter()
            .filter(|s| s["state"] == "EMPTY" && s.int("slot") < self.slots_total())
            .map(|s| s.int("slot"))
            .collect();
        if empty.is_empty() {
            return Ok(Value::Null);
        }
        let since_ms = product(self.now - 7 * 86400, 1000)?;
        let mut events = self
            .conn
            .prepare_cached(
                "SELECT max(t_ms), type, slot FROM ge_bridge_events WHERE t_ms >= ?
             AND type IN ('baseline', 'placed', 'cleared') GROUP BY slot
             UNION ALL SELECT max(t_ms), type, NULL FROM ge_bridge_events WHERE t_ms >= ?
             AND type IN ('start', 'login', 'logout') GROUP BY type",
            )?
            .query_map([since_ms, since_ms], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        events.sort_by_key(|r| r.0);
        for event in &mut events {
            event.0 = event.0.div_euclid(1000);
        }
        let durations = idle_slots::empty_for(&events, &empty, self.now);
        if durations.values().all(|&s| s < idle_slots::EMPTY_SLOT_S) {
            return Ok(Value::Null);
        }
        let cheapest = self
            .plan_rows()?
            .iter()
            .filter(|c| c.qty > 0)
            .map(|c| c.capital_tied)
            .min();
        Ok(json!(idle_slots::idle_line(
            &durations,
            self.budget.int("slots"),
            self.ge.int("inventory_cash"),
            cheapest
        )))
    }

    pub(super) fn next_up(&self) -> Result<Option<Value>> {
        if self.budget.int("slots") > 0 {
            Ok(None)
        } else if self.budget["source"] == "manual" {
            Ok(Some(
                json!({"amount": self.ctx.liquid.max(0), "source": "what-if"}),
            ))
        } else {
            Ok(Some(next_up_budget(
                self.ctx.liquid,
                &self.ge,
                self.slots_total(),
            )?))
        }
    }

    /// The published ranker was fitted to the half-session buy window only.
    pub(super) fn model(&self) -> Option<&ml_live::Model> {
        self.buys
            .model
            .get_or_init(|| {
                if self.params.bid_life_min > 0.0 {
                    None
                } else {
                    ml_live::current(self.cfg)
                }
            })
            .as_deref()
    }

    fn screened(&self) -> Result<&(Vec<Candidate>, Value)> {
        self.buys.screen.get_or_try_init(|| {
            let next_up = self.next_up()?;
            let mut ctx = self.ctx.clone();
            if let Some(budget) = &next_up {
                ctx.liquid = budget.int("amount");
            }
            let (mut ranked, mut meta) = screener::run_screen(
                self.conn,
                self.now,
                self.cfg,
                self.params,
                &ctx,
                "session",
                &self.ignored,
            )?;
            ctx.slots = Some(meta.get("free_slots").and_then(Value::as_i64).unwrap_or(0));
            let n = max_order::plan_slots(self.params, &ctx);
            if let Some(model) = self.model()
                && next_up.is_none()
                && meta.get("stale") != Some(&Value::Bool(true))
                && n > 0
                && let Some((planned, plan_meta)) = ml_slot::plan(
                    &model.ranker,
                    &ranked,
                    self.params,
                    self.ctx.liquid,
                    n,
                    self.now,
                )
            {
                let mut chosen: BTreeMap<_, _> = planned
                    .into_iter()
                    .filter(|c| c.selected)
                    .map(|mut c| {
                        c.numbers.insert("ml_ranked".into(), json!(model.model_id));
                        (c.item_id, c)
                    })
                    .collect();
                // Mark the model's picks in the original screen order. Restore
                // displaced choices to the quantity affordable with one slot.
                let mut flips = meta.remove("volume_flips").unwrap_or_else(|| json!([]));
                if let Some(flips) = flips.as_array_mut() {
                    for f in flips {
                        f["in_plan"] = json!(chosen.contains_key(&f.int("item_id")));
                    }
                }
                for c in &mut ranked {
                    if let Some(pick) = chosen.remove(&c.item_id) {
                        *c = pick;
                    } else if c.selected {
                        *c = ml_slot::unselected(c, self.params);
                    }
                }
                meta.extend(plan_meta);
                meta.insert("volume_flips".into(), flips);
            }
            Ok((ranked, Value::Object(meta)))
        })
    }

    pub(super) fn candidates(&self) -> Result<&[Candidate]> {
        Ok(&self.screened()?.0)
    }
    pub(super) fn screen_meta(&self) -> Result<&Value> {
        Ok(&self.screened()?.1)
    }

    pub(super) fn plan_rows(&self) -> Result<Vec<Candidate>> {
        Ok(self
            .candidates()?
            .iter()
            .filter(|c| c.passed && c.selected)
            .cloned()
            .collect())
    }

    pub(super) fn next_up_scored(&self) -> Result<&NextUp> {
        self.buys.next_up.get_or_try_init(|| {
            if self.next_up()?.is_none() {
                return Ok(NextUp::default());
            }
            let cands = self.candidates()?;
            let Some(model) = self.model() else {
                return Ok((max_order::top_offers(cands, NEXT_UP_ROWS), BTreeMap::new()));
            };
            let (mut rows, scores) = ml_slot::next_up(&model.ranker, cands, NEXT_UP_ROWS, self.now);
            for row in &mut rows {
                row.numbers
                    .insert("ml_ranked".into(), json!(model.model_id));
            }
            Ok((rows, scores.into_iter().collect()))
        })
    }

    pub(super) fn next_up_rows(&self) -> Result<Vec<Candidate>> {
        Ok(self.next_up_scored()?.0.clone())
    }

    pub(super) fn ideas(&self) -> Result<Vec<Candidate>> {
        let shown = &self.next_up_scored()?.0;
        Ok(self
            .candidates()?
            .iter()
            .filter(|c| c.passed && !c.selected && !shown.iter().any(|r| r.item_id == c.item_id))
            .take(IDEA_ROWS)
            .cloned()
            .collect())
    }

    fn test(&self) -> Result<&Value> {
        self.buys.test.get_or_try_init(|| {
            Ok(bid_test::status(
                self.conn,
                self.now,
                self.params.bid_experiment,
            )?)
        })
    }

    /// Only plan, next-up and volume rows enter the hourly experiment. An
    /// eligible item seen on multiple panels has a single arm on all of them.
    fn arms(&self) -> Result<&BTreeMap<i64, placement::Arm>> {
        self.buys.arms.get_or_try_init(|| {
            let mut arms = BTreeMap::new();
            if !self.test()?.yes("assigning") {
                return Ok(arms);
            }
            let mut ids: BTreeSet<_> = self
                .plan_rows()?
                .iter()
                .chain(&self.next_up_scored()?.0)
                .map(|c| c.item_id)
                .collect();
            ids.extend(
                self.screen_meta()?
                    .list("volume_flips")
                    .iter()
                    .map(|f| f.int("item_id")),
            );
            for c in self
                .candidates()?
                .iter()
                .filter(|c| ids.contains(&c.item_id))
            {
                if let (Some(bid), Some(ask)) = (c.bid, c.ask) {
                    let passes = placement::quote_passes(
                        ask,
                        self.exempt.contains(&c.item_id),
                        self.params.min_unit_profit,
                        self.params.min_margin_fraction,
                    );
                    if let Some(arm) =
                        placement::choose(c.item_id, bid, &c.numbers, self.now, passes)
                    {
                        arms.insert(c.item_id, arm);
                    }
                }
            }
            Ok(arms)
        })
    }

    pub(super) fn armed(&self, cands: &[Candidate]) -> Result<Vec<Candidate>> {
        let arms = self.arms()?;
        cands
            .iter()
            .map(|c| match arms.get(&c.item_id) {
                Some(arm) => placement::with_arm(c, arm, self.exempt.contains(&c.item_id))
                    .map_err(|e| Error::Invalid(e.into())),
                None => Ok(c.clone()),
            })
            .collect()
    }

    fn volume_flips(&self) -> Result<&[Value]> {
        self.buys
            .volume_flips
            .get_or_try_init(|| {
                let arms = self.arms()?;
                self.screen_meta()?
                    .list("volume_flips")
                    .iter()
                    .map(|f| {
                        let id = f.int("item_id");
                        let Some(arm) = arms.get(&id) else {
                            return Ok(f.clone());
                        };
                        let n = f
                            .as_object()
                            .ok_or_else(|| Error::Invalid("invalid volume row".into()))?;
                        placement::flip_with_arm(n, arm, self.exempt.contains(&id))
                            .map(Value::Object)
                            .map_err(|e| Error::Invalid(e.into()))
                    })
                    .collect::<Result<_>>()
            })
            .map(Vec::as_slice)
    }

    /// Volume rows are recorded at their own quantity, even if an item also
    /// appears in the plan with a smaller offer.
    pub(super) fn flip_candidates(&self) -> Result<Vec<Candidate>> {
        let flips = self.volume_flips()?;
        if flips.is_empty() {
            return Ok(Vec::new());
        }
        let cands: BTreeMap<_, _> = self.candidates()?.iter().map(|c| (c.item_id, c)).collect();
        let arms = self.arms()?;
        flips
            .iter()
            .map(|f| {
                let id = f.int("item_id");
                let mut c = max_order::resize(
                    cands[&id],
                    f.int("max_buy"),
                    f.text("quantity_bound"),
                    self.params,
                );
                if let Some(arm) = arms.get(&id) {
                    c = placement::with_arm(&c, arm, self.exempt.contains(&id))
                        .map_err(|e| Error::Invalid(e.into()))?;
                }
                c.passed = true;
                Ok(c)
            })
            .collect()
    }

    pub(super) fn test_flips(&self) -> Result<Vec<Candidate>> {
        Ok(self
            .flip_candidates()?
            .into_iter()
            .zip(self.volume_flips()?)
            .filter_map(|(c, f)| (!f["bid_arm"].is_null() && !f.yes("in_plan")).then_some(c))
            .collect())
    }

    pub(super) fn empty_reason(&self) -> Result<Option<Value>> {
        let meta = self.screen_meta()?;
        if meta.yes("stale") {
            return Ok(Some(json!({"code":"stale","age_s":self.market["age_s"]})));
        }
        if meta["newest_ts"].is_null() {
            return Ok(Some(json!({"code":"no_market"})));
        }
        if self.budget["source"] == "live" && !self.ge.yes("cash_known") {
            return Ok(Some(json!({"code":"no_cash"})));
        }
        if !self.plan_rows()?.is_empty() || !self.next_up_scored()?.0.is_empty() {
            return Ok(None);
        }
        if self.budget.int("slots") <= 0 {
            return Ok(Some(
                json!({"code":"no_slots","kept":self.budget["reserved_slots"]}),
            ));
        }
        if self.budget.int("amount") <= 0 {
            return Ok(Some(json!({"code":"no_budget"})));
        }
        let passed: Vec<_> = self.candidates()?.iter().filter(|c| c.passed).collect();
        if passed.is_empty() {
            let mut failures: Vec<_> = meta["failures"]
                .as_object()
                .into_iter()
                .flat_map(|f| f.iter())
                .map(|(r, n)| (r, n.as_i64().unwrap_or_default()))
                .collect();
            failures.sort_by(|(a, x), (b, y)| y.cmp(x).then_with(|| a.cmp(b)));
            let history = !failures.is_empty()
                && failures.iter().all(|(reason, _)| {
                    HISTORY_REASONS
                        .iter()
                        .any(|&prefix| reason.starts_with(prefix))
                });
            failures.truncate(4);
            return Ok(Some(
                json!({"code":if history {"history"} else {"filtered"},
                "failures":failures,"considered":meta["considered"]}),
            ));
        }
        if passed.iter().all(|c| c.qty <= 0) {
            return Ok(Some(
                json!({"code":"slot_cash","slot_cash":meta["plan_slot_cash"]}),
            ));
        }
        Ok(Some(json!({"code":"no_profit","passed":passed.len()})))
    }

    fn series(&self, cands: &[Candidate]) -> Result<BTreeMap<i64, Vec<Hour>>> {
        let mut out: BTreeMap<i64, Vec<Hour>> = BTreeMap::new();
        if cands.is_empty() {
            return Ok(out);
        }
        let ids: Vec<_> = cands.iter().map(|c| c.item_id).collect();
        let mut query = self.conn.prepare_cached(
            "SELECT item_id, avg_high, avg_low FROM bucket_1h
             WHERE item_id IN (SELECT value FROM json_each(?))
             AND ts >= ? AND ts <= ? ORDER BY ts",
        )?;
        let mut rows = query.query((serde_json::to_string(&ids)?, self.now - 86400, self.now))?;
        while let Some(row) = rows.next()? {
            out.entry(row.get(0)?)
                .or_default()
                .push((row.get(1)?, row.get(2)?));
        }
        Ok(out)
    }

    fn fill_record(&self) -> Result<&Value> {
        self.buys
            .fill_record
            .get_or_try_init(|| Ok(fill_record::load(self.conn, self.now, self.cfg)?))
    }

    fn lead_info(&self) -> Result<&Value> {
        self.buys
            .lead_info
            .get_or_try_init(|| Ok(lead::load(self.conn, self.now, self.cfg, self.params)?))
    }

    fn add_fills(&self, row: &mut Value, n: &Numbers, profit: f64) -> Result<()> {
        let fills = fill_view(n, row.int("qty"), self.fill_record()?);
        let tier = n.get("liquidity_tier").and_then(Value::as_i64);
        let control = n.get("control_ep").and_then(Value::as_f64);
        if fills.is_some() {
            let info = self.lead_info()?;
            extend(row, lead_view(profit, tier, info));
            if let Some(ep) = control {
                row["order"] = lead_view(ep, tier, info)["lead"].take();
            }
        } else if let Some(ep) = control {
            row["order"] = json!(ep);
        }
        row["fills"] = fills.unwrap_or_default();
        Ok(())
    }

    pub(super) fn views(&self, cands: &[Candidate], charts: bool) -> Result<Vec<Value>> {
        let series = if charts {
            self.series(cands)?
        } else {
            BTreeMap::new()
        };
        cands
            .iter()
            .map(|c| {
                let mut view = offer_view(c, self.exempt)?;
                self.add_fills(&mut view, &c.numbers, c.ep)?;
                if charts {
                    let hours = series
                        .get(&c.item_id)
                        .map(Vec::as_slice)
                        .unwrap_or_default();
                    view["chart"] = range_chart(hours, view.int("bid"), view.int("ask"));
                }
                Ok(view)
            })
            .collect()
    }

    fn flip_views(&self) -> Result<Vec<Value>> {
        let flips = self.volume_flips()?;
        if flips.is_empty() {
            return Ok(Vec::new());
        }
        let numbers: BTreeMap<_, _> = self
            .candidates()?
            .iter()
            .map(|c| (c.item_id, &c.numbers))
            .collect();
        flips
            .iter()
            .map(|f| {
                let mut view = flip_view(f, self.exempt)?;
                let mut n = numbers[&f.int("item_id")].clone();
                let qty = view.int("qty");
                let estimate = max_order::BETA * n["E_buy"].as_f64().expect("expected buys");
                n.insert("buy_time_h".into(), view["buy_h"].clone());
                n.insert("sell_time_h".into(), view["sell_h"].clone());
                n.insert(
                    "expected_bought_qty".into(),
                    if qty as f64 <= estimate {
                        json!(qty)
                    } else {
                        json!(estimate)
                    },
                );
                self.add_fills(&mut view, &n, f["ep"].as_f64().expect("volume flip profit"))?;
                Ok(view)
            })
            .collect()
    }

    pub(super) fn buy_context(&self) -> Result<Value> {
        let conversions = self.conversions()?;
        let reason = self.empty_reason()?;
        let live = reason
            .as_ref()
            .is_none_or(|r| !matches!(r.text("code"), "stale" | "no_market"));
        let plan = self.plan_rows()?;
        let picks = if reason.is_none() && plan.is_empty() {
            &self.next_up_scored()?.0
        } else {
            &plan
        };
        let mut rows = if live {
            self.views(&self.armed(picks)?, true)?
        } else {
            vec![]
        };
        // Preserve the model's portfolio and stable ties. A test bid doesn't
        // change its position relative to the control profit.
        let order = |r: &Value| r.get("order").unwrap_or(&r["lead"]).as_f64().unwrap_or(0.0);
        rows.sort_by(|a, b| order(b).total_cmp(&order(a)));
        let mut ideas = if live {
            self.views(&self.ideas()?, false)?
        } else {
            vec![]
        };
        let mut flips = if live { self.flip_views()? } else { vec![] };
        let deadlines = buy_quote_deadlines(&self.snap, rows.iter().chain(&flips).chain(&ideas))?;
        for row in rows.iter_mut().chain(&mut flips).chain(&mut ideas) {
            let key = (row.int("item_id"), row.int("bid"), row.int("ask"));
            row["exit_until"] = json!(deadlines[&key]);
        }
        let update = [
            row_tags(&mut rows),
            row_tags(&mut flips),
            row_tags(&mut ideas),
        ];
        let next = if !rows.is_empty() && plan.is_empty() {
            self.next_up()?
        } else {
            None
        };
        let portfolio = total(rows.iter().map(|r| r.int("cost") as i128).sum())?;
        let alternative = flips
            .iter()
            .chain(&ideas)
            .map(|r| r.int("cost"))
            .max()
            .unwrap_or(0);
        Ok(json!({
            "conversions": conversions, "buy_required_gp": portfolio.max(alternative),
            "ctx":self.ctx, "rows":rows, "next_up":next, "update_day":update.contains(&true),
            "ideas":ideas, "volume_flips":flips, "meta":self.screen_meta()?,
            "reason":reason, "test":self.test()?,
        }))
    }

    pub(super) fn night(&self) -> Result<&Value> {
        self.buys.night.get_or_try_init(|| {
            let p = settings::load_params("overnight");
            let (ctx, budget) = self.plan_context(&p, "overnight")?;
            let schedule = overnight::execution_schedule(self.now, p.horizon_h, p.play_start_h,
                p.play_end_h, &self.cfg.display_tz).map_err(|e| Error::Invalid(e.into()))?;
            let mut night = json!({"budget":budget, "schedule":schedule, "until":self.until()?,
                "holds":self.holds()?});
            if budget["source"] == "live" && !self.ge.yes("total_cash_known") {
                extend(&mut night, json!({"rows":[], "meta":{}, "dips":[], "spare":0, "bank_unknown":true}));
                return Ok(night);
            }
            let (cands, meta) = screener::run_screen(self.conn, self.now, self.cfg, &p, &ctx,
                "overnight", &self.ignored)?;
            let rows: Vec<_> = cands.iter().filter(|c| c.passed && c.selected).cloned().collect();
            let taken = rows.iter().map(max_order::selection_key).collect();
            let mut dips = self.dips(&p, &ctx, &taken, Some(schedule.buy_end_at))?;
            let dips_total = dips.len();
            dips.truncate(DIP_ROWS);
            let slots = meta.get("plan_slots").and_then(Value::as_i64).unwrap_or_default();
            extend(&mut night, json!({
                "ctx":ctx, "rows":rows, "order":positions(&cands, &rows), "meta":meta,
                "dips":dips, "dips_total":dips_total, "spare":(slots - rows.len() as i64).max(0),
                "bank_unknown":false,
            }));
            Ok(night)
        })
    }

    /// Last-seen offers can keep trading while logged out. A displayed dip
    /// must avoid their shared limits, even when the snapshot has expired.
    fn exposed(&self) -> Result<&BTreeSet<Key>> {
        self.buys.exposed.get_or_try_init(|| {
            let held =
                bridge_views::holdings(self.conn, self.observed(), self.now, &BTreeSet::new())?;
            let groups: BTreeMap<_, _> = reference_data::load_buy_limit_groups()
                .iter()
                .flat_map(|g| g.item_ids.iter().map(|&id| (id, g.group_id)))
                .collect();
            Ok(self
                .ge
                .list("slots")
                .iter()
                .filter(|s| s["state"] != "EMPTY")
                .chain(held.list("rows"))
                .filter_map(|s| s["item_id"].as_i64())
                .map(|id| groups.get(&id).map_or(("item", id), |&g| ("group", g)))
                .collect())
        })
    }

    pub(super) fn dips(
        &self,
        params: &Params,
        ctx: &Context,
        taken: &BTreeSet<(&str, i64)>,
        buy_end: Option<i64>,
    ) -> Result<Vec<Value>> {
        if self.stale() {
            return Ok(Vec::new());
        }
        let cash = max_order::slot_cash(params, ctx);
        let rows = screener::dip_rows(
            self.conn,
            self.now,
            self.cfg,
            params,
            ctx.bankroll,
            buy_end.is_none(),
        )?;
        let mut views = Vec::new();
        for row in rows {
            let key = dip_key(&row);
            if taken.contains(&key)
                || self.ignored.contains(&row.item_id)
                || self.exposed()?.contains(&key)
            {
                continue;
            }
            let cap = buy_end.map(|end| {
                overnight_rule::horizon_limit_qty(
                    row.buy_limit,
                    row.limit_used,
                    self.now,
                    end,
                    row.limit_reset_at,
                )
            });
            let view = dip_view(&row, cash, self.exempt.contains(&row.item_id), cap)?;
            if view.int("qty") > 0
                && overnight_signals::worth_showing(
                    view.int("qty"),
                    view.int("unit_profit"),
                    row.dip.at_ask_units,
                    ctx.bankroll,
                )
            {
                views.push(view);
            }
        }
        let rate = |v: &Value| v.int("recovered") as f64 / v.int("record") as f64;
        let depth = |v: &Value| v["depth"].as_f64().expect("dip depth");
        views.sort_by(|a, b| {
            a.yes("far_under_week")
                .cmp(&b.yes("far_under_week"))
                .then_with(|| rate(b).total_cmp(&rate(a)))
                .then_with(|| b.int("record").cmp(&a.int("record")))
                .then_with(|| depth(a).total_cmp(&depth(b)))
        });
        Ok(views)
    }

    pub(super) fn daylow(&self) -> Result<Value> {
        self.buys
            .daylow
            .get_or_try_init(|| {
                let live_full = self.budget["source"] == "live" && self.budget.int("slots") == 0;
                let mut rows = if live_full {
                    Vec::new()
                } else {
                    self.dips(self.params, &self.ctx, &BTreeSet::new(), None)?
                };
                let count = rows.len();
                rows.truncate(DAYLOW_ROWS);
                Ok(json!({"rows":rows,"total":count,"until":self.until()?,
                "floor":round(overnight_signals::PROFIT_SHARE * self.ctx.bankroll.max(0) as f64)}))
            })
            .cloned()
    }

    fn conversions(&self) -> Result<Value> {
        if !self.ge.yes("fresh") || self.stale() {
            return Ok(json!({"rows":[], "hidden":[]}));
        }
        let hidden = settings::hidden_conversions(self.conn)?;
        let cash = checklists::checklist_cash(
            self.observed(),
            &self.ctx,
            self.budget["source"] == "manual",
        )?;
        let mut rows = conversion_alerts::rows(
            self.conn,
            self.now,
            self.cfg,
            self.ctx.bankroll,
            cash,
            &hidden,
        )?;
        rows.retain(|r| {
            !r.list("buys")
                .iter()
                .any(|entry| self.ignored.contains(&entry[0].int("item_id")))
        });
        let hidden: Vec<_> = if hidden.is_empty() {
            vec![]
        } else {
            reference_data::load_conversions()
                .iter()
                .filter(|c| hidden.contains(&c.key))
                .collect()
        };
        Ok(json!({"rows":rows, "hidden":hidden}))
    }
}

/// First second at which the quotes already received no longer support each
/// displayed exit. One indexed query covers the plan, variations and ideas.
pub(super) fn buy_quote_deadlines<'a>(
    snap: &trade_log::Snapshot<'_>,
    offers: impl IntoIterator<Item = &'a Value>,
) -> Result<BTreeMap<(i64, i64, i64), i64>> {
    let offers: Vec<_> = offers.into_iter().collect();
    let ids: BTreeSet<_> = offers.iter().map(|row| row.int("item_id")).collect();
    if ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut prices: BTreeMap<i64, Vec<(i64, f64)>> = BTreeMap::new();
    if let Some(&last) = snap.recent_ts.last() {
        let since = (last - 2 * BUCKET_5M).max(snap.now - RECENT_S - BUCKET_5M);
        let usable: Vec<_> = snap.recent_ts.iter().filter(|&&ts| ts >= since).collect();
        let mut stmt = snap.conn.prepare_cached(
            "SELECT item_id,ts,avg_high FROM bucket_5m
             WHERE ts IN (SELECT value FROM json_each(?))
             AND item_id IN (SELECT value FROM json_each(?)) AND high_vol>0 AND avg_high>0",
        )?;
        let mut bars = stmt.query((
            serde_json::to_string(&usable)?,
            serde_json::to_string(&ids)?,
        ))?;
        while let Some(bar) = bars.next()? {
            let ts = bar.get::<_, i64>(1)?;
            prices
                .entry(bar.get(0)?)
                .or_default()
                .push((ts + BUCKET_5M + RECENT_S + 1, bar.get(2)?));
        }
    }
    let mut deadlines = BTreeMap::new();
    let key = |r: &Value| (r.int("item_id"), r.int("bid"), r.int("ask"));
    for row in offers {
        let (id, bid, ask) = key(row);
        let quotes = prices.get(&id).map(Vec::as_slice).unwrap_or_default();
        let joined = row.yes("quote_join");
        let minimum = if joined {
            score::JOIN_MIN_UNIT_PROFIT
        } else {
            snap.params.min_unit_profit
        };
        let mut checks = BTreeSet::from([snap.now]);
        checks.extend(quotes.iter().map(|q| q.0));
        for check in checks {
            let remaining: Vec<_> = quotes.iter().filter(|q| q.0 > check).map(|q| q.1).collect();
            let mid = (!remaining.is_empty()).then(|| median(&remaining));
            let exit = score::supported_exit(mid, remaining.len() as i64, joined);
            if exit.is_none_or(|level| {
                net_proceeds(ask.min(level), snap.exempt.contains(&id)) - bid < minimum
            }) {
                deadlines.insert((id, bid, ask), check);
                break;
            }
        }
    }
    Ok(deadlines)
}

#[cfg(test)]
mod tests;
