use super::*;

/// A snapshot of one offer with the evidence known at decision time.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlotInput {
    pub side: String,
    pub state: String,
    pub price: i64,
    pub qty: i64,
    pub filled: i64,
    pub spent: i64,
    pub placed_at: i64,
    pub last_fill_at: Option<i64>,
    pub now: i64,
    pub buckets: Vec<Bucket>,
    pub latest: Option<Latest>,
    pub stale: bool,
    pub unit_cost: Option<i64>,
    pub held_since: Option<i64>,
    pub exempt: bool,
    pub params: Params,
    #[serde(default = "zero")]
    pub collected_qty: Option<i64>,
    #[serde(default = "zero")]
    pub collected_gp: Option<i64>,
    #[serde(default)]
    pub history: Vec<Bucket>,
    #[serde(default = "yes")]
    pub placed_known: bool,
    pub quoted_ask: Option<i64>,
    pub test_until: Option<i64>,
    pub window_end: Option<i64>,
    pub item_id: Option<i64>,
    #[serde(default)]
    pub relist: bool,
}
fn zero() -> Option<i64> {
    Some(0)
}
fn yes() -> bool {
    true
}

fn finished(s: &SlotInput, buy: bool, cost: Option<i64>) -> Checked<Call> {
    let mut result = Call {
        verdict: if buy { "buy_complete" } else { "sell_complete" }.into(),
        action: Some("collect".into()),
        ..Call::default()
    };
    let (Some(q), Some(collected)) = (s.collected_qty, s.collected_gp) else {
        result
            .reasons
            .push("Collection balance unknown; check the slot before using its returns.".into());
        return Ok(result);
    };
    if !buy {
        result.collect_qty = Some((s.qty - s.filled - q).max(0));
        let limit = s.price.max(1);
        if (s.spent as i128) < limit as i128 * s.filled as i128 || (s.filled == 0 && s.spent != 0) {
            return Ok(result);
        }
        let (low, high) = sale_tax_bounds(limit, s.filled, s.spent, s.exempt)?;
        let cash = (s.spent - high - collected).max(0);
        result.collect_gp = Some(cash);
        result.collect_minimum = cash < (s.spent - low - collected).max(0);
        return Ok(result);
    }
    let refund = freed_gp(s.price, s.qty, s.spent, collected)?;
    let in_box = (s.filled - q).max(0);
    if in_box > 0 && cost.is_some() {
        let listing = held_call(
            in_box,
            cost,
            s.now,
            &s.buckets,
            s.stale,
            s.exempt,
            None,
            &s.params,
            s.quoted_ask,
        )?;
        if listing.action.as_deref() == Some("list") {
            result = Call {
                verdict: "buy_complete".into(),
                ..listing
            };
        } else {
            result.reasons = listing.reasons;
        }
    }
    result.collect_gp = Some(refund);
    result.collect_qty = Some(in_box);
    Ok(result)
}

struct Offer<'a> {
    s: &'a SlotInput,
    buy: bool,
    remaining: i64,
    fresh: Option<Trade>,
    exit: Option<Exit>,
    floor: Option<i64>,
    idle: i64,
}
impl Offer<'_> {
    fn earn(&self, at: i64) -> Option<i64> {
        if self.buy {
            Some(net_proceeds(self.exit.as_ref()?.price, self.s.exempt) - at)
        } else {
            Some(net_proceeds(at, self.s.exempt) - self.s.unit_cost?)
        }
    }
    fn issue(
        &self,
        verdict: &str,
        why: Vec<String>,
        action: Option<&str>,
        price: Option<i64>,
        qty: Option<i64>,
        note: Option<String>,
    ) -> Checked<Call> {
        Call {
            verdict: verdict.into(),
            action: action.map(str::to_owned),
            price,
            qty,
            reasons: why,
            note,
            break_even: self.floor,
            market: self.fresh.map(|t| t.price.round_ties_even() as i64),
            market_age_s: self.fresh.map(|t| self.s.now - t.at),
            exit_price: self.exit.as_ref().map(|e| e.price),
            idle_s: Some(self.idle),
            ..Call::default()
        }
        .with_earnings(self.earn(price.unwrap_or(self.s.price)))
    }
    fn selling_at(&self, verb: &str) -> String {
        let exit = self.exit.as_ref().expect("checked buy exit");
        let why = match exit.basis.as_str() {
            "planned" => "the ask this buy was planned at".to_string(),
            "print" => format!(
                "no 15-min price yet: 1 gp under the instant-buy {}",
                ago(self.s.now - exit.at.unwrap())
            ),
            _ => "the 15-min price".into(),
        };
        format!("{verb} at {} ({why})", gp(exit.price))
    }
    fn margin(&self, why: &mut Vec<String>, at: i64) {
        if self.buy {
            why.push(if let Some(earn) = self.earn(at) {
                format!(
                    "{} leaves {} gp each after tax.",
                    self.selling_at("Selling"),
                    gp(earn)
                )
            } else {
                "No instant-buys in 30 min, so the margin can't be checked.".into()
            });
        }
    }
    fn bought_listing(&self, why: &mut Vec<String>) -> Checked<()> {
        let s = self.s;
        let in_box = s.collected_qty.map_or(0, |q| (s.filled - q).max(0));
        if in_box == 0 || s.spent <= 0 {
            return Ok(());
        }
        let cost = -(-s.spent).div_euclid(s.filled);
        let bought = held_call(
            in_box,
            Some(cost),
            s.now,
            &s.buckets,
            false,
            s.exempt,
            None,
            &s.params,
            s.quoted_ask,
        )?;
        if let Some(price) = bought.price {
            why.push(format!(
                "List the {} bought so far at {}.",
                gp(in_box),
                gp(price)
            ));
        }
        Ok(())
    }
    fn cancel(&self, verdict: &str, reason: String, frees: i64) -> Checked<Call> {
        let mut why = vec![reason];
        self.bought_listing(&mut why)?;
        let mut call = self.issue(
            verdict,
            why,
            Some("cancel"),
            None,
            Some(self.remaining),
            None,
        )?;
        call.collect_gp = Some(frees);
        Ok(call)
    }
    fn night(&self, mut why: Vec<String>, margin: bool) -> Checked<Call> {
        let left = span(self.s.window_end.unwrap() - self.s.now);
        why.push(format!("An overnight pick, bid low on purpose: keep it at {} while its buy window runs ({left} more), then cancel what is left.",gp(self.s.price)));
        if margin {
            self.margin(&mut why, self.s.price);
        }
        self.issue(
            "hold",
            why,
            None,
            None,
            Some(self.remaining),
            Some(format!("overnight pick, buy window {left} more")),
        )
    }
    fn clock(&self) -> Checked<Option<Call>> {
        let s = self.s;
        let (Some(floor), Some(step)) = (self.floor, hold_step(&s.params, s.held_since, s.now))
        else {
            return Ok(None);
        };
        let Some(market) = market_ask(&s.buckets, s.now) else {
            return Ok(None);
        };
        let clock = off_round_ask(market, s.exempt);
        let to = clock.max(if step == "market" { floor } else { 0 });
        if to >= s.price {
            return Ok(None);
        }
        let mut why = vec![clock_why(step, s.held_since.unwrap(), s.now, &s.params)];
        if to < floor {
            let loss = product(
                s.unit_cost.unwrap() - net_proceeds(to, s.exempt),
                self.remaining,
            )?;
            why.push(format!(
                "{} is under your break-even of {}: the {} left lose {} gp.",
                gp(to),
                gp(floor),
                gp(self.remaining),
                gp(loss)
            ));
            return self
                .issue(
                    "cut",
                    why,
                    Some("reprice"),
                    Some(to),
                    Some(self.remaining),
                    Some(format!("held over {} h", general(s.params.hold_dump_h))),
                )
                .map(Some);
        }
        if to == floor && to > clock {
            why.push(format!(
                "The 15-min price is {}, under your break-even: lower only to {}.",
                gp(clock),
                gp(floor)
            ));
        }
        self.issue(
            "behind",
            why,
            Some("reprice"),
            Some(to),
            Some(self.remaining),
            None,
        )
        .map(Some)
    }
    fn no_margin(&self, mut why: Vec<String>, target: i64, keep: i64, need: i64) -> Checked<Call> {
        let p = &self.s.params;
        let n = self.remaining;
        why.push(format!("At {}, {} keeps {} gp each after tax; Buy now needs {} ({}% of the bid, at least {} gp): cancel rather than chase.",gp(target),self.selling_at("selling"),gp(keep),gp(need),general(p.min_margin_fraction*100.0),gp(p.min_unit_profit)));
        why.push(if keep < 0 {
            format!(
                "The {} left would lose {} gp.",
                gp(n),
                gp(product(-keep, n)?)
            )
        } else {
            format!(
                "The {} left would keep {} gp, {} under that floor.",
                gp(n),
                gp(product(keep, n)?),
                gp(product(need - keep, n)?)
            )
        });
        if let Some(profit) = self.earn(self.s.price)
            && profit >= p.min_unit_profit
        {
            why.push(format!(
                "Left at {} it keeps {} each if it ever fills.",
                gp(self.s.price),
                gp(profit)
            ));
        }
        self.bought_listing(&mut why)?;
        self.issue(
            "no_margin",
            why,
            Some("cancel"),
            Some(target),
            Some(n),
            Some(format!("Buy now's floor {}", gp(need))),
        )
    }
    fn since(&self) -> i64 {
        let s = self.s;
        let latest = last_reach(s.price, s.placed_at, s.now, &s.buckets, s.latest).max(last_reach(
            s.price,
            s.placed_at,
            s.now,
            &s.history,
            None,
        ));
        s.placed_at
            .max(s.last_fill_at.unwrap_or(s.placed_at))
            .max(latest.unwrap_or(s.placed_at))
    }
    fn bank(&self, mut why: Vec<String>) -> Checked<Call> {
        let s = self.s;
        let elapsed = s.now - self.since();
        let patience = if s.relist {
            RELIST_WINDOW_S
        } else {
            SELL_PATIENCE_S
        };
        let wait = patience - elapsed;
        let price = gp(s.price);
        if wait > 0 {
            let verb = if s.relist { "Relisted" } else { "Placed" };
            why.push(format!("{verb}, last filled or last traded at {price} {}. Hold {} without a trade, then take what is left off the GE: {} to go.",ago(elapsed),span(patience),span(wait)));
            let note = format!("off the GE in {} if it hasn't traded", span(wait));
            return self.issue("hold", why, None, None, Some(self.remaining), Some(note));
        }
        why.push(format!("No buyer paid {price} in {}: cancel it, keep the {} left in your inventory and use the slot for the next pick. They list at {price} again once buyers pay it.",span(elapsed),gp(self.remaining)));
        self.issue(
            "bank",
            why,
            Some("cancel"),
            None,
            Some(self.remaining),
            Some(format!("relist at {price} when buyers pay it")),
        )
    }
    fn behind(&self, fresh: Trade, who: &str) -> Checked<Call> {
        let s = self.s;
        let p = &s.params;
        let remaining = self.remaining;
        let better = past(fresh.price, self.buy);
        let target = if self.buy {
            better
        } else {
            off_round_ask(better, s.exempt)
        };
        let end = if target == better {
            ".".to_string()
        } else {
            format!(", and {} nets the same.", gp(target))
        };
        let mut why = vec![format!(
            "No trade reached your {} in 15 min. {who} {} {}; {} is 1 gp past that{end}",
            gp(s.price),
            gp(fresh.price.round_ties_even() as i64),
            ago(s.now - fresh.at),
            gp(better)
        )];
        if self.buy {
            if s.window_end.is_some() {
                return self.night(why, true);
            }
            if let Some(until) = s.test_until
                && s.now < until
                && self.earn(s.price).is_none_or(|u| u >= p.min_unit_profit)
            {
                let left = span(until - s.now);
                why.push(format!("This bid is in the bid placement test: keep it at {} for {left} more so the test sees how it fills; then the usual call applies.",gp(s.price)));
                self.margin(&mut why, s.price);
                return self.issue(
                    "hold",
                    why,
                    None,
                    None,
                    Some(remaining),
                    Some(format!("the placement test has {left} left")),
                );
            }
            if self.earn(target).is_none() {
                // nothing to sell at: a call that can't be judged must not ask for more money
                why.push(format!("No instant-buys in 30 min, so a raise can't be judged: keep the bid at {} until buyers show.",gp(s.price)));
                return self.issue(
                    "hold",
                    why,
                    None,
                    None,
                    Some(remaining),
                    Some("no buyer in 30 min".into()),
                );
            }
            let need = floor_gp(target, p);
            if let Some(keep) = self.earn(target)
                && keep < need
            {
                return self.no_margin(why, target, keep, need);
            }
        }
        let check = self.floor.filter(|&floor| target < floor).map(|_| {
            cut_check(
                s.unit_cost.unwrap(),
                target,
                s.exempt,
                s.held_since,
                s.now,
                p,
            )
        });
        if let Some(c) = check
            && c.cut()
        {
            why.push(format!(
                "{} is under your break-even of {}: selling the {} left there loses {} gp.",
                gp(target),
                gp(self.floor.unwrap()),
                gp(remaining),
                gp(product(c.loss, remaining)?)
            ));
            why.push(cut_why(c, p));
            return self.issue(
                "cut",
                why,
                Some("reprice"),
                Some(target),
                Some(remaining),
                Some(cut_note(c)),
            );
        }
        if !self.buy && s.placed_known && p.bank_relist && s.unit_cost.is_some() {
            return self.bank(why);
        }
        if !self.buy && s.placed_known && (check.is_none() || s.price > self.floor.unwrap()) {
            let elapsed = s.now - self.since();
            let wait = SELL_PATIENCE_S - elapsed;
            if wait > 0 {
                why.push(format!("Placed, last filled or last traded at {} {}. Hold {} without a trade before lowering: {} to go.",gp(s.price),ago(elapsed),span(SELL_PATIENCE_S),span(wait)));
                why.push(COMEBACK_WHY.into());
                if let Some(c) = check {
                    why.push(cut_why(c, p));
                }
                return self.issue(
                    "hold",
                    why,
                    None,
                    None,
                    Some(remaining),
                    Some(format!(
                        "{COMEBACK}; lower in {} if it hasn't traded",
                        span(wait)
                    )),
                );
            }
        }
        if let Some(c) = check {
            let floor = self.floor.unwrap();
            let lower = floor < s.price;
            let action = if lower {
                format!("lower only to {}.", gp(floor))
            } else {
                format!("keep {}.", gp(s.price))
            };
            why.push(format!(
                "{} is under your break-even of {}, so {action}",
                gp(target),
                gp(floor)
            ));
            why.push(COMEBACK_WHY.into());
            why.push(cut_why(c, p));
            return self.issue(
                "hold",
                why,
                lower.then_some("reprice"),
                lower.then_some(floor),
                Some(remaining),
                Some(COMEBACK.into()),
            );
        }
        if !self.buy && s.unit_cost.is_none() {
            why.push("Cost unknown, so no profit is claimed.".into());
        }
        self.margin(&mut why, target);
        self.issue(
            "behind",
            why,
            Some("reprice"),
            Some(target),
            Some(remaining),
            None,
        )
    }
}

/// Evaluate in the observed precedence order. A finished slot only needs a
/// collection calculation. A timed-out overnight buy can be cancelled even
/// when prices are stale, before any market-dependent decision is reached.
pub fn slot_call(s: &SlotInput) -> Checked<Call> {
    let buy = match s.side.as_str() {
        "buy" => true,
        "sell" => false,
        _ => return Err("side must be 'buy' or 'sell'"),
    };
    let bond = buy && s.item_id == Some(TRADEABLE_BOND);
    let bond_why =
        "GE-bought bonds arrive untradeable. Conversion costs 10% of the GE guide price.";
    if is_finished(&s.state, s.qty, s.filled) {
        let mut call = finished(s, buy, s.unit_cost.filter(|_| !bond))?;
        if bond {
            call.reasons.push(bond_why.into());
        }
        return Ok(call);
    }
    if bond {
        return Ok(Call::with_reason("personal_buy", bond_why));
    }
    if s.price <= 0 {
        return Ok(Call::with_reason(
            "no_price",
            "GE Bridge reported no price for this offer.",
        ));
    }
    let night = if buy && s.window_end.is_some() {
        Some(open_bid_call(
            s.price,
            s.qty,
            s.spent,
            s.window_end,
            s.now,
            s.filled,
            s.collected_gp,
        )?)
    } else {
        None
    };
    if s.stale && night.as_ref().is_none_or(|n| n.action != "cancel") {
        return Ok(Call::with_reason(
            "stale",
            "Market prices are stale, so this offer isn't judged.",
        ));
    }
    let same = trades(&s.buckets, s.latest, &s.side, s.now);
    let fresh = same.last().copied();
    let offer = Offer {
        s,
        buy,
        remaining: s.qty - s.filled,
        fresh,
        exit: if buy {
            buy_exit(&s.buckets, s.latest, s.quoted_ask, s.now)
        } else {
            None
        },
        floor: s
            .unit_cost
            .filter(|_| !buy)
            .map(|cost| be(cost, s.exempt))
            .transpose()?,
        idle: s.now - s.last_fill_at.unwrap_or(s.placed_at),
    };
    let minimum = if s.collected_gp.is_none() {
        "at least "
    } else {
        ""
    };
    if let Some(n) = &night
        && n.action == "cancel"
    {
        let reason = format!(
            "This overnight pick's buy window ended {}: cancel what is left; that returns {minimum}{} gp for today's picks.",
            ago(s.now - s.window_end.unwrap()),
            gp(n.frees)
        );
        return offer.cancel("window_over", reason, n.frees);
    }
    if buy
        && let Some(end) = life_ends_at(
            s.placed_at,
            &s.params,
            s.placed_known,
            s.test_until,
            s.window_end,
        )
        && s.now >= end
        && s.last_fill_at.is_none_or(|t| s.now - t > FILLING_S)
    {
        let frees = cancel_cash(s.price, s.qty, s.filled, s.spent, s.collected_gp)?;
        let life = (s.params.bid_life_min * 60.0).round_ties_even() as i64;
        let reason = format!(
            "Placed {} and {} of {} filled; the bid was planned to rest {}: cancel what is left and use the slot for the next pick. That returns {minimum}{} gp.",
            ago(s.now - s.placed_at),
            gp(s.filled),
            gp(s.qty),
            span(life),
            gp(frees)
        );
        return offer.cancel("life_over", reason, frees);
    }
    if let Some(t) = s.last_fill_at
        && (0..=FILLING_S).contains(&(s.now - t))
    {
        let mut why = vec![format!(
            "Last fill {}; {} of {} filled.",
            ago(s.now - t),
            gp(s.filled),
            gp(s.qty)
        )];
        offer.margin(&mut why, s.price);
        return offer.issue("filling", why, None, None, None, None);
    }
    let who = if buy {
        "Sellers filled bids at"
    } else {
        "Buyers paid"
    };
    if let Some(level) = same
        .iter()
        .rev()
        .find(|t| s.now - t.at <= RECENT_S && reaches(t.price, s.price, buy))
    {
        let kind = if buy { "bid" } else { "ask" };
        let mut why = vec![format!(
            "{who} {} {}: your {kind} of {} is at or past that, so you're in the queue.",
            gp(level.price.round_ties_even() as i64),
            ago(s.now - level.at),
            gp(s.price)
        )];
        if let Some(t) = fresh
            && !reaches(t.price, s.price, buy)
        {
            why.push(format!("The newest trade, {} {}, is past your price: if the market stays there, you'll be behind.",gp(t.price.round_ties_even() as i64),ago(s.now-t.at)));
        }
        offer.margin(&mut why, s.price);
        return offer.issue("at_market", why, None, None, None, None);
    }
    if let Some(call) = offer.clock()? {
        return Ok(call);
    }
    if let Some(t) = fresh
        && !reaches(t.price, s.price, buy)
    {
        return offer.behind(t, who);
    }
    let quiet = format!(
        "No {} for this item in {} min.",
        if buy { "instant-sells" } else { "instant-buys" },
        if same.is_empty() { 30 } else { 15 }
    );
    if night.is_some() {
        return offer.night(vec![quiet], false);
    }
    if offer.idle >= if buy { DEAD_BUY_S } else { DEAD_SELL_S } {
        return offer.issue(
            "dead",
            vec![format!("No fill in {} min. {quiet}", minutes(offer.idle))],
            Some("cancel"),
            None,
            None,
            None,
        );
    }
    offer.issue("no_trades", vec![quiet], None, None, None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bid_with_no_price_to_sell_at_is_not_raised() {
        // Sellers trade over the bid and nobody has bought for half an hour.
        let now = 1_794_906_000;
        let input: SlotInput = serde_json::from_value(serde_json::json!({
            "item_id": 4151, "side": "buy", "state": "BUYING", "price": 1000, "qty": 100,
            "filled": 0, "spent": 0, "collected_qty": null, "collected_gp": null,
            "placed_at": now - 120, "last_fill_at": null, "now": now,
            "buckets": [{"ts": now - 300, "avg_high": null, "high_vol": 0.0,
                "avg_low": 1010.0, "low_vol": 50.0}],
            "latest": null, "stale": false, "unit_cost": null, "held_since": null,
            "exempt": false, "params": Params::default(), "history": [], "placed_known": true,
            "quoted_ask": null, "test_until": null, "window_end": null, "relist": false,
        }))
        .unwrap();
        let call = slot_call(&input).unwrap();
        assert_eq!((call.verdict.as_str(), call.action), ("hold", None));
        assert!(call.reasons.iter().any(|r| r.contains("can't be judged")));
    }
}
