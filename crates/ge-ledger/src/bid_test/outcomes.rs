//! Aggregate at the offer level and use the same bootstrap draws for
//! differences against +1 gp. For the paired view bootstrap over items.
use std::collections::BTreeMap;

use ge_core::{
    features::BUCKET_5M,
    model::Bucket,
    placement::ARMS,
    positions::{RECENT_S, market_ask},
    pynum::fsum,
    tax::net_proceeds,
};
use serde_json::{Value, json};

use super::{
    BOOTSTRAP, Buy, FIRST_S, MARKOUT_S, METRICS, PROFIT_HORIZON_S, SHARE_S, TIERS,
    bootstrap::Random, tier,
};
use crate::{Error, Result, fill_record::kaplan_meier, profit::ratio};

#[derive(Default, Clone, Copy)]
struct Amount {
    gp: i128,
    units: i128,
    paid: i128,
}
impl Amount {
    fn add(&mut self, other: Self) {
        self.gp += other.gp;
        self.units += other.units;
        self.paid += other.paid;
    }
    fn per_unit(self) -> Option<f64> {
        (self.units != 0).then(|| ratio(self.gp, self.units))
    }
    fn bp(self) -> Option<f64> {
        (self.paid != 0).then(|| ratio(self.gp, self.paid) * 1e4)
    }
}

struct Row {
    item_id: i64,
    first: (i64, bool),
    shares: [Option<f64>; 2],
    age: i64,
    realised: Option<i64>,
    improve: Amount,
    marks: [Amount; 2],
    sold: (i64, i64),
}

fn row(b: &Buy, buckets: &[Bucket], now: i64, through: i64) -> Row {
    let first = b
        .fills
        .first()
        .map_or((b.stop - b.placed, false), |f| (f.0 - b.placed, true));
    let age = through - b.placed;
    let shares = SHARE_S.map(|h| {
        (age >= h).then(|| {
            ratio(
                b.fills
                    .iter()
                    .filter(|f| f.0 <= b.placed + h)
                    .map(|f| i128::from(f.1))
                    .sum(),
                b.total.into(),
            )
        })
    });
    let marks = MARKOUT_S.map(|h| {
        let mut mark = Amount::default();
        for &(ts, qty, gp) in &b.fills {
            let at = ts + h;
            let Some(gp) = gp.filter(|_| at <= now) else {
                continue;
            };
            let lo = buckets.partition_point(|x| x.ts < at - RECENT_S - BUCKET_5M);
            let hi = buckets.partition_point(|x| x.ts <= at - BUCKET_5M);
            let Some(ask) = market_ask(&buckets[lo..hi], at) else {
                continue;
            };
            mark.gp += i128::from(net_proceeds(ask, b.exempt)) * i128::from(qty) - i128::from(gp);
            mark.units += i128::from(qty);
            mark.paid += i128::from(gp);
        }
        mark
    });
    let (units, paid) = (i128::from(b.priced.0), i128::from(b.priced.1));
    Row {
        item_id: b.item_id,
        first,
        shares,
        age,
        realised: b.realised_6h,
        improve: Amount {
            gp: i128::from(b.control()) * units - paid,
            units,
            paid,
        },
        marks,
        sold: b.sold,
    }
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| fsum(values.iter().copied()) / values.len() as f64)
}

type Stats = [Option<f64>; METRICS.len()];
fn stats(rows: &[&Row]) -> Stats {
    let first =
        FIRST_S.map(|t| (!rows.is_empty()).then(|| kaplan_meier(rows.iter().map(|r| r.first), t)));
    let shares = [0, 1].map(|i| mean(&rows.iter().filter_map(|r| r.shares[i]).collect::<Vec<_>>()));
    let mut improve = Amount::default();
    let mut marks = [Amount::default(); 2];
    let mut sold = Amount::default();
    let mut mature = Vec::new();
    let mut known = true;
    for r in rows {
        improve.add(r.improve);
        marks[0].add(r.marks[0]);
        marks[1].add(r.marks[1]);
        sold.units += i128::from(r.sold.0);
        sold.gp += i128::from(r.sold.1);
        if r.age >= PROFIT_HORIZON_S {
            if let Some(gp) = r.realised {
                mature.push(gp as f64);
            } else {
                known = false;
            }
        }
    }
    let profit = if known { mean(&mature) } else { None };
    [
        first[0],
        first[1],
        shares[0],
        shares[1],
        improve.per_unit(),
        improve.bp(),
        marks[0].per_unit(),
        marks[0].bp(),
        marks[1].per_unit(),
        marks[1].bp(),
        profit,
        sold.per_unit(),
    ]
}

fn interval(values: impl IntoIterator<Item = f64>) -> Option<[f64; 2]> {
    let mut vals: Vec<_> = values.into_iter().collect();
    if vals.len() < 20 {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let last = (vals.len() - 1) as f64;
    Some([
        vals[(0.025 * last) as usize],
        vals[(0.975 * last).ceil() as usize],
    ])
}

fn per_item(rows: &[Row]) -> BTreeMap<i64, [Option<f64>; 2]> {
    let mut groups = BTreeMap::<i64, (i128, i128, Amount)>::new();
    for r in rows {
        let (seen, known, mark) = groups.entry(r.item_id).or_default();
        if r.first.1 || r.first.0 >= FIRST_S[1] {
            *known += 1;
            *seen += i128::from(r.first.1 && r.first.0 <= FIRST_S[1]);
        }
        mark.add(r.marks[1]);
    }
    groups
        .into_iter()
        .map(|(id, (seen, known, mark))| (id, [(known > 0).then(|| ratio(seen, known)), mark.bp()]))
        .collect()
}

fn paired(rows: &[Vec<Row>; 3], rng: &mut Random) -> Value {
    let control = per_item(&rows[0]);
    let mut out = json!({});
    for a in 1..ARMS.len() {
        let mine = per_item(&rows[a]);
        let both: Vec<_> = mine
            .iter()
            .filter_map(|(id, point)| Some((point, control.get(id)?)))
            .collect();
        let diffs = [0, 1].map(|k: usize| {
            let d: Vec<_> = both
                .iter()
                .filter_map(|(x, y)| Some(x[k]? - y[k]?))
                .collect();
            let ci = if d.is_empty() {
                None
            } else {
                interval((0..BOOTSTRAP).map(|_| fsum(rng.choices(&d).copied()) / d.len() as f64))
            };
            json!({"n":d.len(),"mean":mean(&d),"ci":ci})
        });
        out[ARMS[a]] = json!({"items":both.len(),"fill_15":diffs[0],"mark_60_bp":diffs[1]});
    }
    out
}

pub fn outcomes(
    buys: &[Buy],
    buckets: &BTreeMap<i64, Vec<Bucket>>,
    now: i64,
    seed: u32,
    through: Option<i64>,
) -> Result<Value> {
    let mut rng = Random::new(seed);
    let mut rows: [[Vec<Row>; 3]; 2] = Default::default();
    let mut filled = [[(0usize, 0usize); 3]; 2];
    let covered = now.min(through.unwrap_or(now));
    for b in buys {
        let t = usize::from(tier(b.reference) == TIERS[1]);
        let a = ARMS
            .iter()
            .position(|&arm| arm == b.arm)
            .ok_or(Error::Corrupt("unknown bid arm"))?;
        let series = buckets.get(&b.item_id).map_or(&[][..], Vec::as_slice);
        rows[t][a].push(row(b, series, now, covered));
        filled[t][a].0 += usize::from(b.priced.0 > 0);
        filled[t][a].1 += b.fills.len();
    }
    let mut out = json!({});
    for (t, &tier) in TIERS.iter().enumerate() {
        let boots: [Vec<Stats>; 3] = std::array::from_fn(|a| {
            let group = &rows[t][a];
            if group.is_empty() {
                return vec![];
            }
            (0..BOOTSTRAP)
                .map(|_| stats(&rng.choices(group).collect::<Vec<_>>()))
                .collect()
        });
        let points = rows[t]
            .each_ref()
            .map(|r| stats(&r.iter().collect::<Vec<_>>()));
        let mut arms = json!({});
        for (a, &arm) in ARMS.iter().enumerate() {
            let mut metrics = json!({});
            for (i, &(key, _, _)) in METRICS.iter().enumerate() {
                let value = points[a][i];
                let diff = if a != 0
                    && let (Some(x), Some(y)) = (value, points[0][i])
                {
                    let ci = interval(
                        boots[a]
                            .iter()
                            .zip(&boots[0])
                            .filter_map(|(x, y)| Some(x[i]? - y[i]?)),
                    );
                    json!({"value":x-y,"ci":ci})
                } else {
                    Value::Null
                };
                let ci = value.and_then(|_| interval(boots[a].iter().filter_map(|r| r[i])));
                metrics[key] = json!({"value":value,"ci":ci,"diff":diff});
            }
            let mature = rows[t][a].iter().filter(|r| r.age >= PROFIT_HORIZON_S);
            arms[arm] = json!({"n":rows[t][a].len(),"filled":filled[t][a].0,"fills":filled[t][a].1,
                "metrics":metrics,"profit_mature":mature.clone().count(),
                "profit_priced":mature.filter(|r|r.realised.is_some()).count()});
        }
        out[tier] = json!({"arms":arms,"paired":paired(&rows[t],&mut rng)});
    }
    Ok(out)
}
