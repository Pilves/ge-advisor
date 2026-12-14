//! Offline replay for scripts/rust_score_parity.py (archive/python-app tag).
//! Input is one JSON batch per line. Read and write costs are deliberately outside the two engine timings.

use ge_core::model::{Context, ItemData, Params};
use ge_core::{max_order, overnight_rule, score};
use serde::Deserialize;
use serde::ser::{SerializeStruct, Serializer};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Session,
    Overnight,
}

#[derive(Deserialize)]
struct Batch {
    mode: Mode,
    params: Params,
    ctx: Context,
    free_slots: Option<i64>,
    items: Vec<ItemData>,
    #[serde(default)]
    item_params: BTreeMap<i64, Params>,
}

#[expect(
    clippy::disallowed_methods,
    reason = "Only this benchmark executable times the engine. All decision clocks are frozen inputs."
)]
fn replay(batch: &Batch, out: &mut impl Write) -> serde_json::Result<()> {
    let (params, ctx) = (&batch.params, &batch.ctx);
    let mode = match batch.mode {
        Mode::Session => "session",
        Mode::Overnight => "overnight",
    };
    let prefilter: Option<Vec<bool>> = matches!(batch.mode, Mode::Session).then(|| {
        batch
            .items
            .iter()
            .map(|item| score::prefilter(item, params, Some(ctx.now)))
            .collect()
    });
    let start = Instant::now();
    let evaluated: Vec<_> = batch
        .items
        .iter()
        .map(|item| {
            let p = batch.item_params.get(&item.item_id).unwrap_or(params);
            match batch.mode {
                Mode::Session => score::evaluate(item, p, ctx),
                Mode::Overnight => overnight_rule::evaluate(item, p, ctx, None),
            }
        })
        .collect();
    let evaluate_ns = start.elapsed().as_nanos();
    // Stream the intermediate results for comparison before passing ownership
    // to the planner, so neither the screen nor this example clones the batch.
    let mut serializer = serde_json::Serializer::new(out);
    let mut result = serializer.serialize_struct("ResultSet", 7)?;
    result.serialize_field("prefilter", &prefilter)?;
    result.serialize_field("evaluated", &evaluated)?;
    let start = Instant::now();
    let (ranked, meta) = score::rank_plan_owned(evaluated, params, ctx, batch.free_slots, mode);
    let rank_ns = start.elapsed().as_nanos();
    let volume_flips = match batch.mode {
        Mode::Session => max_order::volume_flips(&ranked, params, ctx, max_order::VOLUME_FLIP_ROWS),
        Mode::Overnight => Vec::new(),
    };
    result.serialize_field("ranked", &ranked)?;
    result.serialize_field("meta", &meta)?;
    result.serialize_field("volume_flips", &volume_flips)?;
    result.serialize_field("evaluate_ns", &evaluate_ns)?;
    result.serialize_field("rank_ns", &rank_ns)?;
    result.end()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let batch: Batch = serde_json::from_str(&line?)?;
        replay(&batch, &mut out)?;
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}
