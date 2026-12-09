"""Replay the frozen one-slot account studies on 89 half-hour decisions.

Run python -m ml.half_hour_funded --mode narrow, wide or warm --inputs R35
--closing-release RELEASE --output SCRATCH. R35 contains the original pick-study,
ta-study, catalogues and certified slot-halfhour-study. RELEASE contains the
November 19 22:58Z full.db and source.json. Each mode produces paths.json and
results.json. Use --opening-cash 12500000 or 100000000 for the larger shortlist
trials. Warm mode also requires the authenticated warm-fit-transfer in R35.
"""

import argparse
import gzip
import hashlib
import json
import pickle
import tempfile
from collections import Counter
from pathlib import Path

from ml import feasible_menu_forward as sale
from ml import native_candidates as native
from ml import native_forward_run as custody
from ml import native_menu_learning as learning
from ml import native_pick_replay as replay
from ml import slot_targets
from ml import state_screen_forward as state
from ml.replay_session_engine import run as replay_engine
from ml.selloff_trial import digest

REPORTS = Path(__file__).resolve().parents[1] / "research/r35"
FIRST = state.FIT_DAY - replay.DAY
ISSUES = range(FIRST, state.FIT_DAY + 20 * replay.HOUR + 1, 1800)
END = ISSUES[-1] + 2 * replay.HOUR
ARMS = {
    "narrow": state.ARMS,
    "wide": ("learned_wide", "frequency_wide"),
    "warm": ("learned_warm",),
    "size_matched": ("learned_size_matched",),
}
FROZEN_MODES = {"warm", "size_matched"}
WARM_SHA = "3183f9f2d500c3e7f02249500c877223a26dd472d1e88ea720c1859f71955191"
WARM_CHOICES = "5c3afc01ca7ca26fe87167a630e3180f1c331e7bcf8576fd20e64d2a3941c56a"


def load_warm(inputs, original):
    transfer = inputs / "warm-fit-transfer"
    model_file = transfer / "warm.pkl"
    custody.check_file(model_file, WARM_SHA)
    with model_file.open("rb") as f:
        models = pickle.load(f)
    audits = custody.read_json(transfer / "manifest.json")["fit_audits"]
    published = custody.read_json(REPORTS / "warm-start-results.json")["training"]["daily_fits"]
    if audits != published or any(
        v["latest_label_receipt"] >= v["cutoff"] for v in audits.values()
    ):
        raise ValueError("Frozen warm fits or embargo changed")
    ranks = []
    for ts in ISSUES[::2]:
        offer = learning.select(models[ts - ts % replay.DAY], original[ts][:5])[0]
        ranks.append((ts, offer["item_id"], offer["rank"]))
    encoded = json.dumps(ranks, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != WARM_CHOICES:
        raise ValueError("Independent original warm choices changed")
    return models, {int(k): v for k, v in audits.items()}


def size_matched_fits(inputs):
    dataset = inputs / "size-matched-training"
    fit = custody.read_json(dataset / "input-result.json")
    check = custody.read_json(dataset / "verified-labels.json")
    protocol = REPORTS / "size-matched-training-protocol.md"
    custody.check_file(protocol, fit["protocol_sha256"])
    if (
        fit["capital"] != 12_500_000
        or not fit["fidelity"]["passed"]
        or fit["fit_sha256"] != check["fit_sha256"]
        or fit["labels_sha256"] != check["label_sha256"]
        or fit["audit"]["proxy_tickets"] != check["checked_proxy_labels"]
        or check["source_archive_sha256"]
        != "19bb9f53631eaeb049ef7f55244e594901a10878cfd0f27420a90d8e6ba2c6f5"
    ):
        raise ValueError("Size-matched fit lacks verified source, representation, or labels")
    custody.check_file(dataset / "fit.pkl", check["fit_sha256"])
    audits = {int(d): a for d, a in fit["audit"]["daily_fits"].items()}
    if set(audits) != {FIRST, state.FIT_DAY} or any(
        not a["enabled"] or a["latest_label_receipt"] >= a["cutoff"] or a["cutoff"] != d - 7200
        for d, a in audits.items()
    ):
        raise ValueError("Size-matched training dates or embargo changed")
    with (dataset / "fit.pkl").open("rb") as f:
        models = pickle.load(f)
    if set(models) != set(audits):
        raise ValueError("A size-matched model is missing")
    return models, audits, check["fit_sha256"]


def terms(row):
    return {k: row[k] for k in native.TERMS}


def identities(menu):
    return [[*(row[k] for k in native.TERMS), *learning.design(row)] for row in menu]


def menu_hash(menu):
    encoded = json.dumps(identities(menu), allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def selections(mode, accounts, neutral, ctx, params, scratch, model, rates, receipts):
    """Commit each free account's complete ticket before evaluating any of these orders."""
    cache, chosen = {}, {}
    width = None if mode == "wide" else 5
    for key, account in accounts.items():
        _, arm = key
        account.release(ctx.now, receipts)
        decision = {
            "ts": ctx.now,
            "cash_gp": account.cash,
            "stock_cost_gp": sum(h["cost_gp"] for h in account.stock.values()),
        }
        account.decisions.append(decision)
        if account.pending is not None:
            decision["action"] = "busy"
            continue
        menu = account.menu(ctx, params, neutral[:width], scratch, cache, top_k=width)
        if not menu:
            decision["action"] = "abstain"
            continue
        if mode != "wide":
            offer = state.choose(arm, menu, model, rates)
            decision["menu"] = [terms(r) for r in menu]
            if mode in FROZEN_MODES:
                decision["design"] = [learning.design(r) for r in menu]
        else:
            offer = (
                learning.select(model, menu)[1]
                if arm == "learned_wide"
                else state.choose("frequency", menu, None, rates)
            )
            decision.update(
                menu_n=len(menu),
                native_first=terms(menu[0]),
                menu_sha=menu_hash(menu),
                menu_first_five=[terms(r) for r in menu[:5]],
            )
        chosen[key] = offer
        decision.update(action="accepted", choice=terms(offer), chosen_rank=offer["rank"])
    return chosen


def settle(market, ts, accounts, chosen, receipts, cutoff):
    if not chosen:
        return
    tape = replay.ExecutionTape(market, {ts: list(chosen.values())})
    for key, offer in chosen.items():
        touch, _ = key
        results, status = tape.outcomes(ts, [offer], (30, 2, touch), receipts, cutoff)
        if status != "scored" or len(results) != 1 or results[0]["label_available_at"] is None:
            raise ValueError(f"Incomplete settlement at {ts} for {key}")
        accounts[key].accept(offer, results[0])


def score_path(path, closing, receipts):
    account = path["account"]
    tickets = slot_targets.released_tickets(account)
    scores = slot_targets.calendar_summary(tickets, FIRST, END)
    scores["elapsed_windows"] = slot_targets.elapsed_windows(tickets, FIRST, END)
    winddown = sale.liquidation(account, closing, receipts, terminal=END)
    scores.update(
        limited_sale=winddown,
        cash_after_sale=account["ending_cash_gp"] + winddown["net_proceeds_gp"],
        units_after_sale=sum(winddown["unpriced_units_by_item"].values()),
        late_settlement_decisions=len(path["release_receipt_lag"]),
        actions=path["status"],
        native_deviations_by_date=dict(
            Counter(
                replay.utc_date(d["ts"]) for d in path["decisions"] if d.get("chosen_rank", 0) > 1
            )
        ),
        missed_bids=account["missed"],
    )
    return scores


def narrow_checks(arms, hourly=None):
    controls = {}
    if hourly is not None:
        controls["old_hourly_ml"] = (
            hourly["gain_at_cost_gp"],
            hourly["gp_per_occupied_hour_at_cost"],
            hourly["limited_sale"]["after_cash_gp"],
        )
    controls.update(
        {
            a: (s["gain_at_cost_gp"], s["gp_per_occupied_hour"], s["cash_after_sale"])
            for a, s in arms.items()
            if a != "learned_five"
        }
    )
    candidate = arms["learned_five"]
    return {
        arm: {
            "higher_total_and_calendar": candidate["gain_at_cost_gp"] > gain,
            "higher_occupied_rate": candidate["gp_per_occupied_hour"] > rate,
            "higher_sale_cash": candidate["cash_after_sale"] > cash,
        }
        for arm, (gain, rate, cash) in controls.items()
    }


def save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete_on_close=False) as part:
        json.dump(data, part, indent=2, sort_keys=True, allow_nan=False)
        part.write("\n")
        part.close()
        Path(part.name).replace(path)


def run(mode, inputs, closing_release, output, opening_cash=state.CAPITAL):
    if mode == "size_matched" and opening_cash != 12_500_000:
        raise ValueError("The size-matched comparison uses 12.5M per slot")
    if mode == "wide" and opening_cash != state.CAPITAL:
        raise ValueError("Larger bankrolls were registered for the five-item shortlist only")
    output.mkdir(parents=True, exist_ok=True)
    hist = inputs / "pick-study"
    manifest, original = learning.all_menus(
        hist / "native-candidates.csv", hist / "native-clocks.json"
    )
    if manifest["manifest_sha256"] != custody.BASELINE_SHA256:
        raise ValueError("Original clock manifest changed")
    market = inputs / Path(manifest["market"]).relative_to("..")
    custody.check_file(market, learning.MARKET_SHA)
    catalogues = []
    for name in manifest["catalogues"]:
        source = inputs / Path(name).relative_to("..")
        custody.check_file(source, manifest["source_sha256"][name])
        catalogues.append(source)
    dates = (FIRST, state.FIT_DAY)
    tape = replay.ExecutionTape(market, original)
    rates = (
        replay.past_drop_rates(market, dates) if mode not in FROZEN_MODES else dict.fromkeys(dates)
    )
    cutoff = tape.latest + 1
    receipts = tape.known(cutoff)
    if any(t not in receipts for t in range(FIRST, END, 300)):
        raise ValueError("Missing development market coverage")
    accounts = {
        (touch, arm): state.PaperAccount(f"paper-{touch}-{arm}", opening_cash=opening_cash)
        for touch in state.TOUCHES
        for arm in ARMS[mode]
    }
    models, fits = {}, {}
    weight_hash = None
    if mode == "size_matched":
        models, fits, weight_hash = size_matched_fits(inputs)
    elif mode == "warm":
        models, fits = load_warm(inputs, original)
        weight_hash = WARM_SHA
    hourly_choices, neutral_hashes = {}, {}

    with tempfile.TemporaryDirectory(dir=output, prefix="account-") as stage:
        scratch = Path(stage)

        def process(row, ranked, params, ctx):
            ts = ctx.now
            day = ts - ts % replay.DAY
            if day not in models:
                models[day], fits[day] = learning.fit(tape, original, day)
                if fits[day]["latest_label_receipt"] >= day - 2 * replay.HOUR:
                    raise ValueError("Model used a label after its embargo")
            neutral = native.alternatives(row, ranked, params, ctx, None)
            if row["status"] not in ("order", "abstained"):
                raise ValueError(f"Invalid native screen at {ts}")
            if ts in original:
                if identities(neutral) != identities(original[ts]):
                    raise ValueError(f"Whole-hour terms or features changed at {ts}")
                hourly_choices[ts] = learning.select(models[day], original[ts][:5])[0]["item_id"]
            neutral_hashes[ts] = menu_hash(neutral)
            chosen = selections(
                mode, accounts, neutral, ctx, params, scratch, models[day], rates[day], receipts
            )
            settle(market, ts, accounts, chosen, receipts, cutoff)
            print(f"{len(neutral_hashes)} of {len(ISSUES)}", flush=True)

        clocks = replay_engine(ISSUES, market, catalogues, scratch, on_screen=process)

    if mode not in FROZEN_MODES and (
        models[FIRST] is not None
        or fits[state.FIT_DAY]["tickets"] != 6051
        or learning.picks_digest(hourly_choices) != state.REFERENCE_PICKS
    ):
        raise ValueError("Original daily fit or shortlist choices changed")
    certified = custody.read_json(REPORTS / "one-slot-halfhour.json")["artifact_sha256"]
    neutral_dir = inputs / "slot-halfhour-study"
    for filename in ("clocks.json", "menus.json.gz"):
        custody.check_file(neutral_dir / filename, certified[filename])
    marker = custody.read_json(neutral_dir / "clocks.json")
    with gzip.open(neutral_dir / "menus.json.gz", "rt") as stream:
        verified = {int(t): menu for t, menu in json.load(stream).items()}
    if (
        clocks != marker["clocks"]
        or list(neutral_hashes) != list(ISSUES)
        or marker["hourly_terms_and_features_verified"] != 8385
        or {t: menu_hash(menu) for t, menu in verified.items()} != neutral_hashes
    ):
        raise ValueError("Half-hour clock, terms or feature panel changed")

    paths = {
        str(touch): {arm: accounts[touch, arm].finish() for arm in ARMS[mode]}
        for touch in state.TOUCHES
    }
    reference = custody.read_json(REPORTS / "account-screen-review.json")
    closing_file = closing_release / "full.db"
    custody.check_file(closing_file, reference["closing_tape_sha256"])
    items = sorted({item for account in accounts.values() for item in account.stock})
    closing = replay.ExecutionTape(closing_file, {END: [{"item_id": i} for i in items]})
    arrived = closing.known(custody.read_json(closing_release / "source.json")["archived_at"])
    if {str(t): arrived[t] for t in range(END, END + 1800, 300)} != reference[
        "closing_buckets_receipts"
    ]:
        raise ValueError("Closing sale receipts changed")
    settings = {}
    for touch, arm_paths in paths.items():
        totals = {arm: score_path(path, closing, arrived) for arm, path in arm_paths.items()}
        settings[touch] = {"arms": totals}
        if mode == "narrow":
            hourly = (
                reference["scenarios"][touch]["arms"]["learned_five"]
                if opening_cash == state.CAPITAL
                else None
            )
            settings[touch]["criteria"] = narrow_checks(totals, hourly)
    protocol = "half-hour-funded-protocol.md" if mode == "narrow" else "half-hour-wide-protocol.md"
    if mode == "warm" or opening_cash != state.CAPITAL:
        protocol = "one-slot-capital-protocol.md"
    if mode == "size_matched":
        protocol = "size-matched-training-protocol.md"
    results = {
        "sources": {
            "market": learning.MARKET_SHA,
            "closing_tape": reference["closing_tape_sha256"],
            "half_hour_neutral": certified["menus.json.gz"],
            "prior_neutral": learning.NATIVE_SHA,
            "protocol": digest(REPORTS / protocol),
        },
        "hours": (END - FIRST) // replay.HOUR,
        "settings": settings,
    }
    if opening_cash != state.CAPITAL:
        results["opening_cash_gp"] = opening_cash
    if mode == "narrow":
        results.update(
            fits=fits,
            neutral_offers=sum(map(len, verified.values())),
            gate=all(
                all(checks.values())
                for result in settings.values()
                for checks in result["criteria"].values()
            ),
        )
    elif mode in FROZEN_MODES:
        results.update(fits=fits)
        results["warm_sha256" if mode == "warm" else "size_matched_sha256"] = weight_hash
    else:
        neutral_selection = {}
        for ts, menu in verified.items():
            narrow, wide = learning.select(models[ts - ts % replay.DAY], menu)
            neutral_selection[ts] = {"narrow_rank": narrow["rank"], "wide_rank": wide["rank"]}
        results.update(model_schedule=fits, neutral_selection=neutral_selection)
    save(output / "paths.json", paths)
    save(output / "results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=ARMS)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--closing-release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--opening-cash",
        type=int,
        choices=(state.CAPITAL, 12_500_000, 100_000_000),
        default=state.CAPITAL,
    )
    args = parser.parse_args()
    run(args.mode, args.inputs, args.closing_release, args.output, args.opening_cash)


if __name__ == "__main__":
    main()
