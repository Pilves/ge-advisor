//! Rows that only some account states produce. A template error shows only
//! when its branch renders, so each rare one is rendered here.
use super::Templates;
use ge_store::config::Config;
use serde_json::{Value, json};

const NOW: i64 = 2_000_000_000;

fn render(name: &str, context: Value) -> String {
    let dir = tempfile::tempdir().unwrap();
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Config::default()
    };
    ge_store::db::initialize_storage(&cfg).unwrap();
    Templates::new(&cfg, false)
        .unwrap()
        .render("https://example.test", false, name, context)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn row(kind: &str, verdict: &str, extra: Value) -> Value {
    let mut row = json!({
        "kind":kind, "key":format!("{kind}-{verdict}"), "verdict":verdict, "needs":true,
        "item_id":4151, "name":"Abyssal whip", "slot":0, "side":"sell", "qty":10, "filled":3,
        "remaining":7, "to_list":10, "price":1000, "avg_cost":2000, "cost_status":"known",
        "cost_qty":10, "break_even":2041, "suggested_ask":1000, "market_ask":999,
        "market_15m":999, "market":999, "basis":"market",
    });
    let rest = json!({ "expected_profit_gp":-10200,
        "total_gp":-10200, "unit_profit":-1020, "collect_gp":2940, "collect_qty":7,
        "collected_gp":null, "action":null, "action_price":999, "action_qty":7,
        "realised_profit_gp":-3060, "idle_s":1000, "age_s":1000, "opened_max_ts":NOW - 1000,
        "ask_watch_from":NOW - 900, "ask_paid_at":null, "ask_window_s":3600,
        "note":"held too long", "reasons":["synthetic"], "flags":[], "probable_fill":null,
    });
    for (key, value) in rest
        .as_object()
        .unwrap()
        .iter()
        .chain(extra.as_object().unwrap())
    {
        row[key] = value.clone();
    }
    row
}

#[test]
fn every_offer_and_holding_call_renders() {
    let mut actions = vec![
        row("held", "cut", json!({})),
        row("held", "hold", json!({})),
        row("held", "sell", json!({})),
        row(
            "held",
            "sell",
            json!({"cost_status":"partial","cost_qty":4,"flags":["partial_cost","possibly_sold"]}),
        ),
        row(
            "held",
            "sell",
            json!({"cost_status":"unknown","avg_cost":null,"break_even":null,"expected_profit_gp":null}),
        ),
        row(
            "held",
            "no_trades",
            json!({"suggested_ask":null,"market_ask":null,"market_15m":null}),
        ),
    ];
    for verdict in [
        "filling",
        "at_market",
        "behind",
        "cut",
        "hold",
        "no_margin",
        "dead",
        "bank",
        "window_over",
        "life_over",
        "no_trades",
        "buy_complete",
        "sell_complete",
        "personal_buy",
    ] {
        let action = matches!(verdict, "behind" | "cut").then_some("reprice");
        actions.push(row("slot", verdict, json!({ "action": action })));
    }
    actions.push(row(
        "slot",
        "buy_complete",
        json!({"key":"listed","action":"list"}),
    ));
    actions.push(row(
        "slot",
        "sell_complete",
        json!({"key":"unknown","collect_gp":null}),
    ));
    actions.push(row(
        "slot",
        "filling",
        json!({"key":"guessed","probable_fill":{"estimate":"partly","crossing":50,"capture":0.5,"since_ts":NOW - 600,"remaining":7}}),
    ));
    let leftover = json!({"item_id":2,"name":"Cannonball","qty":5,"market_ask":200});
    let banked =
        json!({"item_id":2,"name":"Cannonball","qty":5,"banked":{"ask":210,"reasons":["waiting"]}});
    let html = render(
        "_flip_sell.html",
        json!({
            "actions":actions, "action_count":1, "now":NOW, "qs":"", "query":{},
            "market":{"stale":false,"newest_ts":NOW}, "params":{"min_unit_profit":1},
            "budget":{"source":"live","amount":1000,"slots":1},
            "ge":{"fresh":true,"logged_in":true,"saved_at":NOW,"inventory_known":true},
            "log_gaps":[{"missed":true,"start":NOW - 600,"end":NOW - 300}],
            "holdings":{"hold_plans":[],"leftovers":[leftover],"banked":[banked],"not_carried":1,
                "gone_rows":[{"item_id":2,"name":"Cannonball","qty":5,"cost_gp":null,"cost_qty":0}],
                "forgotten":[{"item_id":2,"name":"Cannonball","t_ms":NOW * 1000,"dropped":5,"cost_gp":900}]},
        }),
    );
    for text in [
        "loses ",
        "Lower to",
        "Cut",
        "Window over",
        "Timed out",
        "Take off",
    ] {
        assert!(html.contains(text), "{text}");
    }
}

#[test]
fn every_slot_board_call_renders() {
    let slots = [
        "filling",
        "at_market",
        "behind",
        "cut",
        "hold",
        "no_margin",
        "dead",
        "bank",
        "window_over",
        "life_over",
        "no_trades",
        "buy_complete",
        "sell_complete",
    ]
    .map(|verdict| {
        row(
            "slot",
            verdict,
            json!({"action":"list","snapshot_age_s":60,"live":false}),
        )
    });
    let html = render("_slot_board.html", json!({"slot_board":slots, "now":NOW}));
    assert!(
        html.contains("Cut: lower to 999 gp, loses 10,200 gp"),
        "{html}"
    );
}
