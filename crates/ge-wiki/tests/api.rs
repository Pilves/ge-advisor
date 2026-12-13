//! Same recorded payloads as tests/test_wiki_api.py.

use ge_core::model::{Gp, Ts};
use std::io::Read;

use flate2::read::GzDecoder;
use ge_wiki::*;
use serde_json::{Value, json};

fn fixture(name: &str) -> Value {
    let path = format!(
        "{}/../../tests/fixtures/api/{name}.json.gz",
        env!("CARGO_MANIFEST_DIR")
    );
    let file = std::fs::File::open(path).unwrap();
    let mut body = Vec::new();
    GzDecoder::new(file).read_to_end(&mut body).unwrap();
    serde_json::from_slice(&body).unwrap()
}

#[test]
fn latest_keeps_stale_prints_null_sides_and_full_integer_prices() -> Result<()> {
    let rows = parse_latest(&fixture("latest"))?;
    let item = |id| rows.iter().find(|r| r.item_id == id).unwrap();
    assert_eq!(rows.len(), 4558);
    assert_eq!(
        item(2),
        &LatestRow {
            item_id: 2,
            high: Some(Gp::try_from(235).unwrap()),
            high_time: Some(Ts(1794907529)),
            low: Some(Gp::try_from(226).unwrap()),
            low_time: Some(Ts(1794907534))
        }
    );
    assert_eq!(item(20014).high.map(Gp::get), Some(8_344_785_778));
    assert_eq!(item(20014).low.map(Gp::get), Some(8_350_000_000));
    assert_eq!(item(26247).low_time, Some(Ts(1635032482)));
    assert_eq!(rows.iter().filter(|r| r.high.is_none()).count(), 2);
    assert_eq!(rows.iter().filter(|r| r.low.is_none()).count(), 12);
    Ok(())
}

#[test]
fn mapping_preserves_missing_limits_and_optional_values() -> Result<()> {
    let rows = parse_mapping(&fixture("mapping"))?;
    assert_eq!(rows.len(), 4681);
    assert_eq!(rows.iter().filter(|r| r.buy_limit.is_none()).count(), 518);
    assert_eq!(rows.iter().filter(|r| r.lowalch.is_none()).count(), 106);
    assert_eq!(rows.iter().filter(|r| r.highalch.is_none()).count(), 106);
    assert_eq!(rows.iter().filter(|r| r.value.is_none()).count(), 25);
    assert!(rows.iter().all(|r| r.icon.is_some()));
    assert_eq!(
        rows.iter().find(|r| r.item_id == 2).unwrap(),
        &ItemRow {
            item_id: 2,
            name: "Steel cannonball".into(),
            members: true,
            buy_limit: Some(11000),
            lowalch: Some(2),
            highalch: Some(3),
            value: Some(5),
            icon: Some("Steel cannonball.png".into()),
        }
    );
    let row =
        parse_mapping(&json!([{"id":2,"name":"x","members":true,"limit":0,"icon":"../../x"}]))?;
    assert_eq!(row[0].buy_limit, Some(0));
    assert!(row[0].icon.is_none());
    Ok(())
}

#[test]
fn five_minute_prices_match_the_timeseries_and_explicit_timestamp() -> Result<()> {
    let (ts, rows) = parse_bucket(&fixture("5m"), None)?;
    assert_eq!(ts, 1794907200);
    assert_eq!(rows.len(), 1486);
    assert_eq!(rows.iter().filter(|r| r.avg_high.is_none()).count(), 521);
    assert_eq!(rows.iter().filter(|r| r.avg_low.is_none()).count(), 480);
    assert_eq!(
        rows.iter().find(|r| r.item_id == 34717).unwrap().avg_low,
        Some(2_305_000_000.0)
    );
    let item = rows.iter().find(|r| r.item_id == 2).unwrap();
    assert_eq!(
        item,
        &BucketRow {
            item_id: 2,
            avg_high: Some(235.44),
            high_vol: 21281,
            avg_low: Some(226.78),
            low_vol: 38309
        }
    );
    let (_, series) = parse_timeseries(&fixture("timeseries_2_24h"))?;
    assert_eq!(series.last(), Some(&(ts, *item)));
    assert_eq!(
        parse_bucket(&fixture("5m_ts_1794907200"), Some(ts))?,
        (ts, rows)
    );
    assert!(
        parse_bucket(&fixture("5m"), Some(ts - 300))
            .unwrap_err()
            .to_string()
            .contains("1794906900")
    );
    let (_, partial) = parse_bucket(&fixture("5m_partial_1794908700"), Some(1794908700))?;
    assert_eq!(partial.len(), 426);
    Ok(())
}

#[test]
fn hourly_averages_parse_old_integers_and_new_decimal_prices_exactly() -> Result<()> {
    let (ts, rows) = parse_bucket(&fixture("1h"), None)?;
    assert_eq!((ts, rows.len()), (1794898800, 2964));
    let big = rows.iter().find(|r| r.item_id == 34717).unwrap();
    assert_eq!(big.avg_high, Some(2_309_908_696.57));
    assert_eq!(big.avg_low, Some(2_302_113_506.67));
    let (_, rows) = parse_bucket(&fixture("1h_ts_1790618400"), Some(1790618400))?;
    assert_eq!(rows.len(), 3153);
    assert_eq!(
        rows.iter().find(|r| r.item_id == 2).unwrap().avg_high,
        Some(280.0)
    );
    let (_, rows) = parse_bucket(&fixture("1h_ts_1790964000"), Some(1790964000))?;
    assert_eq!(rows.len(), 3331);
    assert_eq!(
        rows.iter().find(|r| r.item_id == 10).unwrap().avg_low,
        Some(166577.33)
    );
    assert_eq!(
        parse_bucket(&fixture("1h_ts_1609459200"), Some(1609459200))?,
        (1609459200, vec![])
    );
    Ok(())
}

#[test]
fn chart_steps_span_exactly_the_requested_window() -> Result<()> {
    for (name, expected, count) in [("24h", 300, 288), ("7d", 3600, 168), ("6m", 86400, 180)] {
        let series = fixture(&format!("timeseries_2_{name}"));
        let (step, data) = parse_timeseries(&series)?;
        assert_eq!((step, data.len()), (expected, count));
        assert!(data.iter().all(|(_, r)| r.item_id == 2));
        assert_eq!(series["startTimestamp"], data[0].0);
        assert_eq!(series["endTimestamp"], data.last().unwrap().0 + step);
    }
    Ok(())
}

#[test]
fn malformed_latest_data_never_coerces_an_integer() {
    let latest = json!({"high":1,"highTime":1,"low":1,"lowTime":1});
    for field in ["high", "low", "highTime", "lowTime"] {
        for value in [
            json!(true),
            json!("1"),
            json!(1.5),
            json!(0),
            json!(-1),
            json!(1u64 << 63),
            Value::Null,
        ] {
            let mut item = latest.clone();
            item[field] = value;
            assert!(parse_latest(&json!({"data":{"2":item}})).is_err());
        }
    }
    for id in ["", "+2", "-2", "0", "一", "٢", "x2", "9223372036854775808"] {
        assert!(parse_latest(&json!({"data":{(id):latest}})).is_err());
    }
    for payload in [
        json!([]),
        json!({"data":[]}),
        json!({"data":{"2":{"high":1}}}),
    ] {
        assert!(parse_latest(&payload).is_err());
    }
}

#[test]
fn averages_and_volume_must_agree_and_fit_the_storage_contract() {
    let row = json!({"avgHighPrice":1,"highPriceVolume":1,"avgLowPrice":1,"lowPriceVolume":1});
    for (avg, vol) in [
        ("avgHighPrice", "highPriceVolume"),
        ("avgLowPrice", "lowPriceVolume"),
    ] {
        for value in [
            Value::Null,
            json!("1"),
            json!(false),
            json!(-1),
            json!(0),
            json!(0.5),
            json!((1u64 << 53) + 1),
            json!(1e100),
        ] {
            let mut item = row.clone();
            item[avg] = value;
            assert!(parse_bucket(&json!({"timestamp":300,"data":{"2":item}}), None).is_err());
        }
        for value in [
            Value::Null,
            json!(true),
            json!(-1),
            json!(0),
            json!(1u64 << 63),
        ] {
            let mut item = row.clone();
            item[vol] = value;
            assert!(parse_bucket(&json!({"timestamp":300,"data":{"2":item}}), None).is_err());
        }
    }
    for payload in [
        json!({"data":{}}),
        json!({"timestamp":300}),
        json!({"timestamp":"300","data":{}}),
        json!({"timestamp":300,"data":{"-1":row}}),
    ] {
        assert!(parse_bucket(&payload, None).is_err());
    }
}

#[test]
fn documents_must_have_the_expected_shape() {
    for payload in [
        json!({}),
        json!([{"name":"x","id":"2","members":true}]),
        json!([{"id":2,"members":true}]),
        json!([{"name":"x","id":2,"members":1}]),
        json!([{"name":"x","id":2,"members":true,"limit":"100"}]),
    ] {
        assert!(parse_mapping(&payload).is_err());
    }
    for data in [json!({}), json!([{}])] {
        assert!(parse_timeseries(&json!({"data":data,"itemId":2,"timestep":300})).is_err());
    }
}
