//! Mark each side independently. Only use complete price/timestamp pairs.
use crate::{Error, Result};
use ge_store::{config::Config, db, prices::PRICE_MAX_AGE_S};
use minijinja::{State, Value, value::Object};
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc};

const MAX_IDS: usize = 200;
pub(crate) fn parse_ids(text: &str) -> Result<Vec<i64>> {
    if text.is_empty() {
        return Ok(vec![]);
    }
    let mut ids = Vec::new();
    for s in text.split(',') {
        if ids.len() >= MAX_IDS
            || !(1..=10).contains(&s.len())
            || !s.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(Error::http(
                422,
                format!("ids must be up to {MAX_IDS} comma-separated item ids"),
            ));
        }
        let id = s.parse::<i64>().unwrap();
        if !(1..=i32::MAX as i64).contains(&id) {
            return Err(Error::http(422, "ids must be item ids"));
        }
        ids.push(id);
    }
    Ok(ids)
}
pub(crate) fn read(cfg: &Config, ids: &[i64]) -> Result<BTreeMap<i64, serde_json::Value>> {
    let mut map = BTreeMap::new();
    if ids.is_empty() {
        return Ok(map);
    }
    let conn = db::market_connection(cfg, true)?;
    let mut stmt=conn.prepare("SELECT item_id,low,low_time,high,high_time FROM latest WHERE item_id IN (SELECT value FROM json_each(?))")?;
    let mut rows = stmt.query([serde_json::to_string(ids)?])?;
    while let Some(row) = rows.next()? {
        let side = |column: usize| -> rusqlite::Result<_> {
            Ok(row
                .get::<_, Option<i64>>(column)?
                .zip(row.get::<_, Option<i64>>(column + 1)?)
                .unzip())
        };
        let (low, lt) = side(1)?;
        let (high, ht) = side(3)?;
        map.insert(
            row.get(0)?,
            json!({"low":low,"low_time":lt,"high":high,"high_time":ht}),
        );
    }
    Ok(map)
}
#[derive(Debug)]
pub(crate) struct Reader(pub Config);
impl Object for Reader {
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        (key.as_str() == Some("old_s")).then(|| PRICE_MAX_AGE_S.into())
    }
    fn call(
        self: &Arc<Self>,
        _state: &State,
        args: &[Value],
    ) -> std::result::Result<Value, minijinja::Error> {
        let ids = args
            .first()
            .ok_or_else(|| minijinja::Error::from(minijinja::ErrorKind::MissingArgument))?
            .try_iter()?
            .filter_map(|v| v.as_i64())
            .collect::<Vec<_>>();
        let data = read(&self.0, &ids).map_err(|e| {
            minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
        })?;
        Ok(Value::from_serialize(data))
    }
}
