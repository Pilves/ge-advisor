//! Filters used by the existing Jinja templates. Keep integer prices exact even above 2^53.
use ge_core::{filters, indicators, pynum::grouped};
use ge_store::quality;
use jiff::{Timestamp, tz::TimeZoneDatabase};
use minijinja::{
    Environment, Error, ErrorKind, Value,
    value::{Kwargs, Rest},
};
use serde_json::json;

const DASH: &str = "–";

fn value(v: &Value) -> Option<f64> {
    f64::try_from(v.clone()).ok()
}
fn gp(v: &Value) -> String {
    if v.is_integer() {
        return v.as_i64().map(grouped).unwrap_or_else(|| v.to_string());
    }
    value(v).map_or_else(|| DASH.into(), |x| grouped(x.round_ties_even() as i64))
}
fn significant(n: f64, digits: usize) -> String {
    if n == 0.0 {
        return "0".into();
    }
    if !n.is_finite() {
        return n.to_string().to_lowercase();
    }
    let sci = format!("{:.*e}", digits - 1, n);
    let (mant, exponent) = sci.split_once('e').unwrap();
    let exp: i32 = exponent.parse().unwrap();
    if exp < -4 || exp >= digits as i32 {
        format!(
            "{}e{exp:+03}",
            mant.trim_end_matches('0').trim_end_matches('.')
        )
    } else {
        let places = (digits as i32 - 1 - exp) as usize;
        let s = format!("{n:.places$}");
        if places > 0 {
            s.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            s
        }
    }
}
fn num(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return s.into();
    }
    if v.is_integer() {
        return gp(v);
    }
    let Some(n) = value(v) else {
        return DASH.into();
    };
    if !n.is_finite() || n.abs() < 1.0 {
        return significant(n, 3);
    }
    let s = format!("{n:.2}");
    let (whole, decimal) = s.split_once('.').unwrap();
    let mut out = whole.parse().map(grouped).unwrap_or_else(|_| whole.into());
    let tail = decimal.trim_end_matches('0');
    if !tail.is_empty() {
        out.push('.');
        out.push_str(tail);
    }
    out
}
pub(crate) fn compact(n: Option<f64>) -> String {
    let Some(n) = n else { return DASH.into() };
    let sign = if n < 0.0 { "−" } else { "" };
    let a = n.abs();
    let (x, suffix) = if a >= 1e9 {
        (a / 1e9, "B")
    } else if a >= 1e6 {
        (a / 1e6, "M")
    } else if a >= 1e4 {
        (a / 1e3, "K")
    } else if a >= 1e3 {
        return format!("{sign}{:.1}K", a / 1e3);
    } else {
        return format!("{sign}{a:.0}");
    };
    let places = if x >= 100.0 {
        0
    } else if x >= 10.0 {
        1
    } else {
        2
    };
    format!("{sign}{x:.places$}{suffix}")
}
fn duration(m: i64) -> String {
    if m < 60 {
        return format!("{m} m");
    }
    let h = m / 60;
    let (coarse, fine) = if h < 48 {
        (format!("{h} h"), (m % 60, "m"))
    } else {
        (format!("{} d", h / 24), (h % 24, "h"))
    };
    if fine.0 > 0 {
        format!("{coarse} {} {}", fine.0, fine.1)
    } else {
        coarse
    }
}
pub(crate) fn ago(s: Option<f64>) -> String {
    let Some(n) = s else { return DASH.into() };
    let s = (n as i64).max(0);
    if s < 60 {
        format!("{s} s")
    } else {
        duration(s / 60)
    }
}
pub(crate) fn flag_chip(flag: &str) -> serde_json::Value {
    if indicators::TAG_PREFIXES
        .iter()
        .any(|prefix| flag.starts_with(prefix))
    {
        return json!({"label":flag.split(':').next(),"risk":false});
    }
    for (prefix, label, risk) in [
        ("spread not persistent", "margin comes and goes", true),
        (filters::FLAG_SELLERS, "more sellers", true),
        (filters::FLAG_EDGE_UNDER_MOVE, "thin margin", true),
        ("market moved", "price moved", true),
        ("buy limit unknown", "buy limit unknown", true),
        ("weekly update window", "game update", true),
        ("spread spike", "unusual margin", true),
        ("volume spike", "unusual volume", true),
        ("price anomaly", "unusual price", true),
        ("hourly baseline", "patchy history", true),
        ("missing clock-hour", "some hours missing", false),
        ("in-sample", "estimate", false),
        ("trailing backtest", "", false),
    ] {
        if flag.starts_with(prefix) {
            return if label.is_empty() {
                json!(null)
            } else {
                json!({"label":label,"risk":risk})
            };
        }
    }
    json!({"label":flag,"risk":true})
}
fn printf(spec: &str, args: Rest<Value>) -> Result<String, Error> {
    let missing = || {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("Invalid format arguments for {spec}"),
        )
    };
    if spec == "%d/%d/%d/%d" && args.len() == 4 {
        return Ok(args
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("/"));
    }
    let n = args.first().and_then(value).ok_or_else(missing)?;
    Ok(match spec {
        "%+.0f" => format!("{n:+.0}"),
        "%+.0f pts" => format!("{n:+.0} pts"),
        "%+.1f" => format!("{n:+.1}"),
        "%.0f%%" => format!("{n:.0}%"),
        "%.1f" => format!("{n:.1}"),
        "%.2f%%" => format!("{n:.2}%"),
        "%.2f" => format!("{n:.2}"),
        "%.3f" => format!("{n:.3}"),
        "%02d:00" => format!("{:02}:00", n as i64),
        "%g" => significant(n, 6),
        _ => return Err(missing()),
    })
}

fn total(values: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let attribute = kwargs.get::<Option<String>>("attribute")?;
    let mut n = 0i128;
    let mut float = None;
    for row in values.try_iter()? {
        let field = if let Some(attr) = &attribute {
            row.get_attr(attr)?
        } else {
            row
        };
        if float.is_none() && field.is_integer() {
            n += i128::from(
                field
                    .as_i64()
                    .ok_or_else(|| Error::from(ErrorKind::InvalidOperation))?,
            );
        } else {
            *float.get_or_insert(n as f64) += f64::try_from(field)?;
        }
    }
    Ok(float.map_or_else(|| Value::from(n), Value::from))
}

// Jinja treats a list of pairs like a query string. MiniJinja otherwise
// percent-encodes the string representation of the whole list.
fn urlencode(value: &Value) -> Result<String, Error> {
    use minijinja::value::ValueKind;
    if !matches!(value.kind(), ValueKind::Seq | ValueKind::Iterable) {
        return minijinja::filters::urlencode(value);
    }
    let mut pairs = Vec::new();
    for pair in value.try_iter()? {
        pairs.push((
            pair.get_item_by_index(0)?.to_string(),
            pair.get_item_by_index(1)?.to_string(),
        ));
    }
    Ok(crate::navigation::encode(pairs))
}

fn round_filter(v: &Value, digits: Option<i32>) -> Result<Value, Error> {
    let digits = digits.unwrap_or(0);
    if v.is_integer() && digits >= 0 {
        return Ok(v.clone());
    }
    Ok(Value::from(ge_core::pynum::round_ndigits(
        f64::try_from(v.clone())?,
        digits,
    )))
}

pub(crate) fn register(env: &mut Environment<'static>, tz: &str) -> crate::Result<()> {
    let zone = TimeZoneDatabase::bundled().get(tz)?;
    for (name, fmt) in [
        ("clock", "%H:%M"),
        ("clocks", "%H:%M:%S"),
        ("day_clock", "%a %H:%M"),
        ("timeline_clock", "%a %H:%M %Z"),
        ("when", "%-d %b %H:%M"),
    ] {
        let zone = zone.clone();
        env.add_filter(name, move |ts: f64| {
            Timestamp::from_microsecond((ts * 1e6).round_ties_even() as i64)
                .map(|t| t.to_zoned(zone.clone()).strftime(fmt).to_string())
                .unwrap_or_default()
        });
    }
    let tz = tz.to_owned();
    env.add_filter("day", |s: &str| {
        s.parse::<jiff::civil::Date>()
            .map(|d| d.strftime("%-d %b").to_string())
            .unwrap_or_default()
    });
    env.add_filter("ts", move |v: &Value| {
        quality::fmt_ts(value(v), &tz).unwrap_or_default()
    });
    env.add_filter("age", |v: &Value| quality::fmt_age(value(v)));
    env.add_filter("ago", |v: &Value| ago(value(v)));
    env.add_filter("span", |v: &Value| {
        value(v).map_or_else(
            || DASH.to_string(),
            |s| duration(((s / 60.0).round_ties_even() as i64).max(1)),
        )
    });
    env.add_filter("gp", gp);
    env.add_filter("round", round_filter);
    env.add_filter("urlencode", urlencode);
    env.add_filter("num", num);
    env.add_filter("gpk", |v: &Value| compact(value(v)));
    env.add_filter("signed", |v: &Value| {
        let n = value(v);
        format!(
            "{}{}",
            if n.is_some_and(|x| x > 0.0) { "+" } else { "" },
            compact(n)
        )
    });
    env.add_filter("hours", |v: &Value| match value(v) {
        None => DASH.to_string(),
        Some(h) if h < 1.0 => format!("{:.0} min", h * 60.0),
        Some(h) => format!("{h:.1} h"),
    });
    env.add_filter("flag", |s: &str| Value::from_serialize(flag_chip(s)));
    env.add_filter("format", printf);
    env.add_filter("sum", total);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_rendering() {
        let pairs = Value::from_serialize([("budget", "100 k"), ("slots", "2"), ("mode", "night")]);
        assert_eq!(
            urlencode(&pairs).unwrap(),
            "budget=100+k&slots=2&mode=night"
        );
        assert_eq!(
            round_filter(&Value::from(3244.5), None).unwrap(),
            Value::from(3244.0)
        );
        assert_eq!(
            round_filter(&Value::from(2.25), Some(1)).unwrap(),
            Value::from(2.2)
        );
        assert_eq!(gp(&Value::from(i64::MAX)), "9,223,372,036,854,775,807");
        assert_eq!(num(&Value::from(0.000012345)), "1.23e-05");
        assert_eq!(num(&Value::from(12340.0)), "12,340");
        assert_eq!(num(&Value::from(0.99999)), "1");
        assert_eq!(compact(Some(-12350.0)), "−12.3K");
        assert_eq!(ago(Some(3601.0)), "1 h");
        assert_eq!(ago(Some(183600.0)), "2 d 3 h");
        assert_eq!(ago(None), DASH);
        let pts = |v: f64| printf("%+.0f pts", Rest(vec![Value::from(v)])).unwrap();
        assert_eq!(pts(3.0), "+3 pts");
        assert_eq!(pts(-12.0), "-12 pts");
        assert_eq!(pts(0.0), "+0 pts");
    }
}
