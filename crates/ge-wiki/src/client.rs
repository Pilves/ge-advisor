//! All requests go through the same configured transport and start-time limiter.
//! Retries belong to the scheduler. In particular redirects cannot bypass spacing.

use std::sync::Arc;
use std::time::Duration;

use ge_store::config::Config;
use reqwest::{Client, Url, header, redirect, retry};
use serde_json::Value;
use tokio::sync::Mutex;
use tokio::time::{Instant, sleep_until};

use crate::{
    BucketRow, Error, ItemRow, LatestRow, Period, Result, TimeSeries, parse_bucket, parse_latest,
    parse_mapping, parse_timeseries,
};

struct Transport {
    http: Client,
    base: Url,
    interval: Duration,
    last_start: Mutex<Option<Instant>>,
}

struct Reply {
    url: String,
    status: u16,
    body: Vec<u8>,
    etag: Option<String>,
}

impl Reply {
    fn snippet(&self) -> String {
        String::from_utf8_lossy(&self.body)
            .chars()
            .take(200)
            .collect()
    }

    fn json(&self) -> Result<Value> {
        serde_json::from_slice(&self.body).map_err(|source| Error::InvalidJson {
            status: self.status,
            url: self.url.clone(),
            body_snippet: self.snippet(),
            source,
        })
    }

    fn status_error(self) -> Error {
        let snippet = self.snippet();
        let url = self.url;
        let status = self.status;
        let message = match status {
            403 => format!(
                "HTTP 403 from {url}: the User-Agent is most likely blocked (a default or blocklisted library UA); set a descriptive GE_USER_AGENT"
            ),
            400 => {
                let body = serde_json::from_slice::<Value>(&self.body).ok();
                let text = body
                    .as_ref()
                    .and_then(|b| b.get("error"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&snippet);
                format!("HTTP 400 from {url}: {text}")
            }
            _ => format!("HTTP {status} from {url}: {snippet:?}"),
        };
        Error::Http {
            message,
            status,
            url,
            body_snippet: snippet,
        }
    }
}

impl Transport {
    fn new(cfg: &Config) -> Result<Self> {
        cfg.validate()?;
        let base = Url::parse(&format!("{}/", cfg.api_base.trim_end_matches('/')))
            .map_err(|e| Error::Invalid(format!("invalid API base: {e}")))?;
        if !matches!(base.scheme(), "http" | "https")
            || !base.username().is_empty()
            || base.password().is_some()
            || base.query().is_some()
            || base.fragment().is_some()
        {
            return Err(Error::Invalid(
                "expected an HTTP API base without credentials, query or fragment".into(),
            ));
        }
        let http = Client::builder()
            .user_agent(cfg.user_agent.as_str())
            .gzip(true)
            .timeout(Duration::from_secs(30))
            .redirect(redirect::Policy::none())
            .retry(retry::never())
            .build()
            .map_err(|e| Error::Invalid(format!("cannot initialize Wiki client: {e}")))?;
        let interval = Duration::try_from_secs_f64(cfg.min_request_interval_s)
            .map_err(|e| Error::Invalid(format!("invalid request interval: {e}")))?;
        Ok(Self {
            http,
            base,
            interval,
            last_start: Mutex::new(None),
        })
    }

    async fn get(&self, path: &str, query: &[(&str, String)], etag: Option<&str>) -> Result<Reply> {
        let mut endpoint = self
            .base
            .join(path)
            .map_err(|e| Error::Invalid(e.to_string()))?;
        if !query.is_empty() {
            endpoint.query_pairs_mut().extend_pairs(query);
        }
        let url = endpoint.to_string();
        let mut request = self
            .http
            .get(endpoint)
            .header(header::ACCEPT_ENCODING, "gzip");
        let etag = etag.filter(|s| !s.is_empty());
        if let Some(tag) = etag {
            request = request.header(header::IF_NONE_MATCH, tag);
        }
        let failed = |source| Error::Transport {
            url: url.clone(),
            source,
        };
        let request = request.build().map_err(failed)?;

        // Hold the permit until the entire body is received. Requests are serialized,
        // with spacing measured from the preceding start, including failed attempts.
        let mut last = self.last_start.lock().await;
        if let Some(at) = *last {
            let due = at
                .checked_add(self.interval)
                .ok_or_else(|| Error::Invalid("request interval overflow".into()))?;
            if due > Instant::now() {
                sleep_until(due).await;
            }
        }
        *last = Some(Instant::now());
        let response = self.http.execute(request).await.map_err(failed)?;
        let status = response.status();
        let tag = response
            .headers()
            .get(header::ETAG)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let body = response.bytes().await.map_err(failed)?;
        drop(last);
        let reply = Reply {
            url,
            status: status.as_u16(),
            body: body.to_vec(),
            etag: tag,
        };
        if status.is_success() || (etag.is_some() && status == 304) {
            Ok(reply)
        } else {
            Err(reply.status_error())
        }
    }
}

/// Bulk-only capability for live polling and backfill.
#[derive(Clone)]
pub struct WikiClient(Arc<Transport>);

/// Per-item queries belong exclusively to a chart request.
#[derive(Clone)]
pub struct ChartClient(Arc<Transport>);

/// Split the two capabilities without creating a second client or spacing budget.
pub fn clients(cfg: &Config) -> Result<(WikiClient, ChartClient)> {
    let transport = Arc::new(Transport::new(cfg)?);
    Ok((WikiClient(transport.clone()), ChartClient(transport)))
}

impl WikiClient {
    pub fn new(cfg: &Config) -> Result<Self> {
        clients(cfg).map(|(bulk, _)| bulk)
    }

    pub async fn latest(&self) -> Result<Vec<LatestRow>> {
        parse_latest(&self.0.get("latest", &[], None).await?.json()?)
    }

    pub async fn five_min(&self, ts: Option<i64>) -> Result<(i64, Vec<BucketRow>)> {
        self.bucket(Period::FiveMin, ts).await
    }

    pub async fn one_hour(&self, ts: Option<i64>) -> Result<(i64, Vec<BucketRow>)> {
        self.bucket(Period::OneHour, ts).await
    }

    async fn bucket(&self, period: Period, ts: Option<i64>) -> Result<(i64, Vec<BucketRow>)> {
        let mut query = Vec::new();
        if let Some(ts) = ts {
            period.check_ts(ts)?;
            query.push(("timestamp", ts.to_string()));
        }
        let reply = self.0.get(period.as_str(), &query, None).await?;
        parse_bucket(&reply.json()?, ts)
    }

    pub async fn mapping(
        &self,
        etag: Option<&str>,
    ) -> Result<(Option<Vec<ItemRow>>, Option<String>)> {
        let reply = self.0.get("mapping", &[], etag).await?;
        if reply.status == 304 {
            return Ok((None, etag.map(str::to_owned)));
        }
        Ok((Some(parse_mapping(&reply.json()?)?), reply.etag))
    }
}

impl ChartClient {
    pub fn new(cfg: &Config) -> Result<Self> {
        clients(cfg).map(|(_, chart)| chart)
    }

    pub async fn timeseries(&self, item_id: i64, lookback: &str) -> Result<TimeSeries> {
        if !matches!(lookback, "6h" | "24h" | "7d" | "30d" | "6m" | "1y") {
            return Err(Error::Invalid("unknown chart lookback".into()));
        }
        let query = [
            ("id", item_id.to_string()),
            ("lookback", lookback.to_owned()),
        ];
        let reply = self.0.get("timeseries", &query, None).await?;
        parse_timeseries(&reply.json()?)
    }
}
