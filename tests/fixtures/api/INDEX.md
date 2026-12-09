# API fixtures (milestone-0 recon, 2026-11-17)

Decoded JSON bodies, gzipped. Fetched with `User-Agent: ge-advisor personal project - milestone-0 recon`
and `Accept-Encoding: gzip`. Full response headers per file: `headers.json`. Request numbers (#)
refer to `recon/logs/requests.jsonl`; every probe response is also in `recon/logs/raw/`.

| File | URL | Fetched (UTC) | Status | # | Cache-Control / Expires | Notes |
|---|---|---|---|---|---|---|
| `1h.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/1h` | 2026-11-17T09:27:16.671Z | 200 | 3 | Expires Tue, 17 Nov 2026 10:00:10 GMT | no-ts; returned bucket 07:00Z at 09:27Z (one hour staler than available 08:00Z) |
| `1h_ts_1609459200.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/1h?timestamp=1609459200` | 2026-11-17T09:31:48.147Z | 200 | 27 | no-cache | EMPTY example (2021-01-01, before data starts): {"data":{},"timestamp":...} |
| `1h_ts_1790618400.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/1h?timestamp=1790618400` | 2026-11-17T09:32:45.565Z | 200 | 49 | public, max-age=3600 | regime pair, pre: Mon 2026-09-28 18:00Z (RuneLite source, int averages) |
| `1h_ts_1790964000.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/1h?timestamp=1790964000` | 2026-11-17T09:32:47.815Z | 200 | 50 | public, max-age=3600 | regime pair, post: Fri 2026-10-02 18:00Z (Jagex source, float averages) |
| `5m.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/5m` | 2026-11-17T09:27:14.637Z | 200 | 2 | Expires Tue, 17 Nov 2026 09:30:10 GMT | no-ts; returned bucket 09:20Z (latest closed) |
| `5m_partial_1794908700.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/5m` | 2026-11-17T09:50:20.001Z | 200 | 71 | Expires Tue, 17 Nov 2026 09:55:10 GMT | no-ts /5m at close+20 s during upstream degradation: bucket 09:45Z published with 426 items (normal ~1400-1550); no flag in payload |
| `5m_ts_1794907200.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/5m?timestamp=1794907200` | 2026-11-17T09:29:37.005Z | 200 | 13 | public, max-age=3600 | explicit aligned ts == no-ts bucket; data identical to 5m.json.gz |
| `latest.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/latest` | 2026-11-17T09:27:12.598Z | 200 | 1 | public, must-revalidate, max-age=60 | 4558 items; high/low > int32 present; 14 null sides |
| `mapping.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/mapping` | 2026-11-17T09:27:18.796Z | 200 | 4 | public, max-age=60, s-maxage=300, stale-while-revalidate=5 | 4681 items; optional keys limit/value/highalch/lowalch |
| `timeseries_2_24h.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/timeseries?id=2&lookback=24h` | 2026-11-17T09:27:20.870Z | 200 | 5 | Expires Tue, 17 Nov 2026 09:30:10 GMT | timestep 300, 288 points |
| `timeseries_2_6m.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/timeseries?id=2&lookback=6m` | 2026-11-17T09:32:51.081Z | 200 | 51 | Expires Wed, 18 Nov 2026 00:00:10 GMT | timestep 86400, 180 points; shows ~1.7x volume step after 2026-09-30 |
| `timeseries_2_7d.json.gz` | `https://prices.runescape.wiki/api/v2/osrs/timeseries?id=2&lookback=7d` | 2026-11-17T09:27:23.025Z | 200 | 6 | Expires Tue, 17 Nov 2026 10:00:10 GMT | timestep 3600, 168 points |
| `v1_5m.json.gz` | `https://prices.runescape.wiki/api/v1/osrs/5m` | 2026-11-17T09:27:25.192Z | 200 | 7 | Expires Tue, 17 Nov 2026 09:30:10 GMT | same bucket as 5m.json.gz; averages rounded to int |
