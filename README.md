# ge-advisor: OSRS Grand Exchange flipping advisor

An advisory-only GE flipping advisor for Old School RuneScape (OSRS). It reads the
[OSRS Wiki real-time prices API](https://oldschool.runescape.wiki/w/RuneScape:Real-time_Prices)
and your own GE state from the GE Bridge RuneLite plugin, and plans one offer for each free GE
slot: what to buy, at what price, how many, and where to list it afterwards. You place every
offer in the game yourself. The app never reads or touches the game client.

**Hosted instance: [flipping.hetk.es](https://flipping.hetk.es/).** Registration is open and
each account keeps its own trades, cash and credentials.

![The Flip screen: one bid per free GE slot, with buy price, quantity and the current instant-buy and instant-sell prices](docs/flip.png)

*The Flip screen with 50M cash and eight empty slots. Item pictures are from the OSRS Wiki.*

## Use the hosted instance

1. Install and enable **GE Bridge** from RuneLite's Plugin Hub and log in to the game.
2. Open [flipping.hetk.es](https://flipping.hetk.es/) in desktop Chrome or Edge on the computer
   running RuneLite and choose the plugin's folder, `.runelite/plugin-data/ge-bridge` in your
   home directory. On a Mac, press **⌘ + Shift + G** in the folder picker and paste
   `~/.runelite/plugin-data/ge-bridge`.
3. Save the recovery key, then open **Flip**. It sends new saves while the dashboard is open.
   If the browser asks for folder access again, open **Connect** and choose **Resume**.

**Account / Pair** pairs a phone or another browser with a one-use code. Only slot, item,
quantity, price, coin and time fields are sent, never the account name.

## Run your own

The Rust binary contains the services, browser assets, SQL migrations and templates.
Use Docker on Linux, or build locally with `cargo build --release --locked -p ge-advisor`
using the pinned Rust toolchain. Set a real contact address before starting ingest.

```sh
scripts/cargo-docker build --release --locked -p ge-advisor
export GE_USER_AGENT="ge-advisor - you@example.com"
target/release/ge-advisor run       # private app, ingest and backfill on 127.0.0.1:8710
target/release/ge-advisor quality   # data-quality report for GE_DB_PATH
```

`run` is the single-account app and the only process that talks to the Wiki API. `public` serves
account sessions on port 8711 from the market the first process ingests; each player gets their
own SQLite file. With Docker, `GE_USER_AGENT=... docker compose up -d --build` starts both.

Configuration is `GE_*` environment variables; most are listed in `crates/ge-store/src/config.rs`. Set
`GE_USER_AGENT` to a description of your deployment and a way to reach you: the Wiki asks every
client for one, and blocks default library agents. `GE_DB_PATH` names the market database and
`GE_PUBLIC_ORIGIN` the https origin visitors use. `/healthz` returns 503 while any feed is
behind.

The app keeps to the API's etiquette: it ingests through the bulk endpoints only, never with a
loop over items, and backfills at no more than one request every two seconds.

Deployment notes: [updates and rollback](deploy/UPDATES.md),
[backups, restores and account access](deploy/OPERATIONS.md), and an
[example gateway](deploy/Caddyfile.example).

### Optional unattended collector

If a Linux host already has key-based SSH access to a Windows RuneLite PC, `scripts/fu_bridge.py`
can keep an account syncing after the browser closes. In **Account / Pair**, open **Set up an
unattended collector** and create a token. Save this JSON in a file only your user can read; the
folder is the signed number shown for your directory under `.runelite/plugin-data/ge-bridge`.

```json
{"origin":"https://flipping.hetk.es","folder":"123456789","token":"paste-your-collector-token"}
```

```sh
FU_PUBLIC_CONFIG="$HOME/.ge-collector.json" FU_SSH_TARGET=your-game-pc python3 scripts/fu_bridge.py --follow
```

## Develop

```sh
scripts/rust-docker scripts/check-rust
scripts/setup-rust-ml
target/rust-ml/bin/python -m pytest   # Python tests through the native engine
node --test tests/*.test.mjs
uv run ruff check . && uv run ruff format --check .
```

- The engine in `crates/ge-core` has no I/O, clock or database. Callers pass `now` in.
- Money is integer gp. Tax is `price * 2 // 100`, capped.
- Thresholds are relative to the player's bankroll; the engine holds no absolute-gp constants.
- Timestamps are UTC unix seconds in storage and a local zone (`GE_DISPLAY_TZ`) only at render.
- Only data from `GE_MODEL_EPOCH` (2026-09-30 08:00 UTC) onward feeds the app: the API's source
  and the game's GE rules changed then.

Comments cite `DECISIONS n`, `research rN`, `recon/` and `PLAN.md`. Those are the project's
private decision log, research notes, API probes and plan, which are not published.

## The model study

`ml/` holds an offline study of learned rankers, fill models and sell rules, with its own `ml`
dependency group that never enters the image. Start with [`ml/README.md`](ml/README.md). It is
published for reference: most commands read market archives and account snapshots that are not
part of this repository, and the files fitted on one account's own bids are left out. Nothing
from the study chooses an offer or a price in the app.

## Known limits

- Estimates come from market history and each account's own offers. Nothing yet shows a realized
  trading edge; GE Bridge flip pairs are recorded on Profit but do not feed profit calibration.
- Fill speed and capture come from five-minute bucket averages, which show neither queue position
  nor individual trades. They are shrunk observations, not confidence bounds.
- Items whose buy GE Bridge never saw have no known cost, so no profit is claimed for them.
- Buy-limit usage counts the purchases GE Bridge's snapshots observed: a reconnect can count one
  twice, a buy placed and collected between two snapshots is not seen, and each window runs four
  hours from observation, which can outlast the game's reset.
- Shared buy limits are curated only for Prayer potions (1–4 doses). Bonds and items with an
  unknown buy limit get no offer.
- Overnight ranks the proposed quantities using up to 14 historical nights and a 20% fill
  assumption.

## Contributing

This repository is a filtered mirror: development happens in a private repository that also
holds the author's own trade research, and each change is published here automatically once it
passes the checks under Develop. Issues are welcome. A pull request is read and, if taken, applied there
and arrives here with the next sync, so it is closed rather than merged.

## Licence and credits

The code is under the [MIT licence](LICENSE). Prices come from the OSRS Wiki real-time prices
API, a collaboration between the wiki and RuneLite. The API captures in `tests/fixtures/api/`
and the item pictures the pages load come from the OSRS Wiki and stay under the wiki's own
licence. The vendored htmx, idiomorph and uPlot scripts in `crates/ge-web/static/` keep
their own licences. This project is not affiliated with or endorsed by Jagex. Old School RuneScape is a
trademark of Jagex Ltd.
