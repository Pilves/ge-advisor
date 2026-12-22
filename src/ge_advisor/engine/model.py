"""Engine data contract: plain frozen dataclasses in, Candidates out. No I/O here or in any engine
module; the screener loads these from the DB."""

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Bucket:
    """One item's 5m or 1h bucket. An average is None exactly when its volume is 0."""

    ts: int
    avg_high: float | None
    high_vol: int
    avg_low: float | None
    low_vol: int


@dataclass(frozen=True)
class ItemData:
    item_id: int
    name: str
    buy_limit: int | None  # None for ~518 items /mapping doesn't give a limit for
    exempt: bool  # tax-exempt
    # The K usable 5m bucket starts considered (suspect buckets already excluded), ascending.
    # `recent` holds this item's rows among them; a ts with no row means the item didn't trade.
    recent_ts: Sequence[int]
    recent: Sequence[Bucket]
    # Units recorded bought in the trailing 4 h plus unfilled commitments from open buys.
    limit_used: int = 0
    # 1h buckets since max(MODEL_EPOCH, now - baseline_days), suspect buckets excluded, ascending.
    # Empty during stage 1 (prefilter); filled for survivors.
    baseline: Sequence[Bucket] = ()
    # Known, non-suspect hourly buckets; None for callers without coverage metadata.
    baseline_ts: frozenset[int] | None = None
    # /latest snapshot: (high, high_time, low, low_time), any element may be None.
    latest: tuple[int | None, int | None, int | None, int | None] | None = None
    # Calibrated per-item (per liquidity tier) overrides of Params.capture / Params.kappa (M5).
    # None means use the Params prior.
    capture: float | None = None
    kappa: float | None = None
    members: bool = False
    active_buy: bool = False  # a pending logged or freshly observed buy for this item
    held_inventory: bool = False  # Unsold GE inventory GE Bridge observed.
    buy_limit_group: int | None = None  # Verified variants sharing one buy allowance.
    # Latest time existing observed purchases clear if no further purchases occur.
    limit_reset_at: int | None = None


@dataclass(frozen=True)
class Params:
    """Model knobs. A mode (session/overnight) is a Params instance, not a code path.
    Every gp threshold is a fraction of bankroll or liquid, never absolute gp."""

    horizon_h: float = 2.0  # session: 1-3 h
    reaction_minutes: float = 5.0  # Combined human delay per buy/sell round trip, session only.
    k_recent: int = 12  # usable 5m buckets in the recent window (~1 h)
    baseline_days: float = 14.0
    min_history_days: float = 7.0
    two_sided_share: float = 0.75  # both sides traded in >= this share of the K buckets
    z_max: float = 4.0  # |recent median mid - baseline median mid| <= z_max * robust sigma(mid)
    vol_spike_max: float = 5.0  # recent hourly volume <= this x baseline median hourly volume
    spread_spike_max: float = 3.0  # recent median spread <= this x baseline median spread
    capture: float = 0.05  # owner's prior share of crossing volume; calibrated per tier in M5
    kappa: float = 1.0  # realised/predicted unit-profit ratio; calibrated per tier in M5
    # Priors that calibration shrinks toward, per liquidity band (thin, mid, deep hourly volume).
    # Capture was measured at about 0.2 at the quote (research r1); kappa 0 means use `kappa`.
    capture_prior_thin: float = 0.2
    capture_prior_mid: float = 0.2
    capture_prior_deep: float = 0.2
    kappa_prior_thin: float = 0.0
    kappa_prior_mid: float = 0.0
    kappa_prior_deep: float = 0.0
    # Share of the quoted margin fills keep, per band (R9 s04, 60 min after the fill). Scales the
    # displayed profit only, never the ranking; the owner's own round trips refine it (lead.py).
    retained_share_thin: float = 0.80
    retained_share_mid: float = 0.69
    retained_share_deep: float = 0.53
    slots: int = 8  # GE offer slots (members 8, F2P 3)
    members: bool = True  # False restricts suggestions to free-to-play items and at most 3 slots.
    # Skip quotes whose after-tax profit per unit is below this many gp (owner: "no 1gp profits").
    # A price-grid floor, not a capital threshold: 3 gp survives a 1 gp overcut on each side.
    min_unit_profit: int = 3
    # Open offers and positions (M3).
    overcut_share: float = 0.5  # share of post-placement 5m buckets trading beyond our quote
    # Cut a position when selling now loses >= this x its cost. 1 turns the loss cut off: in r12
    # (s13, s14) cutting at 5-15% lost more than holding to break-even with the 48 h limit as the
    # exit, in the replay and over 49 days of hourly data, for every item tier under 10M gp.
    cut_loss_fraction: float = 1.0
    max_hold_h: float = 48.0  # ...or when it has been held this long
    # Overnight (M4); ignored in session mode.
    overnight_horizon_h: int = 8  # whole hours, matching hourly comparable windows
    comparable_days: int = 14  # how many past nights the overnight rule backtests
    play_start_h: int = 18  # usual play hours in display_tz, when overnight buys are sold
    play_end_h: int = 23
    # Flip now: minimum after-tax unit profit as a share of the bid. R4: the owner's real offers
    # under 1% lost, 1-5% made most of the profit; with resting sells the 1% floor beat 5%.
    min_margin_fraction: float = 0.01
    # Volume flips: recent volume per hour on each side must be this multiple of the full order.
    volume_flip_turnover: float = 3.0
    # ...and the thinner side must trade at least this many units per hour, so a one-unit order
    # of an expensive, thinly traded item cannot pass on turnover alone.
    volume_flip_min_units_h: float = 1000.0
    # ...and rows under this after-tax margin, as a share of the bid, are hidden (R4).
    volume_flip_min_margin: float = 0.01
    # Overnight: bid this share below the evening's median instant-sell price (R3).
    overnight_depth: float = 0.05
    # The bid placement test (engine/placement.py, DECISIONS 130): liquid Buy now rows rotate
    # their bid between +1 gp, join and 25 bp under. Off: every row bids +1 gp.
    bid_experiment: bool = False
    # Flip now: weight of the last hour's pace in each side's expected units this session; the
    # rest is the item's median hourly units over the baseline (fill.flow_blend, R20 §4.1). 1 is
    # the last hour alone. R25 replay with joining on (357 decision times, 30M over 8 slots): 0.5
    # over 1 gained +0.6K to +19.0K per 2 h session on TRAIN and -3.3K to +9.9K on TEST in the
    # touch and queue (theta 2) fill models, no cell 2 SE below zero; 0.25 was as good, 0.5
    # the steadier (rule fixed in advance). R2's pessimistic 0.2 model: -6K.
    trailing_flow_weight: float = 0.5
    # Flip now ranking (engine program, r50 V1). 0 ranks by expected profit this session
    # (rank_ep). A positive number ranks by rank_ep per expected hour the offer holds its slot,
    # rank_ep / max(this, cycle_h): an order far beyond its sell flow scores the same rank_ep as one
    # sized to it but holds the slot, cash and family for hours. The floor limits the credit a very
    # short estimated cycle gets, where cycle_h is least reliable.
    rank_hold_floor_h: float = 0.5
    # Flip now bid life in minutes (r68 P1): the owner cancels an empty bid after a median 7 min
    # (r65 D2), not after the session's half that `max_order.handoff` plans the buy over. 0 keeps
    # that half. A positive number plans the buy over this many minutes in whole five-minute
    # buckets (at least one), times the slot by it (size_numbers), and calls a session bid that has
    # rested this long without a fill in the last FILLING_S to be cancelled (verdict life_over).
    # Overnight and running placement test bids keep their own clocks. While it is set the ML
    # ranker is not consulted: its inputs (E_buy and the rest) were fitted on the half-session
    # window.
    bid_life_min: float = 0.0
    # The hold clock (r68 P3; r65 D3: margin on cost falls with hold time). Units held at least
    # hold_market_h hours list at the 15-min price (the ask quoted with their buy no longer counts),
    # and a resting sell above it is lowered to it without waiting SELL_PATIENCE_S; both keep the
    # break-even floor. Held at least hold_dump_h hours, they list at the 15-min price with the
    # floor dropped. Without a 15-min price, today's calls. 0 turns a step off. max_hold_h's cut
    # stays the hard exit.
    hold_market_h: float = 0.0
    hold_dump_h: float = 0.0
    # While logged in, Buy now also skips items carried at least this many hours (as it does
    # logged out, and as the replays assume). 0 off.
    hold_no_rebuy_h: float = 0.0
    # Bank and relist (research r35, bank-relist-protocol; its paper trial grades 2026-12-15). Off:
    # today's calls. On, a resting sell no buyer has paid for SELL_PATIENCE_S is cancelled and its
    # rest kept off the GE, so the slot goes to the next pick, where today it is lowered or held at
    # break-even. The units list at that ask again once buyers pay it (verdict.relist_call), one
    # lot at a time, and come off again if a relist has not sold in RELIST_WINDOW_S. Cuts keep
    # their own rule.
    bank_relist: bool = False


# Overnight runs the overnight rule (engine/overnight_rule.py) on these defaults.
OVERNIGHT_DEFAULTS = Params(
    baseline_days=15.0,  # > comparable_days, so every backtest night is covered
    horizon_h=8.0,
)


@dataclass(frozen=True)
class UpdateWindow:
    """Weekly game update, scheduled by Jagex in UK time."""

    weekday: int = 2  # Monday=0, so Wednesday
    start: str = "11:00"  # local time in `tz`
    duration_h: float = 4.0
    tz: str = "Europe/London"


@dataclass(frozen=True)
class Context:
    now: int  # unix seconds; the engine never reads the clock
    bankroll: int  # capital at cost: opening liquid + deposits - withdrawals + realised P&L
    liquid: int  # bankroll - open buys at cost - inventory at cost
    display_tz: str = "Europe/Tallinn"  # time-of-day profile hours
    update_window: UpdateWindow = field(default_factory=UpdateWindow)
    # GE slots the plan fills; the plan splits `liquid` evenly across them. None means
    # Params.slots (capped at 3 for free-to-play).
    slots: int | None = None


@dataclass(frozen=True)
class Candidate:
    item_id: int
    name: str
    passed: bool  # survived every filter and the EP threshold
    reasons: tuple[str, ...]  # why it failed (empty if passed)
    flags: tuple[str, ...]  # risk/data warnings shown even when passed
    bid: int | None = None
    ask: int | None = None
    unit_profit: int | None = None  # ask - tax(ask) - bid
    qty: int = 0  # Actual order quantity; modeled completion is separate from this commitment.
    capital_tied: int = 0  # bid x qty: what the GE reserves when the lot is placed
    ep: float = 0.0  # expected profit over the horizon, after kappa and the risk penalty
    ep_per_capital: float = 0.0  # ep / capital_tied
    t_roundtrip_h: float | None = None  # one buy->sell cycle of the lot
    selected: bool = False  # chosen within capital, slots, risk and shared-family constraints
    # Every input to EP, for the "show the numbers" requirement (name -> value).
    # Scalars, plus short display strings for compound values (e.g. the overnight bid grid).
    numbers: dict[str, float | int | str | None] = field(default_factory=dict)
    buy_limit_group: int | None = None
