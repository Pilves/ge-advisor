"""Read the latest sealed shared-market forecast for the research view."""

import os
import stat
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_BYTES = 64 * 1024
GRID_S = 1800
PositiveGP = Annotated[int, Field(gt=0, le=2**63 - 1)]


Probability = Annotated[float, Field(ge=0, le=1)]


class PriceLevels(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    item_id: Annotated[int, Field(gt=0, le=2**31 - 1)]
    reference_gp: Annotated[float, Field(gt=0, le=2**63 - 1)]
    low_p50_gp: PositiveGP
    low_p10_gp: PositiveGP


class PriceForecast(PriceLevels):
    drop_probability: Probability
    alert: bool


class EarlyWatch(PriceLevels):
    onset_probability: Probability
    onset_item_baseline: Probability


class Outlook(BaseModel):
    model_config = ConfigDict(strict=True)
    status: Literal["scored", "no_eligible_items"]
    issued_at: int
    as_of: int
    horizon_end: int
    eligible_items: Annotated[int, Field(ge=0)]
    early_watch: EarlyWatch | None = None
    rows: Annotated[list[PriceForecast], Field(max_length=10)]


def read_outlook(market_path: Path, now: int) -> Outlook | None:
    path = market_path.parent / "selloff-outlook.json"
    try:
        # The producer replaces one regular file atomically. Bound even a growing
        # file; an accidental FIFO or symlink cannot block the request or select another file.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            raw = source.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return None
        outlook = Outlook.model_validate_json(raw)
    except (OSError, ValidationError):
        return None
    if (
        outlook.as_of % GRID_S
        or outlook.horizon_end != outlook.as_of + GRID_S
        or not outlook.as_of - 300 <= outlook.issued_at <= outlook.as_of
        or not outlook.issued_at <= now < outlook.horizon_end
        or len({row.item_id for row in outlook.rows}) != len(outlook.rows)
        or any(row.low_p10_gp > row.low_p50_gp for row in outlook.rows)
        or (outlook.early_watch and outlook.early_watch.low_p10_gp > outlook.early_watch.low_p50_gp)
    ):
        return None
    if outlook.status == "no_eligible_items":
        return (
            outlook if not (outlook.rows or outlook.eligible_items or outlook.early_watch) else None
        )
    return outlook if 0 < len(outlook.rows) <= outlook.eligible_items else None


def next_check(now: int, outlook: Outlook | None) -> int:
    """The producer starts two minutes before each grid. Give it 15 seconds to publish."""
    boundary = (now // GRID_S + 1) * GRID_S
    publication = (outlook.horizon_end if outlook else boundary) - 105
    if publication > now:
        return publication if outlook else min(publication, now + 300)
    return min(now + 30, boundary)
