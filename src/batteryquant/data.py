"""Load raw price snapshots into one tidy hourly table, the same shape for every market.

Output columns of :func:`load_market`:

    market         'GB' or 'DE'
    delivery_date  local calendar date of delivery (datetime64, midnight)
    period         1-based hour index inside that delivery day (23, 24 or 25 per day)
    start_utc      start of the hour in UTC (tz-aware)
    local_hour     local clock hour of the start (0..23; repeats on the autumn clock change)
    price          price in the market's currency per MWh (negative values kept)

Time conventions (see docs/METHODS.md for evidence):

* GB IMRP: period p of IMRP_Date starts at UK local midnight + (p-1) hours. The publisher
  does not state this. It is inferred because this anchor maximises the correlation with
  Elexon system prices (UTC-stamped) among offsets of -2..+2 h, and the 23/25-period days
  fall exactly on the clock-change Sundays.
* DE-LU: Energy-Charts gives UTC start times. From 2025-10-01 the auction is 15-minute;
  we average the four quarter-hours to an hourly price so the battery model stays hourly.
"""
from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

MARKETS = {
    "GB": {"tz": "Europe/London", "currency": "GBP", "file": "gb_imrp_actuals.csv"},
    "DE": {"tz": "Europe/Berlin", "currency": "EUR", "file": "de_lu_day_ahead.csv"},
}


def _finish(df: pd.DataFrame, market: str) -> pd.DataFrame:
    tz = MARKETS[market]["tz"]
    local = df["start_utc"].dt.tz_convert(tz)
    df["local_hour"] = local.dt.hour
    df["market"] = market
    df = df.sort_values("start_utc").reset_index(drop=True)
    cols = ["market", "delivery_date", "period", "start_utc", "local_hour", "price"]
    return df[cols]


def load_gb(path: pathlib.Path | None = None) -> pd.DataFrame:
    path = path or RAW / MARKETS["GB"]["file"]
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "delivery_date": pd.to_datetime(raw["imrp_date"]),
        "period": raw["settlement_period"].astype(int),
        "price": raw["imrp_gbp_per_mwh"].astype(float),
    })
    midnight_utc = df["delivery_date"].dt.tz_localize("Europe/London").dt.tz_convert("UTC")
    df["start_utc"] = midnight_utc + pd.to_timedelta(df["period"] - 1, unit="h")
    return _finish(df, "GB")


def load_de(path: pathlib.Path | None = None) -> pd.DataFrame:
    path = path or RAW / MARKETS["DE"]["file"]
    raw = pd.read_csv(path)
    raw["start_utc"] = pd.to_datetime(raw["start_utc"], utc=True)
    raw = raw.dropna(subset=["eur_per_mwh"])
    hourly = raw.set_index("start_utc")["eur_per_mwh"].resample("1h").mean().dropna()
    df = hourly.rename("price").reset_index()
    local = df["start_utc"].dt.tz_convert("Europe/Berlin")
    df["delivery_date"] = local.dt.tz_localize(None).dt.normalize()
    df["period"] = df.groupby("delivery_date").cumcount() + 1
    return _finish(df, "DE")


def load_market(market: str) -> pd.DataFrame:
    market = market.upper()
    if market == "GB":
        return load_gb()
    if market == "DE":
        return load_de()
    raise ValueError(f"unknown market {market!r}")


def complete_days(df: pd.DataFrame) -> pd.DataFrame:
    """Keep delivery days whose hour count matches the local clock (23, 24 or 25)."""
    tz = MARKETS[df["market"].iloc[0]]["tz"]
    days = pd.Series(df["delivery_date"].unique())
    start = days.dt.tz_localize(tz)
    nxt = (days + pd.Timedelta(days=1)).dt.tz_localize(tz)
    expected = (nxt - start) / pd.Timedelta(hours=1)
    expected = pd.Series(expected.values, index=days.values)
    counts = df.groupby("delivery_date").size()
    ok = counts.index[counts.values == expected.reindex(counts.index).values]
    return df[df["delivery_date"].isin(ok)].reset_index(drop=True)


def load_gb_exogenous(raw_dir: pathlib.Path | None = None) -> pd.DataFrame:
    """Elexon national wind forecast for each GB delivery day, as known on D-1 morning.

    The fetch script asked the BMRS WINDFOR history endpoint for the latest publication
    at or before 08:00 UTC on D-1 (before both GB day-ahead auctions close). Rows carry
    the publisher's explicit UTC publish time; this loader re-checks that every row was
    published before 08:00 UTC on the day before delivery and fails loudly otherwise.

    Returns columns: delivery_date, local_hour, start_utc, wind_fc (MW, hourly).
    WINDFOR is hourly; the hour starting at start_utc is used as is.

    Why not NESO's "Historic Day Ahead Wind Forecasts"? That archive stores, for many days
    from late 2025 and all days from 2026-05-30, a forecast issued on the delivery day or
    even after it, which leaks information. See docs/METHODS.md.
    """
    raw_dir = raw_dir or RAW
    r = pd.read_csv(raw_dir / "gb_elexon_forecasts_d1_0800utc.csv")
    r = r[r["series"] == "wind"].copy()
    pub = pd.to_datetime(r["publish_utc"], utc=True)
    r["start_utc"] = pd.to_datetime(r["start_utc"], utc=True)
    local_start = r["start_utc"].dt.tz_convert("Europe/London")
    delivery = local_start.dt.tz_localize(None).dt.normalize()
    if r.empty or pub.isna().any() or delivery.isna().any():
        raise ValueError("missing wind publication or start time")
    if not delivery.eq(pd.to_datetime(r["delivery_date"])).all():
        raise ValueError("wind delivery_date disagrees with the UK start time")
    # Derive D from the actual delivery instant. A mislabelled date cannot extend the cutoff.
    cutoff = delivery.dt.tz_localize("UTC") - pd.Timedelta(hours=16)
    if (pub > cutoff).any():
        raise ValueError("found a wind forecast published after 08:00 UTC on D-1")
    if r["start_utc"].duplicated().any():
        raise ValueError("duplicate hourly wind forecast in latest-issue snapshot")
    out = pd.DataFrame({"start_utc": r["start_utc"].to_numpy(), "wind_fc": r["mw"].to_numpy(dtype=float)})
    out["start_utc"] = pd.to_datetime(out["start_utc"], utc=True)
    local = out["start_utc"].dt.tz_convert("Europe/London")
    out["delivery_date"] = local.dt.tz_localize(None).dt.normalize()
    out["local_hour"] = local.dt.hour
    return out.sort_values("start_utc").reset_index(drop=True)
