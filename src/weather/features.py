"""Weather and holiday features for each flight (Step 2, D-019).

``weather_features(flights, weather_hourly)``
    Origin and destination weather at the cutoff. For each flight, the row of
    ``weather_hourly`` with the latest ``hour_end_utc`` <= ``cutoff_ts`` (that is,
    ``cutoff_ts`` floored to the hour) is used. Every value in that row comes from
    reports at or before ``hour_end_utc`` (D-015), so nothing after the cutoff is
    used. 3h totals use that hour and the two before it.

``holiday_features(flight_date)``
    Days to the nearest US federal holiday and a travel-window flag. Calendar only.

Both return a frame with the same index and row order as their input (D-019 item 7)
and with the dtypes of ``src.schemas.FEATURES``. ``src/build_features.py`` joins them.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

import holidays
import numpy as np
import pandas as pd

from src import schemas as S

HOUR = pd.Timedelta(hours=1)
VALUE_COLUMNS = [c.name for c in S.WEATHER_VALUE_COLUMNS]
WINDOW_HOURS = 3
NS_PER_HOUR = 3_600_000_000_000

HOLIDAY_YEARS = range(2023, 2028)  # one year either side of the data, so "nearest" is always defined
THANKSGIVING = "Thanksgiving Day"
THANKSGIVING_WINDOW = (-2, 4)      # Tuesday before to Monday after (days from Thanksgiving)
YEAR_END_START = (12, 20)          # Dec 20 ...
YEAR_END_END = (1, 3)              # ... to Jan 3, inclusive


def feature_columns(prefix: str) -> List[str]:
    """The ``FEATURES`` columns of one weather block, in schema order."""
    return [c.name for c in S._wx_feature_block(prefix)]


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------

def _check_contiguous(wh: pd.DataFrame) -> None:
    """Rows of each airport are consecutive hours, so "previous row" means "previous hour"."""
    same = wh["airport"].eq(wh["airport"].shift())
    step = wh["hour_end_utc"].diff()
    bad = same & step.ne(HOUR)
    if bad.any():
        first = wh.loc[bad.idxmax(), ["airport", "hour_end_utc"]].tolist()
        raise ValueError(f"weather_hourly is not one row per consecutive hour (first break at {first})")


def hourly_table(weather_hourly: pd.DataFrame) -> pd.DataFrame:
    """``weather_hourly`` -> one row per airport-hour with the feature values (no prefix).

    Wind direction becomes sin/cos (D-019 item 5). ``precip_3h_mm`` and
    ``snow_hours_3h`` cover this hour and the two before it at the same airport,
    and are NaN if any of the three is missing (D-019 item 2).
    """
    wh = S.validate(weather_hourly, S.WEATHER_HOURLY)
    _check_contiguous(wh)
    t = pd.DataFrame({"airport": wh["airport"], "hour_end_utc": wh["hour_end_utc"]})
    for name in VALUE_COLUMNS:
        if name == "wind_dir_deg":
            rad = np.deg2rad(wh["wind_dir_deg"].to_numpy(dtype="float64"))
            t["wind_dir_sin"] = np.sin(rad)
            t["wind_dir_cos"] = np.cos(rad)
        else:
            t[name] = wh[name]

    for out, source in (("precip_3h_mm", wh["precip_mm"]),
                        ("snow_hours_3h", wh["wx_snow"].astype("float64"))):
        g = source.groupby(wh["airport"], sort=False)
        total = source.copy()
        for k in range(1, WINDOW_HOURS):
            total = total + g.shift(k)  # NaN at an airport's first hours and wherever a value is missing
        t[out] = total
    t["snow_hours_3h"] = t["snow_hours_3h"].round().astype("Int8")
    t["wx_missing"] = wh["wx_missing"]
    return t.reset_index(drop=True)


def _epoch_hours(ts: pd.Series) -> np.ndarray:
    """Whole hours since 1970-01-01 UTC (inputs are on the hour)."""
    return ts.astype("int64").to_numpy() // NS_PER_HOUR


def _row_positions(table: pd.DataFrame, airport: pd.Series, hour: pd.Series) -> np.ndarray:
    """Position in ``table`` of each (airport, hour), or -1 if there is no such row."""
    codes = {a: i for i, a in enumerate(sorted(table["airport"].unique()))}
    hours_t = _epoch_hours(table["hour_end_utc"])
    key_t = table["airport"].map(codes).to_numpy("int64") * 10**7 + hours_t
    a = airport.map(codes)
    known = a.notna().to_numpy()
    hours_f = _epoch_hours(hour)
    key_f = np.where(known, a.fillna(-1).to_numpy("int64") * 10**7 + hours_f, -1)
    pos = pd.Index(key_t).get_indexer(key_f)
    pos[~known] = -1
    return pos


def _take(table: pd.DataFrame, pos: np.ndarray, index: pd.Index, prefix: str) -> pd.DataFrame:
    """Rows of ``table`` at ``pos`` (-1 -> all values missing), columns renamed with ``prefix``."""
    out = {}
    for name in [c for c in table.columns if c not in ("airport", "hour_end_utc", "wx_missing")]:
        arr = pd.array(table[name])
        out[f"{prefix}_{name}"] = pd.Series(arr.take(pos, allow_fill=True), index=index)
    return pd.DataFrame(out, index=index)


def _cast(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    cols = S._wx_feature_block(prefix)
    return pd.DataFrame({c.name: df[c.name].astype(c.dtype) for c in cols}, index=df.index)


def weather_features(flights: pd.DataFrame, weather_hourly: pd.DataFrame) -> pd.DataFrame:
    """Origin and destination weather blocks of ``FEATURES`` for each flight (D-019).

    Reads only ``origin``, ``dest`` and ``cutoff_ts`` of ``flights``. Returns the
    origin block then the destination block, with the index and row order of ``flights``.
    """
    table = hourly_table(weather_hourly)
    covered_airports = set(table["airport"].unique())
    unknown = sorted(set(flights["origin"].unique()) - covered_airports)
    if unknown:
        raise ValueError(f"origins without weather: {unknown}")

    hour = flights["cutoff_ts"].dt.floor("h")
    wx_missing = table["wx_missing"].to_numpy(dtype=bool)
    blocks = []

    pos = _row_positions(table, flights["origin"], hour)
    origin = _take(table, pos, flights.index, "origin")
    origin["origin_wx_missing"] = (pos < 0) | np.where(pos >= 0, wx_missing[pos.clip(0)], True)
    blocks.append(_cast(origin, "origin"))

    covered = flights["dest"].isin(covered_airports).to_numpy()
    pos = _row_positions(table, flights["dest"], hour)
    pos[~covered] = -1
    dest = _take(table, pos, flights.index, "dest")
    dest["dest_wx_covered"] = covered
    dest["dest_wx_missing"] = covered & ((pos < 0) | np.where(pos >= 0, wx_missing[pos.clip(0)], True))
    blocks.append(_cast(dest, "dest"))

    return pd.concat(blocks, axis=1)


# ---------------------------------------------------------------------------
# Holidays
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _holidays() -> Tuple[np.ndarray, np.ndarray]:
    """(sorted holiday dates, Thanksgiving dates). Actual dates only; "(observed)" days are left out."""
    cal = holidays.US(years=HOLIDAY_YEARS)
    days = sorted(d for d, name in cal.items() if "observed" not in name.lower())
    thanks = sorted(d for d, name in cal.items() if name == THANKSGIVING)
    return np.array(days, dtype="datetime64[D]"), np.array(thanks, dtype="datetime64[D]")


def _days_to_holiday(dates: np.ndarray) -> np.ndarray:
    hol, _ = _holidays()
    if dates.min() < hol[0] or dates.max() > hol[-1]:
        raise ValueError(f"dates outside the holiday calendar {hol[0]} .. {hol[-1]}")
    i = np.searchsorted(hol, dates, side="left")          # hol[i] >= date
    ahead = (hol[i] - dates).astype("int64")               # >= 0
    behind = (dates - hol[np.maximum(i - 1, 0)]).astype("int64")
    behind = np.where(i == 0, np.iinfo("int64").max, behind)
    return np.where(ahead <= behind, ahead, -behind)       # a tie goes to the holiday ahead


def _in_window(dates: np.ndarray) -> np.ndarray:
    _, thanks = _holidays()
    d = pd.DatetimeIndex(dates)
    md = d.month * 100 + d.day
    year_end = (md >= YEAR_END_START[0] * 100 + YEAR_END_START[1]) | (md <= YEAR_END_END[0] * 100 + YEAR_END_END[1])
    lo, hi = THANKSGIVING_WINDOW
    thanksgiving = np.zeros(len(dates), dtype=bool)
    for t in thanks:
        thanksgiving |= (dates >= t + np.timedelta64(lo, "D")) & (dates <= t + np.timedelta64(hi, "D"))
    return np.asarray(year_end) | thanksgiving


def holiday_features(flight_date: pd.Series) -> pd.DataFrame:
    """``days_to_holiday`` and ``holiday_window`` for each flight date (D-019 item 6).

    ``days_to_holiday`` is signed: positive when the nearest holiday is ahead, 0 on
    the holiday. Computed once per distinct date, then mapped back; the index and
    row order of ``flight_date`` are kept.
    """
    dates = pd.to_datetime(flight_date).dt.normalize()
    uniq = np.sort(dates.unique().to_numpy().astype("datetime64[D]")) if len(dates) else np.array([], "datetime64[D]")
    if len(uniq):
        per_day = pd.DataFrame({"days_to_holiday": _days_to_holiday(uniq), "holiday_window": _in_window(uniq)},
                               index=pd.DatetimeIndex(uniq))
    else:
        per_day = pd.DataFrame({"days_to_holiday": [], "holiday_window": []}, index=pd.DatetimeIndex([]))
    out = per_day.reindex(pd.DatetimeIndex(dates))
    out.index = flight_date.index
    return pd.DataFrame({
        "days_to_holiday": out["days_to_holiday"].astype("Int16"),
        "holiday_window": out["holiday_window"].astype("boolean"),
    }, index=flight_date.index)
