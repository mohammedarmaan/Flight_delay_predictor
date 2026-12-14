"""Tests for src/mining/transactions.py (Step 3, D-022)."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src import schemas as S
from src.mining import transactions as TX
from test_weather_features import T0, _hourly, _set_missing

DEP_H = 10            # default scheduled departure: T0 + 10h (ATL), arrival T0 + 12h (ORD)
ARR_H = 12


# --- builders ----------------------------------------------------------------

def _calm(n_hours=48, airports=("ATL", "ORD")):
    """Weather with no item anywhere: no flags, good visibility, light wind, no gust."""
    wh = _hourly(n_hours, airports)
    for flag in ("wx_rain", "wx_snow", "wx_thunder", "wx_fog", "wx_freezing"):
        wh[flag] = pd.array([False] * len(wh), dtype="boolean")
    wh["visibility_km"] = 16.09
    wh["wind_speed_ms"] = 2.0
    wh["wind_gust_ms"] = np.nan
    return wh


def _set(wh, airport, hour, **values):
    wh = wh.copy()
    m = (wh["airport"] == airport) & (wh["hour_end_utc"] == T0 + pd.Timedelta(hours=hour))
    assert m.sum() == 1
    for k, v in values.items():
        wh.loc[m, k] = v
    return wh


def _flight(**kw):
    dep = T0 + pd.Timedelta(hours=kw.pop("dep_h", DEP_H))
    row = {"carrier": "AA", "origin": "ATL", "dest": "ORD", "sched_dep_utc": dep,
           "sched_arr_utc": dep + pd.Timedelta(hours=ARR_H - DEP_H), "arr_delay_min": 30.0, "arr_del15": 1,
           "causes": (30.0, 0.0, 0.0, 0.0, 0.0), "dep_hour_local": 9, "distance_mi": 600.0,
           "prev_leg_status": "arrived_on_time", "flight_date": dep.tz_localize(None).normalize()}
    row.update(kw)
    return row


def _frames(rows):
    """(flights_clean, features) with the columns build_transactions reads, aligned and sorted."""
    recs = []
    for i, r in enumerate(rows):
        r = dict(r)
        causes = r.pop("causes")
        r.update(dict(zip(TX.CAUSE_COLUMNS, causes)))
        r.setdefault("flight_number", i + 1)
        recs.append(r)
    df = pd.DataFrame(recs)
    dtypes = {c.name: c.dtype for c in S.FLIGHTS_CLEAN.columns}
    dtypes.update({"dep_hour_local": "Int8", "prev_leg_status": "string"})
    df = df.astype({c: dtypes[c] for c in df.columns})
    df = df.sort_values(list(S.FLIGHTS_CLEAN.sort_by), kind="mergesort", ignore_index=True)
    return df[TX.FLIGHTS_CLEAN_COLUMNS], df[TX.FEATURES_COLUMNS]


def _build(rows, wh=None):
    fc, ft = _frames(rows)
    return TX.build_transactions(fc, ft, _calm() if wh is None else wh)


def _items(rows, wh=None):
    return [list(x) for x in _build(rows, wh)[0]["items"]]


def _one(wh=None, **kw):
    return _items([_flight(**kw)], wh)[0]


def _wx(items):
    return sorted(i for i in items if i.split("=")[0] in ("Wx", "Wind", "DestWx", "DestWind"))


# --- transactions: one per delayed flight -------------------------------------

def test_one_transaction_per_delayed_flight_and_schema_valid():
    rows = [_flight(dep_h=h, arr_del15=int(h % 2 == 0), arr_delay_min=30.0 if h % 2 == 0 else 5.0,
                    flight_number=h) for h in range(2, 20)]
    tx, stats = _build(rows)
    assert len(tx) == stats["transactions"] == stats["delayed"] == 9
    assert stats["flights"] == 18
    assert sorted(tx["flight_number"].tolist()) == list(range(2, 20, 2))
    assert list(tx.columns) == S.TRANSACTIONS.names
    S.validate(tx, S.TRANSACTIONS)


def test_default_flight_items():
    assert _one() == ["Carrier=AA", "DepHour=Morning", "Dist=Medium", "Origin=ATL", "Season=Spring"]


def test_items_are_sorted_unique_and_hold_no_consequents():
    wh = _set(_calm(), "ATL", DEP_H, wx_snow=True, wx_rain=True, wx_thunder=True, visibility_km=1.0,
              wind_speed_ms=12.0)
    wh = _set(wh, "ORD", ARR_H, wx_snow=True, wx_rain=True, wx_thunder=True, visibility_km=1.0, wind_gust_ms=20.0)
    items = _one(wh, prev_leg_status="not_departed")
    assert items == sorted(set(items))
    assert len(items) == 5 + 5 + 5 + 1
    assert not any(i.startswith(("Cause=", "Severity=")) for i in items)


def test_rejects_features_not_aligned_with_flights_clean():
    fc, ft = _frames([_flight(dep_h=5), _flight(dep_h=6)])
    with pytest.raises(ValueError, match="key column"):
        TX.build_transactions(fc, ft.iloc[::-1].reset_index(drop=True), _calm())
    with pytest.raises(ValueError, match="rows"):
        TX.build_transactions(fc, ft.iloc[:1], _calm())


def test_deterministic_and_hash_sees_items():
    rows = [_flight(dep_h=h, flight_number=h, prev_leg_status="arrived_late" if h % 3 else "no_prev_leg")
            for h in range(3, 30)]
    wh = _set(_calm(), "ATL", 7, wx_snow=True)
    a, _ = _build(rows, wh)
    b, _ = _build(rows, wh)
    pd.testing.assert_frame_equal(a, b)
    assert TX.transactions_hash(a) == TX.transactions_hash(b)
    c, _ = _build(rows, _calm())
    assert TX.transactions_hash(a) != TX.transactions_hash(c)


# --- cause (D-022 item 2) -----------------------------------------------------

@pytest.mark.parametrize("i", range(5))
def test_single_largest_cause_wins(i):
    causes = [5.0] * 5
    causes[i] = 40.0
    tx, stats = _build([_flight(causes=tuple(causes))])
    assert tx["cause"].iloc[0] == f"Cause={TX.CAUSE_LABELS[i]}"
    assert stats["ties"] == 0


TIE_SETS = [s for k in range(2, 6) for s in combinations(range(5), k)]


@pytest.mark.parametrize("tied", TIE_SETS)
def test_every_tie_goes_to_the_first_in_bts_order(tied):
    causes = [3.0] * 5
    for i in tied:
        causes[i] = 20.0
    tx, stats = _build([_flight(causes=tuple(causes))])
    assert tx["cause"].iloc[0] == f"Cause={TX.CAUSE_LABELS[min(tied)]}"
    assert stats["ties"] == 1


def test_unknown_cause_when_all_null_or_all_zero():
    rows = [_flight(causes=(np.nan,) * 5, flight_number=1),
            _flight(causes=(0.0,) * 5, flight_number=2),
            _flight(causes=(np.nan, 0.0, 0.0, np.nan, 25.0), flight_number=3)]   # partly null, one positive
    tx, stats = _build(rows)
    assert tx.set_index("flight_number")["cause"].to_dict() == {1: "Cause=Unknown", 2: "Cause=Unknown",
                                                               3: "Cause=LateAircraft"}
    assert (stats["unknown_null"], stats["unknown_zero"], stats["ties"]) == (1, 1, 0)
    assert stats["transactions"] == stats["delayed"] == 3                            # Unknown rows are kept


# --- severity (D-022 item 3) --------------------------------------------------

@pytest.mark.parametrize("delay,band", [(15.0, "15-60"), (59.0, "15-60"), (60.0, "60-180"), (179.0, "60-180"),
                                        (180.0, "180+"), (1500.0, "180+")])
def test_severity_edges_go_to_the_higher_band(delay, band):
    assert TX.severity(pd.Series([delay])).iloc[0] == f"Severity={band}"


def test_severity_rejects_a_delay_under_15():
    with pytest.raises(ValueError, match=">= 15"):
        TX.severity(pd.Series([30.0, 14.0]))


# --- schedule and route bins (D-022 item 4) ----------------------------------

@pytest.mark.parametrize("month,season", [(12, "Winter"), (1, "Winter"), (2, "Winter"), (3, "Spring"), (4, "Spring"),
                                          (5, "Spring"), (6, "Summer"), (7, "Summer"), (8, "Summer"), (9, "Fall"),
                                          (10, "Fall"), (11, "Fall")])
def test_meteorological_season_from_flight_date(month, season):
    d = pd.Series(pd.to_datetime([f"2025-{month:02d}-01", f"2025-{month:02d}-28"]))
    assert TX.season_item(d).tolist() == [f"Season={season}"] * 2


def test_dep_hour_bins_and_edges():
    got = dict(zip(range(24), TX.dep_hour_item(pd.Series(range(24), dtype="Int8"))))
    expected = {h: "Night" for h in (22, 23, 0, 1, 2, 3, 4)}
    expected.update({h: "Morning" for h in range(5, 12)})
    expected.update({h: "Afternoon" for h in range(12, 17)})
    expected.update({h: "Evening" for h in range(17, 22)})
    assert got == {h: f"DepHour={v}" for h, v in expected.items()}


def test_distance_bin_edges():
    got = TX.dist_item(pd.Series([31.0, 499.0, 500.0, 1499.0, 1500.0, 4983.0])).tolist()
    assert got == ["Dist=Short", "Dist=Short", "Dist=Medium", "Dist=Medium", "Dist=Long", "Dist=Long"]


# --- weather items (D-022 item 5) --------------------------------------------

@pytest.mark.parametrize("flag,item", [("wx_snow", "Wx=Snow"), ("wx_rain", "Wx=Rain"), ("wx_thunder", "Wx=Thunder")])
def test_weather_flags(flag, item):
    assert _wx(_one(_set(_calm(), "ATL", DEP_H, **{flag: True}))) == [item]
    assert _wx(_one(_set(_calm(), "ORD", ARR_H, **{flag: True}))) == ["Dest" + item]


def test_fog_and_freezing_add_no_item():
    wh = _set(_calm(), "ATL", DEP_H, wx_fog=True, wx_freezing=True)
    assert _wx(_one(wh)) == []


@pytest.mark.parametrize("vis,low", [(4.0, True), (4.79, True), (4.8, False), (4.828, False), (16.09, False)])
def test_low_visibility_threshold(vis, low):
    assert _wx(_one(_set(_calm(), "ATL", DEP_H, visibility_km=vis))) == (["Wx=LowVis"] if low else [])
    assert _wx(_one(_set(_calm(), "ORD", ARR_H, visibility_km=vis))) == (["DestWx=LowVis"] if low else [])


@pytest.mark.parametrize("speed,gust,high", [
    (10.3, np.nan, True), (9.8, np.nan, False),     # sustained 20 kt is stored as 10.3
    (5.0, 15.4, True), (5.0, 14.9, False),          # gust 30 kt is stored as 15.4
    (5.0, np.nan, False),                           # missing gust = no gust
    (np.nan, np.nan, False), (np.nan, 16.0, True),
])
def test_wind_thresholds_and_missing_gust(speed, gust, high):
    wh = _set(_calm(), "ATL", DEP_H, wind_speed_ms=speed, wind_gust_ms=gust)
    assert _wx(_one(wh)) == (["Wind=High"] if high else [])
    wh = _set(_calm(), "ORD", ARR_H, wind_speed_ms=speed, wind_gust_ms=gust)
    assert _wx(_one(wh)) == (["DestWind=High"] if high else [])


def test_missing_weather_hour_adds_no_items_and_is_counted():
    wh = _set(_calm(), "ATL", DEP_H, wx_snow=True, visibility_km=1.0)
    wh = _set_missing(wh, "ATL", T0 + pd.Timedelta(hours=DEP_H))
    wh = _set(wh, "ORD", ARR_H, wx_thunder=True)
    wh = _set_missing(wh, "ORD", T0 + pd.Timedelta(hours=ARR_H))
    tx, stats = _build([_flight()], wh)
    assert _wx(tx["items"].iloc[0]) == []
    assert (stats["origin_wx_missing"], stats["dest_wx_missing"], stats["dest_not_covered"]) == (1, 1, 0)


def test_uncovered_destination_adds_no_dest_items_and_is_counted():
    wh = _set(_calm(), "ORD", ARR_H, wx_thunder=True)
    tx, stats = _build([_flight(dest="BOS")], wh)
    assert _wx(tx["items"].iloc[0]) == []
    assert (stats["dest_not_covered"], stats["dest_wx_missing"]) == (1, 0)


def test_weather_after_the_scheduled_hour_is_off_limits_too():
    """Origin uses the hour at or before the scheduled departure: the cutoff hour and the next hour do not count."""
    assert _wx(_one(_set(_calm(), "ATL", DEP_H, wx_snow=True), dep_h=DEP_H + 0.5)) == ["Wx=Snow"]   # floored
    assert _wx(_one(_set(_calm(), "ATL", DEP_H - 2, wx_snow=True))) == []                         # cutoff hour
    assert _wx(_one(_set(_calm(), "ATL", DEP_H + 1, wx_snow=True))) == []                         # one hour later
    assert _wx(_one(_set(_calm(), "ORD", ARR_H + 1, wx_snow=True))) == []


def test_destination_weather_is_taken_at_the_scheduled_arrival():
    assert _wx(_one(_set(_calm(), "ORD", DEP_H, wx_thunder=True))) == []                          # dest at departure
    assert _wx(_one(_set(_calm(), "ATL", ARR_H, wx_thunder=True))) == []                          # origin at arrival
    assert _wx(_one(_set(_calm(), "ORD", ARR_H, wx_thunder=True))) == ["DestWx=Thunder"]


# --- previous leg (D-022 item 6) ----------------------------------------------

@pytest.mark.parametrize("status,item", [("arrived_late", "PrevLeg=Late"), ("in_air_dep_late", "PrevLeg=Late"),
                                         ("not_departed", "PrevLeg=NotDeparted"), ("arrived_on_time", None),
                                         ("in_air_dep_on_time", None), ("no_prev_leg", None)])
def test_previous_leg_items(status, item):
    assert set(S.PREV_LEG_STATUSES) >= {status}
    prev = [i for i in _one(prev_leg_status=status) if i.startswith("PrevLeg=")]
    assert prev == ([item] if item else [])


# --- log summaries ------------------------------------------------------------

def test_period_bounds():
    d = pd.Series(pd.to_datetime(["2024-01-01", "2025-12-31", "2026-01-01", "2026-04-30", "2026-05-01",
                                  "2026-08-31", "2023-12-31"]))
    assert TX.period(d).tolist() == ["train", "train", "validation", "validation", "test", "test", pd.NA]


def test_item_distribution_shares():
    tx = pd.DataFrame({
        "flight_date": pd.to_datetime(["2024-03-01", "2024-03-02", "2026-02-01", "2026-06-01"]),
        "items": [["Carrier=AA", "Wx=Snow"], ["Carrier=AA"], ["Carrier=DL"], ["Carrier=DL"]],
        "cause": ["Cause=NAS", "Cause=Carrier", "Cause=NAS", "Cause=Unknown"],
        "severity": ["Severity=15-60"] * 4,
    })
    d = TX.item_distribution(tx).set_index("item")
    assert d.loc["Carrier=AA", "train"] == 100.0 and d.loc["Wx=Snow", "train"] == 50.0
    assert d.loc["Carrier=DL", "validation"] == 100.0 and d.loc["Carrier=AA", "validation"] == 0.0
    assert d.loc["Cause=Unknown", "test"] == 100.0 and d.loc["Severity=15-60", "train"] == 100.0
