"""Tests for src/flights/features.py (D-012, D-020). Leakage tests are marked in their names."""
import numpy as np
import pandas as pd
import pytest

from src import schemas as S
from src.flights import features as F

TZ = {"ATL": "America/New_York", "ORD": "America/Chicago", "DEN": "America/Denver",
      "LAX": "America/Los_Angeles", "RIC": "America/New_York", "BOS": "America/New_York"}


def _utc(s):
    return pd.Timestamp(s, tz="UTC")


def _leg(carrier="DL", fn=100, origin="ATL", dest="ORD", dep="2024-01-15 13:00", block_min=120,
         tail="N1", dep_delay=0.0, arr_delay=0.0, cancelled=False, diverted=False, date=None):
    """One flights_all-style row. Times in UTC; actuals = scheduled + delay (D-016)."""
    sd = _utc(dep)
    sa = sd + pd.Timedelta(minutes=block_min)
    return dict(
        flight_date=pd.Timestamp(date or sd.tz_convert(TZ[origin]).date()),
        carrier=carrier, flight_number=fn, origin=origin, sched_dep_utc=sd,
        tail_number=tail, dest=dest, origin_tz=TZ[origin], dest_tz=TZ[dest],
        sched_arr_utc=sa, cutoff_ts=sd - pd.Timedelta(hours=2),
        crs_elapsed_min=float(block_min), distance_mi=600.0, distance_group=3,
        dep_actual_utc=pd.NaT if cancelled else sd + pd.Timedelta(minutes=dep_delay),
        arr_actual_utc=pd.NaT if (cancelled or diverted) else sa + pd.Timedelta(minutes=arr_delay),
        cancelled=cancelled, diverted=diverted,
    )


def _frame(*rows):
    df = pd.DataFrame(list(rows))
    for c in ("carrier", "origin", "dest", "tail_number", "origin_tz", "dest_tz"):
        df[c] = df[c].astype("string")
    df["flight_number"] = df["flight_number"].astype("Int32")
    df["distance_group"] = df["distance_group"].astype("Int8")
    for c in ("dep_actual_utc", "arr_actual_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def _run(fa_rows, fc_rows):
    """flights_all = fa_rows + fc_rows (as in the real data), flights_clean = fc_rows."""
    fa = _frame(*(list(fa_rows) + list(fc_rows)))
    fc = _frame(*fc_rows)
    return F.flight_features(fc, fa)


def _one(prev_rows, this):
    return _run(prev_rows, [this]).iloc[0]


# --- interface (D-019 item 7 / build_features contract) ----------------------

def test_returns_flight_block_in_schema_order_and_dtypes():
    out = _run([], [_leg()])
    assert list(out.columns) == F.FLIGHT_FEATURE_COLUMNS
    assert F.FLIGHT_FEATURE_COLUMNS[0] == "dest" and F.FLIGHT_FEATURE_COLUMNS[-1] == "sched_turnaround_min"
    assert len(F.FLIGHT_FEATURE_COLUMNS) == 13
    for c in out.columns:
        assert str(out[c].dtype) == S.FEATURES.column(c).dtype, c


def test_keeps_index_and_row_order():
    rows = [_leg(fn=i, dep=f"2024-01-15 {10 + i}:00") for i in range(4)]
    fa = _frame(*rows)
    fc = _frame(*rows).iloc[[2, 0, 3, 1]]
    fc.index = [40, 7, 99, 3]
    out = F.flight_features(fc, fa)
    assert list(out.index) == [40, 7, 99, 3]
    assert list(out["dep_hour_local"]) == [7, 5, 8, 6]  # 12/10/13/11 UTC in EST


def test_flights_all_columns_are_enough():
    assert set(F.FLIGHTS_ALL_COLUMNS) <= set(S.FLIGHTS_ALL.names)
    fa = _frame(_leg(fn=1), _leg(fn=2, origin="ORD", dest="ATL", dep="2024-01-15 17:00"))
    fc = fa.iloc[[1]]
    a = F.flight_features(fc, fa)
    b = F.flight_features(fc, fa[F.FLIGHTS_ALL_COLUMNS])
    pd.testing.assert_frame_equal(a, b)


def test_no_never_feature_columns_in_output():
    out = _run([], [_leg()])
    assert not set(out.columns) & set(S.NEVER_FEATURE_COLUMNS)
    assert all(S.FEATURES.column(c).role == "feature" for c in out.columns)


# --- schedule and route ------------------------------------------------------

def test_dep_hour_uses_origin_local_time_across_dst():
    winter = _one([], _leg(dep="2024-01-15 13:00"))  # ATL EST: 08:00
    summer = _one([], _leg(dep="2024-07-15 12:00"))  # ATL EDT: 08:00
    denver = _one([], _leg(origin="DEN", dest="ATL", dep="2024-01-15 15:00"))  # MST: 08:00
    assert winter["dep_hour_local"] == summer["dep_hour_local"] == denver["dep_hour_local"] == 8


def test_day_of_week_month_weekend_from_local_flight_date():
    mon = _one([], _leg(dep="2024-01-15 13:00"))
    sun = _one([], _leg(dep="2024-01-14 13:00"))
    sat = _one([], _leg(dep="2024-01-13 13:00"))
    assert (mon["day_of_week"], mon["is_weekend"], mon["month"]) == (1, False, 1)
    assert (sun["day_of_week"], sun["is_weekend"]) == (7, True)
    assert (sat["day_of_week"], sat["is_weekend"]) == (6, True)
    # 01:00 UTC on Jan 16 is still Monday Jan 15 in Atlanta; flight_date is the local date.
    late = _one([], _leg(dep="2024-01-16 01:00"))
    assert late["day_of_week"] == 1


# --- congestion (D-020 item 4) -------------------------------------------------

def test_congestion_counts_same_hour_including_itself():
    this = _leg(fn=1, dep="2024-01-15 13:10")
    same_hour = _leg(fn=2, dest="DEN", dep="2024-01-15 13:55", tail="N2")
    next_hour = _leg(fn=3, dep="2024-01-15 14:00", tail="N3")
    other_airport = _leg(fn=4, origin="BOS", dest="ORD", dep="2024-01-15 13:20", tail="N4")
    arriving = _leg(fn=5, origin="RIC", dest="ATL", dep="2024-01-15 12:00", block_min=75, tail="N5")  # arr 13:15
    r = _one([same_hour, next_hour, other_airport, arriving], this)
    assert r["origin_sched_deps_hour"] == 2
    assert r["origin_sched_arrs_hour"] == 1


def test_congestion_counts_cancelled_flights():
    cx = _leg(fn=2, dep="2024-01-15 13:30", tail="N2", cancelled=True)
    r = _one([cx], _leg(fn=1, dep="2024-01-15 13:10"))
    assert r["origin_sched_deps_hour"] == 2


def test_leakage_congestion_ignores_actuals_and_cancellation():
    others = [_leg(fn=i, dep="2024-01-15 13:30", tail=f"N{i}") for i in range(2, 5)]
    others += [_leg(fn=9, origin="RIC", dest="ATL", dep="2024-01-15 12:00", block_min=75, tail="N9")]
    this = _leg(fn=1, dep="2024-01-15 13:10")
    base = _one(others, this)
    changed = [dict(o, dep_actual_utc=o["sched_dep_utc"] + pd.Timedelta(hours=5),
                    arr_actual_utc=pd.NaT, cancelled=True) for o in others]
    after = _one(changed, this)
    assert base["origin_sched_deps_hour"] == after["origin_sched_deps_hour"] == 4
    assert base["origin_sched_arrs_hour"] == after["origin_sched_arrs_hour"] == 1


# --- previous leg: statuses (D-012) --------------------------------------------

THIS_DEP = "2024-01-15 18:00"  # cutoff 16:00 UTC


def _this(**kw):
    return _leg(**dict(dict(carrier="DL", fn=200, origin="ORD", dest="ATL", dep=THIS_DEP), **kw))


def _prev(dep, block_min=120, **kw):
    return _leg(**dict(dict(carrier="DL", fn=100, origin="ATL", dest="ORD", dep=dep, block_min=block_min), **kw))


def test_arrived_on_time():
    r = _one([_prev("2024-01-15 13:00", arr_delay=10)], _this())  # arr 15:10 <= 16:00
    assert r["prev_leg_status"] == "arrived_on_time"
    assert r["prev_leg_known_delay_min"] == 10
    assert r["sched_turnaround_min"] == 180


def test_arrived_late():
    r = _one([_prev("2024-01-15 12:00", arr_delay=30)], _this())  # arr 14:30
    assert r["prev_leg_status"] == "arrived_late"
    assert r["prev_leg_known_delay_min"] == 30


def test_in_air_dep_late():
    r = _one([_prev("2024-01-15 14:00", dep_delay=20, arr_delay=20)], _this())  # dep 14:20, arr 16:20 > cutoff
    assert r["prev_leg_status"] == "in_air_dep_late"
    assert r["prev_leg_known_delay_min"] == 20


def test_in_air_dep_on_time():
    r = _one([_prev("2024-01-15 15:00", dep_delay=-3)], _this())  # dep 14:57, arr 17:00
    assert r["prev_leg_status"] == "in_air_dep_on_time"
    assert r["prev_leg_known_delay_min"] == -3


def test_not_departed_overdue_gives_lower_bound():
    r = _one([_prev("2024-01-15 15:30", dep_delay=60, arr_delay=60)], _this())  # due 15:30, leaves 16:30
    assert r["prev_leg_status"] == "not_departed"
    assert r["prev_leg_known_delay_min"] == 30  # cutoff 16:00 - sched dep 15:30


def test_not_departed_not_yet_due_is_zero():
    r = _one([_prev("2024-01-15 16:20", block_min=110)], _this())  # due after the cutoff; sched arr 18:10
    assert r["prev_leg_status"] == "not_departed"
    assert r["prev_leg_known_delay_min"] == 0
    assert r["sched_turnaround_min"] == -10  # negative turnaround kept (D-020 item 3)


def test_cancelled_previous_leg_is_not_departed():
    r = _one([_prev("2024-01-15 15:00", cancelled=True)], _this())
    assert r["prev_leg_status"] == "not_departed"
    assert r["prev_leg_known_delay_min"] == 60


def test_diverted_previous_leg_stays_in_air():
    r = _one([_prev("2024-01-15 12:00", dep_delay=0, diverted=True)], _this())
    assert r["prev_leg_status"] == "in_air_dep_on_time"


def test_previous_leg_from_non_top30_airport():
    r = _one([_prev("2024-01-15 12:00", origin="RIC")], _this())
    assert r["prev_leg_status"] == "arrived_on_time"


# --- previous leg: leakage (D-020 item 6) --------------------------------------

def test_leakage_arrival_one_minute_after_cutoff_is_not_used():
    # Previous leg departs 13:00 (on time); its arrival is moved around the 16:00 cutoff.
    at_cutoff = _one([_prev("2024-01-15 13:00", block_min=120, arr_delay=60)], _this())  # arr 16:00
    after = _one([_prev("2024-01-15 13:00", block_min=120, arr_delay=61)], _this())     # arr 16:01
    assert at_cutoff["prev_leg_status"] == "arrived_late"
    assert at_cutoff["prev_leg_known_delay_min"] == 60
    assert after["prev_leg_status"] == "in_air_dep_on_time"
    assert after["prev_leg_known_delay_min"] == 0


def test_leakage_departure_one_minute_after_cutoff_is_not_used():
    at_cutoff = _one([_prev("2024-01-15 15:00", dep_delay=60, arr_delay=60)], _this())  # dep 16:00
    after = _one([_prev("2024-01-15 15:00", dep_delay=61, arr_delay=61)], _this())      # dep 16:01
    assert at_cutoff["prev_leg_status"] == "in_air_dep_late"
    assert at_cutoff["prev_leg_known_delay_min"] == 60
    assert after["prev_leg_status"] == "not_departed"
    assert after["prev_leg_known_delay_min"] == 60  # lower bound only: cutoff - sched dep


def test_leakage_post_cutoff_actuals_never_change_features():
    prev = _prev("2024-01-15 15:00", dep_delay=90, arr_delay=90)  # everything after the cutoff
    base = _one([prev], _this())
    for dep_delay, arr_delay in [(65, 0), (200, 300), (61, 61)]:
        other = _one([dict(prev,
                           dep_actual_utc=prev["sched_dep_utc"] + pd.Timedelta(minutes=dep_delay),
                           arr_actual_utc=prev["sched_arr_utc"] + pd.Timedelta(minutes=arr_delay))], _this())
        pd.testing.assert_series_equal(base, other)


# --- previous leg: linking (D-012, D-020 item 3) --------------------------------

def test_null_tail_is_no_prev_leg():
    r = _one([_prev("2024-01-15 12:00", tail=None)], _this(tail=None))
    assert r["prev_leg_status"] == "no_prev_leg"
    assert pd.isna(r["prev_leg_known_delay_min"]) and pd.isna(r["sched_turnaround_min"])


def test_dest_mismatch_is_no_prev_leg():
    r = _one([_prev("2024-01-15 12:00", dest="DEN")], _this())
    assert r["prev_leg_status"] == "no_prev_leg"


def test_mismatch_on_latest_leg_does_not_fall_back_to_older_leg():
    older = _prev("2024-01-15 08:00", fn=90)                       # ATL->ORD, would match
    latest = _prev("2024-01-15 12:00", fn=91, origin="ORD", dest="DEN")
    assert _one([older, latest], _this())["prev_leg_status"] == "no_prev_leg"


def test_twelve_hour_window_boundary():
    # this dep 18:00 -> previous sched arr must be >= 06:00
    edge = _one([_prev("2024-01-15 04:00", block_min=120)], _this())   # arr 06:00
    beyond = _one([_prev("2024-01-15 03:59", block_min=120)], _this())  # arr 05:59
    assert edge["prev_leg_status"] == "arrived_on_time"
    assert beyond["prev_leg_status"] == "no_prev_leg"


def test_first_leg_of_tail_is_no_prev_leg():
    later = _prev("2024-01-15 20:00", fn=300)
    assert _one([later], _this())["prev_leg_status"] == "no_prev_leg"


def test_other_tail_is_ignored():
    r = _one([_prev("2024-01-15 12:00", tail="N9")], _this())
    assert r["prev_leg_status"] == "no_prev_leg"


def test_tie_prefers_leg_ending_at_this_origin():
    wrong = _prev("2024-01-15 12:00", fn=50, dest="DEN", arr_delay=0, block_min=200)
    right = _prev("2024-01-15 12:00", fn=60, arr_delay=40)
    r = _one([wrong, right], _this())
    assert r["prev_leg_status"] == "arrived_late"


def test_tie_then_latest_arrival_then_lowest_flight_number():
    early = _prev("2024-01-15 12:00", fn=10, block_min=100, arr_delay=0)
    late = _prev("2024-01-15 12:00", fn=20, block_min=110, arr_delay=0)
    r = _one([early, late], _this())
    assert r["sched_turnaround_min"] == 360 - 110
    a = _prev("2024-01-15 12:00", fn=30, arr_delay=50)
    b = _prev("2024-01-15 12:00", fn=40, arr_delay=0)
    assert _one([b, a], _this())["prev_leg_status"] == "arrived_late"


def test_same_departure_time_is_not_a_previous_leg():
    twin = _prev(THIS_DEP, fn=999)
    assert _one([twin], _this())["prev_leg_status"] == "no_prev_leg"


def test_deterministic_regardless_of_flights_all_order():
    rows = [_prev("2024-01-15 12:00", fn=10, arr_delay=0), _prev("2024-01-15 12:00", fn=20, arr_delay=30),
            _prev("2024-01-15 09:00", fn=5)]
    fc = _frame(_this())
    fa = _frame(*(rows + [_this()]))
    a = F.flight_features(fc, fa)
    b = F.flight_features(fc, fa.iloc[::-1].reset_index(drop=True))
    pd.testing.assert_frame_equal(a, b)
