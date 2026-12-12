"""Tests for src/flights/clean.py (Step 1), written ahead of the code.

They cover only rules that are already approved:
  D-003  cutoff_ts = scheduled departure - 2h
  D-004  cancelled and diverted flights are excluded from flights_clean
  D-011  local -> UTC by each airport's IANA zone; 2400 is 00:00 next day;
         an arrival clock time earlier than departure rolls to the next day
  D-012  flights_all keeps cancelled and diverted flights (previous-leg search space)
  D-014  output matches the schema; exact-key duplicates in flights_all are dropped,
         keeping the first after sorting by key then dest
D-016-specific rules (date line, DJT -> PBI, DST edge cases, actual-time construction,
TOP30 constant) get their tests once D-016 is approved.

Expected interface:
  build_flights_all(raw: DataFrame, tz_of: Mapping[str, str]) -> DataFrame  # FLIGHTS_ALL
  build_flights_clean(flights_all: DataFrame, top30: Iterable[str]) -> DataFrame  # FLIGHTS_CLEAN
Both return validated frames in schema column order and sort order.
"""
import pandas as pd
import pytest

from src import schemas as S

clean = pytest.importorskip("src.flights.clean", reason="src/flights/clean.py not written yet (waits on D-016)")

TZ = {
    "ATL": "America/New_York",
    "JFK": "America/New_York",
    "LAX": "America/Los_Angeles",
    "ORD": "America/Chicago",
    "CVG": "America/New_York",
    "LAS": "America/Los_Angeles",
    "MVY": "America/New_York",
}
TOP = ["ATL", "JFK", "LAX", "ORD", "LAS"]


def _row(**kw):
    """One raw BTS row with the project's raw column names and dtypes. Override with kw."""
    r = dict(
        FlightDate="2024-01-15", Reporting_Airline="DL", Tail_Number="N100DL",
        Flight_Number_Reporting_Airline=100, Origin="ATL", Dest="ORD",
        CRSDepTime=800, CRSArrTime=900, CRSElapsedTime=120.0,
        Distance=606.0, DistanceGroup=3,
        DepTime=805.0, ArrTime=910.0, DepDelay=5.0, ArrDelay=10.0, ArrDel15=0.0,
        Cancelled=0.0, Diverted=0.0,
        CarrierDelay=float("nan"), WeatherDelay=float("nan"), NASDelay=float("nan"),
        SecurityDelay=float("nan"), LateAircraftDelay=float("nan"),
    )
    r.update(kw)
    return r


def _raw(*rows):
    return pd.DataFrame(list(rows))


def _one(raw_row):
    out = clean.build_flights_all(_raw(raw_row), TZ)
    assert len(out) == 1
    return out.iloc[0]


def _utc(s):
    return pd.Timestamp(s, tz="UTC")


# --- D-011: local -> UTC ------------------------------------------------------

def test_winter_departure_uses_standard_offset():
    # ATL in January is EST (UTC-5).
    r = _one(_row(FlightDate="2024-01-15", CRSDepTime=800))
    assert r["sched_dep_utc"] == _utc("2024-01-15 13:00")


def test_summer_departure_uses_daylight_offset():
    # ATL in July is EDT (UTC-4).
    r = _one(_row(FlightDate="2024-07-15", CRSDepTime=800, CRSArrTime=900))
    assert r["sched_dep_utc"] == _utc("2024-07-15 12:00")


def test_arrival_uses_destination_zone():
    # ATL 08:00 EST -> ORD 09:00 CST = 15:00 UTC.
    r = _one(_row(FlightDate="2024-01-15", CRSDepTime=800, CRSArrTime=900))
    assert r["sched_arr_utc"] == _utc("2024-01-15 15:00")


def test_2400_departure_is_midnight_next_day():
    r = _one(_row(FlightDate="2024-01-15", CRSDepTime=2400, CRSArrTime=200, CRSElapsedTime=180.0))
    # 2024-01-16 00:00 EST = 05:00 UTC
    assert r["sched_dep_utc"] == _utc("2024-01-16 05:00")


def test_overnight_arrival_rolls_to_next_day():
    # Red-eye LAX 22:30 PST -> JFK 06:45 EST, arrival clock earlier than departure clock.
    r = _one(_row(FlightDate="2024-01-15", Origin="LAX", Dest="JFK",
                  CRSDepTime=2230, CRSArrTime=645, CRSElapsedTime=315.0, Distance=2475.0, DistanceGroup=10))
    assert r["sched_dep_utc"] == _utc("2024-01-16 06:30")
    assert r["sched_arr_utc"] == _utc("2024-01-16 11:45")


def test_arrival_always_after_departure():
    raw = _raw(
        _row(),
        _row(Flight_Number_Reporting_Airline=101, Origin="LAX", Dest="JFK",
             CRSDepTime=2230, CRSArrTime=645, CRSElapsedTime=315.0),
        _row(Flight_Number_Reporting_Airline=102, CRSDepTime=2355, CRSArrTime=5, CRSElapsedTime=70.0),
    )
    out = clean.build_flights_all(raw, TZ)
    assert (out["sched_arr_utc"] > out["sched_dep_utc"]).all()


def test_flight_date_stays_local_calendar_date():
    # A late-evening LAX departure is the next day in UTC, but flight_date keeps the BTS local date.
    r = _one(_row(FlightDate="2024-01-15", Origin="LAX", Dest="JFK",
                  CRSDepTime=2230, CRSArrTime=645, CRSElapsedTime=315.0))
    assert r["flight_date"] == pd.Timestamp("2024-01-15")


# --- D-003: cutoff ------------------------------------------------------------

def test_cutoff_is_scheduled_departure_minus_two_hours():
    raw = _raw(_row(), _row(Flight_Number_Reporting_Airline=101, CRSDepTime=130),
               _row(Flight_Number_Reporting_Airline=102, CRSDepTime=2400, CRSArrTime=200))
    out = clean.build_flights_all(raw, TZ)
    assert (out["sched_dep_utc"] - out["cutoff_ts"] == pd.Timedelta(hours=2)).all()


def test_cutoff_ignores_actual_departure():
    # Anchored to the schedule (D-003): a 3h delay must not move the cutoff.
    on_time = _one(_row())
    late = _one(_row(DepTime=1100.0, DepDelay=180.0, ArrTime=1200.0, ArrDelay=180.0, ArrDel15=1.0))
    assert on_time["cutoff_ts"] == late["cutoff_ts"]


# --- D-012 / D-004: which rows go where ----------------------------------------

def _mixed():
    return _raw(
        _row(Flight_Number_Reporting_Airline=1),
        _row(Flight_Number_Reporting_Airline=2, Cancelled=1.0, DepTime=float("nan"), ArrTime=float("nan"),
             DepDelay=float("nan"), ArrDelay=float("nan"), ArrDel15=float("nan")),
        _row(Flight_Number_Reporting_Airline=3, Diverted=1.0, ArrTime=float("nan"),
             ArrDelay=float("nan"), ArrDel15=float("nan")),
        _row(Flight_Number_Reporting_Airline=4, Origin="MVY", Dest="JFK"),  # not a top-30 origin
    )


def test_flights_all_keeps_cancelled_diverted_and_all_origins():
    out = clean.build_flights_all(_mixed(), TZ)
    assert len(out) == 4
    assert out["cancelled"].sum() == 1
    assert out["diverted"].sum() == 1
    assert "MVY" in set(out["origin"])


def test_flights_clean_drops_cancelled_diverted_and_non_top30():
    out = clean.build_flights_clean(clean.build_flights_all(_mixed(), TZ), TOP)
    assert list(out["flight_number"]) == [1]
    assert set(out["origin"]) <= set(TOP)


def test_target_copied_from_arrdel15():
    raw = _raw(_row(Flight_Number_Reporting_Airline=1, ArrDelay=10.0, ArrDel15=0.0),
               _row(Flight_Number_Reporting_Airline=2, ArrDelay=45.0, ArrDel15=1.0))
    out = clean.build_flights_clean(clean.build_flights_all(raw, TZ), TOP)
    assert out.set_index("flight_number")["arr_del15"].to_dict() == {1: 0, 2: 1}


# --- D-014: key collision ----------------------------------------------------

def test_exact_key_duplicate_keeps_first_by_dest():
    # The real case: F9 3237 JFK 2026-01-04 0659, both cancelled, no tail, to LAS and to CVG.
    cancelled = dict(Cancelled=1.0, DepTime=float("nan"), ArrTime=float("nan"), DepDelay=float("nan"),
                     ArrDelay=float("nan"), ArrDel15=float("nan"), Tail_Number=None)
    raw = _raw(
        _row(FlightDate="2026-01-04", Reporting_Airline="F9", Flight_Number_Reporting_Airline=3237,
             Origin="JFK", Dest="LAS", CRSDepTime=659, CRSArrTime=945, CRSElapsedTime=346.0, **cancelled),
        _row(FlightDate="2026-01-04", Reporting_Airline="F9", Flight_Number_Reporting_Airline=3237,
             Origin="JFK", Dest="CVG", CRSDepTime=659, CRSArrTime=1230, CRSElapsedTime=151.0, **cancelled),
    )
    out = clean.build_flights_all(raw, TZ)
    assert len(out) == 1
    assert out["dest"].iloc[0] == "CVG"


# --- D-014 / rule 4: schema contract --------------------------------------------

def test_flights_all_matches_schema():
    out = clean.build_flights_all(_mixed(), TZ)
    S.validate(out, S.FLIGHTS_ALL)


def test_flights_clean_matches_schema():
    out = clean.build_flights_clean(clean.build_flights_all(_mixed(), TZ), TOP)
    S.validate(out, S.FLIGHTS_CLEAN)


def test_output_is_sorted_regardless_of_input_order():
    raw = _raw(_row(Flight_Number_Reporting_Airline=1, CRSDepTime=1500, CRSArrTime=1600),
               _row(Flight_Number_Reporting_Airline=2, CRSDepTime=700, CRSArrTime=800))
    out = clean.build_flights_all(raw, TZ)
    assert list(out["flight_number"]) == [2, 1]
    S.validate(out, S.FLIGHTS_ALL)  # includes the sort check


def test_same_input_gives_identical_output():
    # Rule 7: deterministic.
    a = clean.build_flights_all(_mixed(), TZ)
    b = clean.build_flights_all(_mixed().sample(frac=1, random_state=0), TZ)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
