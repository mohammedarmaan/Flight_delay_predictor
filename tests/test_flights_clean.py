"""Tests for src/flights/clean.py (Step 1), written ahead of the code.

They cover only rules that are already approved:
  D-003  cutoff_ts = scheduled departure - 2h
  D-004  cancelled and diverted flights are excluded from flights_clean
  D-011  local -> UTC by each airport's IANA zone; 2400 is 00:00 next day;
         an arrival clock time earlier than departure rolls to the next day
  D-012  flights_all keeps cancelled and diverted flights (previous-leg search space)
  D-014  output matches the schema; exact-key duplicates in flights_all are dropped,
         keeping the first after sorting by key then dest
  D-016  DJT -> PBI, date line, clock-change hours, actual times from scheduled + delay,
         invalid CRSElapsedTime, null-target drop, unknown airports fail
The PBI/DJT previous-leg link test (D-016 rule 2) belongs with the previous-leg code (Step 2).

Expected interface:
  build_flights_all(raw: DataFrame, tz_of: Mapping[str, str]) -> DataFrame  # FLIGHTS_ALL
  build_flights_clean(flights_all: DataFrame, top30: Iterable[str]) -> DataFrame  # FLIGHTS_CLEAN
Both return validated frames in schema column order and sort order.
"""
import pandas as pd
import pytest

NAN = float("nan")

from src import schemas as S

from src.flights import clean

TZ = {
    "ATL": "America/New_York",
    "JFK": "America/New_York",
    "LAX": "America/Los_Angeles",
    "ORD": "America/Chicago",
    "CVG": "America/New_York",
    "LAS": "America/Los_Angeles",
    "MVY": "America/New_York",
    "PBI": "America/New_York",
    "GUM": "Pacific/Guam",
    "HNL": "Pacific/Honolulu",
    "SEA": "America/Los_Angeles",
    "BLI": "America/Los_Angeles",
    "LGA": "America/New_York",
    "RIC": "America/New_York",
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


# --- D-016 rule 2: DJT -> PBI ------------------------------------------------

def test_djt_is_mapped_to_pbi():
    raw = _raw(_row(FlightDate="2026-08-03", Origin="JFK", Dest="DJT", CRSDepTime=900, CRSArrTime=1210),
               _row(FlightDate="2026-08-03", Flight_Number_Reporting_Airline=101, Origin="DJT", Dest="JFK",
                    CRSDepTime=1300, CRSArrTime=1600))
    out = clean.build_flights_all(raw, TZ)
    assert set(out["origin"]) | set(out["dest"]) == {"JFK", "PBI"}
    assert (out.loc[out["dest"] == "PBI", "dest_tz"] == "America/New_York").all()


def test_unknown_airport_fails():
    with pytest.raises(KeyError):
        clean.build_flights_all(_raw(_row(Dest="XXX")), TZ)


# --- D-016 rule 3: date line ---------------------------------------------------

def test_gum_to_hnl_lands_on_previous_local_day():
    # UA 200, 2024-01-31: GUM 07:35 ChST (UTC+10) = 01-30 21:35 UTC; 435 min -> 01-31 04:50 UTC,
    # which is 01-30 18:50 HST: the local day before departure.
    r = _one(_row(FlightDate="2024-01-31", Reporting_Airline="UA", Flight_Number_Reporting_Airline=200,
                  Origin="GUM", Dest="HNL", CRSDepTime=735, CRSArrTime=1850, CRSElapsedTime=435.0))
    assert r["sched_dep_utc"] == _utc("2024-01-30 21:35")
    assert r["sched_arr_utc"] == _utc("2024-01-31 04:50")


def test_hnl_to_gum_still_rolls_forward():
    # UA 201, 2024-01-31: HNL 15:05 HST = 02-01 01:05 UTC; GUM 18:55 ChST on 02-01 = 08:55 UTC (470 min).
    r = _one(_row(FlightDate="2024-01-31", Reporting_Airline="UA", Flight_Number_Reporting_Airline=201,
                  Origin="HNL", Dest="GUM", CRSDepTime=1505, CRSArrTime=1855, CRSElapsedTime=470.0))
    assert r["sched_arr_utc"] == _utc("2024-02-01 08:55")


def test_bad_elapsed_time_does_not_move_arrival():
    # YX, 2024-02-23: LGA 20:50 -> RIC 22:24 (94 min) but CRSElapsedTime says 859.
    r = _one(_row(FlightDate="2024-02-23", Reporting_Airline="YX", Origin="LGA", Dest="RIC",
                  CRSDepTime=2050, CRSArrTime=2224, CRSElapsedTime=859.0))
    assert r["sched_arr_utc"] - r["sched_dep_utc"] == pd.Timedelta(minutes=94)


# --- D-016 rule 3: clock changes -------------------------------------------------

def test_roll_adds_a_local_day_on_fall_back_night():
    # OO 3460, 2025-11-02: SEA 23:10 PST = 11-03 07:10 UTC; BLI 00:06 PST on 11-03 = 08:06 UTC.
    # Adding 24h of UTC instead would give 07:06, before departure.
    r = _one(_row(FlightDate="2025-11-02", Reporting_Airline="OO", Origin="SEA", Dest="BLI",
                  CRSDepTime=2310, CRSArrTime=6, CRSElapsedTime=56.0))
    assert r["sched_dep_utc"] == _utc("2025-11-03 07:10")
    assert r["sched_arr_utc"] == _utc("2025-11-03 08:06")


def test_ambiguous_departure_takes_first_occurrence():
    # ORD 01:30 on 2024-11-03 happens twice; the first is CDT (UTC-5) = 06:30 UTC.
    r = _one(_row(FlightDate="2024-11-03", Origin="ORD", Dest="ATL", CRSDepTime=130, CRSArrTime=430,
                  CRSElapsedTime=120.0))
    assert r["sched_dep_utc"] == _utc("2024-11-03 06:30")


def test_ambiguous_arrival_takes_occurrence_closest_to_duration():
    # LAX 22:00 PDT on 11-02 = 11-03 05:00 UTC; + 150 min = 07:30 UTC.
    # ORD 01:30 on 11-03 is 06:30 UTC (CDT) or 07:30 UTC (CST): the second matches.
    r = _one(_row(FlightDate="2024-11-02", Origin="LAX", Dest="ORD", CRSDepTime=2200, CRSArrTime=130,
                  CRSElapsedTime=150.0))
    assert r["sched_arr_utc"] == _utc("2024-11-03 07:30")


def test_nonexistent_spring_forward_time_moves_forward():
    # ATL 02:30 on 2024-03-10 doesn't exist; it becomes 03:00 EDT = 07:00 UTC.
    r = _one(_row(FlightDate="2024-03-10", CRSDepTime=230, CRSArrTime=400, CRSElapsedTime=150.0))
    assert r["sched_dep_utc"] == _utc("2024-03-10 07:00")


# --- D-016 rule 3: crs_elapsed_min ------------------------------------------------

@pytest.mark.parametrize("bad", [-60.0, 0.0, 901.0])
def test_invalid_elapsed_time_becomes_nan(bad):
    r = _one(_row(CRSElapsedTime=bad))
    assert pd.isna(r["crs_elapsed_min"])


# --- D-016 rule 4: actual times -----------------------------------------------------

def test_actual_times_are_scheduled_plus_delay():
    r = _one(_row(DepDelay=25.0, ArrDelay=30.0, ArrDel15=1.0, DepTime=825.0, ArrTime=930.0))
    assert r["dep_actual_utc"] == r["sched_dep_utc"] + pd.Timedelta(minutes=25)
    assert r["arr_actual_utc"] == r["sched_arr_utc"] + pd.Timedelta(minutes=30)


def test_departure_after_midnight_lands_on_next_day():
    # ATL 23:00 EST, 2h late: leaves 01:00 the next local day. The clock time alone (100) can't tell.
    r = _one(_row(FlightDate="2024-01-15", CRSDepTime=2300, CRSArrTime=2350, CRSElapsedTime=110.0,
                  DepTime=100.0, DepDelay=120.0, ArrTime=150.0, ArrDelay=120.0, ArrDel15=1.0))
    assert r["dep_actual_utc"] == _utc("2024-01-16 06:00")


def test_early_departure_before_midnight_stays_on_previous_day():
    # ATL 00:10 EST on 01-15, left 20 min early: 23:50 on 01-14.
    r = _one(_row(FlightDate="2024-01-15", CRSDepTime=10, CRSArrTime=110, CRSElapsedTime=120.0,
                  DepTime=2350.0, DepDelay=-20.0, ArrTime=50.0, ArrDelay=-20.0))
    assert r["dep_actual_utc"] == _utc("2024-01-15 04:50")


def test_cancelled_flight_has_no_actual_times():
    r = _one(_row(Cancelled=1.0, DepTime=NAN, ArrTime=NAN, DepDelay=NAN, ArrDelay=NAN, ArrDel15=NAN))
    assert pd.isna(r["dep_actual_utc"]) and pd.isna(r["arr_actual_utc"])


# --- D-016 rule 5: null target ----------------------------------------------------------

def test_null_arrdel15_kept_in_all_dropped_from_clean():
    # Like YX 5859 JFK -> MVY 2025-09-06: departed, no arrival recorded, not cancelled or diverted.
    raw = _raw(_row(Flight_Number_Reporting_Airline=1),
               _row(Flight_Number_Reporting_Airline=2, ArrTime=NAN, ArrDelay=NAN, ArrDel15=NAN))
    fa = clean.build_flights_all(raw, TZ)
    assert len(fa) == 2
    fc = clean.build_flights_clean(fa, TOP)
    assert list(fc["flight_number"]) == [1]


# --- D-017: no flight number ---------------------------------------------------

def test_row_without_flight_number_is_dropped_from_both_files():
    raw = _raw(
        _row(Flight_Number_Reporting_Airline=float("nan"), Reporting_Airline="F9",
             Origin="MIA", Dest="ATL", CRSDepTime=600, CRSArrTime=815),
        _row(),
    )
    fa = clean.build_flights_all(raw, TZ)
    assert len(fa) == 1
    assert fa.iloc[0]["flight_number"] == 100
    fc = clean.build_flights_clean(fa)
    assert len(fc) == 1
    assert fc["flight_number"].notna().all()


# --- D-021 item 2: time checks in the run log ---------------------------------------

def _d021_line(caplog, prefix):
    lines = [r.getMessage() for r in caplog.records if prefix in r.getMessage()]
    assert len(lines) == 1, lines
    return lines[0]


def test_d021_round_trip_counts_spring_forward_rows_only(caplog):
    caplog.set_level("INFO", logger="flights_clean")
    raw = _raw(
        _row(Flight_Number_Reporting_Airline=1),                                    # ordinary
        _row(Flight_Number_Reporting_Airline=2, CRSDepTime=2400, CRSArrTime=100),   # 2400 departure: round-trips
        _row(Flight_Number_Reporting_Airline=3, FlightDate="2024-03-10",            # ATL 02:30 doesn't exist
             CRSDepTime=230, CRSArrTime=400, CRSElapsedTime=150.0),
        _row(Flight_Number_Reporting_Airline=4, FlightDate="2024-03-10",            # ORD 02:30 doesn't exist
             CRSDepTime=100, CRSArrTime=230, CRSElapsedTime=150.0),
        _row(Flight_Number_Reporting_Airline=1, Dest="LAX"),                        # duplicate key, dropped
    )
    fa = clean.build_flights_all(raw, TZ)
    assert len(fa) == 4
    assert _d021_line(caplog, "D-021 check 1").endswith(": 4 rows, departures differ 1, arrivals differ 1")


def test_d021_block_time_counts(caplog):
    caplog.set_level("INFO", logger="flights_clean")
    raw = _raw(
        _row(Flight_Number_Reporting_Airline=1),                         # 120 = 120
        _row(Flight_Number_Reporting_Airline=2, CRSElapsedTime=180.0),   # off by 60
        _row(Flight_Number_Reporting_Airline=3, CRSElapsedTime=125.0),   # off by 5
        _row(Flight_Number_Reporting_Airline=4, CRSElapsedTime=NAN),     # not compared
    )
    clean.build_flights_clean(clean.build_flights_all(raw, TZ), TOP)
    assert _d021_line(caplog, "D-021 check 2").endswith(
        ": 3 rows compared, equal 1, differ 2 (exactly +-60 min: 1)")
