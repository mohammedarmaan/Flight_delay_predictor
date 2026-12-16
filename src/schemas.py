"""Handoff-file contract (CLAUDE.md rule 4).

Every pipeline script calls ``validate(df, SCHEMA)`` before writing its output.
Changing anything in this file is a decision (CLAUDE.md rule 2): log it in
``project_log/decisions.md`` and get both approvals first.

Conventions
-----------
* Column names are snake_case.
* Every ``*_utc`` column and ``cutoff_ts`` is ``datetime64[ns, UTC]`` (D-011).
  ``flight_date`` is the one exception: it is BTS's local calendar date of the
  scheduled departure, stored as a tz-naive date (time 00:00). It is used for the
  time split (D-005) and is not an instant in time.
* Nullable integer and boolean columns use pandas' masked dtypes
  (``Int8``, ``Int32``, ``boolean``) so a missing value never turns them into float.

Column roles
------------
key           identifies the row and is never a model input
target        ``arr_del15``
feature       allowed as a model input (must be known at ``cutoff_ts``)
never_feature post-departure information; kept only so later steps can compute
              cutoff-gated features (D-012) or mining consequents. Never a model input.
mining_only   delay-cause columns; allowed only in rule mining (``src/mining/``)
meta          bookkeeping (e.g. timezone names, quality flags not used as features)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

UTC = "datetime64[ns, UTC]"
DATE = "datetime64[ns]"

ROLES = {"key", "target", "feature", "never_feature", "mining_only", "meta"}


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str
    nullable: bool = True
    role: str = "feature"
    description: str = ""

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"{self.name}: unknown role {self.role!r}")


@dataclass(frozen=True)
class Schema:
    name: str
    path: str
    columns: Tuple[Column, ...]
    primary_key: Tuple[str, ...]
    sort_by: Tuple[str, ...]
    notes: str = ""

    @property
    def names(self) -> List[str]:
        return [c.name for c in self.columns]

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name} has no column {name!r}")

    def by_role(self, *roles: str) -> List[str]:
        return [c.name for c in self.columns if c.role in roles]

    @property
    def feature_columns(self) -> List[str]:
        return self.by_role("feature")


class SchemaError(ValueError):
    """Raised by ``validate``. The message lists every problem found, not just the first."""


# ---------------------------------------------------------------------------
# Shared column blocks
# ---------------------------------------------------------------------------

FLIGHT_KEY_COLUMNS: Tuple[Column, ...] = (
    Column("flight_date", DATE, False, "key", "BTS FlightDate: local calendar date of scheduled departure"),
    Column("carrier", "string", False, "feature", "BTS Reporting_Airline (IATA code)"),
    Column("flight_number", "Int32", False, "key", "BTS Flight_Number_Reporting_Airline"),
    Column("origin", "string", False, "feature", "Origin IATA code"),
    Column("sched_dep_utc", UTC, False, "key", "Scheduled departure (CRSDepTime) in UTC"),
)
FLIGHT_KEY: Tuple[str, ...] = tuple(c.name for c in FLIGHT_KEY_COLUMNS)

_FLIGHT_BODY: Tuple[Column, ...] = (
    Column("tail_number", "string", True, "meta", "Aircraft tail number; null/empty means unknown (D-012 -> no_prev_leg)"),
    Column("dest", "string", False, "feature", "Destination IATA code"),
    Column("origin_tz", "string", False, "meta", "IANA timezone of origin"),
    Column("dest_tz", "string", False, "meta", "IANA timezone of destination"),
    Column("sched_arr_utc", UTC, False, "meta", "Scheduled arrival (CRSArrTime) in UTC; > sched_dep_utc"),
    Column("cutoff_ts", UTC, False, "meta", "sched_dep_utc - 2h (D-003)"),
    Column("crs_elapsed_min", "float64", True, "feature", "Scheduled block time in minutes"),
    Column("distance_mi", "float64", False, "feature", "Great-circle distance in miles"),
    Column("distance_group", "Int8", False, "feature", "BTS DistanceGroup (250-mile bins)"),
    # Post-departure. Needed by D-012 (previous-leg status) and by mining. Never a model input.
    Column("dep_actual_utc", UTC, True, "never_feature", "Actual gate departure (DepTime) in UTC"),
    Column("arr_actual_utc", UTC, True, "never_feature", "Actual gate arrival (ArrTime) in UTC"),
    Column("dep_delay_min", "float64", True, "never_feature", "BTS DepDelay"),
    Column("arr_delay_min", "float64", True, "never_feature", "BTS ArrDelay; mining uses it for Severity="),
    Column("carrier_delay_min", "float64", True, "mining_only", "BTS CarrierDelay"),
    Column("weather_delay_min", "float64", True, "mining_only", "BTS WeatherDelay"),
    Column("nas_delay_min", "float64", True, "mining_only", "BTS NASDelay"),
    Column("security_delay_min", "float64", True, "mining_only", "BTS SecurityDelay"),
    Column("late_aircraft_delay_min", "float64", True, "mining_only", "BTS LateAircraftDelay"),
)

# Columns that must never appear in data/features/features.parquet.
NEVER_FEATURE_COLUMNS: Tuple[str, ...] = tuple(
    c.name for c in _FLIGHT_BODY if c.role in ("never_feature", "mining_only")
) + ("cancelled", "diverted")


# ---------------------------------------------------------------------------
# flights_all / flights_clean  (owner: Armaan, src/flights/clean.py, Step 1)
# ---------------------------------------------------------------------------

FLIGHTS_ALL = Schema(
    name="flights_all",
    path="data/clean/flights_all.parquet",
    columns=FLIGHT_KEY_COLUMNS + _FLIGHT_BODY + (
        Column("cancelled", "boolean", False, "never_feature", "BTS Cancelled"),
        Column("diverted", "boolean", False, "never_feature", "BTS Diverted"),
        Column("arr_del15", "Int8", True, "target", "BTS ArrDel15; null for cancelled/diverted"),
    ),
    primary_key=FLIGHT_KEY,
    sort_by=("sched_dep_utc", "carrier", "flight_number", "origin"),
    notes="All airports (not only top-30), including cancelled and diverted flights. "
          "Source for previous-leg lookup (D-012) and scheduled-traffic counts. "
          "Raw BTS has one key collision (two cancelled F9 3237 JFK rows, 2026-01-04, no tail "
          "number): Step 1 keeps the first after sorting by key then dest, and logs the drop count.",
)

FLIGHTS_CLEAN = Schema(
    name="flights_clean",
    path="data/clean/flights_clean.parquet",
    columns=FLIGHT_KEY_COLUMNS + _FLIGHT_BODY + (
        Column("arr_del15", "Int8", False, "target", "BTS ArrDel15 (0/1)"),
    ),
    primary_key=FLIGHT_KEY,
    sort_by=("sched_dep_utc", "carrier", "flight_number", "origin"),
    notes="Top-30 origins only; cancelled and diverted flights removed (D-004).",
)


# ---------------------------------------------------------------------------
# weather_hourly  (owner: Achintya, src/weather/clean.py, Step 1)
# ---------------------------------------------------------------------------

WEATHER_VALUE_COLUMNS: Tuple[Column, ...] = (
    # LCDv2 reports metric units; values are kept as reported (checked 2026-12-08).
    Column("temp_c", "float64", True, "feature", "HourlyDryBulbTemperature (deg C)"),
    Column("dew_point_c", "float64", True, "feature", "HourlyDewPointTemperature (deg C)"),
    Column("rel_humidity_pct", "float64", True, "feature", "HourlyRelativeHumidity (%)"),
    Column("wind_speed_ms", "float64", True, "feature", "HourlyWindSpeed (m/s)"),
    Column("wind_gust_ms", "float64", True, "feature", "HourlyWindGustSpeed (m/s); NaN when no gust reported"),
    Column("wind_dir_deg", "float64", True, "feature", "HourlyWindDirection (deg); NaN for VRB or calm"),
    Column("visibility_km", "float64", True, "feature", "HourlyVisibility (km); reported values cap at 16.09 (10 mi)"),
    Column("altimeter_hpa", "float64", True, "feature", "HourlyAltimeterSetting (hPa)"),
    Column("precip_mm", "float64", True, "feature", "HourlyPrecipitation (mm); trace encoding decided in Step 1"),
    Column("wx_rain", "boolean", True, "feature", "PresentWeatherType has RA/DZ/SH"),
    Column("wx_snow", "boolean", True, "feature", "PresentWeatherType has SN/SG/PL/GS"),
    Column("wx_thunder", "boolean", True, "feature", "PresentWeatherType has TS"),
    Column("wx_fog", "boolean", True, "feature", "PresentWeatherType has FG/BR/HZ"),
    Column("wx_freezing", "boolean", True, "feature", "PresentWeatherType has FZ"),
    Column("wx_intensity", "Int8", True, "feature", "Max intensity: 0 none, 1 light (-), 2 moderate, 3 heavy (+)"),
)

WEATHER_HOURLY = Schema(
    name="weather_hourly",
    path="data/clean/weather_hourly.parquet",
    columns=(
        Column("airport", "string", False, "key", "IATA code (top-30 origins)"),
        Column("hour_end_utc", UTC, False, "key", "End of the hour; the row is the state of the weather as of this instant"),
        Column("obs_time_utc", UTC, True, "meta", "Timestamp of the observation used; <= hour_end_utc. Null if wx_missing"),
    ) + WEATHER_VALUE_COLUMNS + (
        Column("wx_filled", "boolean", False, "meta", "Values forward-filled from an earlier hour (gap <= 3h)"),
        Column("wx_missing", "boolean", False, "feature", "No observation within 3h; values are NaN"),
    ),
    primary_key=("airport", "hour_end_utc"),
    sort_by=("airport", "hour_end_utc"),
    notes="Exactly one row per airport-hour. Built only from observations at or before hour_end_utc.",
)


# ---------------------------------------------------------------------------
# features  (both, src/build_features.py, Step 2)
# Draft: the final feature list is a Step 2 decision.
# ---------------------------------------------------------------------------

def _wx_feature_block(prefix: str) -> Tuple[Column, ...]:
    """Weather from the latest hour_end_utc <= cutoff_ts, plus 3h totals over the hours ending then (D-019)."""
    cols = []
    for c in WEATHER_VALUE_COLUMNS:
        if c.name == "wind_dir_deg":
            # D-019 item 5: a circular value enters as sin/cos so that 359 and 1 degrees are close.
            cols += [
                Column(f"{prefix}_wind_dir_sin", "float64", True, "feature",
                       f"{prefix}: sin of HourlyWindDirection; NaN for VRB or calm"),
                Column(f"{prefix}_wind_dir_cos", "float64", True, "feature",
                       f"{prefix}: cos of HourlyWindDirection; NaN for VRB or calm"),
            ]
        else:
            cols.append(Column(f"{prefix}_{c.name}", c.dtype, True, "feature", f"{prefix}: {c.description}"))
    cols += [
        Column(f"{prefix}_precip_3h_mm", "float64", True, "feature",
               f"{prefix}: precip_mm summed over the 3 hours ending at the joined hour; NaN if any is missing"),
        Column(f"{prefix}_snow_hours_3h", "Int8", True, "feature",
               f"{prefix}: hours with wx_snow among those 3 hours; NaN if any is missing"),
    ]
    if prefix == "dest":
        # D-019 item 4: coverage is separate from station gaps.
        cols.append(Column("dest_wx_covered", "boolean", False, "feature",
                           "dest: destination is a top-30 airport (has a weather station); ~56% of flights"))
    cols.append(Column(f"{prefix}_wx_missing", "boolean", False, "feature",
                       f"{prefix}: no usable weather at cutoff_ts"
                       + (" (covered destinations only; false when dest_wx_covered is false)" if prefix == "dest" else "")))
    return tuple(cols)


FEATURES = Schema(
    name="features",
    path="data/features/features.parquet",
    columns=FLIGHT_KEY_COLUMNS + (
        Column("cutoff_ts", UTC, False, "meta", "sched_dep_utc - 2h"),
        Column("arr_del15", "Int8", False, "target", "Target"),
        # Armaan: schedule and route
        Column("dest", "string", False, "feature", "Destination IATA code"),
        Column("dep_hour_local", "Int8", False, "feature", "Scheduled departure hour, origin local time"),
        Column("day_of_week", "Int8", False, "feature", "1 = Monday ... 7 = Sunday (BTS convention)"),
        Column("month", "Int8", False, "feature", "1-12"),
        Column("is_weekend", "boolean", False, "feature", "Saturday or Sunday"),
        Column("distance_mi", "float64", False, "feature", "Miles"),
        Column("distance_group", "Int8", False, "feature", "BTS DistanceGroup"),
        Column("crs_elapsed_min", "float64", True, "feature", "Scheduled block time"),
        # Armaan: congestion (from flights_all, scheduled -> known in advance)
        Column("origin_sched_deps_hour", "Int32", False, "feature", "Departures scheduled at origin in the same local hour"),
        Column("origin_sched_arrs_hour", "Int32", False, "feature", "Arrivals scheduled at origin in the same local hour"),
        # Armaan: previous leg (D-012)
        Column("prev_leg_status", "string", False, "feature",
               "arrived_on_time | arrived_late | in_air_dep_late | in_air_dep_on_time | not_departed | no_prev_leg"),
        Column("prev_leg_known_delay_min", "float64", True, "feature", "D-012; null for no_prev_leg"),
        Column("sched_turnaround_min", "float64", True, "feature", "D-012; null for no_prev_leg"),
    ) + _wx_feature_block("origin") + _wx_feature_block("dest") + (
        # Achintya: holidays
        Column("days_to_holiday", "Int16", False, "feature", "Signed days to nearest US federal holiday (negative = after)"),
        Column("holiday_window", "boolean", False, "feature", "Within the Thanksgiving or Christmas travel window"),
    ),
    primary_key=FLIGHT_KEY,
    sort_by=("sched_dep_utc", "carrier", "flight_number", "origin"),
    notes="One row per flights_clean row. Contains no NEVER_FEATURE_COLUMNS.",
)

PREV_LEG_STATUSES = (
    "arrived_on_time", "arrived_late", "in_air_dep_late",
    "in_air_dep_on_time", "not_departed", "no_prev_leg",
)


# ---------------------------------------------------------------------------
# transactions  (owner: Achintya, src/mining/transactions.py, Step 3)
# ---------------------------------------------------------------------------

TRANSACTIONS = Schema(
    name="transactions",
    path="data/mining/transactions.parquet",
    columns=FLIGHT_KEY_COLUMNS + (
        Column("items", "object", False, "feature",
               "Sorted list of antecedent items, e.g. ['Carrier=AA', 'Origin=ORD', 'Wx=Snow']"),
        Column("cause", "string", False, "mining_only", "Cause=<dominant delay-cause column>; tie rule decided in Step 3"),
        Column("severity", "string", False, "mining_only", "Severity=15-60 | Severity=60-180 | Severity=180+"),
    ),
    primary_key=FLIGHT_KEY,
    sort_by=("sched_dep_utc", "carrier", "flight_number", "origin"),
    notes="One row per delayed flight (arr_del15 = 1) in flights_clean.",
)


# ---------------------------------------------------------------------------
# rules  (owner: Achintya, src/mining/rules.py, Step 4, D-025)
# ---------------------------------------------------------------------------

RULE_STATUSES = ("kept", "dropped_confidence", "dropped_lift", "dropped_parent")
RULE_MEASURES = ("support", "confidence", "lift", "leverage", "conviction")
# Stability periods (D-025 item 8). All of 2024-25 (the mining data) is the measure columns themselves.
RULE_PERIODS = ("janapr_2425", "janapr_2026")

RULES = Schema(
    name="rules",
    path="data/mining/rules.parquet",
    columns=(
        Column("rule", "string", False, "key", "'A, B -> C' with the antecedent items sorted; '{} -> C' is the base rate"),
        Column("antecedent", "object", False, "mining_only", "Sorted list of antecedent items (one or more)"),
        Column("consequent", "string", False, "mining_only", "Exactly one Cause= or Severity= item; never Cause=Unknown"),
    ) + tuple(
        Column(m, "float64", False, "mining_only", f"{m} on the training transactions (2024-25)"
               + ("; inf when confidence is 1" if m == "conviction" else ""))
        for m in RULE_MEASURES
    ) + (
        Column("antecedent_support", "float64", False, "mining_only", "Support of the antecedent on the training transactions"),
        Column("status", "string", False, "mining_only", "kept | dropped_confidence | dropped_lift | dropped_parent (first filter failed)"),
        Column("beaten_by", "string", True, "mining_only",
               "dropped_parent only: the more general rule (same consequent) with the highest confidence that it fails to beat by the margin"),
    ) + tuple(
        Column(f"rank_{m}", "Int32", True, "mining_only", f"Kept rules only: rank by {m} within the consequent, 1 = highest; ties by rule text")
        for m in RULE_MEASURES
    ) + tuple(
        Column(f"{m}_{p}", "float64", True, "mining_only",
               f"Kept rules only: {m} on {'Jan-Apr 2024-25' if p == 'janapr_2425' else 'Jan-Apr 2026'}; null if the antecedent has no rows there")
        for p in RULE_PERIODS for m in ("support", "confidence", "lift")
    ) + (
        Column("stable", "boolean", True, "mining_only",
               "Kept rules only (null if not checkable): lift > 1 on Jan-Apr 2026, |confidence change| <= 0.05 and "
               "support ratio in [0.5, 2] against Jan-Apr 2024-25"),
        Column("highlight", "boolean", False, "mining_only", "One of the 2 kept, stable rules per consequent with the best mean rank"),
    ),
    primary_key=("rule",),
    sort_by=("consequent", "rule"),
    notes="One row per candidate rule (minimum support met). The 'kept vs. dropped, and why' table (D-025 item 10).",
)



# ---------------------------------------------------------------------------
# test_predictions  (owner: Armaan, src/model/test_run.py, Step 4, D-024 item 6)
# ---------------------------------------------------------------------------

TEST_PREDICTIONS = Schema(
    name="test_predictions",
    path="data/features/test_predictions.parquet",
    columns=FLIGHT_KEY_COLUMNS + (
        Column("arr_del15", "Int8", False, "target", "Target"),
        Column("score", "float64", False, "meta", "Final model's score (probability of arr_del15 = 1)"),
        Column("pred", "Int8", False, "meta", "1 when score >= the frozen validation threshold (saved with the model)"),
        Column("pred_prev_leg_late", "Int8", False, "meta", "D-023 baseline: prev_leg_status arrived_late or in_air_dep_late"),
    ),
    primary_key=FLIGHT_KEY,
    sort_by=("sched_dep_utc", "carrier", "flight_number", "origin"),
    notes="One row per test flight (May-Aug 2026), written once by the single test run. "
          "Join other features from features.parquet on the key. Always-on-time predicts 0 and is not stored.",
)

ALL_SCHEMAS: Dict[str, Schema] = {
    s.name: s for s in (FLIGHTS_ALL, FLIGHTS_CLEAN, WEATHER_HOURLY, FEATURES, TRANSACTIONS, RULES, TEST_PREDICTIONS)
}

# Columns holding a list per row (checked by ``validate``).
LIST_COLUMNS: Dict[str, str] = {"transactions": "items", "rules": "antecedent"}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _dtype_matches(series: pd.Series, expected: str) -> bool:
    if expected == "object":
        return series.dtype == object
    try:
        return series.dtype == pd.api.types.pandas_dtype(expected)
    except TypeError:
        return False


def validate(df: pd.DataFrame, schema: Schema, check_sorted: bool = True) -> pd.DataFrame:
    """Check ``df`` against ``schema`` and return it unchanged if it passes.

    Checks: exact column set and order, dtypes, no nulls in non-nullable columns,
    unique primary key, rows sorted by ``schema.sort_by``, and (for ``features``)
    that no never-feature column is present. Raises ``SchemaError`` listing every
    problem found.
    """
    problems: List[str] = []

    missing = [c for c in schema.names if c not in df.columns]
    extra = [c for c in df.columns if c not in schema.names]
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    if not missing and not extra and list(df.columns) != schema.names:
        problems.append("columns are not in schema order")

    leaked = [c for c in NEVER_FEATURE_COLUMNS if c in df.columns]
    if schema.name == "features" and leaked:
        problems.append(f"never-feature columns present: {leaked}")

    for col in schema.columns:
        if col.name not in df.columns:
            continue
        s = df[col.name]
        if not _dtype_matches(s, col.dtype):
            problems.append(f"{col.name}: dtype {s.dtype}, expected {col.dtype}")
        if not col.nullable:
            n_null = int(s.isna().sum())
            if n_null:
                problems.append(f"{col.name}: {n_null} nulls in a non-nullable column")

    list_col = LIST_COLUMNS.get(schema.name)
    if list_col and list_col in df.columns:
        bad = df[list_col].map(lambda v: not (isinstance(v, (list, tuple)) or hasattr(v, "tolist")))
        if bad.any():
            problems.append(f"{list_col}: {int(bad.sum())} rows are not lists")

    pk = [c for c in schema.primary_key if c in df.columns]
    if len(pk) == len(schema.primary_key):
        n_dup = int(df.duplicated(subset=pk).sum())
        if n_dup:
            problems.append(f"primary key {schema.primary_key}: {n_dup} duplicate rows")

    sort_cols = [c for c in schema.sort_by if c in df.columns]
    if check_sorted and len(sort_cols) == len(schema.sort_by) and len(df) > 1:
        # Compare values, not index labels: labels can repeat (e.g. after pd.concat).
        actual = df[list(schema.sort_by)].reset_index(drop=True)
        expected = actual.sort_values(list(schema.sort_by), kind="mergesort").reset_index(drop=True)
        if not actual.equals(expected):
            problems.append(f"rows not sorted by {schema.sort_by}")

    if problems:
        raise SchemaError(f"{schema.name} failed validation:\n  - " + "\n  - ".join(problems))
    return df


def empty_frame(schema: Schema) -> pd.DataFrame:
    """A zero-row DataFrame with the schema's columns and dtypes (handy for tests)."""
    return pd.DataFrame({c.name: pd.Series(dtype=c.dtype) for c in schema.columns})
