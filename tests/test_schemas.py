"""Tests for the handoff contract in src/schemas.py (D-014)."""
import pandas as pd
import pytest

from src import schemas as S

SCHEMAS = list(S.ALL_SCHEMAS.values())
IDS = [s.name for s in SCHEMAS]


def _valid_frame(schema, n=3):
    """A small frame that satisfies ``schema``: unique key, sorted, no nulls."""
    base = pd.Timestamp("2024-01-01 06:00", tz="UTC")
    data = {}
    for c in schema.columns:
        if c.dtype == S.UTC:
            values = [base + pd.Timedelta(hours=i) for i in range(n)]
        elif c.dtype == S.DATE:
            values = [pd.Timestamp("2024-01-01")] * n
        elif c.dtype == "string":
            # A string primary key on its own (rules.rule) needs distinct values.
            values = [f"X{i}" for i in range(n)] if schema.primary_key == (c.name,) else ["X"] * n
        elif c.dtype == "boolean":
            values = [False] * n
        elif c.dtype == "object":
            values = [["Carrier=AA", "Origin=ATL"] for _ in range(n)]
        else:  # Int*, float64
            values = list(range(n))
        data[c.name] = pd.Series(values, dtype=None if c.dtype == "object" else c.dtype)
    return pd.DataFrame(data)


# --- structure of the contract ---------------------------------------------

@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_column_names_unique(schema):
    assert len(schema.names) == len(set(schema.names))


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_key_and_sort_columns_exist(schema):
    for col in schema.primary_key + schema.sort_by:
        assert col in schema.names


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_key_columns_not_nullable(schema):
    for col in schema.primary_key:
        assert not schema.column(col).nullable


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_timestamps_are_utc(schema):
    """Rule 6 / D-011: every *_utc column and cutoff_ts is tz-aware UTC."""
    for c in schema.columns:
        if c.name.endswith("_utc") or c.name == "cutoff_ts":
            assert c.dtype == S.UTC, c.name


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_outputs_go_to_allowed_folders(schema):
    """Rule 7: outputs are parquet under data/clean, data/features or data/mining."""
    assert schema.path.endswith(".parquet")
    assert schema.path.startswith(("data/clean/", "data/features/", "data/mining/"))


def test_features_has_no_never_feature_columns():
    assert not set(S.FEATURES.names) & set(S.NEVER_FEATURE_COLUMNS)
    assert not S.FEATURES.by_role("never_feature", "mining_only")


def test_features_has_target_and_cutoff():
    assert S.FEATURES.by_role("target") == ["arr_del15"]
    assert "cutoff_ts" in S.FEATURES.names


def test_flights_clean_target_not_nullable():
    assert not S.FLIGHTS_CLEAN.column("arr_del15").nullable


@pytest.mark.parametrize("schema", [S.WEATHER_HOURLY, S.FEATURES], ids=["weather_hourly", "features"])
def test_weather_columns_use_metric_units(schema):
    """LCDv2 reports metric units (checked 2026-12-08); no imperial weather column names."""
    imperial = ("_f", "_mph", "_inhg", "_in", "_mi")
    weather = [n for n in schema.names if n != "distance_mi"]
    assert not [n for n in weather if n.endswith(imperial)]


def test_features_weather_block_follows_d019():
    """D-019 items 4 and 5: wind direction as sin/cos, and destination coverage split from gaps."""
    names = S.FEATURES.names
    for prefix in ("origin", "dest"):
        assert f"{prefix}_wind_dir_deg" not in names
        assert {f"{prefix}_wind_dir_sin", f"{prefix}_wind_dir_cos"} <= set(names)
        assert {f"{prefix}_precip_3h_mm", f"{prefix}_snow_hours_3h", f"{prefix}_wx_missing"} <= set(names)
    assert "origin_wx_covered" not in names
    covered = S.FEATURES.column("dest_wx_covered")
    assert covered.dtype == "boolean" and not covered.nullable and covered.role == "feature"
    assert names.index("dest_wx_covered") < names.index("dest_wx_missing")
    assert "wind_dir_deg" in S.WEATHER_HOURLY.names  # the hourly table keeps degrees


def test_prev_leg_statuses_match_d012():
    desc = S.FEATURES.column("prev_leg_status").description
    assert all(status in desc for status in S.PREV_LEG_STATUSES)
    assert len(S.PREV_LEG_STATUSES) == 6


# --- validate() accepts good frames ----------------------------------------

@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_empty_frame_validates(schema):
    S.validate(S.empty_frame(schema), schema)


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_valid_frame_validates_and_is_returned(schema):
    df = _valid_frame(schema)
    assert S.validate(df, schema) is df


# --- validate() rejects bad frames -----------------------------------------

def _expect_error(df, schema, fragment):
    with pytest.raises(S.SchemaError, match=fragment):
        S.validate(df, schema)


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_rejects_missing_column(schema):
    df = _valid_frame(schema).drop(columns=schema.names[-1])
    _expect_error(df, schema, "missing columns")


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_rejects_extra_column(schema):
    df = _valid_frame(schema).assign(surprise=1)
    _expect_error(df, schema, "unexpected columns")


def test_rejects_wrong_column_order():
    df = _valid_frame(S.WEATHER_HOURLY)
    cols = df.columns.tolist()
    cols[-1], cols[-2] = cols[-2], cols[-1]
    _expect_error(df[cols], S.WEATHER_HOURLY, "schema order")


def test_rejects_wrong_dtype():
    df = _valid_frame(S.WEATHER_HOURLY)
    df["temp_c"] = df["temp_c"].astype("string")
    _expect_error(df, S.WEATHER_HOURLY, "temp_c: dtype")


def test_rejects_naive_timestamp():
    df = _valid_frame(S.FLIGHTS_CLEAN)
    df["cutoff_ts"] = df["cutoff_ts"].dt.tz_localize(None)
    _expect_error(df, S.FLIGHTS_CLEAN, "cutoff_ts: dtype")


def test_rejects_null_in_non_nullable_column():
    df = _valid_frame(S.FLIGHTS_CLEAN)
    df.loc[0, "arr_del15"] = pd.NA
    _expect_error(df, S.FLIGHTS_CLEAN, "arr_del15: 1 nulls")


def test_allows_null_in_nullable_column():
    df = _valid_frame(S.FLIGHTS_CLEAN)
    df.loc[0, "arr_actual_utc"] = pd.NaT
    S.validate(df, S.FLIGHTS_CLEAN)


def test_rejects_duplicate_primary_key():
    df = _valid_frame(S.WEATHER_HOURLY)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df = df.sort_values(list(S.WEATHER_HOURLY.sort_by), kind="mergesort", ignore_index=True)
    _expect_error(df, S.WEATHER_HOURLY, "duplicate rows")


def test_rejects_unsorted_rows():
    df = _valid_frame(S.FLIGHTS_CLEAN).iloc[::-1].reset_index(drop=True)
    _expect_error(df, S.FLIGHTS_CLEAN, "not sorted")


def test_rejects_unsorted_rows_with_repeated_index_labels():
    """D-014 review item 2: repeated index labels (e.g. pd.concat) must not hide bad order."""
    df = _valid_frame(S.WEATHER_HOURLY, n=2).iloc[::-1]
    df.index = [0, 0]
    _expect_error(df, S.WEATHER_HOURLY, "not sorted")


def test_sorted_rows_with_shuffled_index_labels_pass():
    df = _valid_frame(S.WEATHER_HOURLY)
    df.index = [7, 3, 5]
    S.validate(df, S.WEATHER_HOURLY)


@pytest.mark.parametrize("schema", SCHEMAS, ids=IDS)
def test_key_role_only_on_primary_key_columns(schema):
    """D-014 review item 4: role 'key' means 'part of the primary key'."""
    assert set(schema.by_role("key")) <= set(schema.primary_key)


def test_unsorted_allowed_when_check_disabled():
    df = _valid_frame(S.FLIGHTS_CLEAN).iloc[::-1].reset_index(drop=True)
    S.validate(df, S.FLIGHTS_CLEAN, check_sorted=False)


@pytest.mark.parametrize("leaky", ["arr_delay_min", "dep_actual_utc", "late_aircraft_delay_min", "cancelled"])
def test_rejects_never_feature_column_in_features(leaky):
    df = _valid_frame(S.FEATURES).assign(**{leaky: 0.0})
    _expect_error(df, S.FEATURES, "never-feature columns present")


def test_rejects_non_list_items_in_transactions():
    df = _valid_frame(S.TRANSACTIONS)
    df["items"] = "Carrier=AA"
    _expect_error(df, S.TRANSACTIONS, "not lists")


def test_reports_every_problem_at_once():
    df = _valid_frame(S.FLIGHTS_CLEAN).drop(columns="dest").assign(surprise=1)
    with pytest.raises(S.SchemaError) as exc:
        S.validate(df, S.FLIGHTS_CLEAN)
    assert "missing columns" in str(exc.value)
    assert "unexpected columns" in str(exc.value)
