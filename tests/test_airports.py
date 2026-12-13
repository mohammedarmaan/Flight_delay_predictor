"""Tests for src/utils/airports.py (D-016 rule 1 and 2)."""
import pytest

from src.utils import airports as A


def test_top30_has_30_unique_codes():
    assert len(A.TOP30) == 30
    assert len(set(A.TOP30)) == 30


def test_top30_is_sorted_and_includes_the_boundary_airport():
    assert list(A.TOP30) == sorted(A.TOP30)
    assert "DAL" in A.TOP30 and "STL" not in A.TOP30


def test_every_top30_airport_has_a_timezone():
    for code in A.TOP30:
        assert A.airport_tz(code)


def test_djt_is_pbi():
    assert A.canonical_code("DJT") == "PBI"
    assert A.airport_tz("DJT") == A.airport_tz("PBI") == "America/New_York"


def test_known_zones():
    assert A.airport_tz("PHX") == "America/Phoenix"
    assert A.airport_tz("HNL") == "Pacific/Honolulu"
    assert A.airport_tz("GUM") == "Pacific/Guam"


def test_unknown_airport_raises():
    with pytest.raises(KeyError):
        A.airport_tz("XXX")
    with pytest.raises(KeyError, match="XXX"):
        A.tz_map(["ATL", "XXX"])
