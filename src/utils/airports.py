"""Shared airport facts (D-016 rule 1): the fixed top-30 list and one timezone source.

Both src/flights/ and src/weather/ take airport timezones from here.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable

import airportsdata

# The 30 busiest origins, Jan 2024 - Aug 2026 (also the 30 busiest over the training
# months alone, and exactly the 30 weather stations). Written out, never recomputed.
# #30 is DAL (190,989 flights); #31 is STL (171,402).
TOP30 = (
    "ATL", "AUS", "BNA", "BOS", "BWI", "CLT", "DAL", "DCA", "DEN", "DFW",
    "DTW", "EWR", "FLL", "IAH", "JFK", "LAS", "LAX", "LGA", "MCO", "MDW",
    "MIA", "MSP", "ORD", "PHL", "PHX", "SAN", "SEA", "SFO", "SLC", "TPA",
)

# Airport codes that changed during the study window, mapped to the code used
# throughout the project (D-016 rule 2). West Palm Beach became DJT in Aug 2026.
CODE_ALIASES: Dict[str, str] = {"DJT": "PBI"}


def canonical_code(code: str) -> str:
    """The project's code for an airport (DJT -> PBI; everything else unchanged)."""
    return CODE_ALIASES.get(code, code)


@lru_cache(maxsize=1)
def _iata() -> dict:
    return airportsdata.load("IATA")


def airport_tz(code: str) -> str:
    """IANA timezone of an airport. Raises KeyError if it isn't known."""
    rec = _iata().get(canonical_code(code))
    if not rec or not rec.get("tz"):
        raise KeyError(f"no timezone for airport {code!r}")
    return rec["tz"]


def tz_map(codes: Iterable[str]) -> Dict[str, str]:
    """{code: IANA timezone} for every code given. Raises KeyError listing all unknown codes."""
    out, missing = {}, []
    for c in sorted(set(codes)):
        try:
            out[c] = airport_tz(c)
        except KeyError:
            missing.append(c)
    if missing:
        raise KeyError(f"no timezone for airports {missing}")
    return out
