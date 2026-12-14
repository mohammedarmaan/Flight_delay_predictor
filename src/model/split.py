"""Time split of ``features.parquet`` (Step 3; D-005, D-023 item 1).

The split is by the local ``flight_date``, with inclusive bounds and no gap:

* train       2024-01-01 – 2025-12-31
* validation  2026-01-01 – 2026-04-30
* test        2026-05-01 – 2026-08-31

Nothing is written: the label is added in memory. Test rows are read only when a
caller passes ``include_test=True`` (they are filtered out while reading the parquet
file otherwise), so the test set can't be scored by accident before the end.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import pandas as pd

from src import schemas as S

SPLITS = (
    ("train", "2024-01-01", "2025-12-31"),
    ("validation", "2026-01-01", "2026-04-30"),
    ("test", "2026-05-01", "2026-08-31"),
)
SPLIT_NAMES = tuple(name for name, _, _ in SPLITS)


def split_labels(flight_date: pd.Series) -> pd.Series:
    """``train`` / ``validation`` / ``test`` for each local ``flight_date``.

    A date outside every split (or a missing date) is an error, not a silent drop.
    """
    d = pd.to_datetime(flight_date)
    out = pd.Series(pd.NA, index=flight_date.index, dtype="string")
    for name, start, end in SPLITS:
        out[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))] = name
    if out.isna().any():
        bad = d[out.isna()]
        raise ValueError(f"{len(bad)} rows have a flight_date outside every split "
                         f"(first: {bad.iloc[0] if bad.notna().any() else 'missing'})")
    return out


def assign_split(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` with a ``split`` column from its ``flight_date``."""
    return df.assign(split=split_labels(df["flight_date"]))


def load_splits(columns: Optional[Sequence[str]] = None, include_test: bool = False,
                path: str = S.FEATURES.path) -> Dict[str, pd.DataFrame]:
    """Read ``features.parquet`` and return ``{"train": ..., "validation": ...}``.

    ``columns`` limits the columns read (``flight_date`` is always added). Test rows
    are filtered out while reading unless ``include_test=True``; then ``"test"`` is
    added. Each frame keeps the file's row order with a fresh 0..n-1 index.
    """
    cols = None
    if columns is not None:
        cols = list(dict.fromkeys(["flight_date", *columns]))
    filters = None
    if not include_test:
        filters = [("flight_date", "<", pd.Timestamp(SPLITS[2][1]))]
    df = pd.read_parquet(path, columns=cols, filters=filters)
    labels = split_labels(df["flight_date"])
    names = SPLIT_NAMES if include_test else SPLIT_NAMES[:2]
    if not include_test and (labels == "test").any():
        raise RuntimeError("test rows were read without include_test=True")
    return {name: df[(labels == name).to_numpy()].reset_index(drop=True) for name in names}
