"""Print raw row counts and sample rows for the BTS and weather downloads.

Checks that both machines have the same raw data:
  N = all BTS flights, M = flights from the top-30 origins,
  K = weather rows inside the D-015 window (LST DATE < 2026-09-01T06:00).
The weather files are also checked against scripts/weather_manifest.csv (D-015 rule 7).

Run from the repo root:  python -m src.utils.raw_summary
"""
import glob

import pandas as pd

from src.weather import manifest

BTS_GLOB = "data/clean/ontime_*.parquet"
WEATHER_GLOB = "data/weather/*.parquet"


def main():
    bts = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(BTS_GLOB)))
    top = bts["Origin"].value_counts().head(30).index
    print("N =", len(bts), " M =", bts["Origin"].isin(top).sum())
    print(bts[["FlightDate", "Reporting_Airline", "Tail_Number", "Origin", "Dest", "CRSDepTime",
               "DepDelay", "ArrDelay", "ArrDel15", "WeatherDelay", "LateAircraftDelay"]]
          .dropna(subset=["WeatherDelay"]).head(5).to_markdown())

    wx = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(WEATHER_GLOB)))
    print("K =", int(manifest.in_window(wx["DATE"]).sum()), f" (all rows in files: {len(wx)})")
    print(wx.filter(regex="STATION|DATE|DryBulb|WindSpeed|Visibility|Precip|PresentWeather")
          .head(5).to_markdown())

    problems = manifest.check_manifest()
    print("weather manifest: match" if not problems
          else "weather manifest: MISMATCH\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main()
