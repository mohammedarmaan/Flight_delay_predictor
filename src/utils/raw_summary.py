"""Print raw row counts and sample rows for the BTS and weather downloads.

Used in Step 0 to check that both machines reproduce the same raw counts:
  N = all BTS flights, M = flights from the top-30 origins, K = weather rows.

Run from the repo root:  python -m src.utils.raw_summary
"""
import glob

import pandas as pd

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
    print("K =", len(wx))
    print(wx.filter(regex="STATION|DATE|DryBulb|WindSpeed|Visibility|Precip|PresentWeather")
          .head(5).to_markdown())


if __name__ == "__main__":
    main()
