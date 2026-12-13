"""
Download NOAA LCD v2 station-year weather files for the busiest airports in your
BTS data (2024-2026), keep the hourly columns, and save as Parquet.

Requirements:  pip install requests pandas pyarrow
Run:           python scripts/download_weather.py   (from the repo root)
Assumes the BTS Parquet files are in data/clean/ (from scripts/download_bts.py).

D-015 rule 7: NOAA keeps revising these files, so a fresh download will not
reproduce the project's data. The team uses a frozen copy (Armaan's Dec 10
download), and scripts/weather_manifest.csv is the source of truth. Check a copy
with:  python -m src.weather.manifest
This script stays for documentation and recovery.
"""
import glob
import io
import os
import time
import requests
import pandas as pd

YEARS = [2024, 2025, 2026]
TOP_N = 30
BTS_DIR = "data/clean"
OUT_DIR = "data/weather"
# D-015 rule 7: keep only rows with local-standard-time DATE before this instant.
# Must equal CAP_LST in src/weather/manifest.py (tested).
CAP_LST = "2026-09-01T06:00"

# Direct file URL. The NOAA docs show it behind "index.html#v2/access/...";
# the "#" part is a browser view, so try the plain path first, then the other forms.
URL_PATTERNS = [
    "https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/{y}/LCD_{s}_{y}.csv",
    "https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/{y}/LCD_{s}_{y}.csv.gz",
]

# Airport (IATA) -> LCD station ID (USW000 + 5-digit WBAN number).
# VERIFY: the script prints the station NAME from each file so you can confirm
# it is the right airport. Fix any wrong ID using https://ncei.noaa.gov/maps/lcd/
STATIONS = {
    "ATL": "USW00013874", "ORD": "USW00094846", "DFW": "USW00003927",
    "DEN": "USW00003017", "LAX": "USW00023174", "JFK": "USW00094789",
    "LGA": "USW00014732", "EWR": "USW00014734", "BOS": "USW00014739",
    "SFO": "USW00023234", "SEA": "USW00024233", "LAS": "USW00023169",
    "PHX": "USW00023183", "MCO": "USW00012815", "MIA": "USW00012839",
    "CLT": "USW00013881", "IAH": "USW00012960", "MSP": "USW00014922",
    "DTW": "USW00094847", "PHL": "USW00013739", "BWI": "USW00093721",
    "DCA": "USW00013743", "IAD": "USW00093738", "SLC": "USW00024127",
    "SAN": "USW00023188", "TPA": "USW00012842", "FLL": "USW00012849",
    "MDW": "USW00014819", "BNA": "USW00013897", "AUS": "USW00013904",
    "HOU": "USW00012918", "DAL": "USW00013960", "STL": "USW00013994",
    "PDX": "USW00024229", "MCI": "USW00003947", "RDU": "USW00013722",
    "MSY": "USW00012916", "SJC": "USW00023293", "OAK": "USW00023230",
    "SMF": "USW00093225",
}

META_COLS = ["STATION", "DATE", "NAME", "LATITUDE", "LONGITUDE", "REPORT_TYPE", "SOURCE"]


def top_airports(n):
    """Busiest origin airports in your own BTS data."""
    files = sorted(glob.glob(os.path.join(BTS_DIR, "*.parquet")))
    counts = pd.concat(pd.read_parquet(f, columns=["Origin"]) for f in files)["Origin"].value_counts()
    return list(counts.head(n).index)


def fetch(station, year, retries=3):
    for pattern in URL_PATTERNS:
        url = pattern.format(y=year, s=station)
        for attempt in range(1, retries + 1):
            try:
                r = requests.get(url, timeout=120)
                if r.status_code == 404:
                    break                      # try next URL pattern
                r.raise_for_status()
                comp = "gzip" if url.endswith(".gz") else None
                return pd.read_csv(io.BytesIO(r.content), compression=comp, low_memory=False)
            except Exception as e:
                print(f"    {url} attempt {attempt}: {e}")
                time.sleep(3 * attempt)
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    airports = top_airports(TOP_N)
    missing = [a for a in airports if a not in STATIONS]
    if missing:
        print("No station ID listed for:", missing, "- add them to STATIONS.")
    failed = []

    for ap in airports:
        st = STATIONS.get(ap)
        if not st:
            continue
        for y in YEARS:
            out = os.path.join(OUT_DIR, f"{ap}_{y}.parquet")
            if os.path.exists(out):
                print(f"{ap} {y}: exists, skipping")
                continue
            df = fetch(st, y)
            if df is None:
                failed.append(f"{ap} {y}")
                continue
            keep = [c for c in df.columns if c in META_COLS or c.startswith("Hourly")]
            df = df[keep]
            df = df[df["DATE"].astype(str) < CAP_LST].copy()
            df.insert(0, "Airport", ap)
            df.to_parquet(out, index=False)
            name = df["NAME"].iloc[0] if "NAME" in df else "?"
            print(f"{ap} {y}: {len(df):,} rows  | station: {name}")

    print("\nDone.")
    if failed:
        print("Failed (check URL / station ID):", ", ".join(failed))


if __name__ == "__main__":
    main()