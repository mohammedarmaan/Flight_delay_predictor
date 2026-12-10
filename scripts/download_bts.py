"""
Download BTS Reporting Carrier On-Time Performance data (prezipped monthly files)
for Jan 2024 - Aug 2026 (the project window), keep only the project columns, and save as Parquet.

Requirements:  pip install requests pandas pyarrow
Run:           python scripts/download_bts.py   (from the repo root)
"""
import os
import time
import zipfile
import requests
import pandas as pd

YEARS = [2024, 2025, 2026]
MONTHS = range(1, 13)
LAST_MONTH = (2026, 8)    # project window ends Aug 2026; later months would change the raw counts
BASE = ("https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")

RAW_DIR = "data/raw"          # zip files land here
CLEAN_DIR = "data/clean"      # trimmed parquet files land here
DELETE_ZIP_AFTER = False      # set True to save disk space

KEEP = [
    # time
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate",
    # airline
    "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    # airports
    "OriginAirportID", "Origin", "OriginCityName", "OriginState",
    "DestAirportID", "Dest", "DestCityName", "DestState",
    # schedule (legal features)
    "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "DepTimeBlk", "ArrTimeBlk",
    "Distance", "DistanceGroup",
    # target + filters
    "ArrDel15", "ArrDelay", "Cancelled", "Diverted",
    # only for previous-leg propagation feature
    "DepTime", "ArrTime", "DepDelay", "DepDel15",
    # only for pattern mining (post-hoc)
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
    "LateAircraftDelay", "ArrivalDelayGroups",
]


def download(url, path, retries=3):
    """Stream a file to disk; skip if it already exists."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"  already have {os.path.basename(path)}")
        return True
    for attempt in range(1, retries + 1):
        try:
            # BTS has had certificate issues; set verify=False only if you hit SSL errors
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                tmp = path + ".part"
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                os.replace(tmp, path)
            return True
        except Exception as e:
            print(f"  attempt {attempt} failed: {e}")
            time.sleep(5 * attempt)
    return False


def zip_to_parquet(zip_path, out_path):
    """Read the CSV inside the zip, keep project columns, write Parquet."""
    with zipfile.ZipFile(zip_path) as z:
        csv_name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f, usecols=KEEP, low_memory=False)
    df.to_parquet(out_path, index=False)
    return len(df)


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(CLEAN_DIR, exist_ok=True)
    total, failed = 0, []

    for y in YEARS:
        for m in MONTHS:
            if (y, m) > LAST_MONTH:
                break
            url = BASE.format(y=y, m=m)
            zip_path = os.path.join(RAW_DIR, f"ontime_{y}_{m:02d}.zip")
            out_path = os.path.join(CLEAN_DIR, f"ontime_{y}_{m:02d}.parquet")
            print(f"{y}-{m:02d}")

            if os.path.exists(out_path):
                print("  parquet exists, skipping")
                continue
            if not download(url, zip_path):
                failed.append(f"{y}-{m:02d}")
                continue

            n = zip_to_parquet(zip_path, out_path)
            total += n
            print(f"  saved {n:,} rows")
            if DELETE_ZIP_AFTER:
                os.remove(zip_path)

    print(f"\nDone. {total:,} new rows saved to {CLEAN_DIR}/")
    if failed:
        print("Failed months (re-run the script to retry):", ", ".join(failed))


if __name__ == "__main__":
    main()