# build_nrlmsise_table.py
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from nrlmsise_core import nrlmsise_batch, Forcing

#====User inputs=====================================================
MODEL_TIME_ISO = "1967-10-19T17:39:00"
LATITUDE_DEG = 34.0
LONGITUDE_DEG = -64.0

ALT_MIN_KM = 0.0
ALT_MAX_KM = 200.0
ALT_STEP_KM = 1.0

SPACE_WEATHER_FILE = "space_weather_all.csv"   # .csv/.txt/.tsv or .xlsx
OUTPUT_CSV = "NRLMSISE00_table.csv"

#  column names from space weather table
DATE_COL_CANDIDATES = ["DATE"]
F107_COL_CANDIDATES = ["F10.7_OBS", "F10_7_OBS"]
F107A_COL_CANDIDATES = ["F10.7_OBS_CENTER81", "F10_7_OBS_CENTER81"]  # 81-day avg observed
AP_COL_CANDIDATES = ["AP_AVG", "AP"]
#====================================================================


def find_col(df: pd.DataFrame, candidates, label: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Could not find {label} column. Tried: {candidates}\nAvailable: {list(df.columns)}")


def load_space_weather_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Space weather file not found: {path}")

    if p.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(p)
    else:
        # auto-detect comma/tab/space separated text
        df = pd.read_csv(p, sep=None, engine="python")

    return df


def forcing_from_date(df: pd.DataFrame, model_dt: datetime) -> Forcing:
    date_col = find_col(df, DATE_COL_CANDIDATES, "date")
    f107_col = find_col(df, F107_COL_CANDIDATES, "F10.7 observed")
    f107a_col = find_col(df, F107A_COL_CANDIDATES, "F10.7 observed 81-day average")
    ap_col = find_col(df, AP_COL_CANDIDATES, "AP average")

    df = df.copy()
    df["_date_norm"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()

    target_day = pd.Timestamp(model_dt.date())
    prev_day = target_day - pd.Timedelta(days=1)

    row_today = df.loc[df["_date_norm"] == target_day]
    row_prev = df.loc[df["_date_norm"] == prev_day]

    if row_today.empty:
        raise ValueError(f"No space weather entry found for model date {target_day.date()}")
    if row_prev.empty:
        raise ValueError(
            f"No space weather entry found for previous day {prev_day.date()} "
            f"(needed for F10.7)"
        )

    r_today = row_today.iloc[0]
    r_prev = row_prev.iloc[0]

    # NRLMSISE convention:
    #   f107  = previous day's daily F10.7
    #   f107a = 81-day average (current day)
    #   ap    = daily AP (current day)
    f107 = float(r_prev[f107_col])
    f107a = float(r_today[f107a_col])
    ap = float(r_today[ap_col])

    if any(pd.isna(v) for v in [f107, f107a, ap]):
        raise ValueError(
            f"Missing forcing value(s): "
            f"f107(prev day)={f107}, f107a(today)={f107a}, ap(today)={ap}"
        )

    return Forcing(f107=f107, f107a=f107a, ap=ap)


def main():
    model_time = datetime.fromisoformat(MODEL_TIME_ISO)

    # Load forcing from external table
    sw_df = load_space_weather_table(SPACE_WEATHER_FILE)
    forcing = forcing_from_date(sw_df, model_time)

    # Altitude sweep
    alts = np.round(np.arange(ALT_MIN_KM, ALT_MAX_KM + ALT_STEP_KM, ALT_STEP_KM), 6).tolist()

    points = product([model_time], [LATITUDE_DEG], [LONGITUDE_DEG], alts)
    out_df = nrlmsise_batch(points, forcing=forcing)

    out_df.to_csv(OUTPUT_CSV, index=False)

    print(f"Wrote {len(out_df)} rows -> {OUTPUT_CSV}")
    print(f"Date used: {model_time.date()} (f107 from {(model_time.date() - pd.Timedelta(days=1))})")
    print(f"Forcing used: f107(prev day)={forcing.f107}, f107a(today)={forcing.f107a}, ap(today)={forcing.ap}")
    print(f"Altitude range: {ALT_MIN_KM} to {ALT_MAX_KM} km, step {ALT_STEP_KM} km")


if __name__ == "__main__":
    main()