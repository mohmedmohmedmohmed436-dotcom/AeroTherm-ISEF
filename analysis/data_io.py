"""
Loading and cleaning measurement CSV files (shared by analysis, AI and dashboard).

Rules: only rows whose `source` is allowed are returned (default: real Arduino data); a sensor
that reported a fault has NaN in its temperature column - values are never invented or filled.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config

REQUIRED_COLUMNS = ["session_id", "label", "pc_epoch_s", "time_ms", "T1_C", "T2_C",
                    "cooling_state", "sensor1_status", "sensor2_status", "source"]


class NoDataError(RuntimeError):
    """The data file is missing, empty or has the wrong columns."""


def load_measurements(path=None, *, allowed_sources=("arduino",), session=None, label=None) -> pd.DataFrame:
    path = Path(path) if path else config.EXPERIMENTAL_CSV
    if not path.exists():
        raise NoDataError(f"No data file at {path}.  Collect data first:  python aerotherm.py collect")
    try:
        df = pd.read_csv(path, dtype={"session_id": str, "label": str, "sensor1_status": str,
                                      "sensor2_status": str, "source": str}, on_bad_lines="skip")
    except pd.errors.EmptyDataError:
        raise NoDataError(f"{path} is empty.") from None
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise NoDataError(f"{path.name} is missing columns {missing} - was it written by this program?")
    n_raw = len(df)

    df = df[df["source"].isin(list(allowed_sources))].copy()
    for col in ("pc_epoch_s", "time_ms", "T1_C", "T2_C", "cooling_state"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["session_id", "time_ms", "cooling_state"])
    df = df[df["cooling_state"].isin([0, 1])].copy()
    df["label"] = df["label"].fillna("").astype(str)
    for col in ("sensor1_status", "sensor2_status"):
        df[col] = df[col].astype(str).str.upper()
    df = df[df["sensor1_status"].isin(["OK", "ERR"]) & df["sensor2_status"].isin(["OK", "ERR"])].copy()

    ok1 = (df["sensor1_status"] == "OK") & np.isfinite(df["T1_C"])
    ok2 = (df["sensor2_status"] == "OK") & np.isfinite(df["T2_C"])
    df.loc[~ok1, "T1_C"] = np.nan
    df.loc[~ok2, "T2_C"] = np.nan
    df["sensor1_status"] = np.where(ok1, "OK", "ERR")
    df["sensor2_status"] = np.where(ok2, "OK", "ERR")
    df["time_ms"] = df["time_ms"].astype("int64")
    df["cooling_state"] = df["cooling_state"].astype("int64")

    if session is not None:
        df = df[df["session_id"] == session]
    if label is not None:
        df = df[df["label"] == label]
    df = df.sort_values(["session_id", "time_ms"], kind="stable").reset_index(drop=True)
    if len(df):
        t0 = df.groupby("session_id")["time_ms"].transform("min")
        df["t_s"] = (df["time_ms"] - t0) / 1000.0
    else:
        df["t_s"] = pd.Series(dtype=float)
    df.attrs["rows_dropped"] = int(n_raw - len(df))
    return df


def list_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """One row per recording session (oldest first)."""
    rows = []
    for sid, g in df.groupby("session_id", sort=True):
        rows.append({
            "session_id": sid,
            "label": g["label"].iloc[0],
            "rows": len(g),
            "duration_s": (g["time_ms"].max() - g["time_ms"].min()) / 1000.0,
            "cooling_on_pct": 100.0 * float((g["cooling_state"] == 1).mean()),
        })
    return pd.DataFrame(rows, columns=["session_id", "label", "rows", "duration_s", "cooling_on_pct"])


def rate_of_change(df: pd.DataFrame, col: str, k: int = 5) -> np.ndarray:
    """(T[i] - T[i-k]) / elapsed seconds, NaN across sensor faults or lost rows."""
    v = df[col].to_numpy(float)
    t = df["time_ms"].to_numpy(float) / 1000.0
    out = np.full(len(v), np.nan)
    if len(v) > k:
        dt = t[k:] - t[:-k]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (v[k:] - v[:-k]) / dt
        r[(dt <= 0) | (dt > k * config.SAMPLE_PERIOD_S * 1.5)] = np.nan
        out[k:] = r
    return out
