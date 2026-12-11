"""
Feature engineering for the T1 forecast: what the model sees, in exactly one place.

Goal: predict T1 (combustion chamber) `horizon_s` seconds ahead.

Feature order (this order is used everywhere - training, live prediction, Arduino export):
    0 T1_C             current T1                          degC
    1 T2_C             current T2 (after the cooling)      degC
    2 dT1_dt_C_per_s   (T1 now - T1 k samples ago) / (k * sample period)   degC/s
    3 dT2_dt_C_per_s   same for T2                                          degC/s
    4 cooling_state    relay state now                      0 = off, 1 = on

Rows are sample-count based (one row per sample period), exactly like the ring buffer an Arduino
would keep.  A window is built only from CONSECUTIVE rows where both sensors were valid - a sensor
fault or a lost row ends the current run, nothing is interpolated or filled.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

import config

DEFAULT_FEATURE_NAMES = ("T1_C", "T2_C", "dT1_dt_C_per_s", "dT2_dt_C_per_s", "cooling_state")
DEFAULT_FEATURE_UNITS = ("degC", "degC", "degC/s", "degC/s", "0=off 1=on")
TARGET = "target_T1_C"
META_COLUMNS = ["session_id", "label", "t_start_ms", "t_now_ms", "t_target_ms"]


@dataclass(frozen=True)
class FeatureSpec:
    horizon_s: int = config.FEATURE_HORIZON_S
    rate_window_s: int = config.FEATURE_RATE_WINDOW_S
    sample_period_s: float = config.SAMPLE_PERIOD_S
    gap_tolerance: float = 0.5            # rows are consecutive if dt is within period * (1 +/- tolerance)
    feature_names: tuple = DEFAULT_FEATURE_NAMES
    feature_units: tuple = DEFAULT_FEATURE_UNITS

    def __post_init__(self) -> None:
        if tuple(self.feature_names) != DEFAULT_FEATURE_NAMES:
            raise ValueError("Only the standard 5-feature set is supported (it is what the Arduino export implements).")

    @property
    def horizon_samples(self) -> int:
        return max(1, int(round(self.horizon_s / self.sample_period_s)))

    @property
    def rate_samples(self) -> int:
        return max(1, int(round(self.rate_window_s / self.sample_period_s)))

    @property
    def history_samples(self) -> int:
        return self.rate_samples + 1       # samples needed to compute one feature vector

    def dt_bounds(self) -> tuple:
        p, tol = self.sample_period_s, self.gap_tolerance
        return p * (1.0 - tol), p * (1.0 + tol)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["feature_names"] = list(self.feature_names)
        d["feature_units"] = list(self.feature_units)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSpec":
        keep = {k: d[k] for k in ("horizon_s", "rate_window_s", "sample_period_s", "gap_tolerance") if k in d}
        return cls(**keep)


# ----------------------------------------------------------------------------- one feature vector
def features_from_history(t1_hist, t2_hist, cooling_state, spec: FeatureSpec) -> np.ndarray:
    """Feature vector from the newest samples (newest LAST).  Used by the live predictor."""
    k = spec.rate_samples
    if len(t1_hist) < k + 1 or len(t2_hist) < k + 1:
        raise ValueError(f"need {k + 1} samples, got {len(t1_hist)}")
    per = k * spec.sample_period_s
    t1n, t1o = float(t1_hist[-1]), float(t1_hist[-1 - k])
    t2n, t2o = float(t2_hist[-1]), float(t2_hist[-1 - k])
    return np.array([t1n, t2n, (t1n - t1o) / per, (t2n - t2o) / per, float(cooling_state)], dtype=float)


# ----------------------------------------------------------------------------- segments and windows
def split_segments(df: pd.DataFrame, spec: FeatureSpec) -> list:
    """Runs of consecutive rows (one sample period apart) with BOTH sensors valid."""
    lo, hi = spec.dt_bounds()
    segments = []
    for _, g in df.groupby("session_id", sort=True):
        g = g.sort_values("time_ms", kind="stable")
        valid = (g["sensor1_status"].eq("OK") & g["sensor2_status"].eq("OK")
                 & g["T1_C"].notna() & g["T2_C"].notna()).to_numpy()
        tm = g["time_ms"].to_numpy(dtype=float)
        dt = np.diff(tm, prepend=np.nan) / 1000.0
        prev_valid = np.concatenate(([False], valid[:-1]))
        cont = valid & prev_valid & (dt >= lo) & (dt <= hi)
        starts = valid & ~cont
        g = g.assign(_seg=np.cumsum(starts))[valid]
        for _, seg in g.groupby("_seg", sort=True):
            segments.append(seg.reset_index(drop=True))
    return segments


def _empty_windows(spec: FeatureSpec) -> pd.DataFrame:
    return pd.DataFrame(columns=list(spec.feature_names) + [TARGET] + META_COLUMNS)


def build_windows(df: pd.DataFrame, spec: FeatureSpec | None = None) -> pd.DataFrame:
    """One row per (feature vector, target) pair, sorted by time."""
    spec = spec or FeatureSpec()
    k, horizon, per = spec.rate_samples, spec.horizon_samples, spec.sample_period_s
    frames = []
    for seg in split_segments(df, spec):
        n = len(seg)
        if n < k + horizon + 1:
            continue
        t1 = seg["T1_C"].to_numpy(float)
        t2 = seg["T2_C"].to_numpy(float)
        cool = seg["cooling_state"].to_numpy(float)
        tm = seg["time_ms"].to_numpy(np.int64)
        i = np.arange(k, n - horizon)
        x = np.column_stack([t1[i], t2[i], (t1[i] - t1[i - k]) / (k * per),
                             (t2[i] - t2[i - k]) / (k * per), cool[i]])
        w = pd.DataFrame(x, columns=list(spec.feature_names))
        w[TARGET] = t1[i + horizon]
        w["session_id"] = seg["session_id"].iloc[0]
        w["label"] = seg["label"].iloc[0] if "label" in seg.columns else ""
        w["t_start_ms"] = tm[i - k]
        w["t_now_ms"] = tm[i]
        w["t_target_ms"] = tm[i + horizon]
        frames.append(w)
    if not frames:
        return _empty_windows(spec)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["session_id", "t_now_ms"], kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------- chronological split
@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_cut: tuple | None      # (session_id, t_now_ms) of the last training window (before purging)
    val_cut: tuple | None


def _le(windows: pd.DataFrame, cut: tuple) -> pd.Series:
    sid, t = cut
    s, tn = windows["session_id"], windows["t_now_ms"]
    return (s < sid) | ((s == sid) & (tn <= t))


def _purge(earlier: pd.DataFrame, *later_sets: pd.DataFrame) -> pd.DataFrame:
    """Drop windows of `earlier` whose feature+target time span reaches into a later set (same session)."""
    if earlier.empty:
        return earlier
    keep = np.ones(len(earlier), dtype=bool)
    for later in later_sets:
        if later.empty:
            continue
        first_start = later.groupby("session_id")["t_start_ms"].min()
        threshold = earlier["session_id"].map(first_start)          # NaN if that session is not in `later`
        keep &= ~(earlier["t_target_ms"] >= threshold).to_numpy()
    return earlier[keep]


def split_by_cuts(windows: pd.DataFrame, train_cut: tuple, val_cut: tuple) -> Split:
    """Chronological split at fixed cut points (so a saved model can be re-evaluated on new data)."""
    le_train = _le(windows, train_cut)
    le_val = _le(windows, val_cut)
    train, val, test = windows[le_train], windows[le_val & ~le_train], windows[~le_val]
    train = _purge(train, val, test)
    val = _purge(val, test)
    return Split(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True),
                 tuple(train_cut), tuple(val_cut))


def split_chronological(windows: pd.DataFrame, train_frac: float = config.TRAIN_FRAC,
                        val_frac: float = config.VAL_FRAC) -> Split:
    """Oldest 60 % train, next 20 % validation, newest 20 % test - never shuffled - with the windows that
    overlap a neighbouring set removed (no data leakage)."""
    n = len(windows)
    if n < 3:
        empty = windows.iloc[0:0]
        return Split(windows, empty, empty, None, None)
    i_tr = max(1, int(n * train_frac))
    i_va = max(i_tr + 1, int(n * (train_frac + val_frac)))
    i_va = min(i_va, n - 1)
    train_cut = (str(windows["session_id"].iloc[i_tr - 1]), int(windows["t_now_ms"].iloc[i_tr - 1]))
    val_cut = (str(windows["session_id"].iloc[i_va - 1]), int(windows["t_now_ms"].iloc[i_va - 1]))
    return split_by_cuts(windows, train_cut, val_cut)


def check_no_overlap(split: Split) -> list:
    """Return a list of problems (empty = no leakage between the three sets)."""
    problems = []
    pairs = (("train", split.train, "val", split.val), ("train", split.train, "test", split.test),
             ("val", split.val, "test", split.test))
    for na, a, nb, b in pairs:
        if a.empty or b.empty:
            continue
        a_end = a.groupby("session_id")["t_target_ms"].max()
        b_start = b.groupby("session_id")["t_start_ms"].min()
        for sid in a_end.index.intersection(b_start.index):
            if a_end[sid] >= b_start[sid]:
                problems.append(f"{na} and {nb} overlap in session {sid}")
    return problems
