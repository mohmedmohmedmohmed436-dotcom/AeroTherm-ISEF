"""
Scientific figures (matplotlib object API - no pyplot state, so it is safe in threads/Streamlit).
Every figure has a title, labelled axes with units, a legend and a grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import config
from analysis.data_io import rate_of_change

C_T1 = "#c0392b"
C_T2 = "#1f6fb2"
C_COOL = "#2e8b57"
C_GREY = "#555555"
XLABEL = "Time since start of session (s)"
TLABEL = "Temperature (\u00b0C)"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


def _with_gaps(x, y, max_dt: float):
    """Insert NaN where x jumps by more than max_dt so the line is not drawn across lost data."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 2:
        return x, y
    jumps = np.where(np.diff(x) > max_dt)[0]
    if len(jumps) == 0:
        return x, y
    return np.insert(x, jumps + 1, np.nan), np.insert(y, jumps + 1, np.nan)


def save_fig(fig: Figure, path) -> str:
    path = str(path)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    return path


def _sessions(df: pd.DataFrame, limit: int = 8) -> list:
    ids = sorted(df["session_id"].unique())
    return ids[-limit:]


def _name(df: pd.DataFrame, sid: str) -> str:
    label = df.loc[df["session_id"] == sid, "label"].iloc[0]
    return f"{sid} ({label})" if label else sid


def fig_single_channel(df: pd.DataFrame, col: str, title: str, color: str, banner: str = "") -> Figure:
    """One temperature channel versus time, one line per session."""
    fig = Figure(figsize=(10, 4.6))
    ax = fig.subplots()
    gap_s = config.GAP_THRESHOLD_MS / 1000.0
    ids = _sessions(df)
    shades = np.linspace(1.0, 0.45, max(len(ids), 1))
    for i, sid in enumerate(ids):
        g = df[df["session_id"] == sid]
        x, y = _with_gaps(g["t_s"], g[col], gap_s)
        ax.plot(x, y, lw=1.5, color=color, alpha=float(shades[i]), label=_name(df, sid))
    _style(ax, title + (f"   [{banner}]" if banner else ""), XLABEL, TLABEL)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def fig_t1_t2(df: pd.DataFrame, banner: str = "") -> Figure:
    """T1 and T2 of ONE session together."""
    fig = Figure(figsize=(10, 4.8))
    ax = fig.subplots()
    gap_s = config.GAP_THRESHOLD_MS / 1000.0
    for col, color, name in (("T1_C", C_T1, config.SENSOR_ROLES["T1"]), ("T2_C", C_T2, config.SENSOR_ROLES["T2"])):
        x, y = _with_gaps(df["t_s"], df[col], gap_s)
        ax.plot(x, y, lw=1.6, color=color, label=name)
    sid = df["session_id"].iloc[0] if len(df) else ""
    _style(ax, f"T1 and T2 - session {sid}" + (f"   [{banner}]" if banner else ""), XLABEL, TLABEL)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def fig_rates(df: pd.DataFrame, window_s: int = 5, banner: str = "") -> Figure:
    """Rate of change dT/dt of T1 and T2 (ONE session)."""
    k = max(1, int(round(window_s / config.SAMPLE_PERIOD_S)))
    fig = Figure(figsize=(10, 4.6))
    ax = fig.subplots()
    gap_s = config.GAP_THRESHOLD_MS / 1000.0
    for col, color, name in (("T1_C", C_T1, "dT1/dt (chamber)"), ("T2_C", C_T2, "dT2/dt (after cooling)")):
        x, y = _with_gaps(df["t_s"], rate_of_change(df, col, k), gap_s)
        ax.plot(x, y, lw=1.3, color=color, label=name)
    ax.axhline(0.0, color=C_GREY, lw=0.8)
    sid = df["session_id"].iloc[0] if len(df) else ""
    _style(ax, f"Rate of change over {window_s} s - session {sid}" + (f"   [{banner}]" if banner else ""),
           XLABEL, "dT/dt (\u00b0C/s)")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def _blocks(mask: np.ndarray):
    """(start, end) index pairs of consecutive True values."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def fig_cooling_on_off(df: pd.DataFrame, k: int = 5, banner: str = "") -> Figure:
    """T1 with the cooling-ON periods shaded, plus dT1/dt grouped by cooling state (ONE session).
    NOTE: cooling usually switches on BECAUSE it is hot, so this is descriptive, not a controlled test."""
    fig = Figure(figsize=(10, 6.4))
    ax1, ax2 = fig.subplots(2, 1, gridspec_kw={"height_ratios": [2.2, 1.4]})
    gap_s = config.GAP_THRESHOLD_MS / 1000.0
    x, y = _with_gaps(df["t_s"], df["T1_C"], gap_s)
    ax1.plot(x, y, color=C_T1, lw=1.5, label=config.SENSOR_ROLES["T1"])
    t = df["t_s"].to_numpy(float)
    on = (df["cooling_state"].to_numpy() == 1)
    first = True
    for a, b in _blocks(on):
        ax1.axvspan(t[a], t[b] if b > a else t[a] + 1.0, color=C_COOL, alpha=0.18,
                    label="cooling ON" if first else None)
        first = False
    sid = df["session_id"].iloc[0] if len(df) else ""
    _style(ax1, f"T1 with cooling ON/OFF - session {sid}" + (f"   [{banner}]" if banner else ""), XLABEL, TLABEL)
    ax1.legend(loc="best", fontsize=9)

    rate = rate_of_change(df, "T1_C", k)
    groups, names = [], []
    for state, name in ((0, "cooling OFF"), (1, "cooling ON")):
        vals = rate[(df["cooling_state"].to_numpy() == state) & np.isfinite(rate)]
        if len(vals):
            groups.append(vals)
            names.append(f"{name} (n={len(vals)})")
    if groups:
        ax2.boxplot(groups, showfliers=False)
        ax2.set_xticks(range(1, len(groups) + 1))
        ax2.set_xticklabels(names)
    ax2.axhline(0.0, color=C_GREY, lw=0.8)
    _style(ax2, "dT1/dt by cooling state (descriptive only - cooling reacts to heat)", "", "dT1/dt (\u00b0C/s)")
    fig.tight_layout()
    return fig


def fig_labels_comparison(df: pd.DataFrame, banner: str = "") -> Figure:
    """Mean curve (and min-max band) per experiment label, sessions aligned at their start."""
    fig = Figure(figsize=(10, 7.4))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    labels = [l for l in sorted(df["label"].unique())]
    cmap = ["#c0392b", "#1f6fb2", "#2e8b57", "#8e44ad", "#d68910", "#555555"]
    for i, label in enumerate(labels):
        g = df[df["label"] == label].copy()
        g["tb"] = g["t_s"].round().astype(int)
        n_sess = g["session_id"].nunique()
        for ax, col in ((ax1, "T1_C"), (ax2, "T2_C")):
            agg = g.groupby("tb")[col].agg(["mean", "min", "max"]).dropna()
            if agg.empty:
                continue
            c = cmap[i % len(cmap)]
            ax.plot(agg.index, agg["mean"], color=c, lw=1.6, label=f"{label or 'unlabeled'} ({n_sess} run(s))")
            ax.fill_between(agg.index, agg["min"], agg["max"], color=c, alpha=0.15)
    _style(ax1, "T1 - combustion chamber, by experiment label (mean and min-max band)"
           + (f"   [{banner}]" if banner else ""), "", TLABEL)
    _style(ax2, "T2 - after the cooling system, by experiment label", XLABEL, TLABEL)
    ax1.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def fig_prediction_diagnostics(y_true, y_pred, t_s=None, *, horizon_s: int = 30, title: str = "",
                               y_baseline=None) -> Figure:
    """Predicted vs actual T1(t+horizon): time series, scatter, error vs time, error histogram."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    t = np.arange(len(y_true), dtype=float) if t_s is None else np.asarray(t_s, float)
    fig = Figure(figsize=(11, 8))
    (ax1, ax2), (ax3, ax4) = fig.subplots(2, 2)
    ax1.plot(t, y_true, color=C_GREY, lw=1.4, label=f"actual T1 at t+{horizon_s} s")
    ax1.plot(t, y_pred, color=C_T1, lw=1.2, label="model prediction")
    if y_baseline is not None:
        ax1.plot(t, np.asarray(y_baseline, float), color=C_T2, lw=0.9, ls="--", label="baseline: T1 stays the same")
    _style(ax1, "Prediction on unseen data (test set)", "Test window index" if t_s is None else XLABEL, TLABEL)
    ax1.legend(fontsize=8)
    lo, hi = float(np.nanmin(y_true)), float(np.nanmax(y_true))
    ax2.scatter(y_true, y_pred, s=6, alpha=0.5, color=C_T1)
    ax2.plot([lo, hi], [lo, hi], color=C_GREY, lw=1.0, label="perfect prediction")
    _style(ax2, "Predicted vs actual", f"Actual T1 at t+{horizon_s} s (\u00b0C)", "Predicted (\u00b0C)")
    ax2.legend(fontsize=8)
    ax3.plot(t, err, color=C_T1, lw=1.0)
    ax3.axhline(0.0, color=C_GREY, lw=0.8)
    _style(ax3, "Prediction error over time", "Test window index" if t_s is None else XLABEL,
           "Error: predicted - actual (\u00b0C)")
    ax4.hist(err[np.isfinite(err)], bins=30, color=C_T2, alpha=0.8)
    ax4.axvline(0.0, color=C_GREY, lw=0.8)
    _style(ax4, "Error distribution", "Error (\u00b0C)", "Number of windows")
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- dashboard figures
def _arrays(readings):
    t = np.array([r.time_ms for r in readings], float) / 1000.0
    t1 = np.array([r.t1_c if r.s1_ok else np.nan for r in readings], float)
    t2 = np.array([r.t2_c if r.s2_ok else np.nan for r in readings], float)
    return t, t1, t2


def _limit_lines(ax, limits: dict) -> None:
    ax.axhline(limits["warn_c"], color="#d68910", ls=":", lw=1.2, label=f"warning limit ({limits['warn_c']:.0f} \u00b0C)")
    ax.axhline(limits["max_c"], color="#7b241c", ls=":", lw=1.2, label=f"maximum limit ({limits['max_c']:.0f} \u00b0C)")


def fig_live(readings, limits: dict, banner: str = "") -> Figure:
    """Last minutes of T1/T2 for the live panel (x = seconds before the newest reading)."""
    fig = Figure(figsize=(10, 3.9))
    ax = fig.subplots()
    if readings:
        t, t1, t2 = _arrays(readings)
        t = t - t[-1]
        gap = config.GAP_THRESHOLD_MS / 1000.0
        for y, color, name in ((t1, C_T1, config.SENSOR_ROLES["T1"]), (t2, C_T2, config.SENSOR_ROLES["T2"])):
            xs, ys = _with_gaps(t, y, gap)
            ax.plot(xs, ys, color=color, lw=1.6, label=name)
    _limit_lines(ax, limits)
    _style(ax, "Live temperatures" + (f"   [{banner}]" if banner else ""), "Seconds before now (s)", TLABEL)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def fig_live_prediction(readings, resolved, prediction, horizon_s: int, limits: dict, banner: str = "") -> Figure:
    """Actual T1 (solid), what the model predicted earlier for each past moment (dashed, drawn at the
    moment it referred to), and the newest forecast (marker, `horizon_s` seconds into the future)."""
    fig = Figure(figsize=(10, 4.2))
    ax = fig.subplots()
    if readings:
        t, t1, _ = _arrays(readings)
        now = t[-1]
        ax.plot(t - now, t1, color=C_T1, lw=1.7, label="actual T1")
        past = [(res.made.target_time_ms / 1000.0 - now, res.made.predicted_t1_c)
                for res in resolved if res.outcome == "resolved"]
        past = [p for p in past if p[0] >= (t[0] - now)]
        if past:
            ax.plot([p[0] for p in past], [p[1] for p in past], color=C_GREY, lw=1.2, ls="--",
                    label=f"model forecast, drawn at the moment it referred to")
        if prediction is not None:
            ax.plot([prediction.target_time_ms / 1000.0 - now], [prediction.predicted_t1_c], marker="*", ms=14,
                    color="#8e44ad", ls="none", label=f"newest forecast for t+{horizon_s} s")
        ax.axvline(0.0, color=C_GREY, lw=0.8)
    _limit_lines(ax, limits)
    _style(ax, "Current versus predicted T1" + (f"   [{banner}]" if banner else ""),
           "Seconds relative to now (negative = past, positive = forecast)", TLABEL)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig
