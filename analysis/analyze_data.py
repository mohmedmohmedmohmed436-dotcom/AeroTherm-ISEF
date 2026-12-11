"""
Analysis of experimental data: statistics, fault report and graphs.

    python aerotherm.py analyze                 # newest session + comparison of all labels
    python aerotherm.py analyze --session 20261204_153012
Nothing is invented: faulty readings stay missing, lost rows are reported as gaps.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402

import config                                                   # noqa: E402
from analysis import plotting as P                              # noqa: E402
from analysis.data_io import list_sessions, load_measurements, rate_of_change   # noqa: E402

LIMITATIONS = """\
## Limitations and uncertainty (read before quoting any number)
* The MAX6675 reports in steps of 0.25 degC; the real uncertainty of a reading (module + probe + where the
  tip sits + thermal lag) is larger and is unknown until you check the sensors (e.g. ice water and boiling water).
* T1 and T2 are single-point measurements on a small prototype.  They are NOT aircraft-engine wall or coolant
  temperatures and must not be compared one-to-one with the engine simulation.
* `cooling_state` is the state of the relay (on/off).  It is not a measured coolant mass flow.
* Cooling is often switched ON because it is already hot, so ON/OFF comparisons inside one run are descriptive.
  A fair test compares separate runs of the same protocol (e.g. labels no_cooling / coil_only /
  coil_plus_thermal_layer), repeated at least 3 times.
* Differences between runs are only meaningful if they are larger than the run-to-run scatter.
"""


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    if df.empty:
        return "_(no rows)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def session_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("session_id", sort=True):
        r1 = rate_of_change(g, "T1_C", 5)
        t1, t2 = g["T1_C"].dropna(), g["T2_C"].dropna()
        rows.append({
            "session_id": sid, "label": g["label"].iloc[0], "rows": len(g),
            "duration_s": (g["time_ms"].max() - g["time_ms"].min()) / 1000.0,
            "T1_min_C": t1.min() if len(t1) else np.nan, "T1_mean_C": t1.mean() if len(t1) else np.nan,
            "T1_max_C": t1.max() if len(t1) else np.nan, "T1_std_C": t1.std() if len(t1) > 1 else np.nan,
            "T2_min_C": t2.min() if len(t2) else np.nan, "T2_mean_C": t2.mean() if len(t2) else np.nan,
            "T2_max_C": t2.max() if len(t2) else np.nan, "T2_std_C": t2.std() if len(t2) > 1 else np.nan,
            "max_T1_rise_C_per_s": np.nanmax(r1) if np.isfinite(r1).any() else np.nan,
            "max_T1_fall_C_per_s": np.nanmin(r1) if np.isfinite(r1).any() else np.nan,
            "cooling_on_pct": 100.0 * float((g["cooling_state"] == 1).mean()),
        })
    return pd.DataFrame(rows)


def fault_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("session_id", sort=True):
        tm = g["time_ms"].to_numpy(dtype=np.int64)
        dts = np.diff(tm)
        gaps = dts > config.GAP_THRESHOLD_MS
        duration_s = (tm.max() - tm.min()) / 1000.0
        expected = int(round(duration_s / config.SAMPLE_PERIOD_S)) + 1
        both_ok = int(((g["sensor1_status"] == "OK") & (g["sensor2_status"] == "OK")).sum())
        rows.append({
            "session_id": sid, "label": g["label"].iloc[0],
            "rows_received": len(g), "rows_expected": expected,
            "completeness_pct": min(100.0, 100.0 * len(g) / max(expected, 1)),
            "gaps": int(gaps.sum()), "longest_gap_s": float(dts.max() / 1000.0) if len(dts) else 0.0,
            "T1_fault_rows": int((g["sensor1_status"] == "ERR").sum()),
            "T2_fault_rows": int((g["sensor2_status"] == "ERR").sum()),
            "rows_usable_both_sensors": both_ok,
            "usable_pct": 100.0 * both_ok / len(g),
        })
    return pd.DataFrame(rows)


def run_analysis(df: pd.DataFrame, out_dir, *, session: str | None = None, banner: str = "") -> dict:
    """Write graphs, statistics, fault report and a markdown report into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        raise ValueError("There is no data to analyse yet.")
    sessions = list_sessions(df)
    chosen = session or str(sessions["session_id"].iloc[-1])
    one = df[df["session_id"] == chosen]
    if one.empty:
        raise ValueError(f"Session {chosen!r} not found.  Available: {', '.join(sessions['session_id'])}")

    saved = []
    saved.append(P.save_fig(P.fig_single_channel(df, "T1_C", config.SENSOR_ROLES["T1"] + " vs time", P.C_T1, banner),
                            out_dir / "01_T1_vs_time.png"))
    saved.append(P.save_fig(P.fig_single_channel(df, "T2_C", config.SENSOR_ROLES["T2"] + " vs time", P.C_T2, banner),
                            out_dir / "02_T2_vs_time.png"))
    saved.append(P.save_fig(P.fig_t1_t2(one, banner), out_dir / "03_T1_T2_comparison.png"))
    saved.append(P.save_fig(P.fig_rates(one, 5, banner), out_dir / "04_rate_of_change.png"))
    saved.append(P.save_fig(P.fig_cooling_on_off(one, 5, banner), out_dir / "05_cooling_on_off.png"))
    if df["label"].nunique() > 1 or df["session_id"].nunique() > 1:
        saved.append(P.save_fig(P.fig_labels_comparison(df, banner), out_dir / "06_labels_comparison.png"))

    stats = session_statistics(df)
    faults = fault_report(df)
    stats.to_csv(out_dir / "session_statistics.csv", index=False)
    faults.to_csv(out_dir / "fault_report.csv", index=False)

    report = [
        "# AeroTherm - analysis of experimental data\n",
        f"{banner}\n" if banner else "",
        f"* sessions analysed: {df['session_id'].nunique()}   rows: {len(df)}   "
        f"rows dropped while loading (unreadable/other source): {df.attrs.get('rows_dropped', 0)}",
        f"* graphs 03-05 show session **{chosen}** (use `--session` to pick another)\n",
        "## Statistics per session\n", md_table(stats),
        "## Missing data and sensor faults\n", md_table(faults),
        "## Graphs\n", "\n".join(f"* {Path(p).name}" for p in saved) + "\n",
        LIMITATIONS,
    ]
    (out_dir / "analysis_report.md").write_text("\n".join(report), encoding="utf-8")
    return {"session": chosen, "graphs": saved, "statistics": stats, "faults": faults,
            "report": str(out_dir / "analysis_report.md")}


def main(session: str | None = None, virtual: bool = False) -> int:
    paths = config.paths_for(virtual)
    df = load_measurements(paths.data_csv, allowed_sources=(paths.source,))
    banner = "VIRTUAL TEST DATA - not a measurement" if virtual else ""
    result = run_analysis(df, paths.graphs_dir, session=session, banner=banner)
    print(f"Analysed session {result['session']}.  Files in {paths.graphs_dir}:")
    for p in result["graphs"]:
        print("  ", Path(p).name)
    print("   session_statistics.csv, fault_report.csv, analysis_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
