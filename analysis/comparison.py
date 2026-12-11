"""
Simulation versus experiment - deliberately kept apart.

The engine simulation (kelvin, assumed parameters, hydrogen/air mass flow) and the prototype
(degC, two single-point thermocouples, a relay that only switches on/off) are different things.
Absolute numbers are NEVER compared.  Only the qualitative SHAPE of a heating curve can be put
side by side, and only when the experiment has no cooling - and even then it says what it means.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402
from matplotlib.figure import Figure                            # noqa: E402

import config                                                   # noqa: E402
import aerotherm_engine as eng                                  # noqa: E402
from analysis import plotting as P                              # noqa: E402

SIM_BANNER = "SIMULATION - assumed parameters, not experimental data"
EXP_BANNER = "EXPERIMENT - Arduino measurements"

NON_EQUIVALENCE_TEXT = (
    "The two sides of this comparison are not interchangeable:\n"
    "1. The simulation gives the temperature of a single lumped wall in KELVIN, computed from ASSUMED "
    "parameters (heat flux, wall mass, heat-exchange effectiveness, coolant properties).  The prototype "
    "gives T1/T2 in DEGREES CELSIUS at two single points.\n"
    "2. The simulated coolant is hydrogen or air with a mass flow in g/s.  The prototype relay only "
    "switches a low-voltage fan/pump ON or OFF - cooling_state is not a mass flow.\n"
    "3. The simulation uses a constant heat flux and a constant effectiveness.  The real flame, the can "
    "geometry and the thermocouple position behave differently.\n"
    "Therefore absolute values are never compared.  A normalised heating-curve SHAPE is shown only for a "
    "run without cooling, as a qualitative hint about the model's assumptions - not as validation."
)


def compatibility(df_session: pd.DataFrame | None) -> dict:
    """Which kinds of comparison are scientifically allowed for this experimental session?"""
    shape_ok, notes = False, []
    if df_session is None or df_session.empty:
        notes.append("No experimental session selected.")
    else:
        t1 = df_session["T1_C"].dropna()
        no_cooling = bool((df_session["cooling_state"] == 0).all())
        rise = float(t1.max() - t1.iloc[0]) if len(t1) else 0.0
        if not no_cooling:
            notes.append("The session has cooling ON for part of the time; the model's 'no cooling' curve is not comparable.")
        if rise < 20.0:
            notes.append(f"T1 rose only {rise:.0f} degC; there is no clear heating phase to compare.")
        shape_ok = no_cooling and rise >= 20.0
        if shape_ok:
            notes.append("Cooling stayed OFF and T1 shows a heating phase: a normalised shape comparison is allowed (qualitative only).")
    return {
        "absolute_comparison_allowed": False,
        "absolute_reason": NON_EQUIVALENCE_TEXT,
        "shape_comparison_allowed": shape_ok,
        "notes": notes,
    }


def default_sim_inputs() -> dict:
    return {**eng.BASE, "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 0}


def fig_simulation(inputs: dict | None = None) -> Figure:
    r = eng.run_case(inputs or default_sim_inputs())
    fig = Figure(figsize=(8.5, 4.8))
    ax = fig.subplots()
    ax.set_facecolor("#fff7e6")
    sc = r["scenarios"]
    styles = (("no_cooling", "no cooling", "#c0392b", "-"), ("half_recommended", "half of recommended flow", "#d68910", "-"),
              ("recommended", "recommended flow", "#2e8b57", "-"), ("current", "as set (with fail-safe if triggered)", "#1f6fb2", "--"))
    for key, name, color, ls in styles:
        ax.plot(range(len(sc[key]["temps"])), sc[key]["temps"], color=color, ls=ls, lw=1.6, label=name)
    ax.axhline(r["t_limit"], color=P.C_GREY, lw=1.0, ls=":", label="wall temperature limit")
    ax.axhline(r["critical"], color="#7b241c", lw=1.0, ls=":", label="critical threshold")
    P._style(ax, f"{r['engine']} model - {SIM_BANNER}", "Simulated time (s)", "Wall temperature (K)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def fig_experiment(df_session: pd.DataFrame) -> Figure:
    fig = P.fig_t1_t2(df_session, EXP_BANNER)
    for ax in fig.axes:
        ax.set_facecolor("#eef5ff")
    return fig


def fig_shape_only(df_session: pd.DataFrame, inputs: dict | None = None) -> Figure:
    """Normalised heating curves: (T - T_start) / (T_end - T_start) against normalised time."""
    r = eng.run_case(inputs or default_sim_inputs())
    sim = np.asarray(r["scenarios"]["no_cooling"]["temps"], float)
    sim_theta = (sim - sim[0]) / (sim[-1] - sim[0])
    sim_x = np.linspace(0.0, 1.0, len(sim))

    g = df_session.dropna(subset=["T1_C"]).reset_index(drop=True)
    peak = int(g["T1_C"].idxmax())
    phase = g.iloc[: peak + 1]
    exp_t1 = phase["T1_C"].to_numpy(float)
    exp_theta = (exp_t1 - exp_t1[0]) / max(exp_t1[-1] - exp_t1[0], 1e-9)
    exp_x = np.linspace(0.0, 1.0, len(exp_t1))

    fig = Figure(figsize=(8.5, 4.8))
    ax = fig.subplots()
    ax.plot(sim_x, sim_theta, color="#c0392b", lw=1.8, label="simulation (no cooling, assumed constant heat flux)")
    ax.plot(exp_x, exp_theta, color=P.C_T1, lw=1.8, ls="--", label="experiment T1 (heating phase, cooling OFF)")
    P._style(ax, "SHAPE ONLY - normalised heating curves (qualitative, not validation)",
             "Normalised time (0 = start of heating, 1 = peak)", "Normalised rise (0 to 1)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def run_comparison(df: pd.DataFrame, out_dir, *, session: str | None = None, inputs: dict | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [P.save_fig(fig_simulation(inputs), out_dir / "compare_A_simulation_model.png")]
    one = None
    if df is not None and len(df):
        sid = session or sorted(df["session_id"].unique())[-1]
        one = df[df["session_id"] == sid]
        saved.append(P.save_fig(fig_experiment(one), out_dir / "compare_B_experiment_measured.png"))
    compat = compatibility(one)
    if compat["shape_comparison_allowed"]:
        saved.append(P.save_fig(fig_shape_only(one, inputs), out_dir / "compare_C_shape_only.png"))
    (out_dir / "compare_README.txt").write_text(NON_EQUIVALENCE_TEXT + "\n\n" + "\n".join(compat["notes"]) + "\n",
                                                encoding="utf-8")
    return {"graphs": saved, "compatibility": compat}


def main(virtual: bool = False) -> int:
    from analysis.data_io import NoDataError, load_measurements
    paths = config.paths_for(virtual)
    try:
        df = load_measurements(paths.data_csv, allowed_sources=(paths.source,))
    except NoDataError as exc:
        print(f"(no experimental data: {exc})  - drawing the simulation only")
        df = None
    res = run_comparison(df, paths.graphs_dir)
    print("Saved:", *[Path(p).name for p in res["graphs"]], sep="\n  ")
    print("\n" + NON_EQUIVALENCE_TEXT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
