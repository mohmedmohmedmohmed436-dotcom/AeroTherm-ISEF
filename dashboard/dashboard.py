"""
AeroTherm dashboard (Streamlit).      python aerotherm.py dashboard

Tabs: live monitoring | AI prediction | experimental data | simulation | simulation vs experiment.
Real measurements, engine-simulation results and virtual test data are always labelled and kept apart.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd                                             # noqa: E402
import streamlit as st                                          # noqa: E402
import pathlib

try:
    _index_path = pathlib.Path(st.__file__).parent / "static" / "index.html"
    _html = _index_path.read_text(encoding="utf-8")
    _gsc_tag = '<meta name="google-site-verification" content="GD7ovgmJ9W5MSIIiLiQtYGxoUk8wQ5l2UzeHlC0AgK0" />'
    _seo_tags = (
        f"{_gsc_tag}\n"
        '<meta name="description" content="AeroTherm ISEF — Smart Bio-Inspired Thermal Management, Simulation & AI Prediction System for Aircraft Engines" />'
    )
    if "GD7ovgmJ9W5MSIIiLiQtYGxoUk8wQ5l2UzeHlC0AgK0" not in _html:
        _html = _html.replace("<head>", f"<head>\n{_seo_tags}", 1)
        _html = _html.replace(
            "<title>Streamlit</title>",
            "<title>AeroTherm ISEF — Aircraft Engine Thermal Management & AI</title>",
            1,
        )
        _index_path.write_text(_html, encoding="utf-8")
except Exception:
    pass
import config                                                   # noqa: E402
import aerotherm_engine as eng                                  # noqa: E402
from analysis import comparison as CMP                          # noqa: E402
from analysis import plotting as P                              # noqa: E402
from analysis.data_io import NoDataError, list_sessions, load_measurements   # noqa: E402
from runtime import Runtime                                     # noqa: E402

VIRTUAL_CHOICE = "VIRTUAL (software test only)"


def _auto_refresh(seconds: float):
    """Re-run just this panel every `seconds` (needs Streamlit >= 1.37; otherwise static)."""
    frag = getattr(st, "fragment", None)
    return frag(run_every=seconds) if frag is not None else (lambda f: f)


@st.cache_resource
def get_runtime() -> Runtime:
    return Runtime()


def _banner(snap: dict) -> str:
    return "VIRTUAL TEST DATA - not a measurement" if snap["virtual"] else ""


def _fmt_t(value: float, ok: bool) -> str:
    return f"{value:.1f} \u00b0C" if ok else "FAULT"


# ============================================================================= sidebar
def sidebar(rt: Runtime) -> None:
    sb = st.sidebar
    snap = rt.snapshot()
    sb.header("Arduino connection")
    ports, port_note = [], ""
    try:
        from hardware.serial_communication import list_serial_ports
        ports = list_serial_ports()
    except Exception as exc:                                    # noqa: BLE001
        port_note = str(exc)
    options = [p.device for p in ports] + [VIRTUAL_CHOICE]
    labels = {p.device: p.label() for p in ports}
    choice = sb.selectbox("Serial port", options, format_func=lambda v: labels.get(v, v), key="port_choice")
    if port_note:
        sb.warning(port_note)
    elif not ports:
        sb.info("No serial ports found - plug in the Arduino, or use the virtual one to try the software.")
    speed = 1.0
    if choice == VIRTUAL_CHOICE:
        sb.caption("The virtual Arduino produces made-up test signals. It is stored apart from real data.")
        speed = float(sb.number_input("Virtual speed (x real time)", min_value=1.0, max_value=200.0, value=1.0,
                                      step=1.0, key="virtual_speed"))
    if snap["connected"]:
        sb.success(f"Connected: {snap['port']}  (Arduino mode: {snap['arduino_mode']})")
        if sb.button("Disconnect", key="btn_disconnect"):
            rt.disconnect()
            st.rerun()
    else:
        if sb.button("Connect", key="btn_connect"):
            try:
                rt.connect("VIRTUAL" if choice == VIRTUAL_CHOICE else choice, virtual_speed=speed)
            except Exception as exc:                            # noqa: BLE001
                sb.error(str(exc))
            else:
                st.rerun()

    sb.divider()
    sb.subheader("Arduino mode")
    sb.caption("Monitor only: relay stays off.  Local thermostat: the Arduino's own simple baseline.  "
               "(AI mode is below.)")
    c1, c2 = sb.columns(2)
    if c1.button("Monitor only", key="btn_mon", disabled=not snap["connected"]):
        rt.set_mode("MONITOR")
    if c2.button("Local thermostat", key="btn_loc", disabled=not snap["connected"]):
        rt.set_mode("LOCAL")

    sb.divider()
    sb.subheader("AI control (optional)")
    sb.caption("OFF by default.  The AI would only switch the cooling relay (a LOW-VOLTAGE fan or pump - never gas, "
               "ignition or fuel).  The Arduino's own safety layer can never be overridden.")
    confirmed = sb.checkbox("A supervisor is present and the relay drives only a low-voltage fan/pump", key="chk_sup")
    if snap["control_enabled"]:
        sb.warning(f"AI control is ON ({snap['control_state']}).  {snap['control_last_action']}")
        if sb.button("Disable AI control", key="btn_ai_off"):
            rt.disable_control()
            st.rerun()
    elif sb.button("Enable AI control", key="btn_ai_on", disabled=not (snap["connected"] and confirmed)):
        try:
            rt.enable_control(supervisor_confirmed=confirmed)
        except Exception as exc:                                # noqa: BLE001
            sb.error(str(exc))
        else:
            st.rerun()


# ============================================================================= A. live monitoring
@_auto_refresh(1.0)
def live_panel() -> None:
    rt = get_runtime()
    s = rt.snapshot()
    if not s["connected"]:
        st.info("Not connected.  Pick a port in the sidebar and press Connect.")
        if s["last_error"]:
            st.caption(f"Last message: {s['last_error']}")
        return
    r, lim = s["latest"], s["limits"]
    if r is None:
        st.info("Connected - waiting for the first reading ...")
        return
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("T1 - combustion chamber", _fmt_t(r.t1_c, r.s1_ok))
    c2.metric("T2 - after cooling system", _fmt_t(r.t2_c, r.s2_ok))
    c3.metric("Cooling relay", "ON" if r.cooling_state else "OFF")
    bad = [n for n, ok in (("T1", r.s1_ok), ("T2", r.s2_ok)) if not ok]
    c4.metric("Sensors", "all OK" if not bad else "FAULT: " + ", ".join(bad))
    age = s["age_s"]
    c5.metric("Serial link", s["link_state"], delta=f"{age:.1f} s since last row" if age is not None else None,
              delta_color="off")
    if not r.s1_ok:
        st.error("T1 sensor fault - the Arduino forces its safe state (cooling ON).  Check the thermocouple.")
    elif r.t1_c >= lim["max_c"]:
        st.error(f"T1 is at or above the MAXIMUM limit ({lim['max_c']:.0f} \u00b0C).  The supervisor must close the gas now.")
    elif r.t1_c >= lim["warn_c"]:
        st.warning(f"T1 is above the warning limit ({lim['warn_c']:.0f} \u00b0C) - the Arduino forces cooling ON.")
    st.pyplot(P.fig_live(s["recent"][-300:], lim, _banner(s)))
    with st.expander("Arduino messages and events"):
        for ts, text in reversed(s["events"][-15:]):
            st.text(f"{pd.Timestamp(ts, unit='s').strftime('%H:%M:%S')}  {text}")
    ls = s["link_stats"]
    st.caption(f"rows {ls.get('rows', 0)} | sensor-fault rows {ls.get('rows_with_sensor_fault', 0)} | "
               f"rejected lines {ls.get('rejected_lines', 0)} | reconnects {ls.get('reconnects', 0)}")


# ============================================================================= B. AI prediction
def _model_card(paths) -> dict | None:
    from ai.model_io import load_bundle
    bundle = load_bundle(paths.models_dir)
    return bundle.card if bundle else None


@_auto_refresh(1.0)
def ai_live_panel() -> None:
    rt = get_runtime()
    s = rt.snapshot()
    if not s["connected"]:
        st.info("Connect to the Arduino to see live predictions.")
        return
    st.caption(f"Model: {s['model_description']}  |  status of the live predictor: {s['model_state']} - {s['model_state_text']}")
    p, r = s["prediction"], s["latest"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("T1 now", _fmt_t(r.t1_c, r.s1_ok) if r else "-")
    c2.metric(f"Predicted T1 in {rt.horizon_s} s",
              f"{p.predicted_t1_c:.1f} \u00b0C" if (p is not None and s["model_state"] == "OK") else "-")
    mae = s["rolling_mae"]
    c3.metric("Rolling error so far (MAE)", f"{mae:.2f} \u00b0C" if mae is not None else "-")
    c4.metric("Predictions checked", s["n_resolved"])
    st.caption("A prediction counts as checked only after the real T1 of that moment has arrived.  "
               "Until then it is just a forecast, not a result.")
    st.pyplot(P.fig_live_prediction(s["recent"][-300:], s["resolved"], p if s["model_state"] == "OK" else None,
                                    rt.horizon_s, s["limits"], _banner(s)))


def ai_panel() -> None:
    rt = get_runtime()
    snap = rt.snapshot()
    paths = config.paths_for(snap["virtual"])
    ai_live_panel()
    st.subheader("Model evaluation (held-out test data)")
    card = _model_card(paths)
    if card is None:
        st.info("No trained model yet.  Collect several runs, then press the button below "
                "(or run: python aerotherm.py train).")
    else:
        if card["data_source"] == "virtual":
            st.warning("This model was trained on VIRTUAL test data - it only proves the software works.")
        st.write(f"Status: **{card['status']}**  |  predicts {card['target']}  |  created {card['created_utc']}")
        rows = []
        for split in ("train", "val", "test"):
            m = card["metrics"][split]
            rows.append({"set": split, "windows": m["n"], "MAE (\u00b0C)": m["MAE"], "RMSE (\u00b0C)": m["RMSE"], "R2": m["R2"]})
        for name, key in (("baseline: T1 stays the same", "persistence"), ("baseline: straight-line extrapolation", "linear_extrapolation")):
            m = card["baselines"][key]["test"]
            rows.append({"set": "test - " + name, "windows": m["n"], "MAE (\u00b0C)": m["MAE"], "RMSE (\u00b0C)": m["RMSE"], "R2": m["R2"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(f"Skill versus 'T1 stays the same' on the test set: {card['skill_vs_persistence_test']:.1%}.  "
                   f"Inputs in this order: " + ", ".join(f"{n} ({u})" for n, u in zip(card["feature_order"], card["feature_units"])))
        for w in card.get("warnings", []):
            st.caption("Warning: " + w)
    if st.button("Train / re-train the model from the recorded data", key="btn_train"):
        from ai.train_model import train_from_frame
        try:
            df = load_measurements(paths.data_csv, allowed_sources=(paths.source,))
            res = train_from_frame(df, out_dir=paths.models_dir, graphs_dir=paths.graphs_dir, data_source=paths.source)
        except NoDataError as exc:
            st.error(str(exc))
        else:
            rt.reload_model()
            (st.success if res.status == "READY" else st.warning)(f"Training finished: {res.status}")
            with st.expander("Training report", expanded=True):
                st.markdown(res.report)


# ============================================================================= C. experimental data
def data_panel() -> None:
    rt = get_runtime()
    snap = rt.snapshot()
    paths = config.paths_for(snap["virtual"])
    if snap["virtual"]:
        st.warning("VIRTUAL ARDUINO: everything recorded now is a software test signal and is saved in "
                   f"{paths.data_csv.parent}, never in experimental_data.csv.")
    c1, c2 = st.columns([2, 2])
    label = c1.selectbox("Experiment label", config.EXPERIMENT_LABELS, key="exp_label")
    custom = c2.text_input("...or your own label (optional)", key="exp_label_custom")
    final_label = custom.strip() or label
    b1, b2 = st.columns(2)
    if b1.button("Start collecting", key="btn_start", disabled=not snap["connected"] or snap["collecting"]):
        try:
            rt.start_collection(final_label)
        except Exception as exc:                                # noqa: BLE001
            st.error(str(exc))
        else:
            st.rerun()
    if b2.button("Stop collecting", key="btn_stop", disabled=not snap["collecting"]):
        rt.stop_collection()
        st.rerun()
    data_live_panel()

    st.subheader("Recorded sessions")
    try:
        df = load_measurements(paths.data_csv, allowed_sources=(paths.source,))
    except NoDataError:
        st.info("Nothing recorded yet.")
        return
    st.dataframe(list_sessions(df), hide_index=True)
    st.download_button("Download the CSV file", data=paths.data_csv.read_bytes(),
                       file_name=paths.data_csv.name, mime="text/csv", key="dl_csv")
    if st.button("Run analysis now (graphs, statistics, fault report)", key="btn_analyze"):
        from analysis.analyze_data import run_analysis
        res = run_analysis(df, paths.graphs_dir, banner=_banner(snap))
        st.success(f"Graphs of session {res['session']} saved in {paths.graphs_dir}")
        for g in res["graphs"]:
            st.image(g)
        st.dataframe(res["faults"], hide_index=True)


@_auto_refresh(1.0)
def data_live_panel() -> None:
    s = get_runtime().snapshot()
    c = s["collector"]
    if c and s["collecting"]:
        st.success(f"Collecting - session {c['session_id']}, label '{c['label']}'")
    if c:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rows saved", c["rows_saved"])
        m2.metric("Rows with a sensor fault", c["rows_with_sensor_fault"])
        m3.metric("Gaps (lost data)", c["gaps"])
        m4.metric("Arduino resets", c["arduino_resets"])
        m5.metric("Rejected lines", c["rejected_lines"])
    recent = s["recent"][-30:]
    if recent:
        st.caption("Most recent readings (a faulty sensor shows as empty, never as 0):")
        st.dataframe(pd.DataFrame([{"time_ms": r.time_ms, "T1_C": r.t1_c if r.s1_ok else None,
                                    "T2_C": r.t2_c if r.s2_ok else None, "cooling_state": r.cooling_state,
                                    "sensor1": "OK" if r.s1_ok else "ERR", "sensor2": "OK" if r.s2_ok else "ERR"}
                                   for r in reversed(recent)]), hide_index=True)


# ============================================================================= D. simulation
def simulation_panel() -> None:
    st.warning("SIMULATION - these results come from a simplified lumped-wall model driven by ASSUMED parameters.  "
               "They are not experimental data.")
    c1, c2, c3 = st.columns(3)
    engine = c1.selectbox("Engine scenario", list(eng.COOLANTS), key="sim_engine")
    load = c2.slider("Engine load (%)", 0, 100, 80, key="sim_load")
    cooling = c3.slider("Cooling flow set (% of maximum)", 0, 100, 50, key="sim_cool")
    d1, d2, d3 = st.columns(3)
    t_prev = d1.number_input("Previous wall temperature (K)", min_value=250.0, max_value=2000.0, value=float(eng.BASE["t_prev"]), step=5.0, key="sim_tprev")
    t_cur = d2.number_input("Current wall temperature (K)", min_value=250.0, max_value=2000.0, value=float(eng.BASE["t_cur"]), step=5.0, key="sim_tcur")
    fault = d3.checkbox("Simulate a sensor fault", key="sim_fault")
    with st.expander("Assumed parameters (change them to see the effect)"):
        assumptions = {}
        cols = st.columns(4)
        specs = (("q_peak", "Peak heat flux (W/m2)", 1000.0), ("area", "Heated area (m2)", 0.001), ("wall_mass", "Wall mass (kg)", 0.5),
                 ("wall_cp", "Wall specific heat (J/kg/K)", 10.0), ("eps", "Heat-exchange effectiveness", 0.01),
                 ("t_limit", "Wall temperature limit (K)", 10.0), ("critical_margin", "Critical margin (K)", 5.0))
        for i, (key, text, step) in enumerate(specs):
            assumptions[key] = cols[i % 4].number_input(text, value=float(eng.DEFAULTS[key]), step=float(step), key=f"sim_as_{key}")
    inputs = {**eng.BASE, "engine": engine, "load_pct": float(load), "cooling_pct": float(cooling),
              "t_prev": float(t_prev), "t_cur": float(t_cur), "sensor_fault": bool(fault), "assumptions": assumptions}
    r = eng.run_case(inputs)
    risk = r["scenarios"]["current_raw"]["risk"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cooling flow needed", f"{r['mdot_req_gps']:.1f} g/s", delta=f"{r['req_pct']:.0f} % of the maximum", delta_color="off")
    m2.metric("Heat input", f"{r['q_in_W'] / 1000.0:.1f} kW")
    m3.metric("Current dT/dt", f"{r['dTdt']:.1f} K/s")
    m4.metric("Thermal risk (as set)", risk.upper())
    if r["insufficient"]:
        st.error("The maximum available flow is NOT enough to hold the wall at its limit in this model.")
    if r["fail_safe"]:
        st.warning("Fail-safe is active in the model: cooling is forced to 100 %.")
    elif r["current_below_required"]:
        st.warning("The cooling flow you set is below the flow needed to hold the limit.")
    st.pyplot(CMP.fig_simulation(inputs))
    s1, s2 = st.columns(2)
    s1.caption("Cooling flow needed versus engine load (% of the maximum flow)")
    s1.line_chart(pd.DataFrame(eng.sweep_required_vs_load(engine, p={**eng.DEFAULTS, **assumptions})).set_index("load_pct"))
    s2.caption("Peak wall temperature (K) versus cooling flow set (%)")
    s2.line_chart(pd.DataFrame(eng.sweep_peak_vs_cooling(engine, float(load), float(t_cur), p={**eng.DEFAULTS, **assumptions}))
                  .set_index("cooling_pct")[["t_peak"]])
    with st.expander("The seven predefined experiments"):
        st.dataframe(pd.DataFrame(eng.run_experiments()), hide_index=True)
    with st.expander("Limits of this model"):
        st.markdown(
            "* One lumped wall node: no temperature differences inside the wall.\n"
            "* Heat flux is constant - in reality it falls as the wall heats up, so the no-cooling curve is too pessimistic.\n"
            "* The heat-exchange effectiveness is constant, although it normally changes with flow.\n"
            "* Constant material and coolant properties; the ceramic layer, the 3D channels and the PCM are not modelled.\n"
            "* Every parameter is an assumption until it is measured.")


# ============================================================================= E. simulation vs experiment
def comparison_panel() -> None:
    snap = get_runtime().snapshot()
    paths = config.paths_for(snap["virtual"])
    st.info(CMP.NON_EQUIVALENCE_TEXT)
    try:
        df = load_measurements(paths.data_csv, allowed_sources=(paths.source,))
    except NoDataError:
        df = None
    left, right = st.columns(2)
    with left:
        st.markdown("#### Simulation (model, kelvin)")
        st.pyplot(CMP.fig_simulation())
    one = None
    with right:
        st.markdown("#### Experiment (Arduino, \u00b0C)")
        if df is None or df.empty:
            st.info("No experimental session recorded yet.")
        else:
            ids = sorted(df["session_id"].unique())
            sid = st.selectbox("Session", ids, index=len(ids) - 1, key="cmp_session")
            one = df[df["session_id"] == sid]
            st.pyplot(CMP.fig_experiment(one))
    compat = CMP.compatibility(one)
    st.markdown("**What may be compared?**  Absolute values: no.  " +
                ("Normalised heating-curve shape: yes (qualitative only)." if compat["shape_comparison_allowed"]
                 else "Normalised heating-curve shape: not for this session."))
    for note in compat["notes"]:
        st.caption(note)
    if compat["shape_comparison_allowed"] and st.checkbox("Show the shape-only comparison", key="cmp_shape"):
        st.pyplot(CMP.fig_shape_only(one))


# ============================================================================= page
def main() -> None:
    st.set_page_config(page_title="AeroTherm", layout="wide")
    rt = get_runtime()
    sidebar(rt)
    st.title("AeroTherm - thermal monitoring, prediction and simulation")
    snap = rt.snapshot()
    if snap["virtual"]:
        st.warning("VIRTUAL ARDUINO - made-up test signals, not measurements.")
    if not hasattr(st, "fragment"):
        st.caption("Tip: upgrade Streamlit (pip install -U streamlit) for automatic live refresh.")
    tabs = st.tabs(["Live monitoring", "AI prediction", "Experimental data", "Simulation", "Simulation vs experiment"])
    with tabs[0]:
        live_panel()
    with tabs[1]:
        ai_panel()
    with tabs[2]:
        data_panel()
    with tabs[3]:
        simulation_panel()
    with tabs[4]:
        comparison_panel()


if __name__ == "__main__":
    main()
