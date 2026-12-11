"""
Self-test of the whole Python system WITHOUT hardware, on the VIRTUAL Arduino.

    python aerotherm.py selftest

It records four virtual sessions, analyses them, trains a model, runs a live prediction and exports the
model.  Everything is written to data/virtual_test/, results/virtual_graphs/ and results/models_virtual/ and is a
SOFTWARE TEST SIGNAL - it never touches your real data and proves nothing about the prototype.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import config

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append(bool(ok))
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  ({detail})" if detail else ""))
    return bool(ok)


def _record(label: str, mode: str, seed: int, data_seconds: float, speed: float, paths) -> dict:
    from hardware.collect_data import DataCollector, EventLog, ExperimentLogger
    from hardware.serial_communication import ArduinoLink

    logger = ExperimentLogger(paths.data_csv, paths.source, fsync=False)
    collector = DataCollector(logger, EventLog(paths.events_csv), label=label)
    link = ArduinoLink("VIRTUAL", virtual_speed=speed, virtual_seed=seed)
    link.on_reading, link.on_message, link.on_rejected = collector.on_reading, collector.on_message, collector.on_rejected
    link.connect()
    link.start()
    link.send("MODE," + mode)
    if mode == "PYTHON":
        link.set_heartbeat(config.HEARTBEAT_S)
    collector.start(label)
    phase = None
    t_end = time.monotonic() + 120
    while collector.data_seconds < data_seconds and time.monotonic() < t_end:
        if mode == "PYTHON":                                   # scripted ON/OFF pattern so the data has both states
            want = int(collector.data_seconds // 40) % 2
            if want != phase:
                phase = want
                link.send(f"COOLING,{want}")
        time.sleep(0.03)
    summary = collector.stop()
    link.stop()
    return summary


def run(speed: float = 100.0, minutes: float = 10.0, keep: bool = False) -> int:
    from analysis.analyze_data import run_analysis
    from analysis.data_io import load_measurements
    from ai.export_model import consistency_check
    from ai.model_io import load_bundle
    from ai.train_model import train_from_frame
    from runtime import Runtime

    paths = config.VIRTUAL_PATHS
    print("*** SELF-TEST on the VIRTUAL Arduino - a software test signal, not a measurement ***\n")
    if not keep:
        for d in (config.VIRTUAL_DATA_DIR, config.VIRTUAL_GRAPHS_DIR, config.VIRTUAL_MODELS_DIR):
            shutil.rmtree(d, ignore_errors=True)

    print("1) Recording four virtual sessions")
    plan = [("virtual_monitor", "MONITOR", 1), ("virtual_local", "LOCAL", 2),
            ("virtual_python_toggle", "PYTHON", 3), ("virtual_monitor_b", "MONITOR", 4)]
    seconds = minutes * 60.0
    for label, mode, seed in plan:
        s = _record(label, mode, seed, seconds, speed, paths)
        check(f"session {label} ({mode})", s["rows_saved"] >= 0.95 * seconds and s["rejected_lines"] == 0,
              f"{s['rows_saved']} rows, {s['gaps']} gaps, {s['rejected_lines']} rejected")

    df = load_measurements(paths.data_csv, allowed_sources=("virtual",))
    check("only virtual rows in the virtual file", set(df["source"]) == {"virtual"})
    check("cooling relay used in both states", df["cooling_state"].nunique() == 2)
    real = config.EXPERIMENTAL_CSV
    check("real experimental_data.csv untouched",
          (not real.exists()) or "virtual" not in real.read_text(encoding="utf-8", errors="ignore"))

    print("\n2) Analysis")
    res = run_analysis(df, paths.graphs_dir, banner="VIRTUAL TEST DATA - not a measurement")
    check("graphs and reports written", all(Path(p).exists() for p in res["graphs"]) and Path(res["report"]).exists(),
          f"{len(res['graphs'])} graphs")

    print("\n3) Machine learning (virtual data)")
    tr = train_from_frame(df, out_dir=paths.models_dir, graphs_dir=paths.graphs_dir, data_source="virtual")
    skill = tr.card["skill_vs_persistence_test"] if tr.card else float("nan")
    check("model trained and READY", tr.status == "READY" and tr.saved, f"status {tr.status}, skill {skill:.0%}")
    bundle = load_bundle(paths.models_dir)
    check("model card marks it as virtual", bundle is not None and bundle.data_source == "virtual")

    print("\n4) Live prediction through the same serial path")
    rt = Runtime()
    rt.connect("VIRTUAL", virtual_speed=speed, virtual_seed=9)
    t_end = time.monotonic() + 60
    while time.monotonic() < t_end:
        s = rt.snapshot()
        if s["n_resolved"] >= 150:
            break
        time.sleep(0.1)
    s = rt.snapshot()
    rt.disconnect()
    check("predictions made and compared with the real T1 later", s["n_resolved"] >= 150 and s["rolling_mae"] is not None,
          f"{s['n_resolved']} resolved, rolling MAE {s['rolling_mae']:.1f} degC" if s["rolling_mae"] is not None else "")
    check("predictions logged", paths.predictions_csv.exists())

    print("\n5) Export to Arduino and consistency check")
    c = consistency_check(bundle, df)
    ok = c.get("ok") and c["max_abs_diff_float32_C"] < 1e-3 and (not c["compiled_cpp"] or c["max_abs_diff_cpp_C"] < 1e-3)
    check("float32 / generated C++ match scikit-learn", ok,
          f"max diff float32 {c.get('max_abs_diff_float32_C', float('nan')):.1e} degC"
          + (f", C++ {c['max_abs_diff_cpp_C']:.1e} degC" if c.get("compiled_cpp") else ", C++ compiler not found"))

    print()
    if all(RESULTS):
        print(f"SELFTEST PASSED ({len(RESULTS)} checks).  Virtual outputs are in {config.VIRTUAL_DATA_DIR}, "
              f"{config.VIRTUAL_GRAPHS_DIR} and {config.VIRTUAL_MODELS_DIR}.")
        return 0
    print(f"SELFTEST FAILED ({RESULTS.count(False)} of {len(RESULTS)} checks).")
    return 1
