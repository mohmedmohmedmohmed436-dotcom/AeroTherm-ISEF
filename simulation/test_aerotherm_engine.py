"""
Golden-number tests for aerotherm_engine.py.
Run on a laptop: python test_aerotherm_engine.py
The last line must be: ALL TESTS PASSED
"""
from aerotherm_engine import (
    BASE,
    heat_input,
    risk_level,
    run_case,
    run_experiments,
    sweep_required_vs_load,
)


def near(actual, expected, tol, label):
    assert abs(actual - expected) <= tol, f"{label}: got {actual:.3f}, expected {expected} +/- {tol}"


def test_inputs():
    near(heat_input(80), 23680.0, 1e-6, "Q_in at 80% load")
    r = run_case({**BASE, "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 50})
    near(r["dTdt"], 20.0, 1e-9, "dT/dt")
    near(r["heat_capacity_J_per_K"], 2500.0, 1e-9, "heat capacity")
    near(r["mdot_req_gps"], 9.95, 0.01, "hydrogen required flow [g/s]")
    near(r["req_pct"], 66.3, 0.1, "hydrogen required cooling [%]")
    assert not r["insufficient"]


def test_standard_default_is_insufficient():
    r = run_case({**BASE, "engine": "Standard", "load_pct": 80, "cooling_pct": 100})
    near(r["mdot_req_gps"], 168.3, 0.1, "standard required flow [g/s]")
    near(r["req_pct"], 112.2, 0.1, "standard required cooling [%]")
    assert r["insufficient"] and r["rec_capped"]


def test_hydrogen_scenarios_at_80_percent():
    r = run_case({**BASE, "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 50})
    s = r["scenarios"]
    near(s["no_cooling"]["t_end"], 1288.3, 0.5, "no cooling, T at 60 s")
    assert s["no_cooling"]["t_to_limit"] == 30, s["no_cooling"]["t_to_limit"]
    near(s["recommended"]["t_steady"], 1000.0, 0.01, "recommended steady state")
    near(s["recommended"]["t_end"], 857.1, 1.0, "recommended, T at 60 s")
    assert s["recommended"]["t_to_limit"] is None
    assert s["half_recommended"]["t_to_limit"] == 51, s["half_recommended"]["t_to_limit"]
    near(s["half_recommended"]["t_end"], 1041.8, 1.0, "half recommended, T at 60 s")
    near(s["current_raw"]["t_end"], 941.4, 1.0, "current 50%, T at 60 s")
    assert s["current_raw"]["risk"] == "yellow"
    assert r["current_below_required"] and not r["fail_safe"]


def test_fail_safe_and_override():
    r = run_case({**BASE, "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 0})
    assert r["fail_safe"] and r["cooling_effective_pct"] == 100.0
    r = run_case({**BASE, "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 50, "sensor_fault": True})
    assert r["fail_safe"] and r["cooling_effective_pct"] == 100.0


def test_risk_thresholds():
    assert risk_level(899.9) == "green"
    assert risk_level(900.0) == "yellow"
    assert risk_level(999.9) == "yellow"
    assert risk_level(1000.0) == "red"


def test_load_sweep():
    rows = sweep_required_vs_load("Hydrogen")
    near(rows[8]["req_pct"], 66.3, 0.1, "sweep at 80% load")


def test_experiments():
    rows = run_experiments()
    assert len(rows) == 7
    e7 = [x for x in rows if x["id"] == "E7"][0]
    assert e7["fail_safe"] is True


if __name__ == "__main__":
    for t in [
        test_inputs,
        test_standard_default_is_insufficient,
        test_hydrogen_scenarios_at_80_percent,
        test_fail_safe_and_override,
        test_risk_thresholds,
        test_load_sweep,
        test_experiments,
    ]:
        t()
        print("PASS", t.__name__)
    print("ALL TESTS PASSED")
