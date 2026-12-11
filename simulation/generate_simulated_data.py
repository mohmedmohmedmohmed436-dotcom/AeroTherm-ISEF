"""
Write the engine-model results to data/simulated_data.csv.

These numbers come from aerotherm_engine.py and ASSUMED parameters.  They are model output,
NOT experimental data, and every row says so in the `source` column.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config                                                   # noqa: E402,F401  (puts simulation/ on sys.path)
import aerotherm_engine as eng                                  # noqa: E402

COLUMNS = ["source", "experiment_id", "name", "engine", "load_pct", "cooling_pct", "sensor_fault",
           "fail_safe", "time_s", "wall_temp_K_as_set", "wall_temp_K_with_failsafe", "t_limit_K", "risk_as_set"]


def build_rows(base=None) -> list:
    base = {**eng.BASE, **(base or {})}
    rows = []
    for e in eng.EXPERIMENTS:
        r = eng.run_case({**base, **e})
        raw, applied = r["scenarios"]["current_raw"], r["scenarios"]["current"]
        for t, (t_raw, t_app) in enumerate(zip(raw["temps"], applied["temps"])):
            rows.append({
                "source": "simulation", "experiment_id": e["id"], "name": e["name"], "engine": e["engine"],
                "load_pct": e["load_pct"], "cooling_pct": e["cooling_pct"],
                "sensor_fault": int(bool(e.get("sensor_fault", False))), "fail_safe": int(r["fail_safe"]),
                "time_s": t, "wall_temp_K_as_set": f"{t_raw:.2f}", "wall_temp_K_with_failsafe": f"{t_app:.2f}",
                "t_limit_K": r["t_limit"], "risk_as_set": raw["risk"],
            })
    return rows


def write_csv(path=None) -> Path:
    path = Path(path) if path else config.SIMULATED_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


if __name__ == "__main__":
    p = write_csv()
    print(f"wrote {p}")
    for row in eng.run_experiments():
        print(row)
