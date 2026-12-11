"""
Synthetic recordings for UNIT TESTS ONLY.

These are made-up numbers used to check the code.  They are never real measurements and are never
written into data/experimental_data.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_session(session_id: str, *, n: int = 600, label: str = "synthetic", seed: int = 0,
                 cooling: str = "toggle", t1_fault_rows=(), t2_fault_rows=(), drop_rows=(),
                 start_epoch: float = 1.7e9) -> pd.DataFrame:
    """A burner-on/off toy recording in the same layout load_measurements() returns."""
    rng = np.random.default_rng(seed)
    t1 = t2 = 25.0
    burner = False
    next_switch = int(rng.integers(40, 90))
    rows = []
    for i in range(n):
        if i >= next_switch:
            burner = not burner
            next_switch = i + int(rng.integers(50, 120))
        if cooling == "toggle":
            cool = 1 if (i // 45) % 2 == 1 else 0
        else:
            cool = 1 if cooling == "on" else 0
        eq1 = 25.0 + 300.0 * float(burner) * (1.0 - 0.3 * cool)
        t1 += (1 - np.exp(-1 / 45.0)) * (eq1 - t1)
        eq2 = 25.0 + 0.35 * (t1 - 25.0)
        t2 += (1 - np.exp(-1 / 20.0)) * (eq2 - t2)
        m1 = round((t1 + rng.normal(0, 0.3)) * 4) / 4
        m2 = round((t2 + rng.normal(0, 0.3)) * 4) / 4
        ok1, ok2 = i not in set(t1_fault_rows), i not in set(t2_fault_rows)
        rows.append({
            "session_id": session_id, "label": label, "pc_epoch_s": start_epoch + i, "time_ms": i * 1000,
            "T1_C": m1 if ok1 else np.nan, "T2_C": m2 if ok2 else np.nan, "cooling_state": cool,
            "sensor1_status": "OK" if ok1 else "ERR", "sensor2_status": "OK" if ok2 else "ERR",
            "source": "arduino", "t_s": float(i),
        })
    df = pd.DataFrame(rows)
    if len(set(drop_rows)):
        df = df[~df.index.isin(set(drop_rows))].reset_index(drop=True)
    return df


def make_dataset(n_sessions: int = 4, n: int = 600, seed: int = 0, **kw) -> pd.DataFrame:
    frames = [make_session(f"20261201_10{i:02d}00", n=n, seed=seed + i, start_epoch=1.7e9 + i * 10_000, **kw)
              for i in range(n_sessions)]
    return pd.concat(frames, ignore_index=True)
