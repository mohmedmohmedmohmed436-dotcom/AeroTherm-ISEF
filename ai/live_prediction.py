"""
Live T1 forecast: feed it every reading from the Arduino, it predicts T1 thirty seconds ahead
and later checks that prediction against the temperature that really followed.

    python aerotherm.py live --port COM3

A prediction is never called accurate by itself - every one is logged and compared with the real
T1 when its target time arrives (results/predictions_log.csv).
"""
from __future__ import annotations

import csv
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config                                                   # noqa: E402
from ai.features import features_from_history                   # noqa: E402
from ai.model_io import ModelBundle                             # noqa: E402
from hardware.protocol import Reading                           # noqa: E402

STATUS_TEXT = {
    "NO_MODEL": "No trained model yet - run: python aerotherm.py train",
    "WARMING_UP": "Collecting the first seconds of history",
    "SENSOR_FAULT": "A thermocouple reports a fault - no prediction",
    "TIMING_MISMATCH": "Rows do not arrive once per sample period - the model assumes one row per second",
    "OK": "Predicting",
}


@dataclass(frozen=True)
class PredictionResult:
    time_ms: int
    pc_epoch_s: float
    t1_now_c: float
    t2_now_c: float
    cooling_state: int
    predicted_t1_c: float
    horizon_s: int
    target_time_ms: int
    features: tuple


@dataclass(frozen=True)
class ResolvedPrediction:
    made: PredictionResult
    actual_t1_c: Optional[float]
    abs_error_c: Optional[float]
    outcome: str                       # "resolved" | "unresolved"


class LivePredictor:
    LOG_COLUMNS = ("source", "model_status", "session_id", "pc_time_iso_made", "time_ms_made", "T1_now_C",
                   "T2_now_C", "cooling_state_now", "predicted_T1_C", "horizon_s", "target_time_ms",
                   "actual_T1_C", "abs_error_C", "outcome")

    def __init__(self, bundle: Optional[ModelBundle], *, log_path=None, source: str = "arduino",
                 session_id_fn: Optional[Callable[[], str]] = None) -> None:
        self.bundle = bundle
        self.source = source
        self.log_path = Path(log_path) if log_path else None
        self._session_id_fn = session_id_fn or (lambda: "")
        self._lock = threading.RLock()
        n = bundle.spec.history_samples if bundle else 1
        self._t1: deque = deque(maxlen=n)
        self._t2: deque = deque(maxlen=n)
        self._pending: deque = deque()
        self._last_time_ms: Optional[int] = None
        self._run_active = False
        self._row = -1
        self._timing_violations = 0
        self.status = "NO_MODEL" if bundle is None else "WARMING_UP"
        self.last_prediction: Optional[PredictionResult] = None
        self.recent_resolved: deque = deque(maxlen=600)
        self._abs_err: deque = deque(maxlen=100)
        self.n_resolved = 0
        self.n_unresolved = 0

    # ------------------------------------------------------------------ main entry point
    def update(self, r: Reading) -> Optional[PredictionResult]:
        """Feed one reading.  Returns the new prediction, or None while there is none."""
        with self._lock:
            if self.bundle is None:
                self.status = "NO_MODEL"
                return None
            spec = self.bundle.spec
            lo, hi = spec.dt_bounds()
            prev_ms, self._last_time_ms = self._last_time_ms, r.time_ms

            if not r.all_ok:                                   # a fault ends the current run - nothing is filled in
                self._break_run()
                self.status = "SENSOR_FAULT"
                return None

            dt = None if prev_ms is None else (r.time_ms - prev_ms) / 1000.0
            continues = self._run_active and dt is not None and lo <= dt <= hi
            if continues:
                self._timing_violations = 0
            else:
                if self._run_active:
                    self._timing_violations += 1
                self._break_run()
                self._row = -1
            self._row += 1
            self._run_active = True
            self._t1.append(r.t1_c)
            self._t2.append(r.t2_c)

            while self._pending and self._pending[0][0] <= self._row:       # predictions whose time has come
                target_row, made = self._pending.popleft()
                if target_row == self._row:
                    err = abs(made.predicted_t1_c - r.t1_c)
                    self._finish(ResolvedPrediction(made, r.t1_c, err, "resolved"))

            if self._timing_violations >= 3:
                self.status = "TIMING_MISMATCH"
                return None
            if len(self._t1) < spec.history_samples:
                self.status = "WARMING_UP"
                return None
            feats = features_from_history(list(self._t1), list(self._t2), r.cooling_state, spec)
            y = self.bundle.predict(feats)
            pred = PredictionResult(r.time_ms, r.pc_epoch_s, r.t1_c, r.t2_c, r.cooling_state, y, spec.horizon_s,
                                    r.time_ms + spec.horizon_samples * int(round(spec.sample_period_s * 1000)),
                                    tuple(float(v) for v in feats))
            self._pending.append((self._row + spec.horizon_samples, pred))
            self.last_prediction = pred
            self.status = "OK"
            return pred

    def _break_run(self) -> None:
        for _, made in self._pending:
            self._finish(ResolvedPrediction(made, None, None, "unresolved"))
        self._pending.clear()
        self._t1.clear()
        self._t2.clear()
        self._run_active = False

    def _finish(self, res: ResolvedPrediction) -> None:
        self.recent_resolved.append(res)
        if res.outcome == "resolved":
            self.n_resolved += 1
            self._abs_err.append(res.abs_error_c)
        else:
            self.n_unresolved += 1
        self._log(res)

    # ------------------------------------------------------------------ results
    @property
    def rolling_mae(self) -> Optional[float]:
        with self._lock:
            return float(sum(self._abs_err) / len(self._abs_err)) if self._abs_err else None

    @property
    def status_text(self) -> str:
        return STATUS_TEXT.get(self.status, self.status)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self.status, "status_text": self.status_text,
                "model_description": self.bundle.description if self.bundle else "no model",
                "model_status": self.bundle.status if self.bundle else "NO_MODEL",
                "data_source": self.bundle.data_source if self.bundle else "",
                "prediction": self.last_prediction, "rolling_mae": self.rolling_mae,
                "n_resolved": self.n_resolved, "n_unresolved": self.n_unresolved,
                "resolved": list(self.recent_resolved)[-300:],
            }

    # ------------------------------------------------------------------ log file
    def _log(self, res: ResolvedPrediction) -> None:
        if self.log_path is None:
            return
        m = res.made
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            fresh = (not self.log_path.exists()) or self.log_path.stat().st_size == 0
            with open(self.log_path, "a", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                if fresh:
                    w.writerow(self.LOG_COLUMNS)
                made_iso = datetime.fromtimestamp(m.pc_epoch_s).astimezone().isoformat(timespec="milliseconds") if m.pc_epoch_s else ""
                w.writerow([self.source, self.bundle.status if self.bundle else "NO_MODEL", self._session_id_fn(),
                            made_iso, m.time_ms, f"{m.t1_now_c:.2f}", f"{m.t2_now_c:.2f}", m.cooling_state,
                            f"{m.predicted_t1_c:.2f}", m.horizon_s, m.target_time_ms,
                            "" if res.actual_t1_c is None else f"{res.actual_t1_c:.2f}",
                            "" if res.abs_error_c is None else f"{res.abs_error_c:.2f}", res.outcome])
        except OSError:
            pass                                   # a locked log file must not stop the live display


# ============================================================================= command line
def run_live(*, port: Optional[str], virtual: bool, speed: float, enable_control: bool,
             baud: int = config.BAUD_RATE) -> int:
    from runtime import Runtime
    from hardware.collect_data import choose_port_interactively

    rt = Runtime()
    if virtual:
        print("*** VIRTUAL ARDUINO - software test signal, NOT a measurement ***")
    elif not port:
        port = choose_port_interactively()
    try:
        rt.connect("VIRTUAL" if virtual else port, baud, virtual_speed=speed)
    except Exception as exc:                                   # noqa: BLE001
        print(f"ERROR: {exc}")
        return 2
    snap = rt.snapshot()
    print(f"Connected.  Model: {snap['model_description']}   (status {snap['model_status']})")
    if enable_control:
        print("\nAI control would let this program switch the cooling relay (a LOW-VOLTAGE fan or pump only).")
        print("The Arduino keeps its own safety layer and can never be overridden.")
        answer = input("Type YES if a supervisor is present and the relay drives only a low-voltage fan/pump: ")
        try:
            rt.enable_control(supervisor_confirmed=answer.strip() == "YES")
            print("AI control ENABLED.  Ctrl+C returns the Arduino to monitor-only.")
        except Exception as exc:                               # noqa: BLE001
            print(f"AI control NOT enabled: {exc}")
    print("\nCtrl+C to stop.\n")
    try:
        while True:
            time.sleep(1.0)
            s = rt.snapshot()
            r, p = s["latest"], s["prediction"]
            if r is None:
                continue
            t1 = f"{r.t1_c:7.2f}" if r.s1_ok else "  FAULT"
            t2 = f"{r.t2_c:7.2f}" if r.s2_ok else "  FAULT"
            pred = f"{p.predicted_t1_c:7.2f}" if (p is not None and s["model_state"] == "OK") else "    ---"
            mae = f"{s['rolling_mae']:.2f}" if s["rolling_mae"] is not None else "---"
            ctl = f"  AI-control={s['control_state']}" if s["control_enabled"] else ""
            sys.stdout.write(f"\r T1={t1}  T2={t2}  cooling={r.cooling_state}  | predicted T1(+{rt.horizon_s}s)={pred}"
                             f"  model={s['model_state']}  rolling MAE={mae} (n={s['n_resolved']}){ctl}".ljust(130))
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        rt.disconnect()
    print("\nStopped.  Predictions are logged in", config.paths_for(virtual).predictions_csv)
    return 0
