"""
Optional AI control of the cooling RELAY (a low-voltage fan or pump - never gas, ignition or fuel).

Safety rules built in:
  * OFF by default; enabling needs an explicit supervisor confirmation and a model that is READY;
  * a model trained on virtual test data may only drive the virtual Arduino;
  * the Arduino keeps its own safety layer (sensor fault / over-temperature / lost communication)
    which this program can never override;
  * if valid predictions stop, the Arduino is switched to its LOCAL thermostat (baseline) and
    returns to AI control only after predictions have been stable again.
"""
from __future__ import annotations

import time
from typing import Optional

import config
from hardware.protocol import cooling_command


class CoolingPolicy:
    """Hysteresis rule on the PREDICTED T1: cooling ON above `on_c`, OFF below `off_c`,
    and never switching more often than every `min_dwell_s` seconds."""

    def __init__(self, on_c: float, off_c: float, min_dwell_s: float = 10.0) -> None:
        if off_c >= on_c:
            raise ValueError("off_c must be lower than on_c")
        self.on_c, self.off_c, self.min_dwell_s = float(on_c), float(off_c), float(min_dwell_s)
        self.reset()

    def reset(self) -> None:
        self.requested: Optional[bool] = None
        self._last_change_s = 0.0

    def decide(self, predicted_t1_c: float, now_s: float) -> Optional[bool]:
        """True/False = send this request now, None = change nothing."""
        want = self.requested
        if predicted_t1_c >= self.on_c:
            want = True
        elif predicted_t1_c <= self.off_c:
            want = False
        if want is None or want == self.requested:
            return None
        if self.requested is not None and now_s - self._last_change_s < self.min_dwell_s:
            return None
        self.requested = want
        self._last_change_s = now_s
        return want


class CoolingController:
    def __init__(self, link, policy: CoolingPolicy, *, fallback_after_s: float = 10.0) -> None:
        self.link = link
        self.policy = policy
        self.fallback_after_s = fallback_after_s
        self.enabled = False
        self.state = "OFF"                    # OFF | ARMED | FALLBACK
        self.last_action = ""
        self._last_ok_mono = 0.0
        self._ok_streak = 0

    def enable(self, *, supervisor_confirmed: bool, model_ready: bool, model_is_virtual: bool,
               link_is_virtual: bool) -> None:
        if not supervisor_confirmed:
            raise PermissionError("A supervisor must confirm before AI control is enabled.")
        if not model_ready:
            raise PermissionError("The model is not READY (see the training report).")
        if model_is_virtual and not link_is_virtual:
            raise PermissionError("A model trained on virtual test data may not control the real prototype.")
        if not self.link.connected:
            raise ConnectionError("The Arduino is not connected.")
        self.link.send("MODE,PYTHON")
        self.link.set_heartbeat(config.HEARTBEAT_S)
        self.policy.reset()
        self.enabled, self.state = True, "ARMED"
        self._last_ok_mono = time.monotonic()
        self._ok_streak = 0
        self.last_action = "AI control enabled"

    def disable(self) -> None:
        if not self.enabled:
            return
        self.enabled, self.state = False, "OFF"
        self.link.set_heartbeat(None)
        if self.link.connected:
            self.link.send("MODE,MONITOR")
        self.last_action = "AI control disabled - Arduino back to monitor-only"

    def step(self, reading, prediction, model_ok: bool, now_s: Optional[float] = None) -> Optional[str]:
        """Call once per reading.  `prediction` is the NEW prediction made for this reading (or None)."""
        if not self.enabled:
            return None
        now = time.monotonic() if now_s is None else now_s
        usable = prediction is not None and model_ok and reading.all_ok
        if usable:
            self._last_ok_mono = now
            self._ok_streak += 1
            if self.state == "FALLBACK" and self._ok_streak >= 5:
                self.link.send("MODE,PYTHON")
                self.policy.reset()
                self.state = "ARMED"
                self.last_action = "predictions stable again - AI control resumed"
                return self.last_action
            if self.state == "ARMED":
                want = self.policy.decide(prediction.predicted_t1_c, now)
                if want is not None:
                    self.link.send(cooling_command(want))
                    self.last_action = (f"requested cooling {'ON' if want else 'OFF'} "
                                        f"(predicted T1 {prediction.predicted_t1_c:.1f} degC)")
                    return self.last_action
        else:
            self._ok_streak = 0
            if self.state == "ARMED" and now - self._last_ok_mono >= self.fallback_after_s:
                self.link.send("MODE,LOCAL")
                self.state = "FALLBACK"
                self.last_action = "no valid prediction - Arduino's own thermostat took over"
                return self.last_action
        return None
