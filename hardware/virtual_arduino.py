"""
VirtualArduino - a SOFTWARE-ONLY stand-in for the Arduino, for testing this Python system when
no hardware is connected.

It speaks the same serial protocol and re-implements the sketch's modes and safety layer, but the
temperatures come from a made-up thermal toy model.  EVERYTHING it produces is a software test
signal: it is stored in data/virtual_test/ (never in experimental_data.csv) and models trained
on it are marked "virtual" and are refused for the real prototype.
"""
from __future__ import annotations

import math
import random
import threading
import time

import config

# ---- toy physics (not engineering data) -------------------------------------------------
K_HEAT_C = 330.0        # burner ON: equilibrium rise of T1 above ambient with no cooling [degC]
COOL_EFFECT = 0.30      # share of that rise removed while the cooling relay is ON
TAU1_S = 45.0           # T1 time constant [s]
TAU2_S = 20.0           # T2 follows T1 with this lag [s]
R2 = 0.35               # T2 rise as a share of the T1 rise
NOISE_C = 0.35
MIN_SWITCH_MS = 3000
SAFE_STATE_COOLING_ON = True

_EVENT_NAMES = {
    "NONE": "NORMAL",
    "SENSOR_FAULT": "T1_SENSOR_FAULT_FAILSAFE",
    "WARN": "WARN_TEMP_COOLING_FORCED",
    "MAX": "MAX_TEMP_ALARM_STOP_HEAT",
    "COMM_LOST": "COMM_LOST_FAILSAFE",
}


class VirtualArduino:
    NAME = "AeroTherm-VIRTUAL"
    FW = "virtual-1.0"

    def __init__(self, *, speed: float = 1.0, seed: int = 1, sample_ms: int = 1000,
                 limits: dict | None = None, comm_timeout_s: float = 5.0,
                 burner: str = "pulses") -> None:
        self.speed = max(0.1, float(speed))
        self.sample_ms = int(sample_ms)
        self.limits = dict(config.DEFAULT_LIMITS)
        if limits:
            self.limits.update(limits)
        self.comm_timeout_s = float(comm_timeout_s)
        self.burner = burner                      # "pulses" | "on" | "off"
        self.is_open = True

        self._rng = random.Random(seed)
        self._lock = threading.RLock()
        self._t0 = time.monotonic()
        self._next_row_ms = 0
        self._out = bytearray()
        self._rx = bytearray()

        # firmware state (mirrors the sketch)
        self.mode = "MONITOR"
        self.cooling_on = False
        self.python_request = False
        self.warn_latched = False
        self.max_latched = False
        self.reason = "NONE"
        self.comm_lost = False
        self._last_cmd_mono = time.monotonic()
        self._last_switch_ms = -10 ** 9
        self._last_t1: float | None = None

        # toy physics
        self.ambient_c = 25.0
        self.t1_true = self.ambient_c
        self.t2_true = self.ambient_c
        self.fault_t1 = False
        self.fault_t2 = False
        self._seg_end_s = 10.0
        self._seg_on = False

        self._println(config.CSV_HEADER)
        self._println(self._info_line("#INFO"))

    # ------------------------------------------------------------------ test helpers
    def set_fault(self, sensor: int, on: bool) -> None:
        """Simulate a thermocouple that comes loose (sensor 1 or 2)."""
        with self._lock:
            if sensor == 1:
                self.fault_t1 = bool(on)
            else:
                self.fault_t2 = bool(on)

    # ------------------------------------------------------------------ transport interface
    def read(self, size: int | None = None) -> bytes:
        deadline = time.monotonic() + config.SERIAL_TIMEOUT_S
        while True:
            if not self.is_open:
                raise OSError("virtual port closed")
            with self._lock:
                self._advance()
                if self._out:
                    n = len(self._out) if size is None else min(size, len(self._out))
                    data = bytes(self._out[:n])
                    del self._out[:n]
                    return data
            if time.monotonic() >= deadline:
                return b""
            time.sleep(0.004)

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise OSError("virtual port closed")
        with self._lock:
            self._rx.extend(data)
            while b"\n" in self._rx:
                line, _, rest = bytes(self._rx).partition(b"\n")
                self._rx = bytearray(rest)
                text = line.decode("ascii", errors="ignore").strip()
                if text:
                    self._handle_command(text)
        return len(data)

    def close(self) -> None:
        self.is_open = False

    # ------------------------------------------------------------------ time and rows
    def _virtual_now_ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000.0 * self.speed)

    def _advance(self) -> None:
        now_ms = self._virtual_now_ms()
        while self._next_row_ms <= now_ms:
            self._make_row()
        self._control(self._last_t1, now_ms)       # the sketch also runs its control every loop

    def _burner_on(self, t_s: float) -> bool:
        if self.burner == "on":
            return t_s >= 10.0
        if self.burner == "off":
            return False
        while t_s >= self._seg_end_s:
            self._seg_on = not self._seg_on
            self._seg_end_s += self._rng.uniform(60.0, 150.0)
        return self._seg_on

    @staticmethod
    def _quantize(x: float) -> float:
        return round(x * 4.0) / 4.0                # MAX6675 resolution is 0.25 degC

    def _make_row(self) -> None:
        t_ms = self._next_row_ms
        self._next_row_ms += self.sample_ms
        dt = self.sample_ms / 1000.0
        heat = 1.0 if self._burner_on(t_ms / 1000.0) else 0.0
        cool = COOL_EFFECT if self.cooling_on else 0.0
        eq1 = self.ambient_c + K_HEAT_C * heat * (1.0 - cool)
        self.t1_true += (1.0 - math.exp(-dt / TAU1_S)) * (eq1 - self.t1_true)
        eq2 = self.ambient_c + R2 * (self.t1_true - self.ambient_c)
        self.t2_true += (1.0 - math.exp(-dt / TAU2_S)) * (eq2 - self.t2_true)

        t1 = None if self.fault_t1 else self._quantize(self.t1_true + self._rng.gauss(0.0, NOISE_C))
        t2 = None if self.fault_t2 else self._quantize(self.t2_true + self._rng.gauss(0.0, NOISE_C))
        self._last_t1 = t1
        self._control(t1, t_ms)                    # sample -> control -> print (same order as the sketch)

        def fmt(v):
            return "nan" if v is None else f"{v:.2f}"

        self._println(f"{t_ms},{fmt(t1)},{fmt(t2)},{int(self.cooling_on)},"
                      f"{'OK' if t1 is not None else 'ERR'},{'OK' if t2 is not None else 'ERR'}")

    # ------------------------------------------------------------------ firmware logic (mirror)
    def _control(self, t1: float | None, now_ms: int) -> None:
        lim = self.limits
        self.comm_lost = (self.mode == "PYTHON"
                          and (time.monotonic() - self._last_cmd_mono) > self.comm_timeout_s)
        if t1 is not None:
            if t1 >= lim["max_c"]:
                self.max_latched = True
            elif t1 <= lim["max_c"] - lim["hyst_c"]:
                self.max_latched = False
            if t1 >= lim["warn_c"]:
                self.warn_latched = True
            elif t1 <= lim["warn_c"] - lim["hyst_c"]:
                self.warn_latched = False

        reason = "NONE"
        want = self.cooling_on
        if t1 is None:
            reason, want = "SENSOR_FAULT", SAFE_STATE_COOLING_ON
        elif self.max_latched:
            reason, want = "MAX", True
        elif self.warn_latched:
            reason, want = "WARN", True
        elif self.mode == "PYTHON":
            if self.comm_lost:
                reason, want = "COMM_LOST", SAFE_STATE_COOLING_ON
            else:
                want = self.python_request
        elif self.mode == "LOCAL":
            if t1 >= lim["cool_on_c"]:
                want = True
            elif t1 <= lim["cool_off_c"]:
                want = False
        else:                                      # MONITOR
            want = False

        if reason != self.reason:
            self.reason = reason
            self._println("#EVENT," + _EVENT_NAMES[reason])
        urgent = reason != "NONE" and want
        if want != self.cooling_on and (urgent or now_ms - self._last_switch_ms >= MIN_SWITCH_MS):
            self.cooling_on = want
            self._last_switch_ms = now_ms

    def _heartbeat(self) -> None:
        self._last_cmd_mono = time.monotonic()

    def _handle_command(self, text: str) -> None:
        c = text.strip().upper()
        if c in ("COOLING,1", "COOLING,0"):
            self._heartbeat()
            if self.mode == "PYTHON":
                self.python_request = c.endswith("1")
                self._println(f"#ACK,COOLING,{int(self.python_request)}")
            else:
                self._println("#WARN,IGNORED_NOT_IN_PYTHON_MODE")
        elif c in ("MODE,MONITOR", "MODE,LOCAL", "MODE,PYTHON"):
            self.mode = c.split(",")[1]
            if self.mode == "PYTHON":
                self.python_request = self.cooling_on      # no sudden change on entering
                self._heartbeat()
            self._println("#ACK,MODE," + self.mode)
        elif c == "PING":
            self._heartbeat()
            self._println("#PONG")
        elif c == "HELLO":
            self._heartbeat()
            self._println(self._info_line("#HELLO"))
        elif c == "STATUS":
            self._println(f"#STATUS,mode={self.mode},cooling={int(self.cooling_on)},"
                          f"commLost={int(self.comm_lost)},warn={int(self.warn_latched)},max={int(self.max_latched)}")
        else:
            self._println("#ERR,BAD_CMD")

    def _info_line(self, tag: str) -> str:
        lim = self.limits
        return (f"{tag},{self.NAME},fw={self.FW},proto=1,mode={self.mode},"
                f"relay={'ON' if self.cooling_on else 'OFF'},warn_c={lim['warn_c']:.1f},max_c={lim['max_c']:.1f},"
                f"cool_on_c={lim['cool_on_c']:.1f},cool_off_c={lim['cool_off_c']:.1f},hyst_c={lim['hyst_c']:.1f},"
                f"timeout_ms={int(self.comm_timeout_s * 1000)},sample_ms={self.sample_ms}")

    def _println(self, text: str) -> None:
        self._out.extend((text + "\n").encode("ascii"))
