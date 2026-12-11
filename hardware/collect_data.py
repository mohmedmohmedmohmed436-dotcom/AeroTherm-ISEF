"""
Reliable data collection from the Arduino into CSV files.

  * ExperimentLogger - append-only CSV, every row is flushed (and fsync'ed for real data), so a
                       crash or a pulled plug loses at most the row being written.
  * DataCollector    - start()/stop(); detects Arduino resets (new session) and lost rows (gaps).
  * run_collect()    - command-line front end:  python aerotherm.py collect --port COM3 --label coil_only

Sensor-fault rows are stored too (temperature left EMPTY, status ERR) so the fault report can count
them - a fault is never turned into a number.  Malformed lines go to data/rejected_lines.log.
Real data only ever goes to data/experimental_data.csv; the virtual Arduino writes elsewhere.
"""
from __future__ import annotations

import csv
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # python hardware/collect_data.py works

import config                                                  # noqa: E402
from hardware.protocol import Message, Reading                 # noqa: E402


class LoggerError(RuntimeError):
    """Problem with the CSV file (locked, wrong header, wrong data source)."""


def clean_label(label: str) -> str:
    text = re.sub(r"[^\w\-. ]+", "_", (label or "").strip()).strip()
    return text or "unlabeled"


def _iso(epoch_s: float) -> str:
    if not epoch_s:
        return ""
    return datetime.fromtimestamp(epoch_s).astimezone().isoformat(timespec="milliseconds")


# ============================================================================= CSV logger
class ExperimentLogger:
    COLUMNS = ("session_id", "label", "pc_time_iso", "pc_epoch_s", "time_ms", "T1_C", "T2_C",
               "cooling_state", "sensor1_status", "sensor2_status", "source")

    def __init__(self, path, source: str = "arduino", *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.source = source
        self.fsync = fsync
        self.rows_written = 0
        self._fh = None
        self._writer = None
        self._lock = threading.Lock()
        self._guard()

    def _guard(self) -> None:
        if self.source not in ("arduino", "virtual"):
            raise LoggerError(f"unknown data source {self.source!r}")
        here = self.path.resolve()
        if here == config.EXPERIMENTAL_CSV.resolve() and self.source != "arduino":
            raise LoggerError("Only real Arduino measurements may be written to experimental_data.csv.")
        if self.source == "arduino" and here.parent == config.VIRTUAL_DATA_DIR.resolve():
            raise LoggerError("Real Arduino data must not be written into the virtual_test folder.")

    def open(self) -> None:
        with self._lock:
            if self._fh is not None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            header = ",".join(self.COLUMNS)
            fresh = (not self.path.exists()) or self.path.stat().st_size == 0
            ends_with_newline = True
            if not fresh:
                with open(self.path, "r", encoding="utf-8", newline="") as fh:
                    first = fh.readline().strip()
                if first != header:
                    raise LoggerError(f"{self.path.name} already exists with a different header.  "
                                      f"Rename or move it, then collect again.")
                with open(self.path, "rb") as fb:
                    fb.seek(-1, os.SEEK_END)
                    ends_with_newline = fb.read(1) == b"\n"
            try:
                self._fh = open(self.path, "a", encoding="utf-8", newline="")
            except PermissionError as exc:
                raise LoggerError(f"Cannot write to {self.path}.  Close it in Excel (or any other program) "
                                  f"and try again.") from exc
            self._writer = csv.writer(self._fh, lineterminator="\n")
            if fresh:
                self._writer.writerow(self.COLUMNS)
            elif not ends_with_newline:
                self._fh.write("\n")                 # a previous run was cut in the middle of a row
            self._sync()

    def write_reading(self, session_id: str, label: str, r: Reading) -> None:
        if self._fh is None:
            self.open()
        with self._lock:
            self._writer.writerow([
                session_id, label, _iso(r.pc_epoch_s), f"{r.pc_epoch_s:.3f}", r.time_ms,
                f"{r.t1_c:.2f}" if r.s1_ok else "",
                f"{r.t2_c:.2f}" if r.s2_ok else "",
                r.cooling_state, "OK" if r.s1_ok else "ERR", "OK" if r.s2_ok else "ERR", self.source,
            ])
            self._sync()
            self.rows_written += 1

    def _sync(self) -> None:
        self._fh.flush()
        if self.fsync:
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._sync()
                finally:
                    self._fh.close()
                    self._fh = None
                    self._writer = None


class EventLog:
    """Arduino '#...' messages and collection events, with the laptop time."""
    COLUMNS = ("pc_time_iso", "session_id", "label", "event", "detail")

    def __init__(self, path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(self, session_id: str, label: str, event: str, detail: str = "") -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fresh = (not self.path.exists()) or self.path.stat().st_size == 0
            with open(self.path, "a", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                if fresh:
                    w.writerow(self.COLUMNS)
                w.writerow([_iso(time.time()), session_id, label, event, detail])


# ============================================================================= collector
class DataCollector:
    """Receives Readings from ArduinoLink and writes them down while active."""

    def __init__(self, logger: ExperimentLogger, events: Optional[EventLog] = None, *,
                 label: str = "unlabeled", rejected_log: Optional[Path] = None) -> None:
        self.logger = logger
        self.events = events
        self.label = clean_label(label)
        self.rejected_log = Path(rejected_log) if rejected_log else None
        self.session_id = ""
        self._base = ""
        self._used_ids: set = set()
        self._lock = threading.RLock()
        self._active = False
        self._reset_stats()

    def _reset_stats(self) -> None:
        self.rows_saved = 0
        self.rows_with_fault = 0
        self.gaps = 0
        self.max_gap_ms = 0
        self.resets = 0
        self.duplicates = 0
        self.rejected = 0
        self._first_ms: Optional[int] = None
        self._last_ms: Optional[int] = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def data_seconds(self) -> float:
        if self._first_ms is None or self._last_ms is None:
            return 0.0
        return max(0.0, (self._last_ms - self._first_ms) / 1000.0)

    # ------------------------------------------------------------------ start / stop
    def start(self, label: Optional[str] = None) -> str:
        with self._lock:
            if self._active:
                return self.session_id
            if label is not None:
                self.label = clean_label(label)
            base = datetime.now().strftime("%Y%m%d_%H%M%S")
            n = 1
            while base in self._used_ids:                 # two starts inside one second
                n += 1
                base = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}-{n}"
            self._used_ids.add(base)
            self._base, self.session_id = base, base
            self._reset_stats()
            self.logger.open()
            self._active = True
        self._event("COLLECTION_START", f"source={self.logger.source}")
        return self.session_id

    def stop(self) -> dict:
        with self._lock:
            was_active, self._active = self._active, False
            summary = self.stats()
        if was_active:
            self._event("COLLECTION_STOP", f"rows={summary['rows_saved']} faults={summary['rows_with_sensor_fault']} "
                                           f"gaps={summary['gaps']} resets={summary['arduino_resets']}")
        self.logger.close()
        return summary

    def stats(self) -> dict:
        return {
            "session_id": self.session_id, "label": self.label, "active": self._active,
            "rows_saved": self.rows_saved, "rows_with_sensor_fault": self.rows_with_fault,
            "gaps": self.gaps, "max_gap_s": self.max_gap_ms / 1000.0, "arduino_resets": self.resets,
            "duplicates": self.duplicates, "rejected_lines": self.rejected,
            "data_seconds": self.data_seconds, "file": str(self.logger.path),
        }

    # ------------------------------------------------------------------ callbacks (reader thread)
    def on_reading(self, r: Reading) -> None:
        pending = []
        with self._lock:
            if not self._active:
                return
            if self._last_ms is not None:
                if r.time_ms < self._last_ms:                     # Arduino restarted: time_ms began again
                    self.resets += 1
                    self.session_id = f"{self._base}-r{self.resets}"
                    self._first_ms = None
                    pending.append(("ARDUINO_RESET", f"time_ms went back to {r.time_ms}"))
                elif r.time_ms == self._last_ms:
                    self.duplicates += 1
                    return
                elif r.time_ms - self._last_ms > config.GAP_THRESHOLD_MS:
                    gap = r.time_ms - self._last_ms
                    self.gaps += 1
                    self.max_gap_ms = max(self.max_gap_ms, gap)
                    pending.append(("GAP", f"{gap / 1000.0:.1f} s without data"))
            if self._first_ms is None:
                self._first_ms = r.time_ms
            self._last_ms = r.time_ms
            self.logger.write_reading(self.session_id, self.label, r)
            self.rows_saved += 1
            if not r.all_ok:
                self.rows_with_fault += 1
            sid, label = self.session_id, self.label
        for name, detail in pending:
            self._event(name, detail, sid, label)

    def on_message(self, msg: Message) -> None:
        if not self._active:
            return
        if msg.tag in ("EVENT", "WARN", "ERR"):
            self._event(msg.tag, ",".join(msg.fields))

    def on_rejected(self, line: str, reason: str) -> None:
        self.rejected += 1
        if self.rejected_log is not None:
            self.rejected_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.rejected_log, "a", encoding="utf-8") as fh:
                fh.write(f"{_iso(time.time())}\t{reason}\t{line}\n")

    def on_link_state(self, state, detail: str) -> None:
        if self._active:
            self._event("LINK_" + getattr(state, "value", str(state)), detail)

    def _event(self, event: str, detail: str = "", session_id: Optional[str] = None,
               label: Optional[str] = None) -> None:
        if self.events is not None:
            try:
                self.events.write(session_id or self.session_id, label or self.label, event, detail)
            except OSError:
                pass


# ============================================================================= command line
def choose_port_interactively() -> str:
    from hardware.serial_communication import list_serial_ports
    ports = list_serial_ports()
    if not ports:
        raise SystemExit("No serial ports found.  Plug in the Arduino with the USB cable and try again.")
    print("Serial ports:")
    for i, p in enumerate(ports, 1):
        print(f"  {i}) {p.label()}")
    raw = input("Choose the Arduino port number [1]: ").strip() or "1"
    try:
        return ports[int(raw) - 1].device
    except (ValueError, IndexError):
        raise SystemExit("Invalid choice.") from None


def _fmt_t(v: float, ok: bool) -> str:
    return f"{v:7.2f}" if ok else "  FAULT"


def run_collect(*, port: Optional[str], label: str, duration_s: float, virtual: bool, speed: float,
                baud: int = config.BAUD_RATE, prompt: bool = True) -> int:
    from hardware.serial_communication import ArduinoLink, VIRTUAL_PORT

    paths = config.paths_for(virtual)
    if virtual:
        port = VIRTUAL_PORT
        print("*** VIRTUAL ARDUINO - software test signal, NOT a measurement.  Saved in "
              f"{paths.data_csv.parent} ***")
    elif not port:
        port = choose_port_interactively()

    logger = ExperimentLogger(paths.data_csv, paths.source, fsync=paths.fsync)
    collector = DataCollector(logger, EventLog(paths.events_csv), label=label, rejected_log=config.REJECTED_LOG)
    link = ArduinoLink(port, baud, virtual_speed=speed)
    link.on_reading = collector.on_reading
    link.on_message = collector.on_message
    link.on_rejected = collector.on_rejected
    link.on_state = collector.on_link_state

    print(f"Connecting to {port} at {baud} baud ... (the Uno restarts when the port opens)")
    try:
        link.connect()
    except Exception as exc:                                   # noqa: BLE001
        print(f"\nERROR: {exc}")
        return 2
    link.start()
    dev = link.info.get("device", "?")
    print(f"Connected.  Device: {dev}  firmware: {link.info.get('fw', '?')}  mode: {link.info.get('mode', '?')}")
    print(f"T1 = {config.SENSOR_ROLES['T1']}   |   T2 = {config.SENSOR_ROLES['T2']}")

    try:
        if prompt and sys.stdin.isatty():
            input("Press Enter to START logging (Ctrl+C stops) ... ")
        try:
            sid = collector.start(label)
        except LoggerError as exc:
            print(f"\nERROR: {exc}")
            return 3
        print(f"Logging to {paths.data_csv}\nsession {sid}, label '{collector.label}'"
              + (f", stops after {duration_s:.0f} s of data" if duration_s else ""))
        while True:
            time.sleep(0.5 if not virtual else 0.2)
            r = link.last_reading
            if r is not None:
                s = collector.stats()
                line = (f"\r t={s['data_seconds']:6.0f}s  T1={_fmt_t(r.t1_c, r.s1_ok)}  T2={_fmt_t(r.t2_c, r.s2_ok)}  "
                        f"cooling={r.cooling_state}  rows={s['rows_saved']}  faults={s['rows_with_sensor_fault']}  "
                        f"gaps={s['gaps']}  link={link.state.value}")
                sys.stdout.write(line.ljust(110))
                sys.stdout.flush()
            if duration_s and collector.data_seconds >= duration_s:
                break
    except KeyboardInterrupt:
        pass
    finally:
        summary = collector.stop()
        link.stop()
    print("\n\nStopped.  Summary:")
    for k in ("session_id", "label", "rows_saved", "rows_with_sensor_fault", "gaps", "max_gap_s",
              "arduino_resets", "rejected_lines", "data_seconds", "file"):
        print(f"  {k:24s} {summary[k]}")
    return 0
