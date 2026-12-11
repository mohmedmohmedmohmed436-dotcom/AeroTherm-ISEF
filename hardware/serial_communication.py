"""
Serial link between the laptop (Python) and the Arduino Uno.

ArduinoLink owns ONE background reader thread.  It assembles lines, validates them with
hardware.protocol and hands the results to callbacks.  Bad data never kills the thread, and a
cable that is unplugged is detected and re-opened automatically.

It talks to any 'transport' offering read() / write() / close() / is_open: a real serial port
(SerialTransport, needs pyserial) or the software-only VirtualArduino used for testing.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import config
from hardware.protocol import LineAssembler, Message, Reading, build_command, classify_line

log = logging.getLogger("aerotherm.link")

VIRTUAL_PORT = "VIRTUAL"


class HandshakeError(RuntimeError):
    """The port opened but no AeroTherm data arrived."""


class PySerialMissing(RuntimeError):
    """pyserial is not installed."""


class LinkState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    ERROR = "ERROR"


# ----------------------------------------------------------------------------- port discovery
@dataclass(frozen=True)
class PortInfo:
    device: str
    description: str
    hwid: str
    likely_arduino: bool

    def label(self) -> str:
        star = "  (looks like an Arduino)" if self.likely_arduino else ""
        return f"{self.device} - {self.description}{star}"


_ARDUINO_VIDS = {0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4}      # Arduino, CH340, FTDI, CP210x
_ARDUINO_WORDS = ("arduino", "ch340", "ch341", "usb serial", "ftdi", "cp210")


def list_serial_ports() -> list:
    """All serial ports, Arduino-looking ones first."""
    try:
        from serial.tools import list_ports
    except ImportError as exc:
        raise PySerialMissing("pyserial is not installed.  Run:  pip install pyserial") from exc
    ports = []
    for p in list_ports.comports():
        desc = p.description or ""
        likely = (getattr(p, "vid", None) in _ARDUINO_VIDS) or any(w in desc.lower() for w in _ARDUINO_WORDS)
        ports.append(PortInfo(p.device, desc, getattr(p, "hwid", "") or "", bool(likely)))
    ports.sort(key=lambda x: (not x.likely_arduino, x.device))
    return ports


# ----------------------------------------------------------------------------- transports
class SerialTransport:
    """Real USB serial port (pyserial)."""

    def __init__(self, port: str, baud: int, timeout: float = config.SERIAL_TIMEOUT_S) -> None:
        try:
            import serial
        except ImportError as exc:
            raise PySerialMissing("pyserial is not installed.  Run:  pip install pyserial") from exc
        self._ser = serial.Serial(port=port, baudrate=baud, timeout=timeout, write_timeout=1.0)

    @property
    def is_open(self) -> bool:
        return bool(self._ser.is_open)

    def read(self) -> bytes:
        waiting = self._ser.in_waiting
        return self._ser.read(min(max(waiting, 1), 1024))      # waits up to `timeout` for 1 byte

    def write(self, data: bytes) -> int:
        n = self._ser.write(data)
        self._ser.flush()
        return n

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:                                      # noqa: BLE001 - closing must never raise
            pass


def open_transport(port: str, baud: int, *, virtual_speed: float = 1.0, virtual_seed: int = 1):
    if port.upper() == VIRTUAL_PORT:
        from hardware.virtual_arduino import VirtualArduino
        return VirtualArduino(speed=virtual_speed, seed=virtual_seed)
    return SerialTransport(port, baud)


def _safe_close(transport) -> None:
    if transport is not None:
        try:
            transport.close()
        except Exception:                                      # noqa: BLE001
            pass


def _friendly_open_error(port: str, exc: Exception) -> str:
    text = str(exc)
    low = text.lower()
    if any(w in low for w in ("permission", "access is denied", "busy", "resource")):
        return (f"Cannot open {port}: the port is busy.  Close the Arduino IDE Serial Monitor/Plotter and "
                f"any other program using {port}, then try again.  ({text})")
    if any(w in low for w in ("could not open port", "no such file", "filenotfound", "cannot find")):
        return (f"Cannot open {port}: port not found.  Check the USB cable and choose the port again "
                f"(python aerotherm.py ports).  ({text})")
    return f"Cannot open {port}: {text}"


# ----------------------------------------------------------------------------- the link
class ArduinoLink:
    def __init__(self, port: str, baud: int = config.BAUD_RATE, *, reconnect: bool = True,
                 startup_timeout_s: float = config.STARTUP_TIMEOUT_S,
                 virtual_speed: float = 1.0, virtual_seed: int = 1,
                 transport_factory: Optional[Callable[[], object]] = None) -> None:
        self.port = port
        self.baud = baud
        self.reconnect = reconnect
        self.startup_timeout_s = startup_timeout_s
        self.virtual = port.upper() == VIRTUAL_PORT
        self._factory = transport_factory or (
            lambda: open_transport(port, baud, virtual_speed=virtual_speed, virtual_seed=virtual_seed))

        # callbacks - set by the owner; they run on the reader thread and must be quick
        self.on_reading: Optional[Callable[[Reading], None]] = None
        self.on_message: Optional[Callable[[Message], None]] = None
        self.on_rejected: Optional[Callable[[str, str], None]] = None
        self.on_state: Optional[Callable[[LinkState, str], None]] = None

        self.state = LinkState.DISCONNECTED
        self.last_error = ""
        self.info: dict = {}                    # key=value pairs from #INFO / #HELLO
        self.rows_total = 0
        self.rows_fault = 0
        self.rows_rejected = 0
        self.messages_total = 0
        self.headers_seen = 0
        self.reconnects = 0
        self.last_reading: Optional[Reading] = None
        self.last_reading_mono: Optional[float] = None

        self._transport = None
        self._assembler = LineAssembler()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._heartbeat_s: Optional[float] = None
        self._last_heartbeat = 0.0

    # ------------------------------------------------------------------ connection
    def connect(self) -> None:
        """Open the port and wait until the Arduino starts talking (raises on failure)."""
        with self._lock:
            if self._transport is not None:
                return
            self._set_state(LinkState.CONNECTING, f"opening {self.port}")
            try:
                transport = self._factory()
            except PySerialMissing as exc:
                self._set_state(LinkState.ERROR, str(exc))
                raise
            except Exception as exc:                           # noqa: BLE001
                msg = _friendly_open_error(self.port, exc)
                self._set_state(LinkState.ERROR, msg)
                raise ConnectionError(msg) from exc
            self._assembler = LineAssembler()
            try:
                self._handshake(transport)
            except Exception as exc:                           # noqa: BLE001
                _safe_close(transport)
                self._set_state(LinkState.ERROR, str(exc))
                raise
            self._transport = transport
            self._set_state(LinkState.CONNECTED, f"connected to {self.port}")

    def _handshake(self, transport) -> None:
        """An Uno resets when the port opens, then prints the CSV header.  Wait for it (or for
        any data row); ask politely with HELLO once if the board stays silent."""
        t_open = time.monotonic()
        deadline = t_open + self.startup_timeout_s
        hello_sent = False
        while time.monotonic() < deadline:
            chunk = transport.read()
            seen = False
            for line in self._assembler.feed(chunk):
                kind = self._dispatch(line, count_rejects=False)
                if kind in ("header", "data"):
                    seen = True
            if seen:
                return
            if not hello_sent and time.monotonic() - t_open > 2.5:
                hello_sent = True
                try:
                    transport.write(build_command("HELLO"))
                except Exception:                              # noqa: BLE001
                    pass
        raise HandshakeError(
            f"No AeroTherm data received from {self.port} within {self.startup_timeout_s:.0f} s.  Check that "
            f"(1) the sketch is uploaded, (2) the baud rate is {self.baud}, (3) the Arduino IDE Serial Monitor "
            f"is closed, (4) this is the right port.")

    def start(self) -> None:
        """Start the background reader thread (call after connect())."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="aerotherm-link", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            transport, self._transport = self._transport, None
        _safe_close(transport)
        self._set_state(LinkState.DISCONNECTED, "closed")

    @property
    def connected(self) -> bool:
        return self.state == LinkState.CONNECTED and self._transport is not None

    # ------------------------------------------------------------------ commands
    def send(self, command: str) -> bool:
        """Send one command.  Unknown text raises ValueError (it is never sent).
        Returns False if the link is down."""
        data = build_command(command)
        with self._lock:
            transport = self._transport
            if transport is None or self.state != LinkState.CONNECTED:
                return False
            try:
                transport.write(data)
            except Exception as exc:                           # noqa: BLE001
                self._drop_connection(exc)
                return False
        return True

    def set_heartbeat(self, seconds: Optional[float]) -> None:
        """While set, a PING is sent every `seconds`.  Needed in PYTHON mode (the Arduino falls back
        to its safe state if it hears nothing for 5 s)."""
        self._heartbeat_s = seconds
        self._last_heartbeat = 0.0

    # ------------------------------------------------------------------ reader thread
    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            transport = self._transport
            if transport is None:
                if not self.reconnect:
                    break
                delays = config.RECONNECT_DELAYS_S
                if self._stop.wait(delays[min(attempt, len(delays) - 1)]):
                    break
                try:
                    self.connect()
                    self.reconnects += 1
                    attempt = 0
                except Exception as exc:                       # noqa: BLE001
                    attempt += 1
                    self.last_error = str(exc)
                continue
            try:
                chunk = transport.read()
            except Exception as exc:                           # noqa: BLE001
                self._drop_connection(exc)
                continue
            if chunk:
                for line in self._assembler.feed(chunk):
                    self._dispatch(line)
            self._maybe_heartbeat()

    def _maybe_heartbeat(self) -> None:
        if self._heartbeat_s is None:
            return
        now = time.monotonic()
        if now - self._last_heartbeat >= self._heartbeat_s:
            self._last_heartbeat = now
            self.send("PING")

    def _drop_connection(self, exc: Exception) -> None:
        with self._lock:
            transport, self._transport = self._transport, None
        _safe_close(transport)
        self.last_error = f"{type(exc).__name__}: {exc}"
        self._set_state(LinkState.DISCONNECTED, "connection lost - " + self.last_error)

    # ------------------------------------------------------------------ line handling
    def _dispatch(self, line: str, count_rejects: bool = True) -> str:
        kind, payload = classify_line(line)
        if kind == "data":
            reading = payload.stamped(time.time())
            self.rows_total += 1
            if not reading.all_ok:
                self.rows_fault += 1
            self.last_reading = reading
            self.last_reading_mono = time.monotonic()
            self._emit(self.on_reading, reading)
        elif kind == "message":
            self.messages_total += 1
            if payload.tag in ("INFO", "HELLO"):
                self.info.update(payload.kv)
                if payload.fields:
                    self.info["device"] = payload.fields[0]
            self._emit(self.on_message, payload)
        elif kind == "header":
            self.headers_seen += 1
        elif kind == "malformed" and count_rejects:
            self.rows_rejected += 1
            self._emit(self.on_rejected, line, payload.reason)
        return kind

    def _emit(self, callback, *args) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:                                      # noqa: BLE001 - never kill the reader
            log.exception("callback failed")

    def _set_state(self, state: LinkState, detail: str) -> None:
        self.state = state
        self._emit(self.on_state, state, detail)

    # ------------------------------------------------------------------ helpers
    def seconds_since_reading(self) -> Optional[float]:
        if self.last_reading_mono is None:
            return None
        return time.monotonic() - self.last_reading_mono

    def limits(self) -> dict:
        """Safety limits reported by the Arduino (falls back to config.DEFAULT_LIMITS)."""
        out = dict(config.DEFAULT_LIMITS)
        for key in out:
            if key in self.info:
                try:
                    out[key] = float(self.info[key])
                except ValueError:
                    pass
        return out

    def stats(self) -> dict:
        return {
            "state": self.state.value, "port": self.port, "rows": self.rows_total,
            "rows_with_sensor_fault": self.rows_fault, "rejected_lines": self.rows_rejected,
            "messages": self.messages_total, "reconnects": self.reconnects,
            "seconds_since_reading": self.seconds_since_reading(), "last_error": self.last_error,
        }
