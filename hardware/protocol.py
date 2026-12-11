"""
AeroTherm serial protocol (Arduino <-> Python).  Pure functions, no I/O.

Arduino -> Python  (115200 baud, text lines ending in '\\n')
  header  : time_ms,T1_C,T2_C,cooling_state,sensor1_status,sensor2_status
  data    : 12345,512.25,201.50,0,OK,OK        (sensor fault ->  12346,nan,201.50,1,ERR,OK)
  message : every line that starts with '#'  (#INFO #HELLO #EVENT #ACK #WARN #ERR #PONG #STATUS)

Python -> Arduino  (ONLY these exact commands are ever sent)
  HELLO | PING | STATUS | MODE,MONITOR | MODE,LOCAL | MODE,PYTHON | COOLING,0 | COOLING,1
"""
from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass

import config

HEADER = config.CSV_HEADER
HEADER_FIELDS = tuple(HEADER.split(","))

_UINT_RE = re.compile(r"[0-9]{1,12}")

ALLOWED_COMMANDS = frozenset({
    "HELLO", "PING", "STATUS",
    "MODE,MONITOR", "MODE,LOCAL", "MODE,PYTHON",
    "COOLING,0", "COOLING,1",
})


class ProtocolError(ValueError):
    """A received line is not a valid AeroTherm data row."""

    def __init__(self, reason: str, line: str = "") -> None:
        super().__init__(f"{reason}: {line!r}")
        self.reason = reason
        self.line = line


@dataclass(frozen=True)
class Reading:
    """One validated data row.  A temperature is NaN when its sensor reported a fault."""
    time_ms: int
    t1_c: float
    t2_c: float
    cooling_state: int
    s1_ok: bool
    s2_ok: bool
    pc_epoch_s: float = 0.0          # laptop clock when the row arrived

    @property
    def all_ok(self) -> bool:
        return self.s1_ok and self.s2_ok

    def stamped(self, pc_epoch_s: float) -> "Reading":
        return dataclasses.replace(self, pc_epoch_s=pc_epoch_s)


@dataclass(frozen=True)
class Message:
    """A '#...' line: tag is the first word in upper case, kv holds key=value pairs."""
    tag: str
    fields: tuple
    kv: dict
    raw: str


# ----------------------------------------------------------------------------- parsing
def _parse_temp(raw: str, sensor_ok: bool, line: str) -> float:
    if not sensor_ok:
        return math.nan                       # a fault is NEVER turned into a number
    try:
        value = float(raw)
    except ValueError:
        raise ProtocolError("bad_temperature", line) from None
    if not math.isfinite(value):
        raise ProtocolError("nonfinite_temperature_with_OK_status", line)
    if not (config.T_MIN_VALID_C <= value <= config.T_MAX_VALID_C):
        raise ProtocolError("temperature_out_of_range", line)
    return value


def parse_data_line(line: str) -> Reading:
    """Validate one CSV row; raise ProtocolError with a short reason if anything is wrong."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) != 6:
        raise ProtocolError("wrong_field_count", line)
    t_raw, t1_raw, t2_raw, cool_raw, s1_raw, s2_raw = parts
    if not _UINT_RE.fullmatch(t_raw):
        raise ProtocolError("bad_time_ms", line)
    s1, s2 = s1_raw.upper(), s2_raw.upper()
    if s1 not in ("OK", "ERR") or s2 not in ("OK", "ERR"):
        raise ProtocolError("bad_sensor_status", line)
    if cool_raw not in ("0", "1"):
        raise ProtocolError("bad_cooling_state", line)
    t1 = _parse_temp(t1_raw, s1 == "OK", line)
    t2 = _parse_temp(t2_raw, s2 == "OK", line)
    return Reading(int(t_raw), t1, t2, int(cool_raw), s1 == "OK", s2 == "OK")


def parse_message(line: str) -> Message:
    body = line.strip()
    if body.startswith("#"):
        body = body[1:]
    parts = body.split(",")
    tag = parts[0].strip().upper()
    fields = tuple(p.strip() for p in parts[1:])
    kv = {}
    for f in fields:
        if "=" in f:
            k, _, v = f.partition("=")
            kv[k.strip().lower()] = v.strip()
    return Message(tag, fields, kv, line.strip())


def classify_line(line: str):
    """Return (kind, payload): kind is blank | header | message | data | malformed."""
    s = line.strip()
    if not s:
        return "blank", None
    if s.startswith("#"):
        return "message", parse_message(s)
    if s == HEADER:
        return "header", None
    if s.lower().startswith("time_ms"):
        return "malformed", ProtocolError("unexpected_header", s)
    try:
        return "data", parse_data_line(s)
    except ProtocolError as exc:
        return "malformed", exc


# ----------------------------------------------------------------------------- commands
def build_command(text: str) -> bytes:
    """Turn a command into bytes for the port.  Anything not in ALLOWED_COMMANDS is refused,
    so arbitrary text can never reach the Arduino (or its relay)."""
    cmd = text.strip().upper()
    if cmd not in ALLOWED_COMMANDS:
        raise ValueError(f"command not allowed: {text!r}")
    return (cmd + "\n").encode("ascii")


def cooling_command(on: bool) -> str:
    return "COOLING,1" if on else "COOLING,0"


# ----------------------------------------------------------------------------- line assembly
class LineAssembler:
    """Turns arbitrary byte chunks from the port into complete text lines.
    Partial lines are kept until their '\\n' arrives; absurdly long lines are discarded."""

    def __init__(self, max_len: int = 240) -> None:
        self._buf = bytearray()
        self._discard = False
        self.max_len = max_len
        self.overflows = 0

    def feed(self, data: bytes) -> list:
        out = []
        for b in data:
            if b == 0x0A:                                     # '\n'
                if self._discard:
                    self._discard = False
                elif self._buf:
                    text = self._buf.decode("ascii", errors="replace").strip()
                    if text:
                        out.append(text)
                self._buf.clear()
            elif self._discard:
                continue
            elif len(self._buf) >= self.max_len:
                self._discard = True
                self.overflows += 1
                self._buf.clear()
            else:
                self._buf.append(b)
        return out
