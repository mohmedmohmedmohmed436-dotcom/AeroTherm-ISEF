"""
Runtime - one object that wires everything together for the command line and the dashboard:

    Arduino --serial--> ArduinoLink --> DataCollector (CSV)      while "collecting"
                                   \\-> LivePredictor (T1 in 30 s)
                                    \\-> CoolingController        only if enabled by a supervisor

Everything runs on the link's reader thread; snapshot() gives other threads a consistent copy.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import config
from ai.controller import CoolingController, CoolingPolicy
from ai.live_prediction import LivePredictor
from ai.model_io import load_bundle
from hardware.collect_data import DataCollector, EventLog, ExperimentLogger
from hardware.protocol import Message, Reading
from hardware.serial_communication import ArduinoLink, LinkState, VIRTUAL_PORT


class Runtime:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.link: Optional[ArduinoLink] = None
        self.collector: Optional[DataCollector] = None
        self.predictor: Optional[LivePredictor] = None
        self.controller: Optional[CoolingController] = None
        self.virtual = False
        self.paths = config.REAL_PATHS
        self.horizon_s = config.FEATURE_HORIZON_S
        self.recent: deque = deque(maxlen=900)           # last 15 minutes at 1 Hz
        self.events: deque = deque(maxlen=80)
        self.latest: Optional[Reading] = None
        self.last_error = ""
        self.arduino_mode = "?"

    # ------------------------------------------------------------------ connection
    def connect(self, port: str, baud: int = config.BAUD_RATE, *, virtual_speed: float = 1.0,
                virtual_seed: int = 1) -> None:
        """Open the Arduino (or the VIRTUAL one), wait for its first data, start reading."""
        self.disconnect()
        virtual = port.upper() == VIRTUAL_PORT
        paths = config.paths_for(virtual)
        bundle = load_bundle(paths.models_dir)               # a virtual link only ever sees the virtual model
        predictor = LivePredictor(bundle, log_path=paths.predictions_csv, source=paths.source,
                                  session_id_fn=self._session_id)
        link = ArduinoLink(port, baud, virtual_speed=virtual_speed, virtual_seed=virtual_seed)
        link.on_reading, link.on_message = self._on_reading, self._on_message
        link.on_rejected, link.on_state = self._on_rejected, self._on_state
        with self._lock:
            self.virtual, self.paths, self.predictor = virtual, paths, predictor
            self.horizon_s = bundle.spec.horizon_s if bundle else config.FEATURE_HORIZON_S
            self.link, self.latest, self.last_error = link, None, ""
            self.recent.clear()
            self.events.clear()
        try:
            link.connect()
        except Exception as exc:                              # noqa: BLE001
            with self._lock:
                self.link = None
                self.last_error = str(exc)
            raise
        link.start()
        self._note(f"connected to {port}: {link.info.get('device', '?')} fw {link.info.get('fw', '?')}")

    def disconnect(self) -> None:
        with self._lock:
            link, collector, controller = self.link, self.collector, self.controller
        if controller is not None and controller.enabled:
            controller.disable()                              # hand the Arduino back to monitor-only
        if collector is not None:
            collector.stop()
        if link is not None:
            link.stop()
        with self._lock:
            self.link = self.collector = self.controller = None

    @property
    def connected(self) -> bool:
        return self.link is not None and self.link.connected

    # ------------------------------------------------------------------ data collection
    def start_collection(self, label: str) -> str:
        if not self.connected:
            raise ConnectionError("Connect to the Arduino first.")
        with self._lock:
            if self.collector is not None and self.collector.active:
                return self.collector.session_id
            logger = ExperimentLogger(self.paths.data_csv, self.paths.source, fsync=self.paths.fsync)
            collector = DataCollector(logger, EventLog(self.paths.events_csv), label=label,
                                      rejected_log=config.REJECTED_LOG)
            self.collector = collector
        return collector.start(label)

    def stop_collection(self) -> Optional[dict]:
        with self._lock:
            collector = self.collector
        return collector.stop() if collector is not None else None

    # ------------------------------------------------------------------ Arduino modes and AI control
    def set_mode(self, mode: str) -> bool:
        """Only the two non-AI modes can be chosen by hand; PYTHON mode belongs to the AI controller."""
        if mode not in ("MONITOR", "LOCAL"):
            raise ValueError("mode must be MONITOR or LOCAL")
        if self.controller is not None and self.controller.enabled:
            self.disable_control()
        return bool(self.link and self.link.send("MODE," + mode))

    def enable_control(self, *, supervisor_confirmed: bool) -> None:
        link, predictor = self.link, self.predictor
        if link is None or not link.connected:
            raise ConnectionError("The Arduino is not connected.")
        bundle = predictor.bundle if predictor else None
        if bundle is None:
            raise PermissionError("No trained model - run: python aerotherm.py train")
        lim = link.limits()
        controller = CoolingController(link, CoolingPolicy(lim["cool_on_c"], lim["cool_off_c"]))
        controller.enable(supervisor_confirmed=supervisor_confirmed, model_ready=bundle.status == "READY",
                          model_is_virtual=bundle.data_source == "virtual", link_is_virtual=self.virtual)
        with self._lock:
            self.controller = controller
        self._note("AI control ENABLED (supervisor confirmed)")

    def disable_control(self) -> None:
        with self._lock:
            controller = self.controller
        if controller is not None:
            controller.disable()
            self._note("AI control disabled")

    def reload_model(self) -> None:
        """Pick up a newly trained model (history and rolling statistics start again)."""
        with self._lock:
            paths = self.paths
        bundle = load_bundle(paths.models_dir)
        predictor = LivePredictor(bundle, log_path=paths.predictions_csv, source=paths.source,
                                  session_id_fn=self._session_id)
        with self._lock:
            self.predictor = predictor
            self.horizon_s = bundle.spec.horizon_s if bundle else config.FEATURE_HORIZON_S
        self._note("model reloaded: " + (bundle.description if bundle else "no model"))

    def request_status(self) -> bool:
        return bool(self.link and self.link.send("STATUS"))

    # ------------------------------------------------------------------ callbacks (link thread)
    def _on_reading(self, r: Reading) -> None:
        with self._lock:
            self.latest = r
            self.recent.append(r)
            collector, predictor, controller = self.collector, self.predictor, self.controller
        if collector is not None:
            collector.on_reading(r)
        pred = predictor.update(r) if predictor is not None else None
        if controller is not None and controller.enabled and predictor is not None:
            action = controller.step(r, pred, predictor.status == "OK")
            if action:
                self._note("AI control: " + action)

    def _on_message(self, msg: Message) -> None:
        if msg.tag in ("INFO", "HELLO") and "mode" in msg.kv:
            self.arduino_mode = msg.kv["mode"]
        elif msg.tag == "ACK" and len(msg.fields) >= 2 and msg.fields[0].upper() == "MODE":
            self.arduino_mode = msg.fields[1].upper()
        if msg.tag in ("EVENT", "WARN", "ERR", "ACK"):
            self._note("Arduino: #" + msg.tag + "," + ",".join(msg.fields))
        if self.collector is not None:
            self.collector.on_message(msg)

    def _on_rejected(self, line: str, reason: str) -> None:
        if self.collector is not None:
            self.collector.on_rejected(line, reason)

    def _on_state(self, state: LinkState, detail: str) -> None:
        if state in (LinkState.DISCONNECTED, LinkState.ERROR):
            self.last_error = detail
        controller = self.controller
        if state == LinkState.DISCONNECTED and controller is not None and controller.enabled:
            controller.disable()                              # after a reconnect the Arduino boots in MONITOR
            self._note("link lost - AI control switched off")
        if self.collector is not None:
            self.collector.on_link_state(state, detail)
        self._note(f"link {state.value}: {detail}")

    def _note(self, text: str) -> None:
        with self._lock:
            self.events.append((time.time(), text))

    def _session_id(self) -> str:
        c = self.collector
        return c.session_id if (c is not None and c.active) else ""

    # ------------------------------------------------------------------ snapshot for UIs
    def snapshot(self) -> dict:
        with self._lock:
            link, collector, predictor, controller = self.link, self.collector, self.predictor, self.controller
            latest, recent, events = self.latest, list(self.recent), list(self.events)
        p = predictor.snapshot() if predictor is not None else {
            "status": "NO_MODEL", "status_text": "", "model_description": "no model", "model_status": "NO_MODEL",
            "data_source": "", "prediction": None, "rolling_mae": None, "n_resolved": 0, "n_unresolved": 0, "resolved": []}
        return {
            "connected": bool(link and link.connected),
            "link_state": link.state.value if link else "DISCONNECTED",
            "port": link.port if link else "", "virtual": self.virtual,
            "latest": latest, "age_s": link.seconds_since_reading() if link else None,
            "recent": recent, "events": events,
            "info": dict(link.info) if link else {},
            "limits": link.limits() if link else dict(config.DEFAULT_LIMITS),
            "link_stats": link.stats() if link else {},
            "model_state": p["status"], "model_state_text": p["status_text"],
            "model_description": p["model_description"], "model_status": p["model_status"],
            "model_data_source": p["data_source"], "prediction": p["prediction"],
            "rolling_mae": p["rolling_mae"], "n_resolved": p["n_resolved"], "n_unresolved": p["n_unresolved"],
            "resolved": p["resolved"],
            "collecting": bool(collector and collector.active),
            "collector": collector.stats() if collector else None,
            "control_enabled": bool(controller and controller.enabled),
            "control_state": controller.state if controller else "OFF",
            "control_last_action": controller.last_action if controller else "",
            "last_error": self.last_error, "arduino_mode": self.arduino_mode,
        }
