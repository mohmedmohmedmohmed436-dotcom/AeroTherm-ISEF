import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import config
from ai.train_model import train_from_frame
from analysis.data_io import load_measurements
from runtime import Runtime
from tests.helpers import temp_paths, wait_for
from tests.synthetic import make_dataset


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.paths = temp_paths(self.tmp, virtual=True)
        p = mock.patch.object(config, "paths_for", lambda virtual: self.paths)
        p.start()
        self.addCleanup(p.stop)
        self.rt = Runtime()
        self.addCleanup(self.rt.disconnect)

    def train_virtual_model(self):
        train_from_frame(make_dataset(4, 600), out_dir=self.paths.models_dir, data_source="virtual")

    def test_connect_snapshot_and_disconnect(self):
        self.rt.connect("VIRTUAL", virtual_speed=50)
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["latest"] is not None))
        s = self.rt.snapshot()
        self.assertTrue(s["connected"] and s["virtual"])
        self.assertEqual(s["info"]["device"], "AeroTherm-VIRTUAL")
        self.assertEqual(s["arduino_mode"], "MONITOR")
        self.assertEqual(s["model_state"], "NO_MODEL")
        self.assertIn("warn_c", s["limits"])
        self.rt.disconnect()
        self.assertFalse(self.rt.snapshot()["connected"])

    def test_collection_writes_virtual_rows_only_to_the_virtual_file(self):
        self.rt.connect("VIRTUAL", virtual_speed=50)
        sid = self.rt.start_collection("unit_test")
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["collector"]["rows_saved"] >= 20))
        summary = self.rt.stop_collection()
        self.assertGreaterEqual(summary["rows_saved"], 20)
        df = load_measurements(self.paths.data_csv, allowed_sources=("virtual",))
        self.assertEqual(set(df["source"]), {"virtual"})
        self.assertEqual(set(df["label"]), {"unit_test"})
        self.assertEqual(df["session_id"].iloc[0], sid)
        self.assertFalse(config.EXPERIMENTAL_CSV.exists() and "unit_test" in config.EXPERIMENTAL_CSV.read_text())

    def test_collecting_needs_a_connection(self):
        with self.assertRaises(ConnectionError):
            self.rt.start_collection("x")

    def test_modes_can_be_changed_but_ai_mode_is_not_a_button(self):
        self.rt.connect("VIRTUAL", virtual_speed=50)
        self.assertTrue(self.rt.set_mode("LOCAL"))
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["arduino_mode"] == "LOCAL"))
        with self.assertRaises(ValueError):
            self.rt.set_mode("PYTHON")

    def test_ai_control_is_refused_without_a_model_or_confirmation(self):
        self.rt.connect("VIRTUAL", virtual_speed=50)
        with self.assertRaises(PermissionError):
            self.rt.enable_control(supervisor_confirmed=True)             # no model yet
        self.train_virtual_model()
        self.rt.reload_model()
        with self.assertRaises(PermissionError):
            self.rt.enable_control(supervisor_confirmed=False)
        self.assertFalse(self.rt.snapshot()["control_enabled"])

    def test_ai_control_end_to_end_on_the_virtual_arduino(self):
        self.train_virtual_model()
        self.rt.connect("VIRTUAL", virtual_speed=100)
        self.assertEqual(self.rt.snapshot()["model_data_source"], "virtual")
        self.rt.enable_control(supervisor_confirmed=True)
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["arduino_mode"] == "PYTHON"))
        self.assertTrue(self.rt.snapshot()["control_enabled"])
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["n_resolved"] >= 30, timeout=20))
        # the toy burner reaches the warning limit: the Arduino's own safety layer must have acted regardless of the AI
        self.assertTrue(wait_for(lambda: any("WARN_TEMP" in text for _, text in self.rt.snapshot()["events"]), timeout=20))
        self.rt.disable_control()
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["arduino_mode"] == "MONITOR"))
        self.assertFalse(self.rt.snapshot()["control_enabled"])

    def test_predictions_use_only_the_matching_model(self):
        self.train_virtual_model()
        self.rt.connect("VIRTUAL", virtual_speed=100)
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["model_state"] == "OK", timeout=10))
        s = self.rt.snapshot()
        self.assertIn("VIRTUAL", s["model_description"])
        self.assertIsNotNone(s["prediction"])
        self.assertTrue(math.isfinite(s["prediction"].predicted_t1_c))
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["rolling_mae"] is not None, timeout=10))
        self.assertTrue(self.paths.predictions_csv.exists())

    def test_connect_failure_leaves_a_clean_state(self):
        with mock.patch("runtime.ArduinoLink.connect", side_effect=ConnectionError("boom")):
            with self.assertRaises(ConnectionError):
                self.rt.connect("VIRTUAL")
        self.assertFalse(self.rt.snapshot()["connected"])
        self.assertIn("boom", self.rt.snapshot()["last_error"])


if __name__ == "__main__":
    unittest.main()
