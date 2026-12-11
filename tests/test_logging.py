import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import config
from analysis.data_io import NoDataError, load_measurements
from hardware.collect_data import DataCollector, EventLog, ExperimentLogger, LoggerError, clean_label
from hardware.protocol import Reading


def reading(t_ms, t1=100.0, t2=50.0, cool=0, ok1=True, ok2=True, epoch=1.7e9):
    return Reading(t_ms, t1 if ok1 else math.nan, t2 if ok2 else math.nan, cool, ok1, ok2, epoch + t_ms / 1000.0)


class LoggerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.path = self.tmp / "d.csv"

    def test_header_and_append_across_reopen(self):
        lg = ExperimentLogger(self.path, "arduino", fsync=False)
        lg.write_reading("s1", "lab", reading(0))
        lg.close()
        lg2 = ExperimentLogger(self.path, "arduino", fsync=False)
        lg2.write_reading("s2", "lab", reading(1000))
        lg2.close()
        lines = self.path.read_text().splitlines()
        self.assertEqual(lines[0], ",".join(ExperimentLogger.COLUMNS))
        self.assertEqual(len(lines), 3)

    def test_every_row_is_on_disk_immediately(self):
        lg = ExperimentLogger(self.path, "arduino", fsync=True)
        lg.write_reading("s1", "lab", reading(0))
        # logger is still open - a second reader must already see the row (crash safety)
        self.assertEqual(len(self.path.read_text().splitlines()), 2)
        lg.close()

    def test_fault_rows_are_stored_with_empty_temperature(self):
        lg = ExperimentLogger(self.path, "arduino", fsync=False)
        lg.write_reading("s1", "lab", reading(0, ok1=False))
        lg.close()
        row = self.path.read_text().splitlines()[1].split(",")
        cols = ExperimentLogger.COLUMNS
        self.assertEqual(row[cols.index("T1_C")], "")
        self.assertEqual(row[cols.index("sensor1_status")], "ERR")
        self.assertEqual(row[cols.index("T2_C")], "50.00")

    def test_virtual_data_cannot_enter_the_real_file(self):
        with self.assertRaises(LoggerError):
            ExperimentLogger(config.EXPERIMENTAL_CSV, "virtual")

    def test_real_data_cannot_enter_the_virtual_folder(self):
        with self.assertRaises(LoggerError):
            ExperimentLogger(config.VIRTUAL_DATA_DIR / "x.csv", "arduino")

    def test_unknown_source_refused(self):
        with self.assertRaises(LoggerError):
            ExperimentLogger(self.path, "simulation")

    def test_foreign_file_is_not_overwritten(self):
        self.path.write_text("a,b,c\n1,2,3\n")
        with self.assertRaises(LoggerError):
            ExperimentLogger(self.path, "arduino").open()
        self.assertEqual(self.path.read_text(), "a,b,c\n1,2,3\n")

    def test_row_cut_by_a_crash_is_repaired(self):
        lg = ExperimentLogger(self.path, "arduino", fsync=False)
        lg.write_reading("s1", "lab", reading(0))
        lg.close()
        with open(self.path, "a") as fh:
            fh.write("s1,lab,2026-12-0")                    # power cut in the middle of a row
        lg = ExperimentLogger(self.path, "arduino", fsync=False)
        lg.write_reading("s2", "lab", reading(5000))
        lg.close()
        df = load_measurements(self.path)
        self.assertEqual(list(df["time_ms"]), [0, 5000])    # the broken row is dropped, the new one is intact

    def test_clean_label(self):
        self.assertEqual(clean_label("  coil only!/x "), "coil only_x")
        self.assertEqual(clean_label(""), "unlabeled")


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.logger = ExperimentLogger(self.tmp / "d.csv", "arduino", fsync=False)
        self.col = DataCollector(self.logger, EventLog(self.tmp / "e.csv"), label="test",
                                 rejected_log=self.tmp / "rej.log")

    def test_inactive_collector_saves_nothing(self):
        self.col.on_reading(reading(0))
        self.assertEqual(self.col.rows_saved, 0)

    def test_gap_reset_and_duplicate_detection(self):
        self.col.start("run")
        first = self.col.session_id
        for t in (0, 1000, 2000, 6000, 7000):                # 4 s hole before 6000
            self.col.on_reading(reading(t))
        self.col.on_reading(reading(7000))                   # same row twice
        self.col.on_reading(reading(500))                    # Arduino restarted
        self.col.on_reading(reading(1500))
        s = self.col.stop()
        self.assertEqual(s["gaps"], 1)
        self.assertAlmostEqual(s["max_gap_s"], 4.0)
        self.assertEqual(s["arduino_resets"], 1)
        self.assertEqual(s["duplicates"], 1)
        self.assertEqual(s["rows_saved"], 7)
        df = load_measurements(self.tmp / "d.csv")
        self.assertEqual(df["session_id"].nunique(), 2)
        self.assertTrue(first in set(df["session_id"]))

    def test_fault_rows_counted(self):
        self.col.start()
        self.col.on_reading(reading(0))
        self.col.on_reading(reading(1000, ok2=False))
        self.assertEqual(self.col.stop()["rows_with_sensor_fault"], 1)

    def test_rejected_lines_are_logged_not_saved(self):
        self.col.start()
        self.col.on_rejected("1,2,3", "wrong_field_count")
        self.col.stop()
        self.assertIn("wrong_field_count", (self.tmp / "rej.log").read_text())
        self.assertEqual(self.col.rows_saved, 0)

    def test_two_starts_in_one_second_get_different_sessions(self):
        a = self.col.start()
        self.col.stop()
        b = self.col.start()
        self.assertNotEqual(a, b)
        self.col.stop()

    def test_events_are_logged(self):
        from hardware.protocol import parse_message
        self.col.start()
        self.col.on_message(parse_message("#EVENT,WARN_TEMP_COOLING_FORCED"))
        self.col.stop()
        text = (self.tmp / "e.csv").read_text()
        self.assertIn("COLLECTION_START", text)
        self.assertIn("WARN_TEMP_COOLING_FORCED", text)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def _write(self, source, sid):
        lg = ExperimentLogger(self.tmp / "d.csv", source, fsync=False)
        for i in range(3):
            lg.write_reading(sid, "x", reading(i * 1000, ok1=(i != 1)))
        lg.close()

    def test_only_allowed_sources_are_returned(self):
        self._write("arduino", "a1")
        # a file mixing sources must never leak virtual rows into real analysis
        with open(self.tmp / "d.csv", "a", newline="") as fh:
            fh.write("v1,x,,1.7e9,0,20.00,20.00,0,OK,OK,virtual\n")
        df = load_measurements(self.tmp / "d.csv", allowed_sources=("arduino",))
        self.assertEqual(set(df["source"]), {"arduino"})
        self.assertEqual(len(df), 3)

    def test_fault_becomes_nan_not_zero(self):
        self._write("arduino", "a1")
        df = load_measurements(self.tmp / "d.csv")
        self.assertTrue(df.loc[1, "T1_C"] != df.loc[1, "T1_C"])           # NaN
        self.assertEqual(df.loc[1, "sensor1_status"], "ERR")
        self.assertEqual(df.loc[0, "t_s"], 0.0)

    def test_missing_and_empty_files(self):
        with self.assertRaises(NoDataError):
            load_measurements(self.tmp / "nothing.csv")
        (self.tmp / "empty.csv").write_text("")
        with self.assertRaises(NoDataError):
            load_measurements(self.tmp / "empty.csv")


if __name__ == "__main__":
    unittest.main()
