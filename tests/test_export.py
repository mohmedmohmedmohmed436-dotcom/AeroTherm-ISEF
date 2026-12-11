import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ai.export_model import (N_CHECK_VECTORS, c_float, compare_arduino_output, compiler, consistency_check, emulate_float32,
                             export, generate_header, python_predictions, sample_histories)
from ai.model_io import load_bundle
from ai.train_model import train_from_frame
from tests.synthetic import make_dataset

HOST = Path(__file__).resolve().parent / "firmware_host"


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.df = make_dataset(4, 600)
        train_from_frame(cls.df, out_dir=cls.tmp / "real", data_source="arduino")
        train_from_frame(cls.df, out_dir=cls.tmp / "virt", data_source="virtual")
        cls.bundle = load_bundle(cls.tmp / "real")
        cls.virtual = load_bundle(cls.tmp / "virt")

    @classmethod
    def tearDownClass(cls):
        __import__("shutil").rmtree(cls.tmp, ignore_errors=True)

    def test_c_float_formatting(self):
        self.assertEqual(c_float(0.5), "0.5f")
        self.assertEqual(c_float(2), "2.0f")
        self.assertTrue(c_float(1e-5).endswith("f") and "e" in c_float(1e-5))
        with self.assertRaises(ValueError):
            c_float(float("nan"))

    def test_header_carries_the_model(self):
        h = generate_header(self.bundle)
        for text in ("#ifndef AEROTHERM_MODEL_H", "AT_N_FEATURES      5", "AT_HORIZON_S       30", "AT_RATE_SAMPLES    5",
                     "static const float AT_COEF[AT_N_FEATURES]", "aerothermPredict", "struct AeroThermHistory",
                     "0: T1_C (degC)", "4: cooling_state (0=off 1=on)"):
            self.assertIn(text, h)
        coef_line = [l for l in h.splitlines() if l.startswith("static const float AT_COEF")][0]
        self.assertEqual(len(coef_line.split("{")[1].split("}")[0].split(",")), 5)
        self.assertNotIn("WARNING", h)

    def test_unexpected_feature_order_is_refused(self):
        import copy
        from ai.model_io import ModelBundle
        card = copy.deepcopy(self.bundle.card)
        card["feature_order"] = list(reversed(card["feature_order"]))
        with self.assertRaises(ValueError):
            generate_header(ModelBundle(self.bundle.model, card, self.bundle.spec, self.bundle.directory))

    def test_float32_arithmetic_matches_scikit_learn(self):
        vectors = sample_histories(self.df, self.bundle.spec, 60)
        ref = python_predictions(self.bundle, vectors)
        emu = np.array([emulate_float32(a, b, c, self.bundle) for a, b, c in vectors])
        self.assertLess(float(np.max(np.abs(ref - emu))), 1e-3)

    @unittest.skipIf(compiler() is None, "no C++ compiler on this machine")
    def test_generated_cpp_matches_scikit_learn(self):
        c = consistency_check(self.bundle, self.df, n=60)
        self.assertTrue(c["ok"] and c["compiled_cpp"])
        self.assertLess(c["max_abs_diff_cpp_C"], 1e-3)
        self.assertLess(c["max_abs_diff_float32_C"], 1e-3)

    def test_only_a_ready_real_model_may_be_exported(self):
        with self.assertRaises(PermissionError):
            export(self.virtual, self.df, self.tmp / "x")
        import copy
        from ai.model_io import ModelBundle
        card = copy.deepcopy(self.bundle.card)
        card["status"] = "EXPLORATORY"
        with self.assertRaises(PermissionError):
            export(ModelBundle(self.bundle.model, card, self.bundle.spec, self.bundle.directory), self.df, self.tmp / "x")
        self.assertFalse((self.tmp / "x").exists())

    def test_forced_export_is_marked_not_validated(self):
        res = export(self.virtual, self.df, self.tmp / "forced", force=True)
        self.assertIn("NOT VALIDATED", res["warning"])
        self.assertIn("WARNING: NOT VALIDATED", (self.tmp / "forced" / "AeroTherm_Model.h").read_text())

    def test_export_writes_the_three_files(self):
        res = export(self.bundle, self.df, self.tmp / "out")
        for name in ("AeroTherm_Model.h", "AeroTherm_ModelCheck.ino", "expected_predictions.csv"):
            self.assertTrue((self.tmp / "out" / name).exists(), name)
        self.assertTrue(res["check"]["ok"])
        self.assertEqual(len((self.tmp / "out" / "expected_predictions.csv").read_text().splitlines()), N_CHECK_VECTORS + 1)

    def test_comparing_the_boards_output(self):
        export(self.bundle, self.df, self.tmp / "cmp")
        expected = self.tmp / "cmp" / "expected_predictions.csv"
        rows = expected.read_text().splitlines()[1:]
        text = "idx,arduino_prediction_C\n" + "\n".join(f"{r.split(',')[0]},{float(r.split(',')[1]) + 0.0003:.4f}" for r in rows)
        res = compare_arduino_output(text, expected)
        self.assertTrue(res["ok"])
        self.assertEqual(res["n"], N_CHECK_VECTORS)
        self.assertLess(res["max_abs_diff_C"], 0.001)
        self.assertFalse(compare_arduino_output("nothing useful", expected)["ok"])

    @unittest.skipIf(compiler() is None, "no C++ compiler on this machine")
    def test_the_generated_check_sketch_compiles_and_agrees(self):
        out = self.tmp / "sketch"
        export(self.bundle, self.df, out)
        harness = out / "harness.cpp"
        harness.write_text('#include "Arduino.h"\n#include <cstdio>\n'
                           "unsigned long g_millis=0; int g_pin_level[64]; int g_first_level[64]; int g_writes[64]; MockSerial Serial;\n"
                           '#include "AeroTherm_ModelCheck.ino"\n'
                           "int main(){ setup(); fwrite(Serial.out.data(),1,Serial.out.size(),stdout); return 0; }\n")
        exe = out / "check.exe"
        b = subprocess.run([compiler(), "-std=c++11", "-I", str(HOST), "-I", str(out), "-o", str(exe), str(harness)],
                           capture_output=True, text=True)
        self.assertEqual(b.returncode, 0, b.stderr)
        printed = subprocess.run([str(exe)], capture_output=True, text=True).stdout
        self.assertIn("idx,arduino_prediction_C", printed)
        res = compare_arduino_output(printed, out / "expected_predictions.csv")
        self.assertTrue(res["ok"], printed)
        self.assertEqual(res["n"], N_CHECK_VECTORS)
        self.assertLess(res["max_abs_diff_C"], 0.001)


if __name__ == "__main__":
    unittest.main()
