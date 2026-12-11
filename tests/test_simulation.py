import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
import aerotherm_engine as eng
import generate_simulated_data as gen


class EngineIsPreserved(unittest.TestCase):
    def test_public_api_and_inputs_are_still_there(self):
        for name in ("DEFAULTS", "COOLANTS", "BASE", "EXPERIMENTS", "heat_input", "heat_capacity", "required_flow", "simulate",
                     "time_to_limit", "risk_level", "scenario", "run_case", "sweep_required_vs_load",
                     "sweep_peak_vs_cooling", "run_experiments"):
            self.assertTrue(hasattr(eng, name), name)
        self.assertEqual(len(eng.EXPERIMENTS), 7)
        self.assertEqual(eng.DEFAULTS["t_limit"], 1000.0)

    def test_simulation_folder_is_importable_from_every_module(self):
        self.assertIn(str(config.SIM_DIR), sys.path)
        self.assertEqual(Path(eng.__file__).parent, config.SIM_DIR)


class SimulatedDataFile(unittest.TestCase):
    def test_every_row_is_marked_as_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = gen.write_csv(Path(tmp) / "sim.csv")
            with open(path, encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 7 * 61)
        self.assertEqual({r["source"] for r in rows}, {"simulation"})
        self.assertEqual(list(rows[0].keys()), gen.COLUMNS)
        e1_end = [r for r in rows if r["experiment_id"] == "E1" and r["time_s"] == "60"][0]
        self.assertAlmostEqual(float(e1_end["wall_temp_K_as_set"]), 1288.3, delta=0.5)
        self.assertEqual({r["fail_safe"] for r in rows if r["experiment_id"] == "E7"}, {"1"})

    def test_the_three_kinds_of_data_have_three_different_files(self):
        files = {config.EXPERIMENTAL_CSV, config.SIMULATED_CSV, config.VIRTUAL_CSV}
        self.assertEqual(len(files), 3)
        self.assertNotEqual(config.EXPERIMENTAL_CSV.parent, config.VIRTUAL_CSV.parent)

    def test_cli_simulate_writes_only_where_told(self):
        import aerotherm
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(config, "SIMULATED_CSV", Path(tmp) / "s.csv"):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(aerotherm.main(["simulate"]), 0)
            self.assertTrue((Path(tmp) / "s.csv").exists())


if __name__ == "__main__":
    unittest.main()
