import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import config
from ai.controller import CoolingController, CoolingPolicy
from ai.evaluate_model import evaluate
from ai.features import TARGET, build_windows
from ai.live_prediction import LivePredictor
from ai.model_io import CARD_FILE, MODEL_FILE, STATUS_FILE, load_bundle
from ai.train_model import train_from_frame
from hardware.protocol import Reading
from tests.synthetic import make_dataset, make_session


def tmpdir(case):
    d = Path(tempfile.mkdtemp())
    case.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
    return d


def readings_from(df, every_ms=None):
    out = []
    for _, r in df.iterrows():
        ok1, ok2 = r["sensor1_status"] == "OK", r["sensor2_status"] == "OK"
        t = int(r["time_ms"]) if every_ms is None else int(len(out) * every_ms)
        out.append(Reading(t, float(r["T1_C"]) if ok1 else math.nan, float(r["T2_C"]) if ok2 else math.nan,
                           int(r["cooling_state"]), ok1, ok2, 1.7e9 + t / 1000.0))
    return out


class TrainingGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir(self)

    def test_too_little_data_is_not_ready_and_no_model_is_saved(self):
        res = train_from_frame(make_dataset(2, 200), out_dir=self.tmp / "m", graphs_dir=self.tmp / "g")
        self.assertEqual(res.status, "NOT_READY")
        self.assertFalse(res.saved)
        self.assertIsNone(res.model)
        self.assertFalse((self.tmp / "m" / MODEL_FILE).exists())
        self.assertIn("not sufficient", " ".join(res.reasons))
        status = json.loads((self.tmp / "m" / STATUS_FILE).read_text())
        self.assertEqual(status["status"], "NOT_READY")

    def test_no_windows_at_all(self):
        res = train_from_frame(make_dataset(1, 30), out_dir=self.tmp / "m")
        self.assertEqual(res.status, "NOT_READY")
        self.assertIn("Not enough consecutive", res.reasons[0])

    def test_enough_data_gives_a_ready_documented_model(self):
        res = train_from_frame(make_dataset(4, 600), out_dir=self.tmp / "m", graphs_dir=self.tmp / "g",
                               data_source="arduino")
        self.assertEqual(res.status, "READY", res.reasons)
        self.assertTrue(res.saved)
        card = json.loads((self.tmp / "m" / CARD_FILE).read_text())
        self.assertEqual(card["feature_order"], ["T1_C", "T2_C", "dT1_dt_C_per_s", "dT2_dt_C_per_s", "cooling_state"])
        self.assertEqual(len(card["coefficients"]), 5)
        self.assertEqual(len(card["feature_units"]), 5)
        self.assertEqual(card["data_source"], "arduino")
        for split in ("train", "val", "test"):
            for key in ("MAE", "RMSE", "R2"):
                self.assertTrue(math.isfinite(card["metrics"][split][key]))
        self.assertGreaterEqual(card["skill_vs_persistence_test"], config.MIN_SKILL_VS_PERSISTENCE)
        self.assertIn("Input order and units", res.report)
        self.assertTrue((self.tmp / "g" / "model_test_diagnostics.png").exists())
        self.assertIn("decision_tree", card["baselines"])

    def test_virtual_data_is_recorded_in_the_card(self):
        res = train_from_frame(make_dataset(4, 600), out_dir=self.tmp / "m", data_source="virtual")
        self.assertEqual(load_bundle(self.tmp / "m").data_source, "virtual")
        self.assertIn("VIRTUAL", load_bundle(self.tmp / "m").description)
        self.assertIn("VIRTUAL TEST DATA", res.report)

    def test_flat_data_is_not_ready(self):
        df = make_dataset(4, 600)
        rng = np.random.default_rng(0)
        df["T1_C"] = 100.0 + rng.normal(0, 0.1, len(df))
        df["T2_C"] = 60.0 + rng.normal(0, 0.1, len(df))
        res = train_from_frame(df, out_dir=self.tmp / "m")
        self.assertEqual(res.status, "NOT_READY")
        self.assertIn("hardly changes", " ".join(res.reasons))

    def test_a_model_that_does_not_beat_the_naive_guess_is_not_ready(self):
        with mock.patch.object(config, "MIN_SKILL_VS_PERSISTENCE", 0.99):
            res = train_from_frame(make_dataset(4, 600), out_dir=self.tmp / "m")
        self.assertEqual(res.status, "NOT_READY")
        self.assertFalse(res.saved)
        self.assertIn("does not beat", " ".join(res.reasons))

    def test_force_gives_an_exploratory_model_that_says_so(self):
        res = train_from_frame(make_dataset(2, 200), out_dir=self.tmp / "m", force=True)
        self.assertEqual(res.status, "EXPLORATORY")
        self.assertTrue(res.saved)
        self.assertIn("EXPLORATORY", load_bundle(self.tmp / "m").description)

    def test_a_failed_retraining_never_overwrites_a_good_model(self):
        train_from_frame(make_dataset(4, 600), out_dir=self.tmp / "m")
        before = (self.tmp / "m" / MODEL_FILE).read_bytes(), (self.tmp / "m" / CARD_FILE).read_text()
        res = train_from_frame(make_dataset(1, 100), out_dir=self.tmp / "m")
        self.assertEqual(res.status, "NOT_READY")
        self.assertEqual(before, ((self.tmp / "m" / MODEL_FILE).read_bytes(), (self.tmp / "m" / CARD_FILE).read_text()))
        self.assertEqual(json.loads((self.tmp / "m" / STATUS_FILE).read_text())["status"], "NOT_READY")

    def test_cooling_never_changing_is_warned_about(self):
        res = train_from_frame(make_dataset(4, 600, cooling="off"), out_dir=self.tmp / "m")
        self.assertTrue(any("cooling_state never changes" in w for w in res.card["warnings"]))


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir(self)
        self.df = make_dataset(4, 600)
        train_from_frame(self.df, out_dir=self.tmp / "m")
        self.bundle = load_bundle(self.tmp / "m")

    def test_reproduces_the_test_metrics_from_training(self):
        r = evaluate(self.df, self.bundle, graphs_dir=self.tmp / "g")
        self.assertTrue(r["ok"])
        card_test = self.bundle.card["metrics"]["test"]
        self.assertAlmostEqual(r["model"]["MAE"], card_test["MAE"], places=6)
        self.assertEqual(r["n_test_windows"], card_test["n"])
        self.assertTrue(Path(r["figure"]).exists())

    def test_new_runs_recorded_later_count_as_unseen_data(self):
        newer = pd.concat([self.df, make_session("20261202_090000", n=600, seed=99)], ignore_index=True)
        r = evaluate(newer, self.bundle)
        self.assertGreater(r["n_test_windows"], self.bundle.card["metrics"]["test"]["n"])
        self.assertIn("20261202_090000", r["sessions"])


class LivePredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.df = make_dataset(4, 600)
        train_from_frame(cls.df, out_dir=cls.tmp / "m")
        cls.bundle = load_bundle(cls.tmp / "m")

    @classmethod
    def tearDownClass(cls):
        __import__("shutil").rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.session = make_session("20261203_090000", n=300, seed=123)

    def test_live_predictions_equal_the_batch_windows(self):
        lp = LivePredictor(self.bundle)
        live = {}
        for r in readings_from(self.session):
            p = lp.update(r)
            if p is not None:
                live[p.time_ms] = p.predicted_t1_c
        w = build_windows(self.session, self.bundle.spec)
        self.assertEqual(len(live), len(w) + self.bundle.spec.horizon_samples)        # live also predicts the last 30 rows
        names = list(self.bundle.spec.feature_names)
        batch = self.bundle.model.predict(w[names].to_numpy())
        for t, y in zip(w["t_now_ms"], batch):
            self.assertAlmostEqual(live[int(t)], float(y), places=9)

    def test_predictions_are_compared_with_what_really_happened(self):
        lp = LivePredictor(self.bundle)
        for r in readings_from(self.session):
            lp.update(r)
        t1 = self.session["T1_C"].to_numpy()
        self.assertEqual(lp.n_resolved, 300 - 5 - 30)
        for res in list(lp.recent_resolved)[:50]:
            row = res.made.time_ms // 1000
            self.assertEqual(res.actual_t1_c, t1[row + 30])
            self.assertAlmostEqual(res.abs_error_c, abs(res.made.predicted_t1_c - t1[row + 30]))
        self.assertIsNotNone(lp.rolling_mae)

    def test_a_sensor_fault_ends_the_run_and_history_restarts(self):
        s = make_session("20261203_090000", n=300, seed=5, t1_fault_rows=(100,))
        lp = LivePredictor(self.bundle)
        statuses = []
        for r in readings_from(s):
            lp.update(r)
            statuses.append(lp.status)
        self.assertEqual(statuses[100], "SENSOR_FAULT")
        self.assertEqual(statuses[101:106], ["WARMING_UP"] * 5)
        self.assertEqual(statuses[106], "OK")
        self.assertEqual(lp.n_unresolved, 30)

    def test_a_lost_row_restarts_the_run(self):
        s = make_session("20261203_090000", n=200, seed=6, drop_rows=(80,))
        lp = LivePredictor(self.bundle)
        statuses = [(lp.update(r), lp.status)[1] for r in readings_from(s)]
        self.assertEqual(statuses[79], "OK")
        self.assertEqual(statuses[80], "WARMING_UP")

    def test_wrong_sample_period_is_reported_not_hidden(self):
        lp = LivePredictor(self.bundle)
        for r in readings_from(self.session.head(40), every_ms=2000):
            self.assertIsNone(lp.update(r))
        self.assertEqual(lp.status, "TIMING_MISMATCH")

    def test_without_a_model(self):
        lp = LivePredictor(None)
        self.assertIsNone(lp.update(readings_from(self.session.head(1))[0]))
        self.assertEqual(lp.status, "NO_MODEL")

    def test_predictions_are_logged_with_timestamps(self):
        log = self.tmp / "pred.csv"
        lp = LivePredictor(self.bundle, log_path=log, source="arduino", session_id_fn=lambda: "S1")
        for r in readings_from(self.session):
            lp.update(r)
        df = pd.read_csv(log)
        self.assertEqual(list(df.columns), list(LivePredictor.LOG_COLUMNS))
        self.assertEqual(len(df), 265)
        self.assertTrue((df["outcome"] == "resolved").all())
        self.assertTrue(df["actual_T1_C"].notna().all())
        self.assertTrue(df["pc_time_iso_made"].notna().all())
        self.assertEqual(set(df["session_id"]), {"S1"})
        log.unlink()


class FakeLink:
    def __init__(self, connected=True):
        self.connected, self.sent, self.heartbeat = connected, [], "unset"

    def send(self, cmd):
        self.sent.append(cmd)
        return True

    def set_heartbeat(self, s):
        self.heartbeat = s


class Pred:
    def __init__(self, v):
        self.predicted_t1_c = v


class Rd:
    all_ok = True


class PolicyTests(unittest.TestCase):
    def test_hysteresis_and_minimum_dwell(self):
        p = CoolingPolicy(150, 120, min_dwell_s=10)
        self.assertIs(p.decide(100, 0), False)            # first decision is immediate
        self.assertIsNone(p.decide(135, 1))               # inside the band: hold
        self.assertIsNone(p.decide(160, 5))               # wants ON but the dwell time has not passed
        self.assertIs(p.decide(160, 11), True)
        self.assertIsNone(p.decide(160, 12))              # already requested
        self.assertIsNone(p.decide(110, 15))
        self.assertIs(p.decide(110, 22), False)

    def test_bad_thresholds(self):
        with self.assertRaises(ValueError):
            CoolingPolicy(100, 100)


class ControllerTests(unittest.TestCase):
    def make(self, **kw):
        link = FakeLink()
        c = CoolingController(link, CoolingPolicy(150, 120, 10), **kw)
        return link, c

    def enable(self, c, **over):
        args = dict(supervisor_confirmed=True, model_ready=True, model_is_virtual=False, link_is_virtual=False)
        args.update(over)
        c.enable(**args)

    def test_off_by_default_and_silent(self):
        link, c = self.make()
        self.assertFalse(c.enabled)
        self.assertIsNone(c.step(Rd(), Pred(500), True, now_s=1))
        self.assertEqual(link.sent, [])

    def test_enable_needs_every_condition(self):
        for over, exc in (({"supervisor_confirmed": False}, PermissionError), ({"model_ready": False}, PermissionError),
                          ({"model_is_virtual": True}, PermissionError)):
            link, c = self.make()
            with self.assertRaises(exc):
                self.enable(c, **over)
            self.assertEqual(link.sent, [])
            self.assertFalse(c.enabled)
        link, c = self.make()
        link.connected = False
        with self.assertRaises(ConnectionError):
            self.enable(c)

    def test_a_virtual_model_may_drive_the_virtual_link(self):
        link, c = self.make()
        self.enable(c, model_is_virtual=True, link_is_virtual=True)
        self.assertTrue(c.enabled)

    def test_enabling_switches_to_python_mode_with_heartbeat(self):
        link, c = self.make()
        self.enable(c)
        self.assertEqual(link.sent, ["MODE,PYTHON"])
        self.assertEqual(link.heartbeat, config.HEARTBEAT_S)
        self.assertEqual(c.state, "ARMED")

    def test_requests_follow_the_forecast(self):
        link, c = self.make()
        self.enable(c)
        c.step(Rd(), Pred(100), True, now_s=1)
        c.step(Rd(), Pred(100), True, now_s=2)
        c.step(Rd(), Pred(200), True, now_s=3)             # dwell not over
        c.step(Rd(), Pred(200), True, now_s=12)
        self.assertEqual(link.sent, ["MODE,PYTHON", "COOLING,0", "COOLING,1"])

    def test_falls_back_to_the_local_thermostat_and_comes_back(self):
        link, c = self.make(fallback_after_s=10)
        self.enable(c)
        c._last_ok_mono = 0.0
        self.assertIsNone(c.step(Rd(), None, True, now_s=5))
        self.assertIn("thermostat", c.step(Rd(), None, True, now_s=11))
        self.assertEqual(c.state, "FALLBACK")
        self.assertEqual(link.sent[-1], "MODE,LOCAL")
        for i in range(4):
            self.assertIsNone(c.step(Rd(), Pred(100), True, now_s=20 + i))
        self.assertIn("resumed", c.step(Rd(), Pred(100), True, now_s=25))
        self.assertEqual((c.state, link.sent[-1]), ("ARMED", "MODE,PYTHON"))

    def test_disable_hands_the_arduino_back(self):
        link, c = self.make()
        self.enable(c)
        c.disable()
        self.assertEqual(link.sent[-1], "MODE,MONITOR")
        self.assertIsNone(link.heartbeat)
        self.assertFalse(c.enabled)


if __name__ == "__main__":
    unittest.main()
