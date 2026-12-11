import unittest

import numpy as np
import pandas as pd

from ai.features import (FeatureSpec, TARGET, build_windows, check_no_overlap, features_from_history,
                         split_by_cuts, split_chronological, split_segments)
from tests.synthetic import make_dataset, make_session


def ramp_session(n=80, sid="20261201_100000"):
    i = np.arange(n)
    return pd.DataFrame({
        "session_id": sid, "label": "ramp", "pc_epoch_s": 1.7e9 + i, "time_ms": i * 1000,
        "T1_C": 20.0 + 0.5 * i, "T2_C": 10.0 + 0.25 * i, "cooling_state": (i // 10) % 2,
        "sensor1_status": "OK", "sensor2_status": "OK", "source": "arduino", "t_s": i.astype(float)})


class Segments(unittest.TestCase):
    def test_faults_and_lost_rows_end_a_run(self):
        df = make_session("20261201_100000", n=600, t1_fault_rows=(100, 101), drop_rows=(300,))
        segs = split_segments(df, FeatureSpec())
        self.assertEqual([len(s) for s in segs], [100, 198, 299])
        for s in segs:                                     # nothing is interpolated or filled
            self.assertFalse(s["T1_C"].isna().any() or s["T2_C"].isna().any())

    def test_t2_fault_also_breaks_the_run(self):
        df = make_session("20261201_100000", n=300, t2_fault_rows=(150,))
        self.assertEqual([len(s) for s in split_segments(df, FeatureSpec())], [150, 149])

    def test_window_count(self):
        df = make_session("20261201_100000", n=600, t1_fault_rows=(100, 101), drop_rows=(300,))
        w = build_windows(df, FeatureSpec())
        self.assertEqual(len(w), (100 - 35) + (198 - 35) + (299 - 35))

    def test_short_run_gives_no_window(self):
        df = make_session("20261201_100000", n=30)
        self.assertTrue(build_windows(df, FeatureSpec()).empty)

    def test_nothing_is_nan(self):
        df = make_dataset(2, 400, t1_fault_rows=(50, 200), t2_fault_rows=(300,))
        w = build_windows(df)
        self.assertFalse(w.isna().any().any())


class WindowValues(unittest.TestCase):
    def test_exact_values_on_a_ramp(self):
        spec = FeatureSpec()
        w = build_windows(ramp_session(), spec)
        row = w[w["t_now_ms"] == 20000].iloc[0]
        self.assertEqual(row["T1_C"], 30.0)
        self.assertEqual(row["T2_C"], 15.0)
        self.assertEqual(row["dT1_dt_C_per_s"], 0.5)
        self.assertEqual(row["dT2_dt_C_per_s"], 0.25)
        self.assertEqual(row["cooling_state"], 0.0)
        self.assertEqual(row[TARGET], 20.0 + 0.5 * 50)          # T1 thirty rows later
        self.assertEqual(row["t_start_ms"], 15000)
        self.assertEqual(row["t_target_ms"], 50000)

    def test_vectorised_windows_equal_the_live_function(self):
        spec = FeatureSpec()
        df = make_session("20261201_100000", n=200, seed=3)
        w = build_windows(df, spec)
        t1, t2, cool = df["T1_C"].to_numpy(), df["T2_C"].to_numpy(), df["cooling_state"].to_numpy()
        for i in (5, 40, 100, 160):
            f = features_from_history(t1[i - 5:i + 1], t2[i - 5:i + 1], cool[i], spec)
            row = w[w["t_now_ms"] == i * 1000].iloc[0]
            np.testing.assert_allclose(row[list(spec.feature_names)].to_numpy(float), f, rtol=0, atol=1e-12)

    def test_too_little_history_is_refused(self):
        with self.assertRaises(ValueError):
            features_from_history([1.0, 2.0], [1.0, 2.0], 0, FeatureSpec())

    def test_only_the_standard_feature_set_is_allowed(self):
        with self.assertRaises(ValueError):
            FeatureSpec(feature_names=("T1_C",))


class Splitting(unittest.TestCase):
    def setUp(self):
        self.windows = build_windows(make_dataset(4, 600))
        self.split = split_chronological(self.windows)

    def test_no_leakage_between_sets(self):
        self.assertEqual(check_no_overlap(self.split), [])

    def test_sets_are_in_time_order(self):
        def key(df):
            return list(zip(df["session_id"], df["t_now_ms"]))
        tr, va, te = key(self.split.train), key(self.split.val), key(self.split.test)
        self.assertLess(max(tr), min(va))
        self.assertLess(max(va), min(te))

    def test_overlapping_windows_were_removed(self):
        total = len(self.split.train) + len(self.split.val) + len(self.split.test)
        self.assertLess(total, len(self.windows))
        self.assertGreater(total, 0.85 * len(self.windows))

    def test_split_by_cuts_reproduces_the_split(self):
        again = split_by_cuts(self.windows, self.split.train_cut, self.split.val_cut)
        for a, b in ((again.train, self.split.train), (again.val, self.split.val), (again.test, self.split.test)):
            pd.testing.assert_frame_equal(a, b)

    def test_new_later_data_lands_in_the_test_set(self):
        more = build_windows(pd.concat([make_dataset(4, 600), make_session("20261202_090000", n=600, seed=77)],
                                       ignore_index=True))
        again = split_by_cuts(more, self.split.train_cut, self.split.val_cut)
        self.assertGreater(len(again.test), len(self.split.test))
        self.assertEqual(len(again.train), len(self.split.train))

    def test_overlap_checker_detects_a_leak(self):
        bad = split_chronological(self.windows)
        bad.val = pd.concat([bad.train.tail(3), bad.val], ignore_index=True)       # inject a leak
        self.assertTrue(check_no_overlap(bad))

    def test_tiny_input(self):
        s = split_chronological(self.windows.head(2))
        self.assertTrue(s.val.empty and s.test.empty)


if __name__ == "__main__":
    unittest.main()
