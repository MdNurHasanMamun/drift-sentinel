import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from make_example_data import make  # noqa: E402

from drift_sentinel import build_profile, check_drift, check_performance, decide, ks_statistic, psi  # noqa: E402
from drift_sentinel.drill import detect_degradation, detect_drift  # noqa: E402

FEATURES = ["vibration_rms", "temperature_c", "load_pct"]


class StatsTests(unittest.TestCase):
    def test_psi_zero_for_identical(self):
        self.assertAlmostEqual(psi([0.25] * 4, [0.25] * 4), 0.0)

    def test_psi_grows_with_shift(self):
        self.assertGreater(psi([0.25] * 4, [0.7, 0.1, 0.1, 0.1]), 0.25)

    def test_ks(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
        self.assertLess(ks_statistic(a, b), 0.1)
        self.assertGreater(ks_statistic(a, b + 1.0), 0.3)


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.base = make(600, 1, 3.0, False)
        self.prof = build_profile(self.base, FEATURES, "predicted_wear", "actual_wear", "mae", model_id="press-wear")

    def test_same_conditions_continue(self):
        cur = make(200, 3, 3.0, False)
        res = check_drift(self.prof, cur) + [check_performance(self.prof, cur)]
        self.assertEqual(decide(res), "continue", [r.detail for r in res if r.status != "pass"])

    def test_rebuild_detected_and_rolled_back(self):
        cur = make(200, 2, 2.1, True)
        drift = {r.subject: r.status for r in check_drift(self.prof, cur)}
        self.assertEqual(drift["vibration_rms"], "fail")
        self.assertEqual(drift["temperature_c"], "pass")
        perf = check_performance(self.prof, cur)
        self.assertEqual(perf.status, "fail")
        self.assertEqual(decide(list(check_drift(self.prof, cur)) + [perf]), "suspend_and_roll_back")

    def test_missing_column_fails(self):
        cur = make(200, 3, 3.0, False).drop(columns=["load_pct"])
        self.assertIn("fail", [r.status for r in check_drift(self.prof, cur) if r.subject == "load_pct"])

    def test_drill_adapters(self):
        state1, state2 = {}, {}
        self.assertFalse(detect_drift(make(150, 4, 3.0, False), self.base, state1, features=FEATURES))
        self.assertTrue(detect_drift(make(150, 5, 2.1, True), self.base, state1, features=FEATURES))
        self.assertTrue(detect_degradation(make(150, 6, 2.1, True), self.base, state2))


if __name__ == "__main__":
    unittest.main()
