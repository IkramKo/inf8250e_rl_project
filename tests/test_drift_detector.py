"""
Tests for experiments/drift_detector.py (pure python, no torch needed).
Returns are simulated with the scale of our environment: mean around -500, standard deviation 100.
"""
import unittest

from experiments.utils.drift_detector import PageHinkley, find_alarms


class TestPageHinkley(unittest.TestCase):

    def test_constant_stream_never_alarms(self):
        self.assertEqual(find_alarms([-100.0] * 100, delta=1.0, threshold=100.0, min_samples=5), [])

    def test_drop_in_the_mean_alarms_at_the_drop(self):
        values = [-100.0] * 20 + [-500.0] * 10
        self.assertEqual(find_alarms(values, delta=1.0, threshold=100.0, min_samples=5), [20])

    def test_increase_does_not_alarm(self):
        values = [-500.0] * 20 + [-100.0] * 10
        self.assertEqual(find_alarms(values, delta=1.0, threshold=100.0, min_samples=5), [])

    def test_no_alarm_before_min_samples(self):
        detector = PageHinkley(delta=1.0, threshold=10.0, min_samples=30)
        results = [detector.update(value) for value in [-100.0, -100.0, -900.0]]
        self.assertEqual(results, [False, False, False])

    def test_resets_after_alarm(self):
        detector = PageHinkley(delta=1.0, threshold=100.0, min_samples=5)
        for value in [-100.0] * 20:
            detector.update(value)
        self.assertTrue(detector.update(-500.0))
        self.assertEqual(detector.count, 0)
        self.assertEqual(detector.statistic, 0.0)


if __name__ == "__main__":
    unittest.main()