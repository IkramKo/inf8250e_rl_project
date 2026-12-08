"""
Tests for experiments/drift_detector.py (pure python, no torch needed).
Returns are simulated with the scale of our environment: mean around -500, standard deviation 100.
"""
import random
import unittest

from experiments.utils.drift_detector import PageHinkley


def make_detector():
    return PageHinkley(delta=50.0, threshold=1000.0, min_samples=30)


class TestPageHinkley(unittest.TestCase):
    def test_no_alarm_on_stationary_noise(self):
        rng = random.Random(0)
        detector = make_detector()
        alarms = [detector.update(rng.gauss(-500, 100)) for _ in range(2000)]
        self.assertFalse(any(alarms))

    def test_no_alarm_when_returns_improve(self):
        rng = random.Random(1)
        detector = make_detector()
        # learning phase: the return climbs from -2000 to -500
        alarms = [detector.update(-2000 + 1500 * i / 300 + rng.gauss(0, 100)) for i in range(300)]
        self.assertFalse(any(alarms))

    def test_alarm_soon_after_a_drop(self):
        rng = random.Random(2)
        detector = make_detector()
        for _ in range(200):
            self.assertFalse(detector.update(rng.gauss(-500, 100)))
        delay = None
        for i in range(1, 51):
            if detector.update(rng.gauss(-900, 100)):  # drop of 4 standard deviations
                delay = i
                break
        self.assertIsNotNone(delay)
        self.assertLessEqual(delay, 10)

    def test_resets_after_alarm_and_respects_min_samples(self):
        rng = random.Random(3)
        detector = make_detector()
        for _ in range(200):
            detector.update(rng.gauss(-500, 100))
        while not detector.update(rng.gauss(-900, 100)):
            pass
        self.assertEqual(detector.n, 0)
        # right after the alarm, even a terrible value cannot fire before min_samples values
        for _ in range(detector.min_samples - 1):
            self.assertFalse(detector.update(rng.gauss(-900, 100)))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            PageHinkley(delta=-1, threshold=10)
        with self.assertRaises(ValueError):
            PageHinkley(delta=1, threshold=0)


if __name__ == "__main__":
    unittest.main()
