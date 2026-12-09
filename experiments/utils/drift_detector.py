"""
Page-Hinkley detector for a DROP in the mean of a stream (here: the training return of each episode).

Standalone: no dependency on SB3, torch, numpy, DQN or PPO. Usage (example values, not recommended ones):

    detector = PageHinkley(delta=50.0, threshold=1000.0)
    ...
    if detector.update(episode_return):   # call once per finished training episode
        start_boost()                      # a drop was detected (the detector has reset itself)

    alarms = find_alarms(episode_returns, delta, threshold)   # offline replay over a logged run

How it works (decrease version of the test):
    mean_t       = running mean of the values seen since the last reset
    cumulative_t = cumulative_{t-1} + (x_t - mean_t + delta)   # falls when x_t is below the running mean by more than delta
    statistic_t  = max(cumulative_s, s <= t) - cumulative_t
    alarm when statistic_t > threshold
- delta (tolerance): a value must be below the mean by more than `delta` to push the statistic up.
  It absorbs the normal noise. Same unit as the returns.
- threshold (lambda): how much accumulated evidence is needed to raise the alarm. Lower = faster but
  more false alarms. Same unit as the returns.
- min_samples: no alarm during the first values after a reset (the running mean is not reliable yet).
  After an alarm the detector resets itself, so it cannot fire again before `min_samples` new values.
Improvements of the return never raise an alarm (only drops do).

delta and threshold depend on the scale and noise of the returns: they have no default on purpose and
must be calibrated offline (see find_alarms and the calibration part of the analysis notebook).
"""


class PageHinkley:
    """
    Page-Hinkley detector of a DECREASE in the mean of a stream of values (see the module docstring).
    """

    def __init__(self, delta, threshold, min_samples=30):
        """
        :param delta (float): tolerated drift per value (small decreases below this are ignored).
        :param threshold (float): alarm when the statistic exceeds it (larger = fewer, later alarms).
        :param min_samples (int): no alarm before this many values since the start or the last alarm.
        :return: None
        """
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.reset()

    def reset(self):
        self.count = 0
        self.mean = 0.0
        self.cumulative = 0.0
        self.cumulative_max = 0.0

    @property
    def statistic(self):
        """
        :return: how far the cumulative sum is below its maximum (the alarm compares it to the threshold).
        """
        return self.cumulative_max - self.cumulative

    def update(self, value):
        """
        Feeds one value.
        :param value (float).
        :return: True if an alarm is signalled (the detector then resets), False otherwise.
        """
        self.count += 1
        self.mean += (value - self.mean) / self.count
        self.cumulative += value - self.mean + self.delta
        self.cumulative_max = max(self.cumulative_max, self.cumulative)
        if self.count >= self.min_samples and self.statistic > self.threshold:
            self.reset()
            return True
        return False


def find_alarms(values, delta, threshold, min_samples=30):
    """
    Replays a detector over logged values (offline calibration in the notebook, with the same class as the
    training runs use).
    :param values (iterable of float): e.g. the episode_return column of an _episodes.csv file.
    :param delta (float).
    :param threshold (float).
    :param min_samples (int).
    :return: list of the indices (positions in values) where the detector fired.
    """
    detector = PageHinkley(delta, threshold, min_samples)
    return [index for index, value in enumerate(values) if detector.update(value)]