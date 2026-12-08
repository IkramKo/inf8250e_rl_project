"""
Page-Hinkley detector for a DROP in the mean of a stream (here: the training return of each episode).

Standalone: no dependency on SB3, torch, numpy, DQN or PPO. Usage:

    detector = PageHinkley(delta=50.0, threshold=1000.0)
    ...
    if detector.update(episode_return):   # call once per finished training episode
        start_boost()                      # a drop was detected (the detector has reset itself)

How it works (decrease version of the test):
    mean_t = running mean of the values seen since the last reset
    m_t    = m_{t-1} + (mean_t - x_t - delta)      # grows when x_t is below the running mean
    PH_t   = m_t - min(m_s, s <= t)
    alarm  when PH_t > threshold
- delta (tolerance): a value must be below the mean by more than `delta` to push the statistic up.
  It absorbs the normal noise. Same unit as the returns.
- threshold (lambda): how much accumulated evidence is needed to raise the alarm. Lower = faster but
  more false alarms. Same unit as the returns.
- min_samples: no alarm during the first values after a reset (the running mean is not reliable yet).
  After an alarm the detector resets itself, so it cannot fire again before `min_samples` new values.
Improvements of the return never raise an alarm (only drops do).

delta and threshold depend on the scale and noise of the returns: they have no default on purpose and
must be tuned (see the pilot).
"""


class PageHinkley:
    def __init__(self, delta, threshold, min_samples=30):
        if delta < 0 or threshold <= 0 or min_samples < 1:
            raise ValueError("need delta >= 0, threshold > 0, min_samples >= 1")
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self._sum = 0.0
        self._min_sum = 0.0

    @property
    def statistic(self):
        """Current value of PH_t (useful for plots and tuning)."""
        return self._sum - self._min_sum

    def update(self, value):
        """Feeds one value. Returns True (and resets) if a drop of the mean is detected."""
        self.n += 1
        self.mean += (value - self.mean) / self.n
        self._sum += self.mean - value - self.delta
        self._min_sum = min(self._min_sum, self._sum)
        if self.n >= self.min_samples and self.statistic > self.threshold:
            self.reset()
            return True
        return False
