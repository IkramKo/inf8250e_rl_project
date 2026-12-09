"""
Exploration controller and evaluation/logging callback shared by the PPO and DQN training scripts, so both
run the exact same protocol.

Convention for the csv: a row at step t describes the state BEFORE any decision taken at step t
(so the row at the switch step still has the old attacker, and the row at a boost's first step has
boost_active=0).
"""
from stable_baselines3.common.callbacks import BaseCallback

from env.cyborg_env import Attacker, evaluate, swap_attacker


class ExplorationController:
    """
    Decides the exploration value: the base value, or the boost value while a boost is active.
    The value is epsilon for DQN and ent_coef for PPO.
    """

    def __init__(self, base_value, boost_value, boost_steps):
        self.base_value = base_value
        self.boost_value = boost_value
        self.boost_steps = boost_steps
        self.boost_until = None  # None = no boost active; otherwise the step at which it ends

    @property
    def active(self):
        return self.boost_until is not None

    @property
    def value(self):
        return self.boost_value if self.active else self.base_value

    def start_boost(self, step):
        self.boost_until = step + self.boost_steps  # a boost started during a boost just restarts the timer

    def maybe_end_boost(self, step):
        """Ends the boost if its time is up. Returns True if it just ended."""
        if self.active and step >= self.boost_until:
            self.boost_until = None
            return True
        return False


class EvalLogCallback(BaseCallback):
    """
    Every `eval_every` training steps (and once at step 0), evaluates the greedy policy against both
    attackers and writes one row in the csv. Also logs each finished training episode's return
    (episodes file and moving average).

    Attacker switch: once `switch_step` is reached, the attacker is replaced at the end of the current
    training episode (swap_attacker must only be called between episodes). The planned step and the actual
    step are both written in the "switch" event. If switch_step is a multiple of 100 (the episode length),
    the actual step equals the planned one.

    apply_value: optional function called with the new exploration value whenever it changes (a boost
    starts or ends). DQN does not need it (its epsilon schedule reads controller.value at every step).
    PPO needs it, because ent_coef is a plain attribute: apply_value=lambda value: setattr(model, "ent_coef", value).

    Condition "trigger": a change detector (e.g. Page-Hinkley) is fed each finished training episode's return,
    and an alarm starts a boost. The detector is not fed during a boost, nor before `detector_start_step`
    (to skip the early learning phase). Other conditions do not use a detector: it is calibrated offline
    from the logged episode returns.
    """

    def __init__(self, run_logger, env, attacker, eval_every, eval_episodes, eval_seed,
                 controller, condition, restart_every=None, switch_step=None, switch_to=None,
                 apply_value=None, detector=None, detector_start_step=0):
        super().__init__()
        # Not named `logger`: BaseCallback already has an attribute with that name (SB3's own logger).
        self.run_logger = run_logger
        self.env = env
        self.attacker = attacker  # attacker the agent trains against now (written in the csv)
        self.switch_step = switch_step
        self.switch_to = switch_to
        self.switched = False
        self.controller = controller
        self.condition = condition
        self.restart_every = restart_every
        self.eval_every = eval_every
        self.eval_episodes = eval_episodes
        self.eval_seed = eval_seed
        self.apply_value = apply_value
        self.detector = detector
        self.detector_start_step = detector_start_step
        if condition == "trigger" and detector is None:
            raise ValueError("condition trigger needs a detector")

    def _greedy_policy(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)  # deterministic=True: no exploration
        return action

    def _evaluate_and_log(self):
        bline = evaluate(self._greedy_policy, Attacker.BLINE, self.eval_episodes, self.eval_seed)
        meander = evaluate(self._greedy_policy, Attacker.MEANDER, self.eval_episodes, self.eval_seed)
        self.run_logger.log(
            step=self.num_timesteps,
            attacker=self.attacker,
            eval_return_bline=bline["mean_return"],
            eval_return_meander=meander["mean_return"],
            explore_param=self.controller.value,
            boost_active=self.controller.active,
        )
        print(f"step {self.num_timesteps:>8} | eval bline {bline['mean_return']:8.1f} "
              f"| eval meander {meander['mean_return']:8.1f} | explore {self.controller.value:.3f}")

    def _apply_exploration(self):
        if self.apply_value is not None:
            self.apply_value(self.controller.value)

    def _on_training_start(self):
        self._apply_exploration()
        self._evaluate_and_log()

    def _on_step(self):
        # Monitor puts an "episode" entry in info when an episode ends.
        for info in self.locals["infos"]:
            if "episode" in info:
                episode_return = info["episode"]["r"]
                self.run_logger.log_episode(self.num_timesteps, episode_return)
                self._feed_detector(episode_return)
        if self.num_timesteps % self.eval_every == 0:
            self._evaluate_and_log()  # done before the switch, so this row is still labelled with the old attacker
        if self.controller.maybe_end_boost(self.num_timesteps):
            self.run_logger.event(self.num_timesteps, "boost_end")
            self._apply_exploration()
        if self.condition == "restart" and self.num_timesteps % self.restart_every == 0:
            self._start_boost("restart")
        if (self.switch_step is not None and not self.switched
                and self.num_timesteps >= self.switch_step and self.locals["dones"][0]):
            self._switch_attacker()
        return True

    def _feed_detector(self, episode_return):
        """
        Trigger condition only: feeds one training episode's return to the detector, and starts a boost on an alarm.
        The detector is not fed during a boost (boosted returns are not representative) nor before detector_start_step.
        :param episode_return (float).
        :return: None
        """
        if self.condition != "trigger" or self.controller.active or self.num_timesteps < self.detector_start_step:
            return
        if self.detector.update(episode_return):
            self.run_logger.event(self.num_timesteps, "detector_alarm", episode_return=float(episode_return))
            self._start_boost("trigger")

    def _start_boost(self, reason):
        self.controller.start_boost(self.num_timesteps)
        self._apply_exploration()
        self.run_logger.event(self.num_timesteps, "boost_start", reason=reason,
                              boost_value=self.controller.boost_value, boost_steps=self.controller.boost_steps)
        print(f"step {self.num_timesteps:>8} | BOOST start ({reason})")

    def _switch_attacker(self):
        # The episode that just ended was already reset by SB3, but the red agent is only used in step(),
        # so replacing it now means the next episode starts against the new attacker.
        old = self.attacker
        swap_attacker(self.env, self.switch_to)
        self.attacker = self.switch_to
        self.switched = True
        self.run_logger.event(self.switch_step, "switch", actual_step=self.num_timesteps,
                              from_attacker=old.value, to_attacker=self.switch_to.value)
        print(f"step {self.num_timesteps:>8} | SWITCH {old.value} -> {self.switch_to.value}")
        if self.condition == "known_switch":
            self._start_boost("known_switch")