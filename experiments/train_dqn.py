"""
DQN defender (stable-baselines3) against a scripted attacker in MiniCAGE.

Step 3 (this file for now): conditions "const", "known_switch" (oracle boost at the switch) and "restart"
(periodic boost), with an optional attacker switch mid-training. The "trigger" condition comes later.
Run from the project root:
    python -m experiments.train_dqn --total-steps 5000 --eval-every 1000 --eval-episodes 3 --root /tmp/dqn_smoke

How exploration is controlled:
    SB3's DQN recomputes `model.exploration_rate` (epsilon) at every step from
    `model.exploration_schedule(progress_remaining)`. We replace that schedule by our own function,
    so that we (not SB3's default linear decay) decide what epsilon is at each step.
    For "const" it is a fixed value. A "boost" temporarily raises epsilon to `boost_epsilon` for `boost_steps`
    training steps, then goes back to the base value:
      - known_switch: one boost, starting when the attacker is switched (oracle: needs to know the switch).
      - restart:      one boost every `restart_every` steps (does not need to know the switch).

    Convention for the csv: a row at step t describes the state BEFORE any decision taken at step t
    (so the row at the switch step still has the old attacker, and the row at a boost's first step has
    boost_active=0).
"""
import argparse

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from env.cyborg_env import Attacker, build_env, evaluate, seed_everything, swap_attacker
from experiments.run_logger import RunLogger

# Placeholder hyperparameters, to be tuned during the pilot.
DQN_KWARGS = dict(
    learning_rate=1e-3,
    buffer_size=50_000,
    learning_starts=1_000,
    batch_size=64,
    gamma=0.99,
    train_freq=4,
    target_update_interval=1_000,
    policy_kwargs=dict(net_arch=[64, 64]),
)


class ExplorationController:
    """Decides epsilon: the base value, or the boost value while a boost is active."""

    def __init__(self, base_epsilon, boost_epsilon, boost_steps):
        self.base_epsilon = base_epsilon
        self.boost_epsilon = boost_epsilon
        self.boost_steps = boost_steps
        self.boost_until = None  # None = no boost active; otherwise the step at which it ends

    @property
    def active(self):
        return self.boost_until is not None

    @property
    def epsilon(self):
        return self.boost_epsilon if self.active else self.base_epsilon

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
    attackers and writes one row in the csv. Also feeds each finished training episode's return to the logger.

    Attacker switch: once `switch_step` is reached, the attacker is replaced at the end of the current
    training episode (swap_attacker must only be called between episodes). The planned step and the actual
    step are both written in the "switch" event. If switch_step is a multiple of 100 (the episode length),
    the actual step equals the planned one.
    """

    def __init__(self, run_logger, env, attacker, eval_every, eval_episodes, eval_seed,
                 controller, condition, restart_every=None, switch_step=None, switch_to=None):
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

    def _greedy_policy(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)  # deterministic=True: no epsilon-random action
        return action

    def _evaluate_and_log(self):
        bline = evaluate(self._greedy_policy, Attacker.BLINE, self.eval_episodes, self.eval_seed)
        meander = evaluate(self._greedy_policy, Attacker.MEANDER, self.eval_episodes, self.eval_seed)
        self.run_logger.log(
            step=self.num_timesteps,
            attacker=self.attacker,
            eval_return_bline=bline["mean_return"],
            eval_return_meander=meander["mean_return"],
            explore_param=self.controller.epsilon,
            boost_active=self.controller.active,
        )
        print(f"step {self.num_timesteps:>8} | eval bline {bline['mean_return']:8.1f} "
              f"| eval meander {meander['mean_return']:8.1f} | epsilon {self.controller.epsilon:.3f}")

    def _on_training_start(self):
        self._evaluate_and_log()

    def _on_step(self):
        # Monitor puts an "episode" entry in info when an episode ends.
        for info in self.locals["infos"]:
            if "episode" in info:
                self.run_logger.add_train_return(info["episode"]["r"])
        if self.num_timesteps % self.eval_every == 0:
            self._evaluate_and_log()  # done before the switch, so this row is still labelled with the old attacker
        if self.controller.maybe_end_boost(self.num_timesteps):
            self.run_logger.event(self.num_timesteps, "boost_end")
        if self.condition == "restart" and self.num_timesteps % self.restart_every == 0:
            self._start_boost("restart")
        if (self.switch_step is not None and not self.switched
                and self.num_timesteps >= self.switch_step and self.locals["dones"][0]):
            self._switch_attacker()
        return True

    def _start_boost(self, reason):
        # SB3 refreshes model.exploration_rate from our schedule right after this callback, so the
        # boost applies from the very next action.
        self.controller.start_boost(self.num_timesteps)
        self.run_logger.event(self.num_timesteps, "boost_start", reason=reason,
                              boost_epsilon=self.controller.boost_epsilon, boost_steps=self.controller.boost_steps)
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="const", choices=["const", "known_switch", "restart"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attacker", default="bline", choices=[a.value for a in Attacker])
    parser.add_argument("--switch-to", default="meander", choices=[a.value for a in Attacker])
    parser.add_argument("--switch-step", type=int, default=None,
                        help="training step of the attacker switch (multiple of 100 recommended); none if omitted")
    parser.add_argument("--total-steps", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--eval-seed", type=int, default=12345, help="shared by ALL runs (PPO and DQN)")
    parser.add_argument("--epsilon", type=float, default=0.05, help="base epsilon (placeholder, set in the pilot)")
    parser.add_argument("--boost-epsilon", type=float, default=0.5, help="epsilon during a boost (placeholder)")
    parser.add_argument("--boost-steps", type=int, default=2_000, help="boost duration in steps (placeholder)")
    parser.add_argument("--restart-every", type=int, default=None,
                        help="restart condition only: a boost every N steps (avoid multiples/coincidences with the switch)")
    parser.add_argument("--root", default="results/logs")
    parser.add_argument("--description", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    attacker = Attacker(args.attacker)
    switch_to = Attacker(args.switch_to)
    if args.switch_step is not None and switch_to == attacker:
        raise ValueError("--switch-to must differ from --attacker")
    if args.condition == "known_switch" and args.switch_step is None:
        raise ValueError("--condition known_switch needs --switch-step")
    if args.condition == "restart" and args.restart_every is None:
        raise ValueError("--condition restart needs --restart-every")
    if args.condition == "restart" and args.switch_step is not None and args.switch_step % args.restart_every == 0:
        print("WARNING: the switch coincides with a periodic restart, so this run is equivalent to known_switch")
    seed_everything(args.seed)

    env = Monitor(build_env(attacker))
    model = DQN("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **DQN_KWARGS)

    # Our own epsilon instead of SB3's linear decay (see top of file).
    controller = ExplorationController(args.epsilon, args.boost_epsilon, args.boost_steps)
    model.exploration_schedule = lambda progress_remaining: controller.epsilon
    model.exploration_rate = controller.epsilon  # SB3 only refreshes it after the first step

    config = {**vars(args), "dqn_kwargs": DQN_KWARGS}
    with RunLogger("dqn", args.condition, args.seed, root=args.root, config=config,
                   description=args.description) as run_logger:
        callback = EvalLogCallback(run_logger, env, attacker, args.eval_every, args.eval_episodes,
                                   eval_seed=args.eval_seed, controller=controller,
                                   condition=args.condition, restart_every=args.restart_every,
                                   switch_step=args.switch_step, switch_to=switch_to)
        model.learn(total_timesteps=args.total_steps, callback=callback)


if __name__ == "__main__":
    main()
