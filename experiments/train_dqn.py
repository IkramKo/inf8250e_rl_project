"""
DQN defender (stable-baselines3) against a scripted attacker in MiniCAGE.

Step 1 (this file for now): condition "const" only, no attacker switch yet.
Run from the project root:
    python -m experiments.train_dqn --total-steps 5000 --eval-every 1000 --eval-episodes 3 --root /tmp/dqn_smoke

How exploration is controlled:
    SB3's DQN recomputes `model.exploration_rate` (epsilon) at every step from
    `model.exploration_schedule(progress_remaining)`. We replace that schedule by our own function,
    so that we (not SB3's default linear decay) decide what epsilon is at each step.
    For "const" it is simply a fixed value. The next conditions will plug their logic in here.
"""
import argparse

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from env.cyborg_env import Attacker, build_env, evaluate, seed_everything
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


class EvalLogCallback(BaseCallback):
    """
    Every `eval_every` training steps (and once at step 0), evaluates the greedy policy against both
    attackers and writes one row in the csv. Also feeds each finished training episode's return to the logger.
    """

    def __init__(self, run_logger, attacker, eval_every, eval_episodes, eval_seed):
        super().__init__()
        # Not named `logger`: BaseCallback already has an attribute with that name (SB3's own logger).
        self.run_logger = run_logger
        self.attacker = attacker  # attacker the agent trains against (written in the csv)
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
            explore_param=self.model.exploration_rate,
            boost_active=False,
        )
        print(f"step {self.num_timesteps:>8} | eval bline {bline['mean_return']:8.1f} "
              f"| eval meander {meander['mean_return']:8.1f} | epsilon {self.model.exploration_rate:.3f}")

    def _on_training_start(self):
        self._evaluate_and_log()

    def _on_step(self):
        # Monitor puts an "episode" entry in info when an episode ends.
        for info in self.locals["infos"]:
            if "episode" in info:
                self.run_logger.add_train_return(info["episode"]["r"])
        if self.num_timesteps % self.eval_every == 0:
            self._evaluate_and_log()
        return True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="const", choices=["const"])  # others come in later steps
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attacker", default="bline", choices=[a.value for a in Attacker])
    parser.add_argument("--total-steps", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=0.05, help="base epsilon (placeholder, set in the pilot)")
    parser.add_argument("--root", default="results/logs")
    parser.add_argument("--description", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    attacker = Attacker(args.attacker)
    seed_everything(args.seed)

    env = Monitor(build_env(attacker))
    model = DQN("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **DQN_KWARGS)

    # Our own epsilon instead of SB3's linear decay (see top of file).
    model.exploration_schedule = lambda progress_remaining: args.epsilon
    model.exploration_rate = args.epsilon  # SB3 only refreshes it after the first step

    config = {**vars(args), "dqn_kwargs": DQN_KWARGS}
    with RunLogger("dqn", args.condition, args.seed, root=args.root, config=config,
                   description=args.description) as run_logger:
        callback = EvalLogCallback(run_logger, attacker, args.eval_every, args.eval_episodes,
                                   eval_seed=10_000 + args.seed)
        model.learn(total_timesteps=args.total_steps, callback=callback)


if __name__ == "__main__":
    main()
