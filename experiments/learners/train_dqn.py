"""
DQN defender (stable-baselines3) against a scripted attacker in MiniCAGE.

Conditions: "const", "no_switch" / "no_switch_meander" (control runs, the attacker never changes),
"known_switch" (boost at the known switch), "trigger" (boost when a change detector fires) and "restart"
(periodic boost), with an optional attacker switch mid-training.
Run from the project root:
    python -m experiments.learners.train_dqn --total-steps 5000 --eval-every 1000 --eval-episodes 3 --root /tmp/dqn_smoke

Where the logs go (final runs, pilots, smoke tests): see the README.

How exploration is controlled:
    SB3's DQN recomputes `model.exploration_rate` (epsilon) at every step from
    `model.exploration_schedule(progress_remaining)`. We replace that schedule by our own function,
    so that we (not SB3's default linear decay) decide what epsilon is at each step.
    For "const" it is a fixed value. A "boost" temporarily raises epsilon to `boost_epsilon` for `boost_steps`
    training steps, then goes back to the base value:
      - known_switch: one boost, starting when the attacker is switched (needs to know the switch).
      - trigger:      one boost each time the Page-Hinkley detector signals a drop in the training episode
                      returns (does not need to know the switch). The detector parameters are calibrated offline
                      from logged runs (--detector-delta, --detector-threshold).
      - restart:      one boost every `restart_every` steps (does not need to know the switch).

The evaluation, logging, attacker switch and boost logic are shared with PPO, in
experiments/utils/training_protocol.py (including the csv convention).
"""
import argparse

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from env.cyborg_env import Attacker, build_env, seed_everything
from experiments.utils.drift_detector import PageHinkley
from experiments.utils.run_logger import RunLogger
from experiments.utils.training_protocol import EvalLogCallback, ExplorationController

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

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="const",
                        choices=["const", "no_switch", "no_switch_meander", "known_switch", "trigger", "restart"])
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
    parser.add_argument("--detector-delta", type=float, default=None, help="trigger only: Page-Hinkley delta")
    parser.add_argument("--detector-threshold", type=float, default=None, help="trigger only: Page-Hinkley threshold")
    parser.add_argument("--detector-start-step", type=int, default=0,
                        help="trigger only: the detector ignores training episodes before this step (learning transient)")
    parser.add_argument("--root", default=None, help="logs folder (default: results/logs at the project root)")
    parser.add_argument("--tag", default=None,
                        help="extra folder level between learner and condition, e.g. pilot_test (pilots only)")
    parser.add_argument("--description", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    attacker = Attacker(args.attacker)
    switch_to = Attacker(args.switch_to)
    if args.switch_step is not None and switch_to == attacker:
        raise ValueError("--switch-to must differ from --attacker")
    if args.condition in ("no_switch", "no_switch_meander") and args.switch_step is not None:
        raise ValueError(f"--condition {args.condition} must not have --switch-step")
    if args.condition == "no_switch" and attacker != Attacker.BLINE:
        raise ValueError("--condition no_switch trains against bline (use no_switch_meander for meander)")
    if args.condition == "no_switch_meander" and attacker != Attacker.MEANDER:
        raise ValueError("--condition no_switch_meander needs --attacker meander")
    if args.condition == "known_switch" and args.switch_step is None:
        raise ValueError("--condition known_switch needs --switch-step")
    if args.condition == "trigger" and (args.switch_step is None or args.detector_delta is None
                                        or args.detector_threshold is None):
        raise ValueError("--condition trigger needs --switch-step, --detector-delta and --detector-threshold")
    if args.condition == "restart" and args.restart_every is None:
        raise ValueError("--condition restart needs --restart-every")
    if args.condition == "restart" and args.switch_step is not None and args.switch_step % args.restart_every == 0:
        print("WARNING: the switch coincides with a periodic restart, so this run is equivalent to known_switch")

    seed_everything(args.seed)

    env = Monitor(build_env(attacker))
    model = DQN("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **DQN_KWARGS)

    # Our own epsilon instead of SB3's linear decay (see top of file).
    controller = ExplorationController(args.epsilon, args.boost_epsilon, args.boost_steps)
    model.exploration_schedule = lambda progress_remaining: controller.value
    model.exploration_rate = controller.value  # SB3 only refreshes it after the first step

    detector = PageHinkley(args.detector_delta, args.detector_threshold) if args.condition == "trigger" else None

    config = {**vars(args), "dqn_kwargs": DQN_KWARGS}
    with RunLogger("dqn", args.condition, args.seed, root=args.root, config=config,
                   description=args.description, tag=args.tag) as run_logger:
        callback = EvalLogCallback(run_logger, env, attacker, args.eval_every, args.eval_episodes,
                                   eval_seed=args.eval_seed, controller=controller,
                                   condition=args.condition, restart_every=args.restart_every,
                                   switch_step=args.switch_step, switch_to=switch_to,
                                   detector=detector, detector_start_step=args.detector_start_step)
        model.learn(total_timesteps=args.total_steps, callback=callback)


if __name__ == "__main__":
    main()