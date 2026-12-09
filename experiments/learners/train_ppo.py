"""
PPO defender (stable-baselines3) against a scripted attacker in MiniCAGE.

Same conditions and protocol as train_dqn.py: "const", "no_switch" / "no_switch_meander" (control runs, the
attacker never changes), "known_switch" (boost at the known switch), "restart" (periodic boost) and "trigger"
(boost when a Page-Hinkley change detector fires on the training episode returns), with an optional attacker
switch mid-training.
Run from the project root:
    python -m experiments.learners.train_ppo --total-steps 5000 --eval-every 1000 --eval-episodes 3 --root /tmp/ppo_smoke

Where the logs go (final runs, pilots, smoke tests): see the README.

How exploration is controlled:
    The exploration parameter of PPO is the entropy coefficient `ent_coef`: the weight of the entropy bonus in
    the loss. A larger value pushes the policy toward more random actions. A "boost" temporarily raises it to
    `boost_ent_coef` for `boost_steps` training steps, then goes back to the base value.
    Unlike DQN's epsilon (used at every step), PPO only reads `ent_coef` when it updates, once per rollout of
    `n_steps` steps. So the boost only acts through the updates that happen while it is active, and its effect
    on behavior is gradual. For that reason `boost_steps` must be a multiple of `n_steps`: then exactly
    boost_steps / n_steps updates see the boost.

The evaluation, logging, attacker switch, change detector and boost logic are shared with DQN, in
experiments/utils/training_protocol.py (including the csv convention).
"""
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from env.cyborg_env import Attacker, build_env, seed_everything
from experiments.utils.drift_detector import PageHinkley
from experiments.utils.run_logger import RunLogger
from experiments.utils.training_protocol import EvalLogCallback, ExplorationController

# Placeholder hyperparameters, to be tuned during the pilot.
# n_steps is a multiple of the episode length (100); batch_size divides n_steps.
PPO_KWARGS = dict(
    learning_rate=3e-4,
    n_steps=1_000,
    batch_size=100,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    policy_kwargs=dict(net_arch=[64, 64]),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="const",
                        choices=["const", "no_switch", "no_switch_meander", "known_switch", "restart", "trigger"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attacker", default="bline", choices=[a.value for a in Attacker])
    parser.add_argument("--switch-to", default="meander", choices=[a.value for a in Attacker])
    parser.add_argument("--switch-step", type=int, default=None,
                        help="training step of the attacker switch (multiple of 100 recommended); none if omitted")
    parser.add_argument("--total-steps", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--eval-seed", type=int, default=12345, help="shared by ALL runs (PPO and DQN)")
    parser.add_argument("--ent-coef", type=float, default=0.0, help="base ent_coef (placeholder, set in the pilot)")
    parser.add_argument("--boost-ent-coef", type=float, default=0.05, help="ent_coef during a boost (placeholder)")
    parser.add_argument("--boost-steps", type=int, default=2_000,
                        help="boost duration in steps, must be a multiple of n_steps (placeholder)")
    parser.add_argument("--restart-every", type=int, default=None,
                        help="restart condition only: a boost every N steps (avoid multiples/coincidences with the switch)")
    parser.add_argument("--detector-delta", type=float, default=None,
                        help="trigger condition only: Page-Hinkley tolerance (from the offline calibration)")
    parser.add_argument("--detector-threshold", type=float, default=None,
                        help="trigger condition only: Page-Hinkley alarm threshold (from the offline calibration)")
    parser.add_argument("--detector-start-step", type=int, default=0,
                        help="trigger condition only: episodes before this training step are not fed to the detector "
                             "(skips the learning transient)")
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
    if args.condition == "restart" and args.restart_every is None:
        raise ValueError("--condition restart needs --restart-every")
    if args.condition == "restart" and args.switch_step is not None and args.switch_step % args.restart_every == 0:
        print("WARNING: the switch coincides with a periodic restart, so this run is equivalent to known_switch")
    if args.condition == "trigger" and args.switch_step is None:
        raise ValueError("--condition trigger needs --switch-step (the detector has to detect something)")
    if args.condition == "trigger" and (args.detector_delta is None or args.detector_threshold is None):
        raise ValueError("--condition trigger needs --detector-delta and --detector-threshold")
    if args.condition != "trigger" and (args.detector_delta is not None or args.detector_threshold is not None):
        raise ValueError("--detector-delta and --detector-threshold are only for --condition trigger")
    if args.boost_steps % PPO_KWARGS["n_steps"] != 0:
        raise ValueError(f"--boost-steps must be a multiple of n_steps ({PPO_KWARGS['n_steps']}): "
                         "PPO only reads ent_coef at each update")
    seed_everything(args.seed)

    env = Monitor(build_env(attacker))
    controller = ExplorationController(args.ent_coef, args.boost_ent_coef, args.boost_steps)
    detector = PageHinkley(args.detector_delta, args.detector_threshold) if args.condition == "trigger" else None
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
                ent_coef=controller.value, **PPO_KWARGS)

    config = {**vars(args), "ppo_kwargs": PPO_KWARGS}
    with RunLogger("ppo", args.condition, args.seed, root=args.root, config=config,
                   description=args.description, tag=args.tag) as run_logger:
        callback = EvalLogCallback(run_logger, env, attacker, args.eval_every, args.eval_episodes,
                                   eval_seed=args.eval_seed, controller=controller,
                                   condition=args.condition, restart_every=args.restart_every,
                                   switch_step=args.switch_step, switch_to=switch_to,
                                   apply_value=lambda value: setattr(model, "ent_coef", value),
                                   detector=detector, detector_start_step=args.detector_start_step)
        model.learn(total_timesteps=args.total_steps, callback=callback)


if __name__ == "__main__":
    main()