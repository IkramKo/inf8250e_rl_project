"""
Runs the no_switch control (noise) runs: the agent trains against ONE attacker for the whole run, with
constant exploration and the same evaluation as the switched runs:
  - exploration: the base value of the exploration parameter (DQN: epsilon, PPO: ent_coef), never boosted.
  - evaluation: every --eval-every training steps, --eval-episodes episodes against EACH attacker (bline
    and meander), with the greedy policy (no exploration), in a separate env, using the shared
    --eval-seed (default 12345 in train_dqn.py), so the control curves can be compared step by step
    with the switched runs. The values of these options must be identical to the ones used for the
    switched runs.
For PPO and/or DQN, several runs at the same time. The logs are written by each training script
(RunLogger), the visualization is done in the notebook.

Conditions written: no_switch (trains against bline) or no_switch_meander (trains against meander,
--attacker meander), each in its own folder: {root}/{learner}/{condition}/ (with --tag:
{root}/{learner}/{tag}/{condition}/). Without --root, the logs go to results/logs at the project root.

Run from the project root. Every option this script does not know is passed unchanged to the training
scripts, so both learners get exactly the same protocol:
    python -m experiments.noise_baseline --learners ppo dqn --seeds 0 1 2 3 4 5 6 7 8 9 --workers 6 \
        --total-steps 200000 --eval-every 5000 --eval-episodes 20

Smoke test:
    python -m experiments.noise_baseline --learners ppo dqn --seeds 0 --workers 2 \
        --total-steps 2000 --eval-every 1000 --eval-episodes 2 --root /tmp/noise_smoke

Each run is a separate process limited to ONE cpu thread (otherwise parallel runs fight over the cores).
Requires every training script to accept: --condition (no_switch, no_switch_meander) --seed --attacker
--root --tag (and the options you pass through).
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum

from experiments.utils.run_logger import DEFAULT_LOGS_ROOT


class Learner(str, Enum):
    PPO = "ppo"
    DQN = "dqn"


def run_control_run(learner, seed, condition, attacker, extra):
    """
    Runs one control run in its own process.
    :param learner (Learner).
    :param seed (int).
    :param condition (str): "no_switch" or "no_switch_meander".
    :param attacker (str): "bline" or "meander".
    :param extra (list): options passed unchanged to the training script.
    :return: (learner, seed, return code, seconds, end of stderr)
    """
    cmd = [sys.executable, "-m", f"experiments.learners.train_{learner.value}",
           "--condition", condition, "--seed", str(seed), "--attacker", attacker, *extra]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    start = time.time()
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return learner, seed, result.returncode, time.time() - start, result.stderr[-1500:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--learners", nargs="+", default=[learner.value for learner in Learner],
                        choices=[learner.value for learner in Learner])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6, help="runs at the same time (cpu cores - 2 is a good start)")
    parser.add_argument("--attacker", default="bline", choices=["bline", "meander"],
                        help="the attacker the agent trains against for the whole run")
    parser.add_argument("--root", default=None, help="logs folder (default: results/logs at the project root)")
    parser.add_argument("--tag", default=None,
                        help="extra folder level between learner and condition, e.g. pilot_test (pilots only)")
    args, extra = parser.parse_known_args()

    if "--switch-step" in extra:
        parser.error("no_switch runs must not have --switch-step")
    learners = [Learner(name) for name in args.learners]
    condition = "no_switch" if args.attacker == "bline" else f"no_switch_{args.attacker}"
    if args.root is not None:
        extra = ["--root", args.root, *extra]
    if args.tag is not None:
        extra = ["--tag", args.tag, *extra]

    jobs = [(learner, seed) for seed in args.seeds for learner in learners]
    print(f"{len(jobs)} runs of {condition}, {args.workers} at a time. Extra args for the training scripts: {extra}")
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_control_run, learner, seed, condition, attacker=args.attacker, extra=extra)
                   for learner, seed in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            learner, seed, code, seconds, stderr = future.result()
            status = "ok" if code == 0 else f"FAILED (code {code})"
            print(f"[{done}/{len(jobs)}] {learner.value} {condition} seed {seed}: {status} in {seconds / 60:.1f} min")
            if code != 0:
                failures += 1
                print(stderr)
    logs_root = args.root if args.root is not None else DEFAULT_LOGS_ROOT
    for learner in learners:
        print("Logs in", os.path.join(str(logs_root), learner.value, *([args.tag] if args.tag else []), condition))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()