"""
Runs experiments.learners.train_dqn for every (condition, seed) pair, several runs at the same time.

Run from the project root. Every option this script does not know is passed unchanged to train_dqn.
Example (pilot: no switch, trained against B-Line only):
    python -m experiments.run_campaign --conditions no_switch --seeds 0 1 2 --workers 6 \
        --attacker bline --total-steps 200000 --eval-every 5000 --eval-episodes 20 --root results/pilot --tag bline_only

Each run is a separate process limited to ONE cpu thread, otherwise parallel runs fight over the cores
(torch uses several threads per process by default).
The per-run output (csv / episodes / events / config) goes in --root as usual (see the README); the console
of each run is discarded.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def run_one(condition, seed, extra):
    cmd = [sys.executable, "-m", "experiments.learners.train_dqn",
           "--condition", condition, "--seed", str(seed), *extra]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    start = time.time()
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return condition, seed, result.returncode, time.time() - start, result.stderr[-1500:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=["const"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6, help="runs at the same time (cpu cores - 2 is a good start)")
    args, extra = parser.parse_known_args()

    jobs = [(c, s) for s in args.seeds for c in args.conditions]
    print(f"{len(jobs)} runs, {args.workers} at a time. Extra args for train_dqn: {extra}")
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, c, s, extra) for c, s in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            condition, seed, code, seconds, stderr = future.result()
            status = "ok" if code == 0 else f"FAILED (code {code})"
            print(f"[{done}/{len(jobs)}] {condition} seed {seed}: {status} in {seconds / 60:.1f} min")
            if code != 0:
                failures += 1
                print(stderr)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()