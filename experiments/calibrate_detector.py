"""
Offline calibration of the Page-Hinkley detector (same procedure as part 7.6 of the PPO notebook).

Replays the detector on the logged training-episode returns of the `no_switch` and `const` runs:
  - calibration on seeds 0-3: a setting is "feasible" if it has no false positive (no_switch, and const before
    the switch) and detects the switch in every const run. It is kept only if its 4 grid neighbours are feasible
    too; among those we take the smallest mean detection delay.
  - validation on the other seeds with the chosen setting.
Run from the project root, after the no_switch and const runs are finished:

    python -m experiments.calibrate_detector --learner dqn --switch-step 100000 --start-step 60000

If no setting is robust, test a chosen candidate on the held-out seeds (the grid is still printed, the
robustness rule is skipped):
    python -m experiments.calibrate_detector ... --delta 75 --threshold 2000
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.utils.drift_detector import find_alarms


def load_episodes(logs_root, learner):
    """
    Reads the per-episode training returns (the *_episodes.csv files) of one learner's final runs (no tag).
    :param logs_root (Path): e.g. results/late_switch.
    :param learner (str): "dqn" or "ppo".
    :return: DataFrame with the columns step, episode_return, condition, seed.
    """
    frames = []
    for episodes_path in sorted(Path(logs_root).rglob("seed*_episodes.csv")):
        config_path = episodes_path.with_name(episodes_path.stem[:-len("_episodes")] + "_config.json")
        info = json.loads(config_path.read_text())
        if info["learner"] != learner or info.get("tag") is not None:
            continue
        episodes = pd.read_csv(episodes_path)
        episodes["condition"] = info["condition"]
        episodes["seed"] = info["seed"]
        frames.append(episodes)
    return pd.concat(frames, ignore_index=True)


def alarm_steps(episodes, seed, delta, threshold, start_step):
    """
    :return: (ndarray) training steps at which the detector fires on one run, reading episodes from start_step on.
    """
    run = episodes[(episodes["seed"] == seed) & (episodes["step"] >= start_step)].sort_values("step")
    indices = np.asarray(find_alarms(run["episode_return"].to_numpy(), delta, threshold), dtype=int)
    return run["step"].to_numpy()[indices]


def evaluate_setting(no_switch, const, seeds, delta, threshold, start_step, switch_step):
    """
    :return: dict with the false positives (no_switch, const before the switch) summed over the seeds,
             the number of const runs detected after the switch, and the list of detection delays.
    """
    false_no_switch, false_const, delays = 0, 0, []
    for seed in seeds:
        false_no_switch += len(alarm_steps(no_switch, seed, delta, threshold, start_step))
        alarms = alarm_steps(const, seed, delta, threshold, start_step)
        false_const += int((alarms <= switch_step).sum())
        after = alarms[alarms > switch_step]
        if len(after) > 0:
            delays.append(int(after[0] - switch_step))
    return {"false_no_switch": false_no_switch, "false_const": false_const, "delays": delays}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--learner", default="dqn")
    parser.add_argument("--root", default="results/late_switch")
    parser.add_argument("--switch-step", type=int, required=True)
    parser.add_argument("--start-step", type=int, required=True, help="episodes before this step are not fed to the detector")
    parser.add_argument("--calibration-seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--heldout-seeds", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9])
    parser.add_argument("--deltas", type=float, nargs="+", default=[0, 25, 50, 100])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[500, 1000, 2000, 4000, 8000])
    parser.add_argument("--delta", type=float, default=None, help="validate this setting instead of applying the robustness rule")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    episodes = load_episodes(args.root, args.learner)
    no_switch = episodes[episodes["condition"] == "no_switch"]
    const = episodes[episodes["condition"] == "const"]
    print(f"{args.learner}: no_switch seeds {sorted(int(x) for x in no_switch['seed'].unique())}, "
          f"const seeds {sorted(int(x) for x in const['seed'].unique())}")

    rows = []
    for delta in args.deltas:
        for threshold in args.thresholds:
            result = evaluate_setting(no_switch, const, args.calibration_seeds, delta, threshold, args.start_step, args.switch_step)
            detected = len(result["delays"])
            rows.append({
                "delta": delta, "threshold": threshold,
                "false pos no_switch (total)": result["false_no_switch"],
                "false pos const before switch (total)": result["false_const"],
                f"const detected (of {len(args.calibration_seeds)})": detected,
                "mean delay (steps)": np.mean(result["delays"]) if detected else np.nan,
                "feasible": result["false_no_switch"] == 0 and result["false_const"] == 0 and detected == len(args.calibration_seeds),
            })
    grid = pd.DataFrame(rows).set_index(["delta", "threshold"])
    print("\nCalibration grid (seeds", args.calibration_seeds, ")\n", grid.round(1).to_string())

    feasible = set(grid.index[grid["feasible"]])
    best, best_delay = None, np.inf
    for i in range(1, len(args.deltas) - 1):  # border settings are skipped: one side of their neighbourhood is untested
        for j in range(1, len(args.thresholds) - 1):
            d, t = args.deltas[i], args.thresholds[j]
            neighbours = [(args.deltas[i - 1], t), (args.deltas[i + 1], t), (d, args.thresholds[j - 1]), (d, args.thresholds[j + 1])]
            if (d, t) in feasible and all(n in feasible for n in neighbours):
                delay = grid.loc[(d, t), "mean delay (steps)"]
                if delay < best_delay:
                    best, best_delay = (d, t), delay
    if args.delta is not None and args.threshold is not None:
        best = (args.delta, args.threshold)
        print(f"\nRobustness rule skipped: validating the given setting {best} on the held-out seeds.")
    if best is None:
        print("\nNo robust setting in this grid. Look at the table: widen --deltas/--thresholds or change --start-step.")
        return

    delta, threshold = best
    print(f"\nChosen settings: delta = {delta:g}, threshold = {threshold:g}")
    validation = []
    for seed in args.heldout_seeds:
        result = evaluate_setting(no_switch, const, [seed], delta, threshold, args.start_step, args.switch_step)
        validation.append({"seed": seed, "false pos no_switch": result["false_no_switch"],
                           "false pos const before switch": result["false_const"],
                           "delay (steps)": result["delays"][0] if result["delays"] else np.nan})
    validation = pd.DataFrame(validation).set_index("seed")
    print("\nValidation on held-out seeds\n", validation.to_string())
    print(f"detected: {int(validation['delay (steps)'].notna().sum())}/{len(validation)}, "
          f"total false positives: {int(validation['false pos no_switch'].sum() + validation['false pos const before switch'].sum())}")
    print(f"\nTrigger command arguments:\n--detector-delta {delta:g} --detector-threshold {threshold:g} --detector-start-step {args.start_step}")


if __name__ == "__main__":
    main()
