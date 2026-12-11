"""
Figure comparing the effect of the boosts for PPO and DQN, side by side.

For each learner and each boost condition: the paired difference (condition minus const, same seed, same evaluation
step) of the greedy evaluation return, averaged over the seeds, +- the standard error, as a function of the training
steps since the switch. Above 0 = better than const (no boost). Because the learners have different budgets, the x axes
are not the same: this figure compares the EFFECTS of the boosts within each learner, not absolute levels.

Run from the project root:
    python -m experiments.plot_boost_effects
Options give the switch step / total steps of each learner (defaults: ppo 40000/80000, dqn 100000/200000).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.analyze_late_switch import ATTACKERS, load_runs

BOOSTS = ["known_switch", "restart", "trigger"]
SMOOTHING_EVALS = 5  # moving average over this many evaluation points, to make the curves readable


def paired_difference_curves(evaluations, attacker, switch_step):
    """
    :return: dict condition -> DataFrame with the columns steps_since_switch, mean, se (smoothed paired difference vs const).
    """
    column = f"eval_return_{attacker}"
    by_condition = {c: runs.pivot(index="step", columns="seed", values=column)
                    for c, runs in evaluations.groupby("condition")}
    curves = {}
    for condition in BOOSTS:
        if condition not in by_condition:
            continue
        difference = (by_condition[condition] - by_condition["const"]).loc[lambda d: d.index > switch_step]
        smoothed = difference.rolling(SMOOTHING_EVALS, center=True, min_periods=1).mean()  # per seed, then across seeds
        curves[condition] = (smoothed.index - switch_step, smoothed.mean(axis=1).to_numpy(),
                             (smoothed.std(axis=1, ddof=1) / np.sqrt(smoothed.shape[1])).to_numpy())
    return curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/late_switch")
    parser.add_argument("--ppo-switch", type=int, default=40_000)
    parser.add_argument("--dqn-switch", type=int, default=100_000)
    parser.add_argument("--out", default="results/analysis/boost_effects_ppo_vs_dqn.png")
    args = parser.parse_args()

    learners = {"ppo": args.ppo_switch, "dqn": args.dqn_switch}
    figure, axes = plt.subplots(len(ATTACKERS), len(learners), figsize=(12, 7))
    for col, (learner, switch_step) in enumerate(learners.items()):
        evaluations, _, _ = load_runs(args.root, learner)
        for row, attacker in enumerate(ATTACKERS):
            axis = axes[row][col]
            for condition, (x, mean, se) in paired_difference_curves(evaluations, attacker, switch_step).items():
                axis.plot(x, mean, label=condition, linewidth=1.8)
                axis.fill_between(x, mean - se, mean + se, alpha=0.15)
            axis.axhline(0, color="black", linewidth=0.8, linestyle=":")
            axis.set_title(f"{learner.upper()}: vs {attacker}")
            axis.set_xlabel("training steps since the switch")
            axis.set_ylabel("eval return minus const (paired)")
            if row == 0 and col == 0:
                axis.legend(fontsize=8)
    figure.suptitle(f"Effect of each boost relative to const (mean +- SE over seeds, {SMOOTHING_EVALS}-point moving average). "
                    "Above 0 = better than const.", fontsize=10)
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=150)
    print(f"Figure written to {args.out}")


if __name__ == "__main__":
    main()
