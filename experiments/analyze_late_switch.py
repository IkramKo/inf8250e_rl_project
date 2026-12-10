"""
Analysis of the late-switch runs of one learner (dqn or ppo): tables with standard errors and 95% confidence
intervals, plus curves. Reads results/late_switch, writes tables (csv) and figures (png) in results/analysis/<learner>.

Run from the project root, for example for DQN (switch at 100k, 200k steps):
    python -m experiments.analyze_late_switch --learner dqn --switch-step 100000 --total-steps 200000 --final-start 190000 --early-window 20000
and for PPO (switch at 40k, 80k steps):
    python -m experiments.analyze_late_switch --learner ppo --switch-step 40000 --total-steps 80000 --final-start 70000 --early-window 10000

Conventions:
- Everything is computed per seed first (one number per seed and condition), then summarised over the seeds.
- SE = standard error of the mean = std between seeds / sqrt(number of seeds).
- 95% CI = percentile bootstrap of the mean over seeds (10 000 resamples, fixed random seed).
- "Paired difference vs const": for each seed, condition minus const (same seed); the SE and CI are those of
  these per-seed differences. If the CI contains 0 we cannot claim a difference.
- Returns are negative: higher (closer to 0) is better, so a positive difference is an improvement.
  For the recovery time, lower is better, so a negative difference is an improvement.
Metrics (evaluation = greedy policy, against meander and against bline):
  final level      mean evaluation return over the steps >= --final-start
  post-switch mean mean evaluation return over all the steps after the switch (area under the curve / length)
  early post-switch mean evaluation return over the --early-window steps right after the switch (where a short boost can act)
  recovery time    (meander only) steps after the switch until the 3-evaluation moving average of the evaluation return
                   against meander first reaches the mean final level of const. Never reached: counted as the whole
                   post-switch length (censored), and the number of such runs is reported.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITIONS = ["const", "known_switch", "restart", "trigger"]
ATTACKERS = ["meander", "bline"]
BOOTSTRAP_RESAMPLES = 10_000


def read_config(path):
    return json.loads(Path(path).read_text())


def load_runs(root, learner):
    """
    :return: (evaluation DataFrame, episodes DataFrame, events DataFrame) of the final runs (no tag) of `learner`;
             every table has the columns condition and seed.
    """
    evaluations, episodes, events = [], [], []
    for csv_path in sorted(Path(root).rglob("seed*.csv")):
        if csv_path.stem.endswith("_episodes"):
            continue
        config = read_config(csv_path.with_name(csv_path.stem + "_config.json"))
        if config["learner"] != learner or config.get("tag") is not None:
            continue
        tags = {"condition": config["condition"], "seed": config["seed"], "run": csv_path.stem}
        evaluations.append(pd.read_csv(csv_path).assign(**tags))
        episodes_path = csv_path.with_name(csv_path.stem + "_episodes.csv")
        if episodes_path.exists():
            episodes.append(pd.read_csv(episodes_path).assign(**tags))
        events_path = csv_path.with_name(csv_path.stem + "_events.jsonl")
        if events_path.exists():
            lines = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
            events.append(pd.DataFrame(lines).assign(**tags) if lines else pd.DataFrame())
    events = [e for e in events if len(e)]
    return (pd.concat(evaluations, ignore_index=True), pd.concat(episodes, ignore_index=True),
            pd.concat(events, ignore_index=True) if events else pd.DataFrame())


def summarise(values):
    """
    :param values (Series indexed by seed).
    :return: dict with n, mean, std, se and the 95% bootstrap CI of the mean.
    """
    x = values.dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(0)
    boot_means = rng.choice(x, size=(BOOTSTRAP_RESAMPLES, len(x)), replace=True).mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {"n": len(x), "mean": x.mean(), "std": x.std(ddof=1), "se": x.std(ddof=1) / np.sqrt(len(x)),
            "ci95_low": low, "ci95_high": high}


def per_seed_metrics(evaluations, switch_step, total_steps, final_start, early_window):
    """
    :return: DataFrame indexed by (condition, seed) with the metrics of the module docstring (except recovery time).
    """
    rows = []
    for (condition, seed), run in evaluations.groupby(["condition", "seed"]):
        row = {"condition": condition, "seed": seed}
        for attacker in ATTACKERS:
            column = f"eval_return_{attacker}"
            row[f"final level vs {attacker}"] = run.loc[run["step"] >= final_start, column].mean()
            row[f"post-switch mean vs {attacker}"] = run.loc[run["step"] > switch_step, column].mean()
            row[f"early post-switch vs {attacker}"] = run.loc[(run["step"] > switch_step)
                                                                & (run["step"] <= switch_step + early_window), column].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index(["condition", "seed"])


def recovery_times(evaluations, switch_step, total_steps, final_start):
    """
    :return: (Series indexed by (condition, seed) of recovery times in steps, target level, Series of never-reached flags).
    """
    const = evaluations[evaluations["condition"] == "const"]
    target = const[const["step"] >= final_start].groupby("seed")["eval_return_meander"].mean().mean()
    times, never = {}, {}
    for (condition, seed), run in evaluations.groupby(["condition", "seed"]):
        if condition == "no_switch":
            continue
        after = run[run["step"] > switch_step].sort_values("step")
        smoothed = after["eval_return_meander"].rolling(3).mean()
        reached = after.loc[smoothed >= target, "step"]
        never[(condition, seed)] = reached.empty
        times[(condition, seed)] = (reached.iloc[0] if not reached.empty else total_steps) - switch_step
    index = pd.MultiIndex.from_tuples(times.keys(), names=["condition", "seed"])
    return pd.Series(list(times.values()), index=index), target, pd.Series(list(never.values()), index=index)


def levels_table(metrics, conditions):
    rows = []
    for metric in metrics.columns:
        for condition in conditions:
            if condition in metrics.index.get_level_values(0) and metrics.loc[condition, metric].notna().any():
                rows.append({"metric": metric, "condition": condition, **summarise(metrics.loc[condition, metric])})
    return pd.DataFrame(rows).set_index(["metric", "condition"])


def paired_table(metrics, conditions, reference="const"):
    rows = []
    for metric in metrics.columns:
        reference_values = metrics.loc[reference, metric]
        for condition in conditions:
            if condition == reference or condition not in metrics.index.get_level_values(0):
                continue
            difference = metrics.loc[condition, metric] - reference_values  # aligned on the seed index
            summary = summarise(difference)
            rows.append({"metric": metric, "condition": condition, **summary,
                         "CI excludes 0?": "yes" if summary["ci95_low"] > 0 or summary["ci95_high"] < 0 else "no"})
    return pd.DataFrame(rows).set_index(["metric", "condition"])


def training_drop(episodes, switch_step, window_steps=2_000):
    """
    :return: Series indexed by (condition, seed): mean episode return in the window after the switch minus in the window before.
    """
    drops = {}
    for (condition, seed), run in episodes.groupby(["condition", "seed"]):
        before = run[(run["step"] > switch_step - window_steps) & (run["step"] <= switch_step)]["episode_return"].mean()
        after = run[(run["step"] > switch_step) & (run["step"] <= switch_step + window_steps)]["episode_return"].mean()
        drops[(condition, seed)] = after - before
    return pd.Series(drops).rename_axis(["condition", "seed"])


def trigger_alarm_table(events, switch_step):
    """
    :return: DataFrame indexed by seed with false positives (alarms at or before the switch), first alarm after the switch, delay.
    """
    alarms = events[(events["condition"] == "trigger") & (events["name"] == "detector_alarm")] if len(events) else events
    rows = []
    for seed in sorted(events[events["condition"] == "trigger"]["seed"].unique()) if len(events) else []:
        steps = alarms[alarms["seed"] == seed]["step"].to_numpy()
        after = steps[steps > switch_step]
        rows.append({"seed": seed, "false positives (alarms <= switch)": int((steps <= switch_step).sum()),
                     "first alarm after the switch": after.min() if len(after) else np.nan,
                     "delay (steps)": after.min() - switch_step if len(after) else np.nan})
    return pd.DataFrame(rows).set_index("seed") if rows else pd.DataFrame()


def plot_curves(evaluations, switch_step, out_dir, learner):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)
    for axis, attacker in zip(axes, ATTACKERS):
        for condition in ["no_switch"] + CONDITIONS:
            runs = evaluations[evaluations["condition"] == condition]
            if runs.empty:
                continue
            by_seed = runs.pivot(index="step", columns="seed", values=f"eval_return_{attacker}")
            mean, se = by_seed.mean(axis=1), by_seed.std(axis=1, ddof=1) / np.sqrt(by_seed.shape[1])
            axis.plot(mean.index, mean, label=condition, linewidth=1.8, linestyle="--" if condition == "no_switch" else "-")
            axis.fill_between(mean.index, mean - se, mean + se, alpha=0.15)
        axis.axvline(switch_step, color="black", linestyle=":")
        axis.set_title(f"{learner}: greedy evaluation vs {attacker} (mean +- SE over seeds)")
        axis.set_xlabel("training steps")
        axis.set_ylabel("evaluation return")
        axis.legend(fontsize=8)
    plt.tight_layout()
    figure.savefig(Path(out_dir) / f"{learner}_curves.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--learner", required=True)
    parser.add_argument("--root", default="results/late_switch")
    parser.add_argument("--switch-step", type=int, required=True)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument("--final-start", type=int, required=True, help="first step of the final-level window")
    parser.add_argument("--early-window", type=int, required=True, help="length (steps) of the early post-switch window")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out or f"results/analysis/{args.learner}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    evaluations, episodes, events = load_runs(args.root, args.learner)
    print("Runs found (condition: seeds, last step):")
    print(evaluations.groupby("condition").agg(seeds=("seed", "nunique"), last_step=("step", "max")).to_string())

    def save(table, name, title):
        table = table.round(1)
        table.to_csv(out_dir / f"{name}.csv")
        print(f"\n=== {title}\n{table.to_string()}")

    metrics = per_seed_metrics(evaluations, args.switch_step, args.total_steps, args.final_start, args.early_window)
    times, target, never = recovery_times(evaluations, args.switch_step, args.total_steps, args.final_start)
    metrics["recovery time vs meander (steps)"] = times
    print(f"\nRecovery target: mean final level of const against meander = {target:.1f}")
    print("runs that never reached it (censored):", {c: int(never[c].sum()) for c in never.index.get_level_values(0).unique()})

    # 1. effect of the switch: const vs no_switch (final level, higher = better), and the training-return drop
    final_columns = [c for c in metrics.columns if c.startswith("final level")]
    switch_effect = paired_table(metrics[final_columns], ["const"], reference="no_switch") if "no_switch" in metrics.index.get_level_values(0) else pd.DataFrame()
    save(switch_effect, "switch_effect_final_level", "Effect of the switch: const minus no_switch (final level, paired by seed)")
    drops = training_drop(episodes, args.switch_step)
    drop_rows = [{"condition": c, **summarise(drops.loc[c])} for c in ["no_switch", "const"] if c in drops.index.get_level_values(0)]
    save(pd.DataFrame(drop_rows).set_index("condition"), "training_return_drop",
         "Training-return change around the switch (20 episodes after minus 20 before)")

    # 2. levels per condition (mean, SE, CI) and 3. paired differences vs const
    save(levels_table(metrics, ["no_switch"] + CONDITIONS), "levels_per_condition", "Level per condition (mean, SE, 95% CI over seeds)")
    save(paired_table(metrics, CONDITIONS), "paired_differences_vs_const",
         "Paired difference vs const (positive = better, except recovery time where negative = faster)")

    # 4. trigger alarms
    alarms = trigger_alarm_table(events, args.switch_step)
    if len(alarms):
        save(alarms, "trigger_alarms", "Trigger runs: alarms of the real runs")
        print(f"false positives (total): {int(alarms['false positives (alarms <= switch)'].sum())}, "
              f"detected: {int(alarms['delay (steps)'].notna().sum())}/{len(alarms)}, "
              f"mean delay: {alarms['delay (steps)'].mean():.0f} steps")

    plot_curves(evaluations, args.switch_step, out_dir, args.learner)
    print(f"\nTables (csv) and figure (png) written in {out_dir}")


if __name__ == "__main__":
    main()
