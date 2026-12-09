import csv
import json
import os
from collections import deque
from datetime import datetime
from pathlib import Path

# this file is <project>/experiments/utils/run_logger.py, so the project root is 2 folders above `experiments`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOGS_ROOT = PROJECT_ROOT / "results" / "logs"

COLUMNS = ["step", "attacker", "eval_return_bline", "eval_return_meander",
           "train_return_moving_average",
           "explore_param",  # PPO: ent_coef, DQN: epsilon
           "boost_active"]

EPISODE_COLUMNS = ["step", "episode_return"]


class RunLogger:
    """
    One logger per run. Writes, in {root}/{learner}/{condition}/ (or {root}/{learner}/{tag}/{condition}/ if a tag is given):
      seed_{seed}_{timestamp}.csv           one row per evaluation point
      seed_{seed}_{timestamp}_episodes.csv  one row per finished training episode (step, return)
      seed_{seed}_{timestamp}_events.jsonl  switch, detector alarm and boost events
      seed_{seed}_{timestamp}_config.json   learner, condition, seed, tag, description, start time, config

    Terms used in the logs:
      evaluation  a periodic check, every `eval_every` training steps, which evaluates the current
                  policy by playing `eval_episodes` episodes in a separate env, without exploration,
                  once against each attacker (bline and meander), whichever one it is training against.
                  The mean returns are logged as eval_return_bline and eval_return_meander,
                  as one row of the csv.

      event       a one-off moment in the run, written as one line of the events file: the
                  attacker switch (with the actual step it happened), a detector alarm, the
                  start or end of an exploration boost.
    """

    # TODO: Move the following docstring to the training scripts once they are created
    """
    Conditions (how exploration is handled over a run):
        const           exploration parameter held at one fixed value for the whole run,
                        including after the attacker switch. The reference that the boost
                        conditions (known_switch, trigger, restart) are compared against.

        no_switch       control run for the noise: same as const, but the attacker never
                        changes (it trains against one attacker for the whole run). Gives the
                        noise level against which the drop at the switch is compared.

        no_switch_meander
                        same as no_switch, but trained against meander for the whole run. Optional
                        reference: how well an agent trained on meander does against meander (the
                        recovery target).

        known_switch    at the known attacker switch, the exploration parameter is raised to
                        boost_value for boost_duration steps, then returned to its base value.
                        Needs the switch time, so it is an upper bound, not deployable; we should mention this in the paper.

        trigger         same boost (boost_value, boost_duration), but started when a change
                        detector (ie: Page-Hinkley) signals a drop, without knowing when the switch happens.

        restart         the same boost is applied periodically, every fixed interval not aligned
                        with the switch (the interval is a hyperparameter).
    """

    def __init__(self, learner, condition, seed, root=None, config=None, description="",
                 moving_average_window=20, timestamp=None, tag=None):
        """
        :param learner (str): "ppo" or "dqn".
        :param condition (str): "const", "no_switch", "no_switch_meander", "known_switch", "trigger" or "restart".
        :param seed (int).
        :param root (str or None): logs folder. None = results/logs at the project root, whichever folder the script is launched from.
        :param config (dict or None): run config, saved in the config json.
        :param description (str): free text to tell configs apart (e.g. "epsilon 0.3 pilot").
        :param moving_average_window (int): number of training episodes in the moving average (for a smoother curve in the graph, like in hw2).
        :param timestamp (str or None): "YYYYmmdd_HHMMSS" in the file names by default.
        :param tag (str or None): optional extra folder between learner and condition (e.g. "pilot_test"), to keep pilot runs apart from the final ones. None for final runs.
        :return: None
        """
        if root is None:
            root = DEFAULT_LOGS_ROOT
        run_dir = os.path.join(root, learner, *([tag] if tag else []), condition)
        os.makedirs(run_dir, exist_ok=True)
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        base = os.path.join(run_dir, f"seed_{seed}_{timestamp}")
        self.csv_path = base + ".csv"
        self.episodes_path = base + "_episodes.csv"
        self.events_path = base + "_events.jsonl"
        self.config_path = base + "_config.json"
        self._csv_file = open(self.csv_path, "x", newline="")  # "x": raises FileExistsError if it exists
        self._writer = csv.writer(self._csv_file)
        self._writer.writerow(COLUMNS)
        self._csv_file.flush()
        self._episodes_file = open(self.episodes_path, "x", newline="")
        self._episodes_writer = csv.writer(self._episodes_file)
        self._episodes_writer.writerow(EPISODE_COLUMNS)
        self._episodes_file.flush()
        self._events_file = open(self.events_path, "w")
        self._train_returns = deque(maxlen=moving_average_window)

        run_info = {
            "learner": learner,
            "condition": condition,
            "seed": seed,
            "tag": tag,
            "description": description,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "config": config,
        }

        with open(self.config_path, "w") as config_file:
            json.dump(run_info, config_file, indent=2, default=str)

    def add_train_return(self, episode_return):
        """
        Adds one finished training episode to the moving average (without writing it in the episodes file).
        :param episode_return (float).
        :return: None
        """
        self._train_returns.append(episode_return)

    def log_episode(self, step, episode_return):
        """
        Call once per finished training episode: writes it in the episodes file (for offline analysis,
        e.g. replaying a change detector with other parameters) and adds it to the moving average.
        :param step (int): training steps so far.
        :param episode_return (float).
        :return: None
        """
        self._episodes_writer.writerow([step, episode_return])
        self._episodes_file.flush()
        self.add_train_return(episode_return)

    def train_return_moving_average(self):
        """
        :return: mean of the last moving_average_window training episode returns (nan if none yet).
        """
        if not self._train_returns:
            return float("nan")

        return sum(self._train_returns) / len(self._train_returns)

    def log(self, step, attacker, eval_return_bline, eval_return_meander, explore_param, boost_active):
        """
        Write one row. Call after each evaluation.
        :param step (int): training steps so far.
        :param attacker: attacker the agent is training against now (Attacker or str).
        :param eval_return_bline (float): mean return of the evaluation episodes against bline.
        :param eval_return_meander (float): mean return of the evaluation episodes against meander.
        :param explore_param (float): current exploration value (PPO: ent_coef, DQN: epsilon).
        :param boost_active (bool): whether an exploration boost is on.
        :return: None
        """
        self._writer.writerow([
            step,
            getattr(attacker, "value", attacker),
            eval_return_bline,
            eval_return_meander,
            self.train_return_moving_average(),
            explore_param,
            int(boost_active),
        ])
        self._csv_file.flush()

    def event(self, step, name, **details):
        """
        Write one event line, e.g. event(500000, "switch", actual_step=500043).
        :param step (int).
        :param name (str): "switch", "detector_alarm", "boost_start", "boost_end", ...
        :param details: extra fields, must be JSON-serializable.
        :return: None
        """
        self._events_file.write(json.dumps({"step": step, "name": name, **details}) + "\n")
        self._events_file.flush()

    def close(self):
        self._csv_file.close()
        self._episodes_file.close()
        self._events_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()