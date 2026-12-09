import csv
import json
import os
import tempfile
import unittest

from experiments.utils.run_logger import COLUMNS, EPISODE_COLUMNS, PROJECT_ROOT, RunLogger

TIMESTAMP = "20261207_000000"


class TestRunLogger(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = self.temp_dir.name

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_logger(self, tag=None):
        return RunLogger("ppo", "no_switch", 3, root=self.root, config={"lr": 0.1},
                         description="a test", timestamp=TIMESTAMP, tag=tag)

    def run_folder(self, tag=None):
        parts = [self.root, "ppo"] + ([tag] if tag else []) + ["no_switch"]
        return os.path.join(*parts)

    def read_csv(self, path):
        with open(path) as csv_file:
            return list(csv.reader(csv_file))

    def test_header_is_written_immediately(self):
        logger = self.make_logger()
        logger.close()
        rows = self.read_csv(os.path.join(self.run_folder(), f"seed_3_{TIMESTAMP}.csv"))
        self.assertEqual(rows, [COLUMNS])

    def test_evaluation_row(self):
        with self.make_logger() as logger:
            logger.add_train_return(10.0)
            logger.add_train_return(20.0)
            logger.log(1000, "bline", -5.0, -7.0, 0.01, False)
        rows = self.read_csv(os.path.join(self.run_folder(), f"seed_3_{TIMESTAMP}.csv"))
        self.assertEqual(rows[1], ["1000", "bline", "-5.0", "-7.0", "15.0", "0.01", "0"])

    def test_log_episode_writes_file_and_moving_average(self):
        with self.make_logger() as logger:
            logger.log_episode(100, -50.0)
            logger.log_episode(200, -30.0)
            self.assertEqual(logger.train_return_moving_average(), -40.0)
        rows = self.read_csv(os.path.join(self.run_folder(), f"seed_3_{TIMESTAMP}_episodes.csv"))
        self.assertEqual(rows, [EPISODE_COLUMNS, ["100", "-50.0"], ["200", "-30.0"]])

    def test_moving_average_is_nan_without_episodes(self):
        with self.make_logger() as logger:
            value = logger.train_return_moving_average()
        self.assertNotEqual(value, value)  # nan is the only value different from itself

    def test_events_file(self):
        with self.make_logger() as logger:
            logger.event(1500, "switch", actual_step=1500)
            logger.event(1500, "boost_start", reason="known_switch")
        with open(os.path.join(self.run_folder(), f"seed_3_{TIMESTAMP}_events.jsonl")) as events_file:
            events = [json.loads(line) for line in events_file]
        self.assertEqual(events[0], {"step": 1500, "name": "switch", "actual_step": 1500})
        self.assertEqual(events[1]["name"], "boost_start")

    def test_config_file(self):
        self.make_logger().close()
        with open(os.path.join(self.run_folder(), f"seed_3_{TIMESTAMP}_config.json")) as config_file:
            run_info = json.load(config_file)
        self.assertEqual(run_info["learner"], "ppo")
        self.assertEqual(run_info["condition"], "no_switch")
        self.assertEqual(run_info["seed"], 3)
        self.assertEqual(run_info["description"], "a test")
        self.assertEqual(run_info["config"], {"lr": 0.1})
        self.assertIsNone(run_info["tag"])

    def test_tag_adds_a_folder_level(self):
        self.make_logger(tag="pilot_test").close()
        self.assertTrue(os.path.isfile(os.path.join(self.run_folder("pilot_test"), f"seed_3_{TIMESTAMP}.csv")))
        self.assertFalse(os.path.exists(self.run_folder()))

    def test_same_run_twice_raises(self):
        self.make_logger().close()
        with self.assertRaises(FileExistsError):
            self.make_logger()

    def test_project_root_is_the_repo(self):
        self.assertTrue((PROJECT_ROOT / "experiments").is_dir())


if __name__ == "__main__":
    unittest.main()