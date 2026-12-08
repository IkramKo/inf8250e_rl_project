import csv
import json
import os
import tempfile
import unittest

from experiments.utils.run_logger import RunLogger, COLUMNS

TIMESTAMP = "20261207_000000"


class TestRunLogger(unittest.TestCase):

    def test_writes_header_rows_events_and_config(self):
        with tempfile.TemporaryDirectory() as root:
            with RunLogger("ppo", "const", 0, root=root, config={"lr": 0.002},
                           description="first test", timestamp=TIMESTAMP) as logger:
                logger.add_train_return(10.0)
                logger.add_train_return(20.0)
                logger.log(1000, "bline", -5.0, -7.0, 0.01, False)
                logger.event(1000, "switch", actual_step=1043)
            base = os.path.join(root, "ppo", "const", f"seed0_{TIMESTAMP}")
            with open(base + ".csv") as csv_file:
                rows = list(csv.reader(csv_file))
            self.assertEqual(rows[0], COLUMNS)
            self.assertEqual(rows[1], ["1000", "bline", "-5.0", "-7.0", "15.0", "0.01", "0"])
            with open(base + "_events.jsonl") as events_file:
                event = json.loads(events_file.readline())
            self.assertEqual(event, {"step": 1000, "name": "switch", "actual_step": 1043})
            with open(base + "_config.json") as config_file:
                run_info = json.load(config_file)
            self.assertEqual(run_info["description"], "first test")
            self.assertEqual(run_info["config"], {"lr": 0.002})
            self.assertIn("started_at", run_info)

    def test_refuses_to_overwrite_same_run(self):
        with tempfile.TemporaryDirectory() as root:
            RunLogger("dqn", "known_switch", 1, root=root, timestamp=TIMESTAMP).close()
            with self.assertRaises(FileExistsError):
                RunLogger("dqn", "known_switch", 1, root=root, timestamp=TIMESTAMP)


if __name__ == "__main__":
    unittest.main()