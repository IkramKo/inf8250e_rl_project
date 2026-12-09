# Setup env
Clone with `git clone --recurse-submodules git@github.com:IkramKo/inf8250e_rl_project.git` in order to also clone the cyborg submodule.

If you dont use ssh run `git clone --recurse-submodules https://github.com/IkramKo/inf8250e_rl_project.git`.

# Running an experiment and where the output goes

Run everything from the project root. Each run writes four files, named with the seed and the start time
(`YYYYmmdd_HHMMSS`).

**The commands below are examples. Most of the args used in them are good, except seeds; in real final runs for the report we would use 10 seeds (0 to 9). Keep in mind when copy/pasting the commands.**

### 1. A final run (used in the report)

No `--root`, no `--tag`: the logs go to `results/logs/` at the project root.

    python -m experiments.learners.train_ppo --condition known_switch --seed 0 \
        --switch-step 100000 --total-steps 200000 --eval-every 5000 --eval-episodes 20

Files produced:

    results/logs/
    └── ppo/
        └── known_switch/
            ├── seed_0_20261209_101500.csv            one row per evaluation
            ├── seed_0_20261209_101500_episodes.csv   one row per finished training episode
            ├── seed_0_20261209_101500_events.jsonl   switch, detector alarms and boost events, one JSON per line
            └── seed_0_20261209_101500_config.json    every argument + learner hyperparameters

The `trigger` condition (the boost starts when the change detector fires) also needs the detector parameters
(chosen by the offline calibration):

    python -m experiments.learners.train_ppo --condition trigger --seed 0 \
        --switch-step 100000 --total-steps 200000 --eval-every 5000 --eval-episodes 20 \
        --detector-delta <delta> --detector-threshold <threshold>

### 2. The no_switch control runs (noise), several seeds and learners at once

    python -m experiments.noise_baseline --learners ppo dqn --seeds 0 1 2 --workers 6 \
        --total-steps 200000 --eval-every 5000 --eval-episodes 20

Files produced (one set of four files per learner and seed):

    results/logs/
    ├── ppo/
    │   └── no_switch/
    │       ├── seed_0_20261209_101500.csv   (+ _episodes.csv, _events.jsonl, _config.json)
    │       ├── seed_1_20261209_101500.csv   (+ _episodes.csv, _events.jsonl, _config.json)
    │       └── seed_2_20261209_101500.csv   (+ _episodes.csv, _events.jsonl, _config.json)
    └── dqn/
        └── no_switch/
            └── seed_0_..., seed_1_..., seed_2_...   (same pattern)

With `--attacker meander`, the condition (and the folder) is `no_switch_meander`.

### 3. A pilot (tuning or diagnostics, NOT a final run)

Pilots never go in `results/logs/`, because the analysis notebook reads that folder as the final results.
Use `--root results/pilot` and give the pilot a name with `--tag`:

    python -m experiments.learners.train_ppo --condition no_switch --total-steps 20000 \
        --eval-every 1000 --eval-episodes 3 --root results/pilot --tag pilot_test \
        --description "PPO greedy policy plateau"

Files produced (the tag adds one folder level between the learner and the condition):

    results/pilot/
    └── ppo/
        └── pilot_test/
            └── no_switch/
                ├── seed_0_20261209_101500.csv
                ├── seed_0_20261209_101500_episodes.csv
                ├── seed_0_20261209_101500_events.jsonl
                └── seed_0_20261209_101500_config.json

### 4. A smoke test (does it run?)

Use a throw-away folder outside the project:

    python -m experiments.learners.train_ppo --condition no_switch --total-steps 3000 \
        --eval-every 1000 --eval-episodes 2 --root /tmp/ppo_smoke

Files go to `/tmp/ppo_smoke/ppo/no_switch/` (not kept).

### Where the path comes from

    {root}/{learner}/{condition}/                 default
    {root}/{learner}/{tag}/{condition}/           with --tag

- `--root` defaults to `results/logs` at the project root, wherever you launch from.
- `--tag` is for pilots only. `--description` is free text saved in the config file (not in the folder name).

### What the four files contain

**`.csv`**: one row per evaluation (every `--eval-every` steps, plus one at step 0):

    step,attacker,eval_return_bline,eval_return_meander,train_return_moving_average,explore_param,boost_active
    0,bline,-2282.2000000000007,-1999.666666666666,nan,0.0,0
    1000,bline,-2282.2000000000007,-1999.666666666666,-1006.2999999999998,0.0,0
    2000,bline,-1694.933333333335,-1595.7999999999986,-1338.5099999999998,0.0,0

`attacker` is the attacker the agent trains against at that step. `eval_return_*` is the mean return of the
greedy policy against each attacker. `explore_param` is `ent_coef` (PPO) or epsilon (DQN).
`boost_active` is 1 while an exploration boost is on.

**`_episodes.csv`**: the return of every finished training episode (used to calibrate the change detector
offline, by replaying it with different parameters):

    step,episode_return
    100,-1043.0
    200,-987.5

**`_events.jsonl`**: one JSON object per line. Empty for `no_switch` runs. For a `known_switch` run:

    {"step": 1500, "name": "switch", "actual_step": 1500, "from_attacker": "bline", "to_attacker": "meander"}
    {"step": 1500, "name": "boost_start", "reason": "known_switch", "boost_value": 0.05, "boost_steps": 1000}
    {"step": 2500, "name": "boost_end"}

For a `trigger` run, a `detector_alarm` event (with the episode return that fired it) comes just before
the `boost_start` whose reason is `trigger`.

**`_config.json`**: the learner, condition, seed, tag, description, start time, and the full set of arguments
and hyperparameters, so any run can be reproduced from its own folder.