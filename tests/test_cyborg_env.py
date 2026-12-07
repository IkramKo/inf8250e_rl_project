import unittest

import numpy as np

from CybORG_plus_plus.mini_CAGE.single_agent_gym_wrapper import MiniCageBlue
from env.cyborg_env import Attacker, build_env, evaluate, swap_attacker, seed_everything


def run_episode(env):
    obs, _ = env.reset()
    done, total, steps = False, 0.0, 0
    while not done:
        obs, reward, done, _, _ = env.step(env.action_space.sample())
        total += reward
        steps += 1
    return total, steps


class TestEnv(unittest.TestCase):

    # check that the constructor can build meander
    """
    Ok, so minicage doesnt seem to be able to build meander (test_constructor_can_build_meander). 
    Couldnt tell why at first but after running the test_both_attackers_run_full_episode test, it seems that 
    meander does not have areset funtion in minicage??? Meander is officially supported, it's even in the minicage 
    readme example, it just seems to be missing some bits and the repo's been untouched in 1-2 years,
    so unfinished for MinicageBlue specifically is my guess.
    
    Error is raised in `CybORG_plus_plus/mini_CAGE/single_agent_gym_wrapper.py", line 69`.
    It seems the authors never finished the work for meander; the import is commented, and reset is absent from Meander_minimal.

    So, two solutions:
    1. We use simplified cage, which would require copying a bunch of files from minicageblue anyway as it has most what we need to script the red agents.
    2. Override meander reset to write our own, as it seems (so far) to be the ONLY thing that we need that is missing from minicage.
    
    I went for option 2, as its the least work imo. Feel free to overhaul the env to use simplifiedcage.
    Second problem that made the test fail was that Meander was imported in single_agent_gym_wrapper but was commented out by the authors.
    I fixed it by forcing the import.

    test_constructor_can_build_meander now works since i wrote the reset override. 
    FOr details on the reset implementation (if we can call it that) and the import fix, see cyborg_env.py file.

    """
    def test_constructor_can_build_meander(self):
        env = MiniCageBlue(red_policy=Attacker.MEANDER, remove_bugs=True, max_steps=100)
        self.assertEqual(type(env.red_agent).__name__, "Meander_minimal")

    # check that the constructor can build bline
    def test_constructor_can_build_bline(self):
        env = MiniCageBlue(red_policy=Attacker.BLINE, remove_bugs=True, max_steps=100)
        self.assertEqual(type(env.red_agent).__name__, "B_line_minimal")

    # check that both attackers run
    def test_both_attackers_run_full_episode(self):
        for attacker in Attacker:
            with self.subTest(attacker=attacker.value):
                _, steps = run_episode(build_env(attacker))
                self.assertEqual(steps, 100)

    # check that a swap across a reset (so from one ep to the other, mid "training") doesnt crash
    def test_swap_across_reset(self):
        # run bline first
        env = build_env(Attacker.BLINE)
        run_episode(env)

        # swap to meander
        swap_attacker(env, Attacker.MEANDER)

        # check the swap worked
        self.assertEqual(type(env.unwrapped.red_agent).__name__, "Meander_minimal")
        _, steps = run_episode(env)
        self.assertEqual(steps, 100)

    # check seed's return consistency
    def test_same_seed_same_return(self):
        def one_run():
            seed_everything(0)
            env = build_env(Attacker.BLINE)
            env.action_space.seed(0)
            return run_episode(env)[0]
        
        self.assertEqual(one_run(), one_run()) # same config with same seed is expected to have the same return

    # check that training RNG untouched
    def test_evaluate_runs_and_restores_rng(self):
        np.random.seed(123)
        before = np.random.get_state()[1].copy()
        result = evaluate(lambda obs: 0, Attacker.BLINE, n_episodes=2, seed=0)
        after = np.random.get_state()[1]
        self.assertEqual(len(result["returns"]), 2)
        self.assertTrue(np.array_equal(before, after))   


if __name__ == "__main__":
    unittest.main()