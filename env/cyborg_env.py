from enum import Enum
import random

import numpy as np
import torch

from CybORG_plus_plus.mini_CAGE.single_agent_gym_wrapper import MiniCageBlue
from CybORG_plus_plus.mini_CAGE.red_bline_agent import B_line_minimal
from CybORG_plus_plus.mini_CAGE.test_agent import Meander_minimal
import CybORG_plus_plus.mini_CAGE.single_agent_gym_wrapper as gym_wrapper

MAX_STEPS = 100
class Attacker(str, Enum):
    BLINE = "bline"
    MEANDER = "meander"

"""
Script that builds the env, swaps the attacker, evaluates runs and seeds them.
There is no textual documentation for the gym, but from what I read in the code, we have the choice between SimplifiedCAGE and MiniCageBlue.
From my understanding, SimplifiedCAGE is when you want to train both red and blue, while MiniCageBlue uses a scripted red agent in order to train a blue agent.
So according to our proposal, MiniCageBlue is what we want.
"""

def seed_everything(seed):
    """
    Seeding np.rand for the env, torch for the DNNs weights.
    :param seed (int).
    :return: None
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

def _meander_reset(self):
    """
    Meander_minimal lacks a reset function (see comment at the top of test_cyborg_env.py).
    single_agent_gym_wrapper.py reset() says that the fn is supposed to reset the agent's internal state,
    meaning that after reset, the agent should go back to its initial behavior.

    I looked at b_line's reset in red_bline_agent.py, as it is the b_line implementation that
    single_agent_gym_wrapper.py imports, and it resets actions, last known host, etc. So basically the agent's init state.

    Cyborg++'s doc says that:
        "The B-line agent moves through the network with domain knowledge of the network already",
    while
        "The meander agent, on the other hand, prioritises exploring each subnet before moving into the next.
        The meander agent follows an action hierarchy of impact, scan subnet, scan host, escalate and exploit,
        and will always select actions with higher priority first."

    B-line needs a reset because it's described in the code as an FSM: its attributes (action, last known host, etc.) change
    during an episode. Meander_minimal doesnt have that. Its __init__ only sets two constants
    (subnet_structure and num_hosts), and get_action never assigns anything to self: every decision is
    computed from the observation it is given. So there is no state to reset as it doesnt keep one during exploration.

    So the override literally needs nothing. Meander doesnt keep a state of things, it just picks the
    highest-priority action available from the observation (randomly among candidates).
    So I'm doing a pass just to avoid the AttributeError that single_agent_gym_wrapper.py reset() raises
    when it calls red_agent.reset() on an object that has no such method.
    """
    pass

# Adding a reset attribute to the og Meander_minimal (override)
Meander_minimal.reset = _meander_reset
# then fixing the import issue (see test_cyborg_env for details.)
gym_wrapper.Meander_minimal = Meander_minimal

def swap_attacker(env, attacker):
    """
    We intend to swap the attacker mid-training of the agent.
    So for x nbr of episodes, train against bline, then swap to meander.
    This replaces the red agent, and must be called only between episodes.

    :param env (gym env, possibly wrapped).
    :param attacker ("bline" or "meander").
    :return: None.
    """

    if attacker == Attacker.BLINE:
        new_agent = B_line_minimal()
    elif attacker == Attacker.MEANDER:
        new_agent = Meander_minimal()
    else:
        raise ValueError(f"Attacker must be one of {[atkr.value for atkr in Attacker]}, got {attacker!r}")

    env.unwrapped.red_agent = new_agent


# TODO: Add some wrapper functions for sb3 if Thomas says we can use sb3.


def build_env(attacker=Attacker.BLINE, max_steps=MAX_STEPS):
    """
    Build one MiniCageBlue env against the given attacker.
    :param attacker (Attacker or its string value).
    :param max_steps (int).
    :return: MiniCageBlue.
    """
    return MiniCageBlue(red_policy=attacker, remove_bugs=True, max_steps=max_steps)


def evaluate(policy, attacker, n_episodes, seed):
    """
    Run a policy in a separate env, without exploration noise (in training our models train + explore).
    This function will then allow us to evaluate the policy itself, with no noise from exploration.

    :param policy (function: observation -> int action; it must be greedy, the caller decides).
    :param attacker (Attacker or its string value).
    :param n_episodes (int).
    :param seed (int).
    :return: dict with mean_return, std_return, returns (list).
    """
    saved_numpy = np.random.get_state()
    saved_python = random.getstate()
    saved_torch = torch.get_rng_state()

    try:
        np.random.seed(seed)  # B-Line and Meander draw from the global numpy RNG
        eval_env = build_env(attacker)
        returns = []
        for episode in range(n_episodes):
            obs, _ = eval_env.reset(seed=seed + episode)
            done, episode_return = False, 0.0
            while not done:
                action = policy(obs)
                obs, reward, done, truncated, _ = eval_env.step(int(action))
                episode_return += reward
            returns.append(episode_return)
    finally:
        np.random.set_state(saved_numpy)
        random.setstate(saved_python)
        torch.set_rng_state(saved_torch)
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "returns": returns,
    }