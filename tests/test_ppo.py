"""Test how PPO calculates advantages at the end of an episode."""

import unittest

import numpy as np

from agents.ppo import _generalized_advantages


class PPOAdvantageTests(unittest.TestCase):
    def test_time_limit_bootstraps_without_leaking_into_next_episode(self):
        advantages = _generalized_advantages(
            rewards=np.array([1.0, 1.0, -10.0, 1.0]),
            values=np.array([2.0, 4.0, 3.0, 7.0]),
            next_values=np.array([4.0, 8.0, 100.0, 10.0]),
            terminated=np.array([False, False, True, False]),
            truncated=np.array([False, True, False, False]),
            gamma=0.5,
            gae_lambda=1.0,
        )
        np.testing.assert_array_equal(advantages, [1.5, 1.0, -13.0, -1.0])
