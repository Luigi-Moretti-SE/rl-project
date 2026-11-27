"""Unit tests for matched-course replay recording, divergence finder, and PNG/GIF export."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from agents.diagnostics import evaluate_policy
from agents.dqn import DQNAgent, DQNConfig
from agents.replay import (
    find_matched_divergences,
    format_crash_comparison_table,
    format_tick_window,
    record_episode,
    resolve_policy,
    save_side_by_side_filmstrip,
    save_side_by_side_gif,
)
from agents.base import make_random_policy
from agents.heuristic import timing_policy


class ReplayTests(unittest.TestCase):
    def test_resolve_policy_variants_and_windows_paths(self):
        label_h, pol_h = resolve_policy("heuristic")
        self.assertEqual(label_h, "timing_policy")
        self.assertIs(pol_h, timing_policy)

        label_r, pol_r = resolve_policy("random:7")
        self.assertEqual(label_r, "random_seed7")
        self.assertIn(int(pol_r(np.zeros(11, dtype=np.float32))), (0, 1, 2))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best.pt"
            DQNAgent(DQNConfig(hidden_dims=(16, 16)), seed=3).save(ckpt, step=0)
            label_d, pol_d = resolve_policy(str(ckpt))
            self.assertTrue(label_d.endswith("best"))
            self.assertIsInstance(pol_d, DQNAgent)
            self.assertEqual(pol_d.q_values(np.zeros(11, dtype=np.float32)).shape, (3,))

    def test_record_episode_matches_evaluate_policy_and_captures_q_and_frames(self):
        dqn = DQNAgent(DQNConfig(hidden_dims=(16, 16)), seed=1)
        eval_dqn = evaluate_policy(dqn, seeds=[2000], speed_multiplier=1.0)
        trace_dqn = record_episode(
            dqn, 2000, policy_label="dqn_test", speed_multiplier=1.0, capture_frames=True
        )
        ep = eval_dqn["episodes"][0]
        self.assertEqual(trace_dqn.survival_ticks, ep["survival_ticks"])
        self.assertEqual(trace_dqn.crash_type, ep["crash_type"])
        self.assertEqual(trace_dqn.prev_obstacle, ep["prev_obstacle"])
        self.assertEqual(trace_dqn.crash_tag, ep["crash_tag"])
        self.assertTrue(trace_dqn.ticks)
        self.assertIsNotNone(trace_dqn.ticks[0].q_values)
        self.assertEqual(len(trace_dqn.ticks[0].q_values), 3)
        self.assertIsNotNone(trace_dqn.ticks[0].frame)
        self.assertEqual(trace_dqn.ticks[0].frame.shape, (140, 400, 3))

        trace_heur = record_episode(timing_policy, 2000, policy_label="timing_policy")
        self.assertIsNone(trace_heur.ticks[0].q_values)
        self.assertIsNone(trace_heur.ticks[0].frame)

    def test_divergences_table_tick_window_and_visual_exports(self):
        seeds = list(range(2000, 2010))
        eval_h = evaluate_policy(timing_policy, seeds)
        eval_r = evaluate_policy(make_random_policy(0), seeds)

        table = format_crash_comparison_table(eval_h, eval_r, "timing_policy", "random_seed0")
        self.assertIn("Mean survival ticks", table)
        self.assertIn("late_jump", table)

        divs = find_matched_divergences(eval_h, eval_r, min_gap=10, top_k=2)
        self.assertTrue(divs)
        seed = divs[0].course_seed

        trace_h = record_episode(timing_policy, seed, policy_label="timing_policy", capture_frames=True)
        dqn = DQNAgent(DQNConfig(hidden_dims=(16, 16)), seed=2)
        trace_d = record_episode(dqn, seed, policy_label="dqn_seed2", capture_frames=True)

        text_window = format_tick_window(trace_h, trace_d, window=6)
        self.assertIn("Q=[", text_window)
        self.assertIn(f"Seed {seed}", text_window)

        with tempfile.TemporaryDirectory() as tmp:
            png_path = save_side_by_side_filmstrip(trace_h, trace_d, Path(tmp) / "strip.png", num_frames=4)
            gif_path = save_side_by_side_gif(trace_h, trace_d, Path(tmp) / "replay.gif", window_before=8, window_after=4)
            self.assertTrue(png_path.is_file() and png_path.stat().st_size > 0)
            self.assertTrue(gif_path.is_file() and gif_path.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
