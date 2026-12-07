"""Tests for the shared evaluation harness and its log schema."""

import json
from pathlib import Path
import tempfile
import unittest

from agents.base import make_random_policy
from agents.heuristic import timing_policy
from env.dino import Action, DinoConfig, Obstacle
from eval import (
    FINAL_SUITES,
    EvalSuite,
    evaluate_dev_checkpoint,
    evaluate_final,
    evaluate_suite,
    load_dev_suite,
    load_final_suites,
    transition_outcomes,
    write_eval_log,
)


def _ob(x, kind):
    return Obstacle(float(x), 0, 20, 21, kind)


class TransitionOutcomeTests(unittest.TestCase):
    def test_counts_cleared_and_crashed_transitions(self):
        course = (_ob(155, "rock"), _ob(300, "glider"), _ob(450, "thorn"), _ob(600, "rock"))
        suite = EvalSuite("t", "t", (1, 2), (course, course), 1.0, DinoConfig(), (("rock", "glider"),))
        episodes = [
            # Cleared rock and glider, crashed into thorn: rock->glider passed, glider->thorn crashed.
            {"cleared_obstacles": 2, "truncated": False, "crash_type": "thorn"},
            # Truncated after clearing three: two transitions passed, thorn->rock is unresolved.
            {"cleared_obstacles": 3, "truncated": True, "crash_type": None},
        ]
        out = transition_outcomes(suite, episodes)
        self.assertEqual(out["held_out"], {"encountered": 2, "crashed": 0, "crash_rate": 0.0})
        self.assertNotIn("thorn->rock", out["by_pair"])
        self.assertEqual(out["seen"]["encountered"], 2)
        self.assertEqual(out["seen"]["crashed"], 1)
        self.assertEqual(out["by_pair"]["glider->thorn"]["crashed"], 1)
        self.assertTrue(out["by_pair"]["rock->glider"]["held_out"])


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suites = {name: s.limit(5) for name, s in load_final_suites().items()}

    def test_final_suites_share_courses_across_speeds(self):
        suites = load_final_suites()
        self.assertEqual(tuple(suites), FINAL_SUITES)
        nominal = suites["held_out_nominal"]
        for name, speed in (("speed_1.15x", 1.15), ("speed_1.25x", 1.25)):
            self.assertEqual(suites[name].courses, nominal.courses)
            self.assertEqual(suites[name].speed_multiplier, speed)
        self.assertEqual(len(nominal.seeds), 50)
        self.assertEqual(len(suites["held_out_sequences"].seeds), 50)
        self.assertEqual(len(load_dev_suite().seeds), 50)

    def test_evaluation_is_deterministic_and_matches_contract_schema(self):
        first = evaluate_final(timing_policy, algo="heuristic", regime="none", train_seed=0, suites=self.suites, log=None)
        second = evaluate_final(timing_policy, algo="heuristic", regime="none", train_seed=0, suites=self.suites, log=None)
        for name in FINAL_SUITES:
            a, b = first["suites"][name], second["suites"][name]
            self.assertEqual(a["episodes"], b["episodes"])
            for key in ("mean_survival_ticks", "std_survival_ticks", "cap_reach_rate",
                        "crash_counts_by_pair", "crash_tag_counts", "episodes"):
                self.assertIn(key, a)
            episode = a["episodes"][0]
            for key in ("course_seed", "speed_multiplier", "survival_ticks", "truncated", "cleared_obstacles",
                        "distance", "crash_type", "prev_obstacle", "crash_tag"):
                self.assertIn(key, episode)
            self.assertEqual(episode["speed_multiplier"], self.suites[name].speed_multiplier)

        with tempfile.TemporaryDirectory() as tmp:
            path = write_eval_log(first, tmp)
            self.assertEqual(path.name, "heuristic_none_seed0_eval.json")
            self.assertEqual(json.loads(Path(path).read_text())["suites"].keys(), first["suites"].keys())

    def test_heuristic_beats_random(self):
        suite = self.suites["held_out_nominal"]
        heuristic = evaluate_suite(timing_policy, suite)["mean_survival_ticks"]
        random = evaluate_suite(make_random_policy(0), suite)["mean_survival_ticks"]
        self.assertGreater(heuristic, 2 * random)

    def test_dev_checkpoint_entry(self):
        entry = evaluate_dev_checkpoint(lambda _obs: Action.RUN, step=25_000, wall_time_sec=1.5,
                                        suite=load_dev_suite().limit(3))
        self.assertEqual(entry["step"], 25_000)
        self.assertEqual(
            set(entry),
            {"step", "mean_survival_ticks", "std_survival_ticks", "cap_reach_rate", "mean_cleared_obstacles", "wall_time_sec"},
        )


if __name__ == "__main__":
    unittest.main()
