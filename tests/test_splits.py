"""Tests for the frozen course splits and held-out sequence generator."""

import unittest

import numpy as np

from agents.base import DEFAULT_HELD_OUT_TRANSITIONS
from agents.course_sampler import RegimeCourseSampler, is_course_playable
from env.dino import DinoConfig, DinoEnv
from splits import (
    MANIFEST_PATH,
    build_sequence_course,
    build_split_courses,
    check_fingerprint,
    course_transitions,
    keeps_two_obstacles_ahead,
    load_manifest,
    nominal_config,
    sequence_courses,
    sequence_transition_matrix,
)
from splits.builder import KIND_NAMES, kind_frequencies, transition_share


class SequenceGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.config = DinoConfig()
        self.matrix, self.boost = sequence_transition_matrix(self.config.obstacle_weights)

    def test_matrix_is_stochastic_with_nominal_stationary_distribution(self):
        pi = np.asarray(self.config.obstacle_weights, dtype=np.float64)
        pi /= pi.sum()
        np.testing.assert_allclose(self.matrix.sum(axis=1), 1.0, atol=1e-9)
        np.testing.assert_allclose(pi @ self.matrix, pi, atol=1e-6)
        self.assertGreater(self.boost, 1.0)

    def test_courses_are_deterministic_full_length_and_hit_target_share(self):
        first = build_sequence_course(9000, self.config, self.matrix)
        self.assertEqual(first, build_sequence_course(9000, self.config, self.matrix))
        self.assertTrue(keeps_two_obstacles_ahead(first, self.config, 1.25))
        courses = [build_sequence_course(9000 + i, self.config, self.matrix) for i in range(40)]
        self.assertAlmostEqual(transition_share(courses, DEFAULT_HELD_OUT_TRANSITIONS), 0.5, delta=0.04)
        total = sum(self.config.obstacle_weights)
        for kind, freq in kind_frequencies(courses).items():
            expected = self.config.obstacle_weights[KIND_NAMES.index(kind)] / total
            self.assertAlmostEqual(freq, expected, delta=0.03, msg=kind)


class FrozenManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest(MANIFEST_PATH)
        cls.held_out = {tuple(p) for p in cls.manifest["held_out_transitions"]}

    def test_contract_keys_sizes_and_disjointness(self):
        m = self.manifest
        for key in ("held_out_transitions", "train_seeds", "dev_seeds", "eval_nominal_seeds", "eval_sequence_courses"):
            self.assertIn(key, m)
        self.assertEqual(self.held_out, set(DEFAULT_HELD_OUT_TRANSITIONS))
        self.assertEqual(len(m["dev_seeds"]), 50)
        self.assertEqual(len(m["eval_nominal_seeds"]), 50)
        self.assertEqual(len(m["eval_sequence_courses"]), 50)
        sets = [
            set(m["train_seeds"]),
            set(m["dev_seeds"]),
            set(m["eval_nominal_seeds"]),
            {c["course_seed"] for c in m["eval_sequence_courses"]},
        ]
        self.assertEqual(sum(map(len, sets)), len(set().union(*sets)))
        self.assertEqual(nominal_config(m), DinoConfig())

    def test_seeded_splits_match_fingerprints_and_exclude_held_out_pairs(self):
        for split in ("dev", "eval_nominal"):
            courses = build_split_courses(self.manifest, split)
            check_fingerprint(self.manifest, split, courses)
            for course in courses:
                self.assertFalse(set(course_transitions(course)) & self.held_out)
                self.assertTrue(keeps_two_obstacles_ahead(course, DinoConfig(), 1.25))

    def test_sequence_courses_cover_every_held_out_pair_and_are_full_length(self):
        _, courses = sequence_courses(self.manifest)
        for course in courses:
            self.assertTrue(keeps_two_obstacles_ahead(course, DinoConfig(), 1.25))
            self.assertTrue(set(course_transitions(course)) & self.held_out)
        seen = {pair for course in courses for pair in course_transitions(course)}
        self.assertTrue(self.held_out <= seen)

    def test_sample_courses_are_playable_and_env_accepts_them(self):
        config = DinoConfig()
        _, seq = sequence_courses(self.manifest)
        eval_courses = build_split_courses(self.manifest, "eval_nominal")
        for course in (eval_courses[0], seq[0]):
            self.assertTrue(is_course_playable(course, config, speed_multiplier=1.25))
            env = DinoEnv(config)
            obs, _ = env.reset(seed=0, options={"course": course, "speed_multiplier": 1.25})
            self.assertFalse(np.all(obs[7:11] == 0.0))

    def test_regime_sampler_reads_frozen_manifest(self):
        sampler = RegimeCourseSampler("nominal", sampler_seed=0, splits_path=MANIFEST_PATH)
        self.assertEqual(sampler.split_mode, "dev")
        self.assertEqual(list(sampler.train_seeds), self.manifest["train_seeds"])
        self.assertEqual(set(sampler.excluded_transitions), self.held_out)


if __name__ == "__main__":
    unittest.main()
