"""Frozen disjoint course splits and held-out obstacle-sequence builders."""

from pathlib import Path

from .builder import (
    EVAL_SPEED_LEVELS,
    build_manifest,
    build_sequence_course,
    build_split_courses,
    check_fingerprint,
    course_transitions,
    held_out_pairs,
    keeps_two_obstacles_ahead,
    load_manifest,
    nominal_config,
    sequence_courses,
    sequence_transition_matrix,
    verify_manifest,
)

MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
VERIFICATION_PATH = Path(__file__).resolve().parent / "verification.json"

__all__ = [
    "EVAL_SPEED_LEVELS",
    "MANIFEST_PATH",
    "VERIFICATION_PATH",
    "build_manifest",
    "build_sequence_course",
    "build_split_courses",
    "check_fingerprint",
    "course_transitions",
    "held_out_pairs",
    "keeps_two_obstacles_ahead",
    "load_manifest",
    "nominal_config",
    "sequence_courses",
    "sequence_transition_matrix",
    "verify_manifest",
]
