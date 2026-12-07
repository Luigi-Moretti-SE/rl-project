"""Shared dev and final evaluation suites built from ``splits/manifest.json``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from env.dino import DinoConfig, Obstacle
from splits import (
    MANIFEST_PATH,
    build_split_courses,
    check_fingerprint,
    held_out_pairs,
    load_manifest,
    nominal_config,
    sequence_courses,
)

FINAL_SUITES: tuple[str, ...] = (
    "held_out_nominal",
    "speed_1.15x",
    "speed_1.25x",
    "held_out_sequences",
)


@dataclass(frozen=True)
class EvalSuite:
    """A fixed list of courses evaluated at one speed multiplier."""

    name: str
    split: str
    seeds: tuple[int, ...]
    courses: tuple[tuple[Obstacle, ...], ...]
    speed_multiplier: float
    config: DinoConfig
    held_out_transitions: tuple[tuple[str, str], ...]

    def limit(self, n: int | None) -> "EvalSuite":
        """Return the first ``n`` courses (for quick smoke checks only)."""
        if n is None:
            return self
        return EvalSuite(
            self.name, self.split, self.seeds[:n], self.courses[:n],
            self.speed_multiplier, self.config, self.held_out_transitions,
        )


def _manifest(manifest: dict[str, Any] | str | Path | None) -> dict[str, Any]:
    if manifest is None:
        manifest = MANIFEST_PATH
    if isinstance(manifest, (str, Path)):
        path = Path(manifest)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `python -m splits.freeze --rebuild`")
        return load_manifest(path)
    return manifest


def _seed_split(manifest: dict[str, Any], split: str) -> tuple[tuple[int, ...], tuple[tuple[Obstacle, ...], ...]]:
    courses = build_split_courses(manifest, split)
    check_fingerprint(manifest, split, courses)
    key = {"dev": "dev_seeds", "eval_nominal": "eval_nominal_seeds"}[split]
    return tuple(int(s) for s in manifest[key]), tuple(courses)


def load_dev_suite(manifest: dict[str, Any] | str | Path | None = None) -> EvalSuite:
    """The 50-course dev split at nominal speed, for tuning and checkpoint selection."""
    manifest = _manifest(manifest)
    seeds, courses = _seed_split(manifest, "dev")
    return EvalSuite(
        "dev", "dev", seeds, courses, 1.0, nominal_config(manifest), tuple(held_out_pairs(manifest))
    )


def load_final_suites(
    manifest: dict[str, Any] | str | Path | None = None,
    names: tuple[str, ...] = FINAL_SUITES,
) -> dict[str, EvalSuite]:
    """Load the four final suites; the three nominal-layout suites share the same courses."""
    manifest = _manifest(manifest)
    config = nominal_config(manifest)
    held_out = tuple(held_out_pairs(manifest))
    unknown = set(names) - set(FINAL_SUITES)
    if unknown:
        raise ValueError(f"Unknown suites {sorted(unknown)}; choose from {FINAL_SUITES}")

    suites: dict[str, EvalSuite] = {}
    if any(n != "held_out_sequences" for n in names):
        seeds, courses = _seed_split(manifest, "eval_nominal")
        speeds = {"held_out_nominal": 1.0, "speed_1.15x": 1.15, "speed_1.25x": 1.25}
        for name, speed in speeds.items():
            if name in names:
                suites[name] = EvalSuite(name, "eval_nominal", seeds, courses, speed, config, held_out)
    if "held_out_sequences" in names:
        seq_seeds, seq_courses = sequence_courses(manifest)
        suites["held_out_sequences"] = EvalSuite(
            "held_out_sequences", "eval_sequences", tuple(seq_seeds), tuple(seq_courses), 1.0, config, held_out
        )
    return {name: suites[name] for name in names}
