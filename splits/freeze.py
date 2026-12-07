"""Freeze or re-verify ``splits/manifest.json``.

    python -m splits.freeze            # verify the existing manifest (no rewrite)
    python -m splits.freeze --rebuild  # rebuild from scratch, then verify

Verification also spot-checks that ``Varied`` training episodes are playable
at 1.25x and writes the report to ``splits/verification.json``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import time

import gymnasium
import numpy as np

from agents.course_sampler import RegimeCourseSampler, is_course_playable

from . import MANIFEST_PATH, VERIFICATION_PATH
from .builder import build_manifest, dump_manifest, load_manifest, verify_manifest


def _varied_job(args) -> bool:
    course, config = args
    return is_course_playable(course, config, speed_multiplier=1.25)


def varied_spot_check(manifest: dict, n_episodes: int, executor) -> dict:
    """Sample Varied training episodes from the frozen train seeds and check 1.25x playability."""
    sampler = RegimeCourseSampler(
        "varied",
        sampler_seed=12345,
        splits_path=None,
        train_seeds=manifest["train_seeds"],
        excluded_transitions=[tuple(p) for p in manifest["held_out_transitions"]],
    )
    specs = [sampler.sample_episode() for _ in range(n_episodes)]
    results = list(executor.map(_varied_job, [(s.course, s.config) for s in specs], chunksize=8))
    failures = [
        {"course_seed": s.course_seed, "gap_range": list(s.config.gap_range), "speed_multiplier": s.speed_multiplier}
        for s, ok in zip(specs, results) if not ok
    ]
    return {"episodes": n_episodes, "playable_at_1.25x": results.count(True), "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the manifest instead of only verifying it")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--report", type=Path, default=VERIFICATION_PATH)
    parser.add_argument("--varied-episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.rebuild:
            manifest = build_manifest(executor=executor)
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            dump_manifest(manifest, args.manifest)
            print(f"Wrote {args.manifest}")
        else:
            manifest = load_manifest(args.manifest)

        report = verify_manifest(manifest, executor=executor)
        print(f"verify: Varied spot check on {args.varied_episodes} episodes at 1.25x ...")
        report["varied_spot_check"] = varied_spot_check(manifest, args.varied_episodes, executor)

    report["versions"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
    }
    report["wall_time_sec"] = round(time.perf_counter() - start, 1)
    with args.report.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    seq = report["sequence_suite"]
    varied = report["varied_spot_check"]
    print(f"OK sizes={report['sizes']}")
    print(f"   held-out transition share in sequence suite: {seq['held_out_transition_share']:.3f}")
    print(f"   sequence kind freq: { {k: round(v, 3) for k, v in seq['kind_frequencies'].items()} }")
    print(f"   nominal weights:    { {k: round(v, 3) for k, v in seq['nominal_weights'].items()} }")
    print(f"   courses per held-out pair: {seq['courses_per_held_out_pair']}")
    print(f"   varied playable at 1.25x: {varied['playable_at_1.25x']}/{varied['episodes']}")
    print(f"   rejected seeds: { {k: len(v) for k, v in manifest.get('rejected_seeds', {}).items()} }")
    print(f"Wrote {args.report} in {report['wall_time_sec']}s")


if __name__ == "__main__":
    main()
