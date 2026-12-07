"""Shared deterministic evaluator used identically for every policy.

Wraps ``agents.diagnostics.evaluate_policy`` (crash tags and pair counts) and
adds per-transition exposure so held-out pairs can be compared with seen ones.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import platform
import time
from typing import Any

import gymnasium
import numpy as np

from agents.base import PolicyFn
from agents.diagnostics import evaluate_policy

from .suites import FINAL_SUITES, EvalSuite, load_dev_suite, load_final_suites

EVAL_SCHEMA_VERSION = 1


def transition_outcomes(suite: EvalSuite, episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count how often each obstacle transition was reached and how often it ended the run.

    A transition ``A->B`` is *encountered* once the runner has cleared ``A`` and
    either cleared ``B`` or crashed into ``B``. Its crash rate is
    ``crashed / encountered``. Obstacles that were still ahead at truncation
    are not counted.
    """
    held_out = {f"{a}->{b}" for a, b in suite.held_out_transitions}
    encountered: Counter[str] = Counter()
    crashed: Counter[str] = Counter()
    for course, episode in zip(suite.courses, episodes):
        cleared = int(episode["cleared_obstacles"])
        for i in range(1, cleared):
            encountered[f"{course[i - 1].kind}->{course[i].kind}"] += 1
        if not episode["truncated"] and cleared >= 1 and episode["crash_type"] is not None:
            pair = f"{course[cleared - 1].kind}->{episode['crash_type']}"
            encountered[pair] += 1
            crashed[pair] += 1

    def group(keys) -> dict[str, Any]:
        n = sum(encountered[k] for k in keys)
        k = sum(crashed[k] for k in keys)
        return {"encountered": n, "crashed": k, "crash_rate": (k / n) if n else None}

    return {
        "held_out": group(held_out),
        "seen": group(set(encountered) - held_out),
        "by_pair": {
            pair: {
                "encountered": encountered[pair],
                "crashed": crashed[pair],
                "crash_rate": crashed[pair] / encountered[pair],
                "held_out": pair in held_out,
            }
            for pair in sorted(encountered)
        },
    }


def evaluate_suite(policy: PolicyFn, suite: EvalSuite) -> dict[str, Any]:
    """Run ``policy`` once on every course of ``suite`` and return the suite summary."""
    start = time.perf_counter()
    summary = evaluate_policy(
        policy,
        suite.seeds,
        speed_multiplier=suite.speed_multiplier,
        config=suite.config,
        courses=suite.courses,
    )
    if summary["missing_second_obstacle_episodes"]:
        raise RuntimeError(
            f"{suite.name}: obs[7:11] dropped to zeros in "
            f"{summary['missing_second_obstacle_episodes']} episodes; the splits are broken"
        )
    survivals = np.asarray([ep["survival_ticks"] for ep in summary["episodes"]], dtype=np.float64)
    return {
        "split": suite.split,
        "speed_multiplier": suite.speed_multiplier,
        "n_episodes": summary["n_episodes"],
        "mean_survival_ticks": summary["mean_survival_ticks"],
        "std_survival_ticks": summary["std_survival_ticks"],
        "median_survival_ticks": float(np.median(survivals)) if len(survivals) else 0.0,
        "cap_reach_rate": summary["cap_reach_rate"],
        "mean_cleared_obstacles": summary["mean_cleared_obstacles"],
        "crash_counts_by_pair": summary["crash_counts_by_pair"],
        "crash_tag_counts": summary["crash_tag_counts"],
        "transition_outcomes": transition_outcomes(suite, summary["episodes"]),
        "wall_time_sec": round(time.perf_counter() - start, 2),
        "episodes": summary["episodes"],
    }


def evaluate_dev_checkpoint(
    policy: PolicyFn,
    *,
    step: int,
    wall_time_sec: float,
    suite: EvalSuite | None = None,
) -> dict[str, Any]:
    """Return one checkpoint entry for the ``<algo>_<regime>_seed<N>_dev.json`` log."""
    suite = load_dev_suite() if suite is None else suite
    result = evaluate_suite(policy, suite)
    return {
        "step": int(step),
        "mean_survival_ticks": result["mean_survival_ticks"],
        "std_survival_ticks": result["std_survival_ticks"],
        "cap_reach_rate": result["cap_reach_rate"],
        "mean_cleared_obstacles": result["mean_cleared_obstacles"],
        "wall_time_sec": float(wall_time_sec),
    }


def _file_sha256(path: Path) -> str | None:
    """Hash the parsed manifest so line-ending conversion by git does not change it."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
    }
    try:
        import torch

        versions["torch"] = torch.__version__
    except ImportError:
        pass
    return versions


def evaluate_final(
    policy: PolicyFn,
    *,
    algo: str,
    regime: str,
    train_seed: int,
    checkpoint: str | None = None,
    suites: dict[str, EvalSuite] | None = None,
    manifest_path: str | Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Evaluate a frozen policy on every final suite and return the ``_eval.json`` log."""
    from splits import MANIFEST_PATH

    manifest_path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    if suites is None:
        suites = load_final_suites(manifest_path)
    results: dict[str, Any] = {}
    for name, suite in suites.items():
        results[name] = evaluate_suite(policy, suite)
        r = results[name]
        if log:
            log(
                f"  {name:<20} {r['mean_survival_ticks']:7.1f} +/- {r['std_survival_ticks']:6.1f}  "
                f"cap={r['cap_reach_rate']:.2f}  n={r['n_episodes']}  ({r['wall_time_sec']}s)"
            )
    return {
        "schema_version": EVAL_SCHEMA_VERSION,
        "algo": algo,
        "regime": regime,
        "train_seed": int(train_seed),
        "checkpoint": checkpoint,
        "manifest_sha256": _file_sha256(manifest_path),
        "versions": _versions(),
        "suites": results,
    }


def eval_log_path(out_dir: str | Path, algo: str, regime: str, train_seed: int) -> Path:
    return Path(out_dir) / f"{algo}_{regime}_seed{int(train_seed)}_eval.json"


def write_eval_log(log_data: dict[str, Any], out_dir: str | Path) -> Path:
    path = eval_log_path(out_dir, log_data["algo"], log_data["regime"], log_data["train_seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(log_data, handle, indent=1)
        handle.write("\n")
    return path


__all__ = [
    "FINAL_SUITES",
    "evaluate_dev_checkpoint",
    "evaluate_final",
    "evaluate_suite",
    "eval_log_path",
    "transition_outcomes",
    "write_eval_log",
]
