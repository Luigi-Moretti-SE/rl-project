"""Build, freeze, and verify the disjoint course splits in ``splits/manifest.json``.

Split design (see LEARNINGS.md section 7):

* ``train_seeds``  - nominal-generator seeds used by both training regimes.
* ``dev_seeds``    - 50 seeds for hyperparameter tuning and checkpoint selection.
* ``eval_nominal_seeds`` - 50 final seeds shared by ``held_out_nominal``,
  ``speed_1.15x`` and ``speed_1.25x``.
* ``eval_sequence_courses`` - 50 explicit courses for ``held_out_sequences``.

Train, dev and eval-nominal courses are all built with
``build_filtered_course`` so they come from the same distribution (held-out
transitions removed). Sequence courses come from a Markov chain whose
stationary obstacle frequencies equal the nominal weights while held-out
transitions are strongly over-represented.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
import hashlib
import json
from typing import Any

import numpy as np

from agents.base import DEFAULT_HELD_OUT_TRANSITIONS
from agents.course_sampler import build_filtered_course, is_course_playable
from env.dino import OBSTACLE_TYPES, RUNNER_WIDTH, DinoConfig, Obstacle

MANIFEST_VERSION = 1

# Candidate seed ranges are disjoint by construction; unplayable seeds are skipped.
TRAIN_SEED_START, N_TRAIN = 10_000, 1_000
DEV_SEED_START, N_DEV = 2_000, 50
EVAL_NOMINAL_SEED_START, N_EVAL_NOMINAL = 3_000, 50
SEQUENCE_SEED_START, N_SEQUENCE = 9_000, 50
# Each range may extend this far past its start while skipping unplayable seeds.
SEED_RANGE_WIDTH = {"train": 2_000, "dev": 1_000, "eval_nominal": 1_000, "sequence": 1_000}

EVAL_SPEED_LEVELS: tuple[float, ...] = (1.0, 1.15, 1.25)
MAX_SPEED_MULTIPLIER = 1.25
SEQUENCE_TARGET_HELD_OUT_SHARE = 0.5

KIND_NAMES: tuple[str, ...] = tuple(kind for kind, *_ in OBSTACLE_TYPES)


# --------------------------------------------------------------------------- #
# Serialization and fingerprints
# --------------------------------------------------------------------------- #


def obstacle_to_dict(obstacle: Obstacle) -> dict[str, Any]:
    return {
        "x": float(obstacle.x),
        "bottom": int(obstacle.bottom),
        "width": int(obstacle.width),
        "height": int(obstacle.height),
        "kind": str(obstacle.kind),
    }


def obstacle_from_dict(data: dict[str, Any]) -> Obstacle:
    return Obstacle(
        x=float(data["x"]),
        bottom=int(data["bottom"]),
        width=int(data["width"]),
        height=int(data["height"]),
        kind=str(data["kind"]),
    )


def courses_fingerprint(courses: Iterable[Sequence[Obstacle]]) -> str:
    """Return a stable SHA-256 over obstacle layouts, to detect generator drift."""
    digest = hashlib.sha256()
    for course in courses:
        payload = [obstacle_to_dict(o) for o in course]
        digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"|")
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Invariants
# --------------------------------------------------------------------------- #


def max_episode_distance(config: DinoConfig, speed_multiplier: float) -> float:
    """Upper bound on distance travelled in ``max_steps`` ticks."""
    return config.max_speed * speed_multiplier * config.max_steps


def keeps_two_obstacles_ahead(
    course: Sequence[Obstacle], config: DinoConfig, speed_multiplier: float
) -> bool:
    """True if ``obs[7:11]`` can never become ``[0, 0, 0, 0]`` before truncation.

    ``DinoEnv`` only advances past an obstacle once its right edge is behind the
    runner, so two obstacles stay visible while ``course[-2].right`` exceeds the
    furthest distance reachable in ``max_steps`` ticks.
    """
    return len(course) >= 2 and course[-2].right > max_episode_distance(config, speed_multiplier)


def course_transitions(course: Sequence[Obstacle]) -> list[tuple[str, str]]:
    return [(a.kind, b.kind) for a, b in zip(course, course[1:])]


def contains_transition(course: Sequence[Obstacle], transitions: Iterable[tuple[str, str]]) -> bool:
    banned = set(transitions)
    return any(pair in banned for pair in course_transitions(course))


# --------------------------------------------------------------------------- #
# Held-out obstacle sequences
# --------------------------------------------------------------------------- #


def _sinkhorn(weights: np.ndarray, marginal: np.ndarray, iters: int = 2_000) -> np.ndarray:
    flow = weights.copy()
    for _ in range(iters):
        flow *= (marginal / flow.sum(axis=1))[:, None]
        flow *= (marginal / flow.sum(axis=0))[None, :]
    return flow


def sequence_transition_matrix(
    obstacle_weights: Sequence[float],
    held_out_transitions: Iterable[tuple[str, str]] = DEFAULT_HELD_OUT_TRANSITIONS,
    *,
    target_held_out_share: float = SEQUENCE_TARGET_HELD_OUT_SHARE,
) -> tuple[np.ndarray, float]:
    """Return a Markov transition matrix and the held-out boost it uses.

    The joint flow ``F[a, b] = pi_a * P[a, b]`` starts from the i.i.d. flow
    ``pi_a * pi_b`` with held-out pairs multiplied by a boost, then is balanced
    with Sinkhorn so both its row and column sums equal ``pi`` (the nominal
    obstacle frequencies). Equal column sums make ``pi`` the stationary
    distribution, so marginal obstacle frequencies match the nominal generator
    while roughly ``target_held_out_share`` of all transitions are held-out ones.
    """
    pi = np.asarray(obstacle_weights, dtype=np.float64)
    pi = pi / pi.sum()
    index = {name: i for i, name in enumerate(KIND_NAMES)}
    mask = np.zeros((len(pi), len(pi)), dtype=bool)
    for prev, nxt in held_out_transitions:
        mask[index[prev], index[nxt]] = True

    def flow_for(boost: float) -> np.ndarray:
        weights = np.outer(pi, pi) * np.where(mask, boost, 1.0)
        return _sinkhorn(weights, pi)

    low, high = 1.0, 1e4
    if flow_for(high)[mask].sum() < target_held_out_share:
        raise ValueError("Target held-out share is unreachable under the nominal marginals")
    for _ in range(60):
        mid = (low * high) ** 0.5
        if flow_for(mid)[mask].sum() < target_held_out_share:
            low = mid
        else:
            high = mid
    flow = flow_for(high)
    return flow / flow.sum(axis=1, keepdims=True), float(high)


def build_sequence_course(
    course_seed: int,
    config: DinoConfig,
    transition_matrix: np.ndarray,
    *,
    max_speed_multiplier: float = MAX_SPEED_MULTIPLIER,
) -> tuple[Obstacle, ...]:
    """Sample a full-length course whose obstacle kinds follow ``transition_matrix``.

    Widths and gaps use the nominal generator's ranges; the first kind is drawn
    from the stationary (nominal) distribution. Like ``build_filtered_course``,
    one extra obstacle is appended past ``max_distance + RUNNER_WIDTH``.
    """
    rng = np.random.default_rng(int(course_seed))
    pi = np.asarray(config.obstacle_weights, dtype=np.float64)
    pi = pi / pi.sum()
    limit = max_episode_distance(config, max_speed_multiplier) + RUNNER_WIDTH

    course: list[Obstacle] = []
    x = 155.0
    kind_idx = int(rng.choice(len(KIND_NAMES), p=pi))
    past_limit = False
    while True:
        kind, bottom, height, (min_width, max_width) = OBSTACLE_TYPES[kind_idx]
        width = int(rng.integers(min_width, max_width + 1))
        obstacle = Obstacle(x=float(x), bottom=bottom, width=width, height=height, kind=kind)
        course.append(obstacle)
        x += width + int(rng.integers(config.gap_range[0], config.gap_range[1] + 1))
        if past_limit:
            break
        if obstacle.x >= limit:
            past_limit = True
        kind_idx = int(rng.choice(len(KIND_NAMES), p=transition_matrix[kind_idx]))
    return tuple(course)


# --------------------------------------------------------------------------- #
# Seed selection
# --------------------------------------------------------------------------- #


def _playability_job(args: tuple[tuple[Obstacle, ...], DinoConfig, tuple[float, ...]]) -> bool:
    course, config, speeds = args
    return all(is_course_playable(course, config, speed_multiplier=s) for s in speeds)


def select_playable(
    *,
    start: int,
    count: int,
    width: int,
    build: Callable[[int], tuple[Obstacle, ...]],
    config: DinoConfig,
    speeds: Sequence[float],
    accept: Callable[[tuple[Obstacle, ...]], bool] | None = None,
    executor=None,
    chunk: int = 64,
) -> tuple[list[int], list[tuple[Obstacle, ...]], list[int]]:
    """Scan seeds from ``start`` and keep the first ``count`` playable at all ``speeds``.

    Returns ``(seeds, courses, rejected_seeds)``. Raises if the range is exhausted.
    """
    kept_seeds: list[int] = []
    kept_courses: list[tuple[Obstacle, ...]] = []
    rejected: list[int] = []
    seed = start
    stop = start + width
    while len(kept_seeds) < count:
        if seed >= stop:
            raise RuntimeError(f"Only {len(kept_seeds)}/{count} playable seeds in [{start}, {stop})")
        batch_seeds = list(range(seed, min(seed + chunk, stop)))
        seed = batch_seeds[-1] + 1
        batch_courses = [build(s) for s in batch_seeds]
        jobs = [(c, config, tuple(speeds)) for c in batch_courses]
        results = list(executor.map(_playability_job, jobs)) if executor else list(map(_playability_job, jobs))
        for s, course, ok in zip(batch_seeds, batch_courses, results):
            if len(kept_seeds) >= count:
                break
            if ok and (accept is None or accept(course)):
                kept_seeds.append(s)
                kept_courses.append(course)
            else:
                rejected.append(s)
    return kept_seeds, kept_courses, rejected


# --------------------------------------------------------------------------- #
# Manifest build / load / verify
# --------------------------------------------------------------------------- #


def build_manifest(
    *,
    held_out_transitions: Sequence[tuple[str, str]] = DEFAULT_HELD_OUT_TRANSITIONS,
    n_train: int = N_TRAIN,
    n_dev: int = N_DEV,
    n_eval_nominal: int = N_EVAL_NOMINAL,
    n_sequence: int = N_SEQUENCE,
    executor=None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Select playable seeds for every split and return the manifest dictionary."""
    config = DinoConfig()
    held_out = [tuple(pair) for pair in held_out_transitions]

    def filtered(seed: int) -> tuple[Obstacle, ...]:
        return build_filtered_course(
            seed, config, excluded_transitions=held_out, max_speed_multiplier=MAX_SPEED_MULTIPLIER
        )

    log(f"train: scanning for {n_train} seeds playable at 1.25x ...")
    train_seeds, train_courses, train_rej = select_playable(
        start=TRAIN_SEED_START, count=n_train, width=SEED_RANGE_WIDTH["train"],
        build=filtered, config=config, speeds=(MAX_SPEED_MULTIPLIER,), executor=executor,
    )
    log(f"dev: scanning for {n_dev} seeds playable at 1.00x/1.25x ...")
    dev_seeds, dev_courses, dev_rej = select_playable(
        start=DEV_SEED_START, count=n_dev, width=SEED_RANGE_WIDTH["dev"],
        build=filtered, config=config, speeds=(1.0, MAX_SPEED_MULTIPLIER), executor=executor,
    )
    log(f"eval_nominal: scanning for {n_eval_nominal} seeds playable at {EVAL_SPEED_LEVELS} ...")
    eval_seeds, eval_courses, eval_rej = select_playable(
        start=EVAL_NOMINAL_SEED_START, count=n_eval_nominal, width=SEED_RANGE_WIDTH["eval_nominal"],
        build=filtered, config=config, speeds=EVAL_SPEED_LEVELS, executor=executor,
    )

    matrix, boost = sequence_transition_matrix(config.obstacle_weights, held_out)

    def sequence(seed: int) -> tuple[Obstacle, ...]:
        return build_sequence_course(seed, config, matrix)

    log(f"held_out_sequences: scanning for {n_sequence} courses playable at 1.00x/1.25x ...")
    seq_seeds, seq_courses, seq_rej = select_playable(
        start=SEQUENCE_SEED_START, count=n_sequence, width=SEED_RANGE_WIDTH["sequence"],
        build=sequence, config=config, speeds=(1.0, MAX_SPEED_MULTIPLIER),
        accept=lambda c: contains_transition(c, held_out), executor=executor,
    )

    return {
        "version": MANIFEST_VERSION,
        "description": (
            "Frozen disjoint course splits. Train/dev/eval_nominal courses are "
            "agents.course_sampler.build_filtered_course(seed, DinoConfig(), "
            "excluded_transitions=held_out_transitions, max_speed_multiplier=1.25). "
            "eval_sequence_courses are stored explicitly."
        ),
        "nominal_config": {
            "initial_speed": config.initial_speed,
            "max_speed": config.max_speed,
            "acceleration": config.acceleration,
            "jump_velocity": config.jump_velocity,
            "gravity": config.gravity,
            "fast_fall_velocity": config.fast_fall_velocity,
            "gap_range": list(config.gap_range),
            "obstacle_weights": list(config.obstacle_weights),
            "max_steps": config.max_steps,
        },
        "eval_speed_levels": list(EVAL_SPEED_LEVELS),
        "varied_bounds": {
            "speed_multiplier": [0.90, 1.10],
            "gap_min": [91, 115],
            "gap_max": [150, 210],
            "weight_jitter": [0.75, 1.25],
        },
        "held_out_transitions": [list(pair) for pair in held_out],
        "train_seeds": train_seeds,
        "dev_seeds": dev_seeds,
        "eval_nominal_seeds": eval_seeds,
        "eval_sequence_courses": [
            {"course_seed": s, "obstacles": [obstacle_to_dict(o) for o in c]}
            for s, c in zip(seq_seeds, seq_courses)
        ],
        "sequence_generator": {
            "target_held_out_share": SEQUENCE_TARGET_HELD_OUT_SHARE,
            "held_out_boost": boost,
            "transition_matrix": {
                prev: {nxt: float(matrix[i, j]) for j, nxt in enumerate(KIND_NAMES)}
                for i, prev in enumerate(KIND_NAMES)
            },
        },
        "fingerprints": {
            "train": courses_fingerprint(train_courses),
            "dev": courses_fingerprint(dev_courses),
            "eval_nominal": courses_fingerprint(eval_courses),
        },
        "rejected_seeds": {
            "train": train_rej,
            "dev": dev_rej,
            "eval_nominal": eval_rej,
            "held_out_sequences": seq_rej,
        },
    }


def dump_manifest(manifest: dict[str, Any], path) -> None:
    """Write the manifest compactly: one top-level key per line, one obstacle per line."""
    compact = {"separators": (",", ":")}
    lines = ["{"]
    keys = list(manifest)
    for i, key in enumerate(keys):
        comma = "," if i < len(keys) - 1 else ""
        value = manifest[key]
        if key == "eval_sequence_courses":
            lines.append(f' "{key}": [')
            for j, entry in enumerate(value):
                lines.append(f'  {{"course_seed": {int(entry["course_seed"])}, "obstacles": [')
                obstacles = entry["obstacles"]
                for k, obstacle in enumerate(obstacles):
                    sep = "," if k < len(obstacles) - 1 else ""
                    lines.append("   " + json.dumps(obstacle, **compact) + sep)
                lines.append("  ]}" + ("," if j < len(value) - 1 else ""))
            lines.append(" ]" + comma)
        else:
            lines.append(f' "{key}": {json.dumps(value, **compact)}{comma}')
    lines.append("}")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def load_manifest(path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def held_out_pairs(manifest: dict[str, Any]) -> list[tuple[str, str]]:
    return [(str(a), str(b)) for a, b in manifest["held_out_transitions"]]


def nominal_config(manifest: dict[str, Any]) -> DinoConfig:
    data = dict(manifest.get("nominal_config", {}))
    if "gap_range" in data:
        data["gap_range"] = tuple(data["gap_range"])
    if "obstacle_weights" in data:
        data["obstacle_weights"] = tuple(data["obstacle_weights"])
    return DinoConfig(**data)


def build_split_courses(manifest: dict[str, Any], split: str) -> list[tuple[Obstacle, ...]]:
    """Rebuild the courses for ``train``, ``dev`` or ``eval_nominal`` from their seeds."""
    key = {"train": "train_seeds", "dev": "dev_seeds", "eval_nominal": "eval_nominal_seeds"}[split]
    config = nominal_config(manifest)
    excluded = held_out_pairs(manifest)
    return [
        build_filtered_course(
            int(s), config, excluded_transitions=excluded, max_speed_multiplier=MAX_SPEED_MULTIPLIER
        )
        for s in manifest[key]
    ]


def sequence_courses(manifest: dict[str, Any]) -> tuple[list[int], list[tuple[Obstacle, ...]]]:
    seeds, courses = [], []
    for entry in manifest["eval_sequence_courses"]:
        seeds.append(int(entry["course_seed"]))
        courses.append(tuple(obstacle_from_dict(o) for o in entry["obstacles"]))
    return seeds, courses


def check_fingerprint(manifest: dict[str, Any], split: str, courses) -> None:
    expected = manifest.get("fingerprints", {}).get(split)
    if expected is not None and courses_fingerprint(courses) != expected:
        raise RuntimeError(
            f"{split} courses no longer match splits/manifest.json; the course generator "
            "changed since the splits were frozen. Re-freeze the splits or revert the change."
        )


def kind_frequencies(courses: Iterable[Sequence[Obstacle]]) -> dict[str, float]:
    counts = Counter(o.kind for course in courses for o in course)
    total = sum(counts.values())
    return {kind: counts[kind] / total for kind in KIND_NAMES}


def transition_share(courses: Iterable[Sequence[Obstacle]], pairs: Iterable[tuple[str, str]]) -> float:
    pairs = set(pairs)
    transitions = [t for course in courses for t in course_transitions(course)]
    return sum(t in pairs for t in transitions) / len(transitions)


def verify_manifest(
    manifest: dict[str, Any],
    *,
    check_playability: bool = True,
    executor=None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Re-check every frozen invariant and return a JSON-serializable report.

    Raises ``AssertionError`` on the first violated invariant.
    """
    config = nominal_config(manifest)
    held_out = held_out_pairs(manifest)
    report: dict[str, Any] = {"version": manifest.get("version")}

    seed_sets = {
        "train": set(manifest["train_seeds"]),
        "dev": set(manifest["dev_seeds"]),
        "eval_nominal": set(manifest["eval_nominal_seeds"]),
        "held_out_sequences": {e["course_seed"] for e in manifest["eval_sequence_courses"]},
    }
    names = list(seed_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = seed_sets[a] & seed_sets[b]
            assert not overlap, f"{a} and {b} share seeds {sorted(overlap)[:5]}"
    report["sizes"] = {k: len(v) for k, v in seed_sets.items()}
    report["disjoint"] = True

    split_courses = {s: build_split_courses(manifest, s) for s in ("train", "dev", "eval_nominal")}
    for split, courses in split_courses.items():
        check_fingerprint(manifest, split, courses)
    seq_seeds, seq_courses = sequence_courses(manifest)
    split_courses["held_out_sequences"] = seq_courses
    report["fingerprints_match"] = True

    for split in ("train", "dev", "eval_nominal"):
        bad = [s for s, c in zip(manifest[f"{split}_seeds"], split_courses[split]) if contains_transition(c, held_out)]
        assert not bad, f"{split} courses contain held-out transitions: {bad[:5]}"
    report["held_out_transitions_absent_from"] = ["train", "dev", "eval_nominal"]

    for split, courses in split_courses.items():
        speed = MAX_SPEED_MULTIPLIER
        bad = [i for i, c in enumerate(courses) if not keeps_two_obstacles_ahead(c, config, speed)]
        assert not bad, f"{split} courses too short for 2-obstacle lookahead at {speed}x: indices {bad[:5]}"
    report["two_obstacles_ahead_at_1.25x"] = True

    report["sequence_suite"] = {
        "held_out_transition_share": transition_share(seq_courses, held_out),
        "kind_frequencies": kind_frequencies(seq_courses),
        "eval_nominal_kind_frequencies": kind_frequencies(split_courses["eval_nominal"]),
        "nominal_weights": {
            k: w / sum(config.obstacle_weights) for k, w in zip(KIND_NAMES, config.obstacle_weights)
        },
        "courses_per_held_out_pair": {
            f"{a}->{b}": sum((a, b) in course_transitions(c) for c in seq_courses) for a, b in held_out
        },
    }

    if check_playability:
        speeds_by_split = {
            "train": (MAX_SPEED_MULTIPLIER,),
            "dev": (1.0, MAX_SPEED_MULTIPLIER),
            "eval_nominal": EVAL_SPEED_LEVELS,
            "held_out_sequences": (1.0, MAX_SPEED_MULTIPLIER),
        }
        playable: dict[str, Any] = {}
        for split, speeds in speeds_by_split.items():
            log(f"verify: playability of {len(split_courses[split])} {split} courses at {speeds} ...")
            jobs = [(c, config, tuple(speeds)) for c in split_courses[split]]
            results = list(executor.map(_playability_job, jobs, chunksize=16)) if executor else list(map(_playability_job, jobs))
            assert all(results), f"{split}: {results.count(False)} courses unplayable"
            playable[split] = {"speeds": list(speeds), "courses": len(results), "all_playable": True}
        report["playability"] = playable

    return report
