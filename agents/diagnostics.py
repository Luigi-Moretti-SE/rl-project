"""Standardized deterministic evaluator and crash-pattern diagnostics."""

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from env.dino import OBSERVATION_SCALES, Action, DinoConfig, DinoEnv, Obstacle

from .base import PolicyFn


def _decode_obs_features(observation: np.ndarray) -> dict[str, float]:
    """Decode softsign-normalized 11-feature observation back to world units."""
    obs = np.asarray(observation, dtype=np.float64)
    denom = np.maximum(1.0 - np.abs(obs), 1e-6)
    values = OBSERVATION_SCALES.astype(np.float64) * obs / denom
    return {
        "height": float(values[0]),
        "velocity": float(values[1]),
        "speed": float(values[2]),
        "gap1": float(values[3]),
        "bottom1": float(values[4]),
        "width1": float(values[5]),
        "height1": float(values[6]),
        "gap2": float(values[7]),
        "bottom2": float(values[8]),
        "width2": float(values[9]),
        "height2": float(values[10]),
    }


def _decode_height_velocity(observation: np.ndarray) -> tuple[int, int]:
    """Decode integer feet height and vertical velocity from softsign features."""
    decoded = _decode_obs_features(observation)
    return int(round(decoded["height"])), int(round(decoded["velocity"]))


def classify_crash(
    *,
    crash_type: str | None,
    height: int,
    velocity: int,
    last_action: Action,
    airborne_cleared_prev: bool,
    ticks_since_prev_landed: int | None,
) -> str | None:
    """Assign a single standardized failure tag to a collision outcome."""
    if crash_type is None:
        return None
    if crash_type == "soarer":
        return "jumped_into_soarer"
    if airborne_cleared_prev or (
        ticks_since_prev_landed is not None and ticks_since_prev_landed <= 2
    ):
        return "second_obstacle_landing"
    if crash_type == "glider" and height == 0 and last_action != Action.DUCK:
        return "missed_duck"
    if crash_type in ("rock", "thorn", "skimmer") and (
        last_action == Action.JUMP or (height > 0 and velocity >= 0)
    ):
        return "late_jump"
    return "other_collision"


class CrashStateTracker:
    """Track obstacle-clearing airborne transitions across ticks for crash tagging."""

    def __init__(self) -> None:
        self.airborne_cleared_prev = False
        self.ticks_since_prev_landed: int | None = None
        self.prev_cleared = 0

    def classify_terminal(
        self,
        *,
        crash_type: str | None,
        height: int,
        velocity: int,
        last_action: Action,
    ) -> str | None:
        return classify_crash(
            crash_type=crash_type,
            height=height,
            velocity=velocity,
            last_action=last_action,
            airborne_cleared_prev=self.airborne_cleared_prev,
            ticks_since_prev_landed=self.ticks_since_prev_landed,
        )

    def update_alive(self, cleared: int, on_ground: bool) -> None:
        if cleared > self.prev_cleared:
            if not on_ground:
                self.airborne_cleared_prev = True
                self.ticks_since_prev_landed = None
            else:
                self.airborne_cleared_prev = False
                self.ticks_since_prev_landed = 0
            self.prev_cleared = cleared
        elif on_ground:
            if self.airborne_cleared_prev:
                self.airborne_cleared_prev = False
                self.ticks_since_prev_landed = 0
            elif self.ticks_since_prev_landed is not None:
                self.ticks_since_prev_landed += 1


def evaluate_policy(
    policy: PolicyFn,
    seeds: Sequence[int],
    *,
    speed_multiplier: float = 1.0,
    config: DinoConfig | None = None,
    courses: Sequence[Sequence[Obstacle]] | None = None,
) -> dict[str, Any]:
    """Evaluate a deterministic policy across shared course seeds or explicit courses."""
    if courses is not None and len(courses) != len(seeds):
        raise ValueError("courses length must match seeds length when provided")

    env = DinoEnv(config)
    episodes: list[dict[str, Any]] = []
    pair_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    missing_second_obstacle_episodes = 0

    try:
        for idx, course_seed in enumerate(seeds):
            options: dict[str, Any] = {
                "course_seed": int(course_seed),
                "speed_multiplier": float(speed_multiplier),
            }
            if courses is not None:
                options["course"] = courses[idx]

            obs, _ = env.reset(seed=int(course_seed), options=options)
            saw_missing_second = bool(np.all(obs[7:11] == 0.0))
            tracker = CrashStateTracker()

            while True:
                action = Action(int(policy(obs)))
                next_obs, _, terminated, truncated, info = env.step(int(action))
                if not (terminated or truncated) and np.all(next_obs[7:11] == 0.0):
                    saw_missing_second = True

                height, velocity = _decode_height_velocity(next_obs)
                on_ground = height == 0
                cleared = int(info["cleared_obstacles"])
                crash_type = info["crash_type"]

                if terminated:
                    crash_tag = tracker.classify_terminal(
                        crash_type=crash_type,
                        height=height,
                        velocity=velocity,
                        last_action=action,
                    )
                    prev_obstacle = (
                        env._course[cleared - 1].kind if cleared > 0 else "none"
                    )
                    if crash_type is not None:
                        pair_counts[f"{prev_obstacle}->{crash_type}"] += 1
                    if crash_tag is not None:
                        tag_counts[crash_tag] += 1
                    episodes.append(
                        {
                            "course_seed": int(course_seed),
                            "speed_multiplier": float(speed_multiplier),
                            "survival_ticks": int(info["survival_ticks"]),
                            "truncated": False,
                            "cleared_obstacles": cleared,
                            "distance": float(info["distance"]),
                            "crash_type": crash_type,
                            "prev_obstacle": prev_obstacle,
                            "crash_tag": crash_tag,
                        }
                    )
                    break

                if truncated:
                    episodes.append(
                        {
                            "course_seed": int(course_seed),
                            "speed_multiplier": float(speed_multiplier),
                            "survival_ticks": int(info["survival_ticks"]),
                            "truncated": True,
                            "cleared_obstacles": cleared,
                            "distance": float(info["distance"]),
                            "crash_type": None,
                            "prev_obstacle": None,
                            "crash_tag": None,
                        }
                    )
                    break

                tracker.update_alive(cleared=cleared, on_ground=on_ground)
                obs = next_obs

            if saw_missing_second:
                missing_second_obstacle_episodes += 1
    finally:
        env.close()

    survivals = np.asarray([ep["survival_ticks"] for ep in episodes], dtype=np.float64)
    cleared_arr = np.asarray([ep["cleared_obstacles"] for ep in episodes], dtype=np.float64)
    trunc_arr = np.asarray([1.0 if ep["truncated"] else 0.0 for ep in episodes], dtype=np.float64)

    return {
        "n_episodes": len(episodes),
        "mean_survival_ticks": float(survivals.mean()) if len(survivals) else 0.0,
        "std_survival_ticks": float(survivals.std()) if len(survivals) else 0.0,
        "cap_reach_rate": float(trunc_arr.mean()) if len(trunc_arr) else 0.0,
        "mean_cleared_obstacles": float(cleared_arr.mean()) if len(cleared_arr) else 0.0,
        "missing_second_obstacle_episodes": missing_second_obstacle_episodes,
        "crash_counts_by_pair": dict(sorted(pair_counts.items())),
        "crash_tag_counts": dict(sorted(tag_counts.items())),
        "episodes": episodes,
    }
