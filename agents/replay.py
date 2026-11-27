"""Matched-course trajectory recording, divergence search, and replay exporters."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from env.dino import Action, DinoConfig, DinoEnv, Obstacle

from .base import CRASH_TAGS, PolicyFn, make_random_policy
from .diagnostics import CrashStateTracker, _decode_height_velocity, _decode_obs_features
from .dqn import DQNAgent
from .heuristic import timing_policy


def resolve_policy(spec: str, *, device: str = "cpu") -> tuple[str, PolicyFn]:
    """Resolve a CLI policy specifier ('heuristic', 'random[:seed]', 'dqn:<path>', or '.pt' path)."""
    trimmed = spec.strip()
    lowered = trimmed.lower()

    if lowered in ("heuristic", "timing", "timing_policy"):
        return "timing_policy", timing_policy
    if lowered == "random":
        return "random_seed0", make_random_policy(0)
    if lowered.startswith("random:"):
        seed = int(trimmed[len("random:") :])
        return f"random_seed{seed}", make_random_policy(seed)

    if lowered.startswith("dqn:"):
        ckpt = Path(trimmed[len("dqn:") :])
    elif lowered.endswith(".pt") or Path(trimmed).is_file():
        ckpt = Path(trimmed)
    else:
        raise ValueError(
            f"Unsupported policy spec {spec!r}. Use 'heuristic', 'random[:seed]', or a .pt checkpoint path."
        )

    label = f"{ckpt.parent.name}_{ckpt.stem}" if ckpt.parent.name else ckpt.stem
    agent = DQNAgent.load(ckpt, device=device)
    return label, agent


@dataclass(frozen=True, slots=True)
class TickRecord:
    """Single simulation tick trace including decoded observation, action, and optional Q/frame."""

    tick: int
    action: Action
    height: int
    velocity: int
    speed: float
    gap1: float
    bottom1: int
    gap2: float
    bottom2: int
    cleared_obstacles: int
    q_values: tuple[float, float, float] | None
    terminated: bool
    truncated: bool
    frame: np.ndarray | None = None


@dataclass(frozen=True)
class EpisodeTrace:
    """Complete deterministic rollout trace on a single course."""

    policy_label: str
    course_seed: int
    speed_multiplier: float
    survival_ticks: int
    truncated: bool
    cleared_obstacles: int
    distance: float
    crash_type: str | None
    prev_obstacle: str | None
    crash_tag: str | None
    ticks: tuple[TickRecord, ...]


@dataclass(frozen=True)
class MatchedDivergence:
    """Matched-seed outcome where two policies diverged in survival."""

    course_seed: int
    speed_multiplier: float
    a_survival: int
    b_survival: int
    delta_survival: int
    a_truncated: bool
    b_truncated: bool
    a_crash_tag: str | None
    b_crash_tag: str | None
    a_crash_pair: str | None
    b_crash_pair: str | None


def record_episode(
    policy: PolicyFn,
    course_seed: int,
    *,
    policy_label: str = "policy",
    speed_multiplier: float = 1.0,
    config: DinoConfig | None = None,
    course: Sequence[Obstacle] | None = None,
    capture_frames: bool = False,
) -> EpisodeTrace:
    """Record per-tick state, Q-values (if supported), and crash diagnostics on one course."""
    env = DinoEnv(config, render_mode="rgb_array" if capture_frames else None)
    records: list[TickRecord] = []
    tracker = CrashStateTracker()

    try:
        options: dict[str, Any] = {
            "course_seed": int(course_seed),
            "speed_multiplier": float(speed_multiplier),
        }
        if course is not None:
            options["course"] = course

        obs, _ = env.reset(seed=int(course_seed), options=options)
        q_fn = getattr(policy, "q_values", None)

        while True:
            decoded = _decode_obs_features(obs)
            q_vals: tuple[float, float, float] | None = None
            if callable(q_fn):
                raw_q = q_fn(obs)
                q_vals = (float(raw_q[0]), float(raw_q[1]), float(raw_q[2]))

            action = Action(int(policy(obs)))
            next_obs, _, terminated, truncated, info = env.step(int(action))
            frame = env.render() if capture_frames else None

            post_height, post_velocity = _decode_height_velocity(next_obs)
            cleared = int(info["cleared_obstacles"])
            crash_type = info["crash_type"]

            records.append(
                TickRecord(
                    tick=int(info["ticks"]),
                    action=action,
                    height=int(round(decoded["height"])),
                    velocity=int(round(decoded["velocity"])),
                    speed=decoded["speed"],
                    gap1=decoded["gap1"],
                    bottom1=int(round(decoded["bottom1"])),
                    gap2=decoded["gap2"],
                    bottom2=int(round(decoded["bottom2"])),
                    cleared_obstacles=cleared,
                    q_values=q_vals,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    frame=frame,
                )
            )

            if terminated:
                crash_tag = tracker.classify_terminal(
                    crash_type=crash_type,
                    height=post_height,
                    velocity=post_velocity,
                    last_action=action,
                )
                prev_obstacle = env._course[cleared - 1].kind if cleared > 0 else "none"
                return EpisodeTrace(
                    policy_label=policy_label,
                    course_seed=int(course_seed),
                    speed_multiplier=float(speed_multiplier),
                    survival_ticks=int(info["survival_ticks"]),
                    truncated=False,
                    cleared_obstacles=cleared,
                    distance=float(info["distance"]),
                    crash_type=crash_type,
                    prev_obstacle=prev_obstacle,
                    crash_tag=crash_tag,
                    ticks=tuple(records),
                )

            if truncated:
                return EpisodeTrace(
                    policy_label=policy_label,
                    course_seed=int(course_seed),
                    speed_multiplier=float(speed_multiplier),
                    survival_ticks=int(info["survival_ticks"]),
                    truncated=True,
                    cleared_obstacles=cleared,
                    distance=float(info["distance"]),
                    crash_type=None,
                    prev_obstacle=None,
                    crash_tag=None,
                    ticks=tuple(records),
                )

            tracker.update_alive(cleared=cleared, on_ground=(post_height == 0))
            obs = next_obs
    finally:
        env.close()


def _format_pair(ep: dict[str, Any]) -> str | None:
    if ep.get("crash_type") is None:
        return None
    return f"{ep.get('prev_obstacle', 'none')}->{ep['crash_type']}"


def find_matched_divergences(
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    *,
    min_gap: int = 10,
    crash_tag: str | None = None,
    top_k: int = 3,
) -> list[MatchedDivergence]:
    """Find matched-course seeds with large survival gaps between two evaluations."""
    eps_a = eval_a.get("episodes", [])
    eps_b = eval_b.get("episodes", [])
    if len(eps_a) != len(eps_b):
        raise ValueError("eval_a and eval_b must contain the same number of episodes")

    matches: list[MatchedDivergence] = []
    for ep_a, ep_b in zip(eps_a, eps_b, strict=True):
        if ep_a["course_seed"] != ep_b["course_seed"]:
            raise ValueError(
                f"Mismatched course seeds: {ep_a['course_seed']} vs {ep_b['course_seed']}"
            )
        delta = int(ep_a["survival_ticks"]) - int(ep_b["survival_ticks"])
        if abs(delta) < min_gap:
            continue
        if crash_tag is not None:
            loser = ep_b if delta >= 0 else ep_a
            if loser.get("crash_tag") != crash_tag:
                continue

        matches.append(
            MatchedDivergence(
                course_seed=int(ep_a["course_seed"]),
                speed_multiplier=float(ep_a["speed_multiplier"]),
                a_survival=int(ep_a["survival_ticks"]),
                b_survival=int(ep_b["survival_ticks"]),
                delta_survival=delta,
                a_truncated=bool(ep_a["truncated"]),
                b_truncated=bool(ep_b["truncated"]),
                a_crash_tag=ep_a.get("crash_tag"),
                b_crash_tag=ep_b.get("crash_tag"),
                a_crash_pair=_format_pair(ep_a),
                b_crash_pair=_format_pair(ep_b),
            )
        )

    matches.sort(
        key=lambda item: (item.a_truncated != item.b_truncated, abs(item.delta_survival)),
        reverse=True,
    )
    return matches[:top_k]


def format_crash_comparison_table(
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    label_a: str,
    label_b: str,
    *,
    top_pairs: int = 8,
) -> str:
    """Format side-by-side survival, crash-tag, and prev->crash breakdown tables."""
    col_w = 24
    lines = [
        f"{'Metric':<28} {label_a:>{col_w}} {label_b:>{col_w}}",
        "-" * (28 + 2 * (col_w + 1)),
        f"{'Mean survival ticks':<28} "
        f"{eval_a['mean_survival_ticks']:>11.1f} ± {eval_a['std_survival_ticks']:<10.1f} "
        f"{eval_b['mean_survival_ticks']:>11.1f} ± {eval_b['std_survival_ticks']:<10.1f}",
        f"{'Cap-reach rate':<28} {eval_a['cap_reach_rate']:>{col_w}.2%} {eval_b['cap_reach_rate']:>{col_w}.2%}",
        f"{'Mean cleared obstacles':<28} {eval_a['mean_cleared_obstacles']:>{col_w}.1f} {eval_b['mean_cleared_obstacles']:>{col_w}.1f}",
        "",
        "Crash tags:",
    ]

    tags_a = eval_a.get("crash_tag_counts", {})
    tags_b = eval_b.get("crash_tag_counts", {})
    for tag in CRASH_TAGS:
        lines.append(f"  {tag:<26} {tags_a.get(tag, 0):>{col_w}d} {tags_b.get(tag, 0):>{col_w}d}")

    pairs_a = eval_a.get("crash_counts_by_pair", {})
    pairs_b = eval_b.get("crash_counts_by_pair", {})
    all_pairs = sorted(
        set(pairs_a) | set(pairs_b),
        key=lambda pair: -(pairs_a.get(pair, 0) + pairs_b.get(pair, 0)),
    )[:top_pairs]
    if all_pairs:
        lines.append("")
        lines.append("Top (prev_obstacle -> crash_type):")
        for pair in all_pairs:
            lines.append(
                f"  {pair:<26} {pairs_a.get(pair, 0):>{col_w}d} {pairs_b.get(pair, 0):>{col_w}d}"
            )
    return "\n".join(lines)


def _focus_tick(trace_a: EpisodeTrace, trace_b: EpisodeTrace) -> int:
    crash_ticks = [
        len(trace.ticks)
        for trace in (trace_a, trace_b)
        if not trace.truncated and len(trace.ticks) > 0
    ]
    if crash_ticks:
        return min(crash_ticks)
    return max(1, min(len(trace_a.ticks), len(trace_b.ticks)))


def _format_q(q_vals: tuple[float, float, float] | None) -> str:
    if q_vals is None:
        return "n/a"
    return f"[{q_vals[0]:+.2f},{q_vals[1]:+.2f},{q_vals[2]:+.2f}]"


def _format_trace_cell(rec: TickRecord | None) -> str:
    if rec is None:
        return "ended"
    status = " CRASH" if rec.terminated else (" CAP" if rec.truncated else "")
    return (
        f"{rec.action.name:<4} h={rec.height:>2} v={rec.velocity:>3} "
        f"g1={rec.gap1:>5.1f}(b={rec.bottom1:>2}) Q={_format_q(rec.q_values)}{status}"
    )


def format_tick_window(
    trace_a: EpisodeTrace,
    trace_b: EpisodeTrace,
    *,
    window: int = 12,
) -> str:
    """Format a compact side-by-side tick trace leading up to the first crash."""
    t_focus = _focus_tick(trace_a, trace_b)
    start_tick = max(1, t_focus - max(1, window) + 1)

    header = (
        f"Seed {trace_a.course_seed} @ {trace_a.speed_multiplier:.2f}x | "
        f"{trace_a.policy_label}: {trace_a.survival_ticks} ({trace_a.crash_tag or 'CAP'}) vs "
        f"{trace_b.policy_label}: {trace_b.survival_ticks} ({trace_b.crash_tag or 'CAP'})"
    )
    lines = [
        header,
        f"{'Tick':>4} | {trace_a.policy_label:<46} | {trace_b.policy_label:<46}",
        "-" * 102,
    ]
    for tick in range(start_tick, t_focus + 1):
        rec_a = trace_a.ticks[tick - 1] if tick <= len(trace_a.ticks) else None
        rec_b = trace_b.ticks[tick - 1] if tick <= len(trace_b.ticks) else None
        lines.append(f"{tick:>4} | {_format_trace_cell(rec_a):<46} | {_format_trace_cell(rec_b):<46}")
    return "\n".join(lines)


def _summary_tag(trace: EpisodeTrace) -> str:
    if trace.truncated:
        return f"{trace.survival_ticks}t CAP"
    pair = f"{trace.prev_obstacle or 'none'}->{trace.crash_type}"
    return f"{trace.survival_ticks}t {trace.crash_tag} ({pair})"


def save_side_by_side_filmstrip(
    trace_a: EpisodeTrace,
    trace_b: EpisodeTrace,
    out_path: str | Path,
    *,
    num_frames: int = 6,
) -> Path:
    """Export a headless 2-row PNG filmstrip comparing both policies near the crash tick."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if not trace_a.ticks or not trace_b.ticks:
        raise ValueError("Both traces must contain at least one tick")

    t_focus = _focus_tick(trace_a, trace_b)
    start_tick = max(1, t_focus - max(num_frames - 1, 1) * 3)
    ticks = list(
        np.unique(np.round(np.linspace(start_tick, t_focus, num=num_frames)).astype(int))
    )
    while len(ticks) < num_frames:
        candidate = max(1, ticks[0] - 1)
        if candidate not in ticks:
            ticks.insert(0, candidate)
        else:
            break

    fig = Figure(figsize=(2.8 * len(ticks), 4.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, len(ticks), squeeze=False)

    for row_idx, trace in enumerate((trace_a, trace_b)):
        for col_idx, tick in enumerate(ticks):
            ax = axes[row_idx][col_idx]
            rec = trace.ticks[min(tick - 1, len(trace.ticks) - 1)]
            if rec.frame is None:
                raise ValueError("save_side_by_side_filmstrip requires capture_frames=True traces")
            ax.imshow(rec.frame)
            ax.set_xticks([])
            ax.set_yticks([])
            crashed_suffix = " [CRASH]" if rec.terminated else ""
            q_line = f"\nQ={_format_q(rec.q_values)}" if rec.q_values is not None else ""
            ax.set_title(f"t={rec.tick} {rec.action.name}{crashed_suffix}{q_line}", fontsize=8)
            if col_idx == 0:
                ax.set_ylabel(trace.policy_label, fontsize=9)

    fig.suptitle(
        f"Seed {trace_a.course_seed} @ {trace_a.speed_multiplier:.2f}x | "
        f"{trace_a.policy_label}: {_summary_tag(trace_a)}  vs  "
        f"{trace_b.policy_label}: {_summary_tag(trace_b)}",
        fontsize=10,
    )
    fig.tight_layout()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    return target


def save_side_by_side_gif(
    trace_a: EpisodeTrace,
    trace_b: EpisodeTrace,
    out_path: str | Path,
    *,
    window_before: int = 35,
    window_after: int = 15,
    fps: int = 15,
    scale: int = 2,
) -> Path:
    """Export a stacked looping GIF comparing both policies around the divergence crash."""
    if not trace_a.ticks or not trace_b.ticks:
        raise ValueError("Both traces must contain at least one tick")

    t_focus = _focus_tick(trace_a, trace_b)
    start_tick = max(1, t_focus - window_before)
    end_tick = min(max(len(trace_a.ticks), len(trace_b.ticks)), t_focus + window_after)

    sample_frame = trace_a.ticks[0].frame
    if sample_frame is None:
        raise ValueError("save_side_by_side_gif requires capture_frames=True traces")
    width = sample_frame.shape[1]
    divider = np.full((4, width, 3), (24, 24, 28), dtype=np.uint8)

    pil_frames: list[Image.Image] = []
    for tick in range(start_tick, end_tick + 1):
        frame_a = trace_a.ticks[min(tick - 1, len(trace_a.ticks) - 1)].frame
        frame_b = trace_b.ticks[min(tick - 1, len(trace_b.ticks) - 1)].frame
        if frame_a is None or frame_b is None:
            raise ValueError("save_side_by_side_gif requires capture_frames=True traces")
        stacked = np.vstack((frame_a, divider, frame_b))
        img = Image.fromarray(stacked)
        if scale > 1:
            img = img.resize(
                (stacked.shape[1] * scale, stacked.shape[0] * scale),
                resample=Image.Resampling.NEAREST,
            )
        pil_frames.append(img)

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        target,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(1, int(round(1000 / fps))),
        loop=0,
    )
    return target
