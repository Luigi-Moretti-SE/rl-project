"""Generate training screenshots, real gameplay showcases, and official matched-course replays."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from agents.dqn import DQNAgent
from agents.heuristic import timing_policy
from agents.replay import (
    EpisodeTrace,
    record_episode,
    save_side_by_side_filmstrip,
    save_side_by_side_gif,
)
from env.dino import Action, DinoEnv
from eval.suites import load_final_suites
from plot_results import CONFIG_COLORS, CONFIG_LABELS, CONFIG_ORDER, load_all_results


ACTION_NAMES = ("RUN", "JUMP", "DUCK")
ACTION_COLORS = ("#009E73", "#0072B2", "#D55E00")


def _new_figure(figsize: tuple[float, float], *, facecolor: str = "white") -> Figure:
    fig = Figure(figsize=figsize, dpi=200, facecolor=facecolor, constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def _save_figure(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    return path


def _fmt_q(q_vals: tuple[float, float, float] | None) -> str:
    if q_vals is None:
        return "Heuristic (rule-based)"
    return f"Q=[{q_vals[0]:+.1f}, {q_vals[1]:+.1f}, {q_vals[2]:+.1f}]"


def _rollout_with_obstacles(
    policy: Any,
    course_seed: int,
    course: tuple[Any, ...],
    *,
    speed_multiplier: float = 1.0,
) -> list[dict[str, Any]]:
    """Roll out one episode while capturing frames, Q-values, and next-obstacle kinds."""
    env = DinoEnv(render_mode="rgb_array")
    steps: list[dict[str, Any]] = []
    try:
        obs, _ = env.reset(
            seed=course_seed,
            options={"course_seed": course_seed, "speed_multiplier": speed_multiplier, "course": course},
        )
        q_fn = getattr(policy, "q_values", None)
        while True:
            idx_next = env._next
            next_obs_obj = env._course[idx_next] if idx_next < len(env._course) else None
            second_obs_obj = env._course[idx_next + 1] if (idx_next + 1) < len(env._course) else None
            pre_height = env._height
            pre_vel = env._velocity
            pre_dist = env._distance
            pre_speed = env._speed
            q_vals = tuple(float(v) for v in q_fn(obs)) if callable(q_fn) else None

            action = Action(int(policy(obs)))
            next_obs, _, terminated, truncated, info = env.step(int(action))
            frame = env.render()
            gap1 = (next_obs_obj.x - pre_dist - 19) if next_obs_obj is not None else 999.0
            steps.append(
                {
                    "tick": int(info["ticks"]),
                    "action": action,
                    "pre_height": int(pre_height),
                    "pre_vel": int(pre_vel),
                    "speed": float(pre_speed),
                    "gap1": float(gap1),
                    "obs1_kind": next_obs_obj.kind if next_obs_obj is not None else "none",
                    "obs2_kind": second_obs_obj.kind if second_obs_obj is not None else "none",
                    "cleared": int(info["cleared_obstacles"]),
                    "crash_type": info["crash_type"],
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "q_values": q_vals,
                    "frame": frame,
                }
            )
            if terminated or truncated:
                break
            obs = next_obs
    finally:
        env.close()
    return steps


def generate_training_stage_progression(out_dir: Path) -> Path:
    """Compare Step 0, Step 50k pilot, Step 300k Nominal, and Step 300k Varied on frozen seed 3000."""
    suites = load_final_suites()
    nom_suite = suites["held_out_nominal"]
    course_seed = nom_suite.seeds[0]
    course = nom_suite.courses[0]

    stages: list[tuple[str, Any]] = [
        ("Step 0\n(Untrained)", DQNAgent(seed=0)),
        ("Step 50k\n(Pilot)", DQNAgent.load("checkpoints/pilot/dqn_nominal_seed0/best.pt")),
        ("Step 300k\n(Nominal)", DQNAgent.load("checkpoints/dqn_nominal_seed0/best.pt")),
        ("Step 300k\n(Varied)", DQNAgent.load("checkpoints/dqn_varied_seed0/best.pt")),
    ]

    traces = [
        record_episode(pol, course_seed, policy_label=lbl, speed_multiplier=1.0, course=course, capture_frames=True)
        for lbl, pol in stages
    ]

    n_cols = 5
    fig = _new_figure((14.5, 9.2))
    axes = fig.subplots(len(traces), n_cols, squeeze=False)

    for r_idx, trace in enumerate(traces):
        total = len(trace.ticks)
        if not trace.truncated:
            end_t = total
            start_t = max(1, end_t - (n_cols - 1) * 4)
            ticks = list(np.unique(np.round(np.linspace(start_t, end_t, num=n_cols)).astype(int)))
        else:
            ticks = [24, 52, 95, 160, 240]
        while len(ticks) < n_cols:
            ticks.insert(0, max(1, ticks[0] - 1))
        ticks = ticks[:n_cols]

        outcome_str = "CAP (1500t)" if trace.truncated else f"CRASH @ t={trace.survival_ticks} ({trace.crash_type})"
        for c_idx, t in enumerate(ticks):
            ax = axes[r_idx][c_idx]
            rec = trace.ticks[min(t - 1, total - 1)]
            ax.imshow(rec.frame, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            badge = " [CRASH]" if rec.terminated else ""
            ax.set_title(
                f"t={rec.tick} | {rec.action.name}{badge} | clr={rec.cleared_obstacles}\n{_fmt_q(rec.q_values)}",
                fontsize=7.6,
                color="#B00020" if rec.terminated else "#111111",
                fontweight="bold" if rec.terminated else "normal",
            )
            if c_idx == 0:
                ax.set_ylabel(f"{trace.policy_label}\n{outcome_str}", fontsize=7.8, fontweight="bold")

    fig.suptitle(
        f"Training Progression on Official Held-Out Nominal Course (Seed {course_seed}, 1.00x Speed)",
        fontsize=12.5,
        fontweight="bold",
    )
    return _save_figure(fig, out_dir / "01_training_stage_progression.png")


def generate_training_dashboard_telemetry(out_dir: Path) -> Path:
    """Create composite training telemetry dashboard: dev curves, Q/action stats, wall-time table."""
    data = load_all_results()
    suites = load_final_suites()
    sample_courses = list(zip(suites["held_out_nominal"].seeds[:5], suites["held_out_nominal"].courses[:5]))

    stages = [
        ("Step 0", DQNAgent(seed=0)),
        ("Step 50k", DQNAgent.load("checkpoints/pilot/dqn_nominal_seed0/best.pt")),
        ("300k Nom", DQNAgent.load("checkpoints/dqn_nominal_seed0/best.pt")),
        ("300k Var", DQNAgent.load("checkpoints/dqn_varied_seed0/best.pt")),
    ]

    action_pcts: list[list[float]] = []
    q_margins: list[float] = []
    for _, pol in stages:
        counts = [0, 0, 0]
        margins: list[float] = []
        for s_id, crs in sample_courses:
            tr = record_episode(pol, s_id, course=crs, capture_frames=False)
            for rec in tr.ticks[:300]:
                counts[int(rec.action)] += 1
                if rec.q_values is not None:
                    sq = sorted(rec.q_values, reverse=True)
                    margins.append(sq[0] - sq[1])
        tot = max(1, sum(counts))
        action_pcts.append([100.0 * c / tot for c in counts])
        q_margins.append(float(np.mean(margins)) if margins else 0.0)

    fig = _new_figure((13.6, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    ax_top = fig.add_subplot(gs[0, :])
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_br = fig.add_subplot(gs[1, 1])

    seeds = data["seeds"]
    for key in CONFIG_ORDER:
        steps = [c["step"] / 1000.0 for c in data["dev"][key][seeds[0]]["checkpoints"]]
        mat = np.array([[c["mean_survival_ticks"] for c in data["dev"][key][s]["checkpoints"]] for s in seeds], dtype=float)
        mean_c = np.mean(mat, axis=0)
        std_c = np.std(mat, axis=0, ddof=1)
        color = CONFIG_COLORS[key]
        ax_top.plot(steps, mean_c, color=color, linewidth=2.4, label=CONFIG_LABELS[key])
        ax_top.fill_between(steps, np.maximum(0.0, mean_c - std_c), mean_c + std_c, color=color, alpha=0.14)

    for x_mark, lbl in ((0, "0k"), (50, "50k Pilot"), (275, "275k Peak"), (300, "300k End")):
        ax_top.axvline(x_mark, color="#666666", linestyle=":", linewidth=1.0)
        ax_top.text(x_mark + 2, 1020, lbl, fontsize=8, color="#444444")
    ax_top.set_title("Training Convergence on Frozen 50-Course Dev Suite (Seeds 0–4 Mean ± Std)", fontweight="bold")
    ax_top.set_xlabel("Environment Ticks (thousands)")
    ax_top.set_ylabel("Dev Mean Survival Ticks")
    ax_top.set_xlim(0, 305)
    ax_top.set_ylim(0, 1260)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.grid(True, linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper center", ncol=4, fontsize=8.5, frameon=True)

    x_st = np.arange(len(stages), dtype=float)
    bottoms = np.zeros(len(stages), dtype=float)
    for a_idx, (a_name, a_col) in enumerate(zip(ACTION_NAMES, ACTION_COLORS)):
        vals = np.array([row[a_idx] for row in action_pcts], dtype=float)
        ax_bl.bar(x_st, vals, bottom=bottoms, width=0.52, color=a_col, alpha=0.88, label=a_name)
        for j, v in enumerate(vals):
            if v >= 7.0:
                ax_bl.text(x_st[j], bottoms[j] + v / 2.0, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottoms += vals
    for j, m_q in enumerate(q_margins):
        ax_bl.text(x_st[j], 102.0, f"ΔQ={m_q:.2f}", ha="center", va="bottom", fontsize=7.8, color="#222222")
    ax_bl.set_xticks(x_st)
    ax_bl.set_xticklabels([s[0] for s in stages])
    ax_bl.set_ylim(0, 126)
    ax_bl.set_ylabel("Action Share (%)")
    ax_bl.set_title("Action Distribution & Mean Q-Margin (ΔQ = Q1 - Q2)", fontweight="bold")
    ax_bl.spines["top"].set_visible(False)
    ax_bl.spines["right"].set_visible(False)
    ax_bl.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=True)

    ax_br.axis("off")
    col_labels = ["Config", "Peak Dev", "Best Step\n(Range)", "Mean Wall\nTime", "Throughput\n(sps)"]
    rows = []
    for key in CONFIG_ORDER:
        pks, b_steps, wts, sps_l = [], [], [], []
        for s in seeds:
            dlog = data["dev"][key][s]
            best_c = max(dlog["checkpoints"], key=lambda c: c["mean_survival_ticks"])
            pks.append(best_c["mean_survival_ticks"])
            b_steps.append(best_c["step"] // 1000)
            wts.append(dlog["wall_time_sec"])
            sps_l.append(dlog["throughput_sps"])
        rows.append([
            CONFIG_LABELS[key],
            f"{np.mean(pks):.1f} ± {np.std(pks, ddof=1):.1f}",
            f"{min(b_steps)}k–{max(b_steps)}k",
            f"{np.mean(wts):.1f}s",
            f"{np.mean(sps_l):.0f}",
        ])
    tbl = ax_br.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 2.0)
    for (r_i, _c_i), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#222A35")
            cell.set_text_props(color="white", fontweight="bold")
        elif r_i % 2 == 1:
            cell.set_facecolor("#F4F6F9")
    ax_br.set_title("Official 300k Training Telemetry (5 Seeds Each)", fontweight="bold", pad=10)

    fig.suptitle("Training Telemetry Dashboard (DQN & PPO across 6,000,000 Total Environment Ticks)", fontsize=12.5, fontweight="bold")
    return _save_figure(fig, out_dir / "02_training_dashboard_telemetry.png")


def generate_training_cli_snapshot(out_dir: Path) -> Path:
    """Capture a real short train_dqn.py stdout run + official 300k log lines into a terminal screenshot."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cmd = [
            sys.executable,
            "train_dqn.py",
            "--regime", "nominal",
            "--seed", "99",
            "--total-timesteps", "4000",
            "--eval-interval", "2000",
            "--dev-episodes", "5",
            "--output-dir", str(tmp_path / "runs"),
            "--checkpoint-dir", str(tmp_path / "ckpts"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        live_lines = [ln.strip().replace(str(tmp_path), "<tmp>") for ln in proc.stdout.splitlines() if ln.strip()]

    with Path("results/dev/dqn_nominal_seed0_dev.json").open("r", encoding="utf-8") as fh:
        dqn0 = json.load(fh)
    with Path("results/dev/ppo_varied_seed0_dev.json").open("r", encoding="utf-8") as fh:
        ppo0 = json.load(fh)

    best_dqn = max(dqn0["checkpoints"], key=lambda c: c["mean_survival_ticks"])
    best_ppo = max(ppo0["checkpoints"], key=lambda c: c["mean_survival_ticks"])
    dqn_steps = {0, 50000, 150000, 225000, 275000, 300000, int(best_dqn["step"])}
    ppo_steps = {0, 50000, 150000, 250000, 300000, int(best_ppo["step"])}

    dqn_tail = [
        f"[dqn_nominal_seed0] step={c['step']:>6}/300000 dev={c['mean_survival_ticks']:>6.1f}±{c['std_survival_ticks']:<5.1f} "
        f"cap={c['cap_reach_rate']:.2f} cleared={c['mean_cleared_obstacles']:>4.1f} wall={c['wall_time_sec']:>5.1f}s"
        + ("  <-- BEST" if c["step"] == best_dqn["step"] else "")
        for c in dqn0["checkpoints"]
        if c["step"] in dqn_steps
    ]
    ppo_tail = [
        f"[ppo_varied_seed0]  step={c['step']:>6}/300000 dev={c['mean_survival_ticks']:>6.1f}±{c['std_survival_ticks']:<5.1f} "
        f"cap={c['cap_reach_rate']:.2f} cleared={c['mean_cleared_obstacles']:>4.1f} wall={c['wall_time_sec']:>5.1f}s"
        + ("  <-- BEST" if c["step"] == best_ppo["step"] else "")
        for c in ppo0["checkpoints"]
        if c["step"] in ppo_steps
    ]

    terminal_lines = [
        "PS ...\\rl-project> .\\.venv\\Scripts\\python train_dqn.py --regime nominal --seed 99 --total-timesteps 4000 --eval-interval 2000 --dev-episodes 5",
        *live_lines,
        "",
        "# Official 300k Checkpoint Progression (results/dev/dqn_nominal_seed0_dev.json & ppo_varied_seed0_dev.json)",
        *dqn_tail,
        f"Saved best={dqn0['best_checkpoint']} (peak={best_dqn['mean_survival_ticks']:.1f} @ {best_dqn['step']//1000}k) | throughput={dqn0['throughput_sps']:.1f} sps",
        "---",
        *ppo_tail,
        f"Saved best={ppo0['best_checkpoint']} (peak={best_ppo['mean_survival_ticks']:.1f} @ {best_ppo['step']//1000}k) | throughput={ppo0['throughput_sps']:.1f} sps",
    ]

    fig = _new_figure((14.4, 7.0), facecolor="#11161D")
    ax = fig.subplots()
    ax.set_facecolor("#11161D")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#2D3643")

    ax.text(0.015, 0.965, "●  ●  ●    RL Training Console — Live Capture & Official 300k Logs", color="#8B949E", fontsize=9.5, family="monospace", va="top", transform=ax.transAxes)
    y_cursor = 0.905
    line_step = 0.041
    for line in terminal_lines:
        color = "#E6EDF3"
        if line.startswith("PS "):
            color = "#79C0FF"
        elif line.startswith("#") or line.startswith("---"):
            color = "#8B949E"
        elif "<-- BEST" in line or "Saved" in line:
            color = "#56D364"
        ax.text(0.015, y_cursor, line, color=color, fontsize=8.0, family="monospace", va="top", transform=ax.transAxes)
        y_cursor -= line_step

    return _save_figure(fig, out_dir / "03_training_cli_snapshot.png")


def generate_gameplay_maneuvers_showcase(out_dir: Path) -> Path:
    """Capture 6 real gameplay screenshots covering all 5 hazards + mid-air fast-fall."""
    suites = load_final_suites()
    nom_suite = suites["held_out_nominal"]
    dn0 = DQNAgent.load("checkpoints/dqn_nominal_seed0/best.pt")
    dv0 = DQNAgent.load("checkpoints/dqn_varied_seed0/best.pt")

    candidates: dict[str, dict[str, Any] | None] = {
        "jump_rock": None,
        "jump_thorn": None,
        "jump_skimmer": None,
        "duck_glider": None,
        "run_soarer": None,
        "fast_fall": None,
    }

    for pol_name, pol in (("DQN Nom s0", dn0), ("DQN Var s0", dv0)):
        for c_seed, crs in zip(nom_suite.seeds[:15], nom_suite.courses[:15]):
            if all(v is not None for v in candidates.values()):
                break
            steps = _rollout_with_obstacles(pol, c_seed, crs, speed_multiplier=1.0)
            for st in steps:
                if st["terminated"]:
                    continue
                kind = st["obs1_kind"]
                gap = st["gap1"]
                h = st["pre_height"]
                act = st["action"]
                meta = {**st, "course_seed": c_seed, "policy_name": pol_name}
                if candidates["jump_rock"] is None and kind == "rock" and h >= 14 and -22 <= gap <= 25:
                    candidates["jump_rock"] = meta
                elif candidates["jump_thorn"] is None and kind == "thorn" and h >= 18 and -20 <= gap <= 25:
                    candidates["jump_thorn"] = meta
                elif candidates["jump_skimmer"] is None and kind == "skimmer" and h >= 14 and -20 <= gap <= 25:
                    candidates["jump_skimmer"] = meta
                elif candidates["duck_glider"] is None and kind == "glider" and h == 0 and act == Action.DUCK and -25 <= gap <= 25:
                    candidates["duck_glider"] = meta
                elif candidates["run_soarer"] is None and kind == "soarer" and h == 0 and act == Action.RUN and -25 <= gap <= 25:
                    candidates["run_soarer"] = meta
                elif candidates["fast_fall"] is None and h >= 8 and act == Action.DUCK and -10 <= gap <= 85:
                    candidates["fast_fall"] = meta

    panels = [
        ("jump_rock", "1. Jumping Over Rock (Ground Hazard)"),
        ("jump_thorn", "2. Jumping Over Thorn (Tall Ground Hazard)"),
        ("jump_skimmer", "3. Jumping Over Skimmer (Low Flyer)"),
        ("duck_glider", "4. Ducking Under Glider (Mid Flyer)"),
        ("run_soarer", "5. Running Under Soarer (High Flyer)"),
        ("fast_fall", "6. Mid-Air Fast-Fall (DUCK While Airborne)"),
    ]

    fig = _new_figure((14.2, 8.6))
    gs = fig.add_gridspec(4, 3, height_ratios=[3.2, 1.0, 3.2, 1.0])

    for p_idx, (key, title) in enumerate(panels):
        row_block = (p_idx // 3) * 2
        col = p_idx % 3
        ax_img = fig.add_subplot(gs[row_block, col])
        ax_q = fig.add_subplot(gs[row_block + 1, col])
        st = candidates[key]
        if st is None:
            ax_img.text(0.5, 0.5, f"Missing {key}", ha="center", va="center")
            ax_q.axis("off")
            continue

        ax_img.imshow(st["frame"], interpolation="nearest")
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_title(
            f"{title}\n{st['policy_name']} | Seed {st['course_seed']} t={st['tick']} | "
            f"{st['action'].name} (h={st['pre_height']}, spd={st['speed']:.1f})",
            fontsize=8.6,
            fontweight="bold",
        )

        q_vals = st["q_values"]
        q_arr = np.array(q_vals, dtype=float)
        bars = ax_q.barh(ACTION_NAMES, q_arr, color=ACTION_COLORS, alpha=0.85)
        best_a = int(np.argmax(q_arr))
        bars[best_a].set_edgecolor("#111111")
        bars[best_a].set_linewidth(1.5)
        ax_q.axvline(0.0, color="#888888", linewidth=0.8)
        ax_q.set_xlabel("Q-value", fontsize=7.5)
        ax_q.tick_params(axis="both", labelsize=7.5)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)

    fig.suptitle("Real Simulator Gameplay Showcase — All 5 Obstacle Types & Fast-Fall Control", fontsize=12.8, fontweight="bold")
    return _save_figure(fig, out_dir / "01_gameplay_maneuvers_showcase.png")


def _save_zoomed_crash_shot(
    trace_a: EpisodeTrace,
    trace_b: EpisodeTrace,
    out_path: Path,
    *,
    headline: str,
) -> Path:
    """Save a zoomed comparison screenshot at the divergence crash tick with Q-values."""
    crash_tick = min(
        [len(tr.ticks) for tr in (trace_a, trace_b) if not tr.truncated] or [min(len(trace_a.ticks), len(trace_b.ticks))]
    )
    rec_a = trace_a.ticks[min(crash_tick - 1, len(trace_a.ticks) - 1)]
    rec_b = trace_b.ticks[min(crash_tick - 1, len(trace_b.ticks) - 1)]

    fig = _new_figure((12.0, 5.2))
    axes = fig.subplots(1, 2)
    for ax, trace, rec in zip(axes, (trace_a, trace_b), (rec_a, rec_b)):
        ax.imshow(rec.frame, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        status = f"CRASH: {trace.crash_tag} ({trace.prev_obstacle}->{trace.crash_type})" if rec.terminated else (
            f"ALIVE @ t={rec.tick} -> {'CAP 1500t' if trace.truncated else f'survives to {trace.survival_ticks}t'}"
        )
        ax.set_title(
            f"{trace.policy_label}\n{status}\n"
            f"action={rec.action.name} | h={rec.height}, v={rec.velocity}, spd={rec.speed:.2f} | {_fmt_q(rec.q_values)}",
            fontsize=8.5,
            color="#B00020" if rec.terminated else "#006644",
            fontweight="bold",
        )

    fig.suptitle(headline, fontsize=11.5, fontweight="bold")
    return _save_figure(fig, out_path)


def _find_best_seed_idx(
    eval_a: dict[str, Any],
    eval_b: dict[str, Any],
    *,
    crash_tag: str | None = None,
    require_held_out_pair: bool = False,
) -> int:
    held_out = {("rock", "glider"), ("thorn", "rock"), ("skimmer", "thorn"), ("glider", "soarer")}
    best_idx = -1
    best_gap = -1
    for i, (ep_a, ep_b) in enumerate(zip(eval_a["episodes"], eval_b["episodes"])):
        gap = int(ep_a["survival_ticks"]) - int(ep_b["survival_ticks"])
        if gap <= 0:
            continue
        if crash_tag is not None and ep_b.get("crash_tag") != crash_tag:
            continue
        if require_held_out_pair and (ep_b.get("prev_obstacle"), ep_b.get("crash_type")) not in held_out:
            continue
        if gap > best_gap:
            best_gap = gap
            best_idx = i
    if best_idx < 0:
        raise RuntimeError("No matching divergence found for replay scenario")
    return best_idx


def generate_official_replays(out_dir: Path) -> list[dict[str, Any]]:
    """Export 4 matched-course replays (PNG filmstrip + GIF + crash screenshot) on frozen suites."""
    suites = load_final_suites()

    def load_eval(name: str) -> dict[str, Any]:
        with Path(f"results/eval/{name}_eval.json").open("r", encoding="utf-8") as fh:
            return json.load(fh)["suites"]

    h_eval = load_eval("heuristic_none_seed0")
    dn0_eval = load_eval("dqn_nominal_seed0")
    dv0_eval = load_eval("dqn_varied_seed0")
    dv1_eval = load_eval("dqn_varied_seed1")

    dn0 = DQNAgent.load("checkpoints/dqn_nominal_seed0/best.pt")
    dv0 = DQNAgent.load("checkpoints/dqn_varied_seed0/best.pt")
    dv1 = DQNAgent.load("checkpoints/dqn_varied_seed1/best.pt")

    specs = [
        {
            "id": "replay_01_speed125_varied_vs_nominal",
            "shot": "shot_01_speed125_crash.png",
            "suite_name": "speed_1.25x",
            "label_a": "dqn_varied_seed0",
            "pol_a": dv0,
            "eval_a": dv0_eval["speed_1.25x"],
            "label_b": "dqn_nominal_seed0",
            "pol_b": dn0,
            "eval_b": dn0_eval["speed_1.25x"],
            "crash_tag": "late_jump",
            "require_ho": False,
            "headline": "Speed 1.25x Replay: Varied DQN Survives Where Nominal DQN Crashes (late_jump)",
        },
        {
            "id": "replay_02_soarer_varied_vs_nominal",
            "shot": "shot_02_soarer_crash.png",
            "suite_name": "held_out_nominal",
            "label_a": "dqn_nominal_seed0",
            "pol_a": dn0,
            "eval_a": dn0_eval["held_out_nominal"],
            "label_b": "dqn_varied_seed1",
            "pol_b": dv1,
            "eval_b": dv1_eval["held_out_nominal"],
            "crash_tag": "jumped_into_soarer",
            "require_ho": False,
            "headline": "Preventive-Jump Tradeoff: Varied DQN Jumps Into Soarer While Nominal Runs Under",
        },
        {
            "id": "replay_03_held_out_sequence_crash",
            "shot": "shot_03_sequence_crash.png",
            "suite_name": "held_out_sequences",
            "label_a": "timing_policy",
            "pol_a": timing_policy,
            "eval_a": h_eval["held_out_sequences"],
            "label_b": "dqn_varied_seed0",
            "pol_b": dv0,
            "eval_b": dv0_eval["held_out_sequences"],
            "crash_tag": "second_obstacle_landing",
            "require_ho": True,
            "headline": "Held-Out Sequence Gap: DQN Crashes on Unseen (rock->glider) Transition",
        },
        {
            "id": "replay_04_rl_vs_heuristic",
            "shot": "shot_04_rl_vs_heuristic.png",
            "suite_name": "held_out_nominal",
            "label_a": "dqn_nominal_seed0",
            "pol_a": dn0,
            "eval_a": dn0_eval["held_out_nominal"],
            "label_b": "timing_policy",
            "pol_b": timing_policy,
            "eval_b": h_eval["held_out_nominal"],
            "crash_tag": "late_jump",
            "require_ho": False,
            "headline": "Learned Policy vs. Baseline: DQN Reaches 1,500t Cap While Heuristic Crashes on Thorn",
        },
    ]

    summary_items: list[dict[str, Any]] = []
    for sp in specs:
        suite = suites[sp["suite_name"]]
        idx = _find_best_seed_idx(
            sp["eval_a"],
            sp["eval_b"],
            crash_tag=sp["crash_tag"],
            require_held_out_pair=sp["require_ho"],
        )
        c_seed = suite.seeds[idx]
        course = suite.courses[idx]

        trace_a = record_episode(
            sp["pol_a"],
            c_seed,
            policy_label=sp["label_a"],
            speed_multiplier=suite.speed_multiplier,
            config=suite.config,
            course=course,
            capture_frames=True,
        )
        trace_b = record_episode(
            sp["pol_b"],
            c_seed,
            policy_label=sp["label_b"],
            speed_multiplier=suite.speed_multiplier,
            config=suite.config,
            course=course,
            capture_frames=True,
        )

        png_path = save_side_by_side_filmstrip(trace_a, trace_b, out_dir / f"{sp['id']}.png")
        gif_path = save_side_by_side_gif(trace_a, trace_b, out_dir / f"{sp['id']}.gif")
        shot_path = _save_zoomed_crash_shot(
            trace_a,
            trace_b,
            out_dir / sp["shot"],
            headline=f"{sp['headline']} (Seed {c_seed} @ {suite.speed_multiplier:.2f}x)",
        )
        summary_items.append(
            {
                "id": sp["id"],
                "suite": sp["suite_name"],
                "course_seed": c_seed,
                "speed_multiplier": suite.speed_multiplier,
                "policy_a": sp["label_a"],
                "survival_a": trace_a.survival_ticks,
                "truncated_a": trace_a.truncated,
                "policy_b": sp["label_b"],
                "survival_b": trace_b.survival_ticks,
                "crash_tag_b": trace_b.crash_tag,
                "crash_pair_b": f"{trace_b.prev_obstacle}->{trace_b.crash_type}",
                "filmstrip_png": str(png_path),
                "animation_gif": str(gif_path),
                "crash_screenshot_png": str(shot_path),
            }
        )

    with (out_dir / "replays_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_items, fh, indent=2)
    return summary_items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = args.out_dir / "training_screenshots"
    gameplay_dir = args.out_dir / "gameplay"

    p1 = generate_training_stage_progression(train_dir)
    p2 = generate_training_dashboard_telemetry(train_dir)
    p3 = generate_training_cli_snapshot(train_dir)
    print(f"Generated training screenshots: {p1.name}, {p2.name}, {p3.name}")

    g1 = generate_gameplay_maneuvers_showcase(gameplay_dir)
    replays = generate_official_replays(gameplay_dir)
    print(f"Generated gameplay showcase {g1.name} + {len(replays)} official matched-course replays")


if __name__ == "__main__":
    main()
