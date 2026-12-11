"""Generate final analytical plots, summary JSON tables, and SUMMARY.md from dev/eval logs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np

from agents.base import make_random_policy
from agents.heuristic import timing_policy
from eval.harness import evaluate_dev_checkpoint
from eval.suites import FINAL_SUITES, load_dev_suite
from splits import MANIFEST_PATH


CONFIG_ORDER: tuple[tuple[str, str], ...] = (
    ("dqn", "nominal"),
    ("dqn", "varied"),
    ("ppo", "nominal"),
    ("ppo", "varied"),
)

CONFIG_LABELS: dict[tuple[str, str], str] = {
    ("dqn", "nominal"): "DQN Nominal",
    ("dqn", "varied"): "DQN Varied",
    ("ppo", "nominal"): "PPO Nominal",
    ("ppo", "varied"): "PPO Varied",
}

CONFIG_COLORS: dict[tuple[str, str], str] = {
    ("dqn", "nominal"): "#0072B2",
    ("dqn", "varied"): "#D55E00",
    ("ppo", "nominal"): "#009E73",
    ("ppo", "varied"): "#CC79A7",
}

BASELINE_COLORS: dict[str, str] = {
    "heuristic": "#222222",
    "random": "#7F7F7F",
}

SUITE_LABELS: dict[str, str] = {
    "held_out_nominal": "Held-out Nominal (1.00x)",
    "speed_1.15x": "Speed 1.15x",
    "speed_1.25x": "Speed 1.25x",
    "held_out_sequences": "Held-out Sequences (1.00x)",
}

OBSTACLE_ORDER: tuple[str, ...] = ("rock", "thorn", "skimmer", "glider", "soarer")

HELD_OUT_PAIRS: tuple[tuple[str, str], ...] = (
    ("rock", "glider"),
    ("thorn", "rock"),
    ("skimmer", "thorn"),
    ("glider", "soarer"),
)

OUTCOME_CATEGORIES: tuple[str, ...] = (
    "survived_to_cap",
    "late_jump",
    "missed_duck",
    "jumped_into_soarer",
    "second_obstacle_landing",
    "other_collision",
)

OUTCOME_LABELS: dict[str, str] = {
    "survived_to_cap": "Survived to Cap (1500t)",
    "late_jump": "Late Jump",
    "missed_duck": "Missed Duck",
    "jumped_into_soarer": "Jumped into Soarer",
    "second_obstacle_landing": "2nd Obstacle Landing",
    "other_collision": "Other Collision",
}

OUTCOME_COLORS: dict[str, str] = {
    "survived_to_cap": "#2CA02C",
    "late_jump": "#E69F00",
    "missed_duck": "#56B4E9",
    "jumped_into_soarer": "#D55E00",
    "second_obstacle_landing": "#CC79A7",
    "other_collision": "#7F7F7F",
}

SEED_COLORS: tuple[str, ...] = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")


def _new_figure(figsize: tuple[float, float]) -> Figure:
    fig = Figure(figsize=figsize, dpi=200, constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def _save_figure(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


def _style_ax(ax: Any, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, linewidth=0.8)
    ax.set_axisbelow(True)


def _mean_std(values: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def load_all_results(
    *,
    dev_dir: Path = Path("results/dev"),
    eval_dir: Path = Path("results/eval"),
    tune_dir: Path = Path("runs/dqn_tune"),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """Load official dev logs, eval logs, baselines, and optional DQN tuning logs."""
    dev_logs: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    eval_logs: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)

    for algo, regime in CONFIG_ORDER:
        for seed in seeds:
            dev_path = dev_dir / f"{algo}_{regime}_seed{seed}_dev.json"
            if not dev_path.is_file():
                raise FileNotFoundError(f"Missing dev log: {dev_path}")
            with dev_path.open("r", encoding="utf-8") as fh:
                dev_logs[(algo, regime)][seed] = json.load(fh)

            eval_path = eval_dir / f"{algo}_{regime}_seed{seed}_eval.json"
            if not eval_path.is_file():
                raise FileNotFoundError(f"Missing eval log: {eval_path}")
            with eval_path.open("r", encoding="utf-8") as fh:
                eval_logs[(algo, regime)][seed] = json.load(fh)

    baselines: dict[str, dict[str, Any]] = {}
    for name, fname in (
        ("heuristic", "heuristic_none_seed0_eval.json"),
        ("random", "random_none_seed0_eval.json"),
    ):
        path = eval_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing baseline eval log: {path}")
        with path.open("r", encoding="utf-8") as fh:
            baselines[name] = json.load(fh)

    tune_logs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    if tune_dir.is_dir():
        for variant in ("base", "polyak_3e4", "polyak_1e4"):
            for regime in ("nominal", "varied"):
                p = tune_dir / variant / f"dqn_{regime}_seed5_dev.json"
                if p.is_file():
                    with p.open("r", encoding="utf-8") as fh:
                        tune_logs[variant][regime] = json.load(fh)

    dev_baselines: dict[str, dict[str, Any]] = {}
    if MANIFEST_PATH.is_file():
        dev_suite = load_dev_suite(MANIFEST_PATH)
        dev_baselines["heuristic"] = evaluate_dev_checkpoint(
            timing_policy, step=0, wall_time_sec=0.0, suite=dev_suite
        )
        dev_baselines["random"] = evaluate_dev_checkpoint(
            make_random_policy(0), step=0, wall_time_sec=0.0, suite=dev_suite
        )

    return {
        "dev": dict(dev_logs),
        "eval": dict(eval_logs),
        "baselines": baselines,
        "tune": dict(tune_logs),
        "dev_baselines": dev_baselines,
        "seeds": list(seeds),
    }


def compute_summary_tables(data: dict[str, Any]) -> dict[str, Any]:
    """Compute structured per-config, per-seed, crash-tag, and transition summary stats."""
    seeds: list[int] = data["seeds"]
    configs_summary: dict[str, Any] = {}

    for key in CONFIG_ORDER:
        algo, regime = key
        cfg_id = f"{algo}_{regime}"
        seed_evals = data["eval"][key]
        seed_devs = data["dev"][key]

        suite_stats: dict[str, Any] = {}
        for suite_name in FINAL_SUITES:
            means = [float(seed_evals[s]["suites"][suite_name]["mean_survival_ticks"]) for s in seeds]
            caps = [float(seed_evals[s]["suites"][suite_name]["cap_reach_rate"]) for s in seeds]
            cleared = [float(seed_evals[s]["suites"][suite_name]["mean_cleared_obstacles"]) for s in seeds]

            m_surv, s_surv = _mean_std(means)
            m_cap, s_cap = _mean_std(caps)
            m_clr, s_clr = _mean_std(cleared)

            tag_totals: dict[str, int] = {cat: 0 for cat in OUTCOME_CATEGORIES}
            for s in seeds:
                suite_obj = seed_evals[s]["suites"][suite_name]
                for ep in suite_obj["episodes"]:
                    if ep["truncated"]:
                        tag_totals["survived_to_cap"] += 1
                    else:
                        tag = ep["crash_tag"] or "other_collision"
                        tag_totals[tag] = tag_totals.get(tag, 0) + 1

            entry: dict[str, Any] = {
                "mean_survival_ticks": m_surv,
                "std_survival_ticks": s_surv,
                "per_seed_means": {str(s): float(seed_evals[s]["suites"][suite_name]["mean_survival_ticks"]) for s in seeds},
                "mean_cap_reach_rate": m_cap,
                "std_cap_reach_rate": s_cap,
                "mean_cleared_obstacles": m_clr,
                "std_cleared_obstacles": s_clr,
                "outcome_counts_pooled_250": tag_totals,
            }

            if suite_name == "held_out_sequences":
                ho_rates = [
                    float(seed_evals[s]["suites"][suite_name]["transition_outcomes"]["held_out"]["crash_rate"])
                    for s in seeds
                ]
                seen_rates = [
                    float(seed_evals[s]["suites"][suite_name]["transition_outcomes"]["seen"]["crash_rate"])
                    for s in seeds
                ]
                m_ho, s_ho = _mean_std(ho_rates)
                m_seen, s_seen = _mean_std(seen_rates)
                pair_stats: dict[str, Any] = {}
                for src in OBSTACLE_ORDER:
                    for dst in OBSTACLE_ORDER:
                        pair = f"{src}->{dst}"
                        enc = sum(
                            int(
                                seed_evals[s]["suites"][suite_name]["transition_outcomes"]["by_pair"]
                                .get(pair, {})
                                .get("encountered", 0)
                            )
                            for s in seeds
                        )
                        cr = sum(
                            int(
                                seed_evals[s]["suites"][suite_name]["transition_outcomes"]["by_pair"]
                                .get(pair, {})
                                .get("crashed", 0)
                            )
                            for s in seeds
                        )
                        pair_stats[pair] = {
                            "encountered": enc,
                            "crashed": cr,
                            "crash_rate": (cr / enc) if enc > 0 else 0.0,
                            "held_out": (src, dst) in HELD_OUT_PAIRS,
                        }
                entry["held_out_pair_crash_rate_mean"] = m_ho
                entry["held_out_pair_crash_rate_std"] = s_ho
                entry["seen_pair_crash_rate_mean"] = m_seen
                entry["seen_pair_crash_rate_std"] = s_seen
                entry["held_out_vs_seen_ratio"] = (m_ho / m_seen) if m_seen > 0 else None
                entry["by_pair_pooled"] = pair_stats

            suite_stats[suite_name] = entry

        nom_mean = suite_stats["held_out_nominal"]["mean_survival_ticks"]
        s125_mean = suite_stats["speed_1.25x"]["mean_survival_ticks"]
        seq_mean = suite_stats["held_out_sequences"]["mean_survival_ticks"]

        peak_devs = []
        peak_steps = []
        wall_times = []
        throughputs = []
        for s in seeds:
            ckpts = seed_devs[s]["checkpoints"]
            best_ckpt = max(ckpts, key=lambda c: c["mean_survival_ticks"])
            peak_devs.append(float(best_ckpt["mean_survival_ticks"]))
            peak_steps.append(int(best_ckpt["step"]))
            wall_times.append(float(seed_devs[s]["wall_time_sec"]))
            throughputs.append(float(seed_devs[s]["throughput_sps"]))

        m_pk, s_pk = _mean_std(peak_devs)
        m_wt, s_wt = _mean_std(wall_times)
        m_tp, s_tp = _mean_std(throughputs)

        configs_summary[cfg_id] = {
            "label": CONFIG_LABELS[key],
            "algo": algo,
            "regime": regime,
            "dev_peak_mean": m_pk,
            "dev_peak_std": s_pk,
            "dev_peak_steps": {str(s): st for s, st in zip(seeds, peak_steps)},
            "wall_time_mean_sec": m_wt,
            "wall_time_std_sec": s_wt,
            "throughput_mean_sps": m_tp,
            "throughput_std_sps": s_tp,
            "speed_125_drop_pct": 100.0 * (nom_mean - s125_mean) / nom_mean if nom_mean else 0.0,
            "sequence_drop_pct": 100.0 * (nom_mean - seq_mean) / nom_mean if nom_mean else 0.0,
            "suites": suite_stats,
        }

    baseline_summary: dict[str, Any] = {}
    for bname, bjson in data["baselines"].items():
        b_suites: dict[str, Any] = {}
        for suite_name in FINAL_SUITES:
            s_obj = bjson["suites"][suite_name]
            tag_totals = {cat: 0 for cat in OUTCOME_CATEGORIES}
            for ep in s_obj["episodes"]:
                if ep["truncated"]:
                    tag_totals["survived_to_cap"] += 1
                else:
                    tag = ep["crash_tag"] or "other_collision"
                    tag_totals[tag] = tag_totals.get(tag, 0) + 1
            b_entry: dict[str, Any] = {
                "mean_survival_ticks": float(s_obj["mean_survival_ticks"]),
                "std_survival_ticks": float(s_obj["std_survival_ticks"]),
                "cap_reach_rate": float(s_obj["cap_reach_rate"]),
                "mean_cleared_obstacles": float(s_obj["mean_cleared_obstacles"]),
                "outcome_counts_50": tag_totals,
            }
            if suite_name == "held_out_sequences":
                b_entry["held_out_pair_crash_rate"] = float(
                    s_obj["transition_outcomes"]["held_out"]["crash_rate"]
                )
                b_entry["seen_pair_crash_rate"] = float(
                    s_obj["transition_outcomes"]["seen"]["crash_rate"]
                )
                b_entry["by_pair"] = s_obj["transition_outcomes"]["by_pair"]
            b_suites[suite_name] = b_entry
        baseline_summary[bname] = {
            "suites": b_suites,
            "dev_baseline": data["dev_baselines"].get(bname),
        }

    return {
        "seeds": seeds,
        "configs": configs_summary,
        "baselines": baseline_summary,
    }


def plot_01_dev_learning_curves(data: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((12.5, 5.2))
    axes = fig.subplots(1, 2, sharey=True)
    seeds: list[int] = data["seeds"]

    dev_heur = data["dev_baselines"].get("heuristic", {}).get("mean_survival_ticks", 413.02)
    dev_rand = data["dev_baselines"].get("random", {}).get("mean_survival_ticks", 24.84)

    for ax, algo in zip(axes, ("dqn", "ppo")):
        for regime in ("nominal", "varied"):
            key = (algo, regime)
            color = CONFIG_COLORS[key]
            steps = [c["step"] / 1000.0 for c in data["dev"][key][seeds[0]]["checkpoints"]]
            matrix = np.array(
                [[c["mean_survival_ticks"] for c in data["dev"][key][s]["checkpoints"]] for s in seeds],
                dtype=float,
            )
            for row_idx, _s in enumerate(seeds):
                ax.plot(steps, matrix[row_idx], color=color, alpha=0.22, linewidth=1.1)
                best_idx = int(np.argmax(matrix[row_idx]))
                ax.scatter(
                    [steps[best_idx]],
                    [matrix[row_idx, best_idx]],
                    marker="*",
                    s=45,
                    color=color,
                    alpha=0.65,
                    zorder=4,
                )
            mean_curve = np.mean(matrix, axis=0)
            std_curve = np.std(matrix, axis=0, ddof=1)
            ax.plot(steps, mean_curve, color=color, linewidth=2.5, label=f"{CONFIG_LABELS[key]} (mean ± std)")
            ax.fill_between(
                steps,
                np.maximum(0.0, mean_curve - std_curve),
                mean_curve + std_curve,
                color=color,
                alpha=0.18,
            )

        ax.axhline(dev_heur, color=BASELINE_COLORS["heuristic"], linestyle="--", linewidth=1.5, label=f"Heuristic ({dev_heur:.1f})")
        ax.axhline(dev_rand, color=BASELINE_COLORS["random"], linestyle=":", linewidth=1.4, label=f"Random ({dev_rand:.1f})")
        ax.set_title(f"{algo.upper()} — Dev Learning Curves (50 frozen dev courses)", fontweight="bold")
        ax.set_xlabel("Training Ticks (thousands)")
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 1550)
        _style_ax(ax, grid_axis="both")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    axes[0].set_ylabel("Mean Survival Ticks")
    fig.suptitle("Training Progress Across 300k Ticks (Seeds 0–4; ★ = Per-Seed Best Checkpoint)", fontsize=12, fontweight="bold")
    return _save_figure(fig, out_dir / "01_dev_learning_curves.png")


def plot_02_training_all_seeds_grid(data: dict[str, Any], summary: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((12.5, 8.2))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    seeds: list[int] = data["seeds"]

    for ax, key in zip(axes.flat, CONFIG_ORDER):
        algo, regime = key
        cfg_sum = summary["configs"][f"{algo}_{regime}"]
        for idx, seed in enumerate(seeds):
            ckpts = data["dev"][key][seed]["checkpoints"]
            steps = [c["step"] / 1000.0 for c in ckpts]
            vals = [c["mean_survival_ticks"] for c in ckpts]
            best_idx = int(np.argmax(vals))
            sc = SEED_COLORS[idx % len(SEED_COLORS)]
            ax.plot(steps, vals, color=sc, linewidth=1.8, alpha=0.9, label=f"seed {seed} (peak {vals[best_idx]:.0f} @ {steps[best_idx]:.0f}k)")
            ax.scatter([steps[best_idx]], [vals[best_idx]], color=sc, marker="*", s=70, zorder=5)
            ax.scatter([steps[-1]], [vals[-1]], color=sc, marker="o", s=26, zorder=4)

        ax.set_title(
            f"{CONFIG_LABELS[key]}  |  Wall: {cfg_sum['wall_time_mean_sec']:.0f}s  ({cfg_sum['throughput_mean_sps']:.0f} sps)",
            fontsize=10.5,
            fontweight="bold",
        )
        _style_ax(ax, grid_axis="both")
        ax.set_ylim(0, 1550)
        ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    axes[1, 0].set_xlabel("Training Ticks (thousands)")
    axes[1, 1].set_xlabel("Training Ticks (thousands)")
    axes[0, 0].set_ylabel("Dev Mean Survival Ticks")
    axes[1, 0].set_ylabel("Dev Mean Survival Ticks")
    fig.suptitle("Per-Seed Dev Curves (★ = Selected best.pt, ● = Final 300k Step)", fontsize=12.5, fontweight="bold")
    return _save_figure(fig, out_dir / "02_training_all_seeds_grid.png")


def plot_03_dqn_tuning_ablation(data: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((11.8, 4.8))
    axes = fig.subplots(1, 2, sharey=True)
    tune = data.get("tune", {})
    variant_styles = {
        "base": ("Base (lr=3e-4, tau=1.0) [LOCKED]", "#0072B2", "-"),
        "polyak_3e4": ("Polyak + LR Decay (3e-4->5e-5, tau=0.005)", "#D55E00", "--"),
        "polyak_1e4": ("Polyak + Low LR (1e-4->2e-5, tau=0.005)", "#009E73", ":"),
    }

    for ax, regime in zip(axes, ("nominal", "varied")):
        plotted = False
        for variant, (label, color, ls) in variant_styles.items():
            log = tune.get(variant, {}).get(regime)
            if not log:
                continue
            plotted = True
            steps = [c["step"] / 1000.0 for c in log["checkpoints"]]
            vals = [c["mean_survival_ticks"] for c in log["checkpoints"]]
            peak = max(vals)
            ax.plot(steps, vals, color=color, linestyle=ls, linewidth=2.2, marker="o", markersize=4, label=f"{label} (peak {peak:.1f})")
        if not plotted:
            ax.text(0.5, 0.5, "No tuning logs found", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"DQN Seed 5 Tuning — {regime.capitalize()} Regime", fontweight="bold")
        ax.set_xlabel("Training Ticks (thousands)")
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 900)
        _style_ax(ax, grid_axis="both")
        ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    axes[0].set_ylabel("Dev Mean Survival Ticks")
    fig.suptitle("DQN Hyperparameter Tuning Ablation on Held-Out Tuning Seed 5", fontsize=12, fontweight="bold")
    return _save_figure(fig, out_dir / "03_dqn_tuning_ablation.png")


def plot_04_survival_vs_speed(data: dict[str, Any], summary: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((9.4, 5.8))
    ax = fig.subplots()
    speeds = [1.0, 1.15, 1.25]
    suite_keys = ["held_out_nominal", "speed_1.15x", "speed_1.25x"]
    x_pos = np.arange(len(speeds), dtype=float)
    offsets = np.linspace(-0.09, 0.09, len(CONFIG_ORDER))
    seeds: list[int] = data["seeds"]

    for idx, key in enumerate(CONFIG_ORDER):
        algo, regime = key
        cfg = summary["configs"][f"{algo}_{regime}"]
        color = CONFIG_COLORS[key]
        means = [cfg["suites"][sn]["mean_survival_ticks"] for sn in suite_keys]
        stds = [cfg["suites"][sn]["std_survival_ticks"] for sn in suite_keys]
        xs = x_pos + offsets[idx]

        ax.errorbar(
            xs,
            means,
            yerr=stds,
            color=color,
            marker="o",
            markersize=7,
            linewidth=2.3,
            capsize=4,
            label=f"{CONFIG_LABELS[key]} (drop {cfg['speed_125_drop_pct']:.1f}%)",
            zorder=4,
        )
        for s_idx, sn in enumerate(suite_keys):
            seed_vals = [float(data["eval"][key][s]["suites"][sn]["mean_survival_ticks"]) for s in seeds]
            ax.scatter(
                np.full(len(seed_vals), xs[s_idx]),
                seed_vals,
                color=color,
                alpha=0.35,
                s=22,
                zorder=3,
            )

    for bname, ls, label in (
        ("heuristic", "--", "Heuristic (timing_policy)"),
        ("random", ":", "Random Baseline"),
    ):
        b_means = [summary["baselines"][bname]["suites"][sn]["mean_survival_ticks"] for sn in suite_keys]
        ax.plot(x_pos, b_means, color=BASELINE_COLORS[bname], linestyle=ls, marker="s", markersize=5, linewidth=1.8, label=label)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1.00x\n(Held-out Nominal)", "1.15x\n(Speed Shift)", "1.25x\n(Hard Speed Shift)"])
    ax.set_ylabel("Mean Survival Ticks (mean ± std across seeds 0–4)")
    ax.set_ylim(0, 1380)
    ax.set_title("Survival Under Speed Distribution Shift (5 Seeds × 50 Frozen Courses)", fontsize=12, fontweight="bold")
    _style_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    return _save_figure(fig, out_dir / "04_survival_vs_speed.png")


def plot_05_suite_comparison_and_cap_rate(data: dict[str, Any], summary: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((13.0, 5.4))
    ax1, ax2 = fig.subplots(1, 2)
    seeds: list[int] = data["seeds"]
    bar_items = list(CONFIG_ORDER) + ["heuristic", "random"]
    n_items = len(bar_items)
    x = np.arange(len(FINAL_SUITES), dtype=float)
    width = 0.13

    for i, item in enumerate(bar_items):
        offset = (i - (n_items - 1) / 2.0) * width
        if isinstance(item, tuple):
            algo, regime = item
            cfg = summary["configs"][f"{algo}_{regime}"]
            color = CONFIG_COLORS[item]
            label = CONFIG_LABELS[item]
            means = [cfg["suites"][sn]["mean_survival_ticks"] for sn in FINAL_SUITES]
            stds = [cfg["suites"][sn]["std_survival_ticks"] for sn in FINAL_SUITES]
            caps = [100.0 * cfg["suites"][sn]["mean_cap_reach_rate"] for sn in FINAL_SUITES]
            cap_stds = [100.0 * cfg["suites"][sn]["std_cap_reach_rate"] for sn in FINAL_SUITES]
        else:
            color = BASELINE_COLORS[item]
            label = "Heuristic" if item == "heuristic" else "Random"
            means = [summary["baselines"][item]["suites"][sn]["mean_survival_ticks"] for sn in FINAL_SUITES]
            stds = [0.0 for _ in FINAL_SUITES]
            caps = [100.0 * summary["baselines"][item]["suites"][sn]["cap_reach_rate"] for sn in FINAL_SUITES]
            cap_stds = [0.0 for _ in FINAL_SUITES]

        yerr_surv = [np.minimum(stds, means), stds] if isinstance(item, tuple) else None
        yerr_cap = [np.minimum(cap_stds, caps), cap_stds] if isinstance(item, tuple) else None
        ax1.bar(x + offset, means, width=width * 0.92, color=color, alpha=0.85, yerr=yerr_surv, capsize=2.5, label=label)
        if isinstance(item, tuple):
            for s_idx, sn in enumerate(FINAL_SUITES):
                pts = [float(data["eval"][item][s]["suites"][sn]["mean_survival_ticks"]) for s in seeds]
                ax1.scatter(np.full(len(pts), x[s_idx] + offset), pts, color="#111111", s=11, alpha=0.6, zorder=5)

        ax2.bar(x + offset, caps, width=width * 0.92, color=color, alpha=0.85, yerr=yerr_cap, capsize=2.5, label=label)

    short_labels = ["Nominal\n(1.00x)", "Speed\n1.15x", "Speed\n1.25x", "Held-out\nSequences"]
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylim(0, 1480)
    ax1.set_ylabel("Mean Survival Ticks")
    ax1.set_title("(A) Survival Across All Four Eval Suites", fontweight="bold")
    _style_ax(ax1, grid_axis="y")
    ax1.legend(loc="upper center", fontsize=7.8, ncol=3, frameon=True)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels)
    ax2.set_ylim(0, 20.5)
    ax2.set_ylabel("1,500-Tick Cap Reach Rate (%)")
    ax2.set_title("(B) Episode Cap Completion Rate (%)", fontweight="bold")
    _style_ax(ax2, grid_axis="y")

    fig.suptitle("Overall Benchmark Comparison: Held-Out Nominal, Speed Shifts & Sequence Holdout", fontsize=12, fontweight="bold")
    return _save_figure(fig, out_dir / "05_suite_comparison_and_cap_rate.png")


def plot_06_per_seed_episode_distributions(data: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((13.2, 5.6))
    axes = fig.subplots(1, 2, sharey=True)
    seeds: list[int] = data["seeds"]
    rng = np.random.default_rng(0)

    for ax, suite_name in zip(axes, ("held_out_nominal", "speed_1.25x")):
        positions: list[float] = []
        ep_groups: list[list[float]] = []
        colors: list[str] = []
        x_ticks: list[float] = []
        x_labels: list[str] = []

        cursor = 0.0
        for key in CONFIG_ORDER:
            group_start = cursor
            for s in seeds:
                eps = [float(ep["survival_ticks"]) for ep in data["eval"][key][s]["suites"][suite_name]["episodes"]]
                positions.append(cursor)
                ep_groups.append(eps)
                colors.append(CONFIG_COLORS[key])
                cursor += 1.0
            x_ticks.append((group_start + cursor - 1.0) / 2.0)
            x_labels.append(CONFIG_LABELS[key])
            cursor += 1.2

        bp = ax.boxplot(
            ep_groups,
            positions=positions,
            widths=0.62,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.3},
        )
        for patch, color, pos, vals in zip(bp["boxes"], colors, positions, ep_groups):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
            jitter = rng.uniform(-0.18, 0.18, size=len(vals))
            ax.scatter(pos + jitter, vals, color=color, s=7, alpha=0.45, zorder=3)
            ax.scatter([pos], [float(np.mean(vals))], color="#111111", marker="D", s=18, zorder=5)

        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, rotation=12)
        ax.set_title(SUITE_LABELS[suite_name], fontweight="bold")
        ax.set_ylim(0, 1560)
        _style_ax(ax, grid_axis="y")

    axes[0].set_ylabel("Episode Survival Ticks (50 Courses per Seed; ◆ = Seed Mean)")
    fig.suptitle("Per-Seed Episode Survival Distributions (Seeds 0–4 Left-to-Right per Config)", fontsize=12, fontweight="bold")
    return _save_figure(fig, out_dir / "06_per_seed_episode_distributions.png")


def plot_07_held_out_sequences_gap(data: dict[str, Any], summary: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((13.0, 5.4))
    ax1, ax2 = fig.subplots(1, 2)
    seeds: list[int] = data["seeds"]

    items = list(CONFIG_ORDER) + ["heuristic"]
    x = np.arange(len(items), dtype=float)
    width = 0.34

    ho_means, ho_stds, seen_means, seen_stds, labels = [], [], [], [], []
    for item in items:
        if isinstance(item, tuple):
            cfg_seq = summary["configs"][f"{item[0]}_{item[1]}"]["suites"]["held_out_sequences"]
            ho_means.append(100.0 * cfg_seq["held_out_pair_crash_rate_mean"])
            ho_stds.append(100.0 * cfg_seq["held_out_pair_crash_rate_std"])
            seen_means.append(100.0 * cfg_seq["seen_pair_crash_rate_mean"])
            seen_stds.append(100.0 * cfg_seq["seen_pair_crash_rate_std"])
            labels.append(CONFIG_LABELS[item].replace(" ", "\n"))
        else:
            b_seq = summary["baselines"]["heuristic"]["suites"]["held_out_sequences"]
            ho_means.append(100.0 * b_seq["held_out_pair_crash_rate"])
            ho_stds.append(0.0)
            seen_means.append(100.0 * b_seq["seen_pair_crash_rate"])
            seen_stds.append(0.0)
            labels.append("Heuristic\n(Control)")

    ho_err = [np.minimum(ho_stds, ho_means), ho_stds]
    seen_err = [np.minimum(seen_stds, seen_means), seen_stds]
    ax1.bar(x - width / 2, ho_means, width=width, yerr=ho_err, capsize=3, color="#D55E00", alpha=0.88, label="Held-out Pairs")
    ax1.bar(x + width / 2, seen_means, width=width, yerr=seen_err, capsize=3, color="#0072B2", alpha=0.88, label="Seen Pairs")
    for idx in range(len(items)):
        ratio = ho_means[idx] / seen_means[idx] if seen_means[idx] > 0 else 0.0
        top = max(ho_means[idx] + ho_stds[idx], seen_means[idx] + seen_stds[idx])
        ax1.text(x[idx], top + 0.8, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Crash Rate per Encountered Transition (%)")
    ax1.set_ylim(0, max(ho_means) + max(ho_stds) + 5.0)
    ax1.set_title("(A) Held-Out vs. Seen Pair Crash Rate", fontweight="bold")
    _style_ax(ax1, grid_axis="y")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    pair_names = [f"{a}->{b}" for a, b in HELD_OUT_PAIRS]
    x2 = np.arange(len(pair_names), dtype=float)
    w2 = 0.15
    plot_items = list(CONFIG_ORDER) + ["heuristic"]
    for i, item in enumerate(plot_items):
        offset = (i - (len(plot_items) - 1) / 2.0) * w2
        if isinstance(item, tuple):
            by_pair = summary["configs"][f"{item[0]}_{item[1]}"]["suites"]["held_out_sequences"]["by_pair_pooled"]
            color = CONFIG_COLORS[item]
            lbl = CONFIG_LABELS[item]
        else:
            by_pair = summary["baselines"]["heuristic"]["suites"]["held_out_sequences"]["by_pair"]
            color = BASELINE_COLORS["heuristic"]
            lbl = "Heuristic"
        vals = [100.0 * float(by_pair[p]["crash_rate"]) for p in pair_names]
        ax2.bar(x2 + offset, vals, width=w2 * 0.92, color=color, alpha=0.88, label=lbl)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([p.replace("->", " ->\n") for p in pair_names])
    ax2.set_ylabel("Pooled Crash Rate (%)")
    ax2.set_ylim(0, 48.0)
    ax2.set_title("(B) Per Held-Out Transition Breakdown", fontweight="bold")
    _style_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Combinatorial Sequence Generalization Gap on Held-Out Obstacle Pairs", fontsize=12, fontweight="bold")
    return _save_figure(fig, out_dir / "07_held_out_sequences_gap.png")


def plot_08_crash_tag_breakdown(summary: dict[str, Any], out_dir: Path) -> Path:
    fig = Figure(figsize=(13.2, 8.6), dpi=200)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    items = list(CONFIG_ORDER) + ["heuristic"]
    labels = [CONFIG_LABELS[it] if isinstance(it, tuple) else "Heuristic" for it in items]
    x = np.arange(len(items), dtype=float)

    for ax, suite_name in zip(axes.flat, FINAL_SUITES):
        bottoms = np.zeros(len(items), dtype=float)
        for cat in OUTCOME_CATEGORIES:
            pcts = []
            for it in items:
                if isinstance(it, tuple):
                    counts = summary["configs"][f"{it[0]}_{it[1]}"]["suites"][suite_name]["outcome_counts_pooled_250"]
                    total = 250.0
                else:
                    counts = summary["baselines"]["heuristic"]["suites"][suite_name]["outcome_counts_50"]
                    total = 50.0
                pcts.append(100.0 * counts.get(cat, 0) / total)
            arr = np.asarray(pcts, dtype=float)
            ax.bar(x, arr, bottom=bottoms, width=0.62, color=OUTCOME_COLORS[cat], label=OUTCOME_LABELS[cat])
            bottoms += arr
        ax.set_xticks(x)
        ax.set_xticklabels([lbl.replace(" ", "\n") for lbl in labels], fontsize=8.5)
        ax.set_ylim(0, 102)
        ax.set_title(SUITE_LABELS[suite_name], fontweight="bold", pad=6)
        _style_ax(ax, grid_axis="y")

    axes[0, 0].set_ylabel("Share of Episodes (%)")
    axes[1, 0].set_ylabel("Share of Episodes (%)")
    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Episode Outcome & Failure-Mode Composition Across Regimes and Suites", y=0.98, fontsize=12.5, fontweight="bold")
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, fontsize=8.2, frameon=True)
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.06, right=0.98, hspace=0.20, wspace=0.08)
    return _save_figure(fig, out_dir / "08_crash_tag_breakdown.png")


def plot_09_transition_crash_heatmaps(summary: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((11.5, 9.5))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)

    mats = []
    for key in CONFIG_ORDER:
        by_pair = summary["configs"][f"{key[0]}_{key[1]}"]["suites"]["held_out_sequences"]["by_pair_pooled"]
        mat = np.zeros((len(OBSTACLE_ORDER), len(OBSTACLE_ORDER)), dtype=float)
        for r, src in enumerate(OBSTACLE_ORDER):
            for c, dst in enumerate(OBSTACLE_ORDER):
                mat[r, c] = 100.0 * float(by_pair.get(f"{src}->{dst}", {}).get("crash_rate", 0.0))
        mats.append(mat)
    vmax = max(20.0, float(np.max(mats)))

    im = None
    for ax, key, mat in zip(axes.flat, CONFIG_ORDER, mats):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="equal")
        for r, src in enumerate(OBSTACLE_ORDER):
            for c, dst in enumerate(OBSTACLE_ORDER):
                val = mat[r, c]
                is_ho = (src, dst) in HELD_OUT_PAIRS
                txt_color = "#FFFFFF" if val > 0.55 * vmax else "#111111"
                ax.text(c, r, f"{val:.1f}%", ha="center", va="center", fontsize=8, color=txt_color, fontweight="bold" if is_ho else "normal")
                if is_ho:
                    rect = Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#004488", linewidth=2.0, linestyle="--")
                    ax.add_patch(rect)
        ax.set_xticks(range(len(OBSTACLE_ORDER)))
        ax.set_xticklabels(OBSTACLE_ORDER, rotation=20)
        ax.set_yticks(range(len(OBSTACLE_ORDER)))
        ax.set_yticklabels(OBSTACLE_ORDER)
        ax.set_title(CONFIG_LABELS[key], fontweight="bold")

    axes[1, 0].set_xlabel("Crash Obstacle (2nd in Pair)")
    axes[1, 1].set_xlabel("Crash Obstacle (2nd in Pair)")
    axes[0, 0].set_ylabel("Previous Obstacle (1st in Pair)")
    axes[1, 0].set_ylabel("Previous Obstacle (1st in Pair)")
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.78, label="Crash Rate (%)")
    fig.suptitle("Transition Crash-Rate Matrix on Held-Out Sequences (Dashed Blue = Held-Out Pairs)", fontsize=12, fontweight="bold")
    return _save_figure(fig, out_dir / "09_transition_crash_heatmaps.png")


def plot_10_nominal_vs_shift_tradeoff(data: dict[str, Any], summary: dict[str, Any], out_dir: Path) -> Path:
    fig = _new_figure((12.4, 5.4))
    axes = fig.subplots(1, 2, sharey=False)
    seeds: list[int] = data["seeds"]

    for ax, target_suite, title in (
        (axes[0], "speed_1.25x", "Nominal (1.00x) vs. Speed 1.25x"),
        (axes[1], "held_out_sequences", "Nominal (1.00x) vs. Held-Out Sequences"),
    ):
        max_lim = 1400.0
        ax.plot([0, max_lim], [0, max_lim], color="#888888", linestyle="--", linewidth=1.1, label="y = x (no degradation)")
        for key in CONFIG_ORDER:
            color = CONFIG_COLORS[key]
            xs = [float(data["eval"][key][s]["suites"]["held_out_nominal"]["mean_survival_ticks"]) for s in seeds]
            ys = [float(data["eval"][key][s]["suites"][target_suite]["mean_survival_ticks"]) for s in seeds]
            ax.scatter(xs, ys, color=color, alpha=0.55, s=36)
            mx, sx = _mean_std(xs)
            my, sy = _mean_std(ys)
            ax.errorbar([mx], [my], xerr=[sx], yerr=[sy], color=color, marker="D", markersize=7, linewidth=2.0, capsize=4, label=CONFIG_LABELS[key])

        hx = summary["baselines"]["heuristic"]["suites"]["held_out_nominal"]["mean_survival_ticks"]
        hy = summary["baselines"]["heuristic"]["suites"][target_suite]["mean_survival_ticks"]
        ax.scatter([hx], [hy], color=BASELINE_COLORS["heuristic"], marker="s", s=70, zorder=6, label="Heuristic")

        ax.set_xlim(0, max_lim)
        ax.set_ylim(0, max_lim)
        ax.set_xlabel("Held-Out Nominal Survival (1.00x)")
        ax.set_ylabel(f"{SUITE_LABELS[target_suite]} Survival")
        ax.set_title(title, fontweight="bold")
        _style_ax(ax, grid_axis="both")
        ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Distribution Shift Tradeoff: In-Distribution Performance vs. Shifted Survival", fontsize=12, fontweight="bold")
    return _save_figure(fig, out_dir / "10_nominal_vs_shift_tradeoff.png")


def generate_all_plots(data: dict[str, Any], summary: dict[str, Any], plots_dir: Path) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_01_dev_learning_curves(data, plots_dir),
        plot_02_training_all_seeds_grid(data, summary, plots_dir),
        plot_03_dqn_tuning_ablation(data, plots_dir),
        plot_04_survival_vs_speed(data, summary, plots_dir),
        plot_05_suite_comparison_and_cap_rate(data, summary, plots_dir),
        plot_06_per_seed_episode_distributions(data, plots_dir),
        plot_07_held_out_sequences_gap(data, summary, plots_dir),
        plot_08_crash_tag_breakdown(summary, plots_dir),
        plot_09_transition_crash_heatmaps(summary, plots_dir),
        plot_10_nominal_vs_shift_tradeoff(data, summary, plots_dir),
    ]


def write_summary_markdown(
    summary: dict[str, Any],
    out_path: Path,
    *,
    plots_dir: Path,
    training_dir: Path,
    gameplay_dir: Path,
) -> Path:
    lines: list[str] = [
        "# Dino RL — Final Experiment Summary & Visual Gallery",
        "",
        "Generated directly from frozen `results/dev/` (20 logs), `results/eval/` (22 logs), and official `splits/manifest.json` courses.",
        "",
        "## 1. Main 2×2 Evaluation Table (`mean ± std` Survival Ticks)",
        "",
        "| Policy / Regime | Held-Out Nominal (`1.00x`) | Speed `1.15x` | Speed `1.25x` | Speed Drop (`1.00x -> 1.25x`) | Held-Out Sequences (`1.00x`) | Seq Crash Rate (`held_out` vs `seen`) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for bname, blabel in (("random", "Random (`random:0`, 1 seed)"), ("heuristic", "Heuristic (`timing_policy`, 1 seed)")):
        bs = summary["baselines"][bname]["suites"]
        nom = bs["held_out_nominal"]
        s115 = bs["speed_1.15x"]
        s125 = bs["speed_1.25x"]
        seq = bs["held_out_sequences"]
        drop = 100.0 * (nom["mean_survival_ticks"] - s125["mean_survival_ticks"]) / nom["mean_survival_ticks"]
        lines.append(
            f"| {blabel} | {nom['mean_survival_ticks']:.1f} ± {nom['std_survival_ticks']:.1f} ({100*nom['cap_reach_rate']:.1f}% cap) | "
            f"{s115['mean_survival_ticks']:.1f} ± {s115['std_survival_ticks']:.1f} | "
            f"{s125['mean_survival_ticks']:.1f} ± {s125['std_survival_ticks']:.1f} | "
            f"-{drop:.1f}% | "
            f"{seq['mean_survival_ticks']:.1f} ± {seq['std_survival_ticks']:.1f} | "
            f"{seq['held_out_pair_crash_rate']:.3f} vs {seq['seen_pair_crash_rate']:.3f} |"
        )

    for key in CONFIG_ORDER:
        cfg = summary["configs"][f"{key[0]}_{key[1]}"]
        cs = cfg["suites"]
        nom = cs["held_out_nominal"]
        s115 = cs["speed_1.15x"]
        s125 = cs["speed_1.25x"]
        seq = cs["held_out_sequences"]
        lines.append(
            f"| **{cfg['label']}** (5 seeds) | "
            f"{nom['mean_survival_ticks']:.1f} ± {nom['std_survival_ticks']:.1f} ({100*nom['mean_cap_reach_rate']:.1f}% cap) | "
            f"{s115['mean_survival_ticks']:.1f} ± {s115['std_survival_ticks']:.1f} | "
            f"{s125['mean_survival_ticks']:.1f} ± {s125['std_survival_ticks']:.1f} | "
            f"-{cfg['speed_125_drop_pct']:.1f}% | "
            f"{seq['mean_survival_ticks']:.1f} ± {seq['std_survival_ticks']:.1f} | "
            f"{seq['held_out_pair_crash_rate_mean']:.3f} vs {seq['seen_pair_crash_rate_mean']:.3f} ({seq['held_out_vs_seen_ratio']:.1f}x) |"
        )

    lines.extend([
        "",
        "## 2. Per-Seed Breakdown (`held_out_nominal` / `speed_1.25x` / `held_out_sequences`)",
        "",
        "| Config | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for key in CONFIG_ORDER:
        cfg = summary["configs"][f"{key[0]}_{key[1]}"]
        cells = []
        for s in summary["seeds"]:
            n_val = cfg["suites"]["held_out_nominal"]["per_seed_means"][str(s)]
            s_val = cfg["suites"]["speed_1.25x"]["per_seed_means"][str(s)]
            q_val = cfg["suites"]["held_out_sequences"]["per_seed_means"][str(s)]
            cells.append(f"{n_val:.0f} / {s_val:.0f} / {q_val:.0f}")
        lines.append(f"| **{cfg['label']}** | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Crash-Tag Counts (Pooled Across 250 Episodes per RL Config, 50 for Heuristic)",
        "",
        "| Suite | Policy | Cap (1500t) | `late_jump` | `missed_duck` | `jumped_into_soarer` | `second_obstacle_landing` | `other_collision` |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for suite_name in FINAL_SUITES:
        for key in CONFIG_ORDER:
            cfg = summary["configs"][f"{key[0]}_{key[1]}"]
            cnt = cfg["suites"][suite_name]["outcome_counts_pooled_250"]
            lines.append(
                f"| `{suite_name}` | {cfg['label']} | {cnt['survived_to_cap']} | {cnt['late_jump']} | "
                f"{cnt['missed_duck']} | {cnt['jumped_into_soarer']} | {cnt['second_obstacle_landing']} | {cnt['other_collision']} |"
            )
        h_cnt = summary["baselines"]["heuristic"]["suites"][suite_name]["outcome_counts_50"]
        lines.append(
            f"| `{suite_name}` | Heuristic | {h_cnt['survived_to_cap']} | {h_cnt['late_jump']} | "
            f"{h_cnt['missed_duck']} | {h_cnt['jumped_into_soarer']} | {h_cnt['second_obstacle_landing']} | {h_cnt['other_collision']} |"
        )

    lines.extend([
        "",
        "## 4. Analytical Plots (`results/plots/`)",
        "",
        "- [01_dev_learning_curves.png](plots/01_dev_learning_curves.png) — DQN vs. PPO dev learning curves (`0 → 300k` ticks)",
        "- [02_training_all_seeds_grid.png](plots/02_training_all_seeds_grid.png) — 2×2 per-seed dev trajectories + wall time & throughput",
        "- [03_dqn_tuning_ablation.png](plots/03_dqn_tuning_ablation.png) — DQN seed-5 tuning ablation (`base` vs `polyak_3e4` vs `polyak_1e4`)",
        "- [04_survival_vs_speed.png](plots/04_survival_vs_speed.png) — Survival vs. speed shift (`1.00x → 1.15x → 1.25x`)",
        "- [05_suite_comparison_and_cap_rate.png](plots/05_suite_comparison_and_cap_rate.png) — Mean survival & cap-reach rates across all 4 suites",
        "- [06_per_seed_episode_distributions.png](plots/06_per_seed_episode_distributions.png) — Episode-level spread across seeds 0–4",
        "- [07_held_out_sequences_gap.png](plots/07_held_out_sequences_gap.png) — Held-out vs. seen transition crash rates + 4-pair breakdown",
        "- [08_crash_tag_breakdown.png](plots/08_crash_tag_breakdown.png) — Failure-mode composition across all 4 suites",
        "- [09_transition_crash_heatmaps.png](plots/09_transition_crash_heatmaps.png) — 5×5 transition crash-rate matrices (`held_out_sequences`)",
        "- [10_nominal_vs_shift_tradeoff.png](plots/10_nominal_vs_shift_tradeoff.png) — Nominal vs. shifted survival tradeoff scatter",
    ])

    if training_dir.is_dir():
        train_files = sorted(training_dir.glob("*.png"))
        if train_files:
            lines.extend(["", "## 5. Training Screenshots (`results/training_screenshots/`)", ""])
            for fp in train_files:
                lines.append(f"- [{fp.name}](training_screenshots/{fp.name})")

    if gameplay_dir.is_dir():
        gp_files = sorted(list(gameplay_dir.glob("*.png")) + list(gameplay_dir.glob("*.gif")))
        if gp_files:
            lines.extend(["", "## 6. Real Gameplay Screenshots & Failure Replays (`results/gameplay/`)", ""])
            for fp in gp_files:
                lines.append(f"- [{fp.name}](gameplay/{fp.name})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", type=Path, default=Path("results/dev"))
    parser.add_argument("--eval-dir", type=Path, default=Path("results/eval"))
    parser.add_argument("--tune-dir", type=Path, default=Path("runs/dqn_tune"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_all_results(dev_dir=args.dev_dir, eval_dir=args.eval_dir, tune_dir=args.tune_dir)
    summary = compute_summary_tables(data)

    plots_dir = args.out_dir / "plots"
    plot_paths = generate_all_plots(data, summary, plots_dir)

    summary_json_path = args.out_dir / "summary_tables.json"
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    summary_md_path = write_summary_markdown(
        summary,
        args.out_dir / "SUMMARY.md",
        plots_dir=plots_dir,
        training_dir=args.out_dir / "training_screenshots",
        gameplay_dir=args.out_dir / "gameplay",
    )
    print(f"Generated {len(plot_paths)} plots in {plots_dir}")
    print(f"Wrote {summary_json_path} and {summary_md_path}")


if __name__ == "__main__":
    main()
