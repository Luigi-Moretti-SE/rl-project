"""Matched-course failure replay & Q-value diagnostics CLI."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from agents.course_sampler import DEFAULT_PILOT_DEV_SEEDS, load_splits_manifest
from agents.diagnostics import evaluate_policy
from agents.replay import (
    find_matched_divergences,
    format_crash_comparison_table,
    format_tick_window,
    record_episode,
    resolve_policy,
    save_side_by_side_filmstrip,
    save_side_by_side_gif,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-a", required=True, help="'heuristic', 'random[:seed]', or .pt path")
    parser.add_argument("--policy-b", required=True, help="'heuristic', 'random[:seed]', or .pt path")
    parser.add_argument("--label-a", type=str, default=None)
    parser.add_argument("--label-b", type=str, default=None)
    parser.add_argument("--splits-path", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--split", choices=("dev", "eval_nominal", "pilot_dev"), default="dev")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-seeds", type=int, default=50)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--crash-tag", type=str, default=None)
    parser.add_argument("--min-gap", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/replays"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    return parser.parse_args()


def _resolve_seeds(args: argparse.Namespace) -> tuple[tuple[int, ...], str]:
    if args.seeds is not None:
        return tuple(int(s) for s in args.seeds[: args.num_seeds]), "explicit"
    if args.split != "pilot_dev" and args.splits_path.is_file():
        manifest = load_splits_manifest(args.splits_path)
        key = "dev_seeds" if args.split == "dev" else "eval_nominal_seeds"
        if key in manifest and manifest[key]:
            return tuple(int(s) for s in manifest[key][: args.num_seeds]), args.split
    return tuple(int(s) for s in DEFAULT_PILOT_DEV_SEEDS[: args.num_seeds]), "pilot_dev"


def main() -> None:
    args = parse_args()
    default_label_a, policy_a = resolve_policy(args.policy_a, device=args.device)
    default_label_b, policy_b = resolve_policy(args.policy_b, device=args.device)
    label_a = args.label_a or default_label_a
    label_b = args.label_b or default_label_b

    seeds, split_used = _resolve_seeds(args)
    eval_a = evaluate_policy(policy_a, seeds, speed_multiplier=args.speed)
    eval_b = evaluate_policy(policy_b, seeds, speed_multiplier=args.speed)

    print(f"Split: {split_used} ({len(seeds)} seeds @ {args.speed:.2f}x)", flush=True)
    print(format_crash_comparison_table(eval_a, eval_b, label_a, label_b), flush=True)

    divergences = find_matched_divergences(
        eval_a,
        eval_b,
        min_gap=args.min_gap,
        crash_tag=args.crash_tag,
        top_k=args.top_k,
    )
    if not divergences:
        print(
            f"\nNo matched divergences found with |delta| >= {args.min_gap}"
            + (f" and crash_tag={args.crash_tag!r}." if args.crash_tag else "."),
            flush=True,
        )
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    need_frames = not (args.no_png and args.no_gif)
    exported: list[dict[str, Any]] = []

    for rank, div in enumerate(divergences, start=1):
        trace_a = record_episode(
            policy_a,
            div.course_seed,
            policy_label=label_a,
            speed_multiplier=args.speed,
            capture_frames=need_frames,
        )
        trace_b = record_episode(
            policy_b,
            div.course_seed,
            policy_label=label_b,
            speed_multiplier=args.speed,
            capture_frames=need_frames,
        )
        print(f"\n--- Divergence #{rank} (delta={div.delta_survival:+d}) ---", flush=True)
        print(format_tick_window(trace_a, trace_b, window=args.window), flush=True)

        stem = f"seed{div.course_seed}_{args.speed:.2f}x_{label_a}_vs_{label_b}"
        png_path = None if args.no_png else str(
            save_side_by_side_filmstrip(trace_a, trace_b, args.output_dir / f"{stem}.png")
        )
        gif_path = None if args.no_gif else str(
            save_side_by_side_gif(trace_a, trace_b, args.output_dir / f"{stem}.gif")
        )
        exported.append(
            {
                **asdict(div),
                "png": png_path,
                "gif": gif_path,
            }
        )

    summary_path = args.output_dir / f"summary_{label_a}_vs_{label_b}_{args.speed:.2f}x.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "split": split_used,
                "speed_multiplier": args.speed,
                "label_a": label_a,
                "label_b": label_b,
                "eval_a_summary": {
                    k: eval_a[k]
                    for k in (
                        "n_episodes",
                        "mean_survival_ticks",
                        "std_survival_ticks",
                        "cap_reach_rate",
                        "mean_cleared_obstacles",
                        "crash_counts_by_pair",
                        "crash_tag_counts",
                    )
                },
                "eval_b_summary": {
                    k: eval_b[k]
                    for k in (
                        "n_episodes",
                        "mean_survival_ticks",
                        "std_survival_ticks",
                        "cap_reach_rate",
                        "mean_cleared_obstacles",
                        "crash_counts_by_pair",
                        "crash_tag_counts",
                    )
                },
                "divergences": exported,
            },
            handle,
            indent=2,
        )
    print(f"\nSaved replay outputs and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
