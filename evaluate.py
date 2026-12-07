"""Evaluate a frozen policy on the shared final suites (or the dev split).

Examples:
    python evaluate.py heuristic
    python evaluate.py random:0
    python evaluate.py dqn:checkpoints/dqn_nominal_seed0/best.pt --regime nominal --train-seed 0
    python evaluate.py ppo:checkpoints/ppo_varied_seed2/best.pt --regime varied --train-seed 2
    python evaluate.py heuristic --suite dev

Writes ``<out-dir>/<algo>_<regime>_seed<N>_eval.json`` (CONTRACT.md schema B).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.base import PolicyFn, make_random_policy
from agents.heuristic import timing_policy
from eval import FINAL_SUITES, evaluate_final, evaluate_suite, load_dev_suite, write_eval_log


def resolve(spec: str, device: str) -> tuple[str, PolicyFn, str | None]:
    """Return ``(algo, policy, checkpoint_path)`` for a policy specifier."""
    lowered = spec.strip().lower()
    if lowered in ("heuristic", "timing", "timing_policy"):
        return "heuristic", timing_policy, None
    if lowered == "random" or lowered.startswith("random:"):
        seed = int(spec.split(":", 1)[1]) if ":" in spec else 0
        return "random", make_random_policy(seed), None
    if ":" in spec and spec.split(":", 1)[0].lower() in ("dqn", "ppo"):
        algo, path = spec.split(":", 1)
        algo = algo.lower()
        if algo == "dqn":
            from agents.dqn import load_dqn_policy as loader
        else:
            try:
                from agents.ppo import load_ppo_policy as loader
            except ImportError as error:
                raise SystemExit(
                    "agents.ppo.load_ppo_policy is not available yet (see CONTRACT.md section 2)"
                ) from error
        return algo, loader(path, device=device), path
    raise SystemExit(f"Unsupported policy {spec!r}; use heuristic, random[:seed], dqn:<path> or ppo:<path>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="heuristic | random[:seed] | dqn:<ckpt.pt> | ppo:<ckpt.pt>")
    parser.add_argument("--regime", default="none", help="Training regime label: nominal | varied | none")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--suite", nargs="+", default=list(FINAL_SUITES),
                        help=f"Final suites to run (default: all), or 'dev'. Choices: {', '.join(FINAL_SUITES)}, dev")
    parser.add_argument("--manifest", type=Path, default=None, help="Defaults to splits/manifest.json")
    parser.add_argument("--out-dir", type=Path, default=Path("results/eval"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    algo, policy, checkpoint = resolve(args.policy, args.device)

    if args.suite == ["dev"]:
        result = evaluate_suite(policy, load_dev_suite(args.manifest))
        print(
            f"dev: {result['mean_survival_ticks']:.1f} +/- {result['std_survival_ticks']:.1f}  "
            f"cap={result['cap_reach_rate']:.2f}  tags={result['crash_tag_counts']}"
        )
        return

    from eval import load_final_suites

    suites = load_final_suites(args.manifest, tuple(args.suite))
    print(f"Evaluating {algo} ({args.policy}) regime={args.regime} train_seed={args.train_seed}")
    log_data = evaluate_final(
        policy,
        algo=algo,
        regime=args.regime,
        train_seed=args.train_seed,
        checkpoint=checkpoint,
        suites=suites,
        manifest_path=args.manifest,
    )
    seq = log_data["suites"].get("held_out_sequences")
    if seq:
        t = seq["transition_outcomes"]
        fmt = lambda g: "n/a" if g["crash_rate"] is None else f"{g['crash_rate']:.3f} ({g['crashed']}/{g['encountered']})"
        print(f"  held-out pair crash rate {fmt(t['held_out'])} vs seen pairs {fmt(t['seen'])}")
    path = write_eval_log(log_data, args.out_dir)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
