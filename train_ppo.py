"""Train PPO on Nominal or Varied courses and score it on the dev split."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

import gymnasium
import numpy as np
import torch

from agents.base import DEFAULT_TOTAL_TICKS, EVAL_INTERVAL_TICKS
from agents.course_sampler import RegimeCourseSampler
from agents.ppo import PPOAgent, PPOConfig, RolloutStep
from env.dino import DinoEnv
from eval import evaluate_dev_checkpoint, load_dev_suite
from splits import MANIFEST_PATH


def parse_args() -> tuple[argparse.Namespace, PPOConfig]:
    defaults = PPOConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=("nominal", "varied"), default="nominal")
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--total-timesteps", type=int, default=DEFAULT_TOTAL_TICKS)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL_TICKS,
                        help="ticks between dev checks (use 0 for start and end only)")
    parser.add_argument("--n-steps", type=int, default=2_000, help="maximum rollout length")
    parser.add_argument("--splits-path", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=defaults.hidden_dims)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--gae-lambda", type=float, default=defaults.gae_lambda)
    parser.add_argument("--clip-range", type=float, default=defaults.clip_range)
    parser.add_argument("--entropy-coef", type=float, default=defaults.entropy_coef)
    parser.add_argument("--value-coef", type=float, default=defaults.value_coef)
    parser.add_argument("--max-grad-norm", type=float, default=defaults.max_grad_norm)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be a nonnegative 64-bit integer")
    if min(args.total_timesteps, args.n_steps, args.num_threads) <= 0 or args.eval_interval < 0:
        parser.error("total timesteps, rollout length and threads must be positive, and eval interval must be nonnegative")
    try:
        config = PPOConfig(
            hidden_dims=tuple(args.hidden_dims),
            learning_rate=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            entropy_coef=args.entropy_coef,
            value_coef=args.value_coef,
            max_grad_norm=args.max_grad_norm,
            batch_size=args.batch_size,
            epochs=args.epochs,
        )
    except ValueError as error:
        parser.error(str(error))
    return args, config


def start_episode(sampler: RegimeCourseSampler, env: DinoEnv) -> tuple[DinoEnv, np.ndarray]:
    spec = sampler.sample_episode()
    if spec.config != env.config:
        env.close()
        env = DinoEnv(spec.config)
    observation, _ = env.reset(
        seed=spec.course_seed,
        options={
            "course_seed": spec.course_seed,
            "speed_multiplier": spec.speed_multiplier,
            "course": spec.course,
        },
    )
    return env, observation


def main() -> None:
    args, config = parse_args()
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(args.num_threads)

    suite = load_dev_suite(args.splits_path)
    sampler_seed = args.seed * 1009 + 17
    sampler = RegimeCourseSampler(
        regime=args.regime, sampler_seed=sampler_seed, splits_path=args.splits_path
    )
    agent = PPOAgent(config, seed=args.seed, device=args.device)
    run_tag = f"ppo_{args.regime}_seed{args.seed}"
    checkpoint_dir = args.checkpoint_dir / run_tag
    best_path = checkpoint_dir / "best.pt"
    final_path = checkpoint_dir / "final.pt"
    eval_steps = [0]
    if args.eval_interval > 0:
        eval_steps.extend(range(args.eval_interval, args.total_timesteps, args.eval_interval))
    eval_steps.append(args.total_timesteps)

    checkpoints = []
    best_survival = -float("inf")
    step = 0
    start_time = time.perf_counter()
    env, observation = start_episode(sampler, DinoEnv(suite.config))
    try:
        for target in eval_steps:
            while step < target:
                # End the rollout early when a dev check is due.
                length = min(args.n_steps, target - step)
                rollout = []
                for _ in range(length):
                    action, log_prob, value = agent.sample(observation)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    rollout.append(RolloutStep(
                        observation, action, log_prob, value, reward, next_obs, terminated, truncated
                    ))
                    if terminated or truncated:
                        env, observation = start_episode(sampler, env)
                    else:
                        observation = next_obs
                agent.update(rollout)
                step += length

            elapsed = time.perf_counter() - start_time
            metrics = evaluate_dev_checkpoint(
                agent.model.predict, step=step, wall_time_sec=round(elapsed, 3), suite=suite
            )
            checkpoints.append(metrics)
            mean_survival = metrics["mean_survival_ticks"]
            if mean_survival >= best_survival:
                best_survival = mean_survival
                agent.save(best_path, step=step, dev_metrics=metrics)
            print(
                f"[{run_tag}] step={step}/{args.total_timesteps} "
                f"dev={mean_survival:.1f}±{metrics['std_survival_ticks']:.1f} "
                f"cap={metrics['cap_reach_rate']:.2f} elapsed={elapsed:.1f}s",
                flush=True,
            )
    finally:
        env.close()

    agent.save(final_path, step=step, dev_metrics=checkpoints[-1])
    total_elapsed = time.perf_counter() - start_time
    log_data = {
        "algo": "ppo",
        "regime": args.regime,
        "train_seed": args.seed,
        "sampler_seed": sampler_seed,
        "total_timesteps": args.total_timesteps,
        "eval_interval": args.eval_interval,
        "split": suite.split,
        "dev_episodes": len(suite.seeds),
        "hyperparameters": {**asdict(config), "n_steps": args.n_steps},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
            "torch": str(torch.__version__),
        },
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(final_path),
        "wall_time_sec": round(total_elapsed, 3),
        "throughput_sps": round(step / total_elapsed, 1),
        "checkpoints": checkpoints,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / f"{run_tag}_dev.json"
    with TemporaryDirectory(dir=log_path.parent) as directory:
        temp_path = Path(directory) / log_path.name
        temp_path.write_text(json.dumps(log_data, indent=2) + "\n", encoding="utf-8")
        temp_path.replace(log_path)
    print(f"Saved dev log to {log_path} and checkpoints to {checkpoint_dir}", flush=True)


if __name__ == "__main__":
    main()
