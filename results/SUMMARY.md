# Dino RL — Final Experiment Summary & Visual Gallery

Generated directly from frozen `results/dev/` (20 logs), `results/eval/` (22 logs), and official `splits/manifest.json` courses.

## 1. Main 2×2 Evaluation Table (`mean ± std` Survival Ticks)

| Policy / Regime | Held-Out Nominal (`1.00x`) | Speed `1.15x` | Speed `1.25x` | Speed Drop (`1.00x -> 1.25x`) | Held-Out Sequences (`1.00x`) | Seq Crash Rate (`held_out` vs `seen`) |
| --- | --- | --- | --- | --- | --- | --- |
| Random (`random:0`, 1 seed) | 24.8 ± 1.7 (0.0% cap) | 22.8 ± 4.8 | 20.5 ± 5.1 | -17.5% | 26.3 ± 6.6 | 1.000 vs 1.000 |
| Heuristic (`timing_policy`, 1 seed) | 392.0 ± 281.7 (0.0% cap) | 336.0 ± 205.8 | 247.7 ± 167.0 | -36.8% | 356.6 ± 284.9 | 0.080 vs 0.073 |
| **DQN Nominal** (5 seeds) | 540.1 ± 451.9 (2.8% cap) | 413.2 ± 291.5 | 320.2 ± 238.3 | -40.7% | 476.2 ± 453.2 | 0.179 vs 0.050 (3.6x) |
| **DQN Varied** (5 seeds) | 447.1 ± 306.9 (4.0% cap) | 467.7 ± 256.0 | 407.3 ± 204.9 | -8.9% | 290.5 ± 113.0 | 0.150 vs 0.035 (4.4x) |
| **PPO Nominal** (5 seeds) | 522.3 ± 404.5 (5.6% cap) | 491.9 ± 286.8 | 414.0 ± 229.5 | -20.7% | 462.0 ± 309.6 | 0.122 vs 0.025 (4.9x) |
| **PPO Varied** (5 seeds) | 526.5 ± 427.2 (6.8% cap) | 534.2 ± 246.5 | 480.2 ± 192.5 | -8.8% | 462.3 ± 453.5 | 0.126 vs 0.028 (4.4x) |

## 2. Per-Seed Breakdown (`held_out_nominal` / `speed_1.25x` / `held_out_sequences`)

| Config | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- | --- |
| **DQN Nominal** | 1244 / 719 / 1198 | 229 / 141 / 223 | 290 / 229 / 220 | 194 / 158 / 98 | 744 / 354 / 642 |
| **DQN Varied** | 972 / 698 / 480 | 451 / 483 / 299 | 240 / 245 / 253 | 228 / 182 / 229 | 344 / 429 / 191 |
| **PPO Nominal** | 253 / 305 / 234 | 248 / 324 / 280 | 675 / 471 / 713 | 267 / 188 / 208 | 1169 / 783 / 875 |
| **PPO Varied** | 1256 / 753 / 1269 | 250 / 301 / 226 | 564 / 609 / 203 | 282 / 375 / 303 | 280 / 362 / 311 |

## 3. Crash-Tag Counts (Pooled Across 250 Episodes per RL Config, 50 for Heuristic)

| Suite | Policy | Cap (1500t) | `late_jump` | `missed_duck` | `jumped_into_soarer` | `second_obstacle_landing` | `other_collision` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `held_out_nominal` | DQN Nominal | 7 | 44 | 42 | 47 | 74 | 36 |
| `held_out_nominal` | DQN Varied | 10 | 2 | 10 | 100 | 64 | 64 |
| `held_out_nominal` | PPO Nominal | 14 | 5 | 23 | 102 | 49 | 57 |
| `held_out_nominal` | PPO Varied | 17 | 0 | 0 | 156 | 42 | 35 |
| `held_out_nominal` | Heuristic | 0 | 46 | 0 | 0 | 4 | 0 |
| `speed_1.15x` | DQN Nominal | 0 | 46 | 26 | 43 | 90 | 45 |
| `speed_1.15x` | DQN Varied | 0 | 3 | 11 | 103 | 104 | 29 |
| `speed_1.15x` | PPO Nominal | 0 | 3 | 15 | 98 | 85 | 49 |
| `speed_1.15x` | PPO Varied | 1 | 0 | 0 | 146 | 86 | 17 |
| `speed_1.15x` | Heuristic | 0 | 41 | 0 | 0 | 9 | 0 |
| `speed_1.25x` | DQN Nominal | 0 | 54 | 18 | 35 | 88 | 55 |
| `speed_1.25x` | DQN Varied | 0 | 2 | 10 | 97 | 111 | 30 |
| `speed_1.25x` | PPO Nominal | 0 | 1 | 19 | 99 | 90 | 41 |
| `speed_1.25x` | PPO Varied | 0 | 0 | 0 | 142 | 98 | 10 |
| `speed_1.25x` | Heuristic | 0 | 36 | 0 | 1 | 13 | 0 |
| `held_out_sequences` | DQN Nominal | 5 | 69 | 65 | 46 | 41 | 24 |
| `held_out_sequences` | DQN Varied | 1 | 7 | 18 | 94 | 57 | 73 |
| `held_out_sequences` | PPO Nominal | 9 | 1 | 50 | 86 | 43 | 61 |
| `held_out_sequences` | PPO Varied | 12 | 9 | 0 | 132 | 25 | 72 |
| `held_out_sequences` | Heuristic | 0 | 44 | 0 | 0 | 6 | 0 |

## 4. Analytical Plots (`results/plots/`)

- [01_dev_learning_curves.png](plots/01_dev_learning_curves.png) — DQN vs. PPO dev learning curves (`0 → 300k` ticks)
- [02_training_all_seeds_grid.png](plots/02_training_all_seeds_grid.png) — 2×2 per-seed dev trajectories + wall time & throughput
- [03_dqn_tuning_ablation.png](plots/03_dqn_tuning_ablation.png) — DQN seed-5 tuning ablation (`base` vs `polyak_3e4` vs `polyak_1e4`)
- [04_survival_vs_speed.png](plots/04_survival_vs_speed.png) — Survival vs. speed shift (`1.00x → 1.15x → 1.25x`)
- [05_suite_comparison_and_cap_rate.png](plots/05_suite_comparison_and_cap_rate.png) — Mean survival & cap-reach rates across all 4 suites
- [06_per_seed_episode_distributions.png](plots/06_per_seed_episode_distributions.png) — Episode-level spread across seeds 0–4
- [07_held_out_sequences_gap.png](plots/07_held_out_sequences_gap.png) — Held-out vs. seen transition crash rates + 4-pair breakdown
- [08_crash_tag_breakdown.png](plots/08_crash_tag_breakdown.png) — Failure-mode composition across all 4 suites
- [09_transition_crash_heatmaps.png](plots/09_transition_crash_heatmaps.png) — 5×5 transition crash-rate matrices (`held_out_sequences`)
- [10_nominal_vs_shift_tradeoff.png](plots/10_nominal_vs_shift_tradeoff.png) — Nominal vs. shifted survival tradeoff scatter

## 5. Training Screenshots (`results/training_screenshots/`)

- [01_training_stage_progression.png](training_screenshots/01_training_stage_progression.png)
- [02_training_dashboard_telemetry.png](training_screenshots/02_training_dashboard_telemetry.png)
- [03_training_cli_snapshot.png](training_screenshots/03_training_cli_snapshot.png)

## 6. Real Gameplay Screenshots & Failure Replays (`results/gameplay/`)

- [01_gameplay_maneuvers_showcase.png](gameplay/01_gameplay_maneuvers_showcase.png)
- [browser_01_cactus_approach.png](gameplay/browser_01_cactus_approach.png)
- [browser_02_airborne_fastfall.png](gameplay/browser_02_airborne_fastfall.png)
- [browser_03_pterodactyl_night.png](gameplay/browser_03_pterodactyl_night.png)
- [browser_04_cactus_gameover.png](gameplay/browser_04_cactus_gameover.png)
- [browser_dino_live_gallery.png](gameplay/browser_dino_live_gallery.png)
- [replay_01_speed125_varied_vs_nominal.gif](gameplay/replay_01_speed125_varied_vs_nominal.gif)
- [replay_01_speed125_varied_vs_nominal.png](gameplay/replay_01_speed125_varied_vs_nominal.png)
- [replay_02_soarer_varied_vs_nominal.gif](gameplay/replay_02_soarer_varied_vs_nominal.gif)
- [replay_02_soarer_varied_vs_nominal.png](gameplay/replay_02_soarer_varied_vs_nominal.png)
- [replay_03_held_out_sequence_crash.gif](gameplay/replay_03_held_out_sequence_crash.gif)
- [replay_03_held_out_sequence_crash.png](gameplay/replay_03_held_out_sequence_crash.png)
- [replay_04_rl_vs_heuristic.gif](gameplay/replay_04_rl_vs_heuristic.gif)
- [replay_04_rl_vs_heuristic.png](gameplay/replay_04_rl_vs_heuristic.png)
- [shot_01_speed125_crash.png](gameplay/shot_01_speed125_crash.png)
- [shot_02_soarer_crash.png](gameplay/shot_02_soarer_crash.png)
- [shot_03_sequence_crash.png](gameplay/shot_03_sequence_crash.png)
- [shot_04_rl_vs_heuristic.png](gameplay/shot_04_rl_vs_heuristic.png)
