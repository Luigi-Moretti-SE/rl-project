# Generalization Under Distribution Shift in an Endless Runner: A Controlled Comparison of Double DQN and PPO

<!-- TODO: Fill in course code, team members, and final submission date before Dec 22 -->
**Course:** Reinforcement Learning — Final Project  
**Authors:** `[Member 1 — Environment, Splits & Eval]` · `[Member 2 — DQN & Failure Diagnostics]` · `[Member 3 — PPO, Plots & Presentation]`  
**Presentation Date:** December 15, 2026 *(tentative schedule)*  
**Report Date:** December 11, 2026 *(initial draft — ready for Q&A integration after Dec 15)*  
**Repository / Reproducibility Manifest:** `splits/manifest.json` (`sha256: 8857b675...`) · `37/37` unit tests passing

---

## Executive Summary

Can reinforcement learning policies trained on a deterministic endless runner generalize to unseen obstacle courses, faster game speeds, and unfamiliar hazard combinations—and does domain randomization during training help both off-policy value learning and on-policy policy gradients?

We investigate this through a controlled **2 × 2 generalization study** (**{Double DQN, PPO-Clip} × {Nominal, Varied}**), training **5 independent seeds** per configuration (`0–4`) for **300,000 environment ticks** each (**20 runs / 6,000,000 total ticks**) on a custom headless Gymnasium runner (`env/dino.py`) and evaluating frozen dev-selected checkpoints (`best.pt`) through a shared deterministic evaluator (`eval/`) across four 50-course suites: `held_out_nominal` (`1.00×`), `speed_1.15x`, `speed_1.25x`, and `held_out_sequences`.

Three empirical findings emerge:
1. **Domain randomization protects against speed shifts in both algorithms, at a modest cost to nominal DQN survival.** Under the `1.00× → 1.25×` speed shift, `Nominal DQN` loses **40.7%** of its mean survival (`540.1 → 320.2` ticks), whereas `Varied DQN` loses only **8.9%** (`447.1 → 407.3` ticks). Similarly, `Nominal PPO` drops **20.7%** (`522.3 → 414.0` ticks) while `Varied PPO` drops **8.8%** (`526.5 → 480.2` ticks) and achieves the highest mean survival at `1.15×` (`534.2`) and `1.25×` (`480.2`).
2. **Training on varied speeds and gaps does *not* close the combinatorial sequence-generalization gap.** When four specific 2-obstacle transitions (`rock→glider`, `thorn→rock`, `skimmer→thorn`, `glider→soarer`) are excluded from training and concentrated into `held_out_sequences` (`50.2%` of transitions) with matched marginal obstacle frequencies, every RL configuration suffers a **3.6×–4.9× higher crash rate on held-out pairs than on seen pairs** (`0.122–0.179` vs. `0.025–0.050`), whereas the rule-based `timing_policy` control shows nearly identical crash rates (`0.080` vs. `0.073`, `1.1×`).
3. **Domain randomization shifts *how* policies fail, and inter-seed variance remains large.** `Varied` training nearly eliminates `late_jump` crashes (`2` vs. `44` for DQN nominal on `held_out_nominal`, `0` vs. `5` for PPO), because speed/gap diversity encourages earlier preventive jumps—but this induces `jumped_into_soarer` (`100–156` crashes per 250 episodes) and `second_obstacle_landing` crashes at `1.25×`. Across all four RL groups, individual top seeds reach `972–1,256` ticks while weaker seeds plateau at `194–344` ticks.

As an optional sim-to-real stretch exploration, we also built a Manifest V3 Chrome Extension ([`extension/`](extension/)) and zero-dependency weight exporter ([`export_extension.py`](export_extension.py)) that deploys exported PyTorch DQN policies directly inside Chromium's live 60 FPS T-Rex runner (`Runner.instance_`) with a real-time Q-value HUD.

---

## 1. Problem Statement & Research Hypotheses

Endless runners like Chrome Dino appear simple on the surface, yet present a sharp timing and lookahead problem under accelerating speeds: jumping too late collides with ground hazards, jumping too early or too often lands onto a second obstacle, and high flying hazards punish unnecessary preventive jumps. Moreover, procedural generation benchmarks (Cobbe et al., 2020) show that agents trained on fixed generator distributions often overfit to seen layouts or transition statistics rather than learning robust, generalizable timing rules.

### Research Questions & Hypotheses
- **RQ1 (Speed & Layout Generalization):** To what extent do learned policies retain survival on unseen tracks (`held_out_nominal`), accelerated speeds (`1.15×`, `1.25×`), and unseen 2-obstacle combinations (`held_out_sequences`)?
- **RQ2 (Effect of Training Diversity):** Does episode-level domain randomization (`Varied`: randomized speed multiplier, gap range, and obstacle mix) improve out-of-distribution survival for both DQN and PPO, and what cost—if any—does it impose on the nominal game?
- **RQ3 (Algorithmic Comparison):** Under equal 300k-tick budgets and shared dev-only checkpoint selection, how consistently do off-policy Double DQN and on-policy PPO-Clip respond to the same distribution shifts across independent random seeds?

### Why a Custom Seeded Simulator Instead of Browser-Wrapped Gym
Existing Selenium/ChromeDriver wrappers (e.g., `gym-chrome-dino`) suffer from WebDriver IPC latency, 60 FPS real-time bottlenecks, and weak seed control. Building a headless, deterministic Python `gymnasium.Env` ([`env/dino.py`](env/dino.py)) delivers **~570–1,025 ticks/s** for DQN and **~6,000+ ticks/s** for PPO on CPU, decouples course layout seeds from algorithm seeds, supports exact speed scaling on identical obstacle geometries, and enables formal BFS reachability verification (`is_course_playable`).

---

## 2. Environment & MDP Formulation (`env/dino.py`)

We model the endless runner as a finite-horizon discrete-time MDP with fixed per-tick physics (`DinoConfig` defaults) and a `max_steps = 1500` truncation cap.

### 2.1 Runner Physics, Action Space & Reward
- **Runner Hitbox:** `RUNNER_WIDTH = 19`, `STANDING_HEIGHT = 29`, `DUCK_HEIGHT = 13`. Horizontal collision uses full-tick swept overlap (`obstacle.x < distance + RUNNER_WIDTH`) paired with post-action vertical intersection (`intersects_vertically`).
- **Action Space (`Discrete(3)`):**
  - `0` (`RUN`): maintain standing hitbox (`height = 29`); gravity applies if airborne.
  - `1` (`JUMP`): if `height == 0`, set vertical velocity `velocity = jump_velocity` (`15`).
  - `2` (`DUCK`): if `height == 0`, crouch (`hitbox_height = 13`); if airborne (`height > 0`), apply **mid-air fast-fall** (`velocity = min(velocity, -8)`).
- **Dynamics & Speed Curve:** `gravity = 2` per tick. At nominal `speed_multiplier = 1.0`, `initial_speed = 5.5` accelerates by `+0.0035` per tick up to `max_speed = 10.0`. Under a speed shift `m`, both initial speed, acceleration, and max speed scale linearly by `m` while obstacle coordinates remain fixed.
- **Reward & Termination:** `+1.0` per survived tick; `-10.0` upon collision (`terminated = True`). Reaching `1,500` ticks without crashing ends the episode with `truncated = True` (`+1.0` reward).

### 2.2 Hazard Types & Spacing
Unlike Chrome Dino's sparse 1-obstacle spacing, `DinoEnv` uses nominal `gap_range = (95, 190)` world units so a standard 16-tick jump forces **2-obstacle lookahead** and mid-air fast-fall rather than allowing a trivial 1-obstacle policy to saturate the benchmark.

| Hazard (`kind`) | Bottom `y` | Height | Width Range | Nominal Weight | Required Maneuver |
| --- | :---: | :---: | :---: | :---: | :--- |
| `rock` | `0` | `21` | `[17, 34]` | `4` (40%) | Jump over (`height > 21`) |
| `thorn` | `0` | `29` | `[13, 23]` | `2` (20%) | Jump over (`height > 29`, tighter clearance) |
| `skimmer` | `4` | `12` | `[17, 27]` | `1` (10%) | Jump over (`bottom < DUCK_HEIGHT = 13`) |
| `glider` | `19` | `14` | `[23, 32]` | `2` (20%) | Duck under (`13 <= bottom < 29`) |
| `soarer` | `39` | `15` | `[20, 31]` | `1` (10%) | Run/duck under (`bottom >= 29`; jumping collides) |

### 2.3 Observation Space (11-Feature Softsign Vector)
All baselines and learned agents receive the exact same `float32` 11-dimensional observation normalized via a fixed, monotonic softsign transform:

$$\tilde{v}_i = \frac{v_i}{s_i + |v_i|} \in (-1, 1)$$

where `OBSERVATION_SCALES` = `[64, 16, 10, 160, 48, 32, 32, 160, 48, 32, 32]` for `[height, velocity, speed, gap_1, bottom_1, width_1, height_1, gap_2, bottom_2, width_2, height_2]`. Unlike min-max clipping, softsign preserves monotonicity above `max_speed = 10.0` during `1.15×` and `1.25×` speed shifts. Missing obstacles encode as `0.0`, and every generated or scripted course extends past `1500 × 10.0 × 1.25 + 19 = 18,769` world units so `obs[7:11]` never drops to `[0, 0, 0, 0]` mid-episode.

![Real Simulator Gameplay Showcase](results/gameplay/01_gameplay_maneuvers_showcase.png)
*Figure 1: Real simulator gameplay frames from trained DQN agents (`dqn_nominal_seed0`) demonstrating all five hazard maneuvers plus mid-air fast-fall (`DUCK` while airborne), alongside live `[Q(RUN), Q(JUMP), Q(DUCK)]` bars.*

---

## 3. Experimental Design & Reproducibility Controls (`splits/`, `eval/`)

### 3.1 Frozen Disjoint Splits & Verification (`splits/manifest.json`)
To prevent train/test leakage and parameter drift, `splits/freeze.py` freezes all seeds, configs, SHA-256 course fingerprints, and explicit held-out sequence courses in [`splits/manifest.json`](splits/manifest.json) (recorded in [`splits/verification.json`](splits/verification.json)):

| Split | Size | Seed Range | Held-Out Transitions | Verified Playable Speeds |
| --- | :---: | :---: | :---: | :--- |
| `train` | `1,000` | `10000–10999` | Excluded | `1.25×` (`1,000/1,000`) |
| `dev` | `50` | `2000–2049` | Excluded | `1.00×`, `1.25×` (`50/50`) |
| `eval_nominal` | `50` | `3000–3049` | Excluded | `1.00×`, `1.15×`, `1.25×` (`50/50`) |
| `held_out_sequences` | `50` | `9000–9049` | Concentrated (`50.2%`) | `1.00×`, `1.25×` (`50/50`) |

- **Playability Verification (`is_course_playable`):** An exact BFS over reachable `(height, velocity)` states confirmed that an earlier aggressive `gap_range = (78, 140)` produced unavoidable collisions at `1.25×` (e.g., `seed=12`). Locking `Varied` gaps to `gap_min ∈ [91, 115]` and `gap_max ∈ [150, 210]` achieved `100%` reachability across all frozen splits and a `200/200` spot check of `Varied` training episodes at `1.25×`.
- **Sinkhorn-Balanced Sequence Suite:** `splits/builder.py` constructs `held_out_sequences` using a Sinkhorn-balanced Markov chain (`boost ≈ 9.17` on `rock→glider`, `thorn→rock`, `skimmer→thorn`, `glider→soarer`) whose stationary distribution equals the nominal weights `(0.4, 0.2, 0.1, 0.2, 0.1)`. Across the 50 courses, empirical frequencies match nominal (`rock .398 / thorn .190 / skimmer .102 / glider .206 / soarer .104`), **50.2%** of transitions are held-out pairs, and every course contains all four excluded pairs.

### 3.2 Controlled 2 × 2 Protocol & Evaluation Suites
- **Training Regimes (`RegimeCourseSampler`):**
  - **Nominal:** `speed_multiplier = 1.0`, `gap_range = (95, 190)`, `obstacle_weights = (4, 2, 1, 2, 1)`, held-out pairs excluded.
  - **Varied:** per episode, sample `speed_multiplier ~ U[0.90, 1.10]`, `gap_min ~ U{91..115}`, `gap_max ~ U{150..210}`, and jitter each obstacle weight by `U[0.75, 1.25]` around nominal, with held-out pairs excluded.
- **Shared Budgets & Selection:** Both DQN and PPO run **5 seeds (`0–4`) × 300,000 ticks** per regime (`6M` ticks total), evaluated every **25,000 ticks** on the identical 50-course `dev` split (`eval.evaluate_dev_checkpoint`). Only `best.pt` (highest `dev` mean survival) is evaluated on the four final suites via [`evaluate.py`](evaluate.py).
- **Standardized Diagnostics (`CrashStateTracker`):** Every episode logs survival ticks, cap-reach rate (`1,500` ticks), cleared obstacles, `(prev_obstacle → crash_type)` transitions, and failure tags (`late_jump`, `missed_duck`, `jumped_into_soarer`, `second_obstacle_landing`, `other_collision`).

---

## 4. Baselines, RL Algorithms & Engineering Challenges

### 4.1 Policies & Locked Hyperparameters
- **Random (`random:0`):** Uniform random action in `{0, 1, 2}` as a lower-bound smoke baseline.
- **Speed-Aware Timing Heuristic (`agents/heuristic.py:timing_policy`):** Decodes the first obstacle from `observation[:7]`, ducks if `DUCK_HEIGHT < bottom < STANDING_HEIGHT` and `gap <= speed`, and jumps if on the ground with `bottom <= DUCK_HEIGHT` and `0 <= gap <= 2.7 * speed`. It ignores obstacle #2 and does not memorize transitions, serving as a non-learned control.
- **Double DQN (`agents/dqn.py`, `train_dqn.py`):** MLP `11 → 128 → 128 → 3` (ReLU), `lr = 3e-4` (Adam), `gamma = 0.99`, `buffer_size = 100,000` (storing `terminated`-only masks so 1,500-tick truncations bootstrap), `batch_size = 64`, `learning_starts = 2,000`, `train_freq = 4`, Huber (`smooth_l1_loss`), gradient norm clip `1.0`, hard target sync (`tau = 1.0`) every `1,000` steps, and linear `eps` decay `1.0 → 0.02` over `40,000` ticks.
- **PPO-Clip (`agents/ppo.py`, `train_ppo.py`):** Shared-encoder actor–critic `11 → 128 → 128` (Tanh, orthogonal init) with policy and value heads, `lr = 1e-3`, `gamma = 0.99`, `gae_lambda = 0.95` (bootstrapping value on time-limit truncation), `clip_range = 0.2`, `entropy_coef = 0.01`, `value_coef = 0.5`, `max_grad_norm = 0.5`, `n_steps = 2,000`, `batch_size = 64`, `epochs = 10`. Evaluates deterministically via `argmax` over action logits.

### 4.2 Challenges, Debugging & Tuning Ablations
Consistent with empirical RL practice, several engineering and optimization challenges directly shaped our pipeline:

1. **Per-Reset BFS Bottleneck (`<280 sps` → `900+ sps`):** Running `is_course_playable()` (1,500-tick BFS) on every episode reset initially took `113.04 ms/call`, stalling early DQN training below `280` ticks/s during short `~25`-tick episodes. Moving full playability verification to offline `splits/freeze.py` and caching nominal filtered courses restored speed to **`~572–1,025 sps`** for DQN and **`~6,022–6,330 sps`** for PPO.
2. **Non-Monotonic Late-Training Oscillations & DQN Seed-5 Ablation:** Early 300k pilots swung sharply late in training (e.g., `dqn_nominal_seed0` peaked at `1,255.0` at `275k` before dropping to `201.2` at `300k` on `dev`). We tested Polyak soft target updates (`tau = 0.005`) and linear LR decay (`3e-4 → 5e-5` and `1e-4 → 2e-5`) on held-out tuning `seed=5` (`runs/dqn_tune/`). While `polyak_3e4` reached `799.4` on Nominal, it stalled early on Varied (`399.3` at `25k`, `76.9` final) because decaying LR slowed adaptation across varied speed/gap distributions. We therefore locked the `base` DQN hyperparameters (`lr=3e-4, tau=1.0`) and used `best.pt` dev selection across both algorithms.
3. **PPO Learning-Rate Tuning (Seed 5):** Comparing `lr = 3e-4` vs. `1e-3` over `150k` ticks on `seed=5` showed `1e-3` achieved higher dev survival in both Nominal (`228.2` vs. `201.7`) and Varied (`236.5` vs. `185.6`), so `1e-3` was locked for seeds `0–4`.
4. **Dev-Split Parity Fix:** Initial DQN runs evaluated `dev` checkpoints on unfiltered courses (`340.1` heuristic baseline) rather than the frozen transition-filtered `dev` suite (`413.0` heuristic baseline). Switching `train_dqn.py` to `eval.evaluate_dev_checkpoint` aligned `best.pt` selection identically across DQN and PPO.

![DQN Seed-5 Hyperparameter Tuning Ablation](results/plots/03_dqn_tuning_ablation.png)
*Figure 2: Controlled DQN tuning ablation on held-out `seed=5` (`runs/dqn_tune/`). Polyak + LR decay (`polyak_3e4`) improved Nominal peak (`799.4`) but degraded Varied adaptation (`76.9` final vs. `494.7` for `base`).*

### 4.3 Training Dynamics & Telemetry

![DQN vs PPO Dev Learning Curves](results/plots/01_dev_learning_curves.png)
*Figure 3: Mean ± sample std dev learning curves (`0 → 300k` ticks, seeds `0–4`) on the 50 frozen dev courses, with faint individual trajectories and `★` markers for each seed's selected `best.pt`.*

![Per-Seed Dev Grid](results/plots/02_training_all_seeds_grid.png)
*Figure 4: Individual seed `0–4` trajectories across all four regimes, showing peak (`★`) vs. final `300k` (`●`) checkpoints and mean CPU training wall time (`~48–50s` for PPO vs. `~300–552s` for DQN).*

![Training Stage Progression Filmstrip](results/training_screenshots/01_training_stage_progression.png)
*Figure 5: Behavioral progression on frozen `eval_nominal` Seed `3000` (`1.00×`) from untrained `Step 0` (immediate `t=24` crash) → `Step 50k` (`t=252`) → `Step 300k` Nominal/Varied (`t=1446` survival for `Varied`), showing rising Q-value scale and decisive action separation.*

<details>
<summary>Additional Training Telemetry & Live Console Capture (Click to expand)</summary>

![Training Telemetry Dashboard](results/training_screenshots/02_training_dashboard_telemetry.png)

![Training CLI Console Snapshot](results/training_screenshots/03_training_cli_snapshot.png)

</details>

---

## 5. Main Results: 2 × 2 Generalization Evaluation

Table 1 summarizes frozen `best.pt` performance across all four evaluation suites (`5` training seeds `0–4` × `50` shared courses per suite = `250` episodes per RL configuration; `50` courses for single-seed baselines).

| Policy / Regime | Held-Out Nominal (`1.00×`) | Speed `1.15×` | Speed `1.25×` | Speed Drop (`1.00× → 1.25×`) | Held-Out Sequences (`1.00×`) | Seq Crash Rate (`held_out` vs `seen`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random (`random:0`, 1 seed) | `24.8 ± 1.7` (`0.0%` cap) | `22.8 ± 4.8` | `20.5 ± 5.1` | `-17.5%` | `26.3 ± 6.6` | `1.000 vs 1.000` |
| Heuristic (`timing_policy`, 1 seed) | `392.0 ± 281.7` (`0.0%` cap) | `336.0 ± 205.8` | `247.7 ± 167.0` | `-36.8%` | `356.6 ± 284.9` | `0.080 vs 0.073` (`1.1×`) |
| **DQN Nominal** (5 seeds) | **`540.1 ± 451.9`** (`2.8%` cap) | `413.2 ± 291.5` | `320.2 ± 238.3` | `-40.7%` | **`476.2 ± 453.2`** (`2.0%` cap) | `0.179 vs 0.050` (`3.6×`) |
| **DQN Varied** (5 seeds) | `447.1 ± 306.9` (`4.0%` cap) | `467.7 ± 256.0` | `407.3 ± 204.9` | `-8.9%` | `290.5 ± 113.0` (`0.4%` cap) | `0.150 vs 0.035` (`4.4×`) |
| **PPO Nominal** (5 seeds) | `522.3 ± 404.5` (`5.6%` cap) | `491.9 ± 286.8` | `414.0 ± 229.5` | `-20.7%` | `462.0 ± 309.6` (`3.6%` cap) | `0.122 vs 0.025` (`4.9×`) |
| **PPO Varied** (5 seeds) | `526.5 ± 427.2` (`6.8%` cap) | **`534.2 ± 246.5`** | **`480.2 ± 192.5`** | **`-8.8%`** | `462.3 ± 453.5` (`4.8%` cap) | `0.126 vs 0.028` (`4.4×`) |

*Table 1: Mean ± sample std survival ticks across training seeds `0–4` (for RL configs) or across 50 courses (for baselines). Sequence crash rates are per-seed means.*

### Per-Seed Breakdown (`held_out_nominal` / `speed_1.25x` / `held_out_sequences`)

| Config | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **DQN Nominal** | `1244 / 719 / 1198` | `229 / 141 / 223` | `290 / 229 / 220` | `194 / 158 / 98` | `744 / 354 / 642` |
| **DQN Varied** | `972 / 698 / 480` | `451 / 483 / 299` | `240 / 245 / 253` | `228 / 182 / 229` | `344 / 429 / 191` |
| **PPO Nominal** | `253 / 305 / 234` | `248 / 324 / 280` | `675 / 471 / 713` | `267 / 188 / 208` | `1169 / 783 / 875` |
| **PPO Varied** | `1256 / 753 / 1269` | `250 / 301 / 226` | `564 / 609 / 203` | `282 / 375 / 303` | `280 / 362 / 311` |

### 5.1 Speed-Shift Robustness (`1.00× → 1.15× → 1.25×`)

![Survival vs Speed Shift](results/plots/04_survival_vs_speed.png)
*Figure 6: Survival under `1.15×` and `1.25×` speed shifts (mean ± std across seeds `0–4`, with individual seed means overlaid).*

- **Consistent domain-randomization benefit across both algorithms:** `Nominal DQN` suffers a steep `-40.7%` drop by `1.25×` (`540.1 → 320.2`), falling nearly down to the heuristic baseline (`247.7`), whereas `Varied DQN` retains `91.1%` of its nominal score (`447.1 → 407.3`) and even peaks slightly higher at `1.15×` (`467.7`). Similarly, `Varied PPO` cuts the `1.25×` degradation in half compared to `Nominal PPO` (`-8.8%` vs. `-20.7%`).
- **Nominal cost differs by algorithm:** For DQN, `Varied` training trades away `-93.0` ticks of nominal mean survival (`540.1 → 447.1`) and drops substantially on `held_out_sequences` (`476.2 → 290.5`), whereas `Varied PPO` matches `Nominal PPO` on `1.00×` (`526.5` vs. `522.3`) and `held_out_sequences` (`462.3` vs. `462.0`) while beating it at `1.15×` and `1.25×`.

![Suite Comparison and Cap Reach Rate](results/plots/05_suite_comparison_and_cap_rate.png)
*Figure 7: Mean survival (A) and `1,500`-tick episode cap completion rate (B) across all four suites. No configuration reaches the cap reliably at `1.25×` (`0%` cap rate across all 1,000+ episodes except 1 episode for `PPO Varied` at `1.15×`).*

![Nominal vs Shifted Survival Tradeoff](results/plots/10_nominal_vs_shift_tradeoff.png)
*Figure 8: Per-seed and mean ± std tradeoff between `held_out_nominal` (`1.00×`) survival and `speed_1.25x` (left) or `held_out_sequences` (right).*

### 5.2 Inter-Seed Variance & Statistical Caution

![Per-Seed Episode Distributions](results/plots/06_per_seed_episode_distributions.png)
*Figure 9: Episode-level survival distributions across all 50 courses per seed on `held_out_nominal` and `speed_1.25x` (`◆` = seed mean).*

In line with Agarwal et al. (2021), reporting individual training seeds reveals **substantial inter-seed spread** in both algorithms:
- Every RL group contains **1–2 breakout seeds** averaging `675–1,256` ticks on `held_out_nominal` (`dqn_nominal_seed0 = 1244.3`, `dqn_varied_seed0 = 971.9`, `ppo_nominal_seed4 = 1169.0`, `ppo_varied_seed0 = 1255.6`), alongside **3–4 lower-performing seeds** plateauing around `194–344` ticks.
- Because the per-seed error bars (`± 192–454` ticks) overlap heavily between DQN and PPO, we do **not** claim an overall algorithmic winner between DQN and PPO; rather, the **regime effect (`Varied` flattening speed degradation)** holds consistently inside both algorithm families.

### 5.3 Combinatorial Sequence Generalization Gap (`held_out_sequences`)

![Held-Out vs Seen Transition Crash Rates](results/plots/07_held_out_sequences_gap.png)
*Figure 10: (A) Per-encountered-transition crash rate on held-out vs. seen obstacle pairs; (B) pooled crash rate for each of the four excluded transitions.*

![Transition Crash Heatmaps](results/plots/09_transition_crash_heatmaps.png)
*Figure 11: Full 5 × 5 `(prev_obstacle → crash_type)` crash-rate matrices on `held_out_sequences`, with dashed blue boxes marking the four transitions excluded from training.*

- **Sharp RL generalization gap vs. flat heuristic control:** While `timing_policy` crashes at nearly identical rates on held-out (`0.080`) and seen (`0.073`) pairs (`1.1×`), every RL group crashes **3.6×–4.9× more often on held-out transitions**:
  - `DQN Nominal`: `0.179` vs. `0.050` (`3.6×`)
  - `DQN Varied`: `0.150` vs. `0.035` (`4.4×`)
  - `PPO Nominal`: `0.122` vs. `0.025` (`4.9×`)
  - `PPO Varied`: `0.126` vs. `0.028` (`4.4×`)
- **Transition-specific vulnerability:** `thorn→rock` transfers smoothly (`0.0%–1.7%` crash rate) because both are ground hazards with similar jump timing. By contrast, transitions requiring mid-air pose switching or height discrimination—especially `glider→soarer` (`9.1%` DQN Nom, `38.3%` DQN Var, `20.0%` PPO Nom, `26.6%` PPO Var) and `rock→glider` (`6.8%–20.1%`)—account for most of the combinatorial failure penalty. `Varied` training on speeds and gaps does **not** solve combinatorial pair novelty.

---

## 6. Failure-Mode Diagnostics & Matched-Course Replays

### 6.1 Pooled Crash-Tag Breakdown (`250` Episodes per RL Config, `50` for Heuristic)

| Suite | Policy | Cap (`1500t`) | `late_jump` | `missed_duck` | `jumped_into_soarer` | `second_obstacle_landing` | `other_collision` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `held_out_nominal` | DQN Nominal | 7 | 44 | 42 | 47 | 74 | 36 |
| `held_out_nominal` | DQN Varied | 10 | **2** | 10 | **100** | 64 | 64 |
| `held_out_nominal` | PPO Nominal | 14 | 5 | 23 | 102 | 49 | 57 |
| `held_out_nominal` | PPO Varied | 17 | **0** | **0** | **156** | 42 | 35 |
| `held_out_nominal` | Heuristic | 0 | 46 | 0 | 0 | 4 | 0 |
| `speed_1.25x` | DQN Nominal | 0 | 54 | 18 | 35 | 88 | 55 |
| `speed_1.25x` | DQN Varied | 0 | **2** | 10 | **97** | **111** | 30 |
| `speed_1.25x` | PPO Nominal | 0 | 1 | 19 | 99 | 90 | 41 |
| `speed_1.25x` | PPO Varied | 0 | **0** | **0** | **142** | **98** | 10 |
| `speed_1.25x` | Heuristic | 0 | 36 | 0 | 1 | 13 | 0 |

*Table 2: Selected crash-tag counts (`held_out_nominal` and `speed_1.25x`). Full 4-suite breakdown is in [`results/SUMMARY.md`](results/SUMMARY.md).*

![Episode Outcome & Failure-Mode Composition](results/plots/08_crash_tag_breakdown.png)
*Figure 12: Share of episode outcomes (`survived_to_cap` + 5 failure modes) across all four evaluation suites.*

Notice the clear mechanistic signature explaining **why** `Varied` training protects against speed shifts yet hurts nominal peak scores on some pairs:
- Exposure to `0.90×–1.10×` speeds and tighter `91`-unit gaps teaches `Varied` policies to initiate **earlier preventive jumps** (nearly eliminating `late_jump`: `44 → 2` in DQN, `5 → 0` in PPO, and `missed_duck`: `42 → 10` in DQN, `23 → 0` in PPO).
- However, jumping earlier/more reflexively pushes failures directly into **`jumped_into_soarer`** (`100` nominal / `97` at `1.25×` for `DQN Varied`; `156` nominal / `142` at `1.25×` for `PPO Varied`) and **`second_obstacle_landing`** at `1.25×` (`111` for DQN Varied, `98` for PPO Varied).

### 6.2 Matched-Course Official-Suite Failure Replays (`replay.py` / `generate_visuals.py`)

Below are four deterministic replays drawn directly from the frozen evaluation suites (`eval/`), showing exact frames and Q-values at the moment two policies diverge:

1. **Speed `1.25×` Advantage (`speed_1.25x`, Seed `3042`) — `dqn_varied_seed0` (`1155t`) vs. `dqn_nominal_seed0` (`667t`, `late_jump` on `soarer→thorn`):**  
   At `t=668` (`speed=9.79`), `Varied DQN` jumped 2 ticks earlier (`h=48`) and cleared the `thorn` cleanly, whereas `Nominal DQN` initiated its jump too late (`h=15`) and clipped the thorn.

![Speed 1.25x Crash Shot](results/gameplay/shot_01_speed125_crash.png)
![Speed 1.25x Filmstrip](results/gameplay/replay_01_speed125_varied_vs_nominal.png)

2. **Preventive-Jump Tradeoff (`held_out_nominal`, Seed `3009`) — `dqn_nominal_seed0` (`1285t`) vs. `dqn_varied_seed1` (`769t`, `jumped_into_soarer` on `rock→soarer`):**  
   `Nominal DQN` safely ducks/runs underneath the `soarer` (`h=0`), whereas `Varied DQN` jumps prematurely (`h=39, v=9`) and collides mid-air with the high flyer.

![Soarer Crash Shot](results/gameplay/shot_02_soarer_crash.png)

3. **Held-Out Sequence Failure (`held_out_sequences`, Seed `9026`) — `timing_policy` (`971t`) vs. `dqn_varied_seed0` (`286t`, `second_obstacle_landing` on `rock→glider`):**  
   On the held-out `rock→glider` transition, the heuristic clears the `rock` and immediately ducks on the ground (`h=0`), whereas `Varied DQN` is still descending (`h=34, v=-14`) and initiates `DUCK` too late to fast-fall beneath the unseen `glider`.

![Held-Out Sequence Crash Shot](results/gameplay/shot_03_sequence_crash.png)

4. **Learned Lookahead vs. 1-Obstacle Heuristic (`held_out_nominal`, Seed `3017`) — `dqn_nominal_seed0` (`1500t` CAP) vs. `timing_policy` (`59t`, `late_jump` on `rock→thorn`):**  
   `DQN Nominal` anticipates the `rock→thorn` spacing (`h=28` at `t=60`) and goes on to complete the full `1,500`-tick episode, while the heuristic jumps late (`h=15`) and crashes on the `thorn`.

![RL vs Heuristic Crash Shot](results/gameplay/shot_04_rl_vs_heuristic.png)

*(Animated side-by-side `.gif` loops and 6-frame filmstrips for all 4 replays are saved in [`results/gameplay/`](results/gameplay/) and indexed in [`results/gameplay/replays_summary.json`](results/gameplay/replays_summary.json).)*

---

## 7. Optional Stretch: Sim-to-Real Browser Transfer (Chrome MV3 Extension)

After completing the core 2 × 2 simulator study, we tested whether an exported DQN policy (`dqn_varied_seed0`) can transfer zero-shot to Chromium's real 60 FPS T-Rex Runner via a Manifest V3 Chrome Extension ([`extension/`](extension/), [`export_extension.py`](export_extension.py)):

- **Architecture:** `export_extension.py` serializes PyTorch MLP weights and `OBSERVATION_SCALES` to pure JSON (`extension/models.js`), verified by unit test (`tests/test_extension_export.py`) to match PyTorch `q_values()` within `< 1e-4`. Because Chrome blocks extensions on `chrome://dino` and isolates default content scripts from page globals, `extension/manifest.json` injects `agent.js` into `"world": "MAIN"` (with an `"ISOLATED"` bridge for popup controls) and also builds a single-file `console_bundle.js` for DevTools Console use.
- **State & Physics Adapter (`extension/adapter.js`):** Reads `Runner.instance_.tRex` and `Runner.instance_.horizon.obstacles[0..1]` at 60 FPS, transforms Chrome Dino's coordinate origin (top-down `yPos`) into `DinoEnv` feet height, pads missing second obstacles, and exposes live sim-to-real calibration sliders (`timeScale ≈ 2.12` for airtime ratio between ~33-frame Chrome jumps and ~15-tick `DinoEnv` jumps, `xOffset`, and `runMargin`).

![Live Chrome Dino Browser Transfer Gallery](results/gameplay/browser_dino_live_gallery.png)
*Figure 13: Live Chrome Dino browser gameplay driven by the exported `dqn_varied_seed0` policy and MV3 Shadow DOM HUD. Top-left: approaching cacti at Score `175` (`Speed 7.06`); Top-right: airborne `DUCK` fast-fall clearing a cactus (`Score 248`); Bottom-left: night-mode pterodactyl encounter (`Score 368`, `Speed 8.88`); Bottom-right: sim-to-real cactus collision (`Score 120`, `GAME OVER`).*

Live browser testing confirms that the exported policy clears cacti, triggers mid-air fast-falls, and survives into night mode (`Score 368`), while also exposing real sim-to-real sensitivity: variable-duration spacebar jumps (`Hold jump`), single-obstacle horizons (`horizon.obstacles.length == 1`), and discrete-tick vs. 60 FPS airtime scaling (`timeScale`) cause occasional tight cactus collisions (`Score 120`) without browser-side fine-tuning.

---

## 8. Limitations, Future Work & Post-Presentation Q&A

### Limitations
1. **High Seed-to-Seed Variance:** Both DQN and PPO exhibit bimodal seed outcomes under a 300k-tick budget (`~200–350` plateau seeds vs. `~1,000–1,250` breakout seeds), limiting statistical power for claiming small differences between algorithms.
2. **Hyperparameter Scope:** Only `seed=5` was used for small tuning grids (`tau`/LR for DQN; `lr` for PPO); larger replay ratios, cosine LR schedules with warmup, or PPO hidden-layer/observation normalization might stabilize weaker seeds.
3. **Transition Novelty:** Randomizing scalar speed and gap ranges does not mitigate unseen obstacle-pair combinations (`3.6×–4.9×` crash-rate penalty on `held_out_sequences`).

### Future Work
- **Compositional Generalization:** Test curriculum mixing, data augmentation over obstacle-2 features, or recurrent/attention encoders to close the `held_out_sequences` gap.
- **Stabilizing Seed Variance:** Evaluate longer training budgets (`1M` ticks), LayerNorm/SpectralNorm in Q-networks, or PPO reward normalization across 10+ seeds using IQM and performance profiles (Agarwal et al., 2021).
- **Sim-to-Real Fine-Tuning:** Export PPO policies alongside DQN into `extension/` and measure automated 50-episode browser survival curves with and without `timeScale` adaptation.

### Presentation Q&A & Team Contributions *(to complete after Dec 15 talk)*
<!-- TODO after Dec 15 presentation: Add questions raised during the 5-10 min Q&A and our responses here (required by final_project.pdf Logistics #3). -->
- **Q1:** *`[Question from Dec 15 Q&A]`* — `[Detailed technical answer + supporting evidence]`
- **Q2:** *`[Question from Dec 15 Q&A]`* — `[Detailed technical answer + supporting evidence]`

<!-- TODO: Confirm exact team member names and contribution breakdown -->
- **Member 1:** Seeded `DinoEnv` simulator, transition-holdout builders, frozen `splits/manifest.json` + playability verification, shared `eval/` harness.
- **Member 2:** Team contract (`CONTRACT.md`), Double DQN pipeline & seed-5 tuning, matched-course replay diagnostics (`replay.py`), plotting & MV3 Chrome extension transfer.
- **Member 3:** PPO-Clip pipeline (`agents/ppo.py`, `train_ppo.py`), PPO tuning & 10 official runs, presentation slides & analysis.

---

## 9. Reproducibility & References

### Reproduction Commands
```powershell
# 1. Verify frozen splits, playability, and Sinkhorn sequence suite (~30s)
.\.venv\Scripts\python -m splits.freeze

# 2. Run the full automated test suite (37 unit tests)
.\.venv\Scripts\python -m unittest discover -s tests -v

# 3. Train Double DQN / PPO across seeds 0-4 (example seed 0)
.\.venv\Scripts\python train_dqn.py --regime varied --seed 0 --lr 3e-4 --tau 1.0 --target-update-interval 1000 --num-threads 1
.\.venv\Scripts\python train_ppo.py --regime varied --seed 0 --lr 1e-3 --n-steps 2000 --num-threads 1

# 4. Evaluate frozen checkpoints & baselines through shared harness
.\.venv\Scripts\python evaluate.py heuristic
.\.venv\Scripts\python evaluate.py dqn:checkpoints/dqn_varied_seed0/best.pt --regime varied --train-seed 0

# 5. Regenerate all 10 analytical plots, tables, training visuals & replays
.\.venv\Scripts\python plot_results.py
.\.venv\Scripts\python generate_visuals.py

# 6. Export trained DQN checkpoints to Chrome MV3 extension bundle
.\.venv\Scripts\python export_extension.py
```

### References
1. Cobbe, K., Hesse, C., Hilton, J., & Schulman, J. (2020). *Leveraging Procedural Generation to Benchmark Reinforcement Learning*. ICML 2020.
2. Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice*. NeurIPS 2021.
3. Mnih, V., et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518(7540), 529–533.
4. van Hasselt, H., Guez, A., & Silver, D. (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI 2016.
5. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
