# Learnings & Research Notes

Persistent log of architectural decisions, prior-art research, and empirical findings so context is preserved across sessions.

---

## 1. Prior Art & Ecosystem Findings (Chrome Dino RL)

### Existing Approaches on GitHub
- **Browser-Wrapped Gym (`elvisyjlin/gym-chrome-dino`):** Wraps `chrome://dino` via Selenium/ChromeDriver + OpenCV. Suffers from WebDriver IPC latency and real-time FPS bottlenecks during training.
- **Pure-Python / Pygame Clones (`aome510/chrome-dino-game-rl`, `thomas-mauran/DinoAI`, `19-ade/gym-dino-game`):** Fast `gymnasium` training with DQN / Double DQN / PPO (PyTorch or Stable-Baselines3), but typically omit sim-to-real validation against the actual Chromium JS engine and often simplify physics.
- **In-Browser JS (`Runner.instance_` + TensorFlow.js):** Hooks directly into `Runner.instance_.tRex` and `Runner.instance_.horizon.obstacles` for zero-latency inference, but training inside a browser tab is slow.

### Why Our Hybrid Architecture Works Better
- **Train in Python (`env/` + `train.py`):** Headless `gymnasium` environment at thousands of FPS with deterministic seeds.
- **Deploy in Chrome (`extension/`):** Manifest V3 Chrome Extension running exported policies (JSON weights / ONNX) at 60 FPS inside a locally hosted copy of Chromium's `runner.js`.
- **Important Chrome Restriction:** Extensions cannot inject content scripts into `chrome://dino` (`chrome://*` URLs are blocked). Hosting the official Chromium T-Rex Runner HTML/JS locally (`http://localhost`) gives identical physics with full extension support.

---

## 2. Key Technical Pitfalls & Design Rules

1. **Sim-to-Real Physics Fidelity:**
   - Copy exact constants from Chromium's `runner.js` (gravity, initial jump velocity, fast-fall speed, acceleration curve, max speed, obstacle hitboxes, and 3 pterodactyl spawn heights: low / mid / high) into `env/` to minimize the sim-to-real gap.
2. **Day/Night Color Inversion (Pixel Mode):**
   - At score 700, Chrome Dino flips black-on-white ↔ white-on-black, causing naive CNN-DQN agents to crash immediately.
   - *Mitigation:* Detect background color (e.g., corner pixel) and invert dark frames during preprocessing, or train with random color-inversion augmentation.
3. **Frame Stacking & Frame Skipping:**
   - Single frames hide velocity/acceleration; stack 4 consecutive grayscale frames (`4 × 84 × 84`).
   - Frame-skip (`3–4`) speeds up training, but too large a frame-skip causes late reactions at high game speeds.
4. **State & Reward Design:**
   - Include the **next 2 obstacles** in the vector state so the agent doesn't jump over obstacle #1 directly into obstacle #2.
   - Pure `+1` per frame can encourage "bunny-hopping"; test small jump penalties (`-0.05`) or obstacle-clear bonuses as ablations.

---

## 3. Deep Research Findings (Chromium `offline.js`, RL Tuning, MV3 Extension)

### A. Exact Chromium `offline.js` Physics & Collision Spec
From Chromium's `Runner.config` and `Trex.collisionBoxes`:
- **Speed & Acceleration:**
  - `SPEED = 6` (initial speed)
  - `MAX_SPEED = 13`
  - `ACCELERATION = 0.001` (added per frame to `currentSpeed`)
  - `GAP_COEFFICIENT = 0.6` (controls minimum safe gap between obstacles as speed scales)
  - `INVERT_DISTANCE = 700` (triggers day/night color inversion every 700 units)
- **T-Rex Jump & Gravity:**
  - `GRAVITY = 0.6`
  - `INITIAL_JUMP_VELOCITY = 12` (upward thrust on jump)
  - `SPEED_DROP_COEFFICIENT = 3` (fast-fall multiplier when pressing Down in mid-air)
- **Two-Tier Hitbox Collision (`checkForCollision`):**
  - Broad outer bounding box check first, followed by fine-grained `CollisionBox(x, y, w, h)` checks:
  - `Trex.collisionBoxes.RUNNING` (6 boxes): `(22, 0, 17, 16)`, `(1, 18, 30, 9)`, `(10, 35, 14, 8)`, `(1, 24, 29, 5)`, `(5, 30, 21, 4)`, `(9, 34, 15, 4)`
  - `Trex.collisionBoxes.DUCKING` (1 box): `(1, 18, 55, 25)`
- **Obstacle Types:** `CACTUS_SMALL`, `CACTUS_LARGE`, `PTERODACTYL` (spawns after a score/speed threshold at 3 `yPos` altitudes: low, mid, high).

### B. RL Algorithms, Normalization & Hyperparameter Baselines
- **Vector State Normalization:** Min-max scale continuous features (`dx`, `width`, `height`, `y`, `speed`, `dino_y`, `dino_vy`) to `[0, 1]` or `[-1, 1]` so gradients stay well-conditioned as distances span `0–600+` px.
- **DQN / Double DQN Baseline:**
  - `lr = 1e-4` to `5e-4` (Adam), `gamma = 0.99`, `batch_size = 32` or `64`, replay buffer `50k–100k`, target update every `1,000–2,500` steps, epsilon decay `1.0 -> 0.02` over `20k–50k` steps.
- **PPO Baseline (Stable-Baselines3 / VecEnv):**
  - `lr = 3e-4`, `gamma = 0.99`, `gae_lambda = 0.95`, `clip_range = 0.2`, `n_steps = 2048`, `batch_size = 64`, `n_epochs = 10`, `ent_coef = 0.01` (keeps exploration alive early on).
- **Stability Tricks:**
  - Reward scaling/clipping (e.g., `[-1, 1]` or `+0.1`/`+1.0` alive, `-10`/`-50` crash).
  - Gradient norm clipping (`0.5` or `1.0`).
  - Always pass `game_speed` in vector observations so the policy adapts jump timing as speed scales from `6` to `13`.

### C. Manifest V3 Chrome Extension Architecture
- **The MV3 `world: "MAIN"` Pattern:**
  - By default, MV3 content scripts run in an `ISOLATED` world and **cannot** see `window.Runner.instance_`.
  - Setting `"world": "MAIN"` in `manifest.json` under `content_scripts` executes the agent script directly in the page's JS context so it can read `Runner.instance_.tRex` and `Runner.instance_.horizon.obstacles` at 60 FPS with zero overhead.
  - *Tradeoff:* `MAIN` world scripts cannot call `chrome.*` APIs directly. If the popup/UI needs to switch policies or toggle the agent, pair a `MAIN` world runner script with an `ISOLATED` world bridge using `window.postMessage()`.

---

## 4. Adopted Simulation Environment (`seeded-dino-runner` / `env/dino.py`)

Following `PROJECT_PLAN.md`, the team adopted the custom deterministic Gymnasium runner from `origin/seeded-dino-runner` (`env/dino.py`) as the core simulator for the 2×2 `{DQN, PPO} × {Nominal, Varied}` generalization study (keeping browser transfer as an optional post-experiment stretch goal):

- **Runner & Physics (`DinoConfig` defaults):**
  - Hitboxes: `RUNNER_WIDTH = 19`, `STANDING_HEIGHT = 29`, `DUCK_HEIGHT = 13` (swept horizontal collision per tick).
  - Dynamics: `initial_speed = 5.5`, `max_speed = 10.0`, `acceleration = 0.0035`, `jump_velocity = 15`, `gravity = 2`, `fast_fall_velocity = 8`, `max_steps = 1500`.
- **5 Hazard Types (`OBSTACLE_TYPES`, nominal weights `(4, 2, 1, 2, 1)`, `gap_range = (95, 190)`):**
  - `rock` (`bottom=0, h=21, w∈[17,34]`) & `thorn` (`bottom=0, h=29, w∈[13,23]`): ground hazards (must jump).
  - `skimmer` (`bottom=4, h=12, w∈[17,27]`): low flyer (`bottom < DUCK_HEIGHT`, must jump).
  - `glider` (`bottom=19, h=14, w∈[23,32]`): mid flyer (`DUCK_HEIGHT <= bottom < STANDING_HEIGHT`, duck under).
  - `soarer` (`bottom=39, h=15, w∈[20,31]`): high flyer (`bottom >= STANDING_HEIGHT`, safe to run under; jumping collides).
- **11-Feature Softsign Observation (`v / (scale + |v|)`):**
  - Order: `[height, velocity, speed, gap_1, bottom_1, width_1, height_1, gap_2, bottom_2, width_2, height_2]` (`0.0` for missing obstacles).
  - `OBSERVATION_SCALES = [64, 16, 10, 160, 48, 32, 32, 160, 48, 32, 32]` — preserves monotonicity beyond nominal `max_speed` during `1.15×` and `1.25×` speed-shift evaluations.
- **Reachability Constraint:**
  - `gap_range = (78, 140)` at `1.25×` speed produces unavoidable collisions (e.g., `course_seed=12`), whereas `(95, 190)` and `(91, 145)` passed full-course reachability (`course_is_playable`) across `1.00×`, `1.15×`, and `1.25×`. Always validate frozen train/dev/eval course splits with `course_is_playable` before training.
- **Sequence Holdout & Missing-Obstacle Invariants (2026-11-27):**
  - Default `generate_course()` samples obstacles i.i.d. from `OBSTACLE_TYPES`, meaning every consecutive pair/triple can appear in training unless explicitly filtered out via rejection sampling for the `Held-out obstacle sequences` split.
  - Because `DinoEnv.reset()` populates generated courses past `max_distance + RUNNER_WIDTH`, `obs[7:11] = [0, 0, 0, 0]` never appears mid-episode during training; any scripted `options["course"]` must likewise span past `max_steps * max_speed * speed_multiplier + RUNNER_WIDTH`. Under softsign normalization `v / (scale + |v|)`, `gap_2 = 0.0` is ambiguous with a 2nd obstacle immediately at the runner's front, which would also require sentinel padding or adaptation before any optional Chrome transfer (`horizon.obstacles` often has length 1).

---

## 5. Step 0 Contract & Step 1 Double DQN Pilot (2026-11-27)

- **Shared Team Contract (`CONTRACT.md`, `agents/base.py`, `requirements.txt`):**
  - Locked Python dependencies: `gymnasium>=1.2,<2`, `numpy>=1.24,<3`, `torch>=2.2,<3` (`torch 2.15.0` installed), and `matplotlib>=3.8,<4` (`matplotlib 3.11.2` installed).
  - Kept `agents/base.py` PyTorch-free with a framework-agnostic `PolicyFn = Callable[[np.ndarray], int | Action]` interface so `eval/` and plotting scripts consume `timing_policy`, `make_random_policy`, `DQNAgent`, and future PPO agents identically.
  - Standardized `splits/manifest.json` keys (`held_out_transitions`, `train_seeds`, `dev_seeds`, `eval_nominal_seeds`, `eval_sequence_courses`) and matching `<algo>_<regime>_seed<N>_{dev,eval}.json` log schemas.
- **Double DQN Implementation (`agents/dqn.py`, `train_dqn.py`, `agents/course_sampler.py`, `agents/diagnostics.py`):**
  - Uses `11 -> 128 -> 128 -> 3` Double DQN with Huber (`smooth_l1_loss`) TD error, gradient norm clipping (`1.0`), linear epsilon decay (`1.0 -> 0.02` over `40,000` ticks), and `weights_only=True` safe checkpoint saving plus `q_values(obs)` for post-hoc crash diagnostics.
  - Replay buffer stores only `terminated` (collision) as the terminal mask rather than `terminated or truncated`, ensuring `1,500`-tick episode truncations properly bootstrap future values.
  - `build_filtered_course()` applies transition rejection sampling and appends one extra obstacle past `max_distance + RUNNER_WIDTH` so `obs[7:11]` never collapses to `[0, 0, 0, 0]` mid-episode.
- **Profiling & `50,000`-Tick Pilot Benchmark (`train_dqn.py --regime nominal --seed 0 --total-timesteps 50000 --eval-interval 25000 --dev-episodes 20`):**
  - *Bottleneck lesson:* Running `is_course_playable()` (1,500-tick BFS) per episode reset takes `113.04 ms/call`, which stalled early exploration (`~25`-tick episodes) below `280 ticks/sec`. Moving `is_course_playable()` to offline split verification / tests and caching nominal filtered courses restored speed (`build_filtered_course`: `2.02 ms/call`; greedy `act`: `3,793 acts/s`; batched updates: `1,659 env_sps`; end-to-end training with `torch.set_num_threads(1)`: **`900 sps`**).
  - *Measured `50k` pilot progression:* `step=0`: `31.8 ± 13.5` (`eps=1.000`) -> `step=25,000`: `28.1 ± 1.4` (`loss=0.4338`, `27.5s`) -> `step=50,000`: **`94.0 ± 100.7`** (`loss=0.4409`, `55.5s` total, `900 sps`). At `~900 sps`, a full `300,000`-tick run projects to **`~5.6 min`** (`~56 min` for all 10 DQN runs across `Nominal` and `Varied` × 5 seeds).
- **Step 2 Matched-Course Failure Replay (`agents/replay.py`, `replay.py`, `agents/diagnostics.py:CrashStateTracker`):**
  - `CrashStateTracker` keeps `evaluate_policy` and `record_episode` 100% consistent on `prev_obstacle` and `crash_tag`.
  - `replay.py` compares any two policies (`heuristic`, `random[:seed]`, or `.pt` checkpoint paths) on matched seeds/speeds, prints side-by-side crash tables + per-tick Q-values (`[Q(RUN), Q(JUMP), Q(DUCK)]`), and exports headless `.png` filmstrips, `.gif` animations, and `summary_*.json`.
  - Pilot check (`timing_policy` vs 50k `dqn_nominal_seed0_best` on 20 `pilot_dev` seeds @ `1.00×`): `timing_policy` reached `351.8 ± 175.7` (all 20 crashes were `late_jump` on `thorn`), whereas the 50k DQN pilot (`94.0 ± 100.7`) crashed 12× from `jumped_into_soarer` and 8× `other_collision` (e.g., Seed `2011`, tick 34: airborne over a `glider` with `Q(DUCK)` negative, landing onto it at tick 34 instead of fast-falling).

---

## 6. Step 3 Full 300k-Tick Nominal & Varied Pilot Study (2026-11-27)

- **Wall-Clock Performance (`num_threads=1`, 50-seed `dev` eval every `25,000` ticks):**
  - `Nominal DQN 300k` (`seed=0`): **`327.3s` (`5m 27s`, `917 sps`)**; peaked at **`1113.9 ± 325.9`** (`12.0%` cap rate) at step `275,000` before dropping to `176.7 ± 187.2` at step `300,000`.
  - `Varied DQN 300k` (`seed=0`): **`365.0s` (`6m 05s`, `822 sps`)**; climbed to its peak of **`821.6 ± 400.2`** (`10.0%` cap rate) at step `300,000` (`518.7` at `275k`).
- **50-Seed `pilot_dev` Comparison Across Speed Shifts (`best.pt` checkpoints):**

| Policy | `1.00×` Mean ± Std (Cap%) | `1.15×` Mean ± Std (Cap%) | `1.25×` Mean ± Std (Cap%) | Dominant Crash Tags (`1.00× → 1.25×`) |
| --- | --- | --- | --- | --- |
| `timing_policy` | `340.1 ± 182.7` (`0.0%`) | `332.9 ± 193.5` (`0.0%`) | `304.8 ± 197.6` (`0.0%`) | `late_jump` (`48 → 32`), `second_obstacle_landing` (`2 → 18`) |
| `Nominal DQN 300k` (`275k` best) | **`1113.9 ± 325.9`** (`12.0%`) | **`900.8 ± 175.9`** (`0.0%`) | **`707.4 ± 135.4`** (`0.0%`) | `second_obstacle_landing` (`24 → 25`), `late_jump` (`18 → 23`) |
| `Varied DQN 300k` (`300k` best) | **`821.6 ± 400.2`** (`10.0%`) | **`729.8 ± 304.3`** (`0.0%`) | **`702.3 ± 235.5`** (`0.0%`) | `second_obstacle_landing` (`31 → 47`), mostly `* -> glider` |

- **Key Takeaways for Milestone 2 Tuning (`Nov 30 – Dec 4`):**
  1. **Large headroom over heuristic:** Un-tuned Double DQN already exceeds `timing_policy` by **2.3×–3.3×** across all speeds (`702–1,114` vs. `305–340` ticks).
  2. **Non-monotonic late training requires stabilization & `best.pt` selection:** `Nominal DQN` swung from `1,113.9` (`275k`) down to `176.7` (`300k`), and `Varied DQN` oscillated mid-run (`308.3` at `75k` → `28.2` at `125k` → `821.6` at `300k`). Test gentler learning-rate schedules / cosine decay, Polyak soft target updates (`tau < 1`), or smaller `lr` (`1e-4` vs `3e-4`) during `dev` tuning, and clarify with the team whether `eval/` evaluates `best.pt` (checkpoint selected on `dev`) vs `final.pt`.
  3. **Speed-shift degradation signature:** `Varied DQN` dropped only `14.5%` from `1.00×` to `1.25×` (`821.6 → 702.3`), vs. `Nominal DQN` dropping `36.5%` (`1113.9 → 707.4`), but `Varied` suffered `47/50` `second_obstacle_landing` crashes at `1.25×` (e.g., Seed `2033` @ `1.25×`, tick `254–255`: initiating mid-air `DUCK` too late over `glider`).

---

## 7. Frozen Splits & Shared Evaluator (Member 1, 2026-12-07)

- **Frozen manifest (`splits/manifest.json`, `python -m splits.freeze`):**
  - `train_seeds` `10000–10999` (1,000), `dev_seeds` `2000–2049`, `eval_nominal_seeds` `3000–3049`, `eval_sequence_courses` seeds `9000–9049` (stored as explicit obstacle lists). The train and dev ranges match the earlier pilot ranges, so the pilot numbers stay comparable, and `RegimeCourseSampler` now reads them from the manifest (`split_mode="dev"`).
  - Train, dev and eval-nominal courses are all `build_filtered_course(seed, DinoConfig(), excluded_transitions=held_out, max_speed_multiplier=1.25)`. **Design decision:** `held_out_nominal` uses the *training* distribution (held-out pairs removed) so it measures new tracks only, and `held_out_sequences` isolates the effect of unseen transitions.
  - Every course is playable (`is_course_playable`): train at `1.25×`, dev and sequences at `1.00×`/`1.25×`, and eval-nominal at `1.00×`/`1.15×`/`1.25×`. No seed needed replacing. A spot check of 200 `Varied` training episodes drawn from the frozen train seeds found all 200 playable at `1.25×`. `obs[7:11]` can never be all zeros before truncation, because `course[-2].right > max_speed × 1.25 × max_steps` holds for every course in every split.
  - SHA-256 fingerprints of the train, dev and eval-nominal courses are stored in the manifest. `eval/` refuses to run if `build_filtered_course` or `DinoConfig` defaults drift from the frozen layouts.
- **Held-out sequence generator (`splits.builder.sequence_transition_matrix`):** A Markov chain over obstacle kinds, built by Sinkhorn-balancing the i.i.d. flow `π_a·π_b`, with held-out pairs boosted (`boost≈9.17`). Its row and column sums both equal `π` (the nominal weights), so `π` is the stationary distribution. Across the 50 courses the obstacle frequencies are `rock .398 / thorn .190 / skimmer .102 / glider .206 / soarer .104` (nominal weights: `.4/.2/.1/.2/.1`), **50.2%** of transitions are held-out pairs, and every course contains all four pairs.
- **Shared evaluator (`eval/`, `evaluate.py`):** Wraps `agents.diagnostics.evaluate_policy`, so crash tags and pair counts stay identical to `replay.py`. It also adds `median_survival_ticks` and `transition_outcomes`, which gives the crash rate per encountered transition, split into `held_out` and `seen` pairs. This is the direct test for the sequence suite. The evaluator raises an error if any episode emits `obs[7:11] = 0`.
- **Baselines on the final suites (`results/eval/`):**

| Policy | `held_out_nominal` | `speed_1.15x` | `speed_1.25x` | `held_out_sequences` | Held-out vs seen pair crash rate |
| --- | --- | --- | --- | --- | --- |
| `timing_policy` | `392.0 ± 281.7` | `336.0 ± 205.8` | `247.7 ± 167.0` | `356.6 ± 284.9` | `0.080` vs `0.073` |
| `random:0` | `24.8 ± 1.7` | `22.8 ± 4.8` | `20.5 ± 5.1` | `26.3 ± 6.6` | — |

  - The heuristic does not memorize transitions, so it shows no penalty on held-out pairs (`0.080` vs `0.073`), which is the expected control. Its crashes move from `late_jump` toward `second_obstacle_landing` as speed rises (`4 → 9 → 13` of 50).
  - On the frozen (filtered) dev split the heuristic scores `413.0 ± 307.1`, against `340.1` on the earlier unfiltered `pilot_dev` courses. **`train_dqn.py` still scores dev checkpoints on unfiltered courses** (`evaluate_policy(dev_seeds, ...)` without `courses=`). Switch it to `eval.evaluate_dev_checkpoint` so `best.pt` selection uses the same dev courses as PPO.

## 8. PPO pilot (2026-12-07)

- PPO-Clip uses PyTorch, a shared actor–critic network, and `RegimeCourseSampler`. It samples actions during training and picks the most likely action on the 50 dev courses.
- At the time limit, GAE uses the value of the final observation. The trace stops at each reset. Rollouts use up to 2,000 ticks and can end early so dev checks happen every 25,000 ticks.
- With training seed 0, the starting model scored 26.2 ± 7.3 ticks. After 25,000 ticks, Nominal scored **34.4 ± 12.9** and Varied scored **42.0 ± 22.4**. The values show the mean and standard deviation across dev courses.
- The saved models gave the same scores after loading. Logs are in `runs/ppo_pilot/` and models are in `checkpoints/ppo_pilot/`. We used Python 3.10.21, Gymnasium 1.4.0, NumPy 2.2.6, and PyTorch 2.14.1.

## 9. PPO tuning and final runs (2026-12-08)

- We tested `3e-4` and `1e-3` for 150,000 ticks with seed 5 in both regimes. The higher rate gave the best dev score in Nominal (228.2 vs 201.7) and Varied (236.5 vs 185.6).
- The ten final runs used `--lr 1e-3`, seeds 0–4 in both regimes, and 300,000 ticks per run. Each final test used the model with the highest score on the 50 dev courses.
- Each model ran on the four final suites with 50 courses each. Dev logs are in `results/dev/` and final logs are in `results/eval/`. Saved models are in the local `checkpoints/` folder.
- On new nominal courses, survival was 522.3 ± 404.5 ticks for Nominal PPO and 526.5 ± 427.2 for Varied PPO. These are means and sample standard deviations across training seeds.

---

## 10. DQN Tuning & Official 10-Run Results (2026-12-09)

- **Alignment & Hyperparameter Stabilization (`agents/dqn.py`, `train_dqn.py`, `seed=5` on frozen `dev` suite, `300,000` ticks):**
  - Switched `train_dqn.py` dev checkpoint evaluation to `eval.evaluate_dev_checkpoint` / `load_dev_suite` (now scoring `best.pt` on the identical frozen filtered `dev` courses as `train_ppo.py`), logged `sampler_seed`, and exposed `--tau` (Polyak soft updates) and `--lr-end` (linear LR annealing).
  - Controlled `seed=5` tuning results (`runs/dqn_tune/`, excluded from official seeds `0–4`):
    - `base` (`lr=3e-4`, `tau=1.0`, `target_update_interval=1000`): Nominal peak **`441.6`** @ `300k` (`last3_mean=198.3`, `521.6s`); Varied peak **`634.5`** @ `50k` (`final=494.7`, `last3_mean=214.6`, `792.1s`).
    - `polyak_3e4` (`lr=3e-4 -> 5e-5`, `tau=0.005`): Nominal peak **`799.4`** @ `300k` (`last3_mean=350.1`, `585.9s`), but Varied stalled early (`399.3` @ `25k`, `76.9` final, `789.8s`), likely because decaying LR slowed adaptation across varied speed/gap distributions.
    - `polyak_1e4` (`lr=1e-4 -> 2e-5`, `tau=0.005`): Nominal peaked at `200.6` @ `225k` (`192.2` final, `556.2s`), too slow within `300k` ticks.
  - **Locked DQN config across both regimes:** `base` (`--lr 3e-4 --tau 1.0 --target-update-interval 1000 --num-threads 1`, `best.pt` selected on frozen `dev`).
- **Official 2×2 Final Evaluation (`results/eval/*_eval.json`, `5` training seeds `0–4` × `50` courses per suite, matching `manifest_sha256` `8857b675...`):**

| Algorithm / Regime | `held_out_nominal` (`1.00×`) | `speed_1.15x` | `speed_1.25x` | `held_out_sequences` (`1.00×`) | Sequences Crash Rate (`held_out` vs `seen`) |
| --- | --- | --- | --- | --- | --- |
| `random:0` (1 seed) | `24.8 ± 1.7` | `22.8 ± 4.8` | `20.5 ± 5.1` | `26.3 ± 6.6` | `1.000` vs `1.000` |
| `heuristic` (`timing_policy`, 1 seed) | `392.0 ± 281.7` | `336.0 ± 205.8` | `247.7 ± 167.0` | `356.6 ± 284.9` | `0.080` vs `0.073` |
| `dqn` Nominal (5 seeds) | **`540.1 ± 451.9`** (`0.028` cap) | `413.2 ± 291.5` | `320.2 ± 238.3` | **`476.2 ± 453.2`** (`0.020` cap) | `0.179` vs `0.050` |
| `dqn` Varied (5 seeds) | `447.1 ± 306.9` (`0.040` cap) | `467.7 ± 256.0` | `407.3 ± 204.9` | `290.5 ± 113.0` (`0.004` cap) | `0.150` vs `0.035` |
| `ppo` Nominal (5 seeds) | `522.3 ± 404.5` (`0.056` cap) | `491.9 ± 286.8` | `414.0 ± 229.5` | `462.0 ± 309.6` (`0.036` cap) | `0.122` vs `0.025` |
| `ppo` Varied (5 seeds) | **`526.5 ± 427.2`** (`0.068` cap) | **`534.2 ± 246.5`** | **`480.2 ± 192.5`** | **`462.3 ± 453.5`** (`0.048` cap) | `0.126` vs `0.028` |

*(5-seed entries report `mean ± sample std across training seeds 0–4`; single-seed baselines report `mean ± std across the 50 courses`. Held-out vs. seen crash rates are per-seed means across seeds `0–4`.)*

- **Key Cross-Method Findings from the 2×2 Study:**
  1. **Domain randomization protects against `1.15×`/`1.25×` speed shifts across both algorithms:** `Nominal DQN` loses **40.7%** from `1.00×` to `1.25×` (`540.1 → 320.2`), whereas `Varied DQN` loses only **8.9%** (`447.1 → 407.3`, peaking slightly higher at `1.15×`: `467.7`). Similarly, `Nominal PPO` drops **20.7%** (`522.3 → 414.0`) vs. `Varied PPO`'s **8.8%** drop (`526.5 → 480.2`).
  2. **Generalization gap on unseen obstacle transitions (`held_out_sequences`):** Unlike `timing_policy` (`0.080` vs `0.073`), every learned RL group exhibits a **3.6×–4.9× higher crash rate on held-out pairs than on seen pairs** (`dqn` Nominal `0.179 vs 0.050`, `dqn` Varied `0.150 vs 0.035`, `ppo` Nominal `0.122 vs 0.025`, `ppo` Varied `0.126 vs 0.028`), dominated by `rock->glider`, `glider->soarer`, and `skimmer->thorn`. Training on Varied speed/gaps does **not** close the combinatorial sequence-generalization gap.
  3. **Behavioral crash shift (`Varied` eliminates `late_jump` but induces `jumped_into_soarer`):** On `held_out_nominal` and `speed_1.25x` (`250` total episodes per regime), `Varied DQN` suffers only `2` `late_jump` crashes vs. `44`/`54` for `Nominal DQN`, because varied speed/gap exposure biases the policy toward earlier preventive jumps—shifting failures into `jumped_into_soarer` (`100` nominal, `97` at `1.25×`) and `second_obstacle_landing` (`111` at `1.25×`). `Varied PPO` exhibits the same `jumped_into_soarer` signature (`156` nominal, `142` at `1.25×`).
  4. **High seed variance in both off-policy DQN and on-policy PPO:** Individual top seeds reach high survival (`dqn_nominal_seed0`: `1244.3`, `dqn_varied_seed0`: `971.9`, `ppo_nominal_seed4`: `1169.0`, `ppo_varied_seed0`: `1255.6`), while weaker seeds plateau around `194–344` ticks (`dqn` mean peak dev across seeds: `533.5` Nominal / `394.0` Varied).

---

## 11. Final Plots, Training Visuals, Gameplay Replays & Extension Commit (2026-12-11)

- **Chrome Extension Committed (`ee48a24` on `main`):** `export_extension.py`, `extension/`, and `tests/test_extension_export.py` (4/4 tests passing) were committed and pushed.
- **Analytical Plots & Tables (`plot_results.py` → `results/plots/`, `results/summary_tables.json`, `results/SUMMARY.md`):**
  - Generated 10 figures covering dev learning curves (`01`), per-seed grids (`02`), seed-5 DQN tuning ablation (`03`), survival vs. speed (`04`), suite & cap-rate comparisons (`05`), per-seed episode box/strip distributions (`06`), held-out vs. seen transition gap (`07`), crash-tag breakdown (`08`), 5×5 transition crash-rate heatmaps (`09`), and nominal-vs-shift tradeoffs (`10`).
- **Training Screenshots & Simulator Gameplay Replays (`generate_visuals.py` → `results/training_screenshots/`, `results/gameplay/`):**
  - Captured training stage progression (`01_training_stage_progression.png`: Step 0 → 50k → 300k Nominal → 300k Varied on frozen Seed 3000), a telemetry dashboard (`02_training_dashboard_telemetry.png`), and a real training CLI log snapshot (`03_training_cli_snapshot.png`).
  - Captured a 6-panel hazard & fast-fall gameplay showcase (`01_gameplay_maneuvers_showcase.png`) plus 4 official matched-course failure replays (`.png` filmstrip + `.gif` + zoomed crash screenshot):
    1. `Seed 3042 @ 1.25x` (`speed_1.25x`): `dqn_varied_seed0` (`1155t`) vs. `dqn_nominal_seed0` (`667t`, `late_jump` on `soarer->thorn`).
    2. `Seed 3009 @ 1.00x` (`held_out_nominal`): `dqn_nominal_seed0` (`1285t`) vs. `dqn_varied_seed1` (`769t`, `jumped_into_soarer` on `rock->soarer`).
    3. `Seed 9026 @ 1.00x` (`held_out_sequences`): `timing_policy` (`971t`) vs. `dqn_varied_seed0` (`286t`, `second_obstacle_landing` on held-out `rock->glider`).
    4. `Seed 3017 @ 1.00x` (`held_out_nominal`): `dqn_nominal_seed0` (`1500t` cap) vs. `timing_policy` (`59t`, `late_jump` on `rock->thorn`).
  - **Live Chrome Dino Browser Transfer Screenshots (`results/gameplay/browser_*.png`):**
    - Saved 4 live Chrome Dino gameplay captures running the exported `dqn_varied_seed0` policy via the MV3 HUD (`browser_01_cactus_approach.png`, `browser_02_airborne_fastfall.png`, `browser_03_pterodactyl_night.png`, `browser_04_cactus_gameover.png`) plus the 2×2 composite slide figure (`browser_dino_live_gallery.png`).
    - Observations from live browser runs: at `timeScale=2.12, runMargin=0.30` the agent reaches night mode (Score `368`, Speed `8.88`) and executes mid-air `DUCK` fast-falls (`timeScale=1.78, xOffset=62`, Score `248`), while tight cactus timings (`Score 120`, Speed `6.76`) illustrate the remaining sim-to-real timing sensitivity when transferring from discrete `DinoEnv` ticks to 60 FPS Chromium `Runner.instance_`.


