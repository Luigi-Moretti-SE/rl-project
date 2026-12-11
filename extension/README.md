# Dino RL Chrome Extension (MV3)

Zero-backend Manifest V3 Chrome Extension that runs exported PyTorch DQN policies directly inside browser Chrome Dino (`Runner.instance_`) with a Shadow DOM HUD, live Q-value bars, and sim-to-real observation tuning.

## Files
- `../export_extension.py` — Exports PyTorch `.pt` DQN checkpoints to `models.js` (and rebuilds `console_bundle.js`).
- `models.js` — Auto-generated JSON weights + `OBSERVATION_SCALES`.
- `adapter.js` — Pure-JS Chrome-to-`DinoEnv` state adapter, MLP forward pass, and `heuristic` baseline.
- `agent.js` — `"world": "MAIN"` keyboard controller, apex jump hold, auto-restart, and Shadow DOM HUD.
- `bridge.js` — `"world": "ISOLATED"` storage sync and popup command bridge.
- `popup.html`, `popup.css`, `popup.js` — Extension toolbar popup.
- `console_bundle.js` — Single-file pasteable bundle for `chrome://dino` DevTools Console (where Chrome disables extensions).

## Load in Chrome (Unpacked)
1. Make sure `extension/models.js` is generated (already checked in, or run the export command below).
2. Open `chrome://extensions` in Chrome.
3. Enable **Developer mode** (top right).
4. Click **Load unpacked** and select this `extension/` folder.
5. Open a supported web Dino page (for example `https://chromedino.com/` or `https://elgoog.im/dinosaur-game/`).
6. Press **Space** once if the page is paused at start, then click **Start (Shift+B)** in the top-right HUD (or toggle from the extension popup).

## Fast Swap / Re-export Loop (When You Change Checkpoints or Code)
To swap which checkpoints appear in the dropdown or update weights after retraining:
```powershell
.\.venv\Scripts\python export_extension.py
```
Or pass custom `LABEL=PATH` pairs:
```powershell
.\.venv\Scripts\python export_extension.py `
  --model dqn_varied_seed0=checkpoints/dqn_varied_seed0/best.pt `
  --model dqn_nominal_seed0=checkpoints/dqn_nominal_seed0/best.pt `
  --model dqn_nominal_seed4=checkpoints/dqn_nominal_seed4/best.pt
```
Then:
1. Click the **Reload** icon on `Dino RL Agent` in `chrome://extensions` (only needed if `manifest.json`, `popup.*`, or `bridge.js` changed — wait: Chrome also caches content scripts per extension load, so always click **Reload** in `chrome://extensions`).
2. Refresh the Dino browser tab (`F5`).

## Built-in Offline `chrome://dino` Fallback
Chrome blocks all extensions from running on `chrome://` URLs. To test directly on `chrome://dino`:
1. Open `chrome://dino`, press `F12` → **Console**.
2. Copy the contents of `extension/console_bundle.js` and paste into the Console (if Chrome asks to allow pasting, type `allow pasting` first).
3. Press **Space** to start the game and toggle the HUD with **Shift+B**.

## Live Sim-to-Real Tuning Controls
- **Policy**: Switch between exported DQN models (`dqn_varied_seed0`, `dqn_nominal_seed0`) and `heuristic`.
- **`timeScale`** (default `2.12`): Rescales horizontal distance/width by airtime ratio between Chrome Dino (~33 frames) and `DinoEnv` (~15 ticks). Lower it if the dino jumps too early; raise it if it jumps too late.
- **`xOffset`** (default `0` px): Shifts the effective dino nose position left/right.
- **`runMargin`** (default `0.30`): Symmetric Q-value margin favoring `RUN` over near-tied `JUMP`/`DUCK` noise (`0.00` shows the raw unregularized Q-argmax policy).
- **`Hold jump`**: Holds `ArrowUp` until jump apex (or `DUCK` fast-fall) so Chrome Dino's variable-height jump clears full cactus groups.
- **`Auto-restart`**: Presses `Space` `650ms` after a crash so you can watch continuous episodes unattended.
