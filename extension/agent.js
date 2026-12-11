// MAIN-world Dino RL controller, keyboard dispatcher, and Shadow DOM HUD.
(() => {
  "use strict";

  if (typeof globalThis.__DINO_RL_AGENT_CLEANUP__ === "function") {
    globalThis.__DINO_RL_AGENT_CLEANUP__();
  }
  globalThis.__DINO_RL_AGENT_LOADED__ = true;

  const BRIDGE_SOURCE = "__DINO_RL_BRIDGE__";
  const ACTION_NAMES = ["RUN", "JUMP", "DUCK"];
  const adapter = globalThis.__DINO_RL_ADAPTER__;
  if (!adapter) {
    console.warn("[Dino RL] __DINO_RL_ADAPTER__ missing; aborting.");
    return;
  }

  const modelsGlobal = globalThis.__DINO_RL_MODELS__ || {
    defaultModel: "heuristic",
    models: {},
  };
  const modelKeys = Object.keys(modelsGlobal.models || {});
  const defaultPolicy =
    modelsGlobal.defaultModel && modelsGlobal.models?.[modelsGlobal.defaultModel]
      ? modelsGlobal.defaultModel
      : modelKeys[0] || "heuristic";

  let settings = adapter.mergeSettings({ policy: defaultPolicy });
  const stats = {
    episodes: 0,
    bestScore: 0,
    totalScore: 0,
    lastScore: 0,
  };

  let runnerCtx = null;
  let hudRefs = null;
  let heldUp = false;
  let heldDown = false;
  let prevCrashed = false;
  let restartTimer = null;
  let lastAction = 0;
  let lastQValues = [0, 0, 0];
  let lastSpeed = 0;
  let lastScore = 0;
  let lastHudPaintMs = 0;
  let rafId = null;

  function makeKeyEvent(type, key, code, keyCode) {
    const ev = new KeyboardEvent(type, {
      key,
      code,
      keyCode,
      which: keyCode,
      bubbles: true,
      cancelable: true,
    });
    if (ev.keyCode !== keyCode) {
      Object.defineProperty(ev, "keyCode", { get: () => keyCode });
      Object.defineProperty(ev, "which", { get: () => keyCode });
    }
    return ev;
  }

  function dispatchKeyToTargets(doc, win, type, key, code, keyCode) {
    const targets = [];
    if (doc) targets.push(doc);
    if (win && win !== doc) targets.push(win);
    for (const target of targets) {
      target.dispatchEvent(makeKeyEvent(type, key, code, keyCode));
    }
  }

  function setFallbackKeyUp(doc, win, down) {
    if (down && !heldUp) {
      if (heldDown) {
        dispatchKeyToTargets(doc, win, "keyup", "ArrowDown", "ArrowDown", 40);
        heldDown = false;
      }
      dispatchKeyToTargets(doc, win, "keydown", "ArrowUp", "ArrowUp", 38);
      heldUp = true;
    } else if (!down && heldUp) {
      dispatchKeyToTargets(doc, win, "keyup", "ArrowUp", "ArrowUp", 38);
      heldUp = false;
    }
  }

  function setFallbackKeyDown(doc, win, down) {
    if (down && !heldDown) {
      if (heldUp) {
        dispatchKeyToTargets(doc, win, "keyup", "ArrowUp", "ArrowUp", 38);
        heldUp = false;
      }
      dispatchKeyToTargets(doc, win, "keydown", "ArrowDown", "ArrowDown", 40);
      heldDown = true;
    } else if (!down && heldDown) {
      dispatchKeyToTargets(doc, win, "keyup", "ArrowDown", "ArrowDown", 40);
      heldDown = false;
    }
  }

  function releaseControls() {
    const runner = runnerCtx?.runner;
    const doc = runnerCtx?.doc || document;
    const win = runnerCtx?.win || window;
    const tRex = runner?.tRex;
    if (tRex && typeof tRex.startJump === "function") {
      if (tRex.ducking) {
        if (typeof tRex.setDuck === "function") tRex.setDuck(false);
        else tRex.ducking = false;
      }
      tRex.speedDrop = false;
    }
    setFallbackKeyUp(doc, win, false);
    setFallbackKeyDown(doc, win, false);
  }

  function applyActionToRunner(runner, doc, win, action, shouldHoldApex) {
    const tRex = runner?.tRex;
    if (tRex && typeof tRex.startJump === "function") {
      if (action === 2) {
        if (tRex.jumping) {
          if (Number(tRex.jumpVelocity || 0) >= 0 && !tRex.speedDrop) {
            if (typeof tRex.setSpeedDrop === "function") {
              tRex.setSpeedDrop();
            } else {
              tRex.speedDrop = true;
              tRex.jumpVelocity = Math.max(Number(tRex.jumpVelocity || 0), 1);
            }
          }
        } else if (!tRex.ducking) {
          if (typeof tRex.setDuck === "function") tRex.setDuck(true);
          else tRex.ducking = true;
        }
      } else if (action === 1) {
        if (tRex.ducking) {
          if (typeof tRex.setDuck === "function") tRex.setDuck(false);
          else tRex.ducking = false;
        }
        tRex.speedDrop = false;
        if (!tRex.jumping && !tRex.ducking) {
          tRex.startJump(Number(runner.currentSpeed || 6));
        }
      } else {
        if (tRex.ducking) {
          if (typeof tRex.setDuck === "function") tRex.setDuck(false);
          else tRex.ducking = false;
        }
        tRex.speedDrop = false;
        if (tRex.jumping && !shouldHoldApex && typeof tRex.endJump === "function") {
          tRex.endJump();
        }
      }
      return;
    }

    // Fallback to keyboard events on both document and window if tRex methods are unavailable.
    if (action === 2) {
      setFallbackKeyUp(doc, win, false);
      setFallbackKeyDown(doc, win, true);
    } else if (action === 1 || shouldHoldApex) {
      setFallbackKeyDown(doc, win, false);
      setFallbackKeyUp(doc, win, true);
    } else {
      setFallbackKeyDown(doc, win, false);
      setFallbackKeyUp(doc, win, false);
    }
  }

  function startOrRestartRunner() {
    if (!runnerCtx) return;
    const { runner, doc, win } = runnerCtx;
    releaseControls();
    if (runner?.crashed && typeof runner.restart === "function") {
      runner.restart();
      return;
    }
    dispatchKeyToTargets(doc, win, "keydown", " ", "Space", 32);
    setTimeout(() => {
      dispatchKeyToTargets(doc, win, "keyup", " ", "Space", 32);
      if (runner?.crashed && typeof runner.restart === "function") {
        runner.restart();
      } else if (runner && !runner.playing && !runner.crashed) {
        if (runner.tRex && typeof runner.tRex.startJump === "function") {
          runner.tRex.startJump(Number(runner.currentSpeed || 6));
        }
        if (typeof runner.playIntro === "function") {
          runner.playIntro();
        }
        if (typeof runner.play === "function") {
          runner.play();
        }
      }
    }, 80);
  }

  function clearPendingRestart() {
    if (restartTimer !== null) {
      clearTimeout(restartTimer);
      restartTimer = null;
    }
  }

  function postToIsolated(type, payload, requestId = null) {
    window.postMessage(
      {
        source: BRIDGE_SOURCE,
        direction: "to-isolated",
        type,
        requestId,
        payload,
      },
      "*"
    );
  }

  function buildStatusPayload() {
    const meanScore =
      stats.episodes > 0 ? Math.round((stats.totalScore / stats.episodes) * 10) / 10 : 0;
    return {
      runnerFound: Boolean(runnerCtx),
      settings: { ...settings },
      availableModels: [...modelKeys, "heuristic"],
      stats: {
        ...stats,
        meanScore,
        currentScore: lastScore,
        currentSpeed: Math.round(lastSpeed * 100) / 100,
        lastAction: ACTION_NAMES[lastAction] || "RUN",
        qValues: lastQValues.map((v) => Math.round(v * 100) / 100),
      },
    };
  }

  function notifySettingsChanged() {
    postToIsolated("SETTINGS_CHANGED", { settings: { ...settings } });
  }

  function resetAllStats() {
    stats.episodes = 0;
    stats.bestScore = 0;
    stats.totalScore = 0;
    stats.lastScore = 0;
  }

  function applySettings(nextPartial, { persist = true } = {}) {
    const wasEnabled = settings.enabled;
    settings = adapter.mergeSettings({ ...settings, ...nextPartial });
    if (!settings.policy || (settings.policy !== "heuristic" && !modelsGlobal.models?.[settings.policy])) {
      settings.policy = defaultPolicy;
    }
    if (wasEnabled && !settings.enabled) {
      clearPendingRestart();
      releaseControls();
    }
    if (!wasEnabled && settings.enabled && runnerCtx) {
      const { runner } = runnerCtx;
      if (runner && !runner.playing && !runner.crashed) {
        startOrRestartRunner();
      } else if (runner && runner.crashed && settings.autoRestart) {
        startOrRestartRunner();
      }
    }
    syncHudInputs();
    paintHud(true);
    if (persist) {
      notifySettingsChanged();
    }
  }

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (key === "className") {
        node.className = value;
      } else if (key === "textContent") {
        node.textContent = value;
      } else {
        node.setAttribute(key, String(value));
      }
    }
    for (const child of children) {
      if (child !== null && child !== undefined) {
        node.append(child);
      }
    }
    return node;
  }

  function createHud() {
    if (hudRefs || !document.body) return;
    const host = document.createElement("div");
    host.id = "dino-rl-hud-host";
    host.style.cssText = "position:fixed;top:12px;right:12px;z-index:2147483647;";
    const shadow = host.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = `
      :host { all: initial; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; }
      .card {
        width: 268px;
        background: rgba(15, 23, 42, 0.92);
        color: #e2e8f0;
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 10px;
        padding: 10px 12px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.38);
        font-size: 12px;
        line-height: 1.35;
        backdrop-filter: blur(6px);
      }
      .header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
      .title { font-weight: 700; font-size: 12.5px; color: #f8fafc; letter-spacing: 0.01em; }
      .badge { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; background: #334155; color: #cbd5e1; }
      .badge.run { background: #1e3a8a; color: #bfdbfe; }
      .badge.jump { background: #065f46; color: #a7f3d0; }
      .badge.duck { background: #92400e; color: #fde68a; }
      .controls { display: flex; gap: 6px; margin-bottom: 8px; }
      button {
        cursor: pointer;
        border: 1px solid rgba(148, 163, 184, 0.35);
        background: #1e293b;
        color: #f8fafc;
        border-radius: 6px;
        padding: 5px 9px;
        font-size: 11.5px;
        font-weight: 600;
      }
      button.primary { background: #0ea5e9; border-color: #0284c7; color: #082f49; flex: 1; }
      button.primary.active { background: #ef4444; border-color: #dc2626; color: #fff; }
      select {
        width: 100%;
        background: #0f172a;
        color: #f8fafc;
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 6px;
        padding: 4px 6px;
        font-size: 11.5px;
        margin-bottom: 8px;
      }
      .slider-row { margin-bottom: 6px; }
      .slider-head { display: flex; justify-content: space-between; font-size: 11px; color: #cbd5e1; }
      input[type="range"] { width: 100%; margin: 2px 0 0; accent-color: #38bdf8; }
      .checks { display: flex; justify-content: space-between; gap: 8px; margin: 6px 0 8px; font-size: 11px; }
      .checks label { display: flex; align-items: center; gap: 4px; cursor: pointer; }
      .q-list { display: grid; gap: 4px; margin-bottom: 8px; }
      .q-row { display: grid; grid-template-columns: 36px 1fr 48px; align-items: center; gap: 6px; font-size: 10.5px; }
      .q-track { height: 7px; background: #1e293b; border-radius: 999px; overflow: hidden; }
      .q-fill { height: 100%; width: 0%; background: #38bdf8; transition: width 40ms linear; }
      .q-fill.best { background: #22c55e; }
      .q-val { text-align: right; font-variant-numeric: tabular-nums; color: #cbd5e1; }
      .stats {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 3px 8px;
        padding-top: 6px;
        border-top: 1px solid rgba(148, 163, 184, 0.2);
        font-size: 11px;
        font-variant-numeric: tabular-nums;
      }
      .muted { color: #94a3b8; }
      .hint { margin-top: 5px; font-size: 10px; color: #94a3b8; text-align: center; }
    `;

    const actionBadge = el("span", { className: "badge", textContent: "PAUSED" });
    const toggleBtn = el("button", { className: "primary", type: "button", textContent: "Start (Shift+B)" });
    const resetBtn = el("button", { type: "button", title: "Reset adapter tuning & stats", textContent: "Reset" });
    const policySelect = el("select");

    for (const key of modelKeys) {
      policySelect.append(el("option", { value: key, textContent: key }));
    }
    policySelect.append(el("option", { value: "heuristic", textContent: "heuristic (baseline)" }));

    const timeScaleVal = el("span", { textContent: "2.12" });
    const timeScaleInput = el("input", { type: "range", min: "1.0", max: "3.5", step: "0.02" });
    const xOffsetVal = el("span", { textContent: "0" });
    const xOffsetInput = el("input", { type: "range", min: "-40", max: "80", step: "2" });
    const runMarginVal = el("span", { textContent: "0.30" });
    const runMarginInput = el("input", { type: "range", min: "0", max: "0.8", step: "0.05" });
    const autoRestartInput = el("input", { type: "checkbox" });
    const holdJumpInput = el("input", { type: "checkbox" });

    const qBars = [];
    const qVals = [];
    const qList = el("div", { className: "q-list" });
    for (const actionLabel of ACTION_NAMES) {
      const bar = el("div", { className: "q-fill" });
      const val = el("span", { className: "q-val", textContent: "0.0" });
      qBars.push(bar);
      qVals.push(val);
      qList.append(
        el(
          "div",
          { className: "q-row" },
          el("span", { textContent: actionLabel }),
          el("div", { className: "q-track" }, bar),
          val
        )
      );
    }

    const scoreVal = el("span", { textContent: "0" });
    const speedVal = el("span", { textContent: "0.00" });
    const epVal = el("span", { textContent: "0" });
    const bestVal = el("span", { textContent: "0 / 0" });

    const card = el(
      "div",
      { className: "card" },
      el("div", { className: "header" }, el("span", { className: "title", textContent: "Dino RL Agent" }), actionBadge),
      el("div", { className: "controls" }, toggleBtn, resetBtn),
      policySelect,
      el(
        "div",
        { className: "slider-row" },
        el("div", { className: "slider-head" }, el("span", { textContent: "timeScale (airtime ratio)" }), timeScaleVal),
        timeScaleInput
      ),
      el(
        "div",
        { className: "slider-row" },
        el("div", { className: "slider-head" }, el("span", { textContent: "xOffset (px)" }), xOffsetVal),
        xOffsetInput
      ),
      el(
        "div",
        { className: "slider-row" },
        el("div", { className: "slider-head" }, el("span", { textContent: "runMargin (anti-hop/duck)" }), runMarginVal),
        runMarginInput
      ),
      el(
        "div",
        { className: "checks" },
        el("label", {}, autoRestartInput, " Auto-restart"),
        el("label", {}, holdJumpInput, " Hold jump")
      ),
      qList,
      el(
        "div",
        { className: "stats" },
        el("div", {}, el("span", { className: "muted", textContent: "Score: " }), scoreVal),
        el("div", {}, el("span", { className: "muted", textContent: "Speed: " }), speedVal),
        el("div", {}, el("span", { className: "muted", textContent: "Episodes: " }), epVal),
        el("div", {}, el("span", { className: "muted", textContent: "Best / Avg: " }), bestVal)
      ),
      el("div", { className: "hint", textContent: "Shift+B toggles bot · Click game if keys stop" })
    );

    shadow.append(style, card);
    document.body.appendChild(host);

    hudRefs = {
      host,
      toggleBtn,
      resetBtn,
      actionBadge,
      policySelect,
      timeScaleInput,
      timeScaleVal,
      xOffsetInput,
      xOffsetVal,
      runMarginInput,
      runMarginVal,
      autoRestartInput,
      holdJumpInput,
      qBars,
      qVals,
      scoreVal,
      speedVal,
      epVal,
      bestVal,
    };

    hudRefs.toggleBtn.addEventListener("click", () => {
      hudRefs.toggleBtn.blur();
      applySettings({ enabled: !settings.enabled });
    });

    hudRefs.resetBtn.addEventListener("click", () => {
      hudRefs.resetBtn.blur();
      resetAllStats();
      applySettings({
        timeScale: adapter.DEFAULT_SETTINGS.timeScale,
        xOffset: adapter.DEFAULT_SETTINGS.xOffset,
        runMargin: adapter.DEFAULT_SETTINGS.runMargin,
        clearHorizon: adapter.DEFAULT_SETTINGS.clearHorizon,
        autoRestart: adapter.DEFAULT_SETTINGS.autoRestart,
        holdJumpToApex: adapter.DEFAULT_SETTINGS.holdJumpToApex,
      });
    });

    hudRefs.policySelect.addEventListener("change", () => {
      hudRefs.policySelect.blur();
      applySettings({ policy: hudRefs.policySelect.value });
    });

    hudRefs.timeScaleInput.addEventListener("input", () => {
      applySettings({ timeScale: Number(hudRefs.timeScaleInput.value) });
    });
    hudRefs.timeScaleInput.addEventListener("change", () => hudRefs.timeScaleInput.blur());

    hudRefs.xOffsetInput.addEventListener("input", () => {
      applySettings({ xOffset: Number(hudRefs.xOffsetInput.value) });
    });
    hudRefs.xOffsetInput.addEventListener("change", () => hudRefs.xOffsetInput.blur());

    hudRefs.runMarginInput.addEventListener("input", () => {
      applySettings({ runMargin: Number(hudRefs.runMarginInput.value) });
    });
    hudRefs.runMarginInput.addEventListener("change", () => hudRefs.runMarginInput.blur());

    hudRefs.autoRestartInput.addEventListener("change", () => {
      hudRefs.autoRestartInput.blur();
      applySettings({ autoRestart: hudRefs.autoRestartInput.checked });
    });

    hudRefs.holdJumpInput.addEventListener("change", () => {
      hudRefs.holdJumpInput.blur();
      applySettings({ holdJumpToApex: hudRefs.holdJumpInput.checked });
    });

    syncHudInputs();
    paintHud(true);
  }

  function syncHudInputs() {
    if (!hudRefs) return;
    hudRefs.policySelect.value = settings.policy;
    hudRefs.timeScaleInput.value = String(settings.timeScale);
    hudRefs.timeScaleVal.textContent = settings.timeScale.toFixed(2);
    hudRefs.xOffsetInput.value = String(settings.xOffset);
    hudRefs.xOffsetVal.textContent = String(Math.round(settings.xOffset));
    hudRefs.runMarginInput.value = String(settings.runMargin);
    hudRefs.runMarginVal.textContent = settings.runMargin.toFixed(2);
    hudRefs.autoRestartInput.checked = Boolean(settings.autoRestart);
    hudRefs.holdJumpInput.checked = Boolean(settings.holdJumpToApex);

    if (settings.enabled) {
      hudRefs.toggleBtn.textContent = "Pause (Shift+B)";
      hudRefs.toggleBtn.classList.add("active");
    } else {
      hudRefs.toggleBtn.textContent = "Start (Shift+B)";
      hudRefs.toggleBtn.classList.remove("active");
    }
  }

  function paintHud(force = false) {
    if (!hudRefs) return;
    const now = performance.now();
    if (!force && now - lastHudPaintMs < 75) return;
    lastHudPaintMs = now;

    if (!settings.enabled) {
      hudRefs.actionBadge.textContent = "PAUSED";
      hudRefs.actionBadge.className = "badge";
    } else if (runnerCtx?.runner && !runnerCtx.runner.playing && !runnerCtx.runner.crashed) {
      hudRefs.actionBadge.textContent = "WAITING";
      hudRefs.actionBadge.className = "badge";
    } else {
      const name = ACTION_NAMES[lastAction] || "RUN";
      hudRefs.actionBadge.textContent = name;
      hudRefs.actionBadge.className = `badge ${name.toLowerCase()}`;
    }

    const qMin = Math.min(...lastQValues);
    const qMax = Math.max(...lastQValues);
    const span = Math.max(1e-3, qMax - qMin);
    const bestAction = lastAction;

    for (let i = 0; i < 3; i += 1) {
      const pct = settings.policy === "heuristic"
        ? (i === lastAction ? 100 : 12)
        : Math.max(8, Math.round(((lastQValues[i] - qMin) / span) * 100));
      hudRefs.qBars[i].style.width = `${pct}%`;
      hudRefs.qBars[i].className = `q-fill${i === bestAction ? " best" : ""}`;
      hudRefs.qVals[i].textContent =
        settings.policy === "heuristic"
          ? (i === lastAction ? "PICK" : "-")
          : lastQValues[i].toFixed(1);
    }

    const meanScore = stats.episodes > 0 ? Math.round(stats.totalScore / stats.episodes) : 0;
    hudRefs.scoreVal.textContent = String(lastScore);
    hudRefs.speedVal.textContent = lastSpeed.toFixed(2);
    hudRefs.epVal.textContent = String(stats.episodes);
    hudRefs.bestVal.textContent = `${stats.bestScore} / ${meanScore}`;
  }

  function stepLoop() {
    if (!runnerCtx) {
      rafId = requestAnimationFrame(stepLoop);
      return;
    }

    const { runner, doc, win } = runnerCtx;
    const crashed = Boolean(runner.crashed);
    lastScore = adapter.getRunnerScore(runner);
    lastSpeed = Number(runner.currentSpeed || 0);

    if (crashed && !prevCrashed) {
      releaseControls();
      if (settings.enabled) {
        stats.episodes += 1;
        stats.lastScore = lastScore;
        stats.totalScore += lastScore;
        if (lastScore > stats.bestScore) {
          stats.bestScore = lastScore;
        }
        if (settings.autoRestart && restartTimer === null) {
          restartTimer = setTimeout(() => {
            restartTimer = null;
            if (settings.enabled && runnerCtx?.runner?.crashed) {
              startOrRestartRunner();
            }
          }, 650);
        }
      }
    }
    prevCrashed = crashed;

    if (settings.enabled && !crashed && runner.playing) {
      const { raw, obs, upcomingCount } = adapter.extractObservation(runner, settings);
      let action = 0;
      if (settings.policy === "heuristic") {
        action = upcomingCount === 0 ? 0 : adapter.heuristicAction(raw);
        lastQValues = [0, 0, 0];
        lastQValues[action] = 1;
      } else {
        const model = modelsGlobal.models?.[settings.policy];
        const q = adapter.forwardMLP(model, obs);
        lastQValues = q;
        action = adapter.selectAction(q, raw, upcomingCount, settings);
      }
      lastAction = action;

      const tRex = runner.tRex || {};
      const shouldHoldApex =
        settings.holdJumpToApex &&
        Boolean(tRex.jumping) &&
        Number(tRex.jumpVelocity || 0) < 0 &&
        action !== 2;

      applyActionToRunner(runner, doc, win, action, shouldHoldApex);
    } else {
      releaseControls();
    }

    paintHud(false);
    rafId = requestAnimationFrame(stepLoop);
  }

  function handleWindowKeyDown(event) {
    if (event.shiftKey && !event.ctrlKey && !event.altKey && event.code === "KeyB") {
      event.preventDefault();
      applySettings({ enabled: !settings.enabled });
    }
  }

  function handleBridgeMessage(event) {
    if (event.source !== window) return;
    const msg = event.data;
    if (!msg || msg.source !== BRIDGE_SOURCE || msg.direction !== "to-main") return;

    if (msg.type === "GET_STATUS") {
      postToIsolated("STATUS", buildStatusPayload(), msg.requestId);
    } else if (msg.type === "SET_SETTINGS") {
      applySettings(msg.payload?.settings || {}, { persist: msg.payload?.persist !== false });
      postToIsolated("STATUS", buildStatusPayload(), msg.requestId);
    } else if (msg.type === "TOGGLE") {
      applySettings({ enabled: !settings.enabled });
      postToIsolated("STATUS", buildStatusPayload(), msg.requestId);
    } else if (msg.type === "RESET_STATS") {
      resetAllStats();
      paintHud(true);
      postToIsolated("STATUS", buildStatusPayload(), msg.requestId);
    }
  }

  let attachTimer = null;
  let disposed = false;

  globalThis.__DINO_RL_AGENT_CLEANUP__ = () => {
    disposed = true;
    clearPendingRestart();
    if (attachTimer !== null) {
      clearTimeout(attachTimer);
      attachTimer = null;
    }
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    releaseControls();
    window.removeEventListener("keydown", handleWindowKeyDown);
    window.removeEventListener("message", handleBridgeMessage);
    document.getElementById("dino-rl-hud-host")?.remove();
    hudRefs = null;
    runnerCtx = null;
    globalThis.__DINO_RL_AGENT_LOADED__ = false;
  };

  window.addEventListener("message", handleBridgeMessage);

  function bootstrap() {
    window.addEventListener("keydown", handleWindowKeyDown);
    const maxAttempts = 240; // ~60s polling at 250ms
    let attempts = 0;

    function tryAttach() {
      if (disposed) return;
      const found = adapter.findRunner();
      if (found) {
        runnerCtx = found;
        prevCrashed = Boolean(found.runner.crashed);
        createHud();
        postToIsolated("READY", buildStatusPayload());
        console.info("[Dino RL] Attached to Chrome Dino Runner — press Shift+B or click Start in the top-right HUD.");
        if (rafId === null) {
          rafId = requestAnimationFrame(stepLoop);
        }
        return;
      }
      attempts += 1;
      if (attempts === 12) {
        const runnerProps =
          typeof Runner !== "undefined" ? Object.getOwnPropertyNames(Runner) : [];
        console.warn("[Dino RL] Still waiting for Runner instance...", {
          runnerType: typeof Runner,
          windowRunner: typeof window.Runner,
          runnerProps,
        });
      }
      if (attempts < maxAttempts) {
        attachTimer = setTimeout(tryAttach, 250);
      }
    }

    tryAttach();
  }

  bootstrap();
})();
