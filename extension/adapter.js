// Pure-JS observation adapter, MLP forward pass, and heuristic baseline for Chrome Dino.
(() => {
  "use strict";

  const STANDING_HEIGHT = 29;
  const DUCK_HEIGHT = 13;
  const DEFAULT_OBSERVATION_SCALES = [64, 16, 10, 160, 48, 32, 32, 160, 48, 32, 32];

  const DEFAULT_SETTINGS = {
    enabled: false,
    policy: "dqn_varied_seed0",
    autoRestart: true,
    timeScale: 2.12,
    xOffset: 0,
    speedScale: 5.5 / 6.0,
    yScale: 29 / 47,
    velScale: 1.5,
    holdJumpToApex: true,
    runMargin: 0.30,
    clearHorizon: 75,
  };

  function mergeSettings(partial) {
    const merged = { ...DEFAULT_SETTINGS };
    if (!partial || typeof partial !== "object") {
      return merged;
    }
    if (typeof partial.enabled === "boolean") merged.enabled = partial.enabled;
    if (typeof partial.policy === "string" && partial.policy) merged.policy = partial.policy;
    if (typeof partial.autoRestart === "boolean") merged.autoRestart = partial.autoRestart;
    if (typeof partial.holdJumpToApex === "boolean") merged.holdJumpToApex = partial.holdJumpToApex;
    for (const key of ["timeScale", "xOffset", "speedScale", "yScale", "velScale", "runMargin", "clearHorizon"]) {
      if (typeof partial[key] === "number" && Number.isFinite(partial[key])) {
        merged[key] = partial[key];
      }
    }
    merged.runMargin = Math.max(0, merged.runMargin);
    merged.clearHorizon = Math.max(0, merged.clearHorizon);
    return merged;
  }

  function resolveRunnerInstance(RunnerCtor) {
    if (!RunnerCtor) return null;
    if (RunnerCtor.instance_) return RunnerCtor.instance_;
    if (RunnerCtor.instance) return RunnerCtor.instance;
    if (typeof RunnerCtor.getInstance === "function") {
      try {
        return RunnerCtor.getInstance() || null;
      } catch (_err) {
        return null;
      }
    }
    return null;
  }

  function findRunner() {
    if (typeof window === "undefined" || typeof document === "undefined") {
      return null;
    }
    // Check lexical global Runner (used by chrome://dino) before window.Runner.
    const lexicalRunner = typeof Runner !== "undefined" ? Runner : null;
    const topInstance =
      resolveRunnerInstance(lexicalRunner) || resolveRunnerInstance(window.Runner);
    if (topInstance) {
      return { runner: topInstance, doc: document, win: window };
    }
    const iframes = document.querySelectorAll("iframe");
    for (const frame of iframes) {
      try {
        const win = frame.contentWindow;
        const doc = frame.contentDocument;
        const inst = win && resolveRunnerInstance(win.Runner);
        if (win && doc && inst) {
          return { runner: inst, doc, win };
        }
      } catch (_err) {
        // Cross-origin iframe; ignore.
      }
    }
    return null;
  }

  function getRunnerScore(runner) {
    if (!runner) return 0;
    const dist = Number(runner.distanceRan || 0);
    if (runner.distanceMeter && typeof runner.distanceMeter.getActualDistance === "function") {
      return Math.max(0, Math.round(runner.distanceMeter.getActualDistance(dist)));
    }
    return Math.max(0, Math.floor(dist * 0.025));
  }

  function getObservationScales() {
    const modelsGlobal = globalThis.__DINO_RL_MODELS__;
    if (modelsGlobal && Array.isArray(modelsGlobal.observationScales)) {
      return modelsGlobal.observationScales;
    }
    return DEFAULT_OBSERVATION_SCALES;
  }

  function extractObservation(runner, settingsInput) {
    const settings = mergeSettings(settingsInput);
    const tRex = runner?.tRex || {};
    const tRexConfig = tRex.config || {};

    const tRexW = Number.isFinite(tRexConfig.WIDTH) ? tRexConfig.WIDTH : 44;
    const tRexH = Number.isFinite(tRexConfig.HEIGHT) ? tRexConfig.HEIGHT : 47;
    const groundY = Number.isFinite(tRex.groundYPos) ? tRex.groundYPos : 93;
    const groundLineY = groundY + tRexH;

    const height = Math.max(0, groundY - Number(tRex.yPos ?? groundY)) * settings.yScale;
    const rawVel = tRex.jumping ? -Number(tRex.jumpVelocity || 0) : 0;
    const velocity = rawVel * settings.velScale;
    const speed = Number(runner?.currentSpeed || 6) * settings.speedScale;

    const scaleX = settings.speedScale / Math.max(0.25, settings.timeScale);
    const tRexRight = Number(tRex.xPos || 0) + tRexW + settings.xOffset;

    const rawObstacles = Array.isArray(runner?.horizon?.obstacles) ? runner.horizon.obstacles : [];
    const upcoming = [];
    for (const obs of rawObstacles) {
      if (!obs || obs.remove) continue;
      const obsType = String(obs.typeConfig?.type || "").toUpperCase();
      const obsW = Number.isFinite(obs.width)
        ? obs.width
        : Number(obs.typeConfig?.width ?? 25) * Number(obs.size ?? 1);
      const obsH = Number.isFinite(obs.height)
        ? obs.height
        : Number(obs.typeConfig?.height ?? 35);
      const obsX = Number(obs.xPos || 0);
      if (obsX + obsW > Number(tRex.xPos || 0)) {
        upcoming.push({ obsType, obsX, obsY: Number(obs.yPos || 0), obsW, obsH });
      }
    }
    upcoming.sort((a, b) => a.obsX - b.obsX);

    const raw = [height, velocity, speed];
    for (let i = 0; i < 2; i += 1) {
      if (i < upcoming.length) {
        const obs = upcoming[i];
        const dx = (obs.obsX - tRexRight) * scaleX;
        const clearancePx = Math.max(0, groundLineY - (obs.obsY + obs.obsH));
        let bottom;
        let heightObs;
        if (obs.obsType === "PTERODACTYL" || clearancePx > 4) {
          if (clearancePx >= 42) {
            bottom = 39;
            heightObs = 15;
          } else if (clearancePx >= 18) {
            bottom = 19;
            heightObs = 14;
          } else {
            bottom = 4;
            heightObs = 12;
          }
        } else {
          bottom = clearancePx * settings.yScale;
          heightObs = obs.obsH * settings.yScale;
        }
        const width = obs.obsW * scaleX;
        raw.push(dx, bottom, width, heightObs);
      } else if (i === 0) {
        raw.push(500, 0, 20, 21);
      } else {
        raw.push(400, 0, 20, 21);
      }
    }

    const scales = getObservationScales();
    const obsVec = new Float32Array(11);
    for (let i = 0; i < 11; i += 1) {
      const v = raw[i];
      obsVec[i] = v / (scales[i] + Math.abs(v));
    }

    return { raw, obs: obsVec, upcomingCount: upcoming.length };
  }

  function forwardMLP(model, obs) {
    if (!model || !Array.isArray(model.layers) || model.layers.length === 0) {
      return [0, 0, 0];
    }
    let vec = Array.from(obs);
    const numLayers = model.layers.length;
    for (let layerIdx = 0; layerIdx < numLayers; layerIdx += 1) {
      const layer = model.layers[layerIdx];
      const weights = layer.weight;
      const bias = layer.bias;
      const outDim = weights.length;
      const next = new Array(outDim);
      const applyRelu = layerIdx < numLayers - 1;

      for (let i = 0; i < outDim; i += 1) {
        const row = weights[i];
        let sum = bias[i];
        for (let j = 0; j < vec.length; j += 1) {
          sum += row[j] * vec[j];
        }
        next[i] = applyRelu && sum < 0 ? 0 : sum;
      }
      vec = next;
    }
    return vec;
  }

  function heuristicAction(raw) {
    const height = raw[0];
    const speed = raw[2];
    const gap = raw[3];
    const bottom = raw[4];
    const width = raw[5];

    if (width === 0 || bottom >= STANDING_HEIGHT) {
      return 0;
    }
    if (bottom > DUCK_HEIGHT) {
      return gap <= speed ? 2 : 0;
    }
    if (height === 0 && gap >= 0 && gap <= 2.7 * speed) {
      return 1;
    }
    return 0;
  }

  function argmax(values) {
    let bestIdx = 0;
    let bestVal = values[0];
    for (let i = 1; i < values.length; i += 1) {
      if (values[i] > bestVal) {
        bestVal = values[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function selectAction(qValues, raw, upcomingCount, settingsInput) {
    const settings = mergeSettings(settingsInput);
    if (settings.clearHorizon > 0 && (upcomingCount === 0 || raw[3] > settings.clearHorizon)) {
      return 0;
    }
    const s0 = qValues[0] + Math.max(0, settings.runMargin);
    return argmax([s0, qValues[1], qValues[2]]);
  }

  globalThis.__DINO_RL_ADAPTER__ = {
    DEFAULT_SETTINGS,
    STANDING_HEIGHT,
    DUCK_HEIGHT,
    mergeSettings,
    findRunner,
    getRunnerScore,
    extractObservation,
    forwardMLP,
    heuristicAction,
    argmax,
    selectAction,
  };
})();
