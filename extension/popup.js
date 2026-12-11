// Popup controller communicating with the active tab's ISOLATED bridge via async/await.
(() => {
  "use strict";

  const runnerStatusEl = document.getElementById("runnerStatus");
  const controlsPanelEl = document.getElementById("controlsPanel");
  const emptyNoteEl = document.getElementById("emptyNote");
  const policySelectEl = document.getElementById("policySelect");
  const toggleBtnEl = document.getElementById("toggleBtn");
  const resetStatsBtnEl = document.getElementById("resetStatsBtn");
  const scoreValEl = document.getElementById("scoreVal");
  const bestValEl = document.getElementById("bestVal");
  const avgValEl = document.getElementById("avgVal");
  const actionValEl = document.getElementById("actionVal");
  const openChromeDinoBtn = document.getElementById("openChromeDinoBtn");
  const openElgoogBtn = document.getElementById("openElgoogBtn");

  let activeTabId = null;

  async function queryActiveTabId() {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    return tab?.id ?? null;
  }

  async function sendCommand(message) {
    if (activeTabId === null) return null;
    try {
      return await chrome.tabs.sendMessage(activeTabId, message);
    } catch (_err) {
      return null;
    }
  }

  function renderStatus(response) {
    const status = response?.status;
    if (!response?.ok || !status || !status.runnerFound) {
      runnerStatusEl.textContent = "No Dino Runner";
      runnerStatusEl.classList.remove("ready");
      controlsPanelEl.hidden = true;
      emptyNoteEl.hidden = false;
      return;
    }

    runnerStatusEl.textContent = status.settings.enabled ? "Running" : "Ready";
    runnerStatusEl.classList.add("ready");
    controlsPanelEl.hidden = false;
    emptyNoteEl.hidden = true;

    const currentOptions = Array.from(policySelectEl.options).map((o) => o.value);
    const wantedOptions = status.availableModels || ["heuristic"];
    if (currentOptions.join(",") !== wantedOptions.join(",")) {
      policySelectEl.replaceChildren();
      for (const name of wantedOptions) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name === "heuristic" ? "heuristic (baseline)" : name;
        policySelectEl.appendChild(opt);
      }
    }
    policySelectEl.value = status.settings.policy;

    if (status.settings.enabled) {
      toggleBtnEl.textContent = "Pause Bot";
      toggleBtnEl.classList.add("active");
    } else {
      toggleBtnEl.textContent = "Start Bot";
      toggleBtnEl.classList.remove("active");
    }

    scoreValEl.textContent = String(status.stats.currentScore ?? 0);
    bestValEl.textContent = String(status.stats.bestScore ?? 0);
    avgValEl.textContent = String(Math.round(status.stats.meanScore ?? 0));
    actionValEl.textContent = status.settings.enabled ? String(status.stats.lastAction || "RUN") : "PAUSED";
  }

  async function refresh() {
    const response = await sendCommand({ type: "GET_STATUS" });
    renderStatus(response);
  }

  toggleBtnEl.addEventListener("click", async () => {
    const response = await sendCommand({ type: "TOGGLE" });
    renderStatus(response);
  });

  resetStatsBtnEl.addEventListener("click", async () => {
    const response = await sendCommand({ type: "RESET_STATS" });
    renderStatus(response);
  });

  policySelectEl.addEventListener("change", async () => {
    const response = await sendCommand({
      type: "SET_SETTINGS",
      settings: { policy: policySelectEl.value },
    });
    renderStatus(response);
  });

  openChromeDinoBtn.addEventListener("click", async () => {
    await chrome.tabs.create({ url: "https://chromedino.com/" });
  });

  openElgoogBtn.addEventListener("click", async () => {
    await chrome.tabs.create({ url: "https://elgoog.im/dinosaur-game/" });
  });

  async function init() {
    activeTabId = await queryActiveTabId();
    await refresh();
    setInterval(refresh, 400);
  }

  init();
})();
