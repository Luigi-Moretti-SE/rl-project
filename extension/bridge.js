// ISOLATED-world bridge persisting settings in chrome.storage and forwarding popup commands.
(() => {
  "use strict";

  const BRIDGE_SOURCE = "__DINO_RL_BRIDGE__";
  const STORAGE_KEY = "dino_rl_settings_v2";
  const pendingRequests = new Map();
  let reqCounter = 0;

  function sanitizePersistedSettings(settings) {
    if (!settings || typeof settings !== "object") return {};
    const out = {};
    if (typeof settings.policy === "string") out.policy = settings.policy;
    if (typeof settings.autoRestart === "boolean") out.autoRestart = settings.autoRestart;
    if (typeof settings.holdJumpToApex === "boolean") out.holdJumpToApex = settings.holdJumpToApex;
    for (const key of ["timeScale", "xOffset", "speedScale", "yScale", "velScale", "runMargin", "clearHorizon"]) {
      if (typeof settings[key] === "number" && Number.isFinite(settings[key])) {
        out[key] = settings[key];
      }
    }
    return out;
  }

  async function saveSettings(settings) {
    const clean = sanitizePersistedSettings(settings);
    await chrome.storage.local.set({ [STORAGE_KEY]: clean });
  }

  async function loadSavedSettings() {
    const data = await chrome.storage.local.get(STORAGE_KEY);
    return sanitizePersistedSettings(data[STORAGE_KEY]);
  }

  function sendToMain(type, payload = {}) {
    return new Promise((resolve) => {
      reqCounter += 1;
      const requestId = `req_${reqCounter}_${Date.now()}`;
      const timer = setTimeout(() => {
        pendingRequests.delete(requestId);
        resolve(null);
      }, 1200);

      pendingRequests.set(requestId, (responsePayload) => {
        clearTimeout(timer);
        resolve(responsePayload);
      });

      window.postMessage(
        {
          source: BRIDGE_SOURCE,
          direction: "to-main",
          type,
          requestId,
          payload,
        },
        "*"
      );
    });
  }

  window.addEventListener("message", (event) => {
    if (event.source !== window) return;
    const msg = event.data;
    if (!msg || msg.source !== BRIDGE_SOURCE || msg.direction !== "to-isolated") return;

    if (msg.requestId && pendingRequests.has(msg.requestId)) {
      const resolve = pendingRequests.get(msg.requestId);
      pendingRequests.delete(msg.requestId);
      resolve(msg.payload);
      return;
    }

    if (msg.type === "SETTINGS_CHANGED" && msg.payload?.settings) {
      saveSettings(msg.payload.settings);
    } else if (msg.type === "READY") {
      (async () => {
        const saved = await loadSavedSettings();
        if (Object.keys(saved).length > 0) {
          await sendToMain("SET_SETTINGS", {
            settings: { ...saved, enabled: false },
            persist: false,
          });
        }
      })();
    }
  });

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    (async () => {
      try {
        if (!message || typeof message.type !== "string") {
          sendResponse({ ok: false, error: "Invalid message" });
          return;
        }
        if (message.type === "GET_STATUS") {
          const status = await sendToMain("GET_STATUS");
          sendResponse({ ok: Boolean(status), status });
        } else if (message.type === "SET_SETTINGS") {
          const next = message.settings || {};
          await saveSettings(next);
          const status = await sendToMain("SET_SETTINGS", {
            settings: next,
            persist: false,
          });
          sendResponse({ ok: Boolean(status), status });
        } else if (message.type === "TOGGLE") {
          const status = await sendToMain("TOGGLE");
          sendResponse({ ok: Boolean(status), status });
        } else if (message.type === "RESET_STATS") {
          const status = await sendToMain("RESET_STATS");
          sendResponse({ ok: Boolean(status), status });
        } else {
          sendResponse({ ok: false, error: `Unknown command: ${message.type}` });
        }
      } catch (err) {
        sendResponse({ ok: false, error: String(err) });
      }
    })();
    return true;
  });

  (async () => {
    const saved = await loadSavedSettings();
    if (Object.keys(saved).length > 0) {
      await sendToMain("SET_SETTINGS", {
        settings: { ...saved, enabled: false },
        persist: false,
      });
    }
  })();
})();
