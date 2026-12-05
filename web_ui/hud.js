/* Sakuga Studio Always-on-Top Mini HUD (XSS-safe + Authenticated WebSocket/REST) */
(() => {
  const TOKEN = document.querySelector('meta[name="sakuga-token"]')?.content || "";
  let isMonitoring = false;
  let glowEnabled = true;

  async function api(method, url, body = null) {
    const opts = {
      method,
      headers: {
        "Content-Type": "application/json",
        "X-Sakuga-Token": TOKEN,
      },
    };
    if (body !== null && method !== "GET") opts.body = JSON.stringify(body);
    const resp = await fetch(url, opts);
    return resp.json().catch(() => ({}));
  }

  function renderState(st) {
    if (!st) return;
    isMonitoring = Boolean(st.is_monitoring);
    glowEnabled = st.settings ? st.settings.screen_glow_enabled !== false : true;
    const toggleBtn = document.getElementById("hud-btn-toggle");
    if (toggleBtn) {
      toggleBtn.textContent = isMonitoring ? "⏹ F8" : "▶ F8";
      toggleBtn.className = "sk-btn sk-btn-sm " + (isMonitoring ? "sk-btn-pri" : "sk-btn-lime");
    }
    const glowBtn = document.getElementById("hud-btn-glow");
    if (glowBtn) {
      glowBtn.className = "sk-btn sk-btn-sm " + (glowEnabled ? "sk-btn-lime" : "sk-btn-ghost");
      glowBtn.title = glowEnabled ? "Viền sáng: ĐANG BẬT (Bấm để tắt)" : "Viền sáng: ĐANG TẮT (Bấm để bật)";
    }
    if (st.status) renderStatus(st.status);
    if (st.last_answer) renderAnswer(st.last_answer);
  }

  function renderStatus(banner) {
    const el = document.getElementById("hud-status");
    if (!el || !banner) return;
    el.textContent = String(banner.text || "");
    el.className = "status-pill " + (
      banner.level === "running" ? "status-running" : banner.level === "warn" ? "status-warn" : "status-ready"
    );
  }

  function renderAnswer(ans) {
    if (!ans) return;
    const ansEl = document.getElementById("hud-answer");
    const confEl = document.getElementById("hud-conf");
    const ltr = ans.answer_letter ? `${ans.answer_letter}. ` : "";
    if (ansEl) ansEl.textContent = `${ltr}${ans.answer_text || "—"}`;
    if (confEl) confEl.textContent = String(ans.confidence || "—");
  }

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws?token=${encodeURIComponent(TOKEN)}`);
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "snapshot") renderState(msg.payload);
      else if (msg.type === "status") renderStatus(msg.payload);
      else if (msg.type === "answer") renderAnswer(msg.payload);
      else if (msg.type === "state_patch") renderState(msg.payload);
    };
    ws.onclose = () => setTimeout(connectWs, 1600);
  }

  document.getElementById("hud-btn-toggle")?.addEventListener("click", () => {
    api("POST", isMonitoring ? "/api/monitor/stop" : "/api/monitor/start", {});
  });
  document.getElementById("hud-btn-scan")?.addEventListener("click", () => api("POST", "/api/scan/once", {}));
  document.getElementById("hud-btn-click")?.addEventListener("click", () => api("POST", "/api/answer/auto_click", {}));
  document.getElementById("hud-btn-ds")?.addEventListener("click", () => api("POST", "/api/lookup/deepseek", { show_picker: false }));
  document.getElementById("hud-btn-glow")?.addEventListener("click", () => {
    api("POST", "/api/settings", { screen_glow_enabled: !glowEnabled });
  });
  document.getElementById("hud-btn-stop")?.addEventListener("click", async () => {
    await api("POST", "/api/monitor/stop", {});
    await api("POST", "/api/workflows/stop", {});
  });

  api("GET", "/api/state").then(renderState).catch(() => {});
  connectWs();
})();
