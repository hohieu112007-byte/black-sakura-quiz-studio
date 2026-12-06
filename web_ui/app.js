/* Main Sakuga Studio Frontend Controller + Authenticated WebSocket Sync + XSS-Safe DOM */
(() => {
  const AUTH_TOKEN = document.querySelector('meta[name="sakuga-token"]')?.content || "";
  let state = null;
  let ws = null;
  let lastAnswerPlain = "";

  function toast(msg) {
    const stack = document.getElementById("toast-stack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = "sk-toast";
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  async function api(method, url, body = null) {
    const headers = { "Content-Type": "application/json", "X-Sakuga-Token": AUTH_TOKEN };
    const opts = { method, headers };
    if (body !== null && method !== "GET") opts.body = JSON.stringify(body);
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg = data.detail || data.message || `HTTP ${resp.status}`;
      toast("⚠ " + msg);
      throw new Error(msg);
    }
    return data;
  }

  async function exportHistoryFile(fmt, fallbackName) {
    const resp = await fetch(`/api/history/export?fmt=${encodeURIComponent(fmt)}`, {
      headers: { "X-Sakuga-Token": AUTH_TOKEN },
    });
    if (!resp.ok) {
      toast(`⚠ Lỗi xuất (${resp.status})`);
      return;
    }
    const blob = await resp.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = fallbackName;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme === "dark" ? "dark" : "paper");
  }

  function renderStatus(banner) {
    const pill = document.getElementById("status-pill");
    if (!pill || !banner) return;
    pill.textContent = banner.text || "";
    pill.className = "status-pill " + (
      banner.level === "running" ? "status-running" : banner.level === "warn" ? "status-warn" : "status-ready"
    );
  }

  function renderAnswer(ans) {
    if (!ans) return;
    const qEl = document.getElementById("ans-question");
    const mEl = document.getElementById("ans-main");
    const rEl = document.getElementById("ans-reason");
    const bEl = document.getElementById("ans-badge");
    const metaEl = document.getElementById("ans-meta");
    if (qEl) qEl.textContent = ans.question || "(Không đọc rõ đề câu hỏi)";
    const ltr = ans.answer_letter ? `${ans.answer_letter}. ` : "";
    const body = `${ltr}${ans.answer_text || "—"}`;
    lastAnswerPlain = ans.question_type === "essay" ? (ans.answer_text || "") : body;
    if (mEl) mEl.textContent = body;
    if (rEl) rEl.textContent = ans.reason ? `Giải thích: ${ans.reason}` : "";
    if (bEl) bEl.textContent = `${ans.confidence || "—"} • ${ans._rag_summary || "AI"}`;
    if (metaEl) metaEl.textContent = `Model: ${ans._model_used || state?.settings?.model || "local"} • ${ans._match_method || ""}`;

    const stage = document.querySelector(".answer-stage");
    if (stage && window.SakugaVFX && ans.is_quiz) {
      window.SakugaVFX.slash(stage.getBoundingClientRect(), "#16a34a");
    }
  }

  function renderLookup(lk) {
    if (!lk) return;
    const list = document.getElementById("lookup-list");
    const timing = document.getElementById("lookup-timing");
    if (timing) timing.textContent = `${lk.elapsed_ms || 0} ms`;
    if (!list) return;
    list.textContent = "";
    const excerpts = lk.excerpts || [];
    if (!excerpts.length) {
      const empty = document.createElement("div");
      empty.className = "empty-hint";
      empty.textContent = `Không tìm thấy đoạn khớp cho "${lk.query || ""}".`;
      list.appendChild(empty);
    } else {
      excerpts.forEach((ex) => {
        const div = document.createElement("div");
        div.className = "lookup-item";
        const tDiv = document.createElement("div");
        tDiv.className = "lookup-title";
        tDiv.textContent = String(ex.title || "Nguồn");
        const sDiv = document.createElement("div");
        sDiv.textContent = String(ex.snippet || "");
        div.append(tDiv, sDiv);
        list.appendChild(div);
      });
    }
    if (lk.result) renderAnswer(lk.result);
  }

  function renderPicker(picker) {
    const backdrop = document.getElementById("picker-backdrop");
    if (!backdrop) return;
    if (!picker) {
      backdrop.classList.add("hidden");
      return;
    }
    document.getElementById("picker-source").textContent = `${picker.source || "AI"} • ${picker.confidence || ""}`;
    document.getElementById("picker-question").textContent = picker.question || "(Chọn phương án bạn muốn nhấn trên màn hình)";
    document.getElementById("picker-reason").textContent = picker.reason || "";
    const box = document.getElementById("picker-choices");
    box.textContent = "";
    (picker.choices || []).forEach((ch, idx) => {
      const btn = document.createElement("button");
      btn.className = "picker-choice-btn" + (ch.recommended ? " recommended" : "");
      const left = document.createElement("span");
      const strong = document.createElement("strong");
      strong.textContent = `[${idx + 1}] `;
      left.append(strong, document.createTextNode(String(ch.text || "")));
      const right = document.createElement("span");
      right.textContent = ch.recommended ? "✅ AI Gợi ý" : "👉 Nhấn";
      btn.append(left, right);
      btn.onclick = async (ev) => {
        if (window.SakugaVFX) window.SakugaVFX.burst(ev.clientX, ev.clientY, { color: "#16a34a", sfx: "バシッ!" });
        const alsoSubmit = document.getElementById("chk-picker-submit")?.checked ?? false;
        await api("POST", "/api/picker/choose", { choice_idx: ch.choice_idx, also_submit: alsoSubmit });
      };
      box.appendChild(btn);
    });
    backdrop.classList.remove("hidden");
  }

  function appendLog(entry) {
    const feed = document.getElementById("log-feed");
    if (!feed || !entry) return;
    const div = document.createElement("div");
    div.className = `log-line log-${entry.level || "info"}`;
    div.textContent = `[${entry.ts}] ${entry.message}`;
    feed.appendChild(div);
    if (feed.children.length > 220) feed.firstChild.remove();
    feed.scrollTop = feed.scrollHeight;
  }

  function renderTemplates(list) {
    const grid = document.getElementById("templates-grid");
    if (!grid) return;
    grid.textContent = "";
    if (!list || !list.length) {
      const empty = document.createElement("div");
      empty.className = "empty-hint";
      empty.textContent = 'Chưa có nút chụp mẫu nào. Bấm "✂ Chụp nút trên màn hình" để thêm!';
      grid.appendChild(empty);
      return;
    }
    list.forEach((t) => {
      const card = document.createElement("div");
      card.className = "tpl-card";

      const prev = document.createElement("div");
      prev.className = "tpl-preview";
      if (t.preview_b64 && String(t.preview_b64).startsWith("data:image/")) {
        const img = document.createElement("img");
        img.src = t.preview_b64;
        img.alt = String(t.name || "");
        prev.appendChild(img);
      } else {
        prev.textContent = "No preview";
      }

      const nameRow = document.createElement("div");
      const strong = document.createElement("strong");
      strong.textContent = String(t.name || "");
      nameRow.appendChild(strong);

      const meta = document.createElement("div");
      meta.className = "muted-txt";
      meta.textContent = `${t.width}×${t.height}px • Ngưỡng ${t.threshold}`;

      const acts = document.createElement("div");
      acts.className = "row-gap mt-sm wrap";
      const btnTest = document.createElement("button");
      btnTest.className = "sk-btn sk-btn-sm sk-btn-cyan";
      btnTest.textContent = "🔍 Tìm thử";
      btnTest.onclick = async () => {
        const res = await api("POST", `/api/templates/${encodeURIComponent(t.id)}/test`, {});
        toast(res.found ? `Tìm thấy '${t.name}' (${Math.round(res.score * 100)}%) tại (${res.center_x},${res.center_y})` : `Không thấy '${t.name}' trên màn hình.`);
      };
      const btnClick = document.createElement("button");
      btnClick.className = "sk-btn sk-btn-sm sk-btn-lime";
      btnClick.textContent = "🎯 Tìm & Click";
      btnClick.onclick = async () => {
        const res = await api("POST", `/api/templates/${encodeURIComponent(t.id)}/click`, { click_type: "left" });
        toast(res.clicked ? `Đã click '${t.name}' tại (${res.x}, ${res.y})` : `Không thấy '${t.name}' trên màn hình.`);
      };
      const btnDel = document.createElement("button");
      btnDel.className = "sk-btn sk-btn-sm sk-btn-ghost";
      btnDel.textContent = "🗑 Xóa";
      btnDel.onclick = async () => {
        const res = await api("DELETE", `/api/templates/${encodeURIComponent(t.id)}`);
        renderTemplates(res.templates);
        if (window.LegoStudio && state) {
          state.templates = res.templates;
          window.LegoStudio.syncState(state);
        }
      };
      acts.append(btnTest, btnClick, btnDel);
      card.append(prev, nameRow, meta, acts);
      grid.appendChild(card);
    });
  }

  function renderKb(kb) {
    const pill = document.getElementById("kb-pill");
    const list = document.getElementById("kb-sources-list");
    if (pill) pill.textContent = `${kb?.total_chunks || 0} đoạn`;
    if (!list) return;
    list.textContent = "";
    const srcs = kb?.sources || [];
    if (!srcs.length) {
      const empty = document.createElement("div");
      empty.className = "empty-hint";
      empty.textContent = "Chưa có tài liệu. Nạp file PDF/DOCX/TXT ôn thi để tra cứu offline siêu nhanh!";
      list.appendChild(empty);
      return;
    }
    srcs.forEach((s) => {
      const div = document.createElement("div");
      div.className = "kb-item row-gap";
      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = s.enabled !== false;
      chk.title = "Bật/tắt file tài liệu này khi tra cứu";
      chk.onchange = async () => {
        const res = await api("POST", "/api/kb/toggle", { source: s.source, enabled: chk.checked });
        if (state) state.kb = res.kb;
        renderKb(res.kb);
      };
      const label = document.createElement("strong");
      label.textContent = `📄 ${s.source}`;
      const cnt = document.createElement("span");
      cnt.className = "muted-txt";
      cnt.textContent = `(${s.chunks} đoạn)`;
      const del = document.createElement("button");
      del.className = "sk-btn sk-btn-sm sk-btn-ghost ml-auto";
      del.textContent = "🗑";
      del.title = "Xóa file này";
      del.onclick = async () => {
        const res = await api("DELETE", `/api/kb/source?source=${encodeURIComponent(s.source)}`);
        if (state) state.kb = res.kb;
        renderKb(res.kb);
        toast(`Đã xóa '${s.source}'`);
      };
      div.append(chk, label, cnt, del);
      list.appendChild(div);
    });
  }

  function renderProfiles(profiles) {
    const sel = document.getElementById("sel-profile");
    if (!sel) return;
    const prev = sel.value;
    sel.textContent = "";
    const o0 = document.createElement("option");
    o0.value = "";
    o0.textContent = profiles?.length ? "-- Chọn Profile trang học --" : "(Chưa có Profile)";
    sel.appendChild(o0);
    (profiles || []).forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      if (p.id === prev) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  function renderHistory(items) {
    const box = document.getElementById("history-list");
    if (!box) return;
    const q = (document.getElementById("inp-history-filter")?.value || "").trim().toLowerCase();
    const list = (items || []).slice().reverse().filter((h) => {
      if (!q) return true;
      return `${h.question || ""} ${h.answer_text || ""} ${h.source || ""}`.toLowerCase().includes(q);
    });
    box.textContent = "";
    if (!list.length) {
      const empty = document.createElement("div");
      empty.className = "empty-hint";
      empty.textContent = q ? "Không có kết quả khớp từ khóa lọc." : "Chưa có câu hỏi nào được giải trong lịch sử.";
      box.appendChild(empty);
      return;
    }
    list.forEach((h) => {
      const card = document.createElement("div");
      card.className = "hist-item";
      const qDiv = document.createElement("div");
      qDiv.className = "hist-q";
      qDiv.textContent = h.question || "(Không rõ câu hỏi)";
      const aDiv = document.createElement("div");
      aDiv.className = "hist-a";
      const ltr = h.answer_letter ? `${h.answer_letter}. ` : "";
      aDiv.textContent = `${ltr}${h.answer_text || "—"}`;
      const mDiv = document.createElement("div");
      mDiv.className = "hist-meta";
      mDiv.textContent = `${h.ts || ""} • ${h.confidence || ""} • ${h.source || ""}${h.reason ? " • " + h.reason : ""}`;
      card.append(qDiv, aDiv, mDiv);
      box.appendChild(card);
    });
  }

  function syncModelDropdowns(ollama) {
    const models = ollama?.models || [];
    const rec = ollama?.recommended || {};
    const populate = (id, selectedVal, allowEmptyAuto, autoHint = "") => {
      const sel = document.getElementById(id);
      if (!sel) return;
      sel.innerHTML = "";
      if (allowEmptyAuto) {
        const o0 = document.createElement("option");
        o0.value = "";
        o0.textContent = autoHint ? `✨ Tự động (${autoHint})` : "✨ Tự động theo model chính";
        sel.appendChild(o0);
      }
      const pool = models.length ? models : [state?.settings?.model || "gemma3:4b"];
      pool.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        if (m === selectedVal) opt.selected = true;
        sel.appendChild(opt);
      });
    };
    populate("sel-model-main", state?.settings?.model, false);
    populate("sel-model-fast", state?.settings?.fast_text_model, true, rec.fast_text);
    populate("sel-model-vision", state?.settings?.vision_model, true, rec.vision);
    populate("sel-model-reason", state?.settings?.reasoning_model, true, rec.reasoning);
  }

  function syncUiFromState(nextState) {
    state = nextState;
    const s = state.settings || {};
    applyTheme(s.theme);
    if (window.SakugaI18n) window.SakugaI18n.setLang(s.lang || "vi");
    if (window.SakugaVFX) window.SakugaVFX.setEnabled(s.vfx_enabled !== false);
    document.getElementById("chk-vfx").checked = s.vfx_enabled !== false;
    const chkGlow = document.getElementById("chk-screen-glow");
    if (chkGlow) chkGlow.checked = s.screen_glow_enabled !== false;

    const ollamaPill = document.getElementById("ollama-pill");
    if (ollamaPill) {
      ollamaPill.textContent = state.ollama?.badge || "Ollama";
      ollamaPill.className = "chip " + (state.ollama?.ok ? "chip-lime" : "chip-warn");
    }
    document.getElementById("region-pill").textContent = state.region?.summary || "Chưa chọn vùng";
    const dsPill = document.getElementById("ds-web-pill");
    if (dsPill) dsPill.textContent = state.deepseek_open ? "DeepSeek Web: Đã mở" : "Web chưa mở";

    const monSel = document.getElementById("sel-monitor");
    if (monSel && state.monitors) {
      monSel.innerHTML = "";
      state.monitors.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.index;
        opt.textContent = m.label;
        if (m.index === s.monitor_index) opt.selected = true;
        monSel.appendChild(opt);
      });
    }

    document.querySelectorAll('input[name="scan_engine"]').forEach((r) => {
      r.checked = r.value === s.scan_engine;
    });
    document.getElementById("opt-card-uia")?.classList.toggle("selected", s.scan_engine === "direct_uia");
    document.getElementById("opt-card-ocr")?.classList.toggle("selected", s.scan_engine !== "direct_uia");

    document.getElementById("sel-provider").value = s.solver_provider || "local_router";
    document.getElementById("sel-action-mode").value = s.action_mode || "auto_click";
    const useWf = Boolean(s.use_workflow_in_monitor);
    const isLens = !useWf && s.action_mode === "lens_answer";
    document.querySelectorAll(".mode-preset").forEach((btn) => {
      let match = false;
      if (btn.dataset.mode === "workflow") {
        match = useWf;
      } else if (btn.dataset.mode === "lens") {
        match = isLens;
      } else if (!useWf) {
        match =
          btn.dataset.provider === (s.solver_provider || "local_router") &&
          btn.dataset.action === (s.action_mode || "auto_click");
      }
      btn.classList.toggle("active", match);
    });
    document.getElementById("home-workflow-bar")?.classList.toggle("hidden", !useWf);
    document.getElementById("home-lens-bar")?.classList.toggle("hidden", !isLens);
    const homeWfSel = document.getElementById("sel-home-workflow");
    if (homeWfSel && s.active_workflow_id) homeWfSel.value = s.active_workflow_id;
    const lensPromptEl = document.getElementById("inp-lens-prompt");
    if (lensPromptEl && document.activeElement !== lensPromptEl) {
      lensPromptEl.value = s.lens_prompt || "";
    }
    const lensProvEl = document.getElementById("sel-home-lens-provider");
    if (lensProvEl) lensProvEl.value = s.solver_provider || "local_router";
    document.getElementById("inp-interval").value = s.interval ?? 1.0;
    document.getElementById("sel-min-conf").value = s.min_confidence || "Trung bình+";
    document.getElementById("inp-ollama-url").value = s.ollama_url || "http://localhost:11434";
    document.getElementById("inp-ds-key").value = "";
    document.getElementById("inp-ds-model").value = s.deepseek_api_model || "deepseek-chat";
    document.getElementById("inp-searxng").value = s.searxng_url || "";
    const selGlowStyle = document.getElementById("sel-glow-style");
    if (selGlowStyle) selGlowStyle.value = s.screen_glow_style || "aurora";

    const sec = state.secrets_meta || {};
    const dsStatus = document.getElementById("ds-key-status");
    if (dsStatus) dsStatus.textContent = sec.has_deepseek_key ? `🔒 Đã lưu DPAPI: ${sec.deepseek_key_masked}` : "Chưa lưu key";
    const cuUrl = document.getElementById("inp-custom-url");
    if (cuUrl) cuUrl.value = s.custom_api_url || "";
    const cuModel = document.getElementById("inp-custom-model");
    if (cuModel) cuModel.value = s.custom_api_model || "";
    const cuVis = document.getElementById("chk-custom-vision");
    if (cuVis) cuVis.checked = Boolean(s.custom_api_use_vision);
    const cuStatus = document.getElementById("custom-key-status");
    if (cuStatus) cuStatus.textContent = sec.has_custom_key ? `🔒 Đã lưu DPAPI: ${sec.custom_key_masked}` : "Chưa lưu key";

    document.getElementById("chk-auto-escalate").checked = Boolean(s.auto_escalation);
    document.getElementById("chk-use-wf-monitor").checked = Boolean(s.use_workflow_in_monitor);
    document.getElementById("chk-vision").checked = Boolean(s.use_vision);
    document.getElementById("chk-rag").checked = Boolean(s.use_rag);
    document.getElementById("chk-local-rag").checked = Boolean(s.use_local_rag);
    document.getElementById("chk-signal-filter").checked = Boolean(s.signal_filter);
    document.getElementById("chk-skip-ans").checked = Boolean(s.skip_answered);
    document.getElementById("chk-submit-cont").checked = Boolean(s.auto_submit_continue);
    document.getElementById("chk-auto-scroll").checked = Boolean(s.auto_scroll);
    document.getElementById("chk-next-lesson").checked = Boolean(s.auto_next_lesson);
    document.getElementById("chk-low-ram").checked = Boolean(s.low_ram);
    const chkEns = document.getElementById("chk-ensemble");
    if (chkEns) chkEns.checked = Boolean(s.ensemble_crosscheck);
    const chkPii = document.getElementById("chk-pii");
    if (chkPii) chkPii.checked = s.privacy_redact_pii !== false;
    const chkCache = document.getElementById("chk-ans-cache");
    if (chkCache) chkCache.checked = s.answer_cache_enabled !== false;
    const chkGlowActiveOnly = document.getElementById("chk-glow-active-only");
    if (chkGlowActiveOnly) chkGlowActiveOnly.checked = s.screen_glow_active_only !== false;

    const monBtn = document.getElementById("btn-monitor-toggle");
    if (monBtn) {
      const i18n = window.SakugaI18n;
      monBtn.textContent = state.is_monitoring
        ? (i18n ? i18n.t("btn_mon_stop") : "⏹ Dừng theo dõi (F8)")
        : (i18n ? i18n.t("btn_mon_start") : "▶ Bắt đầu theo dõi (F8)");
      monBtn.className = "sk-btn sk-btn-lg " + (state.is_monitoring ? "sk-btn-pri" : "sk-btn-lime");
    }

    renderStatus(state.status);
    syncModelDropdowns(state.ollama);
    renderTemplates(state.templates);
    renderKb(state.kb);
    renderProfiles(state.profiles);
    renderHistory(state.history);
    if (state.last_answer) renderAnswer(state.last_answer);
    if (state.last_lookup) renderLookup(state.last_lookup);
    if (state.picker) renderPicker(state.picker);
    if (window.LegoStudio) window.LegoStudio.syncState(state);

    const feed = document.getElementById("log-feed");
    if (feed && !feed.children.length && state.logs) {
      state.logs.forEach(appendLog);
    }
  }

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws?token=${encodeURIComponent(AUTH_TOKEN)}`);
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "snapshot") syncUiFromState(msg.payload);
      else if (msg.type === "status") renderStatus(msg.payload);
      else if (msg.type === "log") appendLog(msg.payload);
      else if (msg.type === "answer") renderAnswer(msg.payload);
      else if (msg.type === "lookup") renderLookup(msg.payload);
      else if (msg.type === "picker_open") renderPicker(msg.payload);
      else if (msg.type === "picker_closed") renderPicker(null);
      else if (msg.type === "history_add" && state) {
        state.history = [...(state.history || []), msg.payload].slice(-500);
        renderHistory(state.history);
      }
      else if (msg.type === "workflow_step" && window.LegoStudio) window.LegoStudio.onStepEvent(msg.payload);
      else if (msg.type === "state_patch" && state) {
        syncUiFromState({ ...state, ...msg.payload });
      }
    };
    ws.onclose = () => setTimeout(connectWs, 1500);
  }

  async function patchSettings(patch) {
    const res = await api("POST", "/api/settings", patch);
    if (state) {
      state.settings = res.settings;
      if (res.secrets_meta) state.secrets_meta = res.secrets_meta;
    }
    syncUiFromState(state);
  }

  function bindEvents() {
    // Tabs & Sub-tabs
    document.querySelectorAll(".sk-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".sk-tab").forEach((t) => t.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        document.getElementById(`tab-${tab.dataset.tab}`)?.classList.add("active");
      });
    });

    document.querySelectorAll(".sub-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const panel = btn.closest(".tab-panel");
        if (!panel) return;
        panel.querySelectorAll(".sub-tab").forEach((b) => b.classList.remove("active"));
        panel.querySelectorAll(".sub-panel").forEach((sp) => sp.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`sub-${btn.dataset.subtab}`)?.classList.add("active");
      });
    });

    // Everyday Mode Preset Tiles
    document.querySelectorAll(".mode-preset").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (btn.dataset.mode === "workflow") {
          await patchSettings({ use_workflow_in_monitor: true });
          const title = btn.querySelector(".preset-title")?.textContent || "Auto-Click Quy trình";
          toast(`Đã bật: ${title}`);
          return;
        }
        if (btn.dataset.mode === "lens") {
          await patchSettings({ use_workflow_in_monitor: false, action_mode: "lens_answer" });
          const title = btn.querySelector(".preset-title")?.textContent || "Google Lens Tự Động";
          toast(`Đã bật: ${title}`);
          return;
        }
        const provider = btn.dataset.provider || "local_router";
        const action = btn.dataset.action || "auto_click";
        await patchSettings({
          use_workflow_in_monitor: false,
          solver_provider: provider,
          action_mode: action,
        });
        const title = btn.querySelector(".preset-title")?.textContent || "OK";
        toast(`Đã chọn: ${title}`);
      });
    });

    document.getElementById("sel-home-workflow")?.addEventListener("change", async (ev) => {
      const wfId = ev.target.value;
      await patchSettings({ active_workflow_id: wfId, use_workflow_in_monitor: true });
      if (window.LegoStudio) window.LegoStudio.selectWorkflow(wfId);
    });
    const jumpToLegoSubtab = (subtabName) => {
      document.querySelector('.sk-tab[data-tab="lego"]')?.click();
      document.querySelector(`.sub-tab[data-subtab="${subtabName}"]`)?.click();
    };
    document.getElementById("btn-home-open-wf")?.addEventListener("click", () => jumpToLegoSubtab("lego-flow"));
    document.getElementById("btn-home-open-tpl")?.addEventListener("click", () => jumpToLegoSubtab("lego-templates"));
    let lensTimer = null;
    document.getElementById("inp-lens-prompt")?.addEventListener("input", (ev) => {
      clearTimeout(lensTimer);
      const val = ev.target.value;
      lensTimer = setTimeout(() => patchSettings({ lens_prompt: val }), 320);
    });
    document.getElementById("inp-lens-prompt")?.addEventListener("change", (ev) => {
      clearTimeout(lensTimer);
      patchSettings({ lens_prompt: ev.target.value });
    });
    document.getElementById("sel-home-lens-provider")?.addEventListener("change", (ev) => {
      patchSettings({ solver_provider: ev.target.value });
    });

    // Close menu popovers on outside click or button action
    document.addEventListener("click", (ev) => {
      document.querySelectorAll(".sk-menu[open]").forEach((menu) => {
        if (!menu.contains(ev.target)) menu.removeAttribute("open");
      });
    });
    document.querySelectorAll(".sk-menu-pop button").forEach((btn) => {
      btn.addEventListener("click", () => {
        btn.closest(".sk-menu")?.removeAttribute("open");
      });
    });

    document.getElementById("btn-lang")?.addEventListener("click", () => {
      const next = (state?.settings?.lang || "vi") === "vi" ? "en" : "vi";
      patchSettings({ lang: next });
      if (window.LegoStudio) {
        window.LegoStudio.renderPalette();
        window.LegoStudio.renderView();
      }
    });

    document.getElementById("btn-theme")?.addEventListener("click", () => {
      const next = (state?.settings?.theme || "paper") === "paper" ? "dark" : "paper";
      patchSettings({ theme: next });
    });
    document.getElementById("chk-vfx")?.addEventListener("change", (ev) => {
      patchSettings({ vfx_enabled: ev.target.checked });
    });
    document.getElementById("chk-screen-glow")?.addEventListener("change", async (ev) => {
      const enabled = ev.target.checked;
      await patchSettings({ screen_glow_enabled: enabled });
      if (!enabled) {
        toast("Đã tắt viền sáng màn hình.");
      } else if (state?.settings?.screen_glow_active_only !== false && !state?.is_monitoring && !state?.is_workflow_running) {
        toast("🌈 Đã bật viền sáng — viền sẽ tự sáng khi bạn theo dõi (F8) hoặc quét!");
      } else {
        toast("🌈 Đã bật viền sáng blur màn hình!");
      }
    });

    document.querySelectorAll('input[name="scan_engine"]').forEach((r) => {
      r.addEventListener("change", (ev) => patchSettings({ scan_engine: ev.target.value }));
    });
    document.getElementById("sel-provider")?.addEventListener("change", (ev) => patchSettings({ solver_provider: ev.target.value }));
    document.getElementById("sel-action-mode")?.addEventListener("change", async (ev) => {
      const mode = ev.target.value;
      await patchSettings({ action_mode: mode });
      if (mode === "auto_click" && state?.last_answer && (state.last_answer.answer_text || state.last_answer.answer_letter)) {
        toast("Đang đối chiếu đáp án trên màn hình để tự click...");
        try {
          const r = await api("POST", "/api/answer/auto_click", {});
          toast(`Đã tự click đáp án (${r.match_method || "OK"})!`);
        } catch (_err) {
          // Toast already shown by api()
        }
      }
    });

    document.getElementById("btn-fullscreen")?.addEventListener("click", async () => {
      const idx = Number(document.getElementById("sel-monitor")?.value || 1);
      await api("POST", "/api/region/fullscreen", { monitor_index: idx });
      toast("Đã đặt vùng Toàn màn hình an toàn!");
    });
    document.getElementById("btn-snip-region")?.addEventListener("click", async () => {
      await api("POST", "/api/region/select", {});
    });

    document.getElementById("btn-monitor-toggle")?.addEventListener("click", async () => {
      if (state?.is_monitoring) await api("POST", "/api/monitor/stop", {});
      else await api("POST", "/api/monitor/start", {});
    });
    document.getElementById("btn-scan-once")?.addEventListener("click", () => api("POST", "/api/scan/once", {}));
    document.getElementById("btn-emergency")?.addEventListener("click", async () => {
      await api("POST", "/api/monitor/stop", {});
      await api("POST", "/api/workflows/stop", {});
    });

    const wantPicker = () => document.getElementById("chk-quick-picker")?.checked ?? false;
    document.getElementById("btn-quick-docs")?.addEventListener("click", () => api("POST", "/api/lookup/docs", { open_picker: wantPicker() }));
    document.getElementById("btn-quick-web")?.addEventListener("click", () => api("POST", "/api/lookup/web", { synthesize: true, open_picker: wantPicker() }));
    document.getElementById("btn-quick-deepseek")?.addEventListener("click", () => api("POST", "/api/lookup/deepseek", { show_picker: wantPicker() }));
    document.getElementById("btn-open-deepseek")?.addEventListener("click", () => api("POST", "/api/deepseek/open", {}));
    document.getElementById("btn-ds-open-2")?.addEventListener("click", () => api("POST", "/api/deepseek/open", {}));

    document.getElementById("btn-auto-click-ans")?.addEventListener("click", async () => {
      toast("Đang quét màn hình & gọi AI đối chiếu để tự click...");
      const r = await api("POST", "/api/answer/auto_click", {});
      toast(`Đã tự click đáp án (${r.match_method || "OK"})!`);
    });

    document.getElementById("btn-copy-ans")?.addEventListener("click", () => {
      if (lastAnswerPlain) navigator.clipboard?.writeText(lastAnswerPlain);
      toast("Đã copy đáp án!");
    });

    document.getElementById("btn-picker-close")?.addEventListener("click", () => api("POST", "/api/picker/dismiss", {}));

    // Keyboard shortcuts for Picker
    document.addEventListener("keydown", async (ev) => {
      if (!state?.picker) return;
      if (ev.key === "Escape") {
        await api("POST", "/api/picker/dismiss", {});
      } else if (["1", "2", "3", "4"].includes(ev.key)) {
        const idx = Number(ev.key) - 1;
        if (state.picker.choices && state.picker.choices[idx]) {
          await api("POST", "/api/picker/choose", {
            choice_idx: idx,
            also_submit: document.getElementById("chk-picker-submit")?.checked ?? false,
          });
        }
      }
    });

    // Templates (Screen Snip + File Upload + Ctrl+V Paste)
    const uploadTemplateBlob = async (fileOrBlob, defaultName = "button.png") => {
      const customName = document.getElementById("inp-tpl-name")?.value || "";
      const threshold = Number(document.getElementById("inp-tpl-thresh")?.value || 0.78);
      const b64 = await new Promise((resolve) => {
        const fr = new FileReader();
        fr.onload = () => resolve(fr.result);
        fr.readAsDataURL(fileOrBlob);
      });
      const res = await api("POST", "/api/templates/upload_base64", {
        filename: fileOrBlob.name || defaultName,
        content_b64: b64,
        name: customName,
        threshold,
      });
      if (res.template) {
        renderTemplates(res.templates);
        if (state) state.templates = res.templates;
        if (window.LegoStudio && state) window.LegoStudio.syncState(state);
        const nameEl = document.getElementById("inp-tpl-name");
        if (nameEl) nameEl.value = "";
        toast(`Đã thêm ảnh nút '${res.template.name}'!`);
      }
    };

    const tplInput = document.getElementById("inp-tpl-file");
    document.getElementById("btn-upload-tpl")?.addEventListener("click", () => tplInput?.click());
    tplInput?.addEventListener("change", async () => {
      for (const file of tplInput.files || []) {
        await uploadTemplateBlob(file, file.name);
      }
      tplInput.value = "";
    });

    document.addEventListener("paste", async (ev) => {
      const subTpl = document.getElementById("sub-lego-templates");
      const tabLego = document.getElementById("tab-lego");
      if (!tabLego?.classList.contains("active") || !subTpl?.classList.contains("active")) return;
      const items = ev.clipboardData?.items || [];
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            ev.preventDefault();
            await uploadTemplateBlob(blob, `pasted_${Date.now()}.png`);
          }
        }
      }
    });

    document.getElementById("btn-capture-tpl")?.addEventListener("click", async () => {
      const name = document.getElementById("inp-tpl-name")?.value || "";
      const threshold = Number(document.getElementById("inp-tpl-thresh")?.value || 0.78);
      const res = await api("POST", "/api/templates/capture", { name, threshold });
      if (res.template) {
        renderTemplates(res.templates);
        state.templates = res.templates;
        if (window.LegoStudio) window.LegoStudio.syncState(state);
        toast(`Đã lưu nút mẫu '${res.template.name}'!`);
      }
    });

    // AI & DeepSeek settings
    ["sel-model-main", "sel-model-fast", "sel-model-vision", "sel-model-reason"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", () => {
        patchSettings({
          model: document.getElementById("sel-model-main").value,
          fast_text_model: document.getElementById("sel-model-fast").value,
          vision_model: document.getElementById("sel-model-vision").value,
          reasoning_model: document.getElementById("sel-model-reason").value,
        });
      });
    });
    document.getElementById("btn-ollama-auto")?.addEventListener("click", async () => {
      const rec = state?.ollama?.recommended || {};
      await patchSettings({
        fast_text_model: rec.fast_text || "",
        vision_model: rec.vision || "",
        reasoning_model: rec.reasoning || "",
      });
      toast("Đã áp dụng cấu hình AI 3 tầng tối ưu nhất cho máy!");
    });
    const refreshOllamaNow = async () => {
      const res = await api("POST", "/api/ollama/check", {});
      if (state) {
        state.ollama = res;
        syncUiFromState(state);
      }
      toast(res.message || res.badge || "Đã quét Ollama");
    };
    document.getElementById("ollama-pill")?.addEventListener("click", refreshOllamaNow);
    document.getElementById("btn-ollama-check")?.addEventListener("click", refreshOllamaNow);
    document.getElementById("btn-ollama-start")?.addEventListener("click", async () => {
      const res = await api("POST", "/api/ollama/start", {});
      if (state) {
        state.ollama = res;
        syncUiFromState(state);
      }
      toast(res.message || res.badge || "Ollama");
    });
    document.getElementById("btn-ollama-unload")?.addEventListener("click", async () => {
      const res = await api("POST", "/api/ollama/unload", {});
      toast(res.message || "Đã xả VRAM/RAM");
    });
    document.getElementById("inp-ollama-url")?.addEventListener("change", (ev) => patchSettings({ ollama_url: ev.target.value }));
    document.getElementById("inp-ds-key")?.addEventListener("change", async (ev) => {
      await patchSettings({ deepseek_api_key: ev.target.value });
      ev.target.value = "";
      toast("🔒 Đã mã hóa & lưu DeepSeek API Key!");
    });
    document.getElementById("btn-ds-clear-key")?.addEventListener("click", async () => {
      await patchSettings({ clear_deepseek_api_key: true });
      toast("Đã xóa DeepSeek API Key.");
    });
    document.getElementById("inp-ds-model")?.addEventListener("change", (ev) => patchSettings({ deepseek_api_model: ev.target.value }));
    document.getElementById("inp-custom-url")?.addEventListener("change", (ev) => patchSettings({ custom_api_url: ev.target.value }));
    document.getElementById("inp-custom-key")?.addEventListener("change", async (ev) => {
      await patchSettings({ custom_api_key: ev.target.value });
      ev.target.value = "";
      toast("🔒 Đã mã hóa & lưu Custom API Key!");
    });
    document.getElementById("btn-custom-clear-key")?.addEventListener("click", async () => {
      await patchSettings({ clear_custom_api_key: true });
      toast("Đã xóa Custom API Key.");
    });
    document.getElementById("inp-custom-model")?.addEventListener("change", (ev) => patchSettings({ custom_api_model: ev.target.value }));
    document.getElementById("chk-custom-vision")?.addEventListener("change", (ev) => patchSettings({ custom_api_use_vision: ev.target.checked }));
    document.getElementById("chk-auto-escalate")?.addEventListener("change", (ev) => patchSettings({ auto_escalation: ev.target.checked }));

    // HUD & Profiles
    document.getElementById("btn-hud-toggle")?.addEventListener("click", async () => {
      const r = await api("POST", "/api/hud/toggle", {});
      toast(r.message || "Mini HUD");
    });
    document.getElementById("btn-profile-save")?.addEventListener("click", async () => {
      const nameInp = document.getElementById("inp-profile-name");
      const name = nameInp?.value || "";
      const r = await api("POST", "/api/profiles/save", { name });
      if (state) state.profiles = r.profiles;
      renderProfiles(r.profiles);
      if (nameInp) nameInp.value = "";
      toast(`Đã lưu Profile '${r.profile.name}'!`);
    });
    document.getElementById("sel-profile")?.addEventListener("change", async (ev) => {
      const id = ev.target.value;
      if (!id) return;
      const r = await api("POST", "/api/profiles/apply", { id });
      if (r.state) syncUiFromState(r.state);
      toast(`Đã chuyển Profile '${r.profile?.name || ""}'`);
    });
    document.getElementById("btn-profile-del")?.addEventListener("click", async () => {
      const id = document.getElementById("sel-profile")?.value;
      if (!id) return;
      const r = await api("DELETE", `/api/profiles/${encodeURIComponent(id)}`);
      if (state) state.profiles = r.profiles;
      renderProfiles(r.profiles);
      toast("Đã xóa Profile.");
    });

    // KB upload via Base64 (dependency-free)
    const kbInput = document.getElementById("inp-kb-file");
    document.getElementById("btn-kb-upload")?.addEventListener("click", () => kbInput?.click());
    kbInput?.addEventListener("change", async () => {
      for (const file of kbInput.files || []) {
        const b64 = await new Promise((resolve) => {
          const fr = new FileReader();
          fr.onload = () => resolve(fr.result);
          fr.readAsDataURL(file);
        });
        const res = await api("POST", "/api/kb/upload_base64", { filename: file.name, content_b64: b64 });
        renderKb(res.kb);
        toast(`Đã nạp '${res.source}' (${res.chunks} đoạn)`);
      }
      kbInput.value = "";
    });
    document.getElementById("btn-kb-clear")?.addEventListener("click", async () => {
      const res = await api("POST", "/api/kb/clear", {});
      renderKb(res.kb);
    });

    // Tab 5 Settings
    const mapChecks = {
      "chk-use-wf-monitor": "use_workflow_in_monitor",
      "chk-vision": "use_vision",
      "chk-rag": "use_rag",
      "chk-local-rag": "use_local_rag",
      "chk-signal-filter": "signal_filter",
      "chk-skip-ans": "skip_answered",
      "chk-submit-cont": "auto_submit_continue",
      "chk-auto-scroll": "auto_scroll",
      "chk-next-lesson": "auto_next_lesson",
      "chk-low-ram": "low_ram",
      "chk-ensemble": "ensemble_crosscheck",
      "chk-pii": "privacy_redact_pii",
      "chk-ans-cache": "answer_cache_enabled",
      "chk-glow-active-only": "screen_glow_active_only",
    };
    Object.entries(mapChecks).forEach(([id, key]) => {
      document.getElementById(id)?.addEventListener("change", (ev) => patchSettings({ [key]: ev.target.checked }));
    });
    document.getElementById("inp-interval")?.addEventListener("change", (ev) => patchSettings({ interval: Number(ev.target.value || 1.0) }));
    document.getElementById("sel-min-conf")?.addEventListener("change", (ev) => patchSettings({ min_confidence: ev.target.value }));
    document.getElementById("inp-searxng")?.addEventListener("change", (ev) => patchSettings({ searxng_url: ev.target.value }));
    document.getElementById("sel-glow-style")?.addEventListener("change", (ev) => {
      patchSettings({ screen_glow_style: ev.target.value });
    });
    document.getElementById("btn-clear-logs")?.addEventListener("click", () => {
      document.getElementById("log-feed").textContent = "";
    });
    document.getElementById("btn-clear-cache")?.addEventListener("click", async () => {
      await api("POST", "/api/cache/clear", {});
      toast("Đã xóa Answer Cache.");
    });
    document.getElementById("btn-clear-webview")?.addEventListener("click", async () => {
      const r = await api("POST", "/api/privacy/clear_webview", {});
      toast(r.message || "Đã dọn WebView.");
    });

    // Tab 6 History
    document.getElementById("inp-history-filter")?.addEventListener("input", () => renderHistory(state?.history));
    document.getElementById("btn-hist-md")?.addEventListener("click", () => exportHistoryFile("md", "sakuga_history.md"));
    document.getElementById("btn-hist-csv")?.addEventListener("click", () => exportHistoryFile("csv", "sakuga_history.csv"));
    document.getElementById("btn-hist-anki")?.addEventListener("click", () => exportHistoryFile("anki", "sakuga_anki.txt"));
    document.getElementById("btn-hist-clear")?.addEventListener("click", async () => {
      const r = await api("POST", "/api/history/clear", {});
      if (state) state.history = r.history;
      renderHistory(r.history);
      toast("Đã xóa lịch sử phiên.");
    });
  }

  async function boot() {
    bindEvents();
    const initState = await api("GET", "/api/state");
    syncUiFromState(initState);
    if (window.LegoStudio) window.LegoStudio.init(initState, api, toast);
    connectWs();
    if (!initState.ollama?.ok) {
      api("POST", "/api/ollama/check", {})
        .then((res) => {
          if (state) {
            state.ollama = res;
            syncUiFromState(state);
          }
        })
        .catch(() => {});
    }
  }

  boot();
})();
