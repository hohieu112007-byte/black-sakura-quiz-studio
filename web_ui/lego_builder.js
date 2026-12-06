/* Interactive 2D Wire Node-Graph + Clean Vertical Stack Workflow Studio */
(() => {
  const LegoStudio = {
    catalog: [],
    workflows: [],
    templates: [],
    currentWf: null,
    blockStatuses: {},
    activeEdgeId: null,
    _edgePulseTimer: null,
    zoom: 1.0,
    undoStack: [],
    redoStack: [],
    viewMode: "graph", // "graph" (nối dây 2D) | "list" (xếp dọc không đè chữ)
    paletteCategory: "all",
    dragSrcIndex: null,
    _wiring: null,

    _outputsForType(btype) {
      if (btype === "wait_condition" || btype === "wait_video_end" || btype === "if_template") return ["true", "false"];
      if (btype === "branch_confidence") return ["high", "low"];
      return ["out"];
    },

    _snapshotWf() {
      if (!this.currentWf) return null;
      return JSON.stringify({ blocks: this.currentWf.blocks || [], edges: this.currentWf.edges || [] });
    },

    _pushUndo() {
      const snap = this._snapshotWf();
      if (!snap) return;
      if (this.undoStack.length && this.undoStack[this.undoStack.length - 1] === snap) return;
      this.undoStack.push(snap);
      if (this.undoStack.length > 30) this.undoStack.shift();
      this.redoStack = [];
    },

    undo() {
      if (!this.currentWf || !this.undoStack.length) return;
      this.redoStack.push(this._snapshotWf());
      const prev = JSON.parse(this.undoStack.pop());
      this.currentWf.blocks = prev.blocks || [];
      this.currentWf.edges = prev.edges || [];
      this._dirty = true;
      this.renderView();
      this.toast("↩ Undo");
    },

    redo() {
      if (!this.currentWf || !this.redoStack.length) return;
      const cur = this._snapshotWf();
      if (cur) this.undoStack.push(cur);
      const next = JSON.parse(this.redoStack.pop());
      this.currentWf.blocks = next.blocks || [];
      this.currentWf.edges = next.edges || [];
      this._dirty = true;
      this.renderView();
      this.toast("↪ Redo");
    },

    setZoom(nextZoom) {
      this.zoom = Math.max(0.55, Math.min(1.45, Math.round(nextZoom * 100) / 100));
      const stage = document.getElementById("flow-stage");
      const lbl = document.getElementById("wf-zoom-label");
      if (stage) stage.style.transform = `scale(${this.zoom})`;
      if (lbl) lbl.textContent = `${Math.round(this.zoom * 100)}%`;
      requestAnimationFrame(() => this.renderWires());
    },

    init(state, apiFn, toastFn) {
      this.api = apiFn;
      this.toast = toastFn;
      this.syncState(state);
      this.bindToolbar();
    },

    syncState(state) {
      this.catalog = state.block_catalog || [];
      this.workflows = state.workflows || [];
      this.templates = state.templates || [];
      const activeId = state.settings?.active_workflow_id || (this.workflows[0] && this.workflows[0].id);
      if (!this.currentWf && this.workflows.length) {
        this.selectWorkflow(activeId || this.workflows[0].id);
      } else if (this.currentWf) {
        const refreshed = this.workflows.find((w) => w.id === this.currentWf.id);
        if (refreshed && !this._dirty) this.currentWf = JSON.parse(JSON.stringify(refreshed));
      }
      this.renderPalette();
      this.renderWorkflowSelect();
      this.renderView();
    },

    selectWorkflow(wfId) {
      const found = this.workflows.find((w) => w.id === wfId) || this.workflows[0];
      if (!found) return;
      this.currentWf = JSON.parse(JSON.stringify(found));
      this._ensureGraphMetadata();
      this._dirty = false;
      this.undoStack = [];
      this.redoStack = [];
      this.blockStatuses = {};
      this.activeEdgeId = null;
      const nameInp = document.getElementById("inp-workflow-name");
      const delayInp = document.getElementById("inp-wf-delay");
      if (nameInp) nameInp.value = this.currentWf.name || "";
      if (delayInp) delayInp.value = this.currentWf.loop_delay ?? 1.0;
      this.renderWorkflowSelect();
      this.renderView();
    },

    _ensureGraphMetadata() {
      if (!this.currentWf) return;
      const blocks = this.currentWf.blocks || [];
      blocks.forEach((b, idx) => {
        if (typeof b.x !== "number" || typeof b.y !== "number") {
          b.x = 36 + (idx % 3) * 285;
          b.y = 36 + Math.floor(idx / 3) * 195;
        }
        if (!Array.isArray(b.outputs) || !b.outputs.length) {
          b.outputs = this._outputsForType(b.type);
        }
      });
      if (!Array.isArray(this.currentWf.edges)) {
        this.currentWf.edges = [];
        for (let i = 0; i + 1 < blocks.length; i++) {
          const outs = this._outputsForType(blocks[i].type);
          this.currentWf.edges.push({
            id: `edg_${i}_${blocks[i].id}`,
            from_node: blocks[i].id,
            from_port: outs[0] || "out",
            to_node: blocks[i + 1].id,
            to_port: "in",
          });
        }
      }
    },

    renderWorkflowSelect() {
      const ids = ["sel-workflow", "sel-home-workflow"];
      ids.forEach((elId) => {
        const sel = document.getElementById(elId);
        if (!sel) return;
        sel.innerHTML = "";
        this.workflows.forEach((wf) => {
          const opt = document.createElement("option");
          opt.value = wf.id;
          opt.textContent = wf.name;
          if (this.currentWf && wf.id === this.currentWf.id) opt.selected = true;
          sel.appendChild(opt);
        });
      });
    },

    renderPalette() {
      const box = document.getElementById("lego-palette");
      if (!box) return;
      box.innerHTML = "";
      const cat = this.paletteCategory || "all";
      const filtered = this.catalog.filter((m) => cat === "all" || m.category === cat);
      filtered.forEach((rawMeta) => {
        const meta = window.SakugaI18n ? window.SakugaI18n.blockMeta(rawMeta) : rawMeta;
        const div = document.createElement("div");
        div.className = "lego-palette-item";
        div.style.setProperty("--blk-color", meta.color || "#ff3366");
        div.draggable = true;
        const iconDiv = document.createElement("div");
        iconDiv.style.fontSize = "1.25rem";
        iconDiv.textContent = meta.icon || "🧱";
        const bodyDiv = document.createElement("div");
        const strong = document.createElement("strong");
        strong.textContent = `+ ${meta.title}`;
        const span = document.createElement("span");
        span.textContent = meta.desc || "";
        bodyDiv.append(strong, span);
        div.append(iconDiv, bodyDiv);
        div.addEventListener("click", (ev) => {
          this.addBlock(meta.type);
          if (window.SakugaVFX) window.SakugaVFX.snap(ev.clientX, ev.clientY, meta.color);
        });
        div.addEventListener("dragstart", (ev) => {
          ev.dataTransfer.setData("text/lego-new-type", meta.type);
        });
        box.appendChild(div);
      });
    },

    addBlock(type, insertIdx = null, pos = null) {
      if (!this.currentWf) return;
      this._ensureGraphMetadata();
      this._pushUndo();
      const meta = this.catalog.find((m) => m.type === type) || this.catalog[0];
      const n = this.currentWf.blocks.length;
      const blk = {
        id: "blk_" + Math.random().toString(16).slice(2, 8),
        type: meta.type,
        enabled: true,
        x: pos ? Math.max(16, Math.round(pos.x)) : 36 + (n % 3) * 320,
        y: pos ? Math.max(16, Math.round(pos.y)) : 36 + Math.floor(n / 3) * 225,
        outputs: this._outputsForType(meta.type),
        params: JSON.parse(JSON.stringify(meta.default_params || {})),
      };
      if (insertIdx === null || insertIdx < 0 || insertIdx > n) {
        this.currentWf.blocks.push(blk);
        // Auto-wire from previous last node if linear chain
        if (n > 0) {
          const prev = this.currentWf.blocks[n - 1];
          const prevOuts = this._outputsForType(prev.type);
          this.currentWf.edges.push({
            id: "edg_" + Math.random().toString(16).slice(2, 8),
            from_node: prev.id,
            from_port: prevOuts[0] || "out",
            to_node: blk.id,
            to_port: "in",
          });
        }
      } else {
        this.currentWf.blocks.splice(insertIdx, 0, blk);
      }
      this._dirty = true;
      this.renderView();
    },

    autoWireSequential() {
      if (!this.currentWf) return;
      this._pushUndo();
      const blocks = this.currentWf.blocks || [];
      this.currentWf.edges = [];
      for (let i = 0; i + 1 < blocks.length; i++) {
        const outs = this._outputsForType(blocks[i].type);
        this.currentWf.edges.push({
          id: `edg_${i}_${blocks[i].id}`,
          from_node: blocks[i].id,
          from_port: outs[0] || "out",
          to_node: blocks[i + 1].id,
          to_port: "in",
        });
      }
      this._dirty = true;
      this.renderView();
      this.toast("Đã nối dây tuần tự theo thứ tự thẻ!");
    },

    autoTidyLayout() {
      if (!this.currentWf) return;
      this._pushUndo();
      (this.currentWf.blocks || []).forEach((b, idx) => {
        b.x = 36 + (idx % 3) * 320;
        b.y = 36 + Math.floor(idx / 3) * 225;
      });
      this._dirty = true;
      this.renderView();
    },

    clearAllWires() {
      if (!this.currentWf) return;
      this._pushUndo();
      this.currentWf.edges = [];
      this._dirty = true;
      this.renderView();
      this.toast(window.SakugaI18n?.lang === "en" ? "All wires cut." : "Đã cắt hết toàn bộ dây nối.");
    },

    _removeEdgeById(edgeId, clientX = null, clientY = null) {
      if (!this.currentWf) return;
      this._pushUndo();
      this.currentWf.edges = (this.currentWf.edges || []).filter((e) => e.id !== edgeId);
      this._dirty = true;
      this.renderGraph();
      if (window.SakugaVFX && clientX !== null && clientY !== null) {
        window.SakugaVFX.puff(clientX, clientY);
      }
    },

    _disconnectPort(nodeId, kind, portName, clientX = null, clientY = null) {
      if (!this.currentWf) return;
      const before = (this.currentWf.edges || []).length;
      if (before) this._pushUndo();
      this.currentWf.edges = (this.currentWf.edges || []).filter((e) => {
        if (kind === "out") return !(e.from_node === nodeId && (e.from_port || "out") === portName);
        return !(e.to_node === nodeId && (e.to_port || "in") === portName);
      });
      if (this.currentWf.edges.length !== before) {
        this._dirty = true;
        this.renderGraph();
        if (window.SakugaVFX && clientX !== null && clientY !== null) {
          window.SakugaVFX.puff(clientX, clientY);
        }
        this.toast(window.SakugaI18n?.lang === "en" ? "Wire disconnected." : "Đã cắt dây nối ở cổng.");
      }
    },

    _renderParamInputs(blk) {
      const p = blk.params || {};
      const en = window.SakugaI18n && window.SakugaI18n.lang === "en";
      const wrap = document.createElement("div");
      wrap.className = "lego-params";

      const addInput = (key, labelVi, labelEn, type, extra = {}) => {
        const lbl = document.createElement("label");
        lbl.className = "lego-param";
        lbl.textContent = (en ? labelEn : labelVi) + ": ";
        let el;
        if (type === "select") {
          el = document.createElement("select");
          (extra.options || []).forEach(([val, text]) => {
            const opt = document.createElement("option");
            opt.value = val;
            opt.textContent = text;
            if (String(p[key] ?? "") === String(val)) opt.selected = true;
            el.appendChild(opt);
          });
        } else if (type === "checkbox") {
          el = document.createElement("input");
          el.type = "checkbox";
          el.checked = Boolean(p[key]);
        } else {
          el = document.createElement("input");
          el.type = type;
          el.value = p[key] ?? "";
          if (extra.step) el.step = extra.step;
          if (extra.min !== undefined) el.min = extra.min;
          if (extra.placeholder) el.placeholder = extra.placeholder;
          if (type === "number") el.style.width = "60px";
        }
        el.addEventListener("change", () => {
          if (type === "checkbox") p[key] = el.checked;
          else if (type === "number") p[key] = Number(el.value);
          else p[key] = el.value;
          this._dirty = true;
        });
        lbl.appendChild(el);
        wrap.appendChild(lbl);
      };

      switch (blk.type) {
        case "lens_read":
          addInput("instruction", "Ghi chú AI", "AI Prompt", "text", {
            placeholder: en ? "e.g. Solve step by step, translate..." : "vd: Giải chi tiết, dịch tiếng Việt...",
          });
          addInput("provider", "Nguồn AI", "AI Provider", "select", {
            options: [
              ["inherit", en ? "Default setting" : "Theo cài đặt chung"],
              ["local_router", "Local AI Router (Ollama)"],
              ["deepseek_web", "DeepSeek Web"],
              ["deepseek_api", "DeepSeek API"],
              ["custom_openai", "OpenAI / Gemini / Custom"],
              ["quick_docs", en ? "Quick Docs" : "Tra nhanh Docs"],
              ["quick_web", en ? "Quick Web" : "Tra nhanh Web"],
            ],
          });
          addInput("use_vision", "Gửi kèm ảnh", "Send Image", "checkbox");
          break;
        case "scan":
          addInput("engine", "Chế độ", "Engine", "select", {
            options: [
              ["inherit", en ? "Default setting" : "Theo cài đặt chung"],
              ["direct_uia", en ? "Option 1: Direct PC/UIA" : "Option 1: Đọc thẳng PC/UIA"],
              ["visual_ocr", en ? "Option 2: Visual OCR" : "Option 2: Ảnh OCR"],
            ],
          });
          break;
        case "lookup_docs":
          addInput("top_k", "Số đoạn", "Top K", "number", { min: 1, step: 1 });
          break;
        case "lookup_web":
          addInput("max_results", "Số KQ", "Results", "number", { min: 1, step: 1 });
          addInput("synthesize", "Tóm tắt AI", "AI Summary", "checkbox");
          break;
        case "solve_ai":
          addInput("provider", "Nguồn", "Provider", "select", {
            options: [
              ["local_router", "Local AI Router"],
              ["custom_openai", "Custom OpenAI API"],
              ["deepseek_web", "DeepSeek Web"],
              ["deepseek_api", "DeepSeek API"],
            ],
          });
          addInput("tier", "Tầng", "Tier", "select", {
            options: [
              ["auto", en ? "Auto" : "Tự động"],
              ["fast_text", en ? "Fast Text" : "Chữ nhanh"],
              ["vision", "Vision"],
              ["reasoning", en ? "Reasoning" : "Suy luận sâu"],
            ],
          });
          addInput("use_vision", "Kèm ảnh", "Vision", "checkbox");
          break;
        case "answer_action":
          addInput("mode", "Xử lý", "Action", "select", {
            options: [
              ["auto_click", en ? "Auto click" : "Tự click đáp án"],
              ["show_picker", en ? "Show Picker" : "Hiện Bảng chọn"],
              ["copy_only", en ? "Copy only" : "Chỉ Copy"],
            ],
          });
          break;
        case "click_template": {
          addInput("template_id", "Ảnh nút", "Image", "select", {
            options: [["", en ? "-- Select image --" : "-- Chọn ảnh nút --"]].concat(
              this.templates.map((t) => [t.id, t.name])
            ),
          });
          addInput("click_type", "Kiểu bấm", "Click", "select", {
            options: [
              ["left", en ? "Left click" : "Chuột trái"],
              ["double", en ? "Double click" : "Nháy đúp"],
              ["right", en ? "Right click" : "Chuột phải"],
            ],
          });
          addInput("offset_x", "Lệch X", "Off X", "number", { step: 5 });
          addInput("offset_y", "Lệch Y", "Off Y", "number", { step: 5 });
          addInput("timeout_sec", "Chờ (s)", "Wait (s)", "number", { min: 0.5, step: 0.5 });
          addInput("optional", "Tùy chọn", "Optional", "checkbox");
          const tplObj = this.templates.find((t) => t.id === p.template_id);
          if (tplObj && tplObj.preview_b64 && String(tplObj.preview_b64).startsWith("data:image/")) {
            const thumb = document.createElement("img");
            thumb.className = "flow-tpl-thumb";
            thumb.src = tplObj.preview_b64;
            thumb.alt = tplObj.name || "";
            wrap.appendChild(thumb);
          }
          break;
        }
        case "if_template": {
          addInput("template_id", "Ảnh nút", "Image", "select", {
            options: [["", en ? "-- Select image --" : "-- Chọn ảnh nút --"]].concat(
              this.templates.map((t) => [t.id, t.name])
            ),
          });
          addInput("auto_click", "Thấy thì click", "Click if found", "checkbox");
          addInput("click_type", "Kiểu bấm", "Click", "select", {
            options: [
              ["left", en ? "Left click" : "Chuột trái"],
              ["double", en ? "Double click" : "Nháy đúp"],
              ["right", en ? "Right click" : "Chuột phải"],
            ],
          });
          addInput("timeout_sec", "Chờ (s)", "Wait (s)", "number", { min: 0.5, step: 0.5 });
          const tplObj = this.templates.find((t) => t.id === p.template_id);
          if (tplObj && tplObj.preview_b64 && String(tplObj.preview_b64).startsWith("data:image/")) {
            const thumb = document.createElement("img");
            thumb.className = "flow-tpl-thumb";
            thumb.src = tplObj.preview_b64;
            thumb.alt = tplObj.name || "";
            wrap.appendChild(thumb);
          }
          break;
        }
        case "click_point":
          addInput("x_pct", "X (%)", "X (%)", "number", { min: 0, step: 5 });
          addInput("y_pct", "Y (%)", "Y (%)", "number", { min: 0, step: 5 });
          addInput("click_type", "Kiểu", "Click", "select", {
            options: [
              ["left", en ? "Left" : "Trái"],
              ["double", en ? "Double" : "Đúp"],
              ["right", en ? "Right" : "Phải"],
            ],
          });
          addInput("repeat", "Lặp", "Repeat", "number", { min: 1, step: 1 });
          addInput("interval_sec", "Cách (s)", "Gap (s)", "number", { min: 0.05, step: 0.1 });
          break;
        case "drag_template":
          addInput("from_template_id", "Từ ảnh", "From", "select", {
            options: [["", en ? "-- Source --" : "-- Ảnh nguồn --"]].concat(
              this.templates.map((t) => [t.id, t.name])
            ),
          });
          addInput("to_template_id", "Tới ảnh", "To", "select", {
            options: [["", en ? "-- Offset only --" : "-- Kéo theo Offset --"]].concat(
              this.templates.map((t) => [t.id, t.name])
            ),
          });
          addInput("offset_x", "Lệch X", "Off X", "number", { step: 10 });
          addInput("offset_y", "Lệch Y", "Off Y", "number", { step: 10 });
          addInput("duration_sec", "Tốc độ (s)", "Dur (s)", "number", { min: 0.15, step: 0.1 });
          break;
        case "type_text":
          addInput("template_id", "Ô nhập", "Target", "select", {
            options: [["", en ? "-- Focused field --" : "-- Ô đang trỏ --"]].concat(
              this.templates.map((t) => [t.id, t.name])
            ),
          });
          addInput("text", "Nội dung", "Text", "text", { placeholder: "Chữ muốn gõ/dán..." });
          addInput("press_enter", "Nhấn Enter", "Enter", "checkbox");
          break;
        case "click_text_button":
          addInput("text", "Chữ nút", "Text", "text", { placeholder: "Tiếp tục / Xác nhận" });
          addInput("red_only", "Chỉ nút đỏ", "Red only", "checkbox");
          addInput("timeout_sec", "Chờ (s)", "Wait (s)", "number", { min: 0.5, step: 0.5 });
          break;
        case "wait_condition":
          addInput("condition", "ĐK", "Cond", "select", {
            options: [
              ["template_visible", en ? "Template visible" : "Thấy ảnh nút"],
              ["template_gone", en ? "Template gone" : "Mất ảnh nút"],
              ["text_contains", en ? "Text contains" : "Chứa từ khóa"],
              ["feedback_correct", en ? "Correct feedback" : "Báo Trả lời đúng"],
            ],
          });
          if (p.condition === "template_visible" || p.condition === "template_gone") {
            addInput("value", "Ảnh nút", "Image", "select", {
              options: [["", en ? "-- Select image --" : "-- Chọn ảnh --"]].concat(
                this.templates.map((t) => [t.id, t.name])
              ),
            });
          } else {
            addInput("value", "Giá trị", "Value", "text", { placeholder: "keyword..." });
          }
          addInput("timeout_sec", "Đợi (s)", "Wait (s)", "number", { min: 0.5, step: 0.5 });
          break;
        case "scroll":
          addInput("notches", "Nấc", "Notches", "number", { step: 1 });
          addInput("steps", "Nhịp", "Steps", "number", { min: 1, step: 1 });
          break;
        case "delay":
          addInput("seconds", "Giây", "Sec", "number", { min: 0.1, step: 0.2 });
          break;
        case "press_key":
          addInput("keys", "Phím", "Keys", "text", { placeholder: "enter / ctrl+v" });
          break;
        case "branch_confidence":
          addInput("min_level", "Ngưỡng", "Min Level", "select", {
            options: [
              ["Cao", en ? "High only" : "Chỉ Cao"],
              ["Trung bình+", en ? "Medium+" : "Trung bình+"],
            ],
          });
          break;
        case "paste_answer":
          addInput("template_id", "Ô nhập", "Target", "select", {
            options: [["", en ? "-- Focused field --" : "-- Ô đang trỏ --"]].concat(
              this.templates.map((t) => [t.id, t.name])
            ),
          });
          addInput("press_enter", "Gửi Enter", "Press Enter", "checkbox");
          break;
        case "wait_video_end":
          addInput("timeout_sec", "Đợi (s)", "Wait (s)", "number", { min: 1, step: 1 });
          addInput("auto_play", "Tự Play", "Auto Play", "checkbox");
          break;
      }
      return wrap;
    },

    renderView() {
      const wrap = document.getElementById("flow-graph-wrap");
      const stack = document.getElementById("lego-stack");
      const btnG = document.getElementById("btn-wf-mode-graph");
      const btnL = document.getElementById("btn-wf-mode-list");
      if (btnG) btnG.classList.toggle("sk-btn-cyan", this.viewMode === "graph");
      if (btnL) btnL.classList.toggle("sk-btn-cyan", this.viewMode === "list");

      if (this.viewMode === "graph") {
        if (wrap) wrap.style.display = "block";
        if (stack) stack.style.display = "none";
        this.renderGraph();
      } else {
        if (wrap) wrap.style.display = "none";
        if (stack) stack.style.display = "flex";
        this.renderStack();
      }
    },

    _getPortAnchor(nodeId, kind, portName) {
      const stage = document.getElementById("flow-stage");
      if (!stage) return null;
      const el = stage.querySelector(
        `[data-node-id="${nodeId}"][data-port-kind="${kind}"][data-port-name="${portName}"]`
      );
      if (!el) return null;
      const z = this.zoom || 1;
      const stRect = stage.getBoundingClientRect();
      const pRect = el.getBoundingClientRect();
      return {
        x: (pRect.left - stRect.left + pRect.width / 2) / z,
        y: (pRect.top - stRect.top + pRect.height / 2) / z,
      };
    },

    renderWires(tempLine = null) {
      const svg = document.getElementById("flow-svg");
      const cutsLayer = document.getElementById("flow-cuts-layer");
      if (!svg || !this.currentWf) return;
      svg.innerHTML = "";
      if (cutsLayer) cutsLayer.innerHTML = "";
      const ns = "http://www.w3.org/2000/svg";

      // Arrowhead marker so wire direction is unmistakable
      const defs = document.createElementNS(ns, "defs");
      const addMarker = (id, color) => {
        const marker = document.createElementNS(ns, "marker");
        marker.setAttribute("id", id);
        marker.setAttribute("viewBox", "0 0 10 10");
        marker.setAttribute("refX", "8");
        marker.setAttribute("refY", "5");
        marker.setAttribute("markerWidth", "6");
        marker.setAttribute("markerHeight", "6");
        marker.setAttribute("orient", "auto-start-reverse");
        const poly = document.createElementNS(ns, "path");
        poly.setAttribute("d", "M 0 1.5 L 9 5 L 0 8.5 z");
        poly.setAttribute("fill", color);
        marker.appendChild(poly);
        defs.appendChild(marker);
      };
      addMarker("flow-arrow-ink", "#1e1f26");
      addMarker("flow-arrow-lime", "#16a34a");
      addMarker("flow-arrow-pri", "#ff3366");
      svg.appendChild(defs);

      const computeCurve = (x1, y1, x2, y2) => {
        const goingRight = x2 >= x1 - 24;
        const dx = goingRight ? Math.max(54, (x2 - x1) * 0.5) : Math.max(120, Math.abs(x1 - x2) * 0.45);
        const cx1 = x1 + dx;
        const cy1 = goingRight ? y1 : y1 + (y2 >= y1 ? 72 : -72);
        const cx2 = x2 - dx;
        const cy2 = goingRight ? y2 : y2 + (y2 >= y1 ? -72 : 72);
        const d = `M ${x1} ${y1} C ${cx1} ${cy1}, ${cx2} ${cy2}, ${x2} ${y2}`;
        // Cubic Bezier midpoint t=0.5 for exact scissor cut button placement
        const mx = 0.125 * x1 + 0.375 * cx1 + 0.375 * cx2 + 0.125 * x2;
        const my = 0.125 * y1 + 0.375 * cy1 + 0.375 * cy2 + 0.125 * y2;
        return { d, mx, my };
      };

      const renderEdge = (x1, y1, x2, y2, cls, edge = null) => {
        const { d, mx, my } = computeCurve(x1, y1, x2, y2);
        const g = document.createElementNS(ns, "g");
        g.setAttribute("class", "flow-wire-group");

        const vis = document.createElementNS(ns, "path");
        vis.setAttribute("d", d);
        vis.setAttribute("class", cls);
        if (edge) {
          const markerId = edge.from_port === "true" ? "flow-arrow-lime" : edge.from_port === "false" ? "flow-arrow-pri" : "flow-arrow-ink";
          vis.setAttribute("marker-end", `url(#${markerId})`);
        }

        const hit = document.createElementNS(ns, "path");
        hit.setAttribute("d", d);
        hit.setAttribute("class", "flow-wire-hit");

        g.appendChild(vis);
        g.appendChild(hit);

        if (edge) {
          const cutHandler = (ev) => {
            ev.stopPropagation();
            ev.preventDefault();
            this._removeEdgeById(edge.id, ev.clientX, ev.clientY);
          };
          hit.addEventListener("click", cutHandler);
          hit.addEventListener("contextmenu", cutHandler);

          if (cutsLayer) {
            const cutBtn = document.createElement("button");
            cutBtn.type = "button";
            cutBtn.className = "flow-wire-cut-btn";
            cutBtn.textContent = "✂";
            cutBtn.title = window.SakugaI18n?.lang === "en" ? "Click to cut wire" : "Bấm để cắt dây nối này";
            cutBtn.style.left = `${Math.round(mx)}px`;
            cutBtn.style.top = `${Math.round(my)}px`;
            cutBtn.addEventListener("click", cutHandler);
            cutsLayer.appendChild(cutBtn);
          }
        }
        return g;
      };

      (this.currentWf.edges || []).forEach((edge) => {
        const p1 = this._getPortAnchor(edge.from_node, "out", edge.from_port || "out");
        const p2 = this._getPortAnchor(edge.to_node, "in", edge.to_port || "in");
        if (!p1 || !p2) return;
        let cls = "flow-wire";
        if (edge.from_port === "true" || edge.from_port === "high") cls += " flow-wire-true";
        else if (edge.from_port === "false" || edge.from_port === "low") cls += " flow-wire-false";
        if (this.activeEdgeId && edge.id === this.activeEdgeId) cls += " flow-wire-active";
        svg.appendChild(renderEdge(p1.x, p1.y, p2.x, p2.y, cls, edge));
      });

      if (tempLine) {
        svg.appendChild(
          renderEdge(tempLine.x1, tempLine.y1, tempLine.x2, tempLine.y2, "flow-wire flow-wire-temp", null)
        );
      }
    },

    renderGraph() {
      const layer = document.getElementById("flow-nodes-layer");
      const wrap = document.getElementById("flow-graph-wrap");
      const stage = document.getElementById("flow-stage");
      if (!layer || !stage || !this.currentWf) return;
      this._ensureGraphMetadata();
      layer.innerHTML = "";

      if (wrap) {
        wrap.ondragover = (ev) => ev.preventDefault();
        wrap.ondrop = (ev) => {
          ev.preventDefault();
          const newType = ev.dataTransfer.getData("text/lego-new-type");
          if (newType) {
            const stRect = stage.getBoundingClientRect();
            const z = this.zoom || 1;
            this.addBlock(newType, null, {
              x: (ev.clientX - stRect.left) / z - 110,
              y: (ev.clientY - stRect.top) / z - 24,
            });
            if (window.SakugaVFX) window.SakugaVFX.snap(ev.clientX, ev.clientY);
          }
        };
        if (!wrap._sakugaZoomBound) {
          wrap._sakugaZoomBound = true;
          wrap.addEventListener(
            "wheel",
            (ev) => {
              if (!ev.ctrlKey) return;
              ev.preventDefault();
              this.setZoom(this.zoom + (ev.deltaY < 0 ? 0.1 : -0.1));
            },
            { passive: false }
          );
          wrap.addEventListener("pointerdown", (ev) => {
            if (ev.target.closest(".flow-node, .flow-port, .flow-wire-cut-btn")) return;
            const startX = ev.clientX;
            const startY = ev.clientY;
            const origLeft = wrap.scrollLeft;
            const origTop = wrap.scrollTop;
            const onMove = (mv) => {
              wrap.scrollLeft = origLeft - (mv.clientX - startX);
              wrap.scrollTop = origTop - (mv.clientY - startY);
            };
            const onUp = () => {
              window.removeEventListener("pointermove", onMove);
              window.removeEventListener("pointerup", onUp);
            };
            window.addEventListener("pointermove", onMove);
            window.addEventListener("pointerup", onUp);
          });
        }
      }

      const blocks = this.currentWf.blocks || [];
      const edges = this.currentWf.edges || [];
      const incoming = new Set(edges.map((e) => e.to_node));
      const startNode = blocks.find((b) => !incoming.has(b.id)) || blocks[0];

      let maxX = 1100;
      let maxY = 720;

      blocks.forEach((blk, idx) => {
        const rawMeta = this.catalog.find((m) => m.type === blk.type) || { title: blk.type, icon: "🧱", color: "#ff3366" };
        const meta = window.SakugaI18n ? window.SakugaI18n.blockMeta(rawMeta) : rawMeta;
        const st = this.blockStatuses[blk.id];
        maxX = Math.max(maxX, (blk.x || 0) + 320);
        maxY = Math.max(maxY, (blk.y || 0) + 240);

        const node = document.createElement("div");
        node.className = "flow-node" + (blk.enabled ? "" : " disabled-blk") + (st?.status === "running" ? " running" : "");
        node.style.left = `${blk.x}px`;
        node.style.top = `${blk.y}px`;
        node.style.setProperty("--blk-color", meta.color || "#ff3366");

        if (startNode && startNode.id === blk.id) {
          const badge = document.createElement("div");
          badge.className = "flow-start-badge";
          badge.textContent = "START ▶";
          node.appendChild(badge);
        }

        const head = document.createElement("div");
        head.className = "flow-node-head";
        const headTitle = document.createElement("span");
        headTitle.textContent = `${meta.icon} #${idx + 1} ${meta.title}`;
        head.appendChild(headTitle);

        const headActs = document.createElement("div");
        headActs.className = "row-gap";
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = Boolean(blk.enabled);
        chk.onchange = () => { this._pushUndo(); blk.enabled = chk.checked; this._dirty = true; this.renderGraph(); };
        const del = document.createElement("button");
        del.className = "sk-btn sk-btn-sm sk-btn-ghost";
        del.textContent = "✕";
        del.onclick = (ev) => {
          ev.stopPropagation();
          this._pushUndo();
          this.currentWf.blocks = blocks.filter((b) => b.id !== blk.id);
          this.currentWf.edges = edges.filter((e) => e.from_node !== blk.id && e.to_node !== blk.id);
          this._dirty = true;
          this.renderGraph();
          if (window.SakugaVFX) window.SakugaVFX.puff(ev.clientX, ev.clientY);
        };
        headActs.append(chk, del);
        head.appendChild(headActs);
        node.appendChild(head);
        node.appendChild(this._renderParamInputs(blk));

        if (st) {
          const stDiv = document.createElement("div");
          stDiv.className = "lego-status-line";
          stDiv.textContent = `[${st.status.toUpperCase()}${st.elapsed_ms ? ` • ${st.elapsed_ms}ms` : ""}] ${st.detail}`;
          node.appendChild(stDiv);
        }

        // Input & Output wire ports (bidirectional drag + right-click/Shift-click to cut)
        const portsRow = document.createElement("div");
        portsRow.className = "flow-ports-row";
        const hasInWire = edges.some((e) => e.to_node === blk.id);

        const attachWireDrag = (portEl, kind, portName) => {
          portEl.addEventListener("contextmenu", (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            this._disconnectPort(blk.id, kind, portName, ev.clientX, ev.clientY);
          });
          portEl.addEventListener("pointerdown", (ev) => {
            if (ev.button === 2) return;
            ev.stopPropagation();
            ev.preventDefault();
            if (ev.shiftKey) {
              this._disconnectPort(blk.id, kind, portName, ev.clientX, ev.clientY);
              return;
            }
            const anchor = this._getPortAnchor(blk.id, kind, portName);
            if (!anchor) return;
            const oppositeKind = kind === "out" ? "in" : "out";
            stage.querySelectorAll(`[data-port-kind="${oppositeKind}"]`).forEach((p) => {
              if (p.dataset.nodeId !== blk.id) p.classList.add("flow-port-ready");
            });

            const onMove = (mv) => {
              const stRect = stage.getBoundingClientRect();
              const z = this.zoom || 1;
              const mx = (mv.clientX - stRect.left) / z;
              const my = (mv.clientY - stRect.top) / z;
              this.renderWires(
                kind === "out"
                  ? { x1: anchor.x, y1: anchor.y, x2: mx, y2: my }
                  : { x1: mx, y1: my, x2: anchor.x, y2: anchor.y }
              );
            };
            const onUp = (up) => {
              window.removeEventListener("pointermove", onMove);
              window.removeEventListener("pointerup", onUp);
              stage.querySelectorAll(".flow-port-ready").forEach((p) => p.classList.remove("flow-port-ready"));

              const targetPort = document
                .elementFromPoint(up.clientX, up.clientY)
                ?.closest?.(`[data-port-kind="${oppositeKind}"]`);
              if (targetPort && targetPort.dataset.nodeId && targetPort.dataset.nodeId !== blk.id) {
                this._pushUndo();
                const fromNode = kind === "out" ? blk.id : targetPort.dataset.nodeId;
                const fromPort = kind === "out" ? portName : (targetPort.dataset.portName || "out");
                const toNode = kind === "out" ? targetPort.dataset.nodeId : blk.id;
                const toPort = "in";
                this.currentWf.edges = (this.currentWf.edges || []).filter(
                  (e) => !(e.from_node === fromNode && (e.from_port || "out") === fromPort)
                );
                this.currentWf.edges.push({
                  id: "edg_" + Math.random().toString(16).slice(2, 8),
                  from_node: fromNode,
                  from_port: fromPort,
                  to_node: toNode,
                  to_port: toPort,
                });
                this._dirty = true;
                this.renderGraph();
                if (window.SakugaVFX) window.SakugaVFX.snap(up.clientX, up.clientY, meta.color);
                return;
              }
              this.renderWires();
            };
            window.addEventListener("pointermove", onMove);
            window.addEventListener("pointerup", onUp);
          });
        };

        const inPort = document.createElement("span");
        inPort.className = "flow-port flow-port-in" + (hasInWire ? " flow-port-connected" : "");
        inPort.textContent = window.SakugaI18n?.lang === "en" ? "● In" : "● Vào";
        inPort.title = window.SakugaI18n?.lang === "en"
          ? "Drag to connect wire • Right-click / Shift-click to cut"
          : "Kéo để nối dây • Chuột phải hoặc Shift+Click để cắt dây";
        inPort.dataset.nodeId = blk.id;
        inPort.dataset.portKind = "in";
        inPort.dataset.portName = "in";
        attachWireDrag(inPort, "in", "in");
        portsRow.appendChild(inPort);

        const outBox = document.createElement("div");
        outBox.className = "row-gap";
        (blk.outputs || this._outputsForType(blk.type)).forEach((pname) => {
          const hasOutWire = edges.some((e) => e.from_node === blk.id && (e.from_port || "out") === pname);
          const portStyleCls =
            pname === "true" ? " flow-port-true" :
            pname === "false" ? " flow-port-false" :
            pname === "high" ? " flow-port-high" :
            pname === "low" ? " flow-port-low" : "";
          const outP = document.createElement("span");
          outP.className =
            "flow-port flow-port-out" +
            (hasOutWire ? " flow-port-connected" : "") +
            portStyleCls;
          const enLang = window.SakugaI18n?.lang === "en";
          outP.textContent =
            pname === "true" ? (enLang ? "True ●" : "Đúng ●") :
            pname === "false" ? (enLang ? "False ●" : "Sai ●") :
            pname === "high" ? (enLang ? "High ●" : "Cao ●") :
            pname === "low" ? (enLang ? "Low ●" : "Thấp ●") :
            (enLang ? "Out ●" : "Ra ●");
          outP.title = enLang
            ? "Drag to connect wire • Right-click / Shift-click to cut"
            : "Kéo sang cổng Vào để nối dây • Chuột phải hoặc Shift+Click để cắt";
          outP.dataset.nodeId = blk.id;
          outP.dataset.portKind = "out";
          outP.dataset.portName = pname;
          attachWireDrag(outP, "out", pname);
          outBox.appendChild(outP);
        });
        portsRow.appendChild(outBox);
        node.appendChild(portsRow);

        // Dragging node freely on 2D stage (scaled by current zoom)
        head.addEventListener("pointerdown", (ev) => {
          if (ev.target.closest("input, button")) return;
          ev.preventDefault();
          const startMouseX = ev.clientX;
          const startMouseY = ev.clientY;
          const origX = blk.x;
          const origY = blk.y;
          let moved = false;
          const onMove = (mv) => {
            const z = this.zoom || 1;
            const nx = Math.max(12, Math.round(origX + (mv.clientX - startMouseX) / z));
            const ny = Math.max(12, Math.round(origY + (mv.clientY - startMouseY) / z));
            if (!moved && (nx !== origX || ny !== origY)) {
              this._pushUndo();
              moved = true;
            }
            blk.x = nx;
            blk.y = ny;
            node.style.left = `${blk.x}px`;
            node.style.top = `${blk.y}px`;
            this.renderWires();
          };
          const onUp = () => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            this._dirty = true;
          };
          window.addEventListener("pointermove", onMove);
          window.addEventListener("pointerup", onUp);
        });

        layer.appendChild(node);
      });

      stage.style.minWidth = `${maxX}px`;
      stage.style.minHeight = `${maxY}px`;
      stage.style.transform = `scale(${this.zoom || 1})`;
      requestAnimationFrame(() => this.renderWires());
    },

    renderStack() {
      const stack = document.getElementById("lego-stack");
      if (!stack || !this.currentWf) return;
      stack.innerHTML = "";

      if (!this.currentWf.blocks.length) {
        stack.innerHTML = `<div class="empty-hint">Chưa có thẻ nào. Bấm hoặc kéo thẻ từ cột trái!</div>`;
      }

      stack.ondragover = (ev) => ev.preventDefault();
      stack.ondrop = (ev) => {
        ev.preventDefault();
        const newType = ev.dataTransfer.getData("text/lego-new-type");
        if (newType) {
          this.addBlock(newType);
          if (window.SakugaVFX) window.SakugaVFX.snap(ev.clientX, ev.clientY);
        }
      };

      this.currentWf.blocks.forEach((blk, idx) => {
        const rawMeta = this.catalog.find((m) => m.type === blk.type) || { title: blk.type, icon: "🧱", color: "#ff3366" };
        const meta = window.SakugaI18n ? window.SakugaI18n.blockMeta(rawMeta) : rawMeta;
        const st = this.blockStatuses[blk.id];
        const div = document.createElement("div");
        div.className = "lego-block" + (blk.enabled ? "" : " disabled-blk") + (st?.status === "running" ? " running" : "");
        div.style.setProperty("--blk-color", meta.color || "#ff3366");
        div.draggable = true;

        div.addEventListener("dragstart", (ev) => {
          this.dragSrcIndex = idx;
          ev.dataTransfer.setData("text/lego-idx", String(idx));
        });
        div.addEventListener("dragover", (ev) => { ev.preventDefault(); div.classList.add("drag-over"); });
        div.addEventListener("dragleave", () => div.classList.remove("drag-over"));
        div.addEventListener("drop", (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          div.classList.remove("drag-over");
          const newType = ev.dataTransfer.getData("text/lego-new-type");
          if (newType) {
            this.addBlock(newType, idx);
            return;
          }
          const srcRaw = ev.dataTransfer.getData("text/lego-idx");
          const fromIdx = srcRaw !== "" ? Number(srcRaw) : this.dragSrcIndex;
          if (fromIdx !== null && fromIdx !== idx && fromIdx >= 0 && fromIdx < this.currentWf.blocks.length) {
            const [moved] = this.currentWf.blocks.splice(fromIdx, 1);
            this.currentWf.blocks.splice(idx, 0, moved);
            this._dirty = true;
            this.renderStack();
          }
        });

        const head = document.createElement("div");
        head.className = "lego-head";
        const ltitle = document.createElement("div");
        ltitle.className = "lego-title";
        const licon = document.createElement("span");
        licon.textContent = meta.icon || "🧱";
        const ltxt = document.createElement("span");
        ltxt.textContent = `#${idx + 1} ${meta.title}`;
        ltitle.append(licon, ltxt);
        head.appendChild(ltitle);

        const acts = document.createElement("div");
        acts.className = "lego-actions";
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = Boolean(blk.enabled);
        chk.onchange = () => { blk.enabled = chk.checked; this._dirty = true; this.renderStack(); };
        const btnUp = document.createElement("button");
        btnUp.className = "sk-btn sk-btn-sm";
        btnUp.textContent = "↑";
        btnUp.onclick = () => {
          if (idx > 0) {
            [this.currentWf.blocks[idx - 1], this.currentWf.blocks[idx]] = [this.currentWf.blocks[idx], this.currentWf.blocks[idx - 1]];
            this._dirty = true;
            this.renderStack();
          }
        };
        const btnDn = document.createElement("button");
        btnDn.className = "sk-btn sk-btn-sm";
        btnDn.textContent = "↓";
        btnDn.onclick = () => {
          if (idx + 1 < this.currentWf.blocks.length) {
            [this.currentWf.blocks[idx + 1], this.currentWf.blocks[idx]] = [this.currentWf.blocks[idx], this.currentWf.blocks[idx + 1]];
            this._dirty = true;
            this.renderStack();
          }
        };
        const btnDel = document.createElement("button");
        btnDel.className = "sk-btn sk-btn-sm sk-btn-ghost";
        btnDel.textContent = "✕";
        btnDel.onclick = (ev) => {
          this.currentWf.blocks.splice(idx, 1);
          this._dirty = true;
          this.renderStack();
          if (window.SakugaVFX) window.SakugaVFX.puff(ev.clientX, ev.clientY);
        };
        acts.append(chk, btnUp, btnDn, btnDel);
        head.appendChild(acts);
        div.appendChild(head);
        div.appendChild(this._renderParamInputs(blk));

        if (st) {
          const stDiv = document.createElement("div");
          stDiv.className = "lego-status-line";
          stDiv.textContent = `[${st.status.toUpperCase()}${st.elapsed_ms ? ` • ${st.elapsed_ms}ms` : ""}] ${st.detail}`;
          div.appendChild(stDiv);
        }

        stack.appendChild(div);
        if (idx + 1 < this.currentWf.blocks.length) {
          const arrow = document.createElement("div");
          arrow.className = "lego-connector-arrow";
          arrow.textContent = "⬇";
          stack.appendChild(arrow);
        }
      });
    },

    onStepEvent(ev) {
      if (!ev) return;
      if (ev.edge_id) {
        this.activeEdgeId = ev.edge_id;
        clearTimeout(this._edgePulseTimer);
        this._edgePulseTimer = setTimeout(() => {
          this.activeEdgeId = null;
          this.renderWires();
        }, 700);
        this.renderWires();
      }
      if (!ev.block_id) return;
      this.blockStatuses[ev.block_id] = ev;
      const pill = document.getElementById("wf-run-status");
      if (pill) pill.textContent = `${ev.type}: ${ev.detail}`;
      this.renderView();
    },

    async saveCurrent() {
      if (!this.currentWf) return null;
      this.currentWf.name = document.getElementById("inp-workflow-name")?.value || this.currentWf.name;
      this.currentWf.loop_delay = Number(document.getElementById("inp-wf-delay")?.value || 1.0);
      const res = await this.api("POST", "/api/workflows", this.currentWf);
      this.currentWf = res.workflow;
      this.workflows = res.workflows;
      this._dirty = false;
      await this.api("POST", "/api/settings", { active_workflow_id: this.currentWf.id });
      this.renderWorkflowSelect();
      this.renderView();
      this.toast(`Đã lưu "${this.currentWf.name}"`);
      return this.currentWf;
    },

    bindToolbar() {
      document.querySelectorAll("#palette-cats .cat-pill").forEach((pill) => {
        pill.addEventListener("click", () => {
          document.querySelectorAll("#palette-cats .cat-pill").forEach((p) => p.classList.remove("active"));
          pill.classList.add("active");
          this.paletteCategory = pill.dataset.cat || "all";
          this.renderPalette();
        });
      });
      document.getElementById("sel-workflow")?.addEventListener("change", (ev) => {
        this.selectWorkflow(ev.target.value);
        this.api("POST", "/api/settings", { active_workflow_id: ev.target.value });
      });
      document.getElementById("btn-wf-mode-graph")?.addEventListener("click", () => {
        this.viewMode = "graph";
        this.renderView();
      });
      document.getElementById("btn-wf-mode-list")?.addEventListener("click", () => {
        this.viewMode = "list";
        this.renderView();
      });
      document.getElementById("btn-wf-autowire")?.addEventListener("click", () => this.autoWireSequential());
      document.getElementById("btn-wf-autolayout")?.addEventListener("click", () => this.autoTidyLayout());
      document.getElementById("btn-wf-clearwires")?.addEventListener("click", () => this.clearAllWires());
      document.getElementById("btn-wf-undo")?.addEventListener("click", () => this.undo());
      document.getElementById("btn-wf-redo")?.addEventListener("click", () => this.redo());
      document.getElementById("btn-wf-zoom-out")?.addEventListener("click", () => this.setZoom(this.zoom - 0.1));
      document.getElementById("btn-wf-zoom-in")?.addEventListener("click", () => this.setZoom(this.zoom + 0.1));
      document.getElementById("btn-wf-zoom-reset")?.addEventListener("click", () => this.setZoom(1.0));
      document.addEventListener("keydown", (ev) => {
        if (!document.getElementById("tab-lego")?.classList.contains("active")) return;
        if (ev.target && ["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
        if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
          ev.preventDefault();
          if (ev.shiftKey) this.redo();
          else this.undo();
        } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") {
          ev.preventDefault();
          this.redo();
        }
      });
      document.getElementById("btn-wf-save")?.addEventListener("click", () => this.saveCurrent());
      document.getElementById("btn-wf-new")?.addEventListener("click", async () => {
        const created = await this.api("POST", "/api/workflows", {
          id: "wf_" + Math.random().toString(16).slice(2, 8),
          name: "Quy trình nối dây mới",
          loop_delay: 1.0,
          blocks: [],
          edges: [],
        });
        this.workflows = created.workflows;
        this.selectWorkflow(created.workflow.id);
        this.toast("Đã tạo sơ đồ trống — kéo thẻ vào và nối dây!");
      });
      document.getElementById("btn-wf-del")?.addEventListener("click", async () => {
        if (!this.currentWf) return;
        const res = await this.api("DELETE", `/api/workflows/${this.currentWf.id}`);
        this.workflows = res.workflows;
        this.selectWorkflow(this.workflows[0]?.id);
        this.toast("Đã xóa quy trình.");
      });
      document.getElementById("btn-wf-run-once")?.addEventListener("click", async () => {
        await this.saveCurrent();
        this.blockStatuses = {};
        await this.api("POST", "/api/workflows/run", { workflow_id: this.currentWf.id, loop: false });
      });
      document.getElementById("btn-wf-run-loop")?.addEventListener("click", async () => {
        await this.saveCurrent();
        this.blockStatuses = {};
        await this.api("POST", "/api/workflows/run", { workflow_id: this.currentWf.id, loop: true });
      });
      document.getElementById("btn-wf-stop")?.addEventListener("click", async () => {
        await this.api("POST", "/api/workflows/stop", {});
      });
      document.getElementById("btn-wf-export")?.addEventListener("click", () => {
        if (!this.currentWf) return;
        const blob = new Blob([JSON.stringify(this.currentWf, null, 2)], { type: "application/json" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `${this.currentWf.id}.json`;
        a.click();
      });
      document.getElementById("btn-wf-import")?.addEventListener("click", () => {
        const inp = document.createElement("input");
        inp.type = "file";
        inp.accept = ".json";
        inp.onchange = async () => {
          const file = inp.files?.[0];
          if (!file) return;
          const obj = JSON.parse(await file.text());
          obj.id = "wf_" + Math.random().toString(16).slice(2, 8);
          const res = await this.api("POST", "/api/workflows", obj);
          this.workflows = res.workflows;
          this.selectWorkflow(res.workflow.id);
          this.toast("Đã nhập quy trình JSON!");
        };
        inp.click();
      });
    },
  };

  window.LegoStudio = LegoStudio;
})();
