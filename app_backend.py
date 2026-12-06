"""Unified FastAPI + WebSocket + pywebview backend powering Visual Quiz Assistant v2 (Sakuga Studio)."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import pyautogui

from ai_solver import (
    AISolver,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    cross_check_results,
    is_flashrank_ready,
    pick_best_available_model,
    recommend_models_for_tasks,
    start_ollama_server,
)
from security_utils import (
    decrypt_secret,
    encrypt_secret,
    generate_session_token,
    is_allowed_loopback_host,
    is_allowed_origin,
    mask_secret,
    validate_http_url,
    validate_upload_size,
    verify_token,
)
from deepseek_bridge import (
    DEEPSEEK_WEB_URL,
    DeepSeekWebBridge,
    call_deepseek_api,
    extract_clean_quiz_payload,
    format_question_for_deepseek,
    parse_deepseek_reply,
)
from display_utils import (
    MonitorInfo,
    compute_fullscreen_safe_region,
    enumerate_monitors,
    find_monitor_for_rect,
)
from hotkeys import GlobalHotkeyManager
from lesson_navigator import (
    LessonNavigationTracker,
    _find_youtube_play_button,
    detect_video_progress,
    find_next_page_button,
    find_video_play_point,
    parse_lesson_tabs,
)
from local_rag import LocalKnowledgeBase
from mouse_controller import MouseController, ScrollCalibrator
from ocr_engine import (
    OCREngine,
    Region,
    StabilityTracker,
    _OPTION_LINE_RE,
    capture_region,
    detect_answer_feedback,
    filter_unchecked_checkbox_targets,
    find_anchor_y_in_items,
    find_continue_button,
    find_feedback_anchor,
    find_red_button,
    has_active_quiz_ui,
    is_dangerous_click_target,
    is_potential_quiz,
    is_question_header,
    normalize_whitespace,
    split_ocr_into_question_blocks,
    text_similarity,
)
from overlay_glow import GLOW_PALETTES, ScreenEdgeGlowOverlay
from template_matcher import TemplateLibrary
from uia_scanner import compute_frame_delta, fast_click_point, scan_region_uia
from workflow_engine import BLOCK_CATALOG, WorkflowRunner, WorkflowStore

_CONF_RANK = {"Thấp": 1, "Trung bình": 2, "Cao": 3}


def _get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _get_web_ui_dir() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "web_ui"
        if cand.exists():
            return cand
    return Path(__file__).resolve().parent / "web_ui"


def _copy_text_clipboard(text: str) -> None:
    if not text:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["clip"], input=text.encode("utf-16-le"), check=False)
            return
    except Exception:
        pass
    try:
        import tkinter as tk

        r = tk.Tk()
        r.withdraw()
        r.clipboard_clear()
        r.clipboard_append(text)
        r.update()
        r.destroy()
    except Exception:
        pass


class _WebSocketHub:
    """Thread-safe broadcaster forwarding controller events to all connected WebSocket clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def register(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._clients.add(ws)

    def unregister(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.discard(ws)

    def broadcast(self, event_type: str, payload: Any) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        msg = json.dumps({"type": event_type, "payload": payload}, ensure_ascii=False)

        async def _send_all() -> None:
            with self._lock:
                targets = list(self._clients)
            dead: list[WebSocket] = []
            for ws in targets:
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            if dead:
                with self._lock:
                    for ws in dead:
                        self._clients.discard(ws)

        try:
            asyncio.run_coroutine_threadsafe(_send_all(), loop)
        except Exception:
            pass


class AppController:
    """Core orchestrator connecting OCR/UIA, AI Router, DeepSeek, Templates, Lego Workflows & UI."""

    def __init__(
        self,
        self_test: bool = False,
        app_root: Path | None = None,
        defer_glow_start: bool = False,
    ) -> None:
        self.self_test = bool(self_test)
        self.app_root = Path(app_root) if app_root else _get_app_root()
        self.config_path = self.app_root / "config_v2.json"
        self.history_path = self.app_root / "history.json"
        self.profiles_path = self.app_root / "profiles.json"
        self.session_token = generate_session_token()
        self._hud_window: Any = None
        self._hud_window_factory: Any = None

        # Decrypted secrets kept strictly in memory (persisted with Windows DPAPI)
        self._deepseek_api_key: str = ""
        self._custom_api_key: str = ""

        # Core engines (reuse tested v1 engines + v2 modules)
        self.ocr_engine = OCREngine()
        self.ai_solver = AISolver()
        self.mouse_controller = MouseController()
        self.scroll_calibrator = ScrollCalibrator()
        self.stability_tracker = StabilityTracker(stability_threshold=0.86, dedup_threshold=0.91)
        self.lesson_nav = LessonNavigationTracker(confirm_frames=2, cooldown_seconds=2.0)
        self.local_kb = LocalKnowledgeBase(index_path=self.app_root / "knowledge_base" / "index.json")
        self.template_lib = TemplateLibrary(templates_dir=self.app_root / "templates")
        self.workflow_store = WorkflowStore(store_path=self.app_root / "workflows" / "workflows.json")
        self.workflow_runner = WorkflowRunner()
        self.deepseek_bridge = DeepSeekWebBridge()
        self.ws_hub = _WebSocketHub()

        self.monitors: list[MonitorInfo] = enumerate_monitors()
        self.active_monitor: MonitorInfo | None = self.monitors[0] if self.monitors else None
        self.region: Region | None = None

        self.settings: dict[str, Any] = {
            "scan_engine": "visual_ocr",       # "direct_uia" | "visual_ocr"
            "action_mode": "auto_click",       # "auto_click" | "show_picker" | "copy_only"
            "solver_provider": "local_router", # "local_router" | "custom_openai" | "deepseek_web" | "deepseek_api" | "quick_docs" | "quick_web"
            "scan_mode": "Tự động (1 hoặc Nhiều câu)",
            "interval": 1.0,
            "min_confidence": "Trung bình+",
            "use_vision": True,
            "use_rag": True,
            "use_local_rag": True,
            "prefer_local_kb": True,
            "searxng_url": "",
            "ollama_url": DEFAULT_OLLAMA_URL,
            "model": DEFAULT_MODEL,
            "fast_text_model": "",
            "vision_model": "",
            "reasoning_model": "",
            "auto_escalation": True,
            "deepseek_api_key": "",
            "deepseek_api_url": "https://api.deepseek.com",
            "deepseek_api_model": "deepseek-chat",
            "custom_api_key": "",
            "custom_api_url": "",
            "custom_api_model": "",
            "custom_api_use_vision": False,
            "ensemble_crosscheck": False,
            "privacy_redact_pii": True,
            "answer_cache_enabled": True,
            "auto_submit_continue": True,
            "auto_scroll": True,
            "auto_next_lesson": False,
            "signal_filter": True,
            "skip_answered": True,
            "low_ram": True,
            "unload_on_exit": True,
            "vfx_enabled": True,
            "screen_glow_enabled": True,
            "screen_glow_active_only": True,
            "screen_glow_style": "aurora",
            "lens_prompt": "",
            "theme": "paper",
            "lang": "vi",
            "active_workflow_id": "preset_mcq_standard",
            "use_workflow_in_monitor": False,
            "monitor_index": 1,
        }
        self.history: list[dict[str, Any]] = []
        self.profiles: list[dict[str, Any]] = []
        self._load_settings()
        self._load_history()
        self._load_profiles()
        self._apply_settings_to_engines()

        # Runtime state
        self.stop_event = threading.Event()
        self.wf_stop_event = threading.Event()
        self.solve_lock = threading.Lock()
        self.is_monitoring = False
        self.is_workflow_running = False
        self.worker_thread: threading.Thread | None = None
        self.wf_thread: threading.Thread | None = None
        self._prev_delta_image: Image.Image | None = None
        self._pre_scroll_text: str = ""
        self._last_scroll_anchor: tuple[str, int, int] | None = None
        self._last_continue_click_ts: float = 0.0

        self.ollama_state: dict[str, Any] = {
            "ok": False,
            "badge": "Đang kiểm tra Ollama...",
            "models": [],
            "recommended": {"fast_text": "", "vision": "", "reasoning": ""},
        }
        self.status_banner: dict[str, str] = {
            "text": "Sẵn sàng — Chọn vùng hoặc Toàn màn hình (F8)",
            "level": "ready",
        }
        self.pending_picker: dict[str, Any] | None = None
        self.last_answer: dict[str, Any] | None = None
        self.last_lookup: dict[str, Any] | None = None
        self.logs: list[dict[str, str]] = []
        self._glow_flash_until: float = 0.0
        self._glow_flash_timer: threading.Timer | None = None
        self.screen_glow = ScreenEdgeGlowOverlay(headless=self.self_test)

        self.hotkey_manager = GlobalHotkeyManager(
            on_toggle=self.toggle_monitoring,
            on_scan_once=self.scan_once_async,
            on_emergency_stop=self.emergency_stop,
        )

        # Default to safe full-screen on primary monitor right away
        self.select_fullscreen_region(silent=True)
        if not defer_glow_start:
            self._sync_screen_glow()
        self.log(
            f"Khởi động Sakuga Studio ({self.ocr_engine.get_status_summary()} • "
            f"FlashRank={'OK' if is_flashrank_ready() else 'Fallback'}).",
            "accent",
        )
        if not self.self_test:
            hk_ok, hk_msg = self.hotkey_manager.start()
            self.log(hk_msg, "success" if hk_ok else "warn")

    def _load_settings(self) -> None:
        if self.self_test or not self.config_path.exists():
            return
        try:
            saved = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if k == "deepseek_api_key":
                        self._deepseek_api_key = decrypt_secret(str(v or ""))
                    elif k == "custom_api_key":
                        self._custom_api_key = decrypt_secret(str(v or ""))
                    elif k in self.settings:
                        self.settings[k] = v
        except Exception:
            pass

    def _save_settings(self) -> None:
        if self.self_test:
            return
        try:
            to_save = dict(self.settings)
            to_save["deepseek_api_key"] = encrypt_secret(self._deepseek_api_key)
            to_save["custom_api_key"] = encrypt_secret(self._custom_api_key)
            self.config_path.write_text(
                json.dumps(to_save, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_history(self) -> None:
        if self.self_test or not self.history_path.exists():
            return
        try:
            raw = json.loads(self.history_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self.history = [e for e in raw if isinstance(e, dict)][-500:]
        except Exception:
            self.history = []

    def _save_history(self) -> None:
        if self.self_test:
            return
        try:
            self.history_path.write_text(
                json.dumps(self.history[-500:], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_profiles(self) -> None:
        if self.self_test or not self.profiles_path.exists():
            return
        try:
            raw = json.loads(self.profiles_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self.profiles = [p for p in raw if isinstance(p, dict) and p.get("id")]
        except Exception:
            self.profiles = []

    def _save_profiles(self) -> None:
        if self.self_test:
            return
        try:
            self.profiles_path.write_text(
                json.dumps(self.profiles, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _public_settings(self) -> dict[str, Any]:
        safe = dict(self.settings)
        safe["deepseek_api_key"] = ""
        safe["custom_api_key"] = ""
        return safe

    def _secrets_meta(self) -> dict[str, Any]:
        return {
            "has_deepseek_key": bool(self._deepseek_api_key),
            "deepseek_key_masked": mask_secret(self._deepseek_api_key),
            "has_custom_key": bool(self._custom_api_key),
            "custom_key_masked": mask_secret(self._custom_api_key),
        }

    def _apply_settings_to_engines(self) -> None:
        self.ai_solver.configure(
            str(self.settings.get("ollama_url") or DEFAULT_OLLAMA_URL),
            str(self.settings.get("model") or DEFAULT_MODEL),
        )
        self.ai_solver.configure_router(
            fast_text_model=str(self.settings.get("fast_text_model") or ""),
            vision_model=str(self.settings.get("vision_model") or ""),
            reasoning_model=str(self.settings.get("reasoning_model") or ""),
            enable_auto_escalation=bool(self.settings.get("auto_escalation", True)),
        )
        self.ai_solver.answer_cache_enabled = bool(self.settings.get("answer_cache_enabled", True))

    def log(self, message: str, level: str = "info") -> None:
        entry = {"ts": datetime.now().strftime("%H:%M:%S"), "message": str(message), "level": level}
        self.logs.append(entry)
        if len(self.logs) > 250:
            self.logs = self.logs[-250:]
        self.ws_hub.broadcast("log", entry)

    def set_status(self, text: str, level: str = "info") -> None:
        self.status_banner = {"text": str(text), "level": level}
        self.ws_hub.broadcast("status", self.status_banner)

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        p = dict(patch or {})
        if p.pop("clear_deepseek_api_key", False):
            self._deepseek_api_key = ""
        if p.pop("clear_custom_api_key", False):
            self._custom_api_key = ""

        url_fields = {"ollama_url", "searxng_url", "deepseek_api_url", "custom_api_url"}
        for k, v in p.items():
            if k == "deepseek_api_key":
                val = str(v or "").strip()
                if val and "••••" not in val:
                    self._deepseek_api_key = val
            elif k == "custom_api_key":
                val = str(v or "").strip()
                if val and "••••" not in val:
                    self._custom_api_key = val
            elif k in url_fields:
                allow_empty = k in ("searxng_url", "custom_api_url")
                self.settings[k] = validate_http_url(str(v or ""), allow_empty=allow_empty)
            elif k in self.settings:
                self.settings[k] = v
        if self.settings.get("screen_glow_style") not in GLOW_PALETTES:
            self.settings["screen_glow_style"] = "aurora"
        self._apply_settings_to_engines()
        self._save_settings()
        self._sync_screen_glow()
        pub = self._public_settings()
        self.ws_hub.broadcast("state_patch", {"settings": pub, "secrets_meta": self._secrets_meta()})
        return pub

    def get_state(self) -> dict[str, Any]:
        kb_sources = self.local_kb.list_sources_detailed()
        return {
            "settings": self._public_settings(),
            "secrets_meta": self._secrets_meta(),
            "monitors": [
                {
                    "index": m.index,
                    "label": m.label(),
                    "left": m.left,
                    "top": m.top,
                    "width": m.width,
                    "height": m.height,
                    "scale_pct": m.scale_pct,
                }
                for m in self.monitors
            ],
            "region": (
                {
                    "left": self.region.left,
                    "top": self.region.top,
                    "width": self.region.width,
                    "height": self.region.height,
                    "summary": self.region.format_summary(),
                }
                if self.region is not None
                else None
            ),
            "is_monitoring": self.is_monitoring,
            "is_workflow_running": self.is_workflow_running,
            "ollama": dict(self.ollama_state),
            "deepseek_open": self.deepseek_bridge.is_open(),
            "kb": {"total_chunks": self.local_kb.total_chunks, "sources": kb_sources},
            "templates": self.template_lib.list_templates(),
            "workflows": self.workflow_store.list_workflows(),
            "profiles": list(self.profiles),
            "history": list(self.history[-100:]),
            "block_catalog": BLOCK_CATALOG,
            "picker": self.pending_picker,
            "last_answer": self.last_answer,
            "last_lookup": self.last_lookup,
            "status": dict(self.status_banner),
            "logs": list(self.logs[-80:]),
        }

    def _sync_screen_glow(
        self,
        state_override: str | None = None,
        flash_seconds: float = 0.0,
    ) -> None:
        """Keep native blurred screen-edge aura synchronized with settings & activity."""
        glow = getattr(self, "screen_glow", None)
        if glow is None:
            return
        now = time.monotonic()
        if state_override is None and now < getattr(self, "_glow_flash_until", 0.0):
            return

        enabled = bool(self.settings.get("screen_glow_enabled", True))
        active_only = bool(self.settings.get("screen_glow_active_only", True))
        style = str(self.settings.get("screen_glow_style") or "aurora")
        if style not in GLOW_PALETTES:
            style = "aurora"

        is_busy = bool(
            getattr(self, "is_monitoring", False)
            or getattr(self, "is_workflow_running", False)
            or state_override in ("monitoring", "thinking", "clicked", "error")
        )
        if not enabled or (active_only and not is_busy):
            self._glow_flash_until = 0.0
            glow.hide()
            return

        state = state_override or (
            "monitoring"
            if (getattr(self, "is_monitoring", False) or getattr(self, "is_workflow_running", False))
            else "idle"
        )
        if flash_seconds > 0.0:
            self._glow_flash_until = now + float(flash_seconds)
            old_t = getattr(self, "_glow_flash_timer", None)
            if old_t is not None:
                try:
                    old_t.cancel()
                except Exception:
                    pass
            timer = threading.Timer(float(flash_seconds) + 0.05, self._sync_screen_glow)
            timer.daemon = True
            self._glow_flash_timer = timer
            timer.start()

        glow.show(monitor=self.active_monitor, style=style, state=state)

    # --- Region & Monitor helpers ---
    def refresh_monitors(self) -> list[dict[str, Any]]:
        self.monitors = enumerate_monitors()
        return self.get_state()["monitors"]

    def select_fullscreen_region(self, monitor_index: int | None = None, silent: bool = False) -> dict[str, Any]:
        self.monitors = enumerate_monitors()
        idx = int(monitor_index or self.settings.get("monitor_index") or 1)
        mon = next((m for m in self.monitors if m.index == idx), self.monitors[0] if self.monitors else None)
        if mon is None:
            raise RuntimeError("Không tìm thấy màn hình nào.")
        self.settings["monitor_index"] = mon.index
        self.active_monitor = mon
        sx, sy, sw, sh = compute_fullscreen_safe_region(mon)
        self.region = Region(left=sx, top=sy, width=sw, height=sh)
        self.stability_tracker.reset()
        self.scroll_calibrator.reset()
        self._last_scroll_anchor = None
        if not silent:
            self.log(
                f"Đã đặt vùng Toàn màn hình an toàn: {mon.label()} -> ({sx}, {sy}, {sw}×{sh}).",
                "success",
            )
            self.set_status(f"Sẵn sàng ({mon.label()}) — nhấn F8 để bắt đầu", "ready")
            self.ws_hub.broadcast("state_patch", {"region": self.get_state()["region"]})
            self._sync_screen_glow()
        return self.get_state()["region"]

    def _run_region_snip_subprocess(self) -> Region | None:
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--snip-region"]
        else:
            main_py = Path(__file__).resolve().parent / "main.py"
            cmd = [sys.executable, str(main_py), "--snip-region"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if proc.returncode != 0:
            return None
        for line in reversed((proc.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                data = json.loads(line)
                return Region(
                    left=int(data["left"]),
                    top=int(data["top"]),
                    width=int(data["width"]),
                    height=int(data["height"]),
                )
        return None

    def select_custom_region_interactive(self) -> dict[str, Any] | None:
        reg = self._run_region_snip_subprocess()
        if reg is None:
            self.log("Đã hủy kéo chọn vùng.", "muted")
            return None
        self.region = reg
        self.active_monitor = find_monitor_for_rect(
            reg.left, reg.top, reg.width, reg.height, self.monitors
        )
        self.stability_tracker.reset()
        self.scroll_calibrator.reset()
        self._last_scroll_anchor = None
        self.log(f"Đã chọn vùng quét tùy chỉnh: {reg.format_summary()}", "success")
        self.set_status(f"Đã chọn vùng {reg.format_summary()} — nhấn F8", "ready")
        res = self.get_state()["region"]
        self.ws_hub.broadcast("state_patch", {"region": res})
        self._sync_screen_glow()
        return res

    def capture_custom_template_interactive(self, name: str, threshold: float = 0.78) -> dict[str, Any] | None:
        reg = self._run_region_snip_subprocess()
        if reg is None:
            return None
        tpl = self.template_lib.capture_from_region(name=name, region=reg, threshold=threshold)
        self.log(f"Đã lưu nút mẫu '{tpl['name']}' ({tpl['width']}×{tpl['height']}px).", "success")
        self.ws_hub.broadcast("state_patch", {"templates": self.template_lib.list_templates()})
        return tpl

    def upload_template_base64(
        self,
        filename: str,
        content_b64: str,
        name: str = "",
        threshold: float = 0.78,
    ) -> dict[str, Any]:
        """Decode an uploaded/pasted button image and save it to TemplateLibrary."""
        if "," in content_b64:
            content_b64 = content_b64.split(",", 1)[1]
        raw = base64.b64decode(content_b64)
        validate_upload_size(raw, max_bytes=10 * 1024 * 1024)
        clean_name = normalize_whitespace(name) or Path(filename or "button.png").stem
        tpl = self.template_lib.save_template_from_bytes(name=clean_name, raw_bytes=raw, threshold=threshold)
        self.log(f"Đã tải ảnh nút '{tpl['name']}' ({tpl['width']}×{tpl['height']}px).", "success")
        self.ws_hub.broadcast("state_patch", {"templates": self.template_lib.list_templates()})
        return tpl

    def test_template_on_screen(self, template_id: str) -> dict[str, Any]:
        reg = self._ensure_region()
        img = capture_region(reg)
        hit = self.template_lib.match_template(template_id, img, reg)
        if hit is None:
            self.log(f"Kiểm thử mẫu '{template_id}': Không tìm thấy trên màn hình hiện tại.", "warn")
            return {"found": False}
        self.log(
            f"Kiểm thử mẫu '{hit['name']}': Khớp {hit['score']:.0%} tại ({hit['center_x']}, {hit['center_y']}).",
            "success",
        )
        return {"found": True, **hit}

    def click_template_on_screen(self, template_id: str, click_type: str = "left") -> dict[str, Any]:
        """Find an uploaded/captured button image on screen and click it immediately."""
        reg = self._ensure_region()
        self._sync_screen_glow("thinking")
        try:
            img = capture_region(reg)
            hit = self.template_lib.match_template(template_id, img, reg)
            if hit is None:
                self.log(f"Tìm & Click '{template_id}': Không thấy nút trên màn hình.", "warn")
                return {"found": False, "clicked": False}
            btn = "right" if click_type == "right" else "left"
            cnt = 2 if click_type == "double" else 1
            kx, ky = self.click_target(int(hit["center_x"]), int(hit["center_y"]), bbox=hit.get("bbox"), button=btn, click_count=cnt)
            self._sync_screen_glow("clicked", flash_seconds=1.1)
            self.log(f"Đã nhấn '{hit['name']}' ({hit['score']:.0%}) tại ({kx}, {ky}).", "success")
            return {"found": True, "clicked": True, "x": kx, "y": ky, **hit}
        finally:
            self._sync_screen_glow()

    def _ensure_region(self) -> Region:
        if self.region is None:
            self.select_fullscreen_region(silent=True)
        assert self.region is not None
        return self.region

    # --- 2 Scan Engines (Direct PC/UIA vs Visual OCR) + Smart Click ---
    def scan_screen(
        self,
        region: Region | None = None,
        engine_override: str = "inherit",
        pre_captured_image: Image.Image | None = None,
    ) -> tuple[Image.Image, list[dict[str, Any]], str, str]:
        reg = region or self._ensure_region()
        image = pre_captured_image if pre_captured_image is not None else capture_region(reg)
        eng = str(engine_override or "inherit")
        if eng == "inherit":
            eng = str(self.settings.get("scan_engine") or "visual_ocr")

        if eng == "direct_uia":
            uia_items, uia_txt = scan_region_uia(reg)
            if len(uia_items) >= 2:
                return image, uia_items, uia_txt, "Option 1: PC/UIA"
            ocr_items, ocr_txt = self.ocr_engine.scan_image(
                image, region_left=reg.left, region_top=reg.top
            )
            return image, ocr_items, ocr_txt, "Option 1 -> OCR"

        ocr_items, ocr_txt = self.ocr_engine.scan_image(
            image, region_left=reg.left, region_top=reg.top
        )
        return image, ocr_items, ocr_txt, "Option 2: Ảnh OCR"

    def click_target(
        self,
        center_x: int,
        center_y: int,
        bbox: Any = None,
        button: str = "left",
        click_count: int = 1,
    ) -> tuple[int, int]:
        is_direct = str(self.settings.get("scan_engine") or "visual_ocr") == "direct_uia"
        if button == "left" and int(click_count) == 1:
            return fast_click_point(
                center_x=int(center_x),
                center_y=int(center_y),
                mouse_controller=self.mouse_controller,
                bbox=bbox,
                instant=is_direct,
            )
        return self.mouse_controller.move_and_click(
            int(center_x),
            int(center_y),
            bbox=bbox,
            button=button,
            click_count=int(click_count),
        )

    def drag_target(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration: float = 0.35,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return self.mouse_controller.drag_and_drop(
            int(start_x),
            int(start_y),
            int(end_x),
            int(end_y),
            duration=duration,
        )

    # --- Choice Picker ("Có option hiện ra rồi chọn") ---
    def build_picker_payload(
        self,
        ocr_items: list[dict[str, Any]],
        result: dict[str, Any],
        source_label: str = "AI",
    ) -> dict[str, Any]:
        rec_indices = set(result.get("matched_ocr_indices") or [])
        for it in result.get("_target_items") or []:
            if it.get("index") is not None:
                rec_indices.add(int(it["index"]))
        if result.get("matched_ocr_index") is not None:
            rec_indices.add(int(result["matched_ocr_index"]))

        extracted = extract_clean_quiz_payload(ocr_items or [], region=self.region)
        pool = extracted["options"] or extracted["clean_items"] or list(ocr_items or [])

        choices: list[dict[str, Any]] = []
        seen_idx: set[int] = set()
        for it in pool:
            txt = normalize_whitespace(str(it.get("text", "")))
            if not txt or is_dangerous_click_target(txt) or is_question_header(txt) or txt.endswith("?"):
                continue
            m = _OPTION_LINE_RE.match(txt)
            idx = it.get("index")
            if not m and idx not in rec_indices and len(txt) < 6:
                continue
            if idx is not None and int(idx) in seen_idx:
                continue
            if idx is not None:
                seen_idx.add(int(idx))
            choices.append(
                {
                    "choice_idx": len(choices),
                    "ocr_index": idx,
                    "letter": m.group(1).upper() if m else "",
                    "text": txt,
                    "center_x": int(it.get("center_x", 0)),
                    "center_y": int(it.get("center_y", 0)),
                    "bbox": it.get("bbox"),
                    "recommended": (idx in rec_indices) if idx is not None else False,
                }
            )

        payload = {
            "id": f"pick_{int(time.time() * 1000)}",
            "source": source_label,
            "question": result.get("question") or extracted.get("question") or "",
            "answer_letter": result.get("answer_letter") or "",
            "answer_text": result.get("answer_text") or "",
            "confidence": result.get("confidence") or "Trung bình",
            "reason": result.get("reason") or "",
            "choices": choices,
        }
        self.pending_picker = payload
        self.ws_hub.broadcast("picker_open", payload)
        return payload

    def execute_picker_choice(self, choice_idx: int, also_submit: bool = False) -> dict[str, Any]:
        picker = self.pending_picker
        if not picker:
            raise ValueError("Không có bảng chọn đáp án nào đang mở.")
        choices = picker.get("choices") or []
        chosen = next((c for c in choices if int(c["choice_idx"]) == int(choice_idx)), None)
        if chosen is None:
            raise ValueError(f"Không tìm thấy lựa chọn #{choice_idx}.")
        kx, ky = self.click_target(chosen["center_x"], chosen["center_y"], bbox=chosen.get("bbox"))
        self.log(f"[Bảng chọn] Đã nhấn [{chosen['text']}] tại ({kx}, {ky}).", "success")
        self.pending_picker = None
        self.ws_hub.broadcast("picker_closed", {"chosen": chosen})

        if also_submit:
            reg = self._ensure_region()
            self._handle_red_submit_and_continue(reg, one_shot=True, label_prefix="[Bảng chọn] ")

        return {"clicked": [kx, ky], "choice": chosen}

    def dismiss_picker(self) -> None:
        self.pending_picker = None
        self.ws_hub.broadcast("picker_closed", {"dismissed": True})

    # --- Quick Lookup & DeepSeek One-Click Actions ---
    def _solve_via_deepseek(
        self,
        ocr_items: list[dict[str, Any]],
        extra_context: str = "",
        prefer_web: bool = True,
        region: Region | None = None,
    ) -> dict[str, Any]:
        reg = region or self.region
        redact = bool(self.settings.get("privacy_redact_pii", True))
        prompt = format_question_for_deepseek(
            ocr_items,
            extra_context=extra_context,
            region=reg,
            redact_pii_enabled=redact,
        )
        ds_key = (self._deepseek_api_key or "").strip()
        if prefer_web or not ds_key:
            ok, raw = self.deepseek_bridge.send_and_wait_reply(prompt, timeout_sec=45.0, stop_event=self.stop_event)
            if ok:
                res = parse_deepseek_reply(raw, ocr_items, region=reg)
                res["_rag_summary"] = "DeepSeek Web"
                return res
            if ds_key:
                self.log(f"DeepSeek Web chưa sẵn sàng ({raw}) -> thử DeepSeek API...", "warn")
                raw_api = call_deepseek_api(
                    prompt,
                    api_key=ds_key,
                    base_url=str(self.settings.get("deepseek_api_url") or "https://api.deepseek.com"),
                    model=str(self.settings.get("deepseek_api_model") or "deepseek-chat"),
                )
                res = parse_deepseek_reply(raw_api, ocr_items, region=reg)
                res["_rag_summary"] = "DeepSeek API"
                return res
            raise RuntimeError(raw)

        raw_api = call_deepseek_api(
            prompt,
            api_key=ds_key,
            base_url=str(self.settings.get("deepseek_api_url") or "https://api.deepseek.com"),
            model=str(self.settings.get("deepseek_api_model") or "deepseek-chat"),
        )
        res = parse_deepseek_reply(raw_api, ocr_items, region=reg)
        res["_rag_summary"] = "DeepSeek API"
        return res

    def _solve_via_custom_openai(
        self,
        ocr_items: list[dict[str, Any]],
        image: Image.Image | None = None,
        extra_context: str = "",
        lens_mode: bool = False,
        custom_instruction: str = "",
    ) -> dict[str, Any]:
        base_url = str(self.settings.get("custom_api_url") or "").strip()
        if not base_url:
            raise ValueError("Chưa cấu hình URL cho Custom OpenAI-Compatible API.")
        return self.ai_solver.solve_with_openai_compatible(
            ocr_items=ocr_items,
            image=image,
            base_url=base_url,
            api_key=self._custom_api_key,
            model=str(self.settings.get("custom_api_model") or "gpt-4o-mini"),
            use_vision=bool(self.settings.get("custom_api_use_vision", False)),
            extra_context=extra_context,
            redact_pii_enabled=bool(self.settings.get("privacy_redact_pii", True)),
            use_cache=bool(self.settings.get("answer_cache_enabled", True)),
            lens_mode=lens_mode,
            custom_instruction=custom_instruction,
        )

    def _run_lens_solve(
        self,
        img: Any,
        items: list[dict[str, Any]],
        region: Region,
        custom_instruction: str | None = None,
        provider_override: str | None = None,
    ) -> dict[str, Any]:
        """Free-form Google Lens solve: reads screen text/image with no rigid quiz filter & no auto-click."""
        instr = custom_instruction if custom_instruction is not None else str(self.settings.get("lens_prompt") or "")
        provider = provider_override or str(self.settings.get("solver_provider") or "local_router")
        if provider == "inherit":
            provider = str(self.settings.get("solver_provider") or "local_router")
        redact = bool(self.settings.get("privacy_redact_pii", True))

        if provider == "quick_docs":
            lk = self.ai_solver.quick_lookup_docs(items, local_kb=self.local_kb, top_k=4)
            self.last_lookup = lk
            self.ws_hub.broadcast("lookup", lk)
            res = dict(lk.get("result") or {})
            if not res.get("answer_text"):
                ex = lk.get("excerpts") or []
                res = {
                    "question": lk.get("query") or "Tra tài liệu (Google Lens)",
                    "answer_letter": "",
                    "answer_text": ex[0]["snippet"] if ex else "Không tìm thấy đoạn khớp trong tài liệu.",
                    "confidence": "Cao" if ex else "Thấp",
                    "reason": f"Khớp từ tài liệu ({len(ex)} đoạn).",
                }
            res["is_quiz"] = True
            res["question_type"] = "lens"
            res["_rag_summary"] = "Google Lens • Tài liệu"
        elif provider == "quick_web":
            lk = self.ai_solver.quick_lookup_search(
                items, searxng_url=str(self.settings.get("searxng_url") or ""), max_results=4, synthesize=True
            )
            self.last_lookup = lk
            self.ws_hub.broadcast("lookup", lk)
            res = dict(lk.get("result") or {})
            if not res.get("answer_text"):
                ex = lk.get("excerpts") or []
                res = {
                    "question": lk.get("query") or "Tra Web (Google Lens)",
                    "answer_letter": "",
                    "answer_text": ex[0]["snippet"] if ex else "Không tìm thấy kết quả web phù hợp.",
                    "confidence": "Trung bình" if ex else "Thấp",
                    "reason": f"Search Web ({len(ex)} kết quả).",
                }
            res["is_quiz"] = True
            res["question_type"] = "lens"
            res["_rag_summary"] = "Google Lens • Web Search"
        elif provider in ("deepseek_web", "deepseek_api"):
            from security_utils import redact_pii as _redact_pii
            from ai_solver import extract_query_from_ocr, parse_json_response

            raw_lines = "\n".join(
                normalize_whitespace(str(it.get("text", "")))
                for it in (items or [])
                if normalize_whitespace(str(it.get("text", "")))
            )
            if redact and raw_lines:
                raw_lines = _redact_pii(raw_lines)
            eff_instr = normalize_whitespace(instr) or "Đọc nội dung/câu hỏi dưới đây và trả ra đáp án chính xác, ngắn gọn nhất."
            ds_prompt = f"{eff_instr}\n\nNỘI DUNG MÀN HÌNH:\n{raw_lines or '(Trống)'}"
            ds_key = (self._deepseek_api_key or "").strip()
            if provider == "deepseek_web" or not ds_key:
                ok_ds, raw_ds = self.deepseek_bridge.send_and_wait_reply(ds_prompt, timeout_sec=45.0, stop_event=self.stop_event)
                if not ok_ds and ds_key:
                    raw_ds = call_deepseek_api(
                        ds_prompt,
                        api_key=ds_key,
                        base_url=str(self.settings.get("deepseek_api_url") or "https://api.deepseek.com"),
                        model=str(self.settings.get("deepseek_api_model") or "deepseek-chat"),
                    )
                elif not ok_ds:
                    raise RuntimeError(raw_ds)
            else:
                raw_ds = call_deepseek_api(
                    ds_prompt,
                    api_key=ds_key,
                    base_url=str(self.settings.get("deepseek_api_url") or "https://api.deepseek.com"),
                    model=str(self.settings.get("deepseek_api_model") or "deepseek-chat"),
                )
            parsed = parse_deepseek_reply(raw_ds, items or [], region=region)
            if not str(parsed.get("answer_text") or "").strip():
                jres = parse_json_response(raw_ds)
                parsed["answer_text"] = str(jres.get("answer_text") or "").strip() or normalize_whitespace(raw_ds)
            res = parsed
            res["is_quiz"] = True
            res["question_type"] = "lens"
            if not res.get("question"):
                res["question"] = extract_query_from_ocr(items or [], max_words=24) or "Nội dung trên màn hình"
            res["_rag_summary"] = "Google Lens • DeepSeek"
        elif provider == "custom_openai":
            res = self._solve_via_custom_openai(
                items, image=img, lens_mode=True, custom_instruction=instr
            )
        else:
            res = self.ai_solver.solve_lens_screen(
                ocr_items=items,
                image=img,
                custom_instruction=instr,
                use_vision=bool(self.settings.get("use_vision", True)),
                use_rag=bool(self.settings.get("use_rag", True)),
                local_kb=self.local_kb,
                use_local_rag=bool(self.settings.get("use_local_rag", True)),
                prefer_local_kb=bool(self.settings.get("prefer_local_kb", True)),
                searxng_url=str(self.settings.get("searxng_url") or ""),
                log_fn=lambda m: self.log(m, "muted"),
                redact_pii_enabled=redact,
                use_cache=bool(self.settings.get("answer_cache_enabled", True)),
            )

        self._publish_answer(res)
        preview = f"{res.get('answer_letter') + '. ' if res.get('answer_letter') else ''}{str(res.get('answer_text') or '')[:60]}"
        self.log(f"[Google Lens] {preview}", "success")
        self.set_status("✦ Google Lens: Đã trả đáp án", "ready")
        return res

    def _maybe_ensemble_crosscheck(
        self,
        primary: dict[str, Any],
        ocr_items: list[dict[str, Any]],
        image: Image.Image | None,
        region: Region,
    ) -> dict[str, Any]:
        if not bool(self.settings.get("ensemble_crosscheck", False)):
            return primary
        if not primary.get("is_quiz") or str(primary.get("confidence") or "") == "Cao":
            return primary
        secondary: dict[str, Any] | None = None
        try:
            if str(self.settings.get("custom_api_url") or "").strip():
                secondary = self._solve_via_custom_openai(ocr_items, image=image)
            elif (self._deepseek_api_key or "").strip():
                secondary = self._solve_via_deepseek(ocr_items, prefer_web=False, region=region)
            elif self.deepseek_bridge.is_open():
                secondary = self._solve_via_deepseek(ocr_items, prefer_web=True, region=region)
        except Exception as exc:
            self.log(f"[Kiểm chứng chéo] Bỏ qua nguồn 2 ({exc}).", "muted")
            return primary
        if secondary:
            return cross_check_results(primary, secondary, ocr_items)
        return primary

    def run_quick_docs(self, open_picker: bool = False) -> dict[str, Any]:
        reg = self._ensure_region()
        self._sync_screen_glow("thinking")
        try:
            _img, items, _txt, src = self.scan_screen(reg)
            res = self.ai_solver.quick_lookup_docs(items, local_kb=self.local_kb, top_k=4)
            self.last_lookup = res
            self.ws_hub.broadcast("lookup", res)
            self.log(
                f"[Tra nhanh Tài liệu • {src}] {len(res['excerpts'])} đoạn ({res['elapsed_ms']}ms).",
                "success" if res["excerpts"] else "warn",
            )
            action_mode = str(self.settings.get("action_mode") or "auto_click")
            if open_picker and (res.get("result") or res.get("options")):
                self.build_picker_payload(items, res.get("result") or {}, source_label="Tra nhanh Tài liệu")
            elif not open_picker:
                solved = res.get("result")
                if solved is None and res.get("excerpts") and action_mode == "auto_click" and items:
                    try:
                        solved = self.ai_solver.solve_quiz(
                            ocr_items=items,
                            image=_img,
                            use_vision=bool(self.settings.get("use_vision", True)),
                            use_rag=False,
                            local_kb=self.local_kb,
                            use_local_rag=True,
                            prefer_local_kb=True,
                            tier="fast_text",
                        )
                        res["result"] = solved
                    except Exception:
                        solved = None
                if solved:
                    self._apply_solved_result(solved, reg, one_shot=True, label_prefix="[Tài liệu] ", image=_img, ocr_items=items)
            return res
        finally:
            self._sync_screen_glow()

    def run_quick_web(self, synthesize: bool = True, open_picker: bool = False) -> dict[str, Any]:
        reg = self._ensure_region()
        self._sync_screen_glow("thinking")
        try:
            _img, items, _txt, src = self.scan_screen(reg)
            res = self.ai_solver.quick_lookup_search(
                items,
                searxng_url=str(self.settings.get("searxng_url") or ""),
                max_results=4,
                synthesize=synthesize,
            )
            self.last_lookup = res
            self.ws_hub.broadcast("lookup", res)
            self.log(
                f"[Tra nhanh Search • {src}] {len(res['excerpts'])} kết quả ({res['elapsed_ms']}ms).",
                "success" if res["excerpts"] else "warn",
            )
            action_mode = str(self.settings.get("action_mode") or "auto_click")
            if open_picker and (res.get("result") or res.get("options")):
                self.build_picker_payload(items, res.get("result") or {}, source_label="Search Web")
            elif not open_picker and res.get("result"):
                self._apply_solved_result(res["result"], reg, one_shot=True, label_prefix="[Search] ", image=_img, ocr_items=items)
            return res
        finally:
            self._sync_screen_glow()

    def auto_click_current_answer(self, answer_override: dict[str, Any] | None = None) -> dict[str, Any]:
        """Use current screen scan + deterministic/Local AI matching to click the answer already shown in app."""
        source_ans = answer_override or self.last_answer
        if not source_ans or (
            not source_ans.get("answer_text")
            and not source_ans.get("answer_letter")
            and not source_ans.get("answer_letters")
        ):
            raise ValueError("Chưa có đáp án nào trên app để tự click.")

        reg = self._ensure_region()
        self._sync_screen_glow("thinking")
        try:
            _img, items, _txt, src = self.scan_screen(reg)
            if not items:
                raise RuntimeError("Không đọc được nội dung màn hình hiện tại để đối chiếu đáp án.")

            ans_copy = dict(source_ans)
            ans_copy["is_quiz"] = True
            ans_copy["already_answered"] = False
            ans_copy.pop("_target_items", None)
            ans_copy.pop("_target_item", None)

            targets, method = self.ai_solver.match_existing_answer_on_screen(
                ocr_items=items,
                answer=ans_copy,
                image=_img,
                use_vision=bool(self.settings.get("use_vision", True)),
            )
            ans_copy["_target_items"] = targets
            ans_copy["_target_item"] = targets[0] if targets else None
            if method:
                ans_copy["_match_method"] = method

            acted = self._apply_solved_result(
                ans_copy,
                reg,
                one_shot=True,
                label_prefix=f"[Tự click • {src}] ",
                image=_img,
                ocr_items=items,
                force_click=True,
            )
            if not acted:
                raise RuntimeError(method or "Không tìm thấy lựa chọn khớp với đáp án trên màn hình.")
            return {
                "ok": True,
                "clicked_count": len(targets),
                "match_method": ans_copy.get("_match_method", ""),
            }
        finally:
            self._sync_screen_glow()

    def run_deepseek_once(self, show_picker: bool = False) -> dict[str, Any]:
        reg = self._ensure_region()
        self._sync_screen_glow("thinking")
        try:
            _img, items, _txt, src = self.scan_screen(reg)
            if not items:
                raise RuntimeError("Không đọc được chữ nào trong vùng quét để đẩy lên DeepSeek.")
            prefer_web = str(self.settings.get("solver_provider") or "") != "deepseek_api"
            res = self._solve_via_deepseek(items, prefer_web=prefer_web, region=reg)
            self._publish_answer(res)
            action_mode = str(self.settings.get("action_mode") or "auto_click")
            if show_picker or action_mode == "show_picker":
                self.build_picker_payload(items, res, source_label=res.get("_rag_summary", "DeepSeek"))
            elif action_mode == "copy_only":
                _copy_text_clipboard(str(res.get("answer_text") or ""))
            else:
                # Automatically select matched option(s) on screen + click Gửi/Continue when enabled
                self._apply_solved_result(res, reg, one_shot=True, label_prefix="[DeepSeek] ", image=_img, ocr_items=items)
            self.log(f"[DeepSeek • {src}] Đáp án: {res.get('answer_letter') or res.get('answer_text', '')[:45]} ({res.get('_match_method', '')}).", "success")
            return res
        finally:
            self._sync_screen_glow()

    # --- Ollama Controls ---
    def check_ollama(self, auto_start_if_installed: bool = False) -> dict[str, Any]:
        self._apply_settings_to_engines()
        ok, models, msg = self.ai_solver.check_connection()
        if not ok and auto_start_if_installed:
            from ai_solver import find_ollama_executable

            if find_ollama_executable():
                started_ok, _ = start_ollama_server(
                    base_url=str(self.settings.get("ollama_url") or DEFAULT_OLLAMA_URL),
                    wait_seconds=4.0,
                )
                if started_ok:
                    ok, models, msg = self.ai_solver.check_connection()

        rec = recommend_models_for_tasks(models)
        if ok and models:
            chosen, _ = pick_best_available_model(self.ai_solver.model, models)
            if chosen and chosen != self.ai_solver.model:
                self.ai_solver.model = chosen
                self.settings["model"] = chosen
                self._save_settings()
            badge = f"Ollama OK ({len(models)} model • {chosen})"
        elif ok:
            badge = "Ollama: Chưa có model"
        elif models:
            badge = f"Ollama chưa bật ({len(models)} model)"
        else:
            badge = "Ollama: Mất kết nối"

        self.ollama_state = {"ok": ok, "badge": badge, "models": models, "recommended": rec, "message": msg}
        self.ws_hub.broadcast("state_patch", {"ollama": self.ollama_state, "settings": self._public_settings()})
        self.log(msg, "success" if ok else "warn")
        return dict(self.ollama_state)

    def start_ollama(self) -> dict[str, Any]:
        ok, msg = start_ollama_server(base_url=str(self.settings.get("ollama_url") or DEFAULT_OLLAMA_URL))
        self.log(msg, "success" if ok else "error")
        return self.check_ollama()

    def unload_ollama(self) -> dict[str, Any]:
        ok, msg = self.ai_solver.unload_all_models(timeout=4.0)
        self.log(msg, "success" if ok else "warn")
        return {"ok": ok, "message": msg}

    # --- Result application & Red Submit -> Continue ---
    def _record_history_entry(self, safe_copy: dict[str, Any]) -> None:
        if not safe_copy.get("is_quiz"):
            return
        q = str(safe_copy.get("question") or "").strip()
        ans_ltr = str(safe_copy.get("answer_letter") or "").strip()
        ans_txt = str(safe_copy.get("answer_text") or "").strip()
        if not q and not ans_txt:
            return
        if self.history:
            last = self.history[-1]
            if last.get("question") == q and last.get("answer_text") == ans_txt:
                return
        entry = {
            "id": f"hist_{int(time.time() * 1000)}_{uuid.uuid4().hex[:4]}",
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": q,
            "answer_letter": ans_ltr,
            "answer_text": ans_txt,
            "confidence": str(safe_copy.get("confidence") or ""),
            "reason": str(safe_copy.get("reason") or ""),
            "source": str(safe_copy.get("_rag_summary") or safe_copy.get("_model_used") or "AI"),
        }
        self.history.append(entry)
        if len(self.history) > 500:
            self.history = self.history[-500:]
        self._save_history()
        self.ws_hub.broadcast("history_add", entry)

    def _publish_answer(self, result: dict[str, Any]) -> None:
        safe_copy = {
            k: v
            for k, v in result.items()
            if not k.startswith("_") or k in ("_search_query", "_rag_summary", "_local_excerpts", "_web_excerpts", "_match_method", "_model_used", "_cache_hit")
        }
        self.last_answer = safe_copy
        self._record_history_entry(safe_copy)
        self.ws_hub.broadcast("answer", safe_copy)

    def _passes_confidence_guard(self, conf: str) -> bool:
        min_req = 3 if self.settings.get("min_confidence") == "Chỉ Cao" else 2
        return _CONF_RANK.get(conf, 1) >= min_req

    def _wait_step(self, seconds: float, one_shot: bool) -> bool:
        if one_shot:
            time.sleep(seconds)
            return True
        self.stop_event.wait(seconds)
        return not self.stop_event.is_set()

    def _handle_red_submit_and_continue(
        self,
        region: Region,
        one_shot: bool,
        label_prefix: str = "",
    ) -> tuple[bool, bool, str]:
        submit_btn = None
        submit_method = ""
        pre_submit_text = ""

        for delay in (0.28, 0.35, 0.45):
            if not self._wait_step(delay, one_shot=one_shot):
                return False, False, ""
            pre_img, pre_items, pre_submit_text, _ = self.scan_screen(region)
            submit_btn, submit_method = find_red_button(
                pre_img, region, pre_items, target="submit", ocr_engine=self.ocr_engine
            )
            if submit_btn is not None:
                break

        if submit_btn is None:
            return False, False, ""

        sx, sy = self.click_target(int(submit_btn["center_x"]), int(submit_btn["center_y"]), bbox=submit_btn.get("bbox"))
        self.log(f"{label_prefix}Đã click nút 'Gửi' ({sx}, {sy}) [{submit_method}].", "success")

        # Build narrow ROI band around clicked Gửi button (~80% fewer pixels to OCR)
        roi_top = max(region.top, sy - 110)
        roi_bottom = min(region.top + region.height, sy + 280)
        roi_h = roi_bottom - roi_top
        feedback_roi = (
            Region(left=region.left, top=roi_top, width=region.width, height=roi_h)
            if 120 <= roi_h < int(region.height * 0.78)
            else region
        )

        fb_status = "pending"
        fb_reason = ""
        for attempt in range(9):
            delay = 0.48 if attempt == 0 else 0.58
            if not self._wait_step(delay, one_shot=one_shot):
                return True, False, f"Đã bấm Gửi ({sx}, {sy})"
            poll_reg = region if attempt in (4, 8) else feedback_roi
            fb_img, fb_items, fb_text, _ = self.scan_screen(poll_reg)
            fb_status, fb_reason = detect_answer_feedback(
                fb_items, fb_text, pre_submit_text=pre_submit_text, image=fb_img, region=poll_reg, ocr_engine=self.ocr_engine
            )
            if fb_status == "incorrect":
                self.log(f"{label_prefix}Báo CHƯA ĐÚNG ({fb_reason}) — giữ nguyên.", "warn")
                return True, False, f"Chưa đúng ({fb_reason})"
            if fb_status == "correct":
                fb_anchor = find_feedback_anchor(fb_items, pre_submit_text=pre_submit_text)
                cont_btn, cont_method = find_continue_button(
                    fb_img, poll_reg, fb_items, ocr_engine=self.ocr_engine, feedback_anchor=fb_anchor, submit_pos=(sx, sy)
                )
                if cont_btn is not None:
                    cx, cy = self.click_target(int(cont_btn["center_x"]), int(cont_btn["center_y"]), bbox=cont_btn.get("bbox"))
                    self._last_continue_click_ts = time.monotonic()
                    self.stability_tracker.prev_text = ""
                    self.stability_tracker.last_answered_text = ""
                    self.lesson_nav.ended_streak = 0
                    self.log(f"{label_prefix}ĐÚNG ({fb_reason}) -> Nhấn CONTINUE ({cx}, {cy}) [{cont_method}].", "success")
                    self._wait_step(0.45, one_shot=one_shot)
                    return True, True, f"Đúng -> CONTINUE ({cx}, {cy})"
        return True, False, f"Đã bấm Gửi ({sx}, {sy})"

    def _apply_solved_result(
        self,
        result: dict[str, Any],
        region: Region,
        one_shot: bool = False,
        label_prefix: str = "",
        allow_submit_continue: bool = True,
        image: Any = None,
        ocr_items: list[dict[str, Any]] | None = None,
        force_click: bool = False,
    ) -> bool:
        self._publish_answer(result)
        if not result.get("is_quiz"):
            return False

        action_mode = "auto_click" if force_click else str(self.settings.get("action_mode") or "auto_click")
        q_type = result.get("question_type") or "single_choice"
        conf = result.get("confidence") or "Thấp"

        if action_mode == "lens_answer":
            self.log(f"{label_prefix}[Google Lens] {str(result.get('answer_text') or '')[:60]}", "success")
            return True

        if q_type == "matching" and result.get("action_pairs") and action_mode == "auto_click":
            pool = ocr_items or []
            if not pool:
                _, pool, _, _ = self.scan_screen(region)
            acted_pairs = 0
            for src_txt, dst_txt in result.get("action_pairs") or []:
                src_it = next((it for it in pool if text_similarity(str(src_txt), str(it.get("text", ""))) >= 0.55), None)
                dst_it = next((it for it in pool if text_similarity(str(dst_txt), str(it.get("text", ""))) >= 0.55), None)
                if src_it and dst_it:
                    self.drag_target(int(src_it["center_x"]), int(src_it["center_y"]), int(dst_it["center_x"]), int(dst_it["center_y"]))
                    acted_pairs += 1
                    self._wait_step(0.18, one_shot=one_shot)
            if acted_pairs:
                self._sync_screen_glow("clicked", flash_seconds=1.1)
                self.log(f"{label_prefix}Đã kéo nối {acted_pairs} cặp.", "success")
                if allow_submit_continue and bool(self.settings.get("auto_submit_continue", True)):
                    self._handle_red_submit_and_continue(region, one_shot=one_shot, label_prefix=label_prefix)
                return True

        if q_type == "essay" or action_mode == "copy_only":
            txt = str(result.get("answer_text") or "")
            _copy_text_clipboard(txt)
            self.log(f"{label_prefix}Đã copy đáp án vào Clipboard ({conf}).", "success")
            return True

        if q_type == "fill_blank":
            txt = str(result.get("answer_text") or "").strip()
            _copy_text_clipboard(txt)
            target_items = result.get("_target_items") or []
            if target_items and region.contains_point(int(target_items[0]["center_x"]), int(target_items[0]["center_y"])):
                kx, ky = self.click_target(int(target_items[0]["center_x"]), int(target_items[0]["center_y"]), bbox=target_items[0].get("bbox"))
                self._wait_step(0.12, one_shot=one_shot)
                pyautogui.hotkey("ctrl", "v", _pause=False)
                self._sync_screen_glow("clicked", flash_seconds=1.1)
                self.log(f"{label_prefix}Đã điền '{txt[:28]}' tại ({kx}, {ky}).", "success")
                if allow_submit_continue and bool(self.settings.get("auto_submit_continue", True)):
                    self._handle_red_submit_and_continue(region, one_shot=one_shot, label_prefix=label_prefix)
                return True
            self.log(f"{label_prefix}Đã copy từ điền '{txt[:28]}' vào Clipboard.", "success")
            return True

        if action_mode == "show_picker":
            self.build_picker_payload(ocr_items or [], result, source_label=str(result.get("_rag_summary") or "AI"))
            self.set_status("Đã hiện Bảng chọn đáp án — mời bạn bấm chọn", "accent")
            return False

        if not force_click and bool(self.settings.get("skip_answered", True)) and result.get("already_answered"):
            return False
        if not force_click and not self._passes_confidence_guard(conf):
            self.log(f"{label_prefix}Tin cậy '{conf}' dưới ngưỡng — không tự click.", "warn")
            return False

        target_items = result.get("_target_items") or []
        valid_targets = [
            t for t in target_items if region.contains_point(int(t["center_x"]), int(t["center_y"]))
        ]
        if not valid_targets:
            # Auto-escalate to Local AI / re-scan matcher instead of giving up!
            cur_img = image
            cur_items = ocr_items
            if cur_items is None:
                cur_img, cur_items, _, _ = self.scan_screen(region)
            ai_targets, ai_method = self.ai_solver.match_existing_answer_on_screen(
                ocr_items=cur_items or [],
                answer=result,
                image=cur_img,
                use_vision=bool(self.settings.get("use_vision", True)),
            )
            valid_targets = [
                t for t in ai_targets if region.contains_point(int(t["center_x"]), int(t["center_y"]))
            ]
            if valid_targets:
                result["_target_items"] = valid_targets
                result["_target_item"] = valid_targets[0]
                result["_match_method"] = ai_method
                self._publish_answer(result)
                self.log(f"{label_prefix}Đối chiếu màn hình thành công: {ai_method}", "accent")

        if not valid_targets:
            self.log(f"{label_prefix}Không khớp được dòng đáp án an toàn để click.", "warn")
            return False

        targets_to_click = valid_targets
        if q_type == "multi_choice" and image is not None:
            targets_to_click, _checked = filter_unchecked_checkbox_targets(
                image, region, ocr_items or valid_targets, valid_targets
            )

        acted = False
        for idx_t, t in enumerate(targets_to_click):
            kx, ky = self.click_target(int(t["center_x"]), int(t["center_y"]), bbox=t.get("bbox"))
            self.log(f"{label_prefix}Đã click [{t['text']}] tại ({kx}, {ky}).", "success")
            acted = True
            if idx_t + 1 < len(targets_to_click):
                self._wait_step(random.uniform(0.10, 0.20), one_shot=one_shot)

        if acted:
            self._sync_screen_glow("clicked", flash_seconds=1.1)
        if acted and allow_submit_continue and bool(self.settings.get("auto_submit_continue", True)):
            self._handle_red_submit_and_continue(region, one_shot=one_shot, label_prefix=label_prefix)
        return acted

    # --- Monitoring Loop & Lego Runner ---
    def scan_once_async(self) -> None:
        def _worker() -> None:
            if not self.solve_lock.acquire(blocking=False):
                self.log("Đang có tác vụ quét khác chạy...", "warn")
                return
            try:
                reg = self._ensure_region()
                self._sync_screen_glow("thinking")
                self.set_status("Đang quét 1 lần...", "running")
                if str(self.settings.get("action_mode") or "") == "lens_answer":
                    img, items, _full_txt, _src = self.scan_screen(reg)
                    if not items and img is None:
                        self.log("Google Lens: Không thấy nội dung để đọc.", "warn")
                        return
                    self._run_lens_solve(img, items, reg)
                    return
                provider = str(self.settings.get("solver_provider") or "local_router")
                if provider == "quick_docs":
                    self.run_quick_docs(open_picker=(self.settings.get("action_mode") == "show_picker"))
                    return
                if provider == "quick_web":
                    self.run_quick_web(open_picker=(self.settings.get("action_mode") == "show_picker"))
                    return
                if provider in ("deepseek_web", "deepseek_api"):
                    self.run_deepseek_once(show_picker=(self.settings.get("action_mode") == "show_picker"))
                    return
                if provider == "custom_openai":
                    img, items, _full_txt, _src = self.scan_screen(reg)
                    if not items:
                        return
                    res = self._solve_via_custom_openai(items, image=img)
                    res = self._maybe_ensemble_crosscheck(res, items, img, reg)
                    self._apply_solved_result(res, reg, one_shot=True, image=img, ocr_items=items)
                    return

                img, items, full_txt, src = self.scan_screen(reg)
                if not items:
                    self.log(f"Quét 1 lần ({src}): Không thấy nội dung.", "warn")
                    return
                res = self.ai_solver.solve_quiz(
                    ocr_items=items,
                    image=img,
                    use_vision=bool(self.settings.get("use_vision", True)),
                    use_rag=bool(self.settings.get("use_rag", True)),
                    local_kb=self.local_kb,
                    use_local_rag=bool(self.settings.get("use_local_rag", True)),
                    prefer_local_kb=bool(self.settings.get("prefer_local_kb", True)),
                    searxng_url=str(self.settings.get("searxng_url") or ""),
                    log_fn=lambda m: self.log(m, "muted"),
                )
                res = self._maybe_ensemble_crosscheck(res, items, img, reg)
                self._apply_solved_result(res, reg, one_shot=True, image=img, ocr_items=items)
            except Exception as exc:
                self.log(f"Lỗi quét 1 lần: {exc}", "error")
            finally:
                self.solve_lock.release()
                self._sync_screen_glow()
                if not self.is_monitoring:
                    self.set_status("Sẵn sàng", "ready")

        threading.Thread(target=_worker, daemon=True).start()

    def toggle_monitoring(self) -> None:
        if self.is_monitoring:
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def emergency_stop(self) -> None:
        self.log("[DỪNG KHẨN CẤP F10] Đang ngắt mọi tác vụ...", "error")
        self.stop_event.set()
        self.wf_stop_event.set()
        self.is_monitoring = False
        self.is_workflow_running = False
        self.set_status("Đã dừng khẩn cấp", "warn")
        self.ws_hub.broadcast("state_patch", {"is_monitoring": False, "is_workflow_running": False})
        self._sync_screen_glow("error", flash_seconds=0.8)

    def start_monitoring(self) -> dict[str, Any]:
        if self.is_monitoring:
            return {"is_monitoring": True}
        self._ensure_region()
        self._apply_settings_to_engines()
        self.stability_tracker.reset()
        self.scroll_calibrator.reset()
        self.lesson_nav.reset()
        self._prev_delta_image = None
        self._pre_scroll_text = ""
        self._last_scroll_anchor = None
        self.stop_event.clear()
        self.is_monitoring = True
        self._sync_screen_glow("monitoring")
        self.set_status("✦ Đang theo dõi tự động...", "running")
        self.log(
            f"Bắt đầu theo dõi (Engine={self.settings.get('scan_engine')} | Provider={self.settings.get('solver_provider')}).",
            "accent",
        )
        self.ws_hub.broadcast("state_patch", {"is_monitoring": True})
        if not self.self_test and str(self.settings.get("solver_provider") or "local_router") == "local_router":
            threading.Thread(target=self.ai_solver.prewarm_fast_model, daemon=True).start()
        self.worker_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.worker_thread.start()
        return {"is_monitoring": True}

    def stop_monitoring(self) -> dict[str, Any]:
        self.stop_event.set()
        self.is_monitoring = False
        self.set_status("Đã tạm dừng", "ready")
        self.log("Đã dừng theo dõi.", "muted")
        self.ws_hub.broadcast("state_patch", {"is_monitoring": False})
        self._sync_screen_glow()
        return {"is_monitoring": False}

    def _build_workflow_services(self) -> dict[str, Any]:
        wf_settings = dict(self.settings)
        wf_settings["deepseek_api_key"] = self._deepseek_api_key
        wf_settings["custom_api_key"] = self._custom_api_key
        return {
            "scan_fn": self.scan_screen,
            "click_fn": self.click_target,
            "drag_fn": self.drag_target,
            "lens_solve_fn": self._run_lens_solve,
            "ai_solver": self.ai_solver,
            "local_kb": self.local_kb,
            "mouse_controller": self.mouse_controller,
            "ocr_engine": self.ocr_engine,
            "template_lib": self.template_lib,
            "deepseek_bridge": self.deepseek_bridge,
            "picker_fn": self.build_picker_payload,
            "copy_fn": _copy_text_clipboard,
            "settings": wf_settings,
        }

    # --- History, Profiles, Per-Doc KB, Privacy & Mini HUD ---
    def clear_history(self) -> list[dict[str, Any]]:
        self.history = []
        self._save_history()
        self.ws_hub.broadcast("state_patch", {"history": []})
        return []

    def export_history(self, fmt: str = "md") -> tuple[str, str, str]:
        """Export session history as Markdown, CSV, or Anki TSV."""
        fmt_low = (fmt or "md").lower().strip()
        if fmt_low == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["Timestamp", "Question", "Letter", "Answer", "Confidence", "Source", "Reason"])
            for h in self.history:
                writer.writerow([
                    h.get("ts", ""),
                    h.get("question", ""),
                    h.get("answer_letter", ""),
                    h.get("answer_text", ""),
                    h.get("confidence", ""),
                    h.get("source", ""),
                    h.get("reason", ""),
                ])
            return buf.getvalue(), "text/csv; charset=utf-8", "sakuga_history.csv"
        if fmt_low == "anki":
            lines = []
            for h in self.history:
                q = normalize_whitespace(str(h.get("question") or "")).replace("\t", " ")
                ltr = str(h.get("answer_letter") or "").strip()
                ans = normalize_whitespace(str(h.get("answer_text") or "")).replace("\t", " ")
                rsn = normalize_whitespace(str(h.get("reason") or "")).replace("\t", " ")
                front = q or "(Câu hỏi)"
                back = f"{ltr + '. ' if ltr else ''}{ans}" + (f"<br><small>{rsn}</small>" if rsn else "")
                lines.append(f"{front}\t{back}")
            return "\n".join(lines), "text/tab-separated-values; charset=utf-8", "sakuga_anki.txt"

        md_lines = ["# Lịch sử Sakuga Studio", ""]
        for i, h in enumerate(self.history, 1):
            ltr = str(h.get("answer_letter") or "").strip()
            ans_disp = f"{ltr}. {h.get('answer_text', '')}".strip(". ")
            md_lines.append(f"### {i}. {h.get('question') or '(Không rõ câu hỏi)'}")
            md_lines.append(f"- **Đáp án**: {ans_disp} ({h.get('confidence', '')} • {h.get('source', '')})")
            if h.get("reason"):
                md_lines.append(f"- **Giải thích**: {h['reason']}")
            md_lines.append(f"- *Thời gian*: {h.get('ts', '')}")
            md_lines.append("")
        return "\n".join(md_lines), "text/markdown; charset=utf-8", "sakuga_history.md"

    def save_profile(self, name: str) -> dict[str, Any]:
        clean_name = normalize_whitespace(name) or f"Profile {len(self.profiles) + 1}"
        reg = self.region
        prof = {
            "id": f"prof_{uuid.uuid4().hex[:8]}",
            "name": clean_name,
            "region": (
                {"left": reg.left, "top": reg.top, "width": reg.width, "height": reg.height}
                if reg is not None
                else None
            ),
            "scan_engine": self.settings.get("scan_engine"),
            "solver_provider": self.settings.get("solver_provider"),
            "action_mode": self.settings.get("action_mode"),
            "active_workflow_id": self.settings.get("active_workflow_id"),
            "use_workflow_in_monitor": self.settings.get("use_workflow_in_monitor"),
        }
        self.profiles = [p for p in self.profiles if p.get("name") != clean_name]
        self.profiles.append(prof)
        self._save_profiles()
        self.ws_hub.broadcast("state_patch", {"profiles": list(self.profiles)})
        return prof

    def apply_profile(self, profile_id: str) -> dict[str, Any]:
        prof = next((p for p in self.profiles if p.get("id") == profile_id), None)
        if prof is None:
            raise KeyError(f"Không tìm thấy profile '{profile_id}'.")
        r = prof.get("region")
        if isinstance(r, dict) and int(r.get("width", 0)) > 0 and int(r.get("height", 0)) > 0:
            self.region = Region(int(r["left"]), int(r["top"]), int(r["width"]), int(r["height"]))
        patch: dict[str, Any] = {}
        for k in ("scan_engine", "solver_provider", "action_mode", "active_workflow_id", "use_workflow_in_monitor"):
            if prof.get(k) is not None:
                patch[k] = prof[k]
        if patch:
            self.update_settings(patch)
        self.ws_hub.broadcast("state_patch", {"region": self.get_state()["region"]})
        self.log(f"Đã chuyển sang Profile '{prof['name']}'.", "success")
        return prof

    def delete_profile(self, profile_id: str) -> list[dict[str, Any]]:
        self.profiles = [p for p in self.profiles if p.get("id") != profile_id]
        self._save_profiles()
        self.ws_hub.broadcast("state_patch", {"profiles": list(self.profiles)})
        return list(self.profiles)

    def clear_webview_profile(self) -> tuple[bool, str]:
        storage_dir = self.app_root / "webview_profile"
        if not storage_dir.exists():
            return True, "Không có dữ liệu phiên WebView nào để xóa."
        removed = 0
        for child in list(storage_dir.iterdir()):
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
            except Exception:
                continue
        return True, f"Đã dọn cache/cookie WebView ({removed} mục; các tệp đang khóa bởi trình duyệt sẽ tự dọn khi khởi động lại)."

    def set_hud_window_factory(self, factory: Any) -> None:
        self._hud_window_factory = factory

    def toggle_hud_window(self) -> tuple[bool, str]:
        if self._hud_window is not None:
            try:
                self._hud_window.show()
                return True, "Đã hiển thị Mini HUD nổi."
            except Exception:
                self._hud_window = None
        if self._hud_window_factory is None:
            return False, "Mini HUD chỉ mở khi chạy chế độ cửa sổ desktop pywebview."
        try:
            self._hud_window = self._hud_window_factory()
            return True, "Đã mở Mini HUD nổi (Always-on-Top)."
        except Exception as exc:
            return False, f"Không mở được Mini HUD: {exc}"

    def run_workflow_async(self, wf_id: str | None = None, loop: bool = False) -> dict[str, Any]:
        if self.is_workflow_running:
            return {"ok": False, "message": "Quy trình Lego đang chạy."}
        target_id = wf_id or str(self.settings.get("active_workflow_id") or "preset_mcq_standard")
        wf = self.workflow_store.get_workflow(target_id)
        if wf is None:
            raise KeyError(f"Không tìm thấy quy trình '{target_id}'.")

        self.wf_stop_event.clear()
        self.is_workflow_running = True
        self._sync_screen_glow("monitoring")
        self.ws_hub.broadcast("state_patch", {"is_workflow_running": True})

        def _worker() -> None:
            try:
                reg = self._ensure_region()
                while not self.wf_stop_event.is_set():
                    ctx = {"region": reg}
                    res = self.workflow_runner.run_once(
                        workflow=wf,
                        ctx=ctx,
                        services=self._build_workflow_services(),
                        on_event=lambda ev: self.ws_hub.broadcast("workflow_step", ev),
                        stop_event=self.wf_stop_event,
                    )
                    if ctx.get("result"):
                        self._publish_answer(ctx["result"])
                    if not loop or self.wf_stop_event.is_set() or not res.get("ok", True):
                        break
                    self.wf_stop_event.wait(float(wf.get("loop_delay", 1.0)))
            except Exception as exc:
                self.log(f"Lỗi chạy Quy trình Lego: {exc}", "error")
            finally:
                self.is_workflow_running = False
                self._sync_screen_glow()
                self.ws_hub.broadcast("state_patch", {"is_workflow_running": False})

        self.wf_thread = threading.Thread(target=_worker, daemon=True)
        self.wf_thread.start()
        return {"ok": True, "workflow_id": target_id, "loop": loop}

    def stop_workflow(self) -> dict[str, Any]:
        self.wf_stop_event.set()
        self.is_workflow_running = False
        self._sync_screen_glow()
        self.ws_hub.broadcast("state_patch", {"is_workflow_running": False})
        return {"is_workflow_running": False}

    def _monitor_loop(self) -> None:
        region = self._ensure_region()
        while not self.stop_event.is_set():
            interval = max(0.4, min(30.0, float(self.settings.get("interval", 1.0))))
            sleep_sec = interval
            try:
                if bool(self.settings.get("use_workflow_in_monitor", False)):
                    wf_id = str(self.settings.get("active_workflow_id") or "preset_mcq_standard")
                    wf = self.workflow_store.get_workflow(wf_id)
                    if wf is not None and self.solve_lock.acquire(blocking=False):
                        try:
                            ctx = {"region": region}
                            self.workflow_runner.run_once(
                                workflow=wf,
                                ctx=ctx,
                                services=self._build_workflow_services(),
                                on_event=lambda ev: self.ws_hub.broadcast("workflow_step", ev),
                                stop_event=self.stop_event,
                            )
                            if ctx.get("result"):
                                self._publish_answer(ctx["result"])
                        finally:
                            self.solve_lock.release()
                    self.stop_event.wait(float(wf.get("loop_delay", interval)) if wf else interval)
                    continue

                # Layer 0 Delta Gate before heavy OCR if frame is idle and not waiting on feedback
                raw_img = capture_region(region)
                delta = compute_frame_delta(self._prev_delta_image, raw_img)
                if self._prev_delta_image is not None and delta < 1.2 and self.stability_tracker.last_answered_text:
                    self.stop_event.wait(sleep_sec)
                    continue
                self._prev_delta_image = raw_img

                img, items, full_text, src = self.scan_screen(region, pre_captured_image=raw_img)

                # Free-form Automatic Google Lens mode: skip rigid quiz filters, read & return answer immediately
                if str(self.settings.get("action_mode") or "") == "lens_answer":
                    has_text = len(normalize_whitespace(full_text)) >= 4
                    should_run_lens = False
                    if has_text:
                        l_state, l_sim = self.stability_tracker.evaluate(full_text)
                        if l_state == "waiting_stability":
                            sleep_sec = min(interval, 0.50)
                            self.set_status(f"🔭 Google Lens đang ổn định ({l_sim:.0%})...", "warn")
                        elif l_state == "stable_new":
                            should_run_lens = True
                    elif bool(self.settings.get("use_vision", True)) and delta >= 3.0:
                        should_run_lens = True

                    if should_run_lens and self.solve_lock.acquire(blocking=False):
                        try:
                            self._sync_screen_glow("thinking")
                            self.set_status("🔭 Google Lens đang đọc & trả đáp án...", "running")
                            self._run_lens_solve(img, items, region)
                            self.stability_tracker.mark_answered(full_text or f"img_delta_{time.monotonic():.1f}")
                        finally:
                            self.solve_lock.release()
                            self._sync_screen_glow("monitoring")
                    self.stop_event.wait(sleep_sec)
                    continue

                quiz_ui_now = has_active_quiz_ui(img, region, items, full_text)

                passed, filter_reason = is_potential_quiz(
                    items,
                    full_text,
                    enable_signal_filter=bool(self.settings.get("signal_filter", True)),
                    has_submit_button=quiz_ui_now,
                )
                if not passed:
                    self.set_status(f"Chờ câu hỏi ({filter_reason})", "muted")
                else:
                    state, sim = self.stability_tracker.evaluate(full_text)
                    if state == "waiting_stability":
                        sleep_sec = min(interval, 0.50)
                        self.set_status(f"Xác nhận ổn định ({sim:.0%})...", "warn")
                    elif state == "stable_new" and self.solve_lock.acquire(blocking=False):
                        try:
                            provider = str(self.settings.get("solver_provider") or "local_router")
                            if provider == "quick_docs":
                                res_doc = self.ai_solver.quick_lookup_docs(items, self.local_kb)
                                self.last_lookup = res_doc
                                self.ws_hub.broadcast("lookup", res_doc)
                                if res_doc.get("result"):
                                    self._apply_solved_result(res_doc["result"], region, one_shot=False, image=img, ocr_items=items)
                                self.stability_tracker.mark_answered(full_text)
                            elif provider == "quick_web":
                                res_web = self.ai_solver.quick_lookup_search(
                                    items, searxng_url=str(self.settings.get("searxng_url") or "")
                                )
                                self.last_lookup = res_web
                                self.ws_hub.broadcast("lookup", res_web)
                                if res_web.get("result"):
                                    self._apply_solved_result(res_web["result"], region, one_shot=False, image=img, ocr_items=items)
                                self.stability_tracker.mark_answered(full_text)
                            elif provider in ("deepseek_web", "deepseek_api"):
                                res_ds = self._solve_via_deepseek(items, prefer_web=(provider == "deepseek_web"), region=region)
                                self._apply_solved_result(res_ds, region, one_shot=False, image=img, ocr_items=items)
                                self.stability_tracker.mark_answered(full_text)
                            elif provider == "custom_openai":
                                res_cu = self._solve_via_custom_openai(items, image=img)
                                res_cu = self._maybe_ensemble_crosscheck(res_cu, items, img, region)
                                self._apply_solved_result(res_cu, region, one_shot=False, image=img, ocr_items=items)
                                if res_cu.get("is_quiz"):
                                    self.stability_tracker.mark_answered(full_text)
                            else:
                                blocks = split_ocr_into_question_blocks(items, region, image=img, allow_single=False)
                                if len(blocks) >= 2:
                                    self.ai_solver.solve_quiz_batch(
                                        blocks=blocks,
                                        full_image=img,
                                        use_vision=bool(self.settings.get("use_vision", True)),
                                        use_rag=bool(self.settings.get("use_rag", True)),
                                        local_kb=self.local_kb,
                                        use_local_rag=bool(self.settings.get("use_local_rag", True)),
                                        prefer_local_kb=bool(self.settings.get("prefer_local_kb", True)),
                                        searxng_url=str(self.settings.get("searxng_url") or ""),
                                        log_fn=lambda m: self.log(m, "muted"),
                                        on_chunk_ready=lambda chunk, cmap: [
                                            self._apply_solved_result(
                                                cmap[b.block_id],
                                                region,
                                                one_shot=False,
                                                label_prefix=f"[{b.header_text}] ",
                                                allow_submit_continue=False,
                                                image=img,
                                                ocr_items=b.items,
                                            )
                                            for b in chunk
                                            if b.block_id in cmap
                                        ],
                                        stop_event=self.stop_event,
                                    )
                                    self.stability_tracker.mark_answered(full_text)
                                else:
                                    res_single = self.ai_solver.solve_quiz(
                                        ocr_items=items,
                                        image=img,
                                        use_vision=bool(self.settings.get("use_vision", True)),
                                        use_rag=bool(self.settings.get("use_rag", True)),
                                        local_kb=self.local_kb,
                                        use_local_rag=bool(self.settings.get("use_local_rag", True)),
                                        prefer_local_kb=bool(self.settings.get("prefer_local_kb", True)),
                                        searxng_url=str(self.settings.get("searxng_url") or ""),
                                        log_fn=lambda m: self.log(m, "muted"),
                                    )
                                    res_single = self._maybe_ensemble_crosscheck(res_single, items, img, region)
                                    self._apply_solved_result(res_single, region, one_shot=False, image=img, ocr_items=items)
                                    if res_single.get("is_quiz"):
                                        self.stability_tracker.mark_answered(full_text)
                                    else:
                                        self.stability_tracker.mark_non_quiz(full_text)
                        finally:
                            self.solve_lock.release()
            except pyautogui.FailSafeException:
                self.log("FAILSAFE kích hoạt: dừng khẩn cấp!", "error")
                self.stop_event.set()
                break
            except Exception as exc:
                self.log(f"Lỗi vòng lặp quét: {exc}", "error")

            self.stop_event.wait(sleep_sec)

        self.is_monitoring = False
        self._sync_screen_glow()
        self.ws_hub.broadcast("state_patch", {"is_monitoring": False})
        self.set_status("Đã tạm dừng", "ready")

    def close(self) -> None:
        self.stop_event.set()
        self.wf_stop_event.set()
        try:
            self.screen_glow.destroy()
        except Exception:
            pass
        try:
            self.hotkey_manager.stop()
        except Exception:
            pass
        if not self.self_test and bool(self.settings.get("unload_on_exit", True)):
            try:
                self.ai_solver.unload_all_models(timeout=1.5)
            except Exception:
                pass


def create_api_app(controller: AppController) -> FastAPI:
    """Create the FastAPI application serving the Sakuga VFX web UI and control APIs."""

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        controller.ws_hub.set_loop(asyncio.get_running_loop())
        yield

    app = FastAPI(title="Visual Quiz Assistant Sakuga Studio", lifespan=_lifespan)
    web_dir = _get_web_ui_dir()
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next):
        host_hdr = request.headers.get("host", "")
        if host_hdr and not is_allowed_loopback_host(host_hdr, allow_testserver=controller.self_test):
            return JSONResponse({"detail": "Forbidden Host"}, status_code=403)
        origin_hdr = request.headers.get("origin", "")
        if origin_hdr and not is_allowed_origin(origin_hdr, host_hdr):
            return JSONResponse({"detail": "Forbidden Origin"}, status_code=403)

        path = request.url.path
        if path.startswith("/api/"):
            hdr_tok = request.headers.get("x-sakuga-token", "")
            cookie_tok = request.cookies.get("sakuga_token", "")
            if not (verify_token(hdr_tok, controller.session_token) or verify_token(cookie_tok, controller.session_token)):
                return JSONResponse({"detail": "Unauthorized local API token"}, status_code=401)

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        ctype = response.headers.get("content-type", "")
        if "text/html" in ctype:
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self' ws: wss:",
            )
        return response

    def _serve_html_page(filename: str) -> HTMLResponse:
        html_path = web_dir / filename
        raw = html_path.read_text(encoding="utf-8")
        meta_tag = f'<meta name="sakuga-token" content="{controller.session_token}" />'
        if "</head>" in raw:
            raw = raw.replace("</head>", f"  {meta_tag}\n</head>", 1)
        else:
            raw = meta_tag + "\n" + raw
        resp = HTMLResponse(content=raw, status_code=200)
        resp.set_cookie(
            key="sakuga_token",
            value=controller.session_token,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return resp

    @app.get("/")
    async def _index() -> HTMLResponse:
        return _serve_html_page("index.html")

    @app.get("/hud")
    async def _hud_page() -> HTMLResponse:
        return _serve_html_page("hud.html")

    @app.websocket("/ws")
    async def _ws_endpoint(ws: WebSocket) -> None:
        origin_hdr = ws.headers.get("origin", "")
        host_hdr = ws.headers.get("host", "")
        q_tok = ws.query_params.get("token", "")
        c_tok = ws.cookies.get("sakuga_token", "")
        if (origin_hdr and not is_allowed_origin(origin_hdr, host_hdr)) or not (
            verify_token(q_tok, controller.session_token) or verify_token(c_tok, controller.session_token)
        ):
            await ws.close(code=4401)
            return
        await controller.ws_hub.register(ws)
        try:
            await ws.send_text(
                json.dumps({"type": "snapshot", "payload": controller.get_state()}, ensure_ascii=False)
            )
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            controller.ws_hub.unregister(ws)
        except Exception:
            controller.ws_hub.unregister(ws)

    @app.get("/api/state")
    async def _get_state() -> JSONResponse:
        if not controller.self_test and str(controller.ollama_state.get("badge", "")).startswith("Đang"):
            await asyncio.to_thread(controller.check_ollama, True)
        return JSONResponse(controller.get_state())

    @app.post("/api/settings")
    async def _post_settings(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            return JSONResponse({"settings": controller.update_settings(payload), "secrets_meta": controller._secrets_meta()})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/monitors/refresh")
    async def _refresh_monitors() -> JSONResponse:
        return JSONResponse({"monitors": controller.refresh_monitors()})

    @app.post("/api/region/fullscreen")
    async def _region_fullscreen(payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        idx = payload.get("monitor_index")
        reg = controller.select_fullscreen_region(monitor_index=idx)
        return JSONResponse({"region": reg})

    @app.post("/api/region/select")
    async def _region_select() -> JSONResponse:
        reg = await asyncio.to_thread(controller.select_custom_region_interactive)
        return JSONResponse({"region": reg})

    @app.post("/api/monitor/start")
    async def _start_monitor() -> JSONResponse:
        return JSONResponse(controller.start_monitoring())

    @app.post("/api/monitor/stop")
    async def _stop_monitor() -> JSONResponse:
        return JSONResponse(controller.stop_monitoring())

    @app.post("/api/scan/once")
    async def _scan_once() -> JSONResponse:
        controller.scan_once_async()
        return JSONResponse({"ok": True})

    @app.post("/api/lookup/docs")
    async def _lookup_docs(payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        res = await asyncio.to_thread(controller.run_quick_docs, bool(payload.get("open_picker", False)))
        return JSONResponse(res)

    @app.post("/api/lookup/web")
    async def _lookup_web(payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        res = await asyncio.to_thread(
            controller.run_quick_web,
            bool(payload.get("synthesize", True)),
            bool(payload.get("open_picker", False)),
        )
        return JSONResponse(res)

    @app.post("/api/lookup/deepseek")
    async def _lookup_deepseek(payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        try:
            res = await asyncio.to_thread(controller.run_deepseek_once, bool(payload.get("show_picker", True)))
            return JSONResponse({"ok": True, "result": {k: v for k, v in res.items() if not k.startswith("_") or k in ("_rag_summary", "_match_method")}})
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/deepseek/open")
    async def _open_deepseek() -> JSONResponse:
        ok, msg = controller.deepseek_bridge.open_window()
        return JSONResponse({"ok": ok, "message": msg, "deepseek_open": controller.deepseek_bridge.is_open()})

    @app.post("/api/picker/choose")
    async def _picker_choose(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            res = await asyncio.to_thread(
                controller.execute_picker_choice,
                int(payload["choice_idx"]),
                bool(payload.get("also_submit", False)),
            )
            return JSONResponse({"ok": True, **res})
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/picker/dismiss")
    async def _picker_dismiss() -> JSONResponse:
        controller.dismiss_picker()
        return JSONResponse({"ok": True})

    @app.post("/api/answer/auto_click")
    async def _auto_click_answer(payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        try:
            ans = payload.get("answer") if isinstance(payload, dict) else None
            res = await asyncio.to_thread(controller.auto_click_current_answer, ans)
            return JSONResponse(res)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/ollama/check")
    async def _ollama_check() -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(controller.check_ollama))

    @app.post("/api/ollama/start")
    async def _ollama_start() -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(controller.start_ollama))

    @app.post("/api/ollama/unload")
    async def _ollama_unload() -> JSONResponse:
        return JSONResponse(await asyncio.to_thread(controller.unload_ollama))

    @app.get("/api/templates")
    async def _list_templates() -> JSONResponse:
        return JSONResponse({"templates": controller.template_lib.list_templates()})

    @app.post("/api/templates/capture")
    async def _capture_template(payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        name = str(payload.get("name") or "")
        thresh = float(payload.get("threshold", 0.78))
        tpl = await asyncio.to_thread(controller.capture_custom_template_interactive, name, thresh)
        return JSONResponse({"template": tpl, "templates": controller.template_lib.list_templates()})

    @app.post("/api/templates/upload_base64")
    async def _upload_template_b64(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            tpl = await asyncio.to_thread(
                controller.upload_template_base64,
                str(payload.get("filename") or "button.png"),
                str(payload.get("content_b64") or ""),
                str(payload.get("name") or ""),
                float(payload.get("threshold", 0.78)),
            )
            return JSONResponse({"ok": True, "template": tpl, "templates": controller.template_lib.list_templates()})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/templates/{template_id}/test")
    async def _test_template(template_id: str) -> JSONResponse:
        res = await asyncio.to_thread(controller.test_template_on_screen, template_id)
        return JSONResponse(res)

    @app.post("/api/templates/{template_id}/click")
    async def _click_template(template_id: str, payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        res = await asyncio.to_thread(
            controller.click_template_on_screen,
            template_id,
            str(payload.get("click_type") or "left"),
        )
        return JSONResponse(res)

    @app.patch("/api/templates/{template_id}")
    async def _patch_template(template_id: str, payload: dict[str, Any] = Body(...)) -> JSONResponse:
        updated = controller.template_lib.update_template(
            template_id,
            name=payload.get("name"),
            threshold=payload.get("threshold"),
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy mẫu.")
        return JSONResponse({"template": updated, "templates": controller.template_lib.list_templates()})

    @app.delete("/api/templates/{template_id}")
    async def _del_template(template_id: str) -> JSONResponse:
        ok = controller.template_lib.delete_template(template_id)
        return JSONResponse({"ok": ok, "templates": controller.template_lib.list_templates()})

    @app.get("/api/workflows")
    async def _list_workflows() -> JSONResponse:
        return JSONResponse({"workflows": controller.workflow_store.list_workflows(), "catalog": BLOCK_CATALOG})

    @app.post("/api/workflows")
    async def _save_workflow(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        saved = controller.workflow_store.save_workflow(payload)
        return JSONResponse({"workflow": saved, "workflows": controller.workflow_store.list_workflows()})

    @app.delete("/api/workflows/{wf_id}")
    async def _delete_workflow(wf_id: str) -> JSONResponse:
        ok = controller.workflow_store.delete_workflow(wf_id)
        return JSONResponse({"ok": ok, "workflows": controller.workflow_store.list_workflows()})

    @app.post("/api/workflows/run")
    async def _run_workflow(payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        try:
            res = controller.run_workflow_async(
                wf_id=payload.get("workflow_id"),
                loop=bool(payload.get("loop", False)),
            )
            return JSONResponse(res)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/workflows/stop")
    async def _stop_workflow() -> JSONResponse:
        return JSONResponse(controller.stop_workflow())

    @app.get("/api/kb")
    async def _get_kb() -> JSONResponse:
        return JSONResponse({"kb": controller.get_state()["kb"]})

    @app.post("/api/kb/upload_base64")
    async def _upload_kb_base64(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        filename = Path(str(payload.get("filename") or "doc.txt")).name
        b64_data = str(payload.get("content_b64") or "")
        if "," in b64_data:
            b64_data = b64_data.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64_data)
            validate_upload_size(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        kb_files_dir = controller.app_root / "knowledge_base" / "files"
        kb_files_dir.mkdir(parents=True, exist_ok=True)
        dest = kb_files_dir / filename
        dest.write_bytes(raw_bytes)
        try:
            src, n_chunks = await asyncio.to_thread(controller.local_kb.add_file, dest, controller.ocr_engine)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        controller.log(f"Đã nạp tài liệu '{src}' ({n_chunks} đoạn).", "success")
        return JSONResponse({"source": src, "chunks": n_chunks, "kb": controller.get_state()["kb"]})

    @app.post("/api/kb/toggle")
    async def _toggle_kb_source(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        src = str(payload.get("source") or "")
        en = bool(payload.get("enabled", True))
        ok = controller.local_kb.set_source_enabled(src, en)
        return JSONResponse({"ok": ok, "kb": controller.get_state()["kb"]})

    @app.delete("/api/kb/source")
    async def _delete_kb_source(source: str) -> JSONResponse:
        ok = controller.local_kb.remove_source(source)
        return JSONResponse({"ok": ok, "kb": controller.get_state()["kb"]})

    @app.post("/api/kb/clear")
    async def _clear_kb() -> JSONResponse:
        controller.local_kb.clear()
        controller.log("Đã xóa kho tài liệu nội bộ.", "muted")
        return JSONResponse({"kb": controller.get_state()["kb"]})

    @app.get("/api/history")
    async def _get_history() -> JSONResponse:
        return JSONResponse({"history": list(controller.history[-200:])})

    @app.post("/api/history/clear")
    async def _clear_history() -> JSONResponse:
        return JSONResponse({"history": controller.clear_history()})

    @app.get("/api/history/export")
    async def _export_history(fmt: str = "md") -> PlainTextResponse:
        content, media_type, fname = controller.export_history(fmt=fmt)
        return PlainTextResponse(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.get("/api/profiles")
    async def _get_profiles() -> JSONResponse:
        return JSONResponse({"profiles": list(controller.profiles)})

    @app.post("/api/profiles/save")
    async def _save_profile(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        prof = controller.save_profile(str(payload.get("name") or ""))
        return JSONResponse({"profile": prof, "profiles": list(controller.profiles)})

    @app.post("/api/profiles/apply")
    async def _apply_profile(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            prof = controller.apply_profile(str(payload.get("id") or ""))
            return JSONResponse({"ok": True, "profile": prof, "state": controller.get_state()})
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.delete("/api/profiles/{profile_id}")
    async def _del_profile(profile_id: str) -> JSONResponse:
        return JSONResponse({"profiles": controller.delete_profile(profile_id)})

    @app.post("/api/hud/toggle")
    async def _toggle_hud() -> JSONResponse:
        ok, msg = controller.toggle_hud_window()
        return JSONResponse({"ok": ok, "message": msg})

    @app.post("/api/cache/clear")
    async def _clear_cache() -> JSONResponse:
        controller.ai_solver.clear_answer_cache()
        controller.log("Đã xóa Answer Cache.", "muted")
        return JSONResponse({"ok": True})

    @app.post("/api/privacy/clear_webview")
    async def _clear_webview() -> JSONResponse:
        ok, msg = await asyncio.to_thread(controller.clear_webview_profile)
        controller.log(msg, "success" if ok else "warn")
        return JSONResponse({"ok": ok, "message": msg})

    return app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_snip_region_helper() -> int:
    """Standalone Tk region selector printing physical JSON rect to stdout."""
    import tkinter as tk
    from ui import RegionSelectorSession

    monitors = enumerate_monitors()
    root = tk.Tk()
    root.withdraw()
    picked: list[Region] = []

    def _on_sel(reg: Region) -> None:
        picked.append(reg)
        root.quit()

    def _on_cancel() -> None:
        root.quit()

    sess = RegionSelectorSession(root, monitors=monitors, on_selected=_on_sel, on_cancel=_on_cancel)
    root.mainloop()
    try:
        sess.destroy_all()
        root.destroy()
    except Exception:
        pass

    if not picked:
        return 1
    reg = picked[0]
    print(
        json.dumps(
            {"left": reg.left, "top": reg.top, "width": reg.width, "height": reg.height}
        ),
        flush=True,
    )
    return 0


def run_sakuga_desktop_app(web_only: bool = False, port: int = 0) -> None:
    """Start the FastAPI backend and launch the pywebview Edge WebView2 Sakuga Studio window."""
    import uvicorn

    chosen_port = int(port) if port > 0 else _find_free_port()
    controller = AppController(self_test=False, defer_glow_start=not web_only)
    api = create_api_app(controller)

    config = uvicorn.Config(
        api,
        host="127.0.0.1",
        port=chosen_port,
        log_level="warning",
        log_config=None,
        use_colors=False,
    )
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    url = f"http://127.0.0.1:{chosen_port}/"
    # Wait briefly for uvicorn socket
    for _ in range(40):
        try:
            with socket.create_connection(("127.0.0.1", chosen_port), timeout=0.15):
                break
        except OSError:
            time.sleep(0.08)

    controller.check_ollama(auto_start_if_installed=True)

    if web_only:
        print(f"SAKUGA_WEB_URL={url}", flush=True)
        try:
            srv_thread.join()
        except KeyboardInterrupt:
            pass
        finally:
            controller.close()
        return

    import webview

    storage_dir = controller.app_root / "webview_profile"
    storage_dir.mkdir(parents=True, exist_ok=True)

    main_win = webview.create_window(
        "Visual Quiz Assistant — Sakuga Studio v2",
        url=url,
        width=1140,
        height=760,
        min_size=(860, 600),
    )

    def _create_deepseek_window() -> Any:
        return webview.create_window(
            "DeepSeek Web Bridge — Đăng nhập 1 lần",
            url=DEEPSEEK_WEB_URL,
            width=940,
            height=760,
        )

    controller.deepseek_bridge.set_window_factory(_create_deepseek_window)

    def _create_hud_window() -> Any:
        return webview.create_window(
            "Sakuga Mini HUD",
            url=f"{url}hud",
            width=430,
            height=138,
            on_top=True,
            resizable=False,
        )

    controller.set_hud_window_factory(_create_hud_window)

    def _on_shown() -> None:
        controller._sync_screen_glow()

    def _on_closed() -> None:
        controller.close()
        server.should_exit = True

    main_win.events.shown += _on_shown
    main_win.events.closed += _on_closed
    glow_fallback_timer = threading.Timer(0.8, controller._sync_screen_glow)
    glow_fallback_timer.daemon = True
    glow_fallback_timer.start()
    webview.start(
        gui="edgechromium",
        private_mode=False,
        storage_path=str(storage_dir),
    )
    controller.close()
    server.should_exit = True
