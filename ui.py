"""Ultra-fast Dark Mode UI (zero resize lag), Full-Screen capture, Multi-Question & Essay support."""

from __future__ import annotations

import ctypes
from datetime import datetime
from pathlib import Path
import queue
import random
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any, Callable

from PIL import Image
import pyautogui

from ai_solver import (
    AISolver,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    is_flashrank_ready,
    pick_best_available_model,
    start_ollama_server,
)
from display_utils import (
    MonitorInfo,
    compute_fullscreen_safe_region,
    enumerate_monitors,
    find_monitor_for_rect,
    get_cursor_pos_physical,
    get_toplevel_hwnd,
    get_window_physical_rect,
    set_window_capture_excluded,
    set_window_physical_rect,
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
    detect_answer_feedback,
    filter_unchecked_checkbox_targets,
    find_anchor_y_in_items,
    find_continue_button,
    find_feedback_anchor,
    find_red_button,
    has_active_quiz_ui,
    is_potential_quiz,
    normalize_whitespace,
    split_ocr_into_question_blocks,
    text_similarity,
)
from overlay_glow import ActiveBorderOverlay

# Google Lens Blue Dark Mode palette
BG_PRIMARY = "#0E131F"
BG_CARD = "#161E2E"
BG_INPUT = "#1F2A40"
BG_CONSOLE = "#0B101A"
BORDER = "#2B3954"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
GOOGLE_BLUE = "#3B82F6"
GOOGLE_BLUE_HOVER = "#2563EB"
GOOGLE_BLUE_DEEP = "#1D4ED8"
GOOGLE_GREEN = "#22C55E"
GOOGLE_GREEN_HOVER = "#16A34A"
GOOGLE_YELLOW = "#FBBC05"
GOOGLE_RED = "#EF4444"
GOOGLE_RED_HOVER = "#DC2626"
BTN_NEUTRAL = "#243047"
BTN_NEUTRAL_HOVER = "#32415E"

FONT_MAIN = ("Segoe UI", 9)
FONT_BOLD = ("Segoe UI", 9, "bold")
FONT_TITLE = ("Segoe UI", 13, "bold")
FONT_MONO = ("Consolas", 9)

def _resolve_icon_path() -> Path:
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "app_icon.ico")
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "assets" / "app_icon.ico")
    candidates.append(Path(__file__).resolve().parent / "assets" / "app_icon.ico")
    for p in candidates:
        if p.exists():
            return p
    return candidates[-1]


ICON_PATH = _resolve_icon_path()

SCAN_MODES = (
    "Tự động (1 câu / Nhiều câu / Tự luận)",
    "1 câu / màn hình (Video / Pop-up)",
    "Nhiều câu / trang (Danh sách)",
    "Chỉ giải Tự luận (Không click)",
)
CONFIDENCE_THRESHOLDS = ("Trung bình+", "Chỉ Cao")
_CONF_RANK = {"Thấp": 1, "Trung bình": 2, "Cao": 3}


def _enable_dark_titlebar(win: tk.Tk) -> None:
    if sys.platform != "win32":
        return
    try:
        win.update_idletasks()
        hwnd = get_toplevel_hwnd(win.winfo_id())
        val = ctypes.c_int(1)
        dwmapi = ctypes.windll.dwmapi
        if dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 20, ctypes.byref(val), 4) != 0:
            dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 19, ctypes.byref(val), 4)
    except Exception:
        pass


class ModernSwitch(tk.Frame):
    """Lightweight fixed-size pill toggle switch (never resizes -> zero resize lag)."""

    def __init__(
        self,
        master: tk.Misc,
        text: str,
        variable: tk.BooleanVar,
        command: Callable[[], None] | None = None,
        bg: str = BG_CARD,
    ) -> None:
        super().__init__(master, bg=bg, cursor="hand2")
        self.variable = variable
        self.command = command
        self._bg = bg

        self.canvas = tk.Canvas(
            self,
            width=34,
            height=17,
            bg=bg,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.canvas.pack(side=tk.LEFT, pady=1)

        self.label = tk.Label(
            self,
            text=text,
            bg=bg,
            fg=TEXT_PRIMARY,
            font=FONT_MAIN,
            cursor="hand2",
        )
        self.label.pack(side=tk.LEFT, padx=(6, 0))

        for widget in (self, self.canvas, self.label):
            widget.bind("<Button-1>", self._toggle)

        self._trace_id = self.variable.trace_add("write", lambda *_: self._redraw())
        self.bind("<Destroy>", self._on_destroy)
        self._redraw()

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            try:
                self.variable.trace_remove("write", self._trace_id)
            except Exception:
                pass

    def _toggle(self, _event: tk.Event | None = None) -> None:
        self.variable.set(not bool(self.variable.get()))
        if self.command:
            self.command()

    def _redraw(self) -> None:
        if not self.canvas.winfo_exists():
            return
        self.canvas.delete("all")
        on = bool(self.variable.get())
        track_color = GOOGLE_BLUE if on else "#334155"
        self.canvas.create_oval(1, 1, 16, 16, fill=track_color, outline="")
        self.canvas.create_oval(18, 1, 33, 16, fill=track_color, outline="")
        self.canvas.create_rectangle(8, 1, 26, 16, fill=track_color, outline="")
        tx = 19 if on else 3
        self.canvas.create_oval(tx, 3, tx + 11, 14, fill="#F8FAFC", outline="")


def _make_flat_button(
    master: tk.Misc,
    text: str,
    command: Callable[[], None],
    bg: str = BTN_NEUTRAL,
    hover_bg: str = BTN_NEUTRAL_HOVER,
    fg: str = TEXT_PRIMARY,
    font: tuple[Any, ...] = FONT_BOLD,
    padx: int = 10,
    pady: int = 6,
    width: int | None = None,
) -> tk.Button:
    btn = tk.Button(
        master,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=hover_bg,
        activeforeground=fg,
        relief=tk.FLAT,
        bd=0,
        highlightthickness=0,
        font=font,
        padx=padx,
        pady=pady,
        cursor="hand2",
        **({"width": width} if width is not None else {}),
    )
    btn.bind("<Enter>", lambda _e: btn.configure(bg=hover_bg) if btn["state"] != tk.DISABLED else None)
    btn.bind("<Leave>", lambda _e: btn.configure(bg=bg) if btn["state"] != tk.DISABLED else None)
    return btn


class RegionSelector(tk.Toplevel):
    """Per-monitor translucent overlay reading exact physical cursor coordinates."""

    def __init__(
        self,
        master: tk.Misc,
        monitor: MonitorInfo,
        on_selected: Callable[[Region], None],
        on_cancel: Callable[[], None],
    ) -> None:
        super().__init__(master)
        self.monitor = monitor
        self.on_selected = on_selected
        self.on_cancel = on_cancel

        self.start_x: int | None = None
        self.start_y: int | None = None
        self.rect_id: int | None = None
        self.dim_text_id: int | None = None

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.30)
        self.configure(bg="#090D16", cursor="crosshair")
        self.geometry(f"{monitor.width}x{monitor.height}+{monitor.left}+{monitor.top}")
        self.update_idletasks()

        self._hwnd = get_toplevel_hwnd(self.winfo_id())
        set_window_physical_rect(
            self._hwnd,
            monitor.left,
            monitor.top,
            monitor.width,
            monitor.height,
            topmost=True,
        )

        self.canvas = tk.Canvas(
            self,
            bg="#090D16",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.update_idletasks()

        canvas_w = max(400, self.canvas.winfo_width())
        self.hint_id = self.canvas.create_text(
            canvas_w // 2,
            46,
            text=(
                f"✦ {monitor.label()}  •  Kéo thả chuột chọn vùng câu hỏi  "
                "•  ESC / Chuột phải để hủy"
            ),
            fill="#F8FAFC",
            font=("Segoe UI", 12, "bold"),
        )

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonPress-3>", self._handle_cancel)
        self.canvas.bind("<Enter>", lambda _e: self.focus_set())
        self.bind("<Escape>", self._handle_cancel)

    def _physical_to_canvas(self, sx: int, sy: int) -> tuple[float, float]:
        w_left, w_top, w_right, w_bottom = get_window_physical_rect(self._hwnd)
        phys_w = max(1, w_right - w_left)
        phys_h = max(1, w_bottom - w_top)
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        cx = (sx - w_left) * (canvas_w / float(phys_w))
        cy = (sy - w_top) * (canvas_h / float(phys_h))
        return cx, cy

    def _on_press(self, _event: tk.Event) -> None:
        self.start_x, self.start_y = get_cursor_pos_physical()
        cx, cy = self._physical_to_canvas(self.start_x, self.start_y)

        if self.rect_id is not None:
            self.canvas.delete(self.rect_id)
        if self.dim_text_id is not None:
            self.canvas.delete(self.dim_text_id)

        self.rect_id = self.canvas.create_rectangle(
            cx,
            cy,
            cx,
            cy,
            outline=GOOGLE_BLUE,
            width=3,
            fill="#1D3557",
        )
        self.dim_text_id = self.canvas.create_text(
            cx,
            max(20.0, cy - 10.0),
            text="0 × 0",
            fill="#60A5FA",
            font=("Consolas", 10, "bold"),
            anchor=tk.SW,
        )

    def _on_drag(self, _event: tk.Event) -> None:
        if self.start_x is None or self.start_y is None or self.rect_id is None:
            return
        cur_x, cur_y = get_cursor_pos_physical()
        x1, y1 = self._physical_to_canvas(min(self.start_x, cur_x), min(self.start_y, cur_y))
        x2, y2 = self._physical_to_canvas(max(self.start_x, cur_x), max(self.start_y, cur_y))
        self.canvas.coords(self.rect_id, x1, y1, x2, y2)

        w = abs(cur_x - self.start_x)
        h = abs(cur_y - self.start_y)
        if self.dim_text_id is not None:
            self.canvas.coords(self.dim_text_id, x1, max(20.0, y1 - 6.0))
            self.canvas.itemconfig(
                self.dim_text_id,
                text=(
                    f"({min(self.start_x, cur_x)}, {min(self.start_y, cur_y)})  "
                    f"{w} × {h} px  [{self.monitor.scale_pct}%]"
                ),
            )

    def _on_release(self, _event: tk.Event) -> None:
        if self.start_x is None or self.start_y is None:
            return
        end_x, end_y = get_cursor_pos_physical()
        left = min(self.start_x, end_x)
        top = min(self.start_y, end_y)
        width = abs(end_x - self.start_x)
        height = abs(end_y - self.start_y)

        if width < 30 or height < 30:
            self.canvas.itemconfig(
                self.hint_id,
                text="Vùng chọn quá nhỏ (< 30×30 px). Hãy kéo rộng hơn hoặc nhấn ESC để hủy.",
                fill="#FBBF24",
            )
            self.start_x = None
            self.start_y = None
            return

        self.on_selected(Region(left=left, top=top, width=width, height=height))

    def _handle_cancel(self, _event: tk.Event | None = None) -> None:
        self.on_cancel()


class RegionSelectorSession:
    """Manages one DPI-synced RegionSelector overlay per connected monitor."""

    def __init__(
        self,
        master: tk.Misc,
        monitors: list[MonitorInfo],
        on_selected: Callable[[Region], None],
        on_cancel: Callable[[], None],
    ) -> None:
        self.master = master
        self.on_selected = on_selected
        self.on_cancel = on_cancel
        self._closed = False
        self.windows: list[RegionSelector] = []

        for mon in monitors:
            win = RegionSelector(
                master,
                monitor=mon,
                on_selected=self._finish_selected,
                on_cancel=self._finish_cancel,
            )
            self.windows.append(win)

        if self.windows:
            self.windows[0].focus_force()

    def _finish_selected(self, region: Region) -> None:
        if self._closed:
            return
        self._closed = True
        self.destroy_all()
        self.on_selected(region)

    def _finish_cancel(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.destroy_all()
        self.on_cancel()

    def destroy_all(self) -> None:
        for win in self.windows:
            try:
                if win.winfo_exists():
                    win.destroy()
            except Exception:
                pass
        self.windows.clear()


class VisualQuizApp:
    """Fast Dark Mode desktop app with Full-Screen capture, Multi-Question, Essay & Google Lens Glow."""

    def __init__(self, root: tk.Tk | None = None, self_test: bool = False) -> None:
        self.root = root if root is not None else tk.Tk()
        self._self_test = self_test
        self.root.title("Visual Quiz Assistant")
        self.root.geometry("535x840")
        self.root.minsize(470, 680)
        self.root.configure(bg=BG_PRIMARY)
        self._load_app_icon()
        _enable_dark_titlebar(self.root)

        # Core engines
        self.ocr_engine = OCREngine()
        self.ai_solver = AISolver()
        self.mouse_controller = MouseController()
        self.scroll_calibrator = ScrollCalibrator()
        self.stability_tracker = StabilityTracker(stability_threshold=0.86, dedup_threshold=0.91)
        self.lesson_nav = LessonNavigationTracker(confirm_frames=2, cooldown_seconds=2.0)
        self.local_kb = LocalKnowledgeBase()
        self.border_overlay = ActiveBorderOverlay(self.root)
        self.hotkey_manager = GlobalHotkeyManager(
            on_toggle=lambda: self._enqueue("hotkey", "toggle"),
            on_scan_once=lambda: self._enqueue("hotkey", "scan_once"),
            on_emergency_stop=lambda: self._enqueue("hotkey", "emergency_stop"),
        )

        # Runtime state
        self.monitors: list[MonitorInfo] = enumerate_monitors()
        self.region: Region | None = None
        self.active_monitor: MonitorInfo | None = None
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.solve_lock = threading.Lock()
        self.is_monitoring = False
        self._selector_session: RegionSelectorSession | None = None
        self._temp_glow_after_id: str | None = None
        self._wrap_after_id: str | None = None
        self._last_wrap_width: int = 365
        self._wrap_labels: list[tk.Label] = []
        self._tab_frames: dict[str, tk.Frame] = {}
        self._tab_buttons: dict[str, tk.Button] = {}
        self._active_tab: str = "control"
        self._last_answer_plain: str = ""
        self._pre_scroll_text: str = ""
        self._last_scroll_anchor: tuple[str, int, int] | None = None
        self._last_single_was_quiz: bool = False
        self._last_continue_click_ts: float = 0.0

        # Variables
        self.var_topmost = tk.BooleanVar(value=True)
        self.var_auto_click = tk.BooleanVar(value=True)
        self.var_auto_submit_continue = tk.BooleanVar(value=True)
        self.var_auto_next_lesson = tk.BooleanVar(value=False)
        self.var_use_rag = tk.BooleanVar(value=True)
        self.var_use_local_rag = tk.BooleanVar(value=True)
        self.var_prefer_local_kb = tk.BooleanVar(value=True)
        self.var_show_excerpts = tk.BooleanVar(value=True)
        self.var_use_vision = tk.BooleanVar(value=True)
        self.var_signal_filter = tk.BooleanVar(value=True)
        self.var_glow_border = tk.BooleanVar(value=True)
        self.var_hotkeys = tk.BooleanVar(value=True)
        self.var_skip_answered = tk.BooleanVar(value=True)
        self.var_auto_scroll = tk.BooleanVar(value=True)
        self.var_auto_copy_essay = tk.BooleanVar(value=True)
        self.var_exclude_capture = tk.BooleanVar(value=True)
        self.var_unload_on_exit = tk.BooleanVar(value=True)
        self.var_low_ram = tk.BooleanVar(value=True)

        self.var_monitor_choice = tk.StringVar(
            value=self.monitors[0].label() if self.monitors else ""
        )
        self.var_scan_mode = tk.StringVar(value=SCAN_MODES[0])
        self.var_min_conf = tk.StringVar(value=CONFIDENCE_THRESHOLDS[0])
        self.var_model = tk.StringVar(value=DEFAULT_MODEL)
        self.var_ollama_url = tk.StringVar(value=DEFAULT_OLLAMA_URL)
        self.var_interval = tk.StringVar(value="1.0")

        self.var_status = tk.StringVar(value="Sẵn sàng — Chọn vùng hoặc Toàn màn hình")
        self.var_region = tk.StringVar(value="Chưa chọn vùng màn hình")
        self.var_ollama_badge = tk.StringVar(value="Ollama: Đang kiểm tra...")
        self.var_kb_summary = tk.StringVar(value=self._format_kb_summary())

        self.var_question = tk.StringVar(value="—")
        self.var_meta = tk.StringVar(value="—")
        self.var_click_info = tk.StringVar(value="—")

        self._apply_topmost()
        self._build_ui()
        self._apply_capture_exclusion()
        self._refresh_kb_view()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._log("✦ Khởi động Visual Quiz Assistant (100% OS-level • Viền xanh Google Lens).")
        self._log(f"Phát hiện {len(self.monitors)} màn hình: " + " | ".join(m.label() for m in self.monitors))
        fr_tag = "FlashRank ONNX (3.3MB)" if is_flashrank_ready() else "Lexical+RapidFuzz"
        self._log(f"Công nghệ tăng tốc: {self.ocr_engine.get_status_summary()} • Rerank: {fr_tag} • Cuộn tự hiệu chuẩn.")
        if self.local_kb.total_chunks > 0:
            self._log(f"Đã nạp sẵn kho tài liệu nội bộ: {self._format_kb_summary()}")

        if not self._self_test:
            hk_ok, hk_msg = self.hotkey_manager.start()
            if not hk_ok:
                self.var_hotkeys.set(False)
            self._log(hk_msg)

            self.root.after(80, self._process_ui_queue)
            self.check_ollama_async()

    def _load_app_icon(self) -> None:
        if ICON_PATH.exists():
            try:
                self.root.iconbitmap(default=str(ICON_PATH))
            except Exception:
                pass

    def _format_kb_summary(self) -> str:
        sources = self.local_kb.list_sources()
        return f"{len(sources)} tài liệu • {self.local_kb.total_chunks} đoạn văn bản"

    def _get_selected_monitor(self) -> MonitorInfo | None:
        if not self.monitors:
            return None
        chosen_label = self.var_monitor_choice.get()
        for mon in self.monitors:
            if mon.label() == chosen_label:
                return mon
        return self.monitors[0]

    def _build_ui(self) -> None:
        self._configure_ttk_styles()

        wrapper = tk.Frame(self.root, bg=BG_PRIMARY)
        wrapper.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        # Header
        header = tk.Frame(wrapper, bg=BG_PRIMARY)
        header.pack(fill=tk.X, pady=(0, 8))

        left_h = tk.Frame(header, bg=BG_PRIMARY)
        left_h.pack(side=tk.LEFT, fill=tk.X, expand=True)

        title_row = tk.Frame(left_h, bg=BG_PRIMARY)
        title_row.pack(anchor=tk.W)
        tk.Label(
            title_row,
            text="✦",
            font=("Segoe UI Symbol", 14, "bold"),
            fg="#60A5FA",
            bg=BG_PRIMARY,
        ).pack(side=tk.LEFT, padx=(0, 5))
        tk.Label(
            title_row,
            text="Visual Quiz Assistant",
            font=FONT_TITLE,
            fg=TEXT_PRIMARY,
            bg=BG_PRIMARY,
        ).pack(side=tk.LEFT)

        self.lbl_status = tk.Label(
            left_h,
            textvariable=self.var_status,
            font=FONT_MAIN,
            fg="#60A5FA",
            bg=BG_PRIMARY,
        )
        self.lbl_status.pack(anchor=tk.W, pady=(2, 0))

        right_h = tk.Frame(header, bg=BG_PRIMARY)
        right_h.pack(side=tk.RIGHT)

        self.lbl_ollama = tk.Label(
            right_h,
            textvariable=self.var_ollama_badge,
            font=("Segoe UI", 8, "bold"),
            fg=TEXT_MUTED,
            bg=BG_CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=8,
            pady=3,
        )
        self.lbl_ollama.pack(anchor=tk.E)

        ollama_btns = tk.Frame(right_h, bg=BG_PRIMARY)
        ollama_btns.pack(anchor=tk.E, pady=(4, 0))
        _make_flat_button(
            ollama_btns,
            text="Bật Ollama",
            command=self.start_ollama_async,
            fg="#60A5FA",
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=2,
        ).pack(side=tk.LEFT, padx=(0, 3))
        _make_flat_button(
            ollama_btns,
            text="Xả RAM AI",
            command=self.unload_ollama_async,
            fg="#FBBF24",
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=2,
        ).pack(side=tk.LEFT, padx=(0, 3))
        _make_flat_button(
            ollama_btns,
            text="Kiểm tra",
            command=self.check_ollama_async,
            font=("Segoe UI", 8),
            padx=7,
            pady=2,
        ).pack(side=tk.LEFT)

        # Segmented Tab Bar
        tab_bar = tk.Frame(
            wrapper,
            bg=BG_CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=3,
            pady=3,
        )
        tab_bar.pack(fill=tk.X, pady=(0, 8))

        for key, label in (
            ("control", "Điều khiển"),
            ("rag", "Kho tài liệu"),
            ("log", "Nhật ký & Nâng cao"),
        ):
            btn = tk.Button(
                tab_bar,
                text=label,
                command=lambda k=key: self._switch_tab(k),
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
                font=FONT_BOLD,
                pady=5,
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self._tab_buttons[key] = btn

        self.tab_host = tk.Frame(wrapper, bg=BG_PRIMARY)
        self.tab_host.pack(fill=tk.BOTH, expand=True)

        self._tab_frames["control"] = tk.Frame(self.tab_host, bg=BG_PRIMARY)
        self._tab_frames["rag"] = tk.Frame(self.tab_host, bg=BG_PRIMARY)
        self._tab_frames["log"] = tk.Frame(self.tab_host, bg=BG_PRIMARY)

        self._build_control_tab(self._tab_frames["control"])
        self._build_rag_tab(self._tab_frames["rag"])
        self._build_log_tab(self._tab_frames["log"])
        self._switch_tab("control")

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background=BTN_NEUTRAL,
            foreground=TEXT_PRIMARY,
            arrowcolor=TEXT_PRIMARY,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            selectbackground=GOOGLE_BLUE,
            selectforeground="#FFFFFF",
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", TEXT_PRIMARY)],
        )

    def _switch_tab(self, key: str) -> None:
        self._active_tab = key
        for k, frame in self._tab_frames.items():
            if k == key:
                frame.pack(fill=tk.BOTH, expand=True)
            else:
                frame.pack_forget()
        for k, btn in self._tab_buttons.items():
            if k == key:
                btn.configure(
                    bg=GOOGLE_BLUE,
                    fg="#FFFFFF",
                    activebackground=GOOGLE_BLUE_HOVER,
                    activeforeground="#FFFFFF",
                )
            else:
                btn.configure(
                    bg=BG_CARD,
                    fg=TEXT_MUTED,
                    activebackground=BTN_NEUTRAL,
                    activeforeground=TEXT_PRIMARY,
                )

    def _make_card(self, parent: tk.Misc, title: str, expand: bool = False) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=11,
            pady=7,
        )
        card.pack(fill=tk.BOTH if expand else tk.X, expand=expand, pady=(0, 7))
        tk.Label(
            card,
            text=title,
            font=FONT_BOLD,
            fg="#60A5FA",
            bg=BG_CARD,
        ).pack(anchor=tk.W, pady=(0, 5))
        return card

    def _make_entry(
        self,
        parent: tk.Misc,
        var: tk.StringVar | None = None,
        width: int = 18,
    ) -> tk.Entry:
        kwargs: dict[str, Any] = {
            "width": width,
            "bg": BG_INPUT,
            "fg": TEXT_PRIMARY,
            "insertbackground": TEXT_PRIMARY,
            "relief": tk.FLAT,
            "bd": 4,
            "highlightbackground": BORDER,
            "highlightthickness": 1,
            "font": FONT_MAIN,
        }
        if var is not None:
            kwargs["textvariable"] = var
        return tk.Entry(parent, **kwargs)

    def _build_control_tab(self, parent: tk.Frame) -> None:
        # 1. Screen & Region + Full-Screen option
        region_card = self._make_card(parent, "1. Màn hình & Vùng quét (Hỗ trợ Toàn màn hình)")
        mon_row = tk.Frame(region_card, bg=BG_CARD)
        mon_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(mon_row, text="Màn:", font=FONT_MAIN, fg=TEXT_MUTED, bg=BG_CARD).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self.cmb_monitor = ttk.Combobox(
            mon_row,
            textvariable=self.var_monitor_choice,
            values=[m.label() for m in self.monitors],
            style="Dark.TCombobox",
            state="readonly",
            font=("Segoe UI", 8),
        )
        self.cmb_monitor.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        _make_flat_button(
            mon_row,
            text="Làm mới",
            command=self.refresh_monitors,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
            padx=8,
            pady=3,
        ).pack(side=tk.RIGHT)

        btn_row = tk.Frame(region_card, bg=BG_CARD)
        btn_row.pack(fill=tk.X)
        self.btn_select_region = _make_flat_button(
            btn_row,
            text="Chọn vùng",
            command=self.open_region_selector,
            bg=GOOGLE_BLUE,
            hover_bg=GOOGLE_BLUE_HOVER,
            fg="#FFFFFF",
            pady=6,
        )
        self.btn_select_region.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.btn_fullscreen = _make_flat_button(
            btn_row,
            text="Toàn màn hình",
            command=self.select_fullscreen_region,
            bg=GOOGLE_BLUE_DEEP,
            hover_bg=GOOGLE_BLUE_HOVER,
            fg="#FFFFFF",
            pady=6,
        )
        self.btn_fullscreen.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.btn_scan_once = _make_flat_button(
            btn_row,
            text="Quét 1 lần (F9)",
            command=self.scan_once_async,
            pady=6,
            padx=10,
        )
        self.btn_scan_once.pack(side=tk.LEFT)

        tk.Label(
            region_card,
            textvariable=self.var_region,
            font=FONT_MONO,
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(anchor=tk.W, pady=(5, 0))

        # 2. Settings + Scan Mode + Safety Guardrails
        cfg_card = self._make_card(parent, "2. Chế độ giải, Rào an toàn & AI")
        top_cfg = tk.Frame(cfg_card, bg=BG_CARD)
        top_cfg.pack(fill=tk.X, pady=(0, 6))
        top_cfg.columnconfigure(1, weight=1)

        tk.Label(top_cfg, text="Model:", font=FONT_MAIN, fg=TEXT_MUTED, bg=BG_CARD).grid(
            row=0, column=0, sticky=tk.W, padx=(0, 6), pady=2
        )
        self.cmb_model = ttk.Combobox(
            top_cfg,
            textvariable=self.var_model,
            values=[DEFAULT_MODEL],
            style="Dark.TCombobox",
            font=FONT_MAIN,
        )
        self.cmb_model.grid(row=0, column=1, sticky=tk.EW, padx=(0, 8), pady=2)

        tk.Label(top_cfg, text="Chu kỳ (s):", font=FONT_MAIN, fg=TEXT_MUTED, bg=BG_CARD).grid(
            row=0, column=2, sticky=tk.W, padx=(0, 5), pady=2
        )
        self._make_entry(top_cfg, self.var_interval, width=5).grid(row=0, column=3, sticky=tk.E, pady=2)

        tk.Label(top_cfg, text="Chế độ:", font=FONT_MAIN, fg=TEXT_MUTED, bg=BG_CARD).grid(
            row=1, column=0, sticky=tk.W, padx=(0, 6), pady=2
        )
        ttk.Combobox(
            top_cfg,
            textvariable=self.var_scan_mode,
            values=SCAN_MODES,
            style="Dark.TCombobox",
            state="readonly",
            font=("Segoe UI", 8),
        ).grid(row=1, column=1, sticky=tk.EW, padx=(0, 8), pady=2)

        tk.Label(top_cfg, text="Tin cậy:", font=FONT_MAIN, fg=TEXT_MUTED, bg=BG_CARD).grid(
            row=1, column=2, sticky=tk.W, padx=(0, 5), pady=2
        )
        ttk.Combobox(
            top_cfg,
            textvariable=self.var_min_conf,
            values=CONFIDENCE_THRESHOLDS,
            style="Dark.TCombobox",
            state="readonly",
            width=10,
            font=("Segoe UI", 8),
        ).grid(row=1, column=3, sticky=tk.E, pady=2)

        sw_grid = tk.Frame(cfg_card, bg=BG_CARD)
        sw_grid.pack(fill=tk.X)
        sw_grid.columnconfigure(0, weight=1)
        sw_grid.columnconfigure(1, weight=1)

        switches = [
            ("Tự động Click đáp án", self.var_auto_click, self._on_auto_click_toggle, 0, 0),
            ("Viền xanh Google Lens", self.var_glow_border, self._on_glow_toggle, 0, 1),
            ("Tra cứu Online (Web RAG)", self.var_use_rag, self._on_web_rag_toggle, 1, 0),
            ("Kho tài liệu nội bộ", self.var_use_local_rag, None, 1, 1),
            ("Ưu tiên Kho (bỏ qua Web)", self.var_prefer_local_kb, None, 2, 0),
            ("Hiện đoạn trích dẫn", self.var_show_excerpts, None, 2, 1),
            ("Chế độ Vision", self.var_use_vision, None, 3, 0),
            ("Bỏ qua câu đã tích sẵn", self.var_skip_answered, None, 3, 1),
            ("Tự cuộn trang (nhiều câu)", self.var_auto_scroll, None, 4, 0),
            ("Tự copy Tự luận", self.var_auto_copy_essay, None, 4, 1),
            ("Ẩn app khỏi ảnh chụp", self.var_exclude_capture, self._apply_capture_exclusion, 5, 0),
            ("Lọc dấu hiệu câu hỏi", self.var_signal_filter, None, 5, 1),
            ("Phím tắt F8/F9/F10", self.var_hotkeys, self._on_hotkey_toggle, 6, 0),
            ("Luôn nổi trên cùng", self.var_topmost, self._apply_topmost, 6, 1),
            ("Tự bấm Gửi & Continue (ô đỏ)", self.var_auto_submit_continue, self._on_auto_submit_continue_toggle, 7, 0),
            ("Tự chuyển tab & Trang sau", self.var_auto_next_lesson, self._on_auto_next_lesson_toggle, 7, 1),
        ]
        for label, var, cmd, r, c in switches:
            ModernSwitch(sw_grid, text=label, variable=var, command=cmd, bg=BG_CARD).grid(
                row=r, column=c, sticky=tk.W, pady=1
            )

        # Primary Start/Stop Action Bar
        action_row = tk.Frame(parent, bg=BG_PRIMARY)
        action_row.pack(fill=tk.X, pady=(0, 7))

        self.btn_toggle_monitor = _make_flat_button(
            action_row,
            text="▶  Bắt đầu theo dõi (F8)",
            command=self.toggle_monitoring,
            bg=GOOGLE_GREEN,
            hover_bg=GOOGLE_GREEN_HOVER,
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            pady=8,
        )
        self.btn_toggle_monitor.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        _make_flat_button(
            action_row,
            text="Reset lịch sử",
            command=self.reset_dedup,
            pady=8,
            padx=12,
        ).pack(side=tk.LEFT)

        # 3. Result & Essay Card
        res_card = self._make_card(parent, "3. Kết quả AI (Trắc nghiệm & Tự luận)", expand=True)
        res_card.bind("<Configure>", self._on_result_card_configure)

        self._make_kv_row(res_card, "Câu hỏi:", self.var_question, TEXT_PRIMARY)
        self._make_kv_row(res_card, "Phân loại:", self.var_meta, "#60A5FA")
        self._make_kv_row(res_card, "Thao tác:", self.var_click_info, TEXT_MUTED)

        ans_header = tk.Frame(res_card, bg=BG_CARD)
        ans_header.pack(fill=tk.X, pady=(4, 3))
        tk.Label(
            ans_header,
            text="Đáp án / Bài làm gợi ý:",
            font=FONT_BOLD,
            fg="#4ADE80",
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        _make_flat_button(
            ans_header,
            text="Copy đáp án",
            command=self.copy_last_answer,
            fg="#93C5FD",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
        ).pack(side=tk.RIGHT)

        ans_wrap = tk.Frame(res_card, bg=BG_CONSOLE, highlightbackground=BORDER, highlightthickness=1)
        ans_wrap.pack(fill=tk.BOTH, expand=True)
        self.txt_answer = tk.Text(
            ans_wrap,
            height=5,
            bg=BG_CONSOLE,
            fg="#E2E8F0",
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=FONT_MAIN,
            wrap=tk.WORD,
            state=tk.DISABLED,
            padx=7,
            pady=5,
        )
        ans_scroll = tk.Scrollbar(ans_wrap, command=self.txt_answer.yview)
        self.txt_answer.configure(yscrollcommand=ans_scroll.set)
        ans_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_answer.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.txt_answer.tag_config("ans_main", foreground="#4ADE80", font=("Segoe UI", 10, "bold"))
        self.txt_answer.tag_config("ans_essay", foreground="#E2E8F0", font=("Segoe UI", 9))
        self.txt_answer.tag_config("ans_reason", foreground=TEXT_MUTED, font=("Segoe UI", 8))
        self.txt_answer.tag_config("ans_cite_hdr", foreground="#60A5FA", font=("Segoe UI", 8, "bold"))
        self.txt_answer.tag_config("ans_cite_body", foreground="#CBD5E1", font=("Segoe UI", 8))

    def _on_result_card_configure(self, event: tk.Event) -> None:
        target_wrap = max(240, int(event.width) - 110)
        if abs(target_wrap - self._last_wrap_width) < 16:
            return
        self._last_wrap_width = target_wrap
        if self._wrap_after_id is not None:
            try:
                self.root.after_cancel(self._wrap_after_id)
            except Exception:
                pass
        self._wrap_after_id = self.root.after(70, self._apply_debounced_wraplength)

    def _apply_debounced_wraplength(self) -> None:
        self._wrap_after_id = None
        for lbl in self._wrap_labels:
            try:
                if lbl.winfo_exists():
                    lbl.configure(wraplength=self._last_wrap_width)
            except Exception:
                pass

    def _build_rag_tab(self, parent: tk.Frame) -> None:
        kb_card = self._make_card(parent, "Kho tài liệu ôn thi cục bộ (PDF • TXT • MD • DOCX)")
        tk.Label(
            kb_card,
            textvariable=self.var_kb_summary,
            font=FONT_BOLD,
            fg="#4ADE80",
            bg=BG_CARD,
        ).pack(anchor=tk.W, pady=(0, 8))

        btn_bar = tk.Frame(kb_card, bg=BG_CARD)
        btn_bar.pack(fill=tk.X, pady=(0, 8))
        _make_flat_button(
            btn_bar,
            text="+ Thêm tệp",
            command=self.add_kb_files,
            bg=GOOGLE_BLUE,
            hover_bg=GOOGLE_BLUE_HOVER,
            fg="#FFFFFF",
            pady=6,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        _make_flat_button(
            btn_bar,
            text="+ Nạp thư mục",
            command=self.add_kb_folder,
            pady=6,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        _make_flat_button(
            btn_bar,
            text="Xóa kho",
            command=self.clear_kb,
            bg="#3B1F2B",
            hover_bg="#5B2336",
            fg="#FDA4AF",
            font=FONT_MAIN,
            pady=6,
            padx=12,
        ).pack(side=tk.LEFT)

        kb_box_wrap = tk.Frame(
            kb_card, bg=BG_CONSOLE, highlightbackground=BORDER, highlightthickness=1
        )
        kb_box_wrap.pack(fill=tk.X)
        self.txt_kb_files = tk.Text(
            kb_box_wrap,
            height=7,
            bg=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=FONT_MONO,
            wrap=tk.WORD,
            state=tk.DISABLED,
            padx=6,
            pady=6,
        )
        kb_scroll = tk.Scrollbar(kb_box_wrap, command=self.txt_kb_files.yview)
        self.txt_kb_files.configure(yscrollcommand=kb_scroll.set)
        kb_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_kb_files.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        test_card = self._make_card(parent, "Kiểm tra tìm kiếm trong kho tài liệu", expand=True)
        q_row = tk.Frame(test_card, bg=BG_CARD)
        q_row.pack(fill=tk.X, pady=(0, 8))
        self.ent_kb_query = self._make_entry(q_row)
        self.ent_kb_query.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.ent_kb_query.bind("<Return>", lambda _e: self.test_kb_search())
        _make_flat_button(
            q_row,
            text="Tìm thử",
            command=self.test_kb_search,
            bg=GOOGLE_BLUE,
            hover_bg=GOOGLE_BLUE_HOVER,
            fg="#FFFFFF",
            padx=14,
            pady=5,
        ).pack(side=tk.LEFT)

        prev_wrap = tk.Frame(
            test_card, bg=BG_CONSOLE, highlightbackground=BORDER, highlightthickness=1
        )
        prev_wrap.pack(fill=tk.BOTH, expand=True)
        self.txt_kb_preview = tk.Text(
            prev_wrap,
            bg=BG_CONSOLE,
            fg=TEXT_MUTED,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=FONT_MAIN,
            wrap=tk.WORD,
            state=tk.DISABLED,
            padx=6,
            pady=6,
        )
        prev_scroll = tk.Scrollbar(prev_wrap, command=self.txt_kb_preview.yview)
        self.txt_kb_preview.configure(yscrollcommand=prev_scroll.set)
        prev_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_kb_preview.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def _build_log_tab(self, parent: tk.Frame) -> None:
        adv_card = self._make_card(parent, "Kết nối nâng cao & Rào an toàn")
        grid = tk.Frame(adv_card, bg=BG_CARD)
        grid.pack(fill=tk.X)
        grid.columnconfigure(1, weight=1)

        tk.Label(grid, text="Ollama URL:", font=FONT_MAIN, fg=TEXT_MUTED, bg=BG_CARD).grid(
            row=0, column=0, sticky=tk.W, pady=3, padx=(0, 8)
        )
        self._make_entry(grid, self.var_ollama_url).grid(row=0, column=1, sticky=tk.EW, pady=3)

        tk.Label(grid, text="SearXNG URL:", font=FONT_MAIN, fg=TEXT_MUTED, bg=BG_CARD).grid(
            row=1, column=0, sticky=tk.W, pady=3, padx=(0, 8)
        )
        self.ent_searxng = self._make_entry(grid)
        self.ent_searxng.grid(row=1, column=1, sticky=tk.EW, pady=3)

        ModernSwitch(
            adv_card,
            text="Siêu tiết kiệm RAM (xả model AI ngay sau khi giải xong)",
            variable=self.var_low_ram,
            bg=BG_CARD,
        ).pack(anchor=tk.W, pady=(6, 2))
        ModernSwitch(
            adv_card,
            text="Tự xả RAM AI (llama-server) khi đóng ứng dụng",
            variable=self.var_unload_on_exit,
            bg=BG_CARD,
        ).pack(anchor=tk.W, pady=(2, 0))

        tk.Label(
            adv_card,
            text=(
                "Rào an toàn tự động: Chặn bấm 'Nộp bài'/'Bắt đầu'/'Tiếp theo' • "
                "Bỏ qua câu bị cắt mép dưới • Không click khi Tin cậy Thấp\n"
                "Phím tắt: F8 Bắt đầu/Dừng  •  F9 Quét 1 lần  •  F10 Dừng khẩn cấp  •  Góc màn hình: FAILSAFE"
            ),
            font=("Segoe UI", 8),
            fg="#93C5FD",
            bg=BG_CARD,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(6, 0))

        log_card = self._make_card(parent, "Nhật ký hoạt động trực tiếp", expand=True)
        top_log = tk.Frame(log_card, bg=BG_CARD)
        top_log.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            top_log,
            text="Khóa 2 nhịp (>=85%) • Chống lặp theo từng câu • Viền xanh Google Lens",
            font=("Segoe UI", 8),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(side=tk.LEFT)
        _make_flat_button(
            top_log,
            text="Xóa log",
            command=self.clear_log,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
            padx=8,
            pady=2,
        ).pack(side=tk.RIGHT)

        log_wrap = tk.Frame(
            log_card, bg=BG_CONSOLE, highlightbackground=BORDER, highlightthickness=1
        )
        log_wrap.pack(fill=tk.BOTH, expand=True)
        self.txt_log = tk.Text(
            log_wrap,
            bg=BG_CONSOLE,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=FONT_MONO,
            wrap=tk.WORD,
            state=tk.DISABLED,
            padx=6,
            pady=6,
        )
        log_scroll = tk.Scrollbar(log_wrap, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.txt_log.tag_config("info", foreground=TEXT_PRIMARY)
        self.txt_log.tag_config("muted", foreground=TEXT_MUTED)
        self.txt_log.tag_config("success", foreground="#4ADE80")
        self.txt_log.tag_config("warn", foreground=GOOGLE_YELLOW)
        self.txt_log.tag_config("error", foreground="#FB7185")
        self.txt_log.tag_config("accent", foreground="#60A5FA")

    def _make_kv_row(
        self,
        parent: tk.Misc,
        label: str,
        var: tk.StringVar,
        value_color: str,
        bold: bool = False,
        size: int = 9,
    ) -> None:
        row = tk.Frame(parent, bg=BG_CARD)
        row.pack(fill=tk.X, pady=1)
        tk.Label(
            row,
            text=label,
            width=9,
            anchor=tk.NW,
            font=FONT_MAIN,
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(side=tk.LEFT, anchor=tk.NW)
        val_lbl = tk.Label(
            row,
            textvariable=var,
            anchor=tk.W,
            justify=tk.LEFT,
            wraplength=self._last_wrap_width,
            font=("Segoe UI", size, "bold" if bold else "normal"),
            fg=value_color,
            bg=BG_CARD,
        )
        val_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._wrap_labels.append(val_lbl)

    # --- Clipboard & KB ---
    def _set_clipboard(self, text: str) -> None:
        if not text:
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.root.update_idletasks()
        except Exception:
            pass

    def copy_last_answer(self) -> None:
        if not self._last_answer_plain:
            self._log("Chưa có đáp án nào để sao chép.", "muted")
            return
        self._set_clipboard(self._last_answer_plain)
        self._log("Đã sao chép đáp án vào Clipboard (bấm Ctrl+V để dán).", "success")

    def _refresh_kb_view(self) -> None:
        self.var_kb_summary.set(self._format_kb_summary())
        sources = self.local_kb.list_sources()
        self.txt_kb_files.configure(state=tk.NORMAL)
        self.txt_kb_files.delete("1.0", tk.END)
        if not sources:
            self.txt_kb_files.insert(
                tk.END,
                "Chưa có tài liệu nào.\nBấm '+ Thêm tệp' hoặc '+ Nạp thư mục' để nạp giáo trình/đề cương PDF, TXT, MD, DOCX.",
            )
        else:
            for name, count in sources:
                self.txt_kb_files.insert(tk.END, f"• {name}  ({count} đoạn)\n")
        self.txt_kb_files.configure(state=tk.DISABLED)

    def add_kb_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Chọn tài liệu ôn thi (PDF, TXT, MD, DOCX)",
            filetypes=[("Tài liệu hỗ trợ", "*.pdf *.txt *.md *.docx"), ("Tất cả tệp", "*.*")],
        )
        if not paths:
            return

        def worker() -> None:
            for p in paths:
                try:
                    name, count = self.local_kb.add_file(p)
                    self._enqueue("log", (f"Đã nạp tài liệu '{name}' ({count} đoạn).", "success"))
                except Exception as exc:
                    self._enqueue("log", (f"Lỗi nạp '{Path(p).name}': {exc}", "error"))
            self._enqueue("kb_updated", None)

        threading.Thread(target=worker, daemon=True).start()

    def add_kb_folder(self) -> None:
        folder = filedialog.askdirectory(title="Chọn thư mục chứa tài liệu ôn thi")
        if not folder:
            return

        def worker() -> None:
            added = self.local_kb.add_folder(folder)
            self._enqueue(
                "log",
                (f"Đã nạp {len(added)} tệp từ thư mục '{Path(folder).name}'.", "success"),
            )
            self._enqueue("kb_updated", None)

        threading.Thread(target=worker, daemon=True).start()

    def clear_kb(self) -> None:
        self.local_kb.clear()
        self._refresh_kb_view()
        self._log("Đã xóa toàn bộ kho tài liệu nội bộ.", "warn")

    def test_kb_search(self) -> None:
        query = self.ent_kb_query.get().strip()
        results = self.local_kb.search(query, top_k=3) if query else []
        self.txt_kb_preview.configure(state=tk.NORMAL)
        self.txt_kb_preview.delete("1.0", tk.END)
        if not query:
            self.txt_kb_preview.insert(tk.END, "Hãy nhập từ khóa câu hỏi để kiểm tra.")
        elif not results:
            self.txt_kb_preview.insert(tk.END, "Không tìm thấy đoạn văn bản nào khớp trong kho tài liệu.")
        else:
            for idx, item in enumerate(results, start=1):
                self.txt_kb_preview.insert(
                    tk.END,
                    f"[{idx}] {item['title']} (điểm: {item['score']})\n{item['snippet']}\n\n",
                )
        self.txt_kb_preview.configure(state=tk.DISABLED)

    # --- Window / Glow / Hotkey controls ---
    def _apply_topmost(self) -> None:
        try:
            self.root.attributes("-topmost", bool(self.var_topmost.get()))
        except Exception:
            pass

    def _apply_capture_exclusion(self) -> None:
        try:
            self.root.update_idletasks()
            hwnd = get_toplevel_hwnd(self.root.winfo_id())
            set_window_capture_excluded(hwnd, bool(self.var_exclude_capture.get()))
        except Exception:
            pass

    def _on_auto_click_toggle(self) -> None:
        if bool(self.var_auto_click.get()):
            self._log("Đã BẬT tự động click đáp án.", "accent")
        else:
            self._log("Đã TẮT tự động click — chuyển sang chế độ chỉ xem & đọc trích dẫn.", "warn")

    def _on_auto_submit_continue_toggle(self) -> None:
        if bool(self.var_auto_submit_continue.get()):
            self._log(
                "Đã BẬT tùy chọn: sau khi chọn đáp án, nếu thấy nút 'Gửi' màu đỏ sẽ tự bấm -> "
                "nếu báo trả lời đúng sẽ bấm nút 'CONTINUE' màu đỏ.",
                "accent",
            )
        else:
            self._log("Đã TẮT tùy chọn tự bấm 'Gửi' & 'CONTINUE' (màu đỏ).", "muted")

    def _on_auto_next_lesson_toggle(self) -> None:
        if bool(self.var_auto_next_lesson.get()):
            if self.is_monitoring:
                self.lesson_nav.awaiting_play_after_nav = True
            self._log(
                "Đã BẬT Tự chuyển tab & Trang sau: tự click phát video đang tạm dừng, hết video -> tab ✎ kế tiếp -> hết ✎ chọn cuộn phim cuối bên phải -> nhấn 'Trang sau >' (khuyên dùng Toàn màn hình).",
                "accent",
            )
        else:
            self.lesson_nav.reset()
            self._log("Đã TẮT hoàn toàn tự chuyển tab / Trang sau / phát video.", "muted")

    def _on_web_rag_toggle(self) -> None:
        if bool(self.var_use_rag.get()):
            self._log("Đã BẬT tra cứu Online (Web RAG).", "accent")
        else:
            self._log("Đã TẮT tra cứu Online — Local AI sẽ tự trả lời (ưu tiên Kho tài liệu nội bộ nếu bật).", "muted")

    def _on_hotkey_toggle(self) -> None:
        if bool(self.var_hotkeys.get()):
            ok, msg = self.hotkey_manager.start()
            if not ok:
                self.var_hotkeys.set(False)
            self._log(msg, "accent" if ok else "warn")
        else:
            self.hotkey_manager.stop()
            self._log("Đã tắt phím tắt toàn cục F8/F9/F10.", "muted")

    def _cancel_temp_glow_timer(self) -> None:
        if self._temp_glow_after_id is not None:
            try:
                self.root.after_cancel(self._temp_glow_after_id)
            except Exception:
                pass
            self._temp_glow_after_id = None

    def _show_glow(self, state: str = "monitoring", pill_text: str | None = None) -> None:
        if not bool(self.var_glow_border.get()) or self.region is None:
            return
        self._cancel_temp_glow_timer()
        mon = find_monitor_for_rect(
            self.region.left,
            self.region.top,
            self.region.width,
            self.region.height,
            self.monitors,
        )
        if mon is not None:
            self.active_monitor = mon
            self.border_overlay.show(
                mon,
                region=self.region,
                state=state,  # type: ignore[arg-type]
                pill_text=pill_text,
            )

    def _set_glow_state(
        self,
        state: str,
        flash_seconds: float = 0.0,
        auto_hide_after: float = 0.0,
        pill_text: str | None = None,
    ) -> None:
        if not bool(self.var_glow_border.get()):
            return
        if not self.border_overlay.is_visible:
            self._show_glow(state=state, pill_text=pill_text)
        else:
            self.border_overlay.set_state(
                state,  # type: ignore[arg-type]
                flash_seconds=flash_seconds,
                pill_text=pill_text,
            )

        if auto_hide_after > 0.0 and not self.is_monitoring:
            self._cancel_temp_glow_timer()
            self._temp_glow_after_id = self.root.after(
                int(auto_hide_after * 1000),
                lambda: self.border_overlay.hide() if not self.is_monitoring else None,
            )

    def _on_glow_toggle(self) -> None:
        if bool(self.var_glow_border.get()):
            if self.is_monitoring and self.region is not None:
                self._show_glow(state="monitoring")
        else:
            self._cancel_temp_glow_timer()
            self.border_overlay.hide()

    def refresh_monitors(self) -> None:
        self.monitors = enumerate_monitors()
        labels = [m.label() for m in self.monitors]
        self.cmb_monitor["values"] = labels
        if labels and self.var_monitor_choice.get() not in labels:
            self.var_monitor_choice.set(labels[0])
        self._log("Đã cập nhật màn hình: " + " | ".join(labels), "accent")

    def select_fullscreen_region(self) -> None:
        """Select the entire chosen monitor as the capture region in 1 click."""
        if self.is_monitoring:
            self._log("Hãy dừng theo dõi trước khi đổi vùng quét.", "warn")
            return
        self.monitors = enumerate_monitors()
        mon = self._get_selected_monitor()
        if mon is None:
            self._log("Không tìm thấy màn hình nào.", "error")
            return

        sx, sy, sw, sh = compute_fullscreen_safe_region(mon)
        self.region = Region(left=sx, top=sy, width=sw, height=sh)
        self.active_monitor = mon
        self.stability_tracker.reset()
        self.scroll_calibrator.reset()
        self._last_scroll_anchor = None
        self.var_region.set(f"[TOÀN MÀN HÌNH AN TOÀN] {mon.label()} • ({sx}, {sy}, {sw}×{sh})")
        self.var_status.set("Sẵn sàng theo dõi Toàn màn hình an toàn (nhấn F8)")
        self.lbl_status.configure(fg="#4ADE80")
        self._log(
            f"Đã chọn Toàn màn hình an toàn: {mon.label()} -> ({sx}, {sy}, {sw}×{sh}), "
            "tự chừa thanh tab trình duyệt & Taskbar.",
            "success",
        )

    def _log(self, message: str, level: str = "info") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, f"[{ts}] {message}\n", level)
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _enqueue(self, event_type: str, payload: Any) -> None:
        self.ui_queue.put((event_type, payload))

    def _process_ui_queue(self) -> None:
        try:
            while True:
                event_type, payload = self.ui_queue.get_nowait()
                if event_type == "log":
                    msg, level = payload
                    self._log(msg, level)
                elif event_type == "status":
                    text, color = payload
                    self.var_status.set(text)
                    self.lbl_status.configure(fg=color)
                elif event_type == "ollama":
                    ok, badge_text, log_msg, models, auto_model = payload
                    self.var_ollama_badge.set(badge_text)
                    self.lbl_ollama.configure(fg="#4ADE80" if ok else "#FB7185")
                    if models:
                        self.cmb_model["values"] = models
                    if auto_model:
                        self.var_model.set(auto_model)
                        self.ai_solver.configure(self.var_ollama_url.get(), auto_model)
                    if log_msg:
                        self._log(log_msg, "success" if ok else "warn")
                elif event_type == "result":
                    self._render_result(payload)
                elif event_type == "clipboard":
                    self._set_clipboard(payload)
                elif event_type == "glow":
                    state, flash_s, auto_hide_s, pill_text = payload
                    self._set_glow_state(
                        state,
                        flash_seconds=flash_s,
                        auto_hide_after=auto_hide_s,
                        pill_text=pill_text,
                    )
                elif event_type == "kb_updated":
                    self._refresh_kb_view()
                elif event_type == "hotkey":
                    self._handle_hotkey(payload)
                elif event_type == "stopped":
                    self._on_monitoring_stopped()
        except queue.Empty:
            pass

        if self.root.winfo_exists():
            self.root.after(80, self._process_ui_queue)

    def _handle_hotkey(self, action: str) -> None:
        if action == "toggle":
            self._log("[Phím tắt F8] Chuyển trạng thái theo dõi.", "accent")
            self.toggle_monitoring()
        elif action == "scan_once":
            self._log("[Phím tắt F9] Quét & Giải 1 lần.", "accent")
            self.scan_once_async()
        elif action == "emergency_stop":
            self._log("[Phím tắt F10] DỪNG KHẨN CẤP!", "error")
            self.stop_event.set()
            self.border_overlay.hide()
            if self.is_monitoring:
                self._on_monitoring_stopped()

    def _render_result(self, data: dict[str, Any]) -> None:
        q_type = data.get("question_type") or "single_choice"
        type_names = {
            "single_choice": "Trắc nghiệm (1 đáp án)",
            "multi_choice": "Trắc nghiệm (Nhiều đáp án)",
            "true_false": "Đúng / Sai",
            "essay": "Tự luận / Trả lời ngắn",
        }
        self.var_question.set(data.get("question") or "—")
        conf = data.get("confidence") or "—"
        rag_src = data.get("rag_summary") or "AI nội bộ"
        self.var_meta.set(f"{type_names.get(q_type, q_type)}  •  Tin cậy: {conf}  •  {rag_src}")
        self.var_click_info.set(data.get("click_info") or "—")

        letter = data.get("answer_letter") or ""
        ans_text = data.get("answer_text") or "—"
        reason = data.get("reason") or ""
        display_ans = f"{letter}. {ans_text}" if letter else ans_text
        self._last_answer_plain = ans_text if q_type == "essay" else display_ans

        self.txt_answer.configure(state=tk.NORMAL)
        self.txt_answer.delete("1.0", tk.END)
        self.txt_answer.insert(
            tk.END,
            display_ans + "\n",
            "ans_essay" if q_type == "essay" else "ans_main",
        )
        if reason:
            self.txt_answer.insert(tk.END, f"\nGiải thích: {reason}\n", "ans_reason")

        if bool(self.var_show_excerpts.get()):
            local_ex = data.get("local_excerpts") or []
            web_ex = data.get("web_excerpts") or []
            if local_ex:
                self.txt_answer.insert(tk.END, "\nTrích dẫn liên quan (Kho tài liệu):\n", "ans_cite_hdr")
                for ex in local_ex[:2]:
                    title = ex.get("title") or "Tài liệu"
                    snip = (ex.get("snippet") or "").strip()
                    if snip:
                        self.txt_answer.insert(tk.END, f"• {title}: {snip}\n", "ans_cite_body")
            elif web_ex:
                self.txt_answer.insert(tk.END, "\nTrích dẫn liên quan (Web):\n", "ans_cite_hdr")
                for ex in web_ex[:2]:
                    title = ex.get("title") or "Web"
                    snip = (ex.get("snippet") or "").strip()
                    if snip:
                        self.txt_answer.insert(tk.END, f"• {title}: {snip}\n", "ans_cite_body")

        self.txt_answer.configure(state=tk.DISABLED)

    def clear_log(self) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def reset_dedup(self) -> None:
        self.stability_tracker.reset()
        self.scroll_calibrator.reset()
        self.lesson_nav.reset()
        self._pre_scroll_text = ""
        self._last_scroll_anchor = None
        self._log("Đã reset lịch sử câu hỏi đã giải, hiệu chuẩn cuộn, chuyển bài & bộ nhớ 2 nhịp.", "accent")

    def start_ollama_async(self) -> None:
        base_url = self.var_ollama_url.get()
        self._log("Đang khởi chạy Ollama local (ollama serve)...", "accent")
        self.var_ollama_badge.set("Ollama: Đang bật...")
        self.lbl_ollama.configure(fg=GOOGLE_YELLOW)

        def worker() -> None:
            ok, msg = start_ollama_server(base_url=base_url, wait_seconds=10.0)
            self._enqueue("log", (msg, "success" if ok else "error"))
            if ok:
                self.check_ollama_async()
            else:
                self._enqueue("ollama", (False, "Ollama: Mất kết nối", "", [], None))

        threading.Thread(target=worker, daemon=True).start()

    def unload_ollama_async(self) -> None:
        self.ai_solver.configure(self.var_ollama_url.get(), self.var_model.get())
        self._log("Đang giải phóng model AI khỏi RAM/VRAM (keep_alive=0)...", "accent")

        def worker() -> None:
            ok, msg = self.ai_solver.unload_all_models(timeout=4.0)
            self._enqueue("log", (msg, "success" if ok else "warn"))
            if ok:
                self._enqueue("status", ("Đã xả RAM/VRAM model AI", "#4ADE80"))

        threading.Thread(target=worker, daemon=True).start()

    def check_ollama_async(self) -> None:
        self.ai_solver.configure(self.var_ollama_url.get(), self.var_model.get())

        def worker() -> None:
            ok, models, msg = self.ai_solver.check_connection()
            target_model = self.ai_solver.model
            if ok:
                if not models:
                    badge = "Ollama: Chưa có model"
                    warn_msg = "Đã kết nối Ollama nhưng chưa có model nào. Hãy chạy: ollama pull gemma3:4b"
                    self._enqueue("ollama", (False, badge, warn_msg, [], None))
                    return

                chosen, matched = pick_best_available_model(target_model, models)
                if matched:
                    badge = f"Ollama: OK ({chosen})"
                    self._enqueue("ollama", (True, badge, msg, models, chosen if chosen != target_model else None))
                else:
                    badge = f"Ollama: OK ({chosen})"
                    info_msg = (
                        f"Đã kết nối Ollama! Chưa có '{target_model}' — tự chọn model sẵn có: '{chosen}'. "
                        f"(Hiện có: {', '.join(models)})"
                    )
                    self._enqueue("ollama", (True, badge, info_msg, models, chosen))
            else:
                self._enqueue("ollama", (False, "Ollama: Mất kết nối", msg, [], None))

        threading.Thread(target=worker, daemon=True).start()

    def open_region_selector(self) -> None:
        if self.is_monitoring:
            self._log("Hãy dừng theo dõi trước khi chọn lại vùng.", "warn")
            return

        self.monitors = enumerate_monitors()
        self.cmb_monitor["values"] = [m.label() for m in self.monitors]
        self.border_overlay.hide()

        self.root.withdraw()
        self.root.update_idletasks()

        def on_selected(region: Region) -> None:
            self.region = region
            self.active_monitor = find_monitor_for_rect(
                region.left,
                region.top,
                region.width,
                region.height,
                self.monitors,
            )
            self.stability_tracker.reset()
            self.scroll_calibrator.reset()
            self._last_scroll_anchor = None
            mon_prefix = (
                f"Màn {self.active_monitor.index} ({self.active_monitor.scale_pct}%) • "
                if self.active_monitor is not None
                else ""
            )
            self.var_region.set(f"{mon_prefix}{region.format_summary()}")
            self.var_status.set("Sẵn sàng theo dõi (nhấn F8 để bắt đầu)")
            self.lbl_status.configure(fg="#4ADE80")
            self._log(f"Đã chọn vùng quét: {mon_prefix}{region.format_summary()}", "success")
            self.root.deiconify()
            self._apply_topmost()
            self._apply_capture_exclusion()

        def on_cancel() -> None:
            self._log("Đã hủy chọn vùng.", "muted")
            self.root.deiconify()
            self._apply_topmost()
            self._apply_capture_exclusion()

        self._selector_session = RegionSelectorSession(
            self.root,
            monitors=self.monitors,
            on_selected=on_selected,
            on_cancel=on_cancel,
        )

    def _get_interval(self) -> float:
        try:
            val = float(self.var_interval.get().strip())
            return max(0.5, min(30.0, val))
        except ValueError:
            return 1.0

    def _passes_confidence_guard(self, confidence: str) -> bool:
        min_req = 3 if self.var_min_conf.get() == "Chỉ Cao" else 2
        return _CONF_RANK.get(confidence, 1) >= min_req

    def toggle_monitoring(self) -> None:
        if self.is_monitoring:
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def start_monitoring(self) -> None:
        if self.region is None:
            self._log("Vui lòng chọn vùng hoặc bấm 'Toàn màn hình' trước khi bắt đầu!", "warn")
            return
        if self.is_monitoring:
            return

        self.monitors = enumerate_monitors()
        self.ai_solver.configure(self.var_ollama_url.get(), self.var_model.get())
        self.stability_tracker.reset()
        self.scroll_calibrator.reset()
        self.lesson_nav.reset()
        self._pre_scroll_text = ""
        self._last_scroll_anchor = None
        self.stop_event.clear()
        self.is_monitoring = True

        self.btn_toggle_monitor.configure(
            text="⏹  Dừng theo dõi (F8)",
            bg=GOOGLE_RED,
            activebackground=GOOGLE_RED_HOVER,
        )
        self.btn_select_region.configure(state=tk.DISABLED)
        self.btn_fullscreen.configure(state=tk.DISABLED)
        self.var_status.set("✦ Đang theo dõi vùng câu hỏi...")
        self.lbl_status.configure(fg="#60A5FA")
        self._show_glow(state="monitoring")

        mon_info = self.active_monitor.label() if self.active_monitor else "Màn hiện tại"
        self._log(
            f"Bắt đầu theo dõi mỗi {self._get_interval():.1f}s trên {mon_info} "
            f"(Chế độ: {self.var_scan_mode.get()} | Model={self.ai_solver.model}).",
            "accent",
        )

        self.worker_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.worker_thread.start()

    def stop_monitoring(self) -> None:
        if not self.is_monitoring:
            return
        self.stop_event.set()
        self._enqueue("status", ("Đang dừng...", GOOGLE_YELLOW))

    def _on_monitoring_stopped(self) -> None:
        self.is_monitoring = False
        self._cancel_temp_glow_timer()
        self.border_overlay.hide()
        self.btn_toggle_monitor.configure(
            text="▶  Bắt đầu theo dõi (F8)",
            bg=GOOGLE_GREEN,
            activebackground=GOOGLE_GREEN_HOVER,
        )
        self.btn_select_region.configure(state=tk.NORMAL)
        self.btn_fullscreen.configure(state=tk.NORMAL)
        self.var_status.set("Đã tạm dừng")
        self.lbl_status.configure(fg=TEXT_MUTED)
        self._log("Đã dừng theo dõi.", "muted")

    def scan_once_async(self) -> None:
        if self.region is None:
            self._log("Vui lòng chọn vùng hoặc bấm 'Toàn màn hình' trước khi quét!", "warn")
            return

        self.ai_solver.configure(self.var_ollama_url.get(), self.var_model.get())
        region = self.region

        def worker() -> None:
            if not self.solve_lock.acquire(blocking=False):
                self._enqueue("log", ("Đang có tác vụ quét/giải khác chạy, vui lòng đợi.", "warn"))
                return
            try:
                self._enqueue("glow", ("thinking", 0.0, 0.0, "AI đang quét màn hình..."))
                self._enqueue("status", ("✦ Đang quét OCR & giải...", "#60A5FA"))
                image, ocr_items, full_text = self.ocr_engine.scan_region(region)
                if not ocr_items:
                    self._enqueue("log", ("Quét 1 lần: Không đọc được chữ nào.", "warn"))
                    self._enqueue("glow", ("error", 1.0, 1.1, "Không đọc thấy chữ"))
                    return
                self._enqueue("log", (f"Quét 1 lần: Đọc được {len(ocr_items)} dòng OCR.", "info"))
                self._process_frame(image, ocr_items, full_text, region, one_shot=True)
            except pyautogui.FailSafeException:
                self._enqueue("glow", ("error", 1.0, 1.1, "FAILSAFE — Đã dừng!"))
                self._enqueue("log", ("ĐÃ KÍCH HOẠT FAILSAFE: Dừng thao tác chuột khẩn cấp!", "error"))
                self.stop_event.set()
            except Exception as exc:
                self._enqueue("glow", ("error", 1.0, 1.1, "Lỗi xử lý AI"))
                self._enqueue("log", (f"Lỗi quét 1 lần: {exc}", "error"))
            finally:
                self.solve_lock.release()
                if not self.is_monitoring:
                    self._enqueue("status", ("Sẵn sàng", "#4ADE80"))

        threading.Thread(target=worker, daemon=True).start()

    def _try_click_dangling_continue(
        self,
        image: Any,
        ocr_items: list[dict[str, Any]],
        full_text: str,
        region: Region,
    ) -> bool:
        """Recover and click a visible 'CONTINUE' button when 'Trả lời đúng' is already on screen."""
        if not bool(self.var_auto_submit_continue.get()) or not bool(self.var_auto_click.get()):
            return False
        if (time.monotonic() - self._last_continue_click_ts) < 2.5:
            return False

        # Step A: Check text-only feedback FIRST so hidden-text red CONTINUE still recovers
        fb_status, fb_reason = detect_answer_feedback(
            ocr_items,
            full_text,
            pre_submit_text="",
            image=None,
            region=None,
            ocr_engine=None,
        )
        cont_probe: dict[str, Any] | None = None
        cont_probe_method = ""

        # Step B: If feedback was still pending, check if CONTINUE is visible & crop full-width band above it
        if fb_status == "pending":
            cont_probe, cont_probe_method = find_continue_button(
                image, region, ocr_items, ocr_engine=None
            )
            if cont_probe is None:
                return False
            if image is not None:
                rel_cy = int(cont_probe["center_y"]) - region.top
                y1 = max(0, rel_cy - 240)
                y2 = min(image.height, rel_cy + 80)
                if image.width >= 60 and y2 - y1 >= 30:
                    crop = image.crop((0, y1, image.width, y2)).convert("RGB")
                    up = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
                    c_items, c_text = self.ocr_engine.scan_image(up)
                    fb_status, fb_reason = detect_answer_feedback(
                        c_items,
                        c_text,
                        pre_submit_text="",
                        image=crop,
                        region=Region(0, 0, crop.width, crop.height),
                        ocr_engine=self.ocr_engine,
                    )
            if fb_status != "correct":
                fb_status, fb_reason = detect_answer_feedback(
                    ocr_items,
                    full_text,
                    pre_submit_text="",
                    image=image,
                    region=region,
                    ocr_engine=self.ocr_engine,
                )

        if fb_status != "correct":
            return False

        # Step C: Locate CONTINUE via red-box crop OCR OR opposite-side red-button positional match
        fb_anchor = find_feedback_anchor(ocr_items, pre_submit_text="")
        cont_btn, cont_method = (
            (cont_probe, cont_probe_method)
            if cont_probe is not None
            else find_continue_button(
                image,
                region,
                ocr_items,
                ocr_engine=self.ocr_engine,
                feedback_anchor=fb_anchor,
            )
        )
        if cont_btn is None:
            return False

        cx, cy = self.mouse_controller.move_and_click(
            center_x=int(cont_btn["center_x"]),
            center_y=int(cont_btn["center_y"]),
            bbox=cont_btn.get("bbox"),
        )
        self._last_continue_click_ts = time.monotonic()
        self.stability_tracker.prev_text = ""
        self.stability_tracker.last_answered_text = ""
        self.lesson_nav.ended_streak = 0
        self._enqueue(
            "log",
            (f"Phát hiện 'Trả lời đúng' ({fb_reason}) -> Tự nhấn 'CONTINUE' tại ({cx}, {cy}) [{cont_method}].", "success"),
        )
        self._enqueue("glow", ("clicked", 1.0, 0.0, "✓ Đã bấm CONTINUE!"))
        self._enqueue("status", ("✓ Đã nhấn CONTINUE — chuyển tiếp...", "#4ADE80"))
        return True

    def _step_auto_lesson_navigation(
        self,
        image: Any,
        ocr_items: list[dict[str, Any]],
        region: Region,
    ) -> bool:
        """Advance Open edX unit tabs (✎ -> last 🎞 -> 'Trang sau >') and start next video."""
        if not bool(self.var_auto_next_lesson.get()) or self.stop_event.is_set():
            self.lesson_nav.reset()
            return False
        if self.lesson_nav.in_cooldown():
            return False

        joined_text = "\n".join(
            str(it.get("text", "")).strip()
            for it in (ocr_items or [])
            if str(it.get("text", "")).strip()
        )
        # Top Guardrail: Never touch Play or unit tabs if an active quiz UI is present
        # (unless we already clicked the final filmstrip tab and only need 'Trang sau >').
        if not self.lesson_nav.awaiting_next_page_after_film and has_active_quiz_ui(
            image, region, ocr_items, joined_text
        ):
            self.lesson_nav.ended_streak = 0
            self.lesson_nav.awaiting_play_after_nav = False
            return False

        # 1. After clicking the rightmost filmstrip (🎞) tab, immediately click 'Trang sau >'
        if self.lesson_nav.awaiting_next_page_after_film:
            next_btn = find_next_page_button(image, region, ocr_items)
            if next_btn is None:
                self.lesson_nav.awaiting_next_page_after_film = False
                self.lesson_nav.start_cooldown(4.0)
                self._enqueue(
                    "log",
                    ("[Chuyển bài] Không thấy nút 'Trang sau >' khả dụng (có thể đã hết bài) — tạm dừng chuyển trang.", "warn"),
                )
                return False
            nx, ny = self.mouse_controller.move_and_click(
                center_x=int(next_btn["center_x"]),
                center_y=int(next_btn["center_y"]),
                bbox=next_btn.get("bbox"),
            )
            self.lesson_nav.mark_clicked_next_page()
            self.stability_tracker.prev_text = ""
            self.stability_tracker.last_answered_text = ""
            self._enqueue(
                "log",
                (f"[Chuyển bài] Đã nhấn 'Trang sau >' tại ({nx}, {ny}) [{next_btn.get('text', 'Trang sau')}] — chuyển sang chương/trang mới.", "success"),
            )
            self._enqueue("glow", ("monitoring", 0.0, 0.0, "▶ Đang sang Trang sau..."))
            self._enqueue("status", ("▶ Đã bấm Trang sau — chờ tải bài mới...", "#60A5FA"))
            return True

        prog = detect_video_progress(
            ocr_items,
            image=image,
            region=region,
            ocr_engine=self.ocr_engine,
        )

        # 2. After entering a new tab/page, verify video playback and click Play if paused
        if self.lesson_nav.awaiting_play_after_nav:
            has_yt_play = _find_youtube_play_button(image, region, ocr_items=ocr_items) is not None
            decision = self.lesson_nav.check_should_click_play(prog, has_play_button=has_yt_play)
            if decision == "already_playing":
                self._enqueue("log", ("[Chuyển bài] Video mới đang tự phát — tiếp tục theo dõi.", "muted"))
                return False
            if decision == "click_play":
                if (
                    find_red_button(image, region, ocr_items, target="submit", ocr_engine=self.ocr_engine)[0] is not None
                    or find_red_button(image, region, ocr_items, target="continue", ocr_engine=self.ocr_engine)[0] is not None
                ):
                    self.lesson_nav.awaiting_play_after_nav = False
                    return False
                play_pt = find_video_play_point(image, region, ocr_items)
                if play_pt is not None:
                    px, py, pbbox = play_pt
                    kx, ky = self.mouse_controller.move_and_click(
                        center_x=px,
                        center_y=py,
                        bbox=pbbox,
                    )
                    self.lesson_nav.mark_clicked_play()
                    self._enqueue(
                        "log",
                        (f"[Chuyển bài] Đã click bật phát video tiếp theo tại ({kx}, {ky}).", "success"),
                    )
                    self._enqueue("glow", ("monitoring", 0.0, 0.0, "▶ Đang phát video mới..."))
                    self._enqueue("status", ("▶ Đang phát video — tự theo dõi câu hỏi & kết thúc video", "#4ADE80"))
                    return True
                self._enqueue("log", ("[Chuyển bài] Trang mới không thấy khung video để bấm Play.", "muted"))
                return False
            return False

        # 3. Check if current video has ended (2 consecutive confirmations)
        if not self.lesson_nav.update_video_ended(prog):
            if prog is not None and prog.is_ended:
                self._enqueue(
                    "status",
                    (f"Video sắp/vừa kết thúc ({prog.raw_text}) — xác nhận nhịp 2...", GOOGLE_YELLOW),
                )
                return False

            # Also detect an initially paused/unstarted video on screen and click Play to start it
            has_yt_play = _find_youtube_play_button(image, region, ocr_items=ocr_items) is not None
            if self.lesson_nav.detect_paused_video(prog, has_play_button=has_yt_play):
                if (
                    find_red_button(image, region, ocr_items, target="submit", ocr_engine=self.ocr_engine)[0] is not None
                    or find_red_button(image, region, ocr_items, target="continue", ocr_engine=self.ocr_engine)[0] is not None
                ):
                    return False
                play_pt = find_video_play_point(image, region, ocr_items)
                if play_pt is not None:
                    px, py, pbbox = play_pt
                    kx, ky = self.mouse_controller.move_and_click(
                        center_x=px,
                        center_y=py,
                        bbox=pbbox,
                    )
                    self.lesson_nav.mark_clicked_play()
                    self._enqueue(
                        "log",
                        (f"[Chuyển bài] Phát hiện video đang dừng -> click chuột bắt đầu phát tại ({kx}, {ky}).", "success"),
                    )
                    self._enqueue("glow", ("monitoring", 0.0, 0.0, "▶ Bắt đầu phát video..."))
                    self._enqueue("status", ("▶ Đang phát video — tự theo dõi câu hỏi & kết thúc video", "#4ADE80"))
                    return True
            return False

        # Guardrail: Never click away to another tab while a quiz ('Gửi' / 'CONTINUE') is active on screen!
        if (
            find_red_button(image, region, ocr_items, target="submit", ocr_engine=self.ocr_engine)[0] is not None
            or find_red_button(image, region, ocr_items, target="continue", ocr_engine=self.ocr_engine)[0] is not None
        ):
            self.lesson_nav.ended_streak = 0
            return False

        tabs = parse_lesson_tabs(image, region, ocr_items=ocr_items)
        next_btn = find_next_page_button(image, region, ocr_items)
        act = self.lesson_nav.decide_next_tab_action(tabs, next_page_btn=next_btn)

        if act.action == "none":
            self.lesson_nav.ended_streak = 0
            self.lesson_nav.start_cooldown(4.0)
            self._enqueue("log", (f"[Chuyển bài] Video đã hết ({prog.raw_text if prog else ''}) nhưng {act.reason}", "warn"))
            return False

        kx, ky = self.mouse_controller.move_and_click(
            center_x=act.target_x,
            center_y=act.target_y,
            bbox=act.bbox,
        )
        self.stability_tracker.prev_text = ""
        self.stability_tracker.last_answered_text = ""

        if act.action == "click_pencil_tab":
            self.lesson_nav.mark_clicked_pencil_tab()
            self._enqueue("log", (f"[Chuyển bài] Video hết ({prog.raw_text if prog else ''}) -> {act.reason} tại ({kx}, {ky}).", "success"))
            self._enqueue("glow", ("monitoring", 0.0, 0.0, "▶ Sang tab cây bút ✎ kế tiếp..."))
            self._enqueue("status", (f"▶ {act.reason}", "#60A5FA"))
            return True

        if act.action == "click_last_film_tab":
            self.lesson_nav.mark_clicked_last_film_tab()
            self._enqueue("log", (f"[Chuyển bài] Video hết ({prog.raw_text if prog else ''}) -> {act.reason} tại ({kx}, {ky}).", "success"))
            self._enqueue("glow", ("monitoring", 0.0, 0.0, "▶ Chọn cuộn phim cuối -> Trang sau..."))
            self._enqueue("status", (f"▶ {act.reason}", "#60A5FA"))
            return True

        if act.action == "click_next_page":
            self.lesson_nav.mark_clicked_next_page()
            self._enqueue("log", (f"[Chuyển bài] Video hết ({prog.raw_text if prog else ''}) -> {act.reason} tại ({kx}, {ky}).", "success"))
            self._enqueue("glow", ("monitoring", 0.0, 0.0, "▶ Sang Trang sau..."))
            self._enqueue("status", (f"▶ {act.reason}", "#60A5FA"))
            return True

        return False

    def _monitor_loop(self) -> None:
        assert self.region is not None
        region = self.region

        while not self.stop_event.is_set():
            interval = self._get_interval()
            sleep_sec = interval
            try:
                image, ocr_items, full_text = self.ocr_engine.scan_region(region)

                # Priority 1: If a post-submit 'Trả lời đúng' + 'CONTINUE' is already sitting on screen, click it
                if bool(self.var_auto_submit_continue.get()) and bool(self.var_auto_click.get()):
                    if self.solve_lock.acquire(blocking=False):
                        try:
                            if self._try_click_dangling_continue(image, ocr_items, full_text, region):
                                sleep_sec = min(interval, 0.70)
                                self.stop_event.wait(sleep_sec)
                                continue
                        finally:
                            self.solve_lock.release()

                quiz_ui_now = has_active_quiz_ui(image, region, ocr_items, full_text)

                # Strictly respect the toggle: when OFF, reset nav state and never touch tabs/Trang sau/Play.
                if not bool(self.var_auto_next_lesson.get()):
                    if (
                        self.lesson_nav.ended_streak
                        or self.lesson_nav.awaiting_next_page_after_film
                        or self.lesson_nav.awaiting_play_after_nav
                    ):
                        self.lesson_nav.reset()
                elif (
                    not quiz_ui_now
                    and not self.lesson_nav.in_cooldown()
                    and (
                        self.lesson_nav.awaiting_next_page_after_film
                        or (
                            self.lesson_nav.awaiting_play_after_nav
                            and (
                                detect_video_progress(ocr_items) is not None
                                or _find_youtube_play_button(image, region, ocr_items=ocr_items) is not None
                            )
                        )
                    )
                ):
                    if self.solve_lock.acquire(blocking=False):
                        try:
                            if self._step_auto_lesson_navigation(image, ocr_items, region):
                                sleep_sec = min(interval, 0.80)
                        finally:
                            self.solve_lock.release()
                    self.stop_event.wait(sleep_sec)
                    continue

                passed, filter_reason = is_potential_quiz(
                    ocr_items,
                    full_text,
                    enable_signal_filter=bool(self.var_signal_filter.get()),
                    has_submit_button=quiz_ui_now,
                )
                if not passed:
                    self._enqueue("status", (f"Lọc nhiễu: {filter_reason}", TEXT_MUTED))
                    if (
                        not quiz_ui_now
                        and bool(self.var_auto_next_lesson.get())
                        and self.solve_lock.acquire(blocking=False)
                    ):
                        try:
                            if self._step_auto_lesson_navigation(image, ocr_items, region):
                                sleep_sec = min(interval, 0.75)
                        finally:
                            self.solve_lock.release()
                else:
                    state, sim = self.stability_tracker.evaluate(full_text)
                    if state == "duplicate":
                        self._enqueue(
                            "status",
                            (f"Đã xử lý khung hình này (giống {sim:.0%}) — chờ câu mới", TEXT_MUTED),
                        )
                        if (
                            not quiz_ui_now
                            and bool(self.var_auto_next_lesson.get())
                            and self.solve_lock.acquire(blocking=False)
                        ):
                            try:
                                if self._step_auto_lesson_navigation(image, ocr_items, region):
                                    sleep_sec = min(interval, 0.75)
                            finally:
                                self.solve_lock.release()
                    elif state == "waiting_stability":
                        # Fast 2nd-frame confirmation (0.55s) so pop-up quizzes trigger ~3x faster
                        # while moving video subtitles still fail the >=85% stability lock.
                        sleep_sec = min(interval, 0.55)
                        self._enqueue(
                            "status",
                            (f"Khóa ổn định 2 nhịp nhanh (nhịp 1, sim={sim:.0%})...", GOOGLE_YELLOW),
                        )
                    elif state == "stable_new":
                        self._enqueue(
                            "log",
                            (f"Khóa ổn định 2 nhịp ({sim:.0%}) -> Bắt đầu phân tích.", "accent"),
                        )
                        if self.solve_lock.acquire(blocking=False):
                            try:
                                did_scroll = self._process_frame(
                                    image, ocr_items, full_text, region, one_shot=False
                                )
                                if did_scroll:
                                    # Short settle wait after scroll before scanning newly revealed questions
                                    sleep_sec = min(interval, 0.50)
                            finally:
                                self.solve_lock.release()
            except pyautogui.FailSafeException:
                self._enqueue(
                    "log",
                    ("ĐÃ KÍCH HOẠT FAILSAFE (chuột vào góc màn hình): Tự động dừng!", "error"),
                )
                self.stop_event.set()
                break
            except Exception as exc:
                self._enqueue("glow", ("error", 1.2, 0.0, "Lỗi kết nối / OCR"))
                self._enqueue("log", (f"Lỗi trong vòng lặp quét: {exc}", "error"))

            self.stop_event.wait(sleep_sec)

        self._enqueue("stopped", None)

    def _process_frame(
        self,
        image: Any,
        ocr_items: list[dict[str, Any]],
        full_text: str,
        region: Region,
        one_shot: bool = False,
    ) -> bool:
        """Route between Pipelined Multi-Question mode (with Adaptive Scroll) and Single-Question mode.

        Returns True if the page was auto-scrolled to reveal more questions.
        """
        # Measure real scroll displacement from previous adaptive scroll to calibrate px/notch
        anchor_stalled = False
        if self._last_scroll_anchor is not None:
            anchor_text, before_y, wheel_amount = self._last_scroll_anchor
            self._last_scroll_anchor = None
            after_y = find_anchor_y_in_items(anchor_text, ocr_items)
            if after_y is not None:
                moved_px = before_y - after_y
                if moved_px >= 28:
                    new_ppn = self.scroll_calibrator.update_calibration(before_y, after_y, wheel_amount)
                    if new_ppn is not None:
                        self._enqueue(
                            "log",
                            (f"Hiệu chuẩn cuộn tự động: trượt {moved_px}px -> ~{new_ppn}px/nấc.", "muted"),
                        )
                elif moved_px < 15:
                    anchor_stalled = True

        mode = self.var_scan_mode.get()
        blocks = split_ocr_into_question_blocks(
            ocr_items,
            region,
            image=image,
            allow_single=(mode == SCAN_MODES[2]),
        )
        use_multi = (
            mode == SCAN_MODES[2] and len(blocks) >= 1
        ) or (
            mode == SCAN_MODES[0] and len(blocks) >= 2
        )

        if use_multi and blocks:
            at_page_bottom = anchor_stalled or (
                bool(self._pre_scroll_text)
                and text_similarity(full_text, self._pre_scroll_text) >= 0.92
            )

            pending_blocks = []
            cut_off_block = None
            for blk in blocks:
                if blk.is_cut_off:
                    cut_off_block = blk
                    self._enqueue(
                        "log",
                        (f"Rào an toàn: Bỏ qua '{blk.header_text}' (bị cắt mép dưới — chờ cuộn lên đầu khung).", "warn"),
                    )
                    continue
                if not one_shot and self.stability_tracker.is_question_answered(
                    blk.full_text, header_text=blk.header_text
                ):
                    continue
                if bool(self.var_skip_answered.get()) and blk.already_answered_visual:
                    self.stability_tracker.mark_question_answered(
                        blk.full_text, header_text=blk.header_text
                    )
                    self._enqueue(
                        "log",
                        (f"Bỏ qua '{blk.header_text}' (ô chọn đã tích sẵn trên màn hình).", "muted"),
                    )
                    continue
                pending_blocks.append(blk)

            solved_any = False
            if pending_blocks:
                t_start = time.perf_counter()
                self._enqueue(
                    "log",
                    (
                        f"Chế độ cuốn chiếu song song: Tra cứu & giải {len(pending_blocks)}/{len(blocks)} câu hỏi...",
                        "accent",
                    ),
                )
                self._enqueue(
                    "glow",
                    ("thinking", 0.0, 0.0, f"Đang tra cứu & giải {len(pending_blocks)} câu..."),
                )
                self._enqueue(
                    "status",
                    (f"✦ Đang giải cuốn chiếu {len(pending_blocks)} câu (gối đầu Search/Click)...", "#60A5FA"),
                )

                def _on_chunk_ready(chunk_blocks: list[Any], chunk_results: dict[int, dict[str, Any]]) -> None:
                    nonlocal solved_any
                    for blk in chunk_blocks:
                        if not one_shot and self.stop_event.is_set():
                            break
                        res = chunk_results.get(blk.block_id)
                        if res is None:
                            continue
                        did_act = self._apply_solved_result(
                            result=res,
                            region=region,
                            one_shot=one_shot,
                            label_prefix=f"[{blk.header_text}] ",
                            allow_submit_continue=(len(pending_blocks) == 1),
                            image=image,
                            ocr_items=blk.items,
                        )
                        self.stability_tracker.mark_question_answered(
                            blk.full_text, header_text=blk.header_text
                        )
                        if did_act:
                            solved_any = True
                            time.sleep(random.uniform(0.18, 0.30))

                self.ai_solver.solve_quiz_batch(
                    blocks=pending_blocks,
                    full_image=image,
                    use_vision=bool(self.var_use_vision.get()),
                    use_rag=bool(self.var_use_rag.get()),
                    local_kb=self.local_kb,
                    use_local_rag=bool(self.var_use_local_rag.get()),
                    prefer_local_kb=bool(self.var_prefer_local_kb.get()),
                    searxng_url=self.ent_searxng.get().strip(),
                    log_fn=lambda m: self._enqueue("log", (m, "muted")),
                    on_chunk_ready=_on_chunk_ready,
                    stop_event=None if one_shot else self.stop_event,
                )
                elapsed = time.perf_counter() - t_start
                self._enqueue(
                    "log",
                    (f"Hoàn tất trọn bộ {len(pending_blocks)} câu (giải + click cuốn chiếu) trong {elapsed:.1f}s.", "success"),
                )

            self.stability_tracker.mark_answered(full_text)

            # Adaptive Anchor-Based Calibrated Scroll (adapts across 720p/1080p/2K/4K & split-screen)
            if (
                not one_shot
                and bool(self.var_auto_scroll.get())
                and not self.stop_event.is_set()
                and (solved_any or cut_off_block is not None or mode == SCAN_MODES[2])
            ):
                if at_page_bottom:
                    self._enqueue(
                        "log",
                        ("Đã tới cuối trang (nội dung không trượt thêm sau khi cuộn) — dừng tự cuộn.", "muted"),
                    )
                    self._pre_scroll_text = ""
                    self._last_scroll_anchor = None
                    if bool(self.var_low_ram.get()):
                        self._unload_ram_in_background()
                    return False

                plan = self.scroll_calibrator.compute_scroll_plan(
                    region=region,
                    blocks=blocks,
                    cut_off_block=cut_off_block,
                )
                self._pre_scroll_text = full_text
                self._last_scroll_anchor = (
                    (plan.anchor_text, plan.anchor_y, plan.wheel_amount)
                    if plan.anchor_text
                    else None
                )
                self._enqueue(
                    "log",
                    (
                        f"Cuộn thích ứng ~{plan.desired_px}px ({plan.reason}, "
                        f"~{plan.px_per_notch:.0f}px/nấc)...",
                        "accent",
                    ),
                )
                self._enqueue("glow", ("monitoring", 0.0, 0.0, "Đang cuộn tới câu tiếp..."))
                self.mouse_controller.scroll_down_at(
                    plan.scroll_x,
                    plan.scroll_y,
                    amount=plan.wheel_amount,
                    steps=plan.steps,
                )
                self.stability_tracker.prev_text = ""
                self.stability_tracker.last_answered_text = ""
                return True

            self._pre_scroll_text = ""
            self._last_scroll_anchor = None
            if bool(self.var_low_ram.get()):
                self._unload_ram_in_background()
            return False

        # Single question or Essay mode (pop-up / video / 1 question per screen)
        self._pre_scroll_text = ""
        self._last_scroll_anchor = None
        self._solve_single_unit(
            image=image,
            ocr_items=ocr_items,
            region=region,
            one_shot=one_shot,
        )
        if self._last_single_was_quiz:
            self.stability_tracker.mark_answered(full_text)
        else:
            self.stability_tracker.mark_non_quiz(full_text)
        if bool(self.var_low_ram.get()):
            self._unload_ram_in_background()
        return False

    def _unload_ram_in_background(self) -> None:
        def worker() -> None:
            ok, msg = self.ai_solver.unload_all_models(timeout=2.5)
            if ok and "Đã xả" in msg:
                self._enqueue("log", (f"[Tiết kiệm RAM] {msg}", "muted"))

        threading.Thread(target=worker, daemon=True).start()

    def _solve_single_unit(
        self,
        image: Any,
        ocr_items: list[dict[str, Any]],
        region: Region,
        one_shot: bool = False,
        label_prefix: str = "",
    ) -> bool:
        """Solve one question (multiple-choice or essay) via 1 optimized Ollama call."""
        t_start = time.perf_counter()
        self._enqueue("glow", ("thinking", 0.0, 0.0, f"{label_prefix}AI đang suy luận..."))
        self._enqueue("status", (f"✦ {label_prefix}AI đang suy luận & tra cứu...", "#60A5FA"))

        result = self.ai_solver.solve_quiz(
            ocr_items=ocr_items,
            image=image,
            use_vision=bool(self.var_use_vision.get()),
            use_rag=bool(self.var_use_rag.get()),
            local_kb=self.local_kb,
            use_local_rag=bool(self.var_use_local_rag.get()),
            prefer_local_kb=bool(self.var_prefer_local_kb.get()),
            searxng_url=self.ent_searxng.get().strip(),
            log_fn=lambda m: self._enqueue("log", (f"{label_prefix}{m}", "muted")),
        )
        elapsed = time.perf_counter() - t_start
        self._enqueue("log", (f"{label_prefix}Thời gian xử lý AI: {elapsed:.1f}s.", "muted"))
        self._last_single_was_quiz = bool(result.get("is_quiz"))
        return self._apply_solved_result(
            result=result,
            region=region,
            one_shot=one_shot,
            label_prefix=label_prefix,
            image=image,
            ocr_items=ocr_items,
        )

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
        """After clicking an answer, click red 'Gửi' if visible, then click red 'CONTINUE' on correct feedback."""
        submit_btn: dict[str, Any] | None = None
        submit_method = ""
        pre_submit_text = ""

        for delay in (0.28, 0.35, 0.45, 0.55):
            if not self._wait_step(delay, one_shot=one_shot):
                return False, False, ""
            pre_img, pre_items, pre_submit_text = self.ocr_engine.scan_region(region)
            submit_btn, submit_method = find_red_button(
                pre_img,
                region,
                pre_items,
                target="submit",
                ocr_engine=self.ocr_engine,
            )
            if submit_btn is not None:
                break

        if submit_btn is None:
            self._enqueue(
                "log",
                (f"{label_prefix}Không thấy nút 'Gửi' màu đỏ sau khi chọn đáp án.", "muted"),
            )
            return False, False, ""

        sx, sy = self.mouse_controller.move_and_click(
            center_x=int(submit_btn["center_x"]),
            center_y=int(submit_btn["center_y"]),
            bbox=submit_btn.get("bbox"),
        )
        self._enqueue(
            "log",
            (
                f"{label_prefix}Đã click nút 'Gửi' màu đỏ tại ({sx}, {sy}) "
                f"[{submit_btn.get('text', 'Gửi')} • {submit_method}]",
                "success",
            ),
        )
        self._enqueue("glow", ("thinking", 0.0, 0.0, "Đã bấm Gửi — chờ kiểm tra đúng/sai..."))
        self._enqueue("status", ("✦ Đã bấm Gửi — đang chờ báo trả lời đúng...", "#60A5FA"))

        fb_status = "pending"
        fb_reason = ""
        last_fb_text = ""
        for attempt in range(10):
            delay = 0.50 if attempt == 0 else 0.60
            if not self._wait_step(delay, one_shot=one_shot):
                return True, False, f"Đã bấm Gửi ({sx}, {sy}) (đã dừng)"
            fb_img, fb_items, fb_text = self.ocr_engine.scan_region(region)
            last_fb_text = fb_text
            fb_status, fb_reason = detect_answer_feedback(
                fb_items,
                fb_text,
                pre_submit_text=pre_submit_text,
                image=fb_img,
                region=region,
                ocr_engine=self.ocr_engine,
            )
            cont_probe: dict[str, Any] | None = None
            cont_probe_method = ""
            if fb_status == "pending" and attempt >= 1:
                cont_probe, cont_probe_method = find_continue_button(
                    fb_img, region, fb_items, ocr_engine=self.ocr_engine
                )
                if cont_probe is not None and fb_img is not None:
                    rel_cy = int(cont_probe["center_y"]) - region.top
                    y1 = max(0, rel_cy - 240)
                    y2 = min(fb_img.height, rel_cy + 80)
                    if fb_img.width >= 60 and y2 - y1 >= 30:
                        crop = fb_img.crop((0, y1, fb_img.width, y2)).convert("RGB")
                        up = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
                        c_items, c_text = self.ocr_engine.scan_image(up)
                        fb_status, fb_reason = detect_answer_feedback(
                            c_items,
                            c_text,
                            pre_submit_text=pre_submit_text,
                            image=crop,
                            region=Region(0, 0, crop.width, crop.height),
                            ocr_engine=self.ocr_engine,
                        )

            if fb_status == "incorrect":
                self._enqueue(
                    "log",
                    (
                        f"{label_prefix}Báo trả lời CHƯA ĐÚNG ({fb_reason}) — giữ nguyên, không bấm CONTINUE.",
                        "warn",
                    ),
                )
                return True, False, f"Đã bấm Gửi ({sx}, {sy}) • Chưa đúng ({fb_reason})"
            if fb_status == "correct":
                fb_anchor = find_feedback_anchor(fb_items, pre_submit_text=pre_submit_text)
                cont_btn, cont_method = (
                    (cont_probe, cont_probe_method)
                    if cont_probe is not None
                    else find_continue_button(
                        fb_img,
                        region,
                        fb_items,
                        ocr_engine=self.ocr_engine,
                        feedback_anchor=fb_anchor,
                        submit_pos=(sx, sy),
                    )
                )
                if cont_btn is not None:
                    cx, cy = self.mouse_controller.move_and_click(
                        center_x=int(cont_btn["center_x"]),
                        center_y=int(cont_btn["center_y"]),
                        bbox=cont_btn.get("bbox"),
                    )
                    self._last_continue_click_ts = time.monotonic()
                    self.stability_tracker.prev_text = ""
                    self.stability_tracker.last_answered_text = ""
                    self.lesson_nav.ended_streak = 0
                    self._enqueue(
                        "log",
                        (
                            f"{label_prefix}Báo trả lời ĐÚNG ({fb_reason}) -> "
                            f"Đã click 'CONTINUE' tại ({cx}, {cy}) [{cont_method}]",
                            "success",
                        ),
                    )
                    self._wait_step(0.45, one_shot=one_shot)
                    return True, True, f"Đã bấm Gửi ({sx}, {sy}) -> Đúng -> CONTINUE ({cx}, {cy})"

        if fb_status == "correct":
            self._enqueue(
                "log",
                (
                    f"{label_prefix}Đã thấy báo trả lời đúng ({fb_reason}) nhưng không tìm thấy nút 'CONTINUE' (chữ trắng ô đỏ) trong vùng quét.",
                    "warn",
                ),
            )
            return True, False, f"Đã bấm Gửi ({sx}, {sy}) • Đúng nhưng chưa thấy CONTINUE"

        snippet = normalize_whitespace(last_fb_text)[:120]
        self._enqueue(
            "log",
            (
                f"{label_prefix}Đã bấm 'Gửi' nhưng chưa thấy báo trả lời đúng + nút 'CONTINUE' màu đỏ "
                f"(trạng thái: {fb_status} | OCR: {snippet}).",
                "warn",
            ),
        )
        return True, False, f"Đã bấm Gửi ({sx}, {sy}) • Chờ CONTINUE đỏ"

    def _apply_solved_result(
        self,
        result: dict[str, Any],
        region: Region,
        one_shot: bool = False,
        label_prefix: str = "",
        allow_submit_continue: bool = True,
        image: Any = None,
        ocr_items: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Apply guardrails, click or copy essay, and update UI/overlay for a solved result."""
        if not result.get("is_quiz"):
            reason = result.get("reason") or "AI xác định đây không phải câu hỏi."
            self._enqueue("log", (f"{label_prefix}Bỏ qua (is_quiz=false): {reason}", "muted"))
            self._enqueue("status", ("Không phải câu hỏi — đang theo dõi tiếp", TEXT_MUTED))
            self._enqueue("glow", ("monitoring", 0.0, 0.2 if one_shot else 0.0, None))
            return False

        q_type = result.get("question_type") or "single_choice"
        if self.var_scan_mode.get() == SCAN_MODES[3]:
            q_type = "essay"

        conf = result.get("confidence") or "Thấp"
        click_info = ""
        acted = False

        if q_type == "essay":
            ans_body = result.get("answer_text") or ""
            if bool(self.var_auto_copy_essay.get()) and ans_body:
                self._enqueue("clipboard", ans_body)
                click_info = "Tự luận — Đã tự copy đáp án vào Clipboard (bấm Ctrl+V để dán)"
            else:
                click_info = "Tự luận — Xem gợi ý bên dưới (không tự click)"
            self._enqueue("log", (f"{label_prefix}Đã giải câu Tự luận ({conf}).", "success"))
            pill_done = "✦ Tự luận • Đã copy đáp án!"
            acted = True
        else:
            if bool(self.var_skip_answered.get()) and result.get("already_answered"):
                click_info = "Bỏ qua — Câu này đã được tích chọn sẵn"
                self._enqueue("log", (f"{label_prefix}Bỏ qua: AI thấy câu đã được chọn sẵn.", "muted"))
                pill_done = "Đã chọn sẵn — Bỏ qua"
            elif not self._passes_confidence_guard(conf):
                click_info = f"Rào an toàn: Tin cậy '{conf}' < ngưỡng ({self.var_min_conf.get()}) — không tự click"
                self._enqueue("log", (f"{label_prefix}{click_info}", "warn"))
                pill_done = f"Gợi ý ({conf}) — Chưa click"
            else:
                target_items = result.get("_target_items") or []
                match_method = result.get("_match_method") or ""
                valid_targets = [
                    t
                    for t in target_items
                    if region.contains_point(int(t["center_x"]), int(t["center_y"]))
                ]
                if valid_targets:
                    if bool(self.var_auto_click.get()):
                        targets_to_click = valid_targets
                        already_checked_items: list[dict[str, Any]] = []
                        if q_type == "multi_choice" and image is not None:
                            targets_to_click, already_checked_items = filter_unchecked_checkbox_targets(
                                image,
                                region,
                                ocr_items or valid_targets,
                                valid_targets,
                            )
                            if already_checked_items:
                                skipped_names = ", ".join(it.get("text", "")[:28] for it in already_checked_items)
                                self._enqueue(
                                    "log",
                                    (f"{label_prefix}Checkbox đã tích sẵn (giữ nguyên, không bỏ tích): {skipped_names}", "muted"),
                                )

                        clicked_coords: list[str] = []
                        for idx_t, t in enumerate(targets_to_click):
                            cx, cy = int(t["center_x"]), int(t["center_y"])
                            kx, ky = self.mouse_controller.move_and_click(
                                center_x=cx,
                                center_y=cy,
                                bbox=t.get("bbox"),
                            )
                            clicked_coords.append(f"({kx}, {ky})")
                            self._enqueue(
                                "log",
                                (f"{label_prefix}Đã click tại ({kx}, {ky}) [{t['text']}]", "success"),
                            )
                            if idx_t + 1 < len(targets_to_click):
                                self._wait_step(random.uniform(0.12, 0.22), one_shot=one_shot)

                        if clicked_coords:
                            click_info = f"Đã click {', '.join(clicked_coords)} • {match_method}"
                            acted = True
                        elif already_checked_items:
                            click_info = f"Các ô checkbox đáp án đã tích sẵn ({len(already_checked_items)} mục)"
                            acted = True
                    else:
                        coords_str = ", ".join(f"({t['center_x']}, {t['center_y']})" for t in valid_targets)
                        click_info = f"Chỉ xem (Auto-Click TẮT) • Tọa độ {coords_str}"
                        self._enqueue("log", (f"{label_prefix}{click_info}", "accent"))
                else:
                    click_info = f"Bị chặn/không khớp tọa độ an toàn: {match_method}"
                    self._enqueue("log", (f"{label_prefix}{click_info}", "warn"))

                letter = result.get("answer_letter") or ""
                pill_done = f"✓ Đáp án {letter}" if letter else "✓ Đã chọn đáp án!"

                if (
                    acted
                    and allow_submit_continue
                    and bool(self.var_auto_submit_continue.get())
                ):
                    submitted, continued, sc_summary = self._handle_red_submit_and_continue(
                        region=region,
                        one_shot=one_shot,
                        label_prefix=label_prefix,
                    )
                    if sc_summary:
                        click_info = f"{click_info} | {sc_summary}"
                    if continued:
                        pill_done = "✓ Đúng -> Đã bấm CONTINUE!"
                    elif submitted:
                        pill_done = "✓ Đã bấm Gửi"

        letter = result.get("answer_letter") or ""
        ans_label = f"{letter}. {result.get('answer_text', '')}" if letter else result.get("answer_text", "")
        if q_type != "essay":
            self._enqueue(
                "log",
                (f"{label_prefix}Đáp án: {ans_label} (Tin cậy: {conf} | {result.get('_rag_summary', '')})", "success"),
            )

        self._enqueue(
            "result",
            {
                "question_type": q_type,
                "question": result.get("question") or "",
                "answer_letter": letter,
                "answer_text": result.get("answer_text") or "",
                "confidence": conf,
                "rag_summary": result.get("_rag_summary") or "AI nội bộ",
                "reason": result.get("reason") or "",
                "click_info": click_info,
                "local_excerpts": result.get("_local_excerpts") or [],
                "web_excerpts": result.get("_web_excerpts") or [],
            },
        )
        self._enqueue("glow", ("clicked", 1.2, 1.3 if one_shot else 0.0, pill_done))
        self._enqueue("status", ("✓ Đã giải xong — chờ câu hỏi tiếp theo", "#4ADE80"))
        return acted

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        self.stop_event.set()
        self._cancel_temp_glow_timer()
        if self._wrap_after_id is not None:
            try:
                self.root.after_cancel(self._wrap_after_id)
            except Exception:
                pass
            self._wrap_after_id = None
        try:
            self.hotkey_manager.stop()
        except Exception:
            pass
        try:
            self.border_overlay.destroy()
        except Exception:
            pass
        try:
            if self._selector_session is not None:
                self._selector_session.destroy_all()
        except Exception:
            pass
        if not self._self_test and bool(self.var_unload_on_exit.get()):
            try:
                self.ai_solver.unload_all_models(timeout=1.5)
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass
