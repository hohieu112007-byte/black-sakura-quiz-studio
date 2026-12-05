"""Google Lens-inspired pure-blue flowing edge glow + L-shaped corner brackets + status pill."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import sys
import threading
import time
import tkinter as tk
from typing import Literal

import numpy as np

from display_utils import (
    MonitorInfo,
    enumerate_monitors,
    get_toplevel_hwnd,
    make_window_clickthrough_and_capture_excluded,
    set_window_physical_rect,
)
from ocr_engine import Region

OverlayState = Literal["monitoring", "thinking", "clicked", "error"]

_RGB = tuple[int, int, int]

# Pure monochrome Google Blue palettes (no rainbow), styled after Google Lens scan shimmer.
_STATE_CONFIG: dict[str, tuple[list[_RGB], float, float, float, str]] = {
    "monitoring": (
        [
            (29, 78, 216),    # Deep Google Blue
            (37, 99, 235),    # Core Blue
            (59, 130, 246),   # Bright Blue
            (96, 165, 250),   # Soft Lens Glow
            (59, 130, 246),
            (29, 78, 216),
        ],
        0.52,
        0.82,
        0.18,
        "Visual Quiz AI • Đang hoạt động",
    ),
    "thinking": (
        [
            (37, 99, 235),    # Blue Base
            (59, 130, 246),   # Bright Blue
            (147, 197, 253),  # Luminous Ice-Blue Beam
            (224, 242, 254),  # Specular Lens Glint
            (147, 197, 253),
            (37, 99, 235),
        ],
        0.78,
        0.96,
        0.55,
        "AI đang quét & suy luận...",
    ),
    "clicked": (
        [
            (56, 189, 248),   # Vivid Sky Blue
            (125, 211, 252),  # Bright Light Blue
            (224, 242, 254),  # Flash Highlight
            (56, 189, 248),
        ],
        0.84,
        0.96,
        0.65,
        "✓ Đã xử lý câu hỏi!",
    ),
    "error": (
        [
            (220, 38, 38),
            (248, 113, 113),
            (220, 38, 38),
        ],
        0.75,
        0.94,
        0.55,
        "Tạm dừng / Cảnh báo",
    ),
}

_TRANSPARENT_KEY = "#010101"


def sample_gradient_rgb(stops: list[_RGB], pos: float) -> _RGB:
    """Sample a cyclic multi-stop RGB gradient at pos in [0, 1)."""
    if not stops:
        return (59, 130, 246)
    if len(stops) == 1:
        return stops[0]
    p = pos % 1.0
    scaled = p * (len(stops) - 1)
    idx = int(scaled)
    frac = scaled - idx
    c1 = stops[idx]
    c2 = stops[min(idx + 1, len(stops) - 1)]
    return (
        round(c1[0] + (c2[0] - c1[0]) * frac),
        round(c1[1] + (c2[1] - c1[1]) * frac),
        round(c1[2] + (c2[2] - c1[2]) * frac),
    )


def _rgb_to_hex(rgb: _RGB) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _soften_rgb(rgb: _RGB, factor: float = 0.42) -> _RGB:
    base = (10, 18, 36)
    return (
        round(base[0] + (rgb[0] - base[0]) * factor),
        round(base[1] + (rgb[1] - base[1]) * factor),
        round(base[2] + (rgb[2] - base[2]) * factor),
    )


def _draw_rounded_pill(canvas: tk.Canvas, x1: int, y1: int, x2: int, y2: int, r: int, **kwargs) -> int:
    points = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, splinesteps=20, **kwargs)


class ActiveBorderOverlay:
    """Google Lens-style blue glowing screen edges + 4 L-shaped corner brackets + floating pill."""

    def __init__(
        self,
        root: tk.Misc,
        border_thickness: int = 7,
        bracket_arm: int = 34,
        bracket_thickness: int = 4,
        segments_per_edge: int = 16,
        show_pill: bool = True,
    ) -> None:
        self.root = root
        self.border_thickness = max(4, int(border_thickness))
        self.bracket_arm = max(18, int(bracket_arm))
        self.bracket_thickness = max(3, int(bracket_thickness))
        self.segments_per_edge = max(8, int(segments_per_edge))
        self.show_pill = show_pill

        self._edge_windows: list[tk.Toplevel] = []
        self._edge_segments: list[tuple[tk.Canvas, int, int, float]] = []
        self._bracket_windows: list[tk.Toplevel] = []
        self._bracket_items: list[tuple[tk.Canvas, list[int], float]] = []

        self._pill_win: tk.Toplevel | None = None
        self._pill_canvas: tk.Canvas | None = None
        self._pill_border_id: int | None = None
        self._pill_star_id: int | None = None
        self._pill_text_id: int | None = None
        self._custom_pill_text: str | None = None

        self._state: OverlayState = "monitoring"
        self._visible = False
        self._anim_after_id: str | None = None
        self._flash_until: float = 0.0
        self._return_state: OverlayState = "monitoring"
        self._phase: float = 0.0
        self._last_tick: float = time.monotonic()

    @property
    def is_visible(self) -> bool:
        return self._visible

    @property
    def state(self) -> OverlayState:
        return self._state

    @property
    def _monitor_strips(self) -> list[tk.Toplevel]:
        return self._edge_windows

    @property
    def _region_strips(self) -> list[tk.Toplevel]:
        return self._bracket_windows

    def _create_edge_canvas_window(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        orientation: Literal["top", "bottom", "left", "right"],
        u_start: float,
        u_end: float,
    ) -> tk.Toplevel:
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.72)
        win.configure(bg="#0F172A")
        win.geometry(f"{max(1, width)}x{max(1, height)}+{left}+{top}")
        win.update_idletasks()

        hwnd = get_toplevel_hwnd(win.winfo_id())
        make_window_clickthrough_and_capture_excluded(hwnd)
        set_window_physical_rect(hwnd, left, top, width, height, topmost=True)

        canvas = tk.Canvas(win, bg="#0F172A", highlightthickness=0, bd=0)
        canvas.pack(fill=tk.BOTH, expand=True)
        win.update_idletasks()

        cw = max(1, canvas.winfo_width() if canvas.winfo_width() > 1 else width)
        ch = max(1, canvas.winfo_height() if canvas.winfo_height() > 1 else height)
        n = self.segments_per_edge
        outer_px = max(2, int(round((ch if orientation in ("top", "bottom") else cw) * 0.56)))

        for i in range(n):
            frac0 = i / float(n)
            frac1 = (i + 1) / float(n)
            u = u_start + (u_end - u_start) * ((frac0 + frac1) * 0.5)

            if orientation == "top":
                x0, x1 = int(frac0 * cw), int(math.ceil(frac1 * cw))
                outer_id = canvas.create_rectangle(x0, 0, x1, outer_px, outline="", fill="#3B82F6")
                inner_id = canvas.create_rectangle(x0, outer_px, x1, ch, outline="", fill="#1E3A8A")
            elif orientation == "bottom":
                x0, x1 = int((1.0 - frac1) * cw), int(math.ceil((1.0 - frac0) * cw))
                inner_id = canvas.create_rectangle(x0, 0, x1, ch - outer_px, outline="", fill="#1E3A8A")
                outer_id = canvas.create_rectangle(x0, ch - outer_px, x1, ch, outline="", fill="#3B82F6")
            elif orientation == "right":
                y0, y1 = int(frac0 * ch), int(math.ceil(frac1 * ch))
                inner_id = canvas.create_rectangle(0, y0, cw - outer_px, y1, outline="", fill="#1E3A8A")
                outer_id = canvas.create_rectangle(cw - outer_px, y0, cw, y1, outline="", fill="#3B82F6")
            else:
                y0, y1 = int((1.0 - frac1) * ch), int(math.ceil((1.0 - frac0) * ch))
                outer_id = canvas.create_rectangle(0, y0, outer_px, y1, outline="", fill="#3B82F6")
                inner_id = canvas.create_rectangle(outer_px, y0, cw, y1, outline="", fill="#1E3A8A")

            self._edge_segments.append((canvas, outer_id, inner_id, u))

        return win

    def _create_lens_corner_bracket(
        self,
        left: int,
        top: int,
        corner: Literal["tl", "tr", "bl", "br"],
        u_offset: float,
    ) -> tk.Toplevel:
        """Draw a single click-through Google Lens L-shaped corner bracket (┏ ┓ ┗ ┛)."""
        arm = self.bracket_arm
        thick = self.bracket_thickness
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.90)
        win.configure(bg=_TRANSPARENT_KEY)
        if sys.platform == "win32":
            try:
                win.wm_attributes("-transparentcolor", _TRANSPARENT_KEY)
            except Exception:
                win.configure(bg="#0F172A")

        win.geometry(f"{arm}x{arm}+{left}+{top}")
        win.update_idletasks()

        hwnd = get_toplevel_hwnd(win.winfo_id())
        make_window_clickthrough_and_capture_excluded(hwnd)
        set_window_physical_rect(hwnd, left, top, arm, arm, topmost=True)

        canvas = tk.Canvas(
            win,
            width=arm,
            height=arm,
            bg=_TRANSPARENT_KEY if sys.platform == "win32" else "#0F172A",
            highlightthickness=0,
            bd=0,
        )
        canvas.pack(fill=tk.BOTH, expand=True)

        pad = 2
        if corner == "tl":
            pts = [arm - pad, pad + thick // 2, pad + thick // 2, pad + thick // 2, pad + thick // 2, arm - pad]
        elif corner == "tr":
            pts = [pad, pad + thick // 2, arm - pad - thick // 2, pad + thick // 2, arm - pad - thick // 2, arm - pad]
        elif corner == "bl":
            pts = [pad + thick // 2, pad, pad + thick // 2, arm - pad - thick // 2, arm - pad, arm - pad - thick // 2]
        else:
            pts = [arm - pad - thick // 2, pad, arm - pad - thick // 2, arm - pad - thick // 2, pad, arm - pad - thick // 2]

        # Outer soft blue glow stroke + crisp inner bright lens stroke
        glow_id = canvas.create_line(
            *pts,
            fill="#2563EB",
            width=thick + 4,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
        )
        core_id = canvas.create_line(
            *pts,
            fill="#93C5FD",
            width=thick,
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
        )
        self._bracket_items.append((canvas, [glow_id, core_id], u_offset))
        return win

    def _create_status_pill(self, monitor: MonitorInfo, initial_text: str) -> None:
        if not self.show_pill:
            return
        pill_w, pill_h = 296, 36
        left = monitor.left + max(0, (monitor.width - pill_w) // 2)
        top = monitor.top + self.border_thickness + 8

        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.92)
        win.configure(bg=_TRANSPARENT_KEY)
        if sys.platform == "win32":
            try:
                win.wm_attributes("-transparentcolor", _TRANSPARENT_KEY)
            except Exception:
                win.configure(bg="#0F172A")

        win.geometry(f"{pill_w}x{pill_h}+{left}+{top}")
        win.update_idletasks()

        hwnd = get_toplevel_hwnd(win.winfo_id())
        make_window_clickthrough_and_capture_excluded(hwnd)
        set_window_physical_rect(hwnd, left, top, pill_w, pill_h, topmost=True)

        canvas = tk.Canvas(
            win,
            width=pill_w,
            height=pill_h,
            bg=_TRANSPARENT_KEY if sys.platform == "win32" else "#0F172A",
            highlightthickness=0,
            bd=0,
        )
        canvas.pack(fill=tk.BOTH, expand=True)

        border_id = _draw_rounded_pill(
            canvas, 2, 2, pill_w - 2, pill_h - 2, r=15, fill="#0B1220", outline="#3B82F6", width=2
        )
        star_id = canvas.create_text(
            23,
            pill_h // 2,
            text="✦",
            fill="#60A5FA",
            font=("Segoe UI Symbol", 12, "bold"),
        )
        text_id = canvas.create_text(
            40,
            pill_h // 2,
            text=initial_text,
            fill="#F8FAFC",
            font=("Segoe UI", 9, "bold"),
            anchor=tk.W,
        )

        self._pill_win = win
        self._pill_canvas = canvas
        self._pill_border_id = border_id
        self._pill_star_id = star_id
        self._pill_text_id = text_id

    def _clear_all(self) -> None:
        windows = list(self._edge_windows) + list(self._bracket_windows)
        if self._pill_win is not None:
            windows.append(self._pill_win)
        for win in windows:
            try:
                if win.winfo_exists():
                    win.destroy()
            except Exception:
                pass
        self._edge_windows.clear()
        self._edge_segments.clear()
        self._bracket_windows.clear()
        self._bracket_items.clear()
        self._pill_win = None
        self._pill_canvas = None
        self._pill_border_id = None
        self._pill_star_id = None
        self._pill_text_id = None

    def show(
        self,
        monitor: MonitorInfo,
        region: Region | None = None,
        state: OverlayState = "monitoring",
        pill_text: str | None = None,
    ) -> None:
        """Display pure-blue Google Lens border + 4 L-shaped corner brackets + floating pill."""
        self.hide()
        self._state = state
        self._return_state = "monitoring"
        self._flash_until = 0.0
        self._custom_pill_text = pill_text
        self._phase = 0.0
        self._last_tick = time.monotonic()

        t = self.border_thickness
        edge_specs: list[tuple[int, int, int, int, Literal["top", "bottom", "left", "right"], float, float]] = [
            (monitor.left, monitor.top, monitor.width, t, "top", 0.00, 0.30),
            (monitor.right - t, monitor.top + t, t, max(1, monitor.height - 2 * t), "right", 0.30, 0.50),
            (monitor.left, monitor.bottom - t, monitor.width, t, "bottom", 0.50, 0.80),
            (monitor.left, monitor.top + t, t, max(1, monitor.height - 2 * t), "left", 0.80, 1.00),
        ]
        for l, tp, w, h, orient, u0, u1 in edge_specs:
            self._edge_windows.append(
                self._create_edge_canvas_window(l, tp, w, h, orient, u0, u1)
            )

        # 4 Google Lens L-shaped corner brackets around region (or inset on monitor if full-screen)
        arm = self.bracket_arm
        if region is not None and region.width > 0 and region.height > 0:
            is_fullscreen_region = (
                abs(region.width - monitor.width) <= 20 and abs(region.height - monitor.height) <= 20
            )
            if is_fullscreen_region:
                inset = t + 10
                bx1, by1 = monitor.left + inset, monitor.top + inset
                bx2, by2 = monitor.right - inset - arm, monitor.bottom - inset - arm
            else:
                pad = 6
                bx1 = max(monitor.left + t, region.left - pad)
                by1 = max(monitor.top + t, region.top - pad)
                bx2 = min(monitor.right - t - arm, region.left + region.width + pad - arm)
                by2 = min(monitor.bottom - t - arm, region.top + region.height + pad - arm)

            corner_specs: list[tuple[int, int, Literal["tl", "tr", "bl", "br"], float]] = [
                (bx1, by1, "tl", 0.00),
                (bx2, by1, "tr", 0.25),
                (bx2, by2, "br", 0.50),
                (bx1, by2, "bl", 0.75),
            ]
            for cl, ct, cname, u_off in corner_specs:
                self._bracket_windows.append(
                    self._create_lens_corner_bracket(cl, ct, cname, u_off)
                )

        default_text = _STATE_CONFIG[state][4]
        self._create_status_pill(monitor, pill_text or default_text)

        self._visible = True
        self._schedule_tick()

    def set_state(
        self,
        state: OverlayState,
        flash_seconds: float = 0.0,
        pill_text: str | None = None,
    ) -> None:
        self._state = state
        self._custom_pill_text = pill_text
        if flash_seconds > 0.0:
            self._return_state = "monitoring"
            self._flash_until = time.monotonic() + flash_seconds
        else:
            self._flash_until = 0.0
        self._apply_frame()

    def _schedule_tick(self) -> None:
        if self._anim_after_id is not None:
            try:
                self.root.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None

        if self._visible and self.root.winfo_exists():
            self._apply_frame()
            self._anim_after_id = self.root.after(42, self._schedule_tick)

    def _apply_frame(self) -> None:
        if not self._visible:
            return

        now = time.monotonic()
        dt = min(0.15, max(0.0, now - self._last_tick))
        self._last_tick = now

        if self._flash_until > 0.0 and now >= self._flash_until:
            self._flash_until = 0.0
            self._state = self._return_state
            self._custom_pill_text = None

        stops, min_a, max_a, speed, default_text = _STATE_CONFIG.get(
            self._state, _STATE_CONFIG["monitoring"]
        )
        self._phase = (self._phase + dt * speed) % 1.0
        wave = 0.5 * (1.0 + math.sin(2.0 * math.pi * self._phase))
        alpha = min_a + (max_a - min_a) * wave

        for canvas, outer_id, inner_id, u in self._edge_segments:
            try:
                rgb = sample_gradient_rgb(stops, u - self._phase)
                canvas.itemconfig(outer_id, fill=_rgb_to_hex(rgb))
                canvas.itemconfig(inner_id, fill=_rgb_to_hex(_soften_rgb(rgb)))
            except Exception:
                pass

        for win in self._edge_windows:
            try:
                if win.winfo_exists():
                    win.attributes("-alpha", round(alpha, 3))
            except Exception:
                pass

        # Animate the 4 Google Lens corner brackets with pure-blue shimmer
        for canvas, item_ids, u_off in self._bracket_items:
            try:
                glow_rgb = sample_gradient_rgb(stops, u_off - self._phase)
                core_rgb = sample_gradient_rgb(stops, (u_off - self._phase + 0.15) % 1.0)
                canvas.itemconfig(item_ids[0], fill=_rgb_to_hex(glow_rgb))
                canvas.itemconfig(item_ids[1], fill=_rgb_to_hex(core_rgb))
            except Exception:
                pass

        bracket_alpha = min(0.95, max(0.55, alpha + 0.08))
        for win in self._bracket_windows:
            try:
                if win.winfo_exists():
                    win.attributes("-alpha", round(bracket_alpha, 3))
            except Exception:
                pass

        accent_hex = _rgb_to_hex(sample_gradient_rgb(stops, self._phase))
        if self._pill_canvas is not None and self._pill_win is not None:
            try:
                if self._pill_win.winfo_exists():
                    if self._pill_border_id is not None:
                        self._pill_canvas.itemconfig(self._pill_border_id, outline=accent_hex)
                    if self._pill_star_id is not None:
                        self._pill_canvas.itemconfig(self._pill_star_id, fill=accent_hex)
                    if self._pill_text_id is not None:
                        self._pill_canvas.itemconfig(
                            self._pill_text_id,
                            text=self._custom_pill_text or default_text,
                        )
            except Exception:
                pass

    def hide(self) -> None:
        self._visible = False
        if self._anim_after_id is not None:
            try:
                self.root.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None
        self._clear_all()

    def destroy(self) -> None:
        self.hide()


# ==============================================================================
# Native Win32 Per-Pixel Blurred Screen-Edge Aura Overlay (30 FPS, Click-Through)
# ==============================================================================

GlowStyle = Literal["aurora", "cyber_blue", "sakura"]
GlowState = Literal["idle", "monitoring", "thinking", "clicked", "error"]

GLOW_PALETTES: dict[str, list[_RGB]] = {
    "aurora": [
        (34, 211, 238),   # Cyan-400
        (99, 102, 241),   # Indigo-500
        (236, 72, 153),   # Pink-500 (Sakuga Magenta)
        (249, 115, 22),   # Coral Amber
        (16, 185, 129),   # Emerald-500
        (34, 211, 238),
    ],
    "cyber_blue": [
        (14, 165, 233),   # Sky-500
        (59, 130, 246),   # Blue-500
        (34, 211, 238),   # Cyan-400
        (37, 99, 235),    # Blue-600
        (96, 165, 250),   # Blue-400
        (14, 165, 233),
    ],
    "sakura": [
        (244, 114, 182),  # Pink-400
        (251, 113, 133),  # Rose-400
        (232, 121, 249),  # Fuchsia-400
        (251, 146, 60),   # Orange-400
        (244, 63, 94),    # Rose-500
        (244, 114, 182),
    ],
}

# state -> (speed_cycles_per_sec, base_alpha, rim_alpha, pulse_amp)
_GLOW_STATE_DYNAMICS: dict[str, tuple[float, float, float, float]] = {
    "idle": (0.14, 0.30, 0.56, 0.06),
    "monitoring": (0.28, 0.44, 0.78, 0.12),
    "thinking": (0.68, 0.56, 0.90, 0.16),
    "clicked": (0.45, 0.64, 0.95, 0.18),
    "error": (0.50, 0.54, 0.88, 0.14),
}


@dataclass(frozen=True)
class EdgeGeometry:
    """Precomputed alpha falloff & perimeter coordinates for one blurred edge strip."""

    edge: str
    width: int
    height: int
    glow_depth: int
    rim_profile: np.ndarray     # float32 (H, W) tight neon core blur
    halo_profile: np.ndarray    # float32 (H, W) wide Gaussian aura blur
    perimeter_u: np.ndarray     # float32 (H, W) normalized [0, 1) along screen perimeter
    u_1d: np.ndarray            # float32 (1, W) or (H, 1) 1D perimeter coords
    color_weight: np.ndarray    # float32 (H, W) (1 - 0.154 * rim_profile)
    white_bias: np.ndarray      # float32 (H, W) (255 * 0.154 * rim_profile)
    alpha_by_state: dict[str, np.ndarray]  # precomputed unmodulated alpha per state


def precompute_edge_geometry(
    edge: str,
    width: int,
    height: int,
    glow_depth: int,
) -> EdgeGeometry:
    """Precompute two-layer Gaussian falloff and continuous corner perimeter coords."""
    w = max(1, int(width))
    h = max(1, int(height))
    g = max(2, int(glow_depth))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if edge == "top":
        dist = yy.copy()
        left_mask = xx < g
        if np.any(left_mask):
            dx = (g - 1.0) - xx[left_mask]
            dy = (g - 1.0) - yy[left_mask]
            dist[left_mask] = np.maximum(0.0, (g - 1.0) - np.hypot(dx, dy))
        right_mask = xx >= (w - g)
        if np.any(right_mask):
            dx = xx[right_mask] - (w - g)
            dy = (g - 1.0) - yy[right_mask]
            dist[right_mask] = np.maximum(0.0, (g - 1.0) - np.hypot(dx, dy))
        u_1d = ((0.0 + 0.30 * (np.arange(w, dtype=np.float32) / max(1.0, float(w - 1)))) % 1.0)[None, :]
    elif edge == "bottom":
        dist = ((h - 1.0) - yy).copy()
        left_mask = xx < g
        if np.any(left_mask):
            dx = (g - 1.0) - xx[left_mask]
            dy = yy[left_mask]
            dist[left_mask] = np.maximum(0.0, (g - 1.0) - np.hypot(dx, dy))
        right_mask = xx >= (w - g)
        if np.any(right_mask):
            dx = xx[right_mask] - (w - g)
            dy = yy[right_mask]
            dist[right_mask] = np.maximum(0.0, (g - 1.0) - np.hypot(dx, dy))
        u_1d = ((0.80 - 0.30 * (np.arange(w, dtype=np.float32) / max(1.0, float(w - 1)))) % 1.0)[None, :]
    elif edge == "right":
        dist = (w - 1.0) - xx
        u_1d = ((0.30 + 0.20 * (np.arange(h, dtype=np.float32) / max(1.0, float(h - 1)))) % 1.0)[:, None]
    else:  # "left"
        dist = xx
        u_1d = ((1.00 - 0.20 * (np.arange(h, dtype=np.float32) / max(1.0, float(h - 1)))) % 1.0)[:, None]

    norm_d = np.clip(dist / max(1.0, float(g - 1)), 0.0, 1.0)

    # Smooth two-stage Gaussian falloff:
    # 1) rim_profile: tight bright core near screen edge (sigma ~ 0.14 * G)
    # 2) halo_profile: wide soft bloom fading cleanly to 0 at inner boundary (sigma ~ 0.44 * G)
    taper = np.power(np.maximum(0.0, 1.0 - norm_d), 1.65)
    rim_profile = (np.exp(-(norm_d * norm_d) / (2.0 * 0.14 * 0.14)) * taper).astype(np.float32)
    halo_profile = (np.exp(-(norm_d * norm_d) / (2.0 * 0.44 * 0.44)) * taper).astype(np.float32)

    # Ensure outermost inner pixel fades strictly to 0 so no hard cut line is ever visible
    inner_fade = np.clip((1.0 - norm_d) * 5.0, 0.0, 1.0).astype(np.float32)
    rim_profile *= inner_fade
    halo_profile *= inner_fade

    color_weight = (1.0 - 0.154 * rim_profile).astype(np.float32)
    white_bias = (255.0 * 0.154 * rim_profile).astype(np.float32)
    alpha_by_state = {
        st_name: (halo_profile * b_a + rim_profile * r_a).astype(np.float32)
        for st_name, (_, b_a, r_a, _) in _GLOW_STATE_DYNAMICS.items()
    }
    perimeter_u = np.broadcast_to(u_1d, (h, w)).copy()

    return EdgeGeometry(
        edge=edge,
        width=w,
        height=h,
        glow_depth=g,
        rim_profile=rim_profile,
        halo_profile=halo_profile,
        perimeter_u=perimeter_u,
        u_1d=u_1d.astype(np.float32),
        color_weight=color_weight,
        white_bias=white_bias,
        alpha_by_state=alpha_by_state,
    )


def _palette_array(style: str, state: str) -> np.ndarray:
    """Return palette colors shaped (N, 3) in RGB order matching state cues."""
    if state == "error":
        cols = [
            (239, 68, 68),
            (249, 115, 22),
            (244, 63, 94),
            (239, 68, 68),
        ]
    elif state == "clicked":
        cols = [
            (16, 185, 129),
            (52, 211, 153),
            (34, 211, 238),
            (16, 185, 129),
        ]
    else:
        cols = GLOW_PALETTES.get(style, GLOW_PALETTES["aurora"])
    return np.asarray(cols, dtype=np.float32)


_LUT_CACHE: dict[tuple[str, str], np.ndarray] = {}


def _get_palette_lut(style: str, state: str) -> np.ndarray:
    """Return cached 256-entry RGB float32 LUT shaped (256, 3) for (style, state)."""
    key = (style, state)
    lut = _LUT_CACHE.get(key)
    if lut is not None:
        return lut
    palette = _palette_array(style, state)
    n_seg = len(palette) - 1
    pos = np.linspace(0.0, float(n_seg), 256, endpoint=False, dtype=np.float32)
    idx = np.clip(pos.astype(np.int32), 0, n_seg - 1)
    frac = (pos - idx)[:, None]
    lut = (palette[idx] + (palette[idx + 1] - palette[idx]) * frac).astype(np.float32)
    _LUT_CACHE[key] = lut
    return lut


def render_edge_glow_bgra(
    geom: EdgeGeometry,
    phase: float,
    style: str = "aurora",
    state: str = "idle",
    opacity_scale: float = 1.0,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Render premultiplied BGRA (H, W, 4) uint8 buffer for a single monitor edge."""
    lut = _get_palette_lut(style, state)
    pulse_amp = _GLOW_STATE_DYNAMICS.get(state, _GLOW_STATE_DYNAMICS["idle"])[3]

    # 1D gradient LUT lookup + harmonic wave along the strip axis
    lut_idx = (((geom.u_1d + phase) * 256.0).astype(np.int32)) & 255
    rgb_1d = lut[lut_idx]  # shape (1, W, 3) or (H, 1, 3)
    fade = float(max(0.0, min(1.0, opacity_scale)))
    wave_1d = ((1.0 + pulse_amp * np.sin((geom.u_1d * 2.0 + phase * 3.0) * math.pi)) * fade).astype(
        np.float32
    )

    alpha_base = geom.alpha_by_state.get(state)
    if alpha_base is None:
        _, base_a, rim_a, _ = _GLOW_STATE_DYNAMICS["idle"]
        alpha_base = geom.halo_profile * base_a + geom.rim_profile * rim_a

    alpha = np.minimum(1.0, alpha_base * wave_1d)
    alpha_u8 = np.clip(np.rint(alpha * 255.0), 0.0, 255.0).astype(np.uint8)
    alpha_norm = alpha_u8.astype(np.float32) * (1.0 / 255.0)

    c_scale = geom.color_weight * alpha_norm
    w_add = geom.white_bias * alpha_norm

    if out is None:
        out = np.empty((geom.height, geom.width, 4), dtype=np.uint8)

    # Premultiply strictly against quantized alpha_norm and cap at alpha_u8 so B, G, R <= A
    out[..., 0] = np.minimum(alpha_u8, np.clip(np.floor(rgb_1d[..., 2] * c_scale + w_add), 0, 255).astype(np.uint8))
    out[..., 1] = np.minimum(alpha_u8, np.clip(np.floor(rgb_1d[..., 1] * c_scale + w_add), 0, 255).astype(np.uint8))
    out[..., 2] = np.minimum(alpha_u8, np.clip(np.floor(rgb_1d[..., 0] * c_scale + w_add), 0, 255).astype(np.uint8))
    out[..., 3] = alpha_u8
    return out


def build_edge_glow_bgra(
    edge: str,
    width: int,
    height: int,
    glow_depth: int = 36,
    phase: float = 0.0,
    style: str = "aurora",
    state: str = "idle",
    opacity_scale: float = 1.0,
) -> np.ndarray:
    """Convenience helper to precompute + render premultiplied BGRA (H, W, 4) in one call."""
    geom = precompute_edge_geometry(edge, width, height, glow_depth)
    return render_edge_glow_bgra(
        geom,
        phase=phase,
        style=style,
        state=state,
        opacity_scale=opacity_scale,
    )


# ---------------------------------------------------------------------------
# Win32 Layered Window Backend (64-bit safe ctypes declarations)
# ---------------------------------------------------------------------------

class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


_LRESULT = ctypes.c_ssize_t
_WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HANDLE),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HANDLE),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HANDLE),
    ]


_WIN32_READY = False
_WNDCLASS_ATOM = None
_WNDPROC_REF = None
_USER32 = None
_GDI32 = None
_KERNEL32 = None


def _ensure_win32_ready() -> bool:
    global _WIN32_READY, _WNDCLASS_ATOM, _WNDPROC_REF, _USER32, _GDI32, _KERNEL32
    if _WIN32_READY:
        return True
    if sys.platform != "win32":
        return False

    try:
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        kernel32 = ctypes.windll.kernel32

        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE

        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = _LRESULT

        user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wintypes.ATOM

        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND

        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL

        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL

        user32.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        user32.SetWindowPos.restype = wintypes.BOOL

        user32.UpdateLayeredWindow.argtypes = [
            wintypes.HWND, wintypes.HDC, ctypes.POINTER(_POINT), ctypes.POINTER(_SIZE),
            wintypes.HDC, ctypes.POINTER(_POINT), wintypes.COLORREF,
            ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
        ]
        user32.UpdateLayeredWindow.restype = wintypes.BOOL

        user32.GetDC.argtypes = [wintypes.HWND]
        user32.GetDC.restype = wintypes.HDC

        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        user32.ReleaseDC.restype = ctypes.c_int

        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND,
            wintypes.UINT, wintypes.UINT, wintypes.UINT,
        ]
        user32.PeekMessageW.restype = wintypes.BOOL

        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.TranslateMessage.restype = wintypes.BOOL

        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.restype = _LRESULT

        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL

        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = wintypes.HDC

        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        gdi32.DeleteDC.restype = wintypes.BOOL

        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = wintypes.HGDIOBJ

        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = wintypes.BOOL

        gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC, ctypes.POINTER(_BITMAPINFO), wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
        ]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP

        def _wnd_proc(hwnd, msg, wp, lp):
            return user32.DefWindowProcW(hwnd, msg, wp, lp)

        _WNDPROC_REF = _WNDPROC(_wnd_proc)
        h_inst = kernel32.GetModuleHandleW(None)
        cls_name = "SakugaEdgeGlowLayeredWnd"

        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.style = 0
        wc.lpfnWndProc = _WNDPROC_REF
        wc.cbClsExtra = 0
        wc.cbWndExtra = 0
        wc.hInstance = h_inst
        wc.hIcon = None
        wc.hCursor = None
        wc.hbrBackground = None
        wc.lpszMenuName = None
        wc.lpszClassName = cls_name
        wc.hIconSm = None

        atom = user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            # 1410 = ERROR_CLASS_ALREADY_EXISTS
            if ctypes.GetLastError() != 1410:
                return False

        _WNDCLASS_ATOM = cls_name
        _USER32 = user32
        _GDI32 = gdi32
        _KERNEL32 = kernel32
        _WIN32_READY = True
        return True
    except Exception:
        return False


class _LayeredStripWindow:
    """Single Win32 click-through layered window backed by a 32-bit top-down DIB."""

    def __init__(self, x: int, y: int, width: int, height: int) -> None:
        self.x = int(x)
        self.y = int(y)
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.hwnd = None
        self._mem_dc = None
        self._hbmp = None
        self._old_obj = None
        self._bits_ptr = ctypes.c_void_p()
        self._buf_bytes = self.width * self.height * 4
        self._visible = False
        self._create()

    def _create(self) -> None:
        WS_POPUP = 0x80000000
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        WDA_EXCLUDEFROMCAPTURE = 0x00000011

        ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        h_inst = _KERNEL32.GetModuleHandleW(None)
        hwnd = _USER32.CreateWindowExW(
            ex_style,
            _WNDCLASS_ATOM,
            "SakugaGlowEdge",
            WS_POPUP,
            self.x,
            self.y,
            self.width,
            self.height,
            None,
            None,
            h_inst,
            None,
        )
        if not hwnd:
            return
        self.hwnd = hwnd
        try:
            _USER32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass

        screen_dc = _USER32.GetDC(None)
        try:
            self._mem_dc = _GDI32.CreateCompatibleDC(screen_dc)
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = self.width
            bmi.bmiHeader.biHeight = -self.height  # top-down DIB
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = 0  # BI_RGB
            self._hbmp = _GDI32.CreateDIBSection(
                screen_dc,
                ctypes.byref(bmi),
                0,
                ctypes.byref(self._bits_ptr),
                None,
                0,
            )
            if self._mem_dc and self._hbmp:
                self._old_obj = _GDI32.SelectObject(self._mem_dc, self._hbmp)
        finally:
            _USER32.ReleaseDC(None, screen_dc)

    def blit(self, bgra: np.ndarray) -> None:
        if not self.hwnd or not self._mem_dc or not self._bits_ptr.value:
            return
        ctypes.memmove(self._bits_ptr.value, bgra.ctypes.data, self._buf_bytes)
        pt_dst = _POINT(self.x, self.y)
        sz = _SIZE(self.width, self.height)
        pt_src = _POINT(0, 0)
        blend = _BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        _USER32.UpdateLayeredWindow(
            self.hwnd,
            None,
            ctypes.byref(pt_dst),
            ctypes.byref(sz),
            self._mem_dc,
            ctypes.byref(pt_src),
            0,
            ctypes.byref(blend),
            2,  # ULW_ALPHA
        )
        if not self._visible:
            SW_SHOWNOACTIVATE = 4
            HWND_TOPMOST = wintypes.HWND(-1)
            SWP_NOACTIVATE = 0x0010
            SWP_SHOWWINDOW = 0x0040
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            _USER32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
            _USER32.SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
            self._visible = True

    def hide(self) -> None:
        if self.hwnd and self._visible:
            _USER32.ShowWindow(self.hwnd, 0)  # SW_HIDE
            self._visible = False

    def destroy(self) -> None:
        self.hide()
        if self._mem_dc and self._old_obj:
            try:
                _GDI32.SelectObject(self._mem_dc, self._old_obj)
            except Exception:
                pass
            self._old_obj = None
        if self._hbmp:
            try:
                _GDI32.DeleteObject(self._hbmp)
            except Exception:
                pass
            self._hbmp = None
        if self._mem_dc:
            try:
                _GDI32.DeleteDC(self._mem_dc)
            except Exception:
                pass
            self._mem_dc = None
        if self.hwnd:
            try:
                _USER32.DestroyWindow(self.hwnd)
            except Exception:
                pass
            self.hwnd = None


class ScreenEdgeGlowOverlay:
    """Thread-safe controller for the smooth blurred monitor-edge Sakuga aura glow."""

    def __init__(self, glow_depth: int = 34, headless: bool = False) -> None:
        self.glow_depth = max(16, int(glow_depth))
        self.headless = bool(headless or sys.platform != "win32")
        self._lock = threading.Lock()
        self._enabled = False
        self._style: str = "aurora"
        self._state: str = "idle"
        self._target_monitor_index: int = 0
        self._opacity: float = 0.0
        self._target_opacity: float = 0.0
        self._phase: float = 0.0
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._rebuild_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def style(self) -> str:
        with self._lock:
            return self._style

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def _ensure_thread(self) -> None:
        if self.headless:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="ScreenEdgeGlowThread",
            daemon=True,
        )
        self._thread.start()

    def show(
        self,
        monitor: MonitorInfo | int | None = None,
        style: str | None = None,
        state: str | None = None,
    ) -> None:
        with self._lock:
            prev_mon = self._target_monitor_index
            if isinstance(monitor, MonitorInfo):
                self._target_monitor_index = int(monitor.index)
            elif isinstance(monitor, int):
                self._target_monitor_index = max(0, int(monitor))
            if style in GLOW_PALETTES:
                self._style = style
            if state in _GLOW_STATE_DYNAMICS:
                self._state = state
            self._enabled = True
            self._target_opacity = 1.0
            if self._target_monitor_index != prev_mon:
                self._rebuild_event.set()
        if self.headless:
            self._opacity = 1.0
            return
        self._ensure_thread()
        self._wake_event.set()

    def set_state(self, state: str) -> None:
        if state not in _GLOW_STATE_DYNAMICS:
            return
        with self._lock:
            self._state = state
        self._wake_event.set()

    def set_palette(self, style: str) -> None:
        if style not in GLOW_PALETTES:
            return
        with self._lock:
            self._style = style
        self._wake_event.set()

    def set_monitor(self, monitor: MonitorInfo | int) -> None:
        idx = monitor.index if isinstance(monitor, MonitorInfo) else max(0, int(monitor))
        with self._lock:
            if idx != self._target_monitor_index:
                self._target_monitor_index = idx
                self._rebuild_event.set()
        self._wake_event.set()

    def hide(self) -> None:
        with self._lock:
            self._enabled = False
            self._target_opacity = 0.0
        if self.headless:
            self._opacity = 0.0
            return
        self._wake_event.set()

    def destroy(self) -> None:
        with self._lock:
            self._enabled = False
            self._target_opacity = 0.0
        self._stop_event.set()
        self._wake_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        self._thread = None

    def _resolve_monitor(self, monitor_index: int) -> MonitorInfo:
        mons = enumerate_monitors()
        for m in mons:
            if m.index == monitor_index:
                return m
        return mons[0]

    def _build_strips(self, mon: MonitorInfo) -> tuple[dict[str, _LayeredStripWindow], dict[str, EdgeGeometry]]:
        g = min(self.glow_depth, max(16, min(mon.width, mon.height) // 8))
        side_h = max(1, mon.height - 2 * g)
        rects = {
            "top": (mon.left, mon.top, mon.width, g),
            "bottom": (mon.left, mon.bottom - g, mon.width, g),
            "left": (mon.left, mon.top + g, g, side_h),
            "right": (mon.right - g, mon.top + g, g, side_h),
        }
        strips: dict[str, _LayeredStripWindow] = {}
        geoms: dict[str, EdgeGeometry] = {}
        for edge, (x, y, w, h) in rects.items():
            strips[edge] = _LayeredStripWindow(x, y, w, h)
            geoms[edge] = precompute_edge_geometry(edge, w, h, g)
        return strips, geoms

    @staticmethod
    def _pump_messages() -> None:
        msg = wintypes.MSG()
        PM_REMOVE = 0x0001
        while _USER32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            _USER32.TranslateMessage(ctypes.byref(msg))
            _USER32.DispatchMessageW(ctypes.byref(msg))

    def _run_loop(self) -> None:
        if not _ensure_win32_ready():
            return

        strips: dict[str, _LayeredStripWindow] = {}
        geoms: dict[str, EdgeGeometry] = {}
        out_bufs: dict[str, np.ndarray] = {}
        built_mon_idx: int | None = None
        last_ts = time.perf_counter()

        try:
            while not self._stop_event.is_set():
                now = time.perf_counter()
                dt = min(0.12, max(0.005, now - last_ts))
                last_ts = now

                with self._lock:
                    target_op = self._target_opacity
                    style = self._style
                    state = self._state
                    mon_idx = self._target_monitor_index

                # Smooth exponential fade-in / fade-out
                if self._opacity < target_op:
                    self._opacity = min(target_op, self._opacity + dt * 5.0)
                elif self._opacity > target_op:
                    self._opacity = max(target_op, self._opacity - dt * 6.0)

                if self._opacity <= 0.004 and target_op <= 0.0:
                    for s in strips.values():
                        s.hide()
                    self._pump_messages()
                    self._wake_event.wait(timeout=0.15)
                    self._wake_event.clear()
                    last_ts = time.perf_counter()
                    continue

                if self._rebuild_event.is_set() or built_mon_idx != mon_idx or not strips:
                    self._rebuild_event.clear()
                    for s in strips.values():
                        s.destroy()
                    mon = self._resolve_monitor(mon_idx)
                    strips, geoms = self._build_strips(mon)
                    out_bufs = {
                        edge: np.empty((gm.height, gm.width, 4), dtype=np.uint8)
                        for edge, gm in geoms.items()
                    }
                    built_mon_idx = mon.index

                speed = _GLOW_STATE_DYNAMICS.get(state, _GLOW_STATE_DYNAMICS["idle"])[0]
                self._phase = (self._phase + dt * speed) % 1.0

                for edge, strip in strips.items():
                    bgra = render_edge_glow_bgra(
                        geoms[edge],
                        phase=self._phase,
                        style=style,
                        state=state,
                        opacity_scale=self._opacity,
                        out=out_bufs[edge],
                    )
                    strip.blit(bgra)

                self._pump_messages()
                self._wake_event.wait(timeout=0.050)  # ~20 FPS (silky smooth, low CPU)
                self._wake_event.clear()
        finally:
            for s in strips.values():
                s.destroy()
