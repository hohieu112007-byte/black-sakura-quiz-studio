"""Pure Win32 ctypes helpers for Per-Monitor DPI awareness and multi-monitor alignment."""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import sys


@dataclass(frozen=True)
class MonitorInfo:
    """Physical display geometry and DPI scaling metadata for a single monitor."""

    index: int
    name: str
    left: int
    top: int
    width: int
    height: int
    dpi_x: int
    dpi_y: int
    scale_pct: int
    is_primary: bool
    work_left: int | None = None
    work_top: int | None = None
    work_width: int | None = None
    work_height: int | None = None

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def safe_work_rect(self) -> tuple[int, int, int, int]:
        """Return monitor work-area rectangle (excluding Windows taskbar) or full monitor bounds."""
        if (
            self.work_left is not None
            and self.work_top is not None
            and self.work_width is not None
            and self.work_height is not None
            and self.work_width > 0
            and self.work_height > 0
        ):
            return self.work_left, self.work_top, self.work_width, self.work_height
        return self.left, self.top, self.width, self.height

    def label(self) -> str:
        role = "Chính" if self.is_primary else "Rời"
        return f"Màn {self.index} ({role}): {self.width}×{self.height} @ {self.scale_pct}%"


def enable_dpi_awareness() -> str:
    """Enable Per-Monitor V2 DPI awareness BEFORE importing/initializing Tkinter."""
    if sys.platform != "win32":
        return "non-windows"

    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return "SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)"
    except Exception:
        pass

    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return "SetProcessDpiAwareness(2)"
    except Exception:
        pass

    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return "SetProcessDPIAware()"
    except Exception:
        return "unavailable"


if sys.platform == "win32":
    class _RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class _POINT(ctypes.Structure):
        _fields_ = [
            ("x", ctypes.c_long),
            ("y", ctypes.c_long),
        ]

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", _RECT),
            ("rcWork", _RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", ctypes.c_wchar * 32),
        ]


def enumerate_monitors() -> list[MonitorInfo]:
    """Enumerate all connected monitors in physical pixel coordinates with per-monitor DPI."""
    if sys.platform != "win32":
        return [
            MonitorInfo(
                index=1,
                name="DISPLAY1",
                left=0,
                top=0,
                width=1920,
                height=1080,
                dpi_x=96,
                dpi_y=96,
                scale_pct=100,
                is_primary=True,
            )
        ]

    user32 = ctypes.windll.user32
    shcore = getattr(ctypes.windll, "shcore", None)
    collected: list[MonitorInfo] = []

    monitor_enum_proc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_RECT),
        ctypes.c_void_p,
    )

    user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MONITORINFOEXW)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL

    if shcore is not None:
        try:
            shcore.GetDpiForMonitor.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(wintypes.UINT),
                ctypes.POINTER(wintypes.UINT),
            ]
            shcore.GetDpiForMonitor.restype = ctypes.c_long
        except Exception:
            shcore = None

    def _callback(hmonitor: int, _hdc: int, _lprect: object, _dwdata: int) -> bool:
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not user32.GetMonitorInfoW(ctypes.c_void_p(hmonitor), ctypes.byref(info)):
            return True

        rc = info.rcMonitor
        rc_work = info.rcWork
        width = int(rc.right - rc.left)
        height = int(rc.bottom - rc.top)
        work_w = int(rc_work.right - rc_work.left)
        work_h = int(rc_work.bottom - rc_work.top)
        is_primary = bool(info.dwFlags & 1)

        dpi_x_val, dpi_y_val = 96, 96
        if shcore is not None:
            dx = wintypes.UINT(96)
            dy = wintypes.UINT(96)
            try:
                hr = shcore.GetDpiForMonitor(
                    ctypes.c_void_p(hmonitor),
                    0,  # MDT_EFFECTIVE_DPI
                    ctypes.byref(dx),
                    ctypes.byref(dy),
                )
                if hr == 0 and dx.value > 0:
                    dpi_x_val = int(dx.value)
                    dpi_y_val = int(dy.value) if dy.value > 0 else dpi_x_val
            except Exception:
                pass

        scale_pct = max(100, round((dpi_x_val / 96.0) * 100))
        collected.append(
            MonitorInfo(
                index=0,
                name=info.szDevice.strip() or "DISPLAY",
                left=int(rc.left),
                top=int(rc.top),
                width=width,
                height=height,
                dpi_x=dpi_x_val,
                dpi_y=dpi_y_val,
                scale_pct=scale_pct,
                is_primary=is_primary,
                work_left=int(rc_work.left) if work_w > 0 else int(rc.left),
                work_top=int(rc_work.top) if work_h > 0 else int(rc.top),
                work_width=work_w if work_w > 0 else width,
                work_height=work_h if work_h > 0 else height,
            )
        )
        return True

    try:
        user32.EnumDisplayMonitors.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            monitor_enum_proc,
            ctypes.c_void_p,
        ]
        user32.EnumDisplayMonitors.restype = wintypes.BOOL
        cb = monitor_enum_proc(_callback)
        user32.EnumDisplayMonitors(None, None, cb, None)
    except Exception:
        pass

    if not collected:
        w = int(user32.GetSystemMetrics(0)) or 1920
        h = int(user32.GetSystemMetrics(1)) or 1080
        return [
            MonitorInfo(
                index=1,
                name="DISPLAY1",
                left=0,
                top=0,
                width=w,
                height=h,
                dpi_x=96,
                dpi_y=96,
                scale_pct=100,
                is_primary=True,
            )
        ]

    # Primary monitor first, then left-to-right, top-to-bottom.
    collected.sort(key=lambda m: (0 if m.is_primary else 1, m.left, m.top))
    return [
        MonitorInfo(
            index=idx + 1,
            name=m.name,
            left=m.left,
            top=m.top,
            width=m.width,
            height=m.height,
            dpi_x=m.dpi_x,
            dpi_y=m.dpi_y,
            scale_pct=m.scale_pct,
            is_primary=m.is_primary,
            work_left=m.work_left,
            work_top=m.work_top,
            work_width=m.work_width,
            work_height=m.work_height,
        )
        for idx, m in enumerate(collected)
    ]


def compute_fullscreen_safe_region(mon: MonitorInfo) -> tuple[int, int, int, int]:
    """Compute a full-screen capture rect excluding Windows Taskbar & top browser tabs/toolbar."""
    wl, wt, ww, wh = mon.safe_work_rect
    scale = max(1.0, float(mon.scale_pct) / 100.0)
    top_trim = round(96 * scale)
    top_trim = min(top_trim, max(0, wh - max(120, int(wh * 0.60))))
    side_trim = min(max(6, round(8 * scale)), max(0, (ww - 200) // 2))
    bottom_trim = min(max(4, round(6 * scale)), max(0, wh - top_trim - 120))
    return (
        wl + side_trim,
        wt + top_trim,
        max(1, ww - 2 * side_trim),
        max(1, wh - top_trim - bottom_trim),
    )


def find_monitor_for_rect(
    left: int,
    top: int,
    width: int,
    height: int,
    monitors: list[MonitorInfo] | None = None,
) -> MonitorInfo | None:
    """Return the monitor with the largest overlap area with the given rectangle."""
    mons = monitors if monitors is not None else enumerate_monitors()
    if not mons:
        return None

    r_right = left + width
    r_bottom = top + height
    best_mon: MonitorInfo | None = None
    best_area = -1

    for mon in mons:
        ix1 = max(left, mon.left)
        iy1 = max(top, mon.top)
        ix2 = min(r_right, mon.right)
        iy2 = min(r_bottom, mon.bottom)
        if ix2 > ix1 and iy2 > iy1:
            area = (ix2 - ix1) * (iy2 - iy1)
            if area > best_area:
                best_area = area
                best_mon = mon

    if best_mon is not None:
        return best_mon

    cx = left + width / 2.0
    cy = top + height / 2.0
    return min(
        mons,
        key=lambda m: (cx - (m.left + m.width / 2.0)) ** 2 + (cy - (m.top + m.height / 2.0)) ** 2,
    )


def get_cursor_pos_physical() -> tuple[int, int]:
    """Return current OS cursor position in physical screen pixels."""
    if sys.platform != "win32":
        import pyautogui

        pos = pyautogui.position()
        return int(pos.x), int(pos.y)

    pt = _POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def set_cursor_pos_physical(x: int, y: int) -> bool:
    """Set OS cursor position directly in physical screen pixels."""
    if sys.platform != "win32":
        import pyautogui

        pyautogui.moveTo(int(x), int(y), _pause=False)
        return True

    return bool(ctypes.windll.user32.SetCursorPos(int(x), int(y)))


def get_toplevel_hwnd(widget_id: int) -> int:
    """Resolve the true top-level HWND for a Tkinter Toplevel window on Windows."""
    if sys.platform != "win32":
        return int(widget_id)
    user32 = ctypes.windll.user32
    user32.GetParent.argtypes = [ctypes.c_void_p]
    user32.GetParent.restype = ctypes.c_void_p
    parent = user32.GetParent(ctypes.c_void_p(widget_id))
    return int(parent) if parent else int(widget_id)


def get_window_physical_rect(hwnd: int) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) of an HWND in physical screen pixels."""
    if sys.platform != "win32":
        return (0, 0, 1920, 1080)
    rect = _RECT()
    ctypes.windll.user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
    ctypes.windll.user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect))
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def set_window_physical_rect(
    hwnd: int,
    left: int,
    top: int,
    width: int,
    height: int,
    topmost: bool = True,
) -> None:
    """Position and size a window in exact physical screen pixels (cross-DPI safe)."""
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    user32.SetWindowPos.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    insert_after = ctypes.c_void_p(-1 if topmost else 0)  # HWND_TOPMOST / HWND_TOP
    flags = 0x0010 | 0x0040  # SWP_NOACTIVATE | SWP_SHOWWINDOW
    user32.SetWindowPos(
        ctypes.c_void_p(hwnd),
        insert_after,
        int(left),
        int(top),
        max(1, int(width)),
        max(1, int(height)),
        flags,
    )


def make_window_clickthrough_and_capture_excluded(hwnd: int) -> None:
    """Make an overlay window click-through, non-activating, and hidden from screen capture."""
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    gwl_exstyle = -20
    ws_ex_layered = 0x00080000
    ws_ex_transparent = 0x00000020
    ws_ex_toolwindow = 0x00000080
    ws_ex_noactivate = 0x08000000

    user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
    user32.GetWindowLongW.restype = ctypes.c_long
    user32.SetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]
    user32.SetWindowLongW.restype = ctypes.c_long

    ex_style = user32.GetWindowLongW(ctypes.c_void_p(hwnd), gwl_exstyle)
    new_style = ex_style | ws_ex_layered | ws_ex_transparent | ws_ex_toolwindow | ws_ex_noactivate
    user32.SetWindowLongW(ctypes.c_void_p(hwnd), gwl_exstyle, new_style)

    try:
        # WDA_EXCLUDEFROMCAPTURE = 0x00000011 (Windows 10 2004+)
        user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), 0x00000011)
    except Exception:
        pass


def set_window_capture_excluded(hwnd: int, excluded: bool = True) -> bool:
    """Hide/show a window from mss/OS screen captures while keeping it visible to the user."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        # WDA_EXCLUDEFROMCAPTURE = 0x11, WDA_NONE = 0x00
        return bool(user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), 0x11 if excluded else 0x00))
    except Exception:
        return False
