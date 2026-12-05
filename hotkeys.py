"""OS-level global hotkey listener (F8: Toggle, F9: Scan Once, F10: Emergency Stop)."""

from __future__ import annotations

import time
from typing import Any, Callable


class GlobalHotkeyManager:
    """Listens for OS-level function keys (F8/F9/F10) via pynput without stealing focus."""

    def __init__(
        self,
        on_toggle: Callable[[], None],
        on_scan_once: Callable[[], None],
        on_emergency_stop: Callable[[], None],
        debounce_seconds: float = 0.35,
    ) -> None:
        self.on_toggle = on_toggle
        self.on_scan_once = on_scan_once
        self.on_emergency_stop = on_emergency_stop
        self.debounce_seconds = debounce_seconds
        self._listener: Any = None
        self._last_trigger: dict[str, float] = {}
        self._enabled = False

    @property
    def is_running(self) -> bool:
        return self._enabled and self._listener is not None

    def start(self) -> tuple[bool, str]:
        if self.is_running:
            return True, "Phím tắt toàn cục đã bật (F8 / F9 / F10)."
        try:
            from pynput import keyboard
        except ImportError:
            return False, "Chưa cài pynput — bỏ qua phím tắt toàn cục."

        key_map = {
            keyboard.Key.f8: ("f8", self.on_toggle),
            keyboard.Key.f9: ("f9", self.on_scan_once),
            keyboard.Key.f10: ("f10", self.on_emergency_stop),
        }

        def _on_press(key: Any) -> None:
            if not self._enabled:
                return
            entry = key_map.get(key)
            if not entry:
                return
            name, callback = entry
            now = time.monotonic()
            if now - self._last_trigger.get(name, 0.0) < self.debounce_seconds:
                return
            self._last_trigger[name] = now
            try:
                callback()
            except Exception:
                pass

        try:
            self._enabled = True
            self._listener = keyboard.Listener(on_press=_on_press, daemon=True)
            self._listener.start()
            return True, "Đã bật phím tắt toàn cục: F8 (Chạy/Dừng) • F9 (Quét 1 lần) • F10 (Dừng khẩn cấp)."
        except Exception as exc:
            self._enabled = False
            self._listener = None
            return False, f"Không thể bật phím tắt toàn cục: {exc}"

    def stop(self) -> None:
        self._enabled = False
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
