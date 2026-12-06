"""OS-level mouse controller with Bezier trajectories, DPI verification & adaptive calibrated scroll."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Any, Sequence

import pyautogui

from display_utils import get_cursor_pos_physical, set_cursor_pos_physical

# Emergency stop: moving the mouse to any screen corner aborts PyAutoGUI actions.
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01


def _smoothstep(t: float) -> float:
    """Minimum-jerk easing curve in [0, 1] for natural human acceleration/deceleration."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def pick_target_point(
    center_x: int,
    center_y: int,
    bbox: Sequence[Sequence[float]] | None = None,
) -> tuple[int, int]:
    """Pick a click point near center with tiny human jitter clamped inside the inner 70% of bbox."""
    jitter_x = random.randint(-3, 3)
    jitter_y = random.randint(-2, 2)
    tx = int(center_x) + jitter_x
    ty = int(center_y) + jitter_y

    if bbox:
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        margin_x = (max_x - min_x) * 0.15
        margin_y = (max_y - min_y) * 0.15
        low_x = math.ceil(min_x + margin_x)
        high_x = math.floor(max_x - margin_x)
        low_y = math.ceil(min_y + margin_y)
        high_y = math.floor(max_y - margin_y)
        if low_x <= high_x:
            tx = max(low_x, min(high_x, tx))
        else:
            tx = int(center_x)
        if low_y <= high_y:
            ty = max(low_y, min(high_y, ty))
        else:
            ty = int(center_y)

    return tx, ty


def generate_bezier_path(
    start: tuple[float, float],
    end: tuple[float, float],
    steps: int | None = None,
) -> list[tuple[int, int]]:
    """Generate a natural cubic Bezier curve between start and end screen points."""
    x0, y0 = float(start[0]), float(start[1])
    x3, y3 = float(end[0]), float(end[1])
    dx = x3 - x0
    dy = y3 - y0
    distance = math.hypot(dx, dy)

    if distance < 2.0:
        return [(round(x3), round(y3))]

    if steps is None:
        steps = max(16, min(48, int(distance / 20.0) + 14))

    nx = -dy / distance
    ny = dx / distance
    arc_scale = min(85.0, max(10.0, distance * 0.18))
    side = random.choice((-1.0, 1.0))

    offset1 = side * random.uniform(0.35, 1.0) * arc_scale
    offset2 = side * random.uniform(-0.35, 0.85) * arc_scale

    c1x = x0 + dx * random.uniform(0.22, 0.38) + nx * offset1
    c1y = y0 + dy * random.uniform(0.22, 0.38) + ny * offset1
    c2x = x0 + dx * random.uniform(0.62, 0.82) + nx * offset2
    c2y = y0 + dy * random.uniform(0.62, 0.82) + ny * offset2

    points: list[tuple[int, int]] = []
    for i in range(1, steps + 1):
        t = _smoothstep(i / float(steps))
        u = 1.0 - t
        px = (u**3) * x0 + 3 * (u**2) * t * c1x + 3 * u * (t**2) * c2x + (t**3) * x3
        py = (u**3) * y0 + 3 * (u**2) * t * c1y + 3 * u * (t**2) * c2y + (t**3) * y3
        points.append((round(px), round(py)))

    points[-1] = (round(x3), round(y3))
    return points


@dataclass(frozen=True)
class ScrollPlan:
    """Computed adaptive scroll plan anchored to the next unseen or cut-off question."""

    scroll_x: int
    scroll_y: int
    wheel_amount: int
    steps: int
    desired_px: int
    anchor_text: str
    anchor_y: int
    px_per_notch: float
    reason: str


class ScrollCalibrator:
    """Self-calibrating pixel-to-wheel scroll planner adapting across 720p/1080p/2K/4K & split windows."""

    def __init__(self, initial_px_per_notch: float = 100.0) -> None:
        self._initial_px_per_notch = float(initial_px_per_notch)
        self.px_per_notch: float = float(initial_px_per_notch)
        self.calibrated: bool = False
        self.samples: int = 0

    def reset(self) -> None:
        self.px_per_notch = self._initial_px_per_notch
        self.calibrated = False
        self.samples = 0

    @staticmethod
    def _pick_anchor_line_from_block(block: Any) -> tuple[str, int]:
        """Choose the most distinctive line in a QuestionBlock to track across scrolls."""
        items = getattr(block, "items", None) or []
        best_text = str(getattr(block, "header_text", "") or "")
        best_y = int(getattr(block, "top_y", 0))
        # Prefer a longer question stem line over a short 'Câu 6:' header for reliable tracking.
        for it in items[:3]:
            txt = str(it.get("text", "")).strip()
            if len(txt) >= 16:
                return txt, int(it.get("center_y", best_y))
        if items:
            return str(items[0].get("text", best_text)).strip(), int(items[0].get("center_y", best_y))
        return best_text, best_y

    @staticmethod
    def _compute_content_scroll_point(region: Any, blocks: Sequence[Any]) -> tuple[int, int]:
        """Place scroll cursor safely inside the actual question column (handles left/right sidebars)."""
        xs: list[float] = []
        for blk in blocks:
            for it in getattr(blk, "items", None) or []:
                cx = it.get("center_x")
                if cx is not None:
                    xs.append(float(cx))

        if xs:
            xs.sort()
            median_x = xs[len(xs) // 2]
            margin = max(24, int(region.width * 0.06))
            scroll_x = int(max(region.left + margin, min(region.left + region.width - margin, median_x)))
        else:
            scroll_x = int(region.left + region.width * 0.42)

        scroll_y = int(region.top + region.height * 0.52)
        return scroll_x, scroll_y

    def compute_scroll_plan(
        self,
        region: Any,
        blocks: Sequence[Any],
        cut_off_block: Any | None = None,
    ) -> ScrollPlan:
        """Compute exact wheel delta to bring the next unseen/cut-off question to the top ~11% of viewport."""
        target_top_y = int(region.top + max(32, round(region.height * 0.11)))
        min_px = max(120, int(round(region.height * 0.25)))
        max_px = max(min_px + 40, int(round(region.height * 0.86)))

        anchor_text = ""
        anchor_y = int(region.top + region.height * 0.75)

        if cut_off_block is not None:
            # Bring the cut-off question's top edge cleanly to target_top_y so all its options reveal.
            raw_px = int(cut_off_block.top_y) - target_top_y
            anchor_text, anchor_y = self._pick_anchor_line_from_block(cut_off_block)
            reason = f"đưa câu cắt mép '{cut_off_block.header_text}' lên đầu khung"
        elif blocks:
            last_blk = blocks[-1]
            # Scroll the bottom of the last solved question just above target_top_y (+20px margin).
            raw_px = (int(last_blk.bottom_y) + 20) - target_top_y
            anchor_text, anchor_y = self._pick_anchor_line_from_block(last_blk)
            reason = f"cuộn qua '{last_blk.header_text}' để lộ trọn loạt câu mới"
        else:
            raw_px = int(round(region.height * 0.72))
            reason = "cuộn tiêu chuẩn 72% chiều cao khung"

        desired_px = max(min_px, min(max_px, raw_px))
        notches = max(1.5, desired_px / max(25.0, self.px_per_notch))
        # Clamp wheel delta to safe range (1.5 .. 22 notches).
        wheel_amount = -int(max(180, min(2640, round(notches * 120.0))))
        steps = max(3, min(8, int(round(abs(wheel_amount) / 220.0))))
        scroll_x, scroll_y = self._compute_content_scroll_point(region, blocks)

        return ScrollPlan(
            scroll_x=scroll_x,
            scroll_y=scroll_y,
            wheel_amount=wheel_amount,
            steps=steps,
            desired_px=desired_px,
            anchor_text=anchor_text,
            anchor_y=anchor_y,
            px_per_notch=round(self.px_per_notch, 1),
            reason=reason,
        )

    def update_calibration(
        self,
        before_y: int,
        after_y: int,
        wheel_amount: int,
    ) -> float | None:
        """Update px_per_notch from real observed pixel shift of an anchor OCR line."""
        moved_px = float(before_y - after_y)
        notches = abs(float(wheel_amount)) / 120.0
        if moved_px < 28.0 or notches < 0.5:
            return None

        measured = max(25.0, min(260.0, moved_px / notches))
        if not self.calibrated:
            self.px_per_notch = measured
            self.calibrated = True
        else:
            self.px_per_notch = 0.65 * measured + 0.35 * self.px_per_notch
        self.samples += 1
        return round(self.px_per_notch, 1)


class MouseController:
    """Performs OS-level mouse movement and clicking with cross-monitor DPI verification."""

    def __init__(self, dry_run: bool = False) -> None:
        pyautogui.FAILSAFE = True
        self.dry_run = bool(dry_run)

    def move_and_click(
        self,
        center_x: int,
        center_y: int,
        bbox: Sequence[Sequence[float]] | None = None,
        dry_run: bool = False,
        button: str = "left",
        click_count: int = 1,
    ) -> tuple[int, int]:
        """Move along a Bezier trajectory, verify physical cursor coords, and click."""
        target_x, target_y = pick_target_point(center_x, center_y, bbox=bbox)
        if dry_run or self.dry_run:
            return target_x, target_y

        start_x, start_y = get_cursor_pos_physical()
        path = generate_bezier_path((start_x, start_y), (target_x, target_y))
        distance = math.hypot(target_x - start_x, target_y - start_y)
        duration = min(0.42, max(0.15, distance / 2400.0 + random.uniform(0.03, 0.08)))
        step_delay = duration / max(1, len(path))

        for px, py in path:
            pyautogui.moveTo(px, py, _pause=False)
            time.sleep(step_delay)

        # Verify actual physical cursor position across mixed-DPI monitor boundaries.
        for _ in range(2):
            pyautogui.failSafeCheck()
            cur_x, cur_y = get_cursor_pos_physical()
            if abs(cur_x - target_x) <= 1 and abs(cur_y - target_y) <= 1:
                break
            set_cursor_pos_physical(target_x, target_y)
            time.sleep(0.01)

        time.sleep(random.uniform(0.025, 0.055))
        btn = button if button in ("left", "right", "middle") else "left"
        clicks = max(1, min(3, int(click_count)))
        if clicks == 1:
            pyautogui.click(button=btn)
        else:
            pyautogui.click(button=btn, clicks=clicks, interval=0.06)
        return target_x, target_y

    def drag_and_drop(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration: float = 0.35,
        dry_run: bool = False,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Move smoothly to start point, press left button, drag along Bezier path, and release."""
        sx, sy = int(start_x), int(start_y)
        ex, ey = int(end_x), int(end_y)
        if dry_run or self.dry_run:
            return (sx, sy), (ex, ey)

        cur_x, cur_y = get_cursor_pos_physical()
        approach = generate_bezier_path((cur_x, cur_y), (sx, sy))
        app_delay = 0.16 / max(1, len(approach))
        for px, py in approach:
            pyautogui.moveTo(px, py, _pause=False)
            time.sleep(app_delay)
        set_cursor_pos_physical(sx, sy)
        pyautogui.failSafeCheck()
        time.sleep(0.03)

        pyautogui.mouseDown(button="left", _pause=False)
        try:
            drag_path = generate_bezier_path((sx, sy), (ex, ey))
            drag_delay = max(0.18, min(1.5, float(duration))) / max(1, len(drag_path))
            for px, py in drag_path:
                pyautogui.failSafeCheck()
                pyautogui.moveTo(px, py, _pause=False)
                time.sleep(drag_delay)
            set_cursor_pos_physical(ex, ey)
            time.sleep(0.03)
        finally:
            pyautogui.mouseUp(button="left", _pause=False)
        return (sx, sy), (ex, ey)

    def scroll_down_at(self, x: int, y: int, amount: int = -520, steps: int = 4) -> None:
        """Move smoothly to (x, y) inside the quiz pane and scroll down naturally."""
        start_x, start_y = get_cursor_pos_physical()
        path = generate_bezier_path((start_x, start_y), (x, y))
        step_delay = 0.20 / max(1, len(path))
        for px, py in path:
            pyautogui.moveTo(px, py, _pause=False)
            time.sleep(step_delay)

        set_cursor_pos_physical(x, y)
        time.sleep(0.035)
        steps = max(1, int(steps))
        base_step = int(amount / steps)
        remainder = int(amount - base_step * steps)
        for i in range(steps):
            pyautogui.failSafeCheck()
            delta = base_step + (remainder if i == steps - 1 else 0)
            if delta != 0:
                pyautogui.scroll(delta)
            time.sleep(random.uniform(0.045, 0.085))
