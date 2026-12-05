"""Option 1: Direct OS-level PC/UIA accessibility scanner & Layer-0 Frame Delta Gate."""

from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import pyautogui

from display_utils import set_cursor_pos_physical
from mouse_controller import MouseController, pick_target_point
from ocr_engine import Region, normalize_whitespace

_UIA_READABLE_TYPES = {
    "Text",
    "RadioButton",
    "CheckBox",
    "Button",
    "ListItem",
    "Hyperlink",
    "Edit",
    "Document",
    "Custom",
    "MenuItem",
}


def compute_frame_delta(img_a: Image.Image | None, img_b: Image.Image | None) -> float:
    """Return fast 64x36 grayscale mean absolute pixel delta in [0, 255]."""
    if img_a is None or img_b is None:
        return 255.0
    a_small = img_a.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
    b_small = img_b.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
    arr_a = np.asarray(a_small, dtype=np.float32)
    arr_b = np.asarray(b_small, dtype=np.float32)
    return float(np.mean(np.abs(arr_a - arr_b)))


def _rects_overlap(
    r1_left: int,
    r1_top: int,
    r1_right: int,
    r1_bottom: int,
    region: Region,
) -> bool:
    reg_right = region.left + region.width
    reg_bottom = region.top + region.height
    return not (
        r1_right <= region.left
        or r1_left >= reg_right
        or r1_bottom <= region.top
        or r1_top >= reg_bottom
    )


def scan_region_uia(
    region: Region,
    exclude_pid: int | None = None,
    max_nodes: int = 260,
    timeout_sec: float = 0.45,
) -> tuple[list[dict[str, Any]], str]:
    """Read interactive & text nodes directly via Windows UI Automation inside region."""
    if sys.platform != "win32":
        return [], ""

    try:
        from pywinauto import Desktop
    except Exception:
        return [], ""

    own_pid = os.getpid() if exclude_pid is None else int(exclude_pid)
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    cx = int(region.left + region.width // 2)
    cy = int(region.top + region.height // 2)

    try:
        desktop = Desktop(backend="uia")
        elem = desktop.from_point(cx, cy)
        if elem is None:
            return [], ""
        try:
            root_win = elem.top_level_parent()
        except Exception:
            root_win = elem
        if root_win is None:
            return [], ""
        try:
            if int(root_win.process_id()) == own_pid:
                return [], ""
        except Exception:
            pass
    except Exception:
        return [], ""

    raw_items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()

    def _try_get_rect(wrapper: Any) -> tuple[int, int, int, int] | None:
        try:
            rect = wrapper.rectangle()
            l, t, r, b = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
            if r <= l or b <= t:
                return None
            return (l, t, r, b)
        except Exception:
            return None

    # Prefer narrowing to overlapping browser Document pane when available
    search_root = root_win
    try:
        for doc in root_win.descendants(control_type="Document", depth=6):
            d_rect = _try_get_rect(doc)
            if d_rect and _rects_overlap(d_rect[0], d_rect[1], d_rect[2], d_rect[3], region):
                search_root = doc
                break
    except Exception:
        search_root = root_win

    def _collect_node(wrapper: Any, rect_tuple: tuple[int, int, int, int] | None) -> None:
        if len(raw_items) >= max_nodes or time.monotonic() > deadline:
            return
        try:
            info = wrapper.element_info
            ctype = str(getattr(info, "control_type", "") or "")
            if ctype and ctype not in _UIA_READABLE_TYPES:
                return
            txt = normalize_whitespace(str(wrapper.window_text() or ""))
            if not txt:
                txt = normalize_whitespace(str(getattr(info, "name", "") or ""))
            if not txt or len(txt) > 500:
                return
            if rect_tuple is None:
                return
            l, t, r, b = rect_tuple
            if (r - l) < 4 or (b - t) < 4:
                return
            if not _rects_overlap(l, t, r, b, region):
                return
            nx = int((l + r) // 2)
            ny = int((t + b) // 2)
            if not region.contains_point(nx, ny):
                return
            dedup_key = (txt, nx // 12, ny // 12)
            if dedup_key in seen_keys:
                return
            seen_keys.add(dedup_key)
            bbox = [
                [float(l), float(t)],
                [float(r), float(t)],
                [float(r), float(b)],
                [float(l), float(b)],
            ]
            raw_items.append(
                {
                    "index": 0,
                    "text": txt,
                    "score": 1.0,
                    "bbox": bbox,
                    "center_x": nx,
                    "center_y": ny,
                    "control_type": ctype or "Text",
                    "source": "uia",
                }
            )
        except Exception:
            return

    # Bounding-box-pruned BFS avoids descending into off-screen browser toolbars/tabs
    queue: list[tuple[Any, int]] = [(search_root, 0)]
    max_depth = 18
    while queue and len(raw_items) < max_nodes and time.monotonic() <= deadline:
        cur_node, depth = queue.pop(0)
        rect_tuple = _try_get_rect(cur_node)
        if rect_tuple is not None and not _rects_overlap(
            rect_tuple[0], rect_tuple[1], rect_tuple[2], rect_tuple[3], region
        ):
            continue
        if depth > 0:
            _collect_node(cur_node, rect_tuple)
        if depth >= max_depth:
            continue
        try:
            children = cur_node.children()
        except Exception:
            children = []
        for ch in children:
            if len(raw_items) >= max_nodes or time.monotonic() > deadline:
                break
            queue.append((ch, depth + 1))

    raw_items.sort(key=lambda it: (int(it["center_y"]), int(it["center_x"])))
    for idx, it in enumerate(raw_items):
        it["index"] = idx

    joined = "\n".join(it["text"] for it in raw_items)
    return raw_items, joined


def fast_click_point(
    center_x: int,
    center_y: int,
    mouse_controller: MouseController,
    bbox: Any = None,
    instant: bool = True,
) -> tuple[int, int]:
    """Click target quickly (~15ms physical move+click) or via human Bezier curve."""
    if not instant or getattr(mouse_controller, "dry_run", False):
        return mouse_controller.move_and_click(
            center_x=center_x,
            center_y=center_y,
            bbox=bbox,
        )

    tx, ty = pick_target_point(center_x, center_y, bbox=bbox)
    set_cursor_pos_physical(tx, ty)
    time.sleep(0.012)
    pyautogui.click(_pause=False)
    return int(tx), int(ty)
