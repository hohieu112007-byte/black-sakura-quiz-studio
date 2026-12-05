"""OS-level Open edX / LMS auto lesson navigation (video-end detection, tab icon classifier & Next Page)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from ocr_engine import (
    OCREngine,
    Region,
    _find_color_boxes,
    _red_button_mask,
    match_action_button_text,
    normalize_whitespace,
    strip_vietnamese_accents,
    text_similarity,
)

_TIMESTAMP_RE = re.compile(
    r"\b(\d{1,2}:\d{2}(?::\d{2})?)\s*/\s*(\d{1,2}:\d{2}(?::\d{2})?)\b"
)


@dataclass(frozen=True)
class VideoProgress:
    """Parsed video playback progress (current_sec / total_sec) from screen OCR."""

    current_sec: int
    total_sec: int
    raw_text: str
    bbox: list[list[float]] | None = None
    center_x: int = 0
    center_y: int = 0

    @property
    def is_ended(self) -> bool:
        return self.total_sec >= 3 and self.current_sec >= max(1, self.total_sec - 2)


@dataclass(frozen=True)
class LessonTab:
    """Single unit tab in the top sequence bar (active red or inactive light tab)."""

    index: int
    kind: str  # "pencil" | "film" | "unknown"
    is_active: bool
    center_x: int
    center_y: int
    bbox: list[list[float]]
    confidence: float = 0.0


@dataclass(frozen=True)
class LessonAction:
    """Next OS-level click action planned by LessonNavigationTracker."""

    action: str  # "click_pencil_tab" | "click_last_film_tab" | "click_next_page" | "click_play_video" | "none"
    target_x: int = 0
    target_y: int = 0
    bbox: list[list[float]] | None = None
    reason: str = ""
    tab_index: int | None = None


def _build_canonical_templates() -> tuple[np.ndarray, np.ndarray]:
    """Build normalized 16x16 canonical templates for Open edX filmstrip (🎞) and pencil-box (✎) icons."""
    film = np.zeros((16, 16), dtype=np.float32)
    # Outer frame + double vertical sprocket walls + horizontal center divider
    film[1:15, 1:3] = 1.0
    film[1:15, 13:15] = 1.0
    film[1:3, 1:15] = 1.0
    film[13:15, 1:15] = 1.0
    film[1:15, 4:5] = 1.0
    film[1:15, 11:12] = 1.0
    film[7:9, 4:12] = 1.0
    # Sprocket rungs on left & right rails
    for r in (4, 7, 10):
        film[r : r + 2, 1:5] = 1.0
        film[r : r + 2, 11:15] = 1.0

    pencil = np.zeros((16, 16), dtype=np.float32)
    # Open square box in bottom-left [1..12, 3..14]
    pencil[3:15, 1:3] = 1.0
    pencil[13:15, 1:13] = 1.0
    pencil[3:5, 1:9] = 1.0
    pencil[8:15, 11:13] = 1.0
    # Diagonal pencil shaft from center-left (6,9) to top-right (14,1)
    for k in range(9):
        r = max(1, min(14, 10 - k))
        c = max(1, min(14, 6 + k))
        pencil[r : min(16, r + 2), c : min(16, c + 2)] = 1.0

    return film, pencil


_TEMPLATE_FILM, _TEMPLATE_PENCIL = _build_canonical_templates()


def _hms_to_seconds(ts: str) -> int | None:
    parts = ts.strip().split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None
    if any(n < 0 for n in nums):
        return None
    if len(nums) == 2:
        m, s = nums
        if s >= 60:
            return None
        return m * 60 + s
    h, m, s = nums
    if m >= 60 or s >= 60:
        return None
    return h * 3600 + m * 60 + s


def parse_timestamp_text(text: str) -> tuple[int, int, str] | None:
    """Extract (current_sec, total_sec, matched_str) from strings like '15:22 / 15:23'."""
    if not text:
        return None
    m = _TIMESTAMP_RE.search(text)
    if not m:
        return None
    cur = _hms_to_seconds(m.group(1))
    tot = _hms_to_seconds(m.group(2))
    if cur is None or tot is None or tot < 3:
        return None
    if cur > tot + 2:
        return None
    return cur, tot, m.group(0)


def find_video_player_rect(
    image: Image.Image | None,
    ocr_items: list[dict[str, Any]] | None = None,
    region: Region | None = None,
) -> tuple[int, int, int, int] | None:
    """Locate the video player rectangle (x, y, w, h) in image-relative pixels."""
    if image is None:
        return None
    img_rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(img_rgb, dtype=np.int16)
    h_img, w_img = arr.shape[:2]
    if w_img < 200 or h_img < 150:
        return None

    # Locate dark horizontal control bar near bottom of video player (luminance < 55),
    # excluding the bottom 6% Windows taskbar in full-screen captures.
    lum = (arr[:, :, 0] * 30 + arr[:, :, 1] * 59 + arr[:, :, 2] * 11) // 100
    dark_mask = lum < 55

    start_row = int(h_img * 0.25)
    end_row = int(h_img * 0.94)
    row_dark_ratio = dark_mask[start_row:end_row, :].mean(axis=1)
    wide_dark_rows = np.flatnonzero(row_dark_ratio >= 0.35)
    if len(wide_dark_rows) >= 6:
        bottom_bar_y = int(start_row + wide_dark_rows[-1])
        # Find horizontal span of dark pixels on the control bar
        bar_band = dark_mask[max(start_row, bottom_bar_y - 12) : bottom_bar_y + 1, :]
        col_hits = np.flatnonzero(bar_band.mean(axis=0) >= 0.45)
        if len(col_hits) >= int(w_img * 0.30):
            vx1 = int(col_hits[0])
            vx2 = int(col_hits[-1])
            vw = vx2 - vx1 + 1
            # Estimate player top from standard 16:9 aspect ratio or 'Video' OCR label above
            est_h = int(round(vw * 9.0 / 16.0))
            vy1 = max(int(h_img * 0.14), bottom_bar_y - est_h)
            if ocr_items and region is not None:
                for it in ocr_items:
                    txt = strip_vietnamese_accents(normalize_whitespace(it.get("text", ""))).lower()
                    if txt == "video":
                        rel_y = int(it["center_y"]) - region.top + 14
                        if int(h_img * 0.10) <= rel_y < bottom_bar_y - 120:
                            vy1 = rel_y
                            break
            vh = bottom_bar_y - vy1 + 1
            if vw >= int(w_img * 0.30) and vh >= int(h_img * 0.22):
                return (vx1, vy1, vw, vh)

    # Fallback when paused video has no bottom dark bar yet: anchor below 'Video' heading
    if ocr_items and region is not None:
        for it in ocr_items:
            txt = strip_vietnamese_accents(normalize_whitespace(it.get("text", ""))).lower()
            if txt == "video":
                vx1 = max(int(w_img * 0.08), int(it["center_x"]) - region.left - 30)
                vy1 = int(it["center_y"]) - region.top + 18
                vw = min(w_img - vx1 - int(w_img * 0.05), int(w_img * 0.72))
                vh = min(end_row - vy1, int(round(vw * 9.0 / 16.0)))
                if vw >= 300 and vh >= 160 and vy1 + vh <= end_row:
                    return (vx1, vy1, vw, vh)

    return None


def _find_youtube_play_button(
    image: Image.Image | None,
    region: Region,
    ocr_items: list[dict[str, Any]] | None = None,
) -> tuple[int, int, list[list[float]]] | None:
    """Locate a centered red OR dark-gray YouTube Play button (▶ inside rounded rectangle)."""
    if image is None:
        return None
    img_rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(img_rgb)
    h_img, w_img = arr.shape[:2]
    if w_img < 200 or h_img < 150:
        return None

    y_top = int(h_img * 0.20)
    y_bot = int(h_img * 0.90)
    mid_arr = arr[y_top:y_bot, :]
    player_rect = find_video_player_rect(image, ocr_items=ocr_items, region=region)

    def _scan_candidates(mask: np.ndarray, is_dark_style: bool) -> tuple[int, int, list[list[float]]] | None:
        boxes = _find_color_boxes(
            mask,
            min_w=34,
            min_h=22,
            max_w=145,
            max_h=95,
            min_fill=0.45,
        )
        for bx, by, bw, bh, _ in boxes:
            ratio = bw / float(max(1, bh))
            if not (1.10 <= ratio <= 2.15):
                continue
            abs_y = y_top + by
            bcx = bx + bw // 2
            bcy = abs_y + bh // 2
            cx = int(region.left + bcx)
            cy = int(region.top + bcy)
            if not region.contains_point(cx, cy):
                continue
            # Ensure it does not overlap OCR text (a YouTube Play badge only has the ▶ triangle)
            if ocr_items and any(
                abs(int(it["center_x"]) - cx) <= bw // 2 + 4 and abs(int(it["center_y"]) - cy) <= bh // 2 + 4
                for it in ocr_items
            ):
                continue
            # Check for bright white play triangle inside center of the badge
            patch = arr[
                abs_y + int(bh * 0.20) : abs_y + int(bh * 0.80),
                bx + int(bw * 0.25) : bx + int(bw * 0.75),
            ]
            if patch.size == 0:
                continue
            white_mask = patch.min(axis=2) >= 180
            white_ratio = float(white_mask.mean())
            if not (0.04 <= white_ratio <= 0.45):
                continue
            if is_dark_style:
                # Must lie near the center of the detected player (or viewport center)
                if player_rect is not None:
                    vx, vy, vw, vh = player_rect
                    if (
                        abs(bcx - (vx + vw * 0.5)) > vw * 0.24
                        or abs(bcy - (vy + vh * 0.5)) > vh * 0.26
                    ):
                        continue
                else:
                    if not (
                        0.25 * w_img <= bcx <= 0.75 * w_img
                        and 0.25 * h_img <= bcy <= 0.80 * h_img
                    ):
                        continue
                # Right-pointing ▶ triangle must have wider white area on left half than right tip
                mid_col = max(1, white_mask.shape[1] // 2)
                left_white = int(white_mask[:, :mid_col].sum())
                right_white = int(white_mask[:, mid_col:].sum())
                if left_white < max(4, int(right_white * 1.15)):
                    continue
                # All 4 outer border rims of unhovered YouTube badge must be dark neutral charcoal
                rim_y = max(2, bh // 7)
                rim_x = max(2, bw // 7)
                rims = (
                    arr[abs_y : abs_y + rim_y, bx + 4 : bx + bw - 4],
                    arr[abs_y + bh - rim_y : abs_y + bh, bx + 4 : bx + bw - 4],
                    arr[abs_y + 4 : abs_y + bh - 4, bx : bx + rim_x],
                    arr[abs_y + 4 : abs_y + bh - 4, bx + bw - rim_x : bx + bw],
                )
                if any(r_patch.size == 0 or float(r_patch.max(axis=2).mean()) > 95.0 for r_patch in rims):
                    continue
            bbox = [
                [float(region.left + bx), float(region.top + abs_y)],
                [float(region.left + bx + bw), float(region.top + abs_y)],
                [float(region.left + bx + bw), float(region.top + abs_y + bh)],
                [float(region.left + bx), float(region.top + abs_y + bh)],
            ]
            return cx, cy, bbox
        return None

    # 1. Red YouTube Play button (hovered/active)
    red_hit = _scan_candidates(_red_button_mask(mid_arr), is_dark_style=False)
    if red_hit is not None:
        return red_hit

    # 2. Dark charcoal translucent YouTube Play button (default unhovered state!)
    arr16 = mid_arr.astype(np.int16)
    lum = (arr16[:, :, 0] * 30 + arr16[:, :, 1] * 59 + arr16[:, :, 2] * 11) // 100
    chroma = arr16.max(axis=2) - arr16.min(axis=2)
    dark_btn_mask = (lum <= 80) & (chroma <= 24)
    return _scan_candidates(dark_btn_mask, is_dark_style=True)


def detect_video_progress(
    ocr_items: list[dict[str, Any]],
    image: Image.Image | None = None,
    region: Region | None = None,
    ocr_engine: OCREngine | None = None,
) -> VideoProgress | None:
    """Detect current/total video timestamp from OCR items, with bottom-bar crop fallback."""
    for it in ocr_items:
        parsed = parse_timestamp_text(it.get("text", ""))
        if parsed is not None:
            cur, tot, raw = parsed
            return VideoProgress(
                current_sec=cur,
                total_sec=tot,
                raw_text=raw,
                bbox=it.get("bbox"),
                center_x=int(it.get("center_x", 0)),
                center_y=int(it.get("center_y", 0)),
            )

    # Fallback: crop bottom-left dark control bar of the video player and run inverted OCR
    if image is None or region is None or ocr_engine is None:
        return None
    player_rect = find_video_player_rect(image, ocr_items=ocr_items, region=region)
    if player_rect is None:
        return None
    vx, vy, vw, vh = player_rect
    bar_h = max(36, min(72, int(round(vh * 0.14))))
    crop_x1 = max(0, vx)
    crop_y1 = max(0, vy + vh - bar_h)
    crop_x2 = min(image.width, vx + min(vw, 340))
    crop_y2 = min(image.height, vy + vh + 4)
    if crop_x2 - crop_x1 < 60 or crop_y2 - crop_y1 < 18:
        return None

    strip = image.crop((crop_x1, crop_y1, crop_x2, crop_y2)).convert("RGB")
    inv = ImageOps.invert(strip)
    up = inv.resize((inv.width * 2, inv.height * 2), Image.Resampling.LANCZOS)
    sub_items, sub_txt = ocr_engine.scan_image(up)
    for sit in sub_items:
        parsed = parse_timestamp_text(sit.get("text", ""))
        if parsed is not None:
            cur, tot, raw = parsed
            cx = region.left + crop_x1 + int(sit.get("center_x", 60) / 2.0)
            cy = region.top + crop_y1 + int(sit.get("center_y", bar_h // 2) / 2.0)
            return VideoProgress(
                current_sec=cur,
                total_sec=tot,
                raw_text=raw,
                bbox=None,
                center_x=cx,
                center_y=cy,
            )
    parsed_full = parse_timestamp_text(sub_txt)
    if parsed_full is not None:
        cur, tot, raw = parsed_full
        return VideoProgress(
            current_sec=cur,
            total_sec=tot,
            raw_text=raw,
            bbox=None,
            center_x=region.left + crop_x1 + 80,
            center_y=region.top + crop_y1 + bar_h // 2,
        )
    return None


def find_video_play_point(
    image: Image.Image | None,
    region: Region,
    ocr_items: list[dict[str, Any]],
) -> tuple[int, int, list[list[float]] | None] | None:
    """Return a safe click coordinate to start/resume playback on the visible video player."""
    # 1. Explicit red YouTube Play button (▶) inside the player area
    yt_btn = _find_youtube_play_button(image, region, ocr_items=ocr_items)
    if yt_btn is not None:
        return yt_btn

    # 2. Center of the detected video player rectangle (works for YouTube & HTML5 embeds)
    rect = find_video_player_rect(image, ocr_items=ocr_items, region=region)
    if rect is not None:
        vx, vy, vw, vh = rect
        cx = int(region.left + vx + vw // 2)
        cy = int(region.top + vy + vh // 2)
        if region.contains_point(cx, cy):
            pad_x = max(12, vw // 6)
            pad_y = max(12, vh // 6)
            bbox = [
                [float(cx - pad_x), float(cy - pad_y)],
                [float(cx + pad_x), float(cy - pad_y)],
                [float(cx + pad_x), float(cy + pad_y)],
                [float(cx - pad_x), float(cy + pad_y)],
            ]
            return cx, cy, bbox

    # 3. Fallback: play button just left of the timestamp '0:00 / MM:SS'
    prog = detect_video_progress(ocr_items)
    if prog is not None and prog.bbox:
        xs = [float(pt[0]) for pt in prog.bbox]
        ys = [float(pt[1]) for pt in prog.bbox]
        px = int(min(xs) - 26)
        py = int(round(0.5 * (min(ys) + max(ys))))
        if region.contains_point(px, py):
            return px, py, None
    return None


def _corr_score(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cosine/correlation similarity in [0, 1] between two 16x16 binary masks."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def classify_tab_icon(
    tab_rgb: np.ndarray,
    is_active_red: bool,
) -> tuple[str, float]:
    """Classify a single unit tab's centered icon as 'pencil' (✎), 'film' (🎞), or 'empty'."""
    if tab_rgb.size == 0 or tab_rgb.ndim != 3:
        return "empty", 0.0
    th, tw = tab_rgb.shape[:2]
    if tw < 16 or th < 12:
        return "empty", 0.0

    # Inner region excludes tab outer borders
    ix1, ix2 = int(round(tw * 0.20)), int(round(tw * 0.80))
    iy1, iy2 = int(round(th * 0.14)), int(round(th * 0.86))
    inner = tab_rgb[iy1:iy2, ix1:ix2]
    if inner.size == 0:
        return "empty", 0.0

    inner_f = inner.astype(np.float32)
    if is_active_red:
        # White icon on solid red background -> high G+B channel
        sig = 0.5 * (inner_f[:, :, 1] + inner_f[:, :, 2])
        lo = float(np.percentile(sig, 25))
        hi = float(np.percentile(sig, 98))
        if hi - lo < 30.0:
            return "empty", 0.0
        fg = sig > (lo + 0.42 * (hi - lo))
    else:
        # Dark icon on light white/gray background (reject low-contrast empty background/moire)
        gray = 0.299 * inner_f[:, :, 0] + 0.587 * inner_f[:, :, 1] + 0.114 * inner_f[:, :, 2]
        bg = float(np.percentile(gray, 80))
        p5 = float(np.percentile(gray, 5))
        lo = float(np.percentile(gray, 2))
        if (bg - p5) < 92.0 or p5 > 135.0:
            return "empty", 0.0
        thresh = bg - max(52.0, 0.50 * (bg - lo))
        fg = gray < thresh

    fg_count = int(fg.sum())
    if fg_count < 14:
        return "empty", 0.0

    # Keep only substantial icon strokes near the center of the tab (drops stray moire specks)
    try:
        import cv2

        num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
        if num_cc > 1:
            icx, icy = inner.shape[1] * 0.5, inner.shape[0] * 0.5
            min_cc_area = max(5, int(round(fg_count * 0.06)))
            keep = np.zeros_like(fg, dtype=bool)
            for cid in range(1, num_cc):
                cx_c, cy_c = float(centroids[cid][0]), float(centroids[cid][1])
                area_c = int(stats[cid, cv2.CC_STAT_AREA])
                if (
                    area_c >= min_cc_area
                    and abs(cx_c - icx) <= inner.shape[1] * 0.36
                    and abs(cy_c - icy) <= inner.shape[0] * 0.40
                ):
                    keep |= labels == cid
            if int(keep.sum()) >= 14:
                fg = keep
    except Exception:
        pass

    ys, xs = np.where(fg)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    gh = y_max - y_min + 1
    gw = x_max - x_min + 1
    if gw < 6 or gh < 6:
        return "empty", 0.0

    # A sequence tab icon is compact, roughly square, and vertically centered inside the tab
    aspect = gw / float(gh)
    if aspect < 0.55 or aspect > 1.85:
        return "empty", 0.0
    if gw > int(tw * 0.52) or gh > int(th * 0.80):
        return "empty", 0.0
    icon_cy = 0.5 * (y_min + y_max)
    inner_h = float(inner.shape[0])
    if abs(icon_cy - 0.5 * inner_h) > inner_h * 0.28:
        return "empty", 0.0
    if y_min == 0 and y_max < int(inner_h * 0.48):
        return "empty", 0.0

    glyph = fg[y_min : y_max + 1, x_min : x_max + 1].astype(np.float32)
    pil_g = Image.fromarray((glyph * 255.0).astype(np.uint8)).resize(
        (16, 16), Image.Resampling.BILINEAR
    )
    g16 = (np.asarray(pil_g, dtype=np.float32) >= 100.0).astype(np.float32)
    if float(g16.sum()) < 16.0:
        return "empty", 0.0

    lr_sym = float(np.mean(g16 == g16[:, ::-1]))
    tb_sym = float(np.mean(g16 == g16[::-1, :]))
    sym_avg = 0.5 * (lr_sym + tb_sym)

    c_film = _corr_score(g16, _TEMPLATE_FILM)
    c_pencil = _corr_score(g16, _TEMPLATE_PENCIL)

    # Structural discriminators:
    # - Filmstrip (🎞) has symmetric left/right sprocket walls + a strong middle horizontal divider
    #   between two hollow upper/lower center windows.
    # - Pencil-box (✎) has a diagonal shaft passing through the upper-center & asymmetric corners.
    mid_bar = float(g16[6:10, 3:13].mean())
    upper_win = float(g16[2:6, 5:11].mean())
    lower_win = float(g16[10:14, 5:11].mean())
    film_window_score = max(0.0, mid_bar - 0.5 * (upper_win + lower_win))

    right_wall = float(g16[3:13, 12:16].mean())
    left_wall = float(g16[3:13, 0:4].mean())
    wall_balance = max(0.0, min(left_wall, right_wall) - 0.5 * abs(left_wall - right_wall))

    top_left_corner = float(g16[:4, :4].mean())
    bot_right_corner = float(g16[12:, 12:].mean())
    top_right_corner = float(g16[:4, 12:].mean())
    bot_left_corner = float(g16[12:, :4].mean())
    corner_balance = 1.0 - min(
        1.0,
        abs(top_left_corner - top_right_corner) + abs(bot_left_corner - bot_right_corner),
    )

    film_score = (
        0.34 * c_film
        + 0.24 * sym_avg
        + 0.24 * film_window_score
        + 0.10 * wall_balance
        + 0.08 * corner_balance
    )
    pencil_score = (
        0.46 * c_pencil
        + 0.24 * (1.0 - sym_avg)
        + 0.16 * (1.0 - film_window_score)
        + 0.14 * (1.0 - corner_balance)
    )

    if film_score >= pencil_score:
        return "film", round(film_score, 3)
    return "pencil", round(pencil_score, 3)


def _find_nav_prev_next_x_limit(
    ocr_items: list[dict[str, Any]] | None,
    region: Region,
    bar_center_y: int,
    bar_height: int,
) -> int:
    """Return image-relative X cutoff just before 'Trang trước'/'Trang sau' on the top bar."""
    if not ocr_items:
        return region.width
    limit = region.width
    tol = max(24, int(bar_height * 1.2))
    for it in ocr_items:
        cy = int(it.get("center_y", -9999)) - region.top
        if abs(cy - bar_center_y) > tol:
            continue
        norm = strip_vietnamese_accents(normalize_whitespace(it.get("text", ""))).lower()
        if "trang" in norm or "tragsa" in norm or "previous" in norm or "next" in norm:
            bbox = it.get("bbox")
            left_x = int(min(pt[0] for pt in bbox) - region.left) if bbox else (int(it["center_x"]) - region.left - 30)
            if left_x > 80:
                limit = min(limit, left_x - 8)
    return limit


def parse_lesson_tabs(
    image: Image.Image | None,
    region: Region,
    ocr_items: list[dict[str, Any]] | None = None,
) -> list[LessonTab]:
    """Detect the top sequence tab bar anchored by the active red tab and classify ✎ vs 🎞 icons."""
    if image is None:
        return []

    img_rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(img_rgb)
    h_img, w_img = arr.shape[:2]
    if w_img < 200 or h_img < 120:
        return []

    # 1. Locate active red unit tab in the top 30% of the capture region
    top_h = max(60, int(h_img * 0.30))
    top_arr = arr[:top_h, :]
    red_mask = _red_button_mask(top_arr)
    red_boxes = _find_color_boxes(
        red_mask,
        min_w=26,
        min_h=16,
        max_w=220,
        max_h=85,
        min_fill=0.45,
    )
    if not red_boxes:
        return []

    # Exclude any red box whose OCR text is 'Gửi' or 'CONTINUE'
    valid_red: list[tuple[int, int, int, int, int]] = []
    for rx, ry, rw, rh, area in red_boxes:
        if not (1.1 <= (rw / float(max(1, rh))) <= 4.5):
            continue
        cx_abs = region.left + rx + rw // 2
        cy_abs = region.top + ry + rh // 2
        is_action_btn = False
        if ocr_items:
            for it in ocr_items:
                if abs(int(it["center_x"]) - cx_abs) <= rw // 2 and abs(int(it["center_y"]) - cy_abs) <= rh // 2:
                    txt = it.get("text", "")
                    if match_action_button_text(txt, "submit", allow_short_red=True) or match_action_button_text(txt, "continue"):
                        is_action_btn = True
                        break
        if not is_action_btn:
            valid_red.append((rx, ry, rw, rh, area))

    if not valid_red:
        return []

    # Anchor on the red box that aligns with the top navigation row (near 'Trang trước'/'Trang sau')
    # and/or has adjacent sequence tabs left/right, so red header logos are never mistaken for the active tab.
    nav_ys: list[int] = []
    if ocr_items:
        for it in ocr_items:
            norm = strip_vietnamese_accents(normalize_whitespace(it.get("text", ""))).lower()
            if "trang" in norm or "tragsa" in norm or "previous" in norm or "next" in norm:
                ry_it = int(it.get("center_y", -9999)) - region.top
                if 0 <= ry_it < top_h:
                    nav_ys.append(ry_it)

    def _active_red_score(box: tuple[int, int, int, int, int]) -> tuple[int, int, int]:
        bx, by, bw, bh, _ = box
        bcy = by + bh // 2
        nav_match = 1 if any(abs(bcy - ny) <= max(24, bh) for ny in nav_ys) else 0
        adj_hits = 0
        for step_k in (-1, 1):
            sx = bx + step_k * (bw + 1)
            if 0 <= sx and sx + bw <= w_img:
                k_adj, _ = classify_tab_icon(arr[by : by + bh, sx : sx + bw], is_active_red=False)
                if k_adj != "empty":
                    adj_hits += 1
        return (nav_match, adj_hits, -by)

    valid_red = [
        box
        for box in valid_red
        if _active_red_score(box)[0] == 1 or _active_red_score(box)[1] >= 1
    ]
    if not valid_red:
        return []
    valid_red.sort(key=_active_red_score, reverse=True)
    rx, ry, rw, rh, _ = valid_red[0]
    bar_cy = ry + rh // 2
    max_x_limit = _find_nav_prev_next_x_limit(ocr_items, region, bar_cy, rh)

    active_patch = arr[ry : ry + rh, rx : rx + rw]
    active_kind, active_conf = classify_tab_icon(active_patch, is_active_red=True)
    if active_kind == "empty":
        active_kind = "unknown"

    # Estimate horizontal step between adjacent tabs (contiguous .btn-group: rw + 0..2px)
    step_x = rw + 1

    def _probe_slot(slot_x: int) -> tuple[str, float, int, int] | None:
        if slot_x < 0 or slot_x + rw > max_x_limit:
            return None
        patch = arr[ry : ry + rh, slot_x : slot_x + rw]
        if patch.shape[0] < rh - 2 or patch.shape[1] < rw - 2:
            return None
        # Check whether this slot actually belongs to the tab bar (has centered icon)
        kind, conf = classify_tab_icon(patch, is_active_red=False)
        if kind == "empty":
            return None
        return kind, conf, slot_x, slot_x + rw

    raw_tabs: list[tuple[int, int, str, float, bool]] = [
        (rx, rx + rw, active_kind, active_conf, True)
    ]

    # Scan left of active tab
    for k in range(1, 12):
        sx = rx - k * step_x
        hit = _probe_slot(sx)
        if hit is None:
            break
        kind, conf, x1, x2 = hit
        raw_tabs.append((x1, x2, kind, conf, False))

    # Scan right of active tab
    for k in range(1, 16):
        sx = rx + k * step_x
        hit = _probe_slot(sx)
        if hit is None:
            break
        kind, conf, x1, x2 = hit
        raw_tabs.append((x1, x2, kind, conf, False))

    raw_tabs.sort(key=lambda t: t[0])

    tabs: list[LessonTab] = []
    for idx, (x1, x2, kind, conf, is_act) in enumerate(raw_tabs):
        cx = int(region.left + (x1 + x2) // 2)
        cy = int(region.top + bar_cy)
        bbox = [
            [float(region.left + x1), float(region.top + ry)],
            [float(region.left + x2), float(region.top + ry)],
            [float(region.left + x2), float(region.top + ry + rh)],
            [float(region.left + x1), float(region.top + ry + rh)],
        ]
        tabs.append(
            LessonTab(
                index=idx,
                kind=kind,
                is_active=is_act,
                center_x=cx,
                center_y=cy,
                bbox=bbox,
                confidence=conf,
            )
        )
    return tabs


def _is_button_enabled_visual(
    image: Image.Image | None,
    region: Region,
    bbox: list[list[float]] | None,
) -> bool:
    """Return False if a text button looks strongly faded/disabled (very low text contrast)."""
    if image is None or not bbox:
        return True
    img_rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(img_rgb, dtype=np.float32)
    h_img, w_img = arr.shape[:2]
    xs = [float(pt[0]) - region.left for pt in bbox]
    ys = [float(pt[1]) - region.top for pt in bbox]
    x1 = max(0, int(min(xs)) - 4)
    y1 = max(0, int(min(ys)) - 4)
    x2 = min(w_img, int(max(xs)) + 4)
    y2 = min(h_img, int(max(ys)) + 4)
    if x2 <= x1 or y2 <= y1:
        return True
    patch = arr[y1:y2, x1:x2]
    gray = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    return contrast >= 38.0


def find_next_page_button(
    image: Image.Image | None,
    region: Region,
    ocr_items: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Locate the enabled 'Trang sau >' button (preferring the top bar button)."""
    if not ocr_items:
        return None

    prev_candidates: list[dict[str, Any]] = []
    next_candidates: list[tuple[int, dict[str, Any]]] = []

    for it in ocr_items:
        cx, cy = int(it.get("center_x", -1)), int(it.get("center_y", -1))
        if not region.contains_point(cx, cy):
            continue
        norm = strip_vietnamese_accents(normalize_whitespace(it.get("text", ""))).lower()
        clean = normalize_whitespace(re.sub(r"[^a-z0-9\s]", " ", norm))
        if not clean:
            continue
        if "trang truoc" in clean or "trang tru" in clean:
            prev_candidates.append(it)
            continue

        is_next = (
            "trang sau" in clean
            or clean in ("sau", "next", "tiep theo", "trang sa", "tragsa")
            or (len(clean) >= 5 and text_similarity(clean, "trang sau") >= 0.68)
        )
        if is_next:
            # Prefer top-bar button (priority 0) over bottom button (priority 1)
            rel_y = cy - region.top
            prio = 0 if rel_y < int(region.height * 0.35) else 1
            next_candidates.append((prio, it))

    # Fallback: if 'Trang sau' was slightly garbled, look directly to the right of 'Trang trước'
    if not next_candidates and prev_candidates:
        for prev_it in prev_candidates:
            py = int(prev_it["center_y"])
            px = int(prev_it["center_x"])
            for it in ocr_items:
                if it is prev_it:
                    continue
                cx, cy = int(it["center_x"]), int(it["center_y"])
                if abs(cy - py) <= 22 and 40 <= (cx - px) <= 240 and region.contains_point(cx, cy):
                    norm = strip_vietnamese_accents(normalize_whitespace(it.get("text", ""))).lower()
                    if any(ch in norm for ch in ("t", "s", "r", "a")):
                        next_candidates.append((0, it))
                        break

    next_candidates.sort(key=lambda pair: (pair[0], int(pair[1]["center_y"])))
    for _prio, cand in next_candidates:
        if _is_button_enabled_visual(image, region, cand.get("bbox")):
            return cand
    return None


class LessonNavigationTracker:
    """State machine for auto lesson navigation: video end -> next ✎ -> last 🎞 -> Trang sau -> Play."""

    def __init__(self, confirm_frames: int = 2, cooldown_seconds: float = 2.0) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.cooldown_seconds = float(cooldown_seconds)
        self.ended_streak: int = 0
        self.awaiting_next_page_after_film: bool = False
        self.awaiting_play_after_nav: bool = False
        self._play_check_prev_sec: int | None = None
        self._play_check_attempts: int = 0
        self._idle_prev_sec: int | None = None
        self._idle_paused_streak: int = 0
        self.cooldown_until: float = 0.0
        self._play_click_cooldown_until: float = 0.0
        self._consecutive_play_clicks: int = 0
        self._last_playing_sec: int | None = None

    def reset(self) -> None:
        self.ended_streak = 0
        self.awaiting_next_page_after_film = False
        self.awaiting_play_after_nav = False
        self._play_check_prev_sec = None
        self._play_check_attempts = 0
        self._idle_prev_sec = None
        self._idle_paused_streak = 0
        self.cooldown_until = 0.0
        self._play_click_cooldown_until = 0.0
        self._consecutive_play_clicks = 0
        self._last_playing_sec = None

    def in_cooldown(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        return t < self.cooldown_until

    def start_cooldown(self, seconds: float | None = None, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        self.cooldown_until = t + (self.cooldown_seconds if seconds is None else float(seconds))

    def decide_next_tab_action(
        self,
        tabs: list[LessonTab],
        next_page_btn: dict[str, Any] | None = None,
    ) -> LessonAction:
        """Given parsed sequence tabs, pick next ✎ tab, else rightmost 🎞 tab, else Trang sau."""
        if not tabs:
            return LessonAction(action="none", reason="Không thấy thanh tab bài học (ô đỏ active).")

        active_idx = next((i for i, t in enumerate(tabs) if t.is_active), None)
        if active_idx is None:
            return LessonAction(action="none", reason="Không xác định được tab đang hoạt động.")

        right_tabs = tabs[active_idx + 1 :]

        # 1. If any pencil (✎) tab exists to the right, click the nearest next pencil tab
        for tab in right_tabs:
            if tab.kind == "pencil":
                return LessonAction(
                    action="click_pencil_tab",
                    target_x=tab.center_x,
                    target_y=tab.center_y,
                    bbox=tab.bbox,
                    reason=f"Chuyển sang tab ô vuông cây bút kế tiếp (tab #{tab.index + 1}/{len(tabs)})",
                    tab_index=tab.index,
                )

        # 2. No pencil tabs remain to the right -> pick the LAST (rightmost) filmstrip (🎞) tab
        film_tabs = [t for t in right_tabs if t.kind == "film"]
        if film_tabs:
            last_film = film_tabs[-1]
            return LessonAction(
                action="click_last_film_tab",
                target_x=last_film.center_x,
                target_y=last_film.center_y,
                bbox=last_film.bbox,
                reason=f"Hết tab cây bút -> chọn cuộn phim cuối cùng bên phải (tab #{last_film.index + 1}/{len(tabs)})",
                tab_index=last_film.index,
            )

        # 3. Already at the rightmost tab -> click 'Trang sau >'
        if next_page_btn is not None:
            return LessonAction(
                action="click_next_page",
                target_x=int(next_page_btn["center_x"]),
                target_y=int(next_page_btn["center_y"]),
                bbox=next_page_btn.get("bbox"),
                reason="Đã ở tab cuối cùng -> nhấn 'Trang sau >'",
            )

        return LessonAction(action="none", reason="Đã tới tab cuối cùng và không thấy nút 'Trang sau' khả dụng.")

    def update_video_ended(self, progress: VideoProgress | None) -> bool:
        """Update consecutive video-ended counter; returns True once confirmed across confirm_frames."""
        if progress is not None and progress.is_ended:
            self.ended_streak += 1
            return self.ended_streak >= self.confirm_frames
        self.ended_streak = 0
        return False

    def mark_clicked_pencil_tab(self, now: float | None = None) -> None:
        self.ended_streak = 0
        self.awaiting_next_page_after_film = False
        self.awaiting_play_after_nav = True
        self._play_check_prev_sec = None
        self._play_check_attempts = 0
        self._consecutive_play_clicks = 0
        self._play_click_cooldown_until = 0.0
        self._last_playing_sec = None
        self.start_cooldown(seconds=2.2, now=now)

    def mark_clicked_last_film_tab(self, now: float | None = None) -> None:
        self.ended_streak = 0
        self.awaiting_next_page_after_film = True
        self.awaiting_play_after_nav = False
        self._play_check_prev_sec = None
        self._play_check_attempts = 0
        self._consecutive_play_clicks = 0
        self._play_click_cooldown_until = 0.0
        self._last_playing_sec = None
        self.start_cooldown(seconds=1.5, now=now)

    def mark_clicked_next_page(self, now: float | None = None) -> None:
        self.ended_streak = 0
        self.awaiting_next_page_after_film = False
        self.awaiting_play_after_nav = True
        self._play_check_prev_sec = None
        self._play_check_attempts = 0
        self._consecutive_play_clicks = 0
        self._play_click_cooldown_until = 0.0
        self._last_playing_sec = None
        self.start_cooldown(seconds=2.6, now=now)

    def mark_clicked_play(self, now: float | None = None, play_cooldown: float = 6.0) -> None:
        t = time.monotonic() if now is None else now
        self._consecutive_play_clicks += 1
        self._play_click_cooldown_until = t + float(play_cooldown)
        self.awaiting_play_after_nav = False
        self._idle_paused_streak = 0
        self.start_cooldown(seconds=2.0, now=t)

    def check_should_click_play(
        self,
        progress: VideoProgress | None,
        has_play_button: bool = False,
    ) -> str:
        """After navigating to a new tab/page, return 'click_play', 'already_playing', 'wait', or 'give_up'."""
        if not self.awaiting_play_after_nav:
            return "give_up"

        self._play_check_attempts += 1
        if has_play_button and (progress is None or not progress.is_ended):
            self.awaiting_play_after_nav = False
            return "click_play"

        if progress is not None:
            if progress.is_ended:
                # Video already at end -> let normal end detection handle it
                self.awaiting_play_after_nav = False
                return "give_up"
            if self._play_check_prev_sec is not None and progress.current_sec > self._play_check_prev_sec:
                # Video is already auto-playing!
                self.awaiting_play_after_nav = False
                return "already_playing"
            if self._play_check_prev_sec is None:
                self._play_check_prev_sec = progress.current_sec
                if progress.current_sec == 0:
                    # Clearly paused at 0:00 -> click Play immediately
                    self.awaiting_play_after_nav = False
                    return "click_play"
                return "wait"
            # Timestamp did not advance across 2 checks -> paused, click Play
            self.awaiting_play_after_nav = False
            return "click_play"

        # No timestamp OCR and no explicit Play button -> stop probing on non-video/quiz pages
        if self._play_check_attempts >= 2:
            self.awaiting_play_after_nav = False
            return "give_up"
        return "wait"

    def detect_paused_video(
        self,
        progress: VideoProgress | None,
        has_play_button: bool = False,
        now: float | None = None,
    ) -> bool:
        """Detect an initially paused/unstarted video on the current screen without Play/Pause looping."""
        t = time.monotonic() if now is None else now
        if progress is not None:
            if self._last_playing_sec is not None and progress.current_sec > self._last_playing_sec:
                # Video IS actively playing -> reset counters & never toggle Play/Pause
                self._last_playing_sec = progress.current_sec
                self._consecutive_play_clicks = 0
                self._idle_prev_sec = progress.current_sec
                self._idle_paused_streak = 0
                return False
            if self._last_playing_sec is None or progress.current_sec < self._last_playing_sec:
                self._last_playing_sec = progress.current_sec

        if t < self._play_click_cooldown_until or self._consecutive_play_clicks >= 2:
            return False

        if has_play_button:
            self._idle_prev_sec = None
            self._idle_paused_streak = 0
            return True
        if progress is not None and not progress.is_ended:
            if progress.current_sec == 0:
                self._idle_prev_sec = None
                self._idle_paused_streak = 0
                return True
            if self._idle_prev_sec == progress.current_sec:
                self._idle_paused_streak += 1
                if self._idle_paused_streak >= 4:
                    self._idle_prev_sec = None
                    self._idle_paused_streak = 0
                    return True
                return False
            self._idle_prev_sec = progress.current_sec
            self._idle_paused_streak = 0
            return False
        self._idle_prev_sec = None
        self._idle_paused_streak = 0
        return False
