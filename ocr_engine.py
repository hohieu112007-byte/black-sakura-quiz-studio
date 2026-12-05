"""OS-level screen capture, WinOCR/RapidOCR adapter, responsive multi-screen layout & 2-layer dedup."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import difflib
import re
import statistics
import sys
import threading
import unicodedata
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

try:
    from rapidfuzz import fuzz as _rf_fuzz
except Exception:
    _rf_fuzz = None


@dataclass(frozen=True)
class Region:
    """Screen capture region in physical OS pixel coordinates."""

    left: int
    top: int
    width: int
    height: int

    def to_mss_monitor(self) -> dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def format_summary(self) -> str:
        return f"({self.left}, {self.top}) • {self.width}×{self.height} px"

    def contains_point(self, x: int, y: int) -> bool:
        return self.left <= x <= self.left + self.width and self.top <= y <= self.top + self.height


@dataclass
class QuestionBlock:
    """A single parsed question block extracted from a multi-question screen."""

    block_id: int
    header_text: str
    items: list[dict[str, Any]]
    full_text: str
    top_y: int
    bottom_y: int
    option_count: int = 0
    is_cut_off: bool = False
    already_answered_visual: bool = False
    question_num: int | None = None


_MSS_TLS = threading.local()


def _get_thread_mss() -> Any:
    import mss

    sct = getattr(_MSS_TLS, "sct", None)
    if sct is None:
        sct = mss.mss()
        _MSS_TLS.sct = sct
    return sct


def capture_region(region: Region) -> Image.Image:
    """Capture a screen region via thread-local mss handle as RGB PIL Image."""
    if region.width <= 0 or region.height <= 0:
        raise ValueError("Kích thước vùng chụp phải lớn hơn 0.")

    mon = region.to_mss_monitor()
    try:
        sct = _get_thread_mss()
        sct_img = sct.grab(mon)
        return Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
    except Exception:
        # Reset stale thread-local handle (e.g. DPI/display topology changed) and retry once
        old = getattr(_MSS_TLS, "sct", None)
        _MSS_TLS.sct = None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        sct = _get_thread_mss()
        sct_img = sct.grab(mon)
        return Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")


def crop_subregion(full_image: Image.Image, full_region: Region, sub_region: Region) -> Image.Image:
    """Zero-capture slice of sub_region from an already captured full_image."""
    x1 = max(0, int(sub_region.left - full_region.left))
    y1 = max(0, int(sub_region.top - full_region.top))
    x2 = min(full_image.width, int(sub_region.left + sub_region.width - full_region.left))
    y2 = min(full_image.height, int(sub_region.top + sub_region.height - full_region.top))
    if x2 <= x1 or y2 <= y1:
        return full_image.copy()
    return full_image.crop((x1, y1, x2, y2))


def strip_vietnamese_accents(text: str) -> str:
    """Remove Vietnamese diacritics for accent-insensitive comparison."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace and trim."""
    return re.sub(r"\s+", " ", text or "").strip()


def text_similarity(text_a: str, text_b: str) -> float:
    """Fast normalized similarity ratio powered by RapidFuzz (fallback to difflib)."""
    a = normalize_whitespace(text_a).lower()
    b = normalize_whitespace(text_b).lower()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b)) / 100.0
    return difflib.SequenceMatcher(None, a, b).ratio()


_OPTION_MARKER_RE = re.compile(
    r"(?:^|\s)(?:\[\s*[xX✓✔]?\s*\]\s*|[O0o○●•☐□☑✓✔]\s*)?([A-Da-d])[\.\)\:]\s*\S"
)
_OPTION_LINE_RE = re.compile(
    r"^\s*(?:\[\s*[xX✓✔]?\s*\]\s*|[O0o○●•☐□☑✓✔]\s*)?([A-Da-d])[\.\)\:]\s*\S"
)
_QUESTION_HEADER_STRICT_RE = re.compile(
    r"^\s*(?:cau\s*hoi|cau|question|bai|q)\s*(?:ma(?:\s*cau\s*hoi|\s*so)?\s*)?[:\.\-\(#]?\s*(?:[a-z]{0,6}[\-\._]?\d+[a-z0-9_\-\.]*|\d+)\b",
    flags=re.IGNORECASE,
)
_QUESTION_HEADER_CODE_RE = re.compile(
    r"^\s*(?:cau\s*hoi|cau|question|bai)\s*[:\.\-\(#]?\s*(?:ma(?:\s*cau\s*hoi|\s*so)?\s*[:\-]?\s*)?[a-z0-9_#-]{1,20}(?:\s*[:\.\)\-].*)?$",
    flags=re.IGNORECASE,
)
_QUESTION_HEADER_BARE_RE = re.compile(
    r"^\s*(?:cau\s*hoi|question)\s*[:\.\-\s]*$",
    flags=re.IGNORECASE,
)
_QUESTION_HEADER_FUZZY_RE = re.compile(
    r"^\s*c[a-z]{1,3}\s*#?\s*(\d+)\s*[:\.\)\-]",
    flags=re.IGNORECASE,
)
_STANDALONE_NUM_RE = re.compile(r"^\s*\d{1,3}\s*$")
_GARBLED_VN_CHAR_RE = re.compile(r"[çšσěőäöüß]")
_GARBLED_VN_WORD_RE = re.compile(
    r"\b(?:trit|tvit|hc|vn|mt|my|mjt|mpt|nhing|nguti|chilt|gidi|ciici|trutic|qrylt|rgrti|clu|clia|cis|chn)\b",
    flags=re.IGNORECASE,
)

_DANGEROUS_BUTTON_PHRASES = (
    "nop bai",
    "ket thuc",
    "submit",
    "finish",
    "bat dau",
    "lam lai",
    "huy",
    "thoat",
    "quay lai",
    "tiep theo",
    "trang truoc",
    "trang sau",
    "dang xuat",
    "logout",
    "reset",
    "xoa",
    "dong",
    "close",
    "cancel",
    "next",
    "previous",
    "back",
    "start",
    "hien thi ket qua",
    "nop",
    "tab moi",
    "new tab",
    "tai lai",
    "reload",
    "dau trang",
    "bookmarks",
    "tien ich",
    "extensions",
    "cai dat",
    "settings",
    "lich su",
    "history",
    "tai xuong",
    "downloads",
)

_QUIZ_KEYWORDS = (
    "cau hoi",
    "cau ",
    "chon dap an",
    "chon tat ca",
    "chon cac",
    "chon nhieu",
    "tat ca cac dap an",
    "select all",
    "check all",
    "checkbox",
    "dap an",
    "phat bieu nao",
    "menh de nao",
    "nao sau day",
    "la gi",
    "dung nhat",
    "khong phai",
    "ket qua",
    "gia tri",
    "trac nghiem",
    "tra loi",
    "trinh bay",
    "phan tich",
    "giai thich",
    "neu khai niem",
    "so sanh",
    "chung minh",
    "tu luan",
    "viet doan van",
    "dien vao cho trong",
    "nhap cau tra loi",
    "which",
    "what",
    "choose",
    "select",
    "question",
    "explain",
    "describe",
    "discuss",
)


def extract_question_number(text: str) -> int | None:
    """Extract numeric question index N from 'Câu 3:', 'Câu hỏi Q12', 'Question 12', etc."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return None
    first_line = cleaned.splitlines()[0].strip()
    ascii_txt = strip_vietnamese_accents(first_line)
    m = _QUESTION_HEADER_STRICT_RE.match(ascii_txt)
    if m:
        num_m = re.search(r"(\d+)", m.group(0))
        if num_m:
            return int(num_m.group(1))
    m2 = _QUESTION_HEADER_FUZZY_RE.match(ascii_txt)
    if m2:
        return int(m2.group(1))
    return None


def extract_question_stem(text: str) -> str:
    """Extract accent-stripped lowercase question stem (excluding header prefix & A/B/C/D options)."""
    lines = [normalize_whitespace(ln) for ln in (text or "").splitlines() if normalize_whitespace(ln)]
    stem_parts: list[str] = []
    for idx, ln in enumerate(lines):
        if _OPTION_LINE_RE.match(ln):
            if stem_parts:
                break
            continue
        ascii_ln = strip_vietnamese_accents(ln)
        if idx == 0 and is_question_header(ln, allow_bare=True):
            # Strip leading 'Câu 1:' / 'Câu hỏi: MH01' / 'Clia 1:' prefix, keeping inline stem if any
            stripped = _QUESTION_HEADER_STRICT_RE.sub("", ascii_ln, count=1)
            if stripped == ascii_ln:
                stripped = _QUESTION_HEADER_FUZZY_RE.sub("", ascii_ln, count=1)
            if stripped == ascii_ln and _QUESTION_HEADER_BARE_RE.match(ascii_ln):
                stripped = ""
            stripped = stripped.lstrip(" :.-)#")
            if stripped:
                stem_parts.append(stripped)
            continue
        if idx == 1 and re.match(r"^\s*(?:ma(?:\s*cau\s*hoi|\s*so)?|id|code)\s*[:\-]?\s*[a-z0-9_\-#]+\s*$", ascii_ln, re.IGNORECASE):
            continue
        stem_parts.append(ascii_ln)
        if len(stem_parts) >= 3:
            break

    joined = " ".join(stem_parts) if stem_parts else strip_vietnamese_accents(normalize_whitespace(text))
    cleaned = re.sub(r"[^a-z0-9\s]", " ", joined.lower())
    return normalize_whitespace(cleaned)


def stem_token_similarity(text_a: str, text_b: str) -> float:
    """Blended token-sort + word-overlap similarity on accent-stripped stems (scroll-jitter safe)."""
    stem_a = extract_question_stem(text_a)
    stem_b = extract_question_stem(text_b)
    if not stem_a or not stem_b:
        return 0.0
    toks_a = set(stem_a.split())
    toks_b = set(stem_b.split())
    word_overlap = len(toks_a & toks_b) / float(max(1, min(len(toks_a), len(toks_b))))
    if _rf_fuzz is not None:
        sort_sim = float(_rf_fuzz.token_sort_ratio(stem_a, stem_b)) / 100.0
    else:
        sort_sim = difflib.SequenceMatcher(
            None, " ".join(sorted(toks_a)), " ".join(sorted(toks_b))
        ).ratio()
    return 0.55 * sort_sim + 0.45 * word_overlap


def find_anchor_y_in_items(
    anchor_text: str,
    ocr_items: list[dict[str, Any]],
    min_sim: float = 0.65,
) -> int | None:
    """Locate the center_y of an anchor OCR line after scrolling to calibrate exact px_per_notch."""
    target = strip_vietnamese_accents(normalize_whitespace(anchor_text)).lower()
    if not target or not ocr_items:
        return None
    best_sim = 0.0
    best_y: int | None = None
    for it in ocr_items:
        cand = strip_vietnamese_accents(normalize_whitespace(it.get("text", ""))).lower()
        if not cand:
            continue
        if _rf_fuzz is not None:
            sim = max(
                float(_rf_fuzz.ratio(target, cand)) / 100.0,
                0.92 * (float(_rf_fuzz.partial_ratio(target, cand)) / 100.0)
                if min(len(target), len(cand)) >= 12
                else 0.0,
            )
        else:
            sim = difflib.SequenceMatcher(None, target, cand).ratio()
        if sim > best_sim:
            best_sim = sim
            best_y = int(it["center_y"])
    return best_y if best_sim >= min_sim else None


def is_question_header(text: str, allow_bare: bool = False) -> bool:
    """Return True if OCR line is a question header ('Câu 1:', 'Câu hỏi Q12', 'Question 2:', etc.)."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return False
    ascii_txt = strip_vietnamese_accents(cleaned)
    if _QUESTION_HEADER_STRICT_RE.match(ascii_txt):
        return True
    if len(cleaned) <= 20 and _QUESTION_HEADER_FUZZY_RE.match(ascii_txt):
        return True
    if len(cleaned) <= 44 and not cleaned.endswith("?") and _QUESTION_HEADER_CODE_RE.match(ascii_txt):
        low = ascii_txt.lower()
        if not any(w in low for w in ("la gi", "nao", "sau day", "co may", "khong phai", "dung nhat")):
            return True
    if allow_bare and len(cleaned) <= 18 and _QUESTION_HEADER_BARE_RE.match(ascii_txt):
        return True
    return False


def is_ocr_text_garbled(text: str) -> bool:
    """Detect whether RapidOCR dropped Vietnamese diacritics/vowels into broken tokens."""
    cleaned = normalize_whitespace(text)
    if len(cleaned) < 12:
        return True
    if _GARBLED_VN_CHAR_RE.search(cleaned):
        return True
    if len(_GARBLED_VN_WORD_RE.findall(cleaned)) >= 2:
        return True
    words = re.findall(r"[a-z]{2,}", strip_vietnamese_accents(cleaned).lower())
    if len(words) >= 5:
        vowelless = sum(1 for w in words if not re.search(r"[aeiouy]", w))
        if (vowelless / float(len(words))) >= 0.16:
            return True
    return False


def is_dangerous_click_target(text: str) -> bool:
    """Block accidental clicking on submit/navigation/control buttons (Nộp bài, Bắt đầu, Tiếp theo...)."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return True
    if _OPTION_LINE_RE.match(cleaned) and len(cleaned) >= 4:
        return False

    ascii_low = strip_vietnamese_accents(cleaned).lower()
    if any(proto in ascii_low for proto in ("http://", "https://", "chrome://", "edge://", "about:")):
        return True
    ascii_clean = re.sub(r"[^a-z0-9\s]", " ", ascii_low).strip()
    words = ascii_clean.split()
    if not words:
        return True
    if _STANDALONE_NUM_RE.match(ascii_clean):
        return True
    if len(words) <= 5:
        for phrase in _DANGEROUS_BUTTON_PHRASES:
            if ascii_clean == phrase or (
                len(words) <= 3 and re.search(rf"\b{re.escape(phrase)}\b", ascii_clean)
            ):
                return True
    return False


def is_potential_quiz(
    ocr_items: list[dict[str, Any]],
    full_text: str,
    enable_signal_filter: bool = True,
    has_submit_button: bool = False,
) -> tuple[bool, str]:
    """Filter out noise (short captions, single-line subtitles, non-quiz screens)."""
    cleaned = normalize_whitespace(full_text)
    if has_submit_button and len(cleaned) >= 15:
        return True, "Phát hiện nút Gửi/Submit câu hỏi."
    if len(cleaned) < 25:
        return False, f"Chữ quá ngắn ({len(cleaned)} < 25 ký tự)."

    non_empty_items = [item for item in ocr_items if normalize_whitespace(item.get("text", ""))]
    non_empty_lines = [line.strip() for line in full_text.splitlines() if line.strip()]
    if len(non_empty_items) < 2 and len(non_empty_lines) < 2:
        return False, "Ít hơn 2 dòng OCR."

    if not enable_signal_filter:
        return True, "Hợp lệ (đã tắt lọc dấu hiệu câu hỏi)."

    if "?" in cleaned:
        return True, "Phát hiện dấu '?'."

    line_markers = {
        m.group(1).upper()
        for item in non_empty_items
        if (m := _OPTION_LINE_RE.match(item.get("text", "")))
    }
    if len(line_markers) >= 2:
        return True, f"Phát hiện các mục đáp án ({', '.join(sorted(line_markers))})."

    inline_markers = {m.group(1).upper() for m in _OPTION_MARKER_RE.finditer(cleaned)}
    if len(inline_markers) >= 2:
        return True, f"Phát hiện lựa chọn ({', '.join(sorted(inline_markers))})."

    ascii_lower = strip_vietnamese_accents(cleaned).lower()
    for kw in _QUIZ_KEYWORDS:
        if kw in ascii_lower:
            return True, f"Phát hiện từ khóa câu hỏi ('{kw.strip()}')."

    return False, "Không thấy dấu hiệu câu hỏi (?, A/B/C/D, từ khóa)."


def _estimate_median_line_height(ocr_items: list[dict[str, Any]]) -> float:
    """Estimate typical text line height in physical pixels for resolution-independent thresholds."""
    heights: list[float] = []
    for it in ocr_items:
        bbox = it.get("bbox")
        if not bbox:
            continue
        ys = [float(pt[1]) for pt in bbox]
        h = max(ys) - min(ys)
        if 6.0 <= h <= 120.0:
            heights.append(h)
    if not heights:
        return 20.0
    return float(statistics.median(heights))


def _looks_like_nav_column(col_items: list[dict[str, Any]]) -> bool:
    if len(col_items) < 4:
        return False
    nav_hits = 0
    for it in col_items:
        txt = normalize_whitespace(it.get("text", ""))
        ascii_low = strip_vietnamese_accents(txt).lower()
        if (
            _STANDALONE_NUM_RE.match(txt)
            or is_dangerous_click_target(txt)
            or "trang " in ascii_low
            or ascii_low == "cau hoi"
        ):
            nav_hits += 1
    return nav_hits >= 4 and (nav_hits / float(len(col_items))) >= 0.55


def _filter_navigator_sidebar(
    ocr_items: list[dict[str, Any]],
    region: Region,
) -> list[dict[str, Any]]:
    """Exclude floating right-side OR left-side question-navigator panels across any window width."""
    if not ocr_items or region.width < 480:
        return ocr_items

    current = ocr_items

    # 1. Check right-side navigator column (>= 68% of region width)
    right_split = region.left + region.width * 0.68
    left_main = [it for it in current if it["center_x"] < right_split]
    right_col = [it for it in current if it["center_x"] >= right_split]
    if len(left_main) >= 4 and _looks_like_nav_column(right_col):
        current = left_main

    # 2. Check left-side navigator column (<= 28% of region width)
    left_split = region.left + region.width * 0.28
    left_col = [it for it in current if it["center_x"] <= left_split]
    right_main = [it for it in current if it["center_x"] > left_split]
    if len(right_main) >= 4 and _looks_like_nav_column(left_col):
        current = right_main

    return current


def detect_selected_radio_in_block(
    image: Image.Image | None,
    region: Region,
    block_items: list[dict[str, Any]],
) -> bool:
    """OS-level pixel check detecting if one option's radio/checkbox is already vividly colored."""
    if image is None or not block_items:
        return False

    option_items = [it for it in block_items if _OPTION_LINE_RE.match(it.get("text", ""))]
    if len(option_items) < 2:
        return False

    img_rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(img_rgb)
    h_img, w_img = arr.shape[:2]
    if h_img == 0 or w_img == 0:
        return False

    line_h = _estimate_median_line_height(block_items)
    radio_left_pad = int(max(18, min(44, round(line_h * 1.55))))
    radio_y_pad = int(max(2, min(8, round(line_h * 0.18))))
    min_vivid_px = max(8, int(round(line_h * 0.45)))

    vivid_counts: list[int] = []
    for it in option_items:
        bbox = it.get("bbox")
        if not bbox:
            vivid_counts.append(0)
            continue
        xs = [pt[0] - region.left for pt in bbox]
        ys = [pt[1] - region.top for pt in bbox]
        min_x = int(max(0, min(xs) - radio_left_pad))
        max_x = int(min(w_img, min(xs) + 6))
        min_y = int(max(0, min(ys) - radio_y_pad))
        max_y = int(min(h_img, max(ys) + radio_y_pad))
        if max_x <= min_x or max_y <= min_y:
            vivid_counts.append(0)
            continue
        patch = arr[min_y:max_y, min_x:max_x]
        chroma = patch.max(axis=2).astype(np.int16) - patch.min(axis=2).astype(np.int16)
        vivid_counts.append(int(np.sum(chroma >= 48)))

    if not vivid_counts:
        return False
    max_vivid = max(vivid_counts)
    others = [c for c in vivid_counts if c < max_vivid * 0.45]
    return max_vivid >= min_vivid_px and len(others) >= max(1, len(vivid_counts) - 1)


def filter_unchecked_checkbox_targets(
    image: Image.Image | None,
    region: Region,
    all_items: list[dict[str, Any]],
    target_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """For checkbox (multi_choice) options, separate unchecked targets from already-checked ones."""
    if image is None or not target_items:
        return list(target_items), []

    img_rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(img_rgb)
    h_img, w_img = arr.shape[:2]
    if h_img == 0 or w_img == 0:
        return list(target_items), []

    ref_items = all_items if all_items else target_items
    line_h = _estimate_median_line_height(ref_items)
    box_left_pad = int(max(20, min(48, round(line_h * 1.75))))
    box_y_pad = int(max(2, min(8, round(line_h * 0.18))))
    min_vivid_px = max(8, int(round(line_h * 0.45)))

    def _left_vivid_px(it: dict[str, Any]) -> int:
        bbox = it.get("bbox")
        if not bbox:
            return 0
        xs = [float(pt[0]) - region.left for pt in bbox]
        ys = [float(pt[1]) - region.top for pt in bbox]
        min_x = int(max(0, min(xs) - box_left_pad))
        max_x = int(min(w_img, min(xs) + 8))
        min_y = int(max(0, min(ys) - box_y_pad))
        max_y = int(min(h_img, max(ys) + box_y_pad))
        if max_x <= min_x or max_y <= min_y:
            return 0
        patch = arr[min_y:max_y, min_x:max_x]
        chroma = patch.max(axis=2).astype(np.int16) - patch.min(axis=2).astype(np.int16)
        return int(np.sum(chroma >= 48))

    # Measure baseline chroma across candidate option lines (ignoring short question headers)
    baseline_pool = [
        it for it in ref_items
        if not is_question_header(it.get("text", ""))
        and not normalize_whitespace(it.get("text", "")).endswith("?")
        and not is_dangerous_click_target(it.get("text", ""))
    ]
    all_vivids = [_left_vivid_px(it) for it in (baseline_pool or target_items)]
    min_baseline = min(all_vivids) if all_vivids else 0

    unchecked: list[dict[str, Any]] = []
    already_checked: list[dict[str, Any]] = []
    for it in target_items:
        v = _left_vivid_px(it)
        if v >= min_vivid_px and min_baseline < v * 0.35:
            already_checked.append(it)
        else:
            unchecked.append(it)
    return unchecked, already_checked


def split_ocr_into_question_blocks(
    ocr_items: list[dict[str, Any]],
    region: Region,
    image: Image.Image | None = None,
    allow_single: bool = False,
) -> list[QuestionBlock]:
    """Split a multi-question screen into ordered QuestionBlocks using resolution-independent metrics."""
    filtered = _filter_navigator_sidebar(ocr_items, region)
    if not filtered:
        return []

    line_h = _estimate_median_line_height(filtered)
    header_pad = max(10, int(round(line_h * 0.72)))
    bottom_margin = max(36, int(round(line_h * 2.4)))

    by_y = sorted(filtered, key=lambda it: (it["center_y"], it["center_x"]))
    headers: list[dict[str, Any]] = [it for it in by_y if is_question_header(it["text"], allow_bare=False)]
    if len(headers) < (1 if allow_single else 2):
        bare_headers = [it for it in by_y if is_question_header(it["text"], allow_bare=True)]
        if len(bare_headers) >= (1 if allow_single else 2):
            headers = bare_headers

    min_headers = 1 if allow_single else 2
    if len(headers) < min_headers:
        return []

    blocks: list[QuestionBlock] = []
    for idx, hdr in enumerate(headers):
        y_start = hdr["center_y"] - header_pad
        y_end = (
            headers[idx + 1]["center_y"] - header_pad
            if idx + 1 < len(headers)
            else region.top + region.height + bottom_margin
        )
        raw_block_items = [it for it in by_y if y_start <= it["center_y"] < y_end]
        if not raw_block_items:
            continue

        reindexed: list[dict[str, Any]] = []
        for local_idx, it in enumerate(raw_block_items):
            copy_it = dict(it)
            copy_it["index"] = local_idx
            reindexed.append(copy_it)

        opt_markers = {
            m.group(1).upper()
            for it in reindexed
            if (m := _OPTION_LINE_RE.match(it.get("text", "")))
        }
        ys_all = [pt[1] for it in reindexed for pt in (it.get("bbox") or [[0, it["center_y"]]])]
        top_y = int(min(ys_all)) if ys_all else int(hdr["center_y"])
        bottom_y = int(max(ys_all)) if ys_all else int(hdr["center_y"])
        joined = "\n".join(it["text"] for it in reindexed)

        already_vis = detect_selected_radio_in_block(image, region, reindexed)
        blocks.append(
            QuestionBlock(
                block_id=idx + 1,
                header_text=hdr["text"],
                items=reindexed,
                full_text=joined,
                top_y=top_y,
                bottom_y=bottom_y,
                option_count=len(opt_markers),
                is_cut_off=False,
                already_answered_visual=already_vis,
                question_num=extract_question_number(hdr["text"]),
            )
        )

    # Resolution-adaptive cut-off guard: protects partial questions near the bottom viewport edge.
    if len(blocks) >= 2:
        typical_options = max(b.option_count for b in blocks[:-1])
        last = blocks[-1]
        near_bottom = last.bottom_y >= (region.top + region.height - bottom_margin)
        very_near_bottom = last.bottom_y >= (region.top + region.height - int(bottom_margin * 1.6))
        if (typical_options >= 4 and last.option_count < typical_options and near_bottom) or (
            typical_options >= 2 and last.option_count == 0 and very_near_bottom
        ):
            last.is_cut_off = True

    return blocks


def crop_block_image(
    image: Image.Image | None,
    region: Region,
    block: QuestionBlock,
    pad: int = 12,
) -> Image.Image | None:
    """Crop the captured screen image tightly around a single QuestionBlock for crisp Vision AI."""
    if image is None or not block.items:
        return image
    w_img, h_img = image.size
    xs = [pt[0] - region.left for it in block.items for pt in (it.get("bbox") or [[it["center_x"], it["center_y"]]])]
    ys = [pt[1] - region.top for it in block.items for pt in (it.get("bbox") or [[it["center_x"], it["center_y"]]])]
    if not xs or not ys:
        return image
    x1 = max(0, int(min(xs)) - 34)
    y1 = max(0, int(min(ys)) - pad)
    x2 = min(w_img, int(max(xs)) + 40)
    y2 = min(h_img, int(max(ys)) + pad)
    if x2 - x1 < 40 or y2 - y1 < 20:
        return image
    return image.crop((x1, y1, x2, y2))


class StabilityTracker:
    """2-frame stability lock + 2-layer per-question deduplication (question_num + RapidFuzz stem)."""

    def __init__(
        self,
        stability_threshold: float = 0.85,
        dedup_threshold: float = 0.90,
        max_history: int = 150,
    ) -> None:
        self.stability_threshold = stability_threshold
        self.dedup_threshold = dedup_threshold
        self.max_history = max_history
        self.prev_text: str = ""
        self.last_answered_text: str = ""
        self.last_non_quiz_text: str = ""
        self._last_answered_opts: list[str] = []
        self._last_non_quiz_signals: tuple[int, int] = (0, 0)
        self.answered_history: list[str] = []
        self.answered_stems: list[str] = []
        self.answered_q_nums: dict[int, str] = {}

    @staticmethod
    def _option_lines_signature(raw_text: str) -> list[str]:
        return [
            strip_vietnamese_accents(normalize_whitespace(ln)).lower().rstrip(".,;:!? ")
            for ln in (raw_text or "").splitlines()
            if _OPTION_LINE_RE.match(ln)
        ]

    @staticmethod
    def _quiz_signal_counts(raw_text: str) -> tuple[int, int]:
        lines = (raw_text or "").splitlines()
        opts = sum(1 for ln in lines if _OPTION_LINE_RE.match(ln))
        qmarks = (raw_text or "").count("?")
        return opts, qmarks

    def evaluate(self, current_text: str) -> tuple[str, float]:
        normalized = normalize_whitespace(current_text)
        if not normalized:
            self.prev_text = ""
            return "waiting_stability", 0.0

        if self.last_answered_text:
            dup_sim = text_similarity(normalized, self.last_answered_text)
            if dup_sim >= self.dedup_threshold:
                cur_opts = self._option_lines_signature(current_text)
                if not cur_opts or cur_opts == self._last_answered_opts:
                    self.prev_text = normalized
                    return "duplicate", dup_sim

        if self.last_non_quiz_text:
            nq_sim = text_similarity(normalized, self.last_non_quiz_text)
            cur_opts, cur_q = self._quiz_signal_counts(current_text)
            prev_opts, prev_q = self._last_non_quiz_signals
            if nq_sim >= 0.94 and cur_opts <= prev_opts and cur_q <= prev_q:
                self.prev_text = normalized
                return "duplicate", nq_sim
            # New quiz popup appeared over previously non-quiz slide -> clear non-quiz lock & re-confirm stability
            self.last_non_quiz_text = ""
            self._last_non_quiz_signals = (0, 0)
            self.prev_text = ""

        if self.prev_text:
            stab_sim = text_similarity(normalized, self.prev_text)
            if stab_sim >= self.stability_threshold:
                return "stable_new", stab_sim
            self.prev_text = normalized
            return "waiting_stability", stab_sim

        self.prev_text = normalized
        return "waiting_stability", 0.0

    def mark_answered(self, text: str) -> None:
        normalized = normalize_whitespace(text)
        self.last_answered_text = normalized
        self._last_answered_opts = self._option_lines_signature(text)
        self.last_non_quiz_text = ""
        self._last_non_quiz_signals = (0, 0)
        self.prev_text = normalized

    def mark_non_quiz(self, text: str) -> None:
        normalized = normalize_whitespace(text)
        self.last_non_quiz_text = normalized
        self._last_non_quiz_signals = self._quiz_signal_counts(text)
        self.prev_text = normalized

    def is_question_answered(
        self,
        question_text: str,
        threshold: float = 0.82,
        header_text: str = "",
    ) -> bool:
        """2-layer scroll-proof dedup: (1) question number + loose stem check, (2) RapidFuzz stem set."""
        norm = normalize_whitespace(question_text)
        if not norm:
            return False

        stem = extract_question_stem(question_text)
        q_num = extract_question_number(header_text or question_text)

        # Layer 1: Same question number with compatible stem (prevents re-solving even with OCR typos!)
        if q_num is not None and q_num in self.answered_q_nums:
            prev_stem = self.answered_q_nums[q_num]
            if len(stem) < 12 or len(prev_stem) < 12:
                return True
            if stem_token_similarity(stem, prev_stem) >= 0.55:
                return True

        # Layer 2: Accent-stripped stem similarity (ignores A/B/C/D and header OCR noise)
        if len(stem.split()) >= 4:
            for old_stem in self.answered_stems:
                if stem_token_similarity(stem, old_stem) >= 0.72:
                    return True

        # Layer 3: Fallback full-text similarity for short questions
        for old in self.answered_history:
            if text_similarity(norm, old) >= threshold:
                return True
        return False

    def mark_question_answered(self, question_text: str, header_text: str = "") -> None:
        norm = normalize_whitespace(question_text)
        if not norm:
            return
        stem = extract_question_stem(question_text)
        q_num = extract_question_number(header_text or question_text)
        if q_num is not None:
            self.answered_q_nums[q_num] = stem

        if not self.is_question_answered(norm, header_text=header_text):
            self.answered_history.append(norm)
            if len(self.answered_history) > self.max_history:
                self.answered_history = self.answered_history[-self.max_history :]
        if stem and stem not in self.answered_stems:
            self.answered_stems.append(stem)
            if len(self.answered_stems) > self.max_history:
                self.answered_stems = self.answered_stems[-self.max_history :]

    def reset(self) -> None:
        self.prev_text = ""
        self.last_answered_text = ""
        self.last_non_quiz_text = ""
        self._last_answered_opts = []
        self._last_non_quiz_signals = (0, 0)
        self.answered_history.clear()
        self.answered_stems.clear()
        self.answered_q_nums.clear()


def _sort_reading_order(items: list[dict[str, Any]], row_tolerance_px: int | None = None) -> list[dict[str, Any]]:
    if not items:
        return []

    if row_tolerance_px is None:
        line_h = _estimate_median_line_height(items)
        row_tolerance_px = max(10, int(round(line_h * 0.58)))

    by_y = sorted(items, key=lambda it: (it["center_y"], it["center_x"]))
    rows: list[list[dict[str, Any]]] = []
    for item in by_y:
        if not rows:
            rows.append([item])
            continue
        row_avg_y = sum(r["center_y"] for r in rows[-1]) / len(rows[-1])
        if abs(item["center_y"] - row_avg_y) <= row_tolerance_px:
            rows[-1].append(item)
        else:
            rows.append([item])

    ordered: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda it: it["center_x"])
        ordered.extend(row)

    for idx, item in enumerate(ordered):
        item["index"] = idx
    return ordered


def _to_abs_bbox(
    box: Any,
    region_left: int,
    region_top: int,
    coord_scale: float = 1.0,
) -> list[list[float]]:
    points = box.tolist() if hasattr(box, "tolist") else list(box)
    inv = 1.0 / coord_scale if coord_scale > 0 else 1.0
    return [
        [float(region_left) + float(pt[0]) * inv, float(region_top) + float(pt[1]) * inv]
        for pt in points
    ]


def normalize_ocr_output(
    raw_output: Any,
    region_left: int,
    region_top: int,
    coord_scale: float = 1.0,
) -> list[dict[str, Any]]:
    if raw_output is None:
        return []

    entries: list[tuple[Any, str, float]] = []

    if hasattr(raw_output, "boxes") and hasattr(raw_output, "txts"):
        boxes = getattr(raw_output, "boxes", None)
        txts = getattr(raw_output, "txts", None)
        scores = getattr(raw_output, "scores", None)
        if boxes is not None and txts is not None:
            score_list = list(scores) if scores is not None else [1.0] * len(txts)
            for box, txt, sc in zip(boxes, txts, score_list):
                entries.append((box, str(txt), float(sc) if sc is not None else 1.0))
    else:
        result_list = raw_output
        if isinstance(raw_output, tuple):
            result_list = raw_output[0] if raw_output else None
        if result_list:
            for item in result_list:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                box = item[0]
                txt = str(item[1])
                sc = float(item[2]) if len(item) > 2 and item[2] is not None else 1.0
                entries.append((box, txt, sc))

    normalized_items: list[dict[str, Any]] = []
    for box, txt, score in entries:
        cleaned_txt = normalize_whitespace(txt)
        if not cleaned_txt or box is None:
            continue
        abs_bbox = _to_abs_bbox(box, region_left, region_top, coord_scale=coord_scale)
        if not abs_bbox:
            continue
        center_x = round(sum(pt[0] for pt in abs_bbox) / len(abs_bbox))
        center_y = round(sum(pt[1] for pt in abs_bbox) / len(abs_bbox))
        normalized_items.append(
            {
                "index": 0,
                "text": cleaned_txt,
                "score": round(score, 4),
                "bbox": abs_bbox,
                "center_x": center_x,
                "center_y": center_y,
            }
        )

    return _sort_reading_order(normalized_items)


def available_winocr_languages() -> list[str]:
    """List installed Windows.Media.Ocr language tags (e.g. ['en-US', 'vi-VN'])."""
    if sys.platform != "win32":
        return []
    try:
        from winrt.windows.media.ocr import OcrEngine as WinOcrEngine

        return [str(lang.language_tag) for lang in WinOcrEngine.available_recognizer_languages]
    except Exception:
        return []


def has_vietnamese_winocr() -> bool:
    """Return True if Windows has a native Vietnamese OCR pack ('vi' / 'vi-VN') installed."""
    return any(tag.lower().startswith("vi") for tag in available_winocr_languages())


class _WinOCRAdapter:
    """Zero-RAM-overhead Windows 10/11 native OCR adapter (activates when vi-VN pack is installed)."""

    def __init__(self, lang_tag: str = "vi-VN", timeout_sec: float = 2.5) -> None:
        self.lang_tag = lang_tag
        self.timeout_sec = timeout_sec
        self._engine: Any = None
        self._disabled: bool = False

    def _ensure_engine(self) -> Any:
        if self._disabled:
            return None
        if self._engine is not None:
            return self._engine
        try:
            from winrt.windows.globalization import Language
            from winrt.windows.media.ocr import OcrEngine as WinOcrEngine

            eng = WinOcrEngine.try_create_from_language(Language(self.lang_tag))
            if eng is None:
                self._disabled = True
                return None
            self._engine = eng
            return self._engine
        except Exception:
            self._disabled = True
            return None

    def scan_image(
        self,
        image: Image.Image,
        region_left: int = 0,
        region_top: int = 0,
        coord_scale: float = 1.0,
    ) -> list[dict[str, Any]] | None:
        eng = self._ensure_engine()
        if eng is None:
            return None

        try:
            from winrt.windows.graphics.imaging import (
                BitmapAlphaMode,
                BitmapPixelFormat,
                SoftwareBitmap,
            )
            from winrt.windows.storage.streams import DataWriter

            rgba = image.convert("RGBA") if image.mode != "RGBA" else image
            writer = DataWriter()
            writer.write_bytes(rgba.tobytes("raw", "BGRA"))
            ibuf = writer.detach_buffer()
            bitmap = SoftwareBitmap.create_copy_from_buffer(
                ibuf,
                BitmapPixelFormat.BGRA8,
                rgba.width,
                rgba.height,
                BitmapAlphaMode.IGNORE,
            )

            async def _run() -> Any:
                return await asyncio.wait_for(
                    eng.recognize_async(bitmap), timeout=self.timeout_sec
                )

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(_run())
            finally:
                loop.close()

            raw_entries: list[tuple[list[list[float]], str, float]] = []
            for line in result.lines:
                txt = normalize_whitespace(str(line.text))
                if not txt:
                    continue
                words = list(line.words)
                if not words:
                    continue
                min_x = min(float(w.bounding_rect.x) for w in words)
                min_y = min(float(w.bounding_rect.y) for w in words)
                max_x = max(float(w.bounding_rect.x + w.bounding_rect.width) for w in words)
                max_y = max(float(w.bounding_rect.y + w.bounding_rect.height) for w in words)
                box = [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]]
                raw_entries.append((box, txt, 0.96))

            return normalize_ocr_output(
                raw_entries,
                region_left=region_left,
                region_top=region_top,
                coord_scale=coord_scale,
            )
        except Exception:
            # Disable WinOCR for this session if COM/sandbox blocks it so RapidOCR takes over instantly
            self._disabled = True
            return None


class OCREngine:
    """Hybrid OCR engine: prefers Windows Native vi-VN OCR (~0MB RAM) with automatic RapidOCR fallback."""

    def __init__(self, prefer_winocr: bool = True) -> None:
        self._engine: Any = None
        self._backend_name: str = ""
        self._winocr: _WinOCRAdapter | None = None
        self._winocr_langs: list[str] = available_winocr_languages() if prefer_winocr else []
        if prefer_winocr:
            vi_tags = [t for t in self._winocr_langs if t.lower().startswith("vi")]
            if vi_tags:
                self._winocr = _WinOCRAdapter(lang_tag=vi_tags[0])

    def get_status_summary(self) -> str:
        if self._winocr is not None and not self._winocr._disabled:
            return f"OCR: WinOCR ({self._winocr.lang_tag}) + RapidOCR dự phòng"
        if self._winocr_langs:
            langs = ", ".join(self._winocr_langs[:3])
            return f"OCR: RapidOCR (WinOCR hiện có {langs}; cài gói Tiếng Việt trong Windows để bật WinOCR)"
        return "OCR: RapidOCR"

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine

        try:
            from rapidocr import RapidOCR

            self._engine = RapidOCR()
            self._backend_name = "rapidocr"
            return self._engine
        except ImportError:
            pass

        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
            self._backend_name = "rapidocr_onnxruntime"
            return self._engine
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài đặt RapidOCR. Hãy chạy: pip install rapidocr onnxruntime"
            ) from exc

    @property
    def backend_name(self) -> str:
        if self._winocr is not None and not self._winocr._disabled:
            return f"winocr:{self._winocr.lang_tag}"
        return self._backend_name

    def scan_image(
        self,
        image: Image.Image,
        region_left: int = 0,
        region_top: int = 0,
    ) -> tuple[list[dict[str, Any]], str]:
        img_rgb = image.convert("RGB") if image.mode != "RGB" else image

        coord_scale = 1.0
        w, h = img_rgb.size
        if h > 0 and h < 420 and w * 2 <= 2600:
            coord_scale = 2.0
            img_for_ocr = img_rgb.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        else:
            img_for_ocr = img_rgb

        # Fast path: Windows Native Vietnamese OCR (~100ms, crisp diacritics, ~0 extra RAM)
        if self._winocr is not None and not self._winocr._disabled:
            win_items = self._winocr.scan_image(
                img_for_ocr,
                region_left=region_left,
                region_top=region_top,
                coord_scale=coord_scale,
            )
            if win_items:
                self._backend_name = f"winocr:{self._winocr.lang_tag}"
                joined_text = "\n".join(item["text"] for item in win_items)
                return win_items, joined_text

        # Reliable cross-environment fallback: RapidOCR ONNX
        engine = self._ensure_engine()
        img_array = np.asarray(img_for_ocr)
        raw_output = engine(img_array)
        items = normalize_ocr_output(
            raw_output,
            region_left=region_left,
            region_top=region_top,
            coord_scale=coord_scale,
        )
        joined_text = "\n".join(item["text"] for item in items)
        return items, joined_text

    def scan_region(self, region: Region) -> tuple[Image.Image, list[dict[str, Any]], str]:
        image = capture_region(region)
        items, joined_text = self.scan_image(
            image,
            region_left=region.left,
            region_top=region.top,
        )
        return image, items, joined_text


_SUBMIT_TEXT_SET = {"gui", "guibai", "guidapan", "guicautraloi", "submit"}
_SUBMIT_OCR_TYPOS = {
    "gui", "gii", "gul", "gu1", "gvi", "giri", "gi", "gu",
    "cui", "ci", "cu", "g1", "gl", "6ui", "6i", "qui",
}
_CONTINUE_TEXT_SET = {
    "continue",
    "continu",
    "contin",
    "c0ntinue",
    "cont1nue",
    "continve",
    "tieptuc",
    "tiptc",
    "tieptc",
    "tiptuc",
    "tiept",
}

_QUESTION_PROMPT_SNIPPETS = (
    "chon dap an",
    "chon cau",
    "phat bieu nao",
    "menh de nao",
    "cau nao",
    "dap an nao",
    "select the correct",
    "choose the correct",
    "which of the following",
    "which statement",
)

_INCORRECT_FEEDBACK_PHRASES = (
    "khong chinh xac",
    "chua chinh xac",
    "khong dung",
    "chua dung",
    "tra loi sai",
    "tra li sai",
    "dap an sai",
    "ket qua sai",
    "sai roi",
    "ban da sai",
    "not correct",
    "incorrect",
    "wrong",
    "try again",
    "thu lai",
    "lam lai",
)

_STRONG_CORRECT_FEEDBACK_PHRASES = (
    "ban da tra loi dung",
    "ban da tra li dung",
    "cau tra loi dung",
    "ban tra loi dung",
    "tra loi dung",
    "tra li dung",
    "tr li dung",
    "tr loi dung",
    "dap an chinh xac",
    "hoan toan chinh xac",
    "rat chinh xac",
    "chinh xac",
    "ban da dung",
    "ban lam dung",
    "ket qua dung",
    "chuc mung",
    "hoan ho",
    "tuyet voi",
    "xuat sac",
    "you are correct",
    "thats correct",
    "that is correct",
    "correct answer",
    "well done",
    "good job",
    "great job",
    "nice work",
    "excellent",
    "bravo",
    "you got it",
    "thats right",
    "that is right",
)

_MEDIUM_CORRECT_FEEDBACK_PHRASES = (
    "dap an dung",
    "dung roi",
    "correct",
    "dung",
)


def _normalize_alnum_ascii(text: str) -> str:
    ascii_txt = strip_vietnamese_accents(normalize_whitespace(text)).lower()
    return normalize_whitespace(re.sub(r"[^a-z0-9\s]", " ", ascii_txt))


def match_action_button_text(
    text: str,
    target: str,
    allow_short_red: bool = False,
) -> bool:
    """Return True if OCR text matches the target action button ('submit' -> Gửi, 'continue' -> CONTINUE)."""
    alnum = _normalize_alnum_ascii(text)
    if not alnum:
        return False
    compact = alnum.replace(" ", "")
    if target == "submit":
        if compact in _SUBMIT_TEXT_SET:
            return True
        if allow_short_red:
            if compact in _SUBMIT_OCR_TYPOS or compact == "g":
                return True
            if len(compact) in (3, 4) and compact.startswith("g") and compact.endswith(("i", "l", "1")):
                return text_similarity(compact, "gui") >= 0.66
        return False
    if target == "continue":
        if compact in _CONTINUE_TEXT_SET:
            return True
        if len(compact) >= 6 and text_similarity(compact, "continue") >= 0.75:
            return True
        tokens = alnum.split()
        if len(tokens) <= 4:
            if "tiep tuc" in alnum:
                return True
            for tok in tokens:
                if tok in _CONTINUE_TEXT_SET or (
                    len(tok) >= 6 and text_similarity(tok, "continue") >= 0.75
                ):
                    return True
        if allow_short_red and len(compact) >= 5 and compact.startswith("cont"):
            if text_similarity(compact, "continue") >= 0.65:
                return True
        return False
    return False


def _red_button_mask(arr: np.ndarray) -> np.ndarray:
    """Boolean mask selecting vivid red button pixels in an RGB array."""
    arr16 = arr.astype(np.int16)
    r = arr16[:, :, 0]
    g = arr16[:, :, 1]
    b = arr16[:, :, 2]
    return (
        (r >= 95)
        & ((r - g) >= 36)
        & ((r - b) >= 36)
        & (r >= 1.40 * np.maximum(g, 1))
        & (r >= 1.40 * np.maximum(b, 1))
        & ((g - b) <= 65)
    )


def _green_banner_mask(arr: np.ndarray) -> np.ndarray:
    """Boolean mask selecting dark forest & vivid green feedback/checkmark pixels in RGB."""
    arr16 = arr.astype(np.int16)
    r = arr16[:, :, 0]
    g = arr16[:, :, 1]
    b = arr16[:, :, 2]
    return (
        (g >= 52)
        & ((g - r) >= 20)
        & ((g - b) >= 14)
        & (r <= 155)
        & (g >= 1.35 * np.maximum(r, 1))
    )


def _is_color_button_patch(
    arr: np.ndarray,
    region: Region,
    bbox: Sequence[Sequence[float]],
    mask_fn: Any = _red_button_mask,
) -> bool:
    """Verify that the padded region around an OCR item bbox has a solid colored button background."""
    if not bbox or arr.size == 0:
        return False
    h_img, w_img = arr.shape[:2]
    xs = [float(pt[0]) - region.left for pt in bbox]
    ys = [float(pt[1]) - region.top for pt in bbox]
    x1 = max(0, int(min(xs)) - 14)
    y1 = max(0, int(min(ys)) - 8)
    x2 = min(w_img, int(max(xs)) + 14)
    y2 = min(h_img, int(max(ys)) + 8)
    if x2 <= x1 or y2 <= y1:
        return False
    patch = arr[y1:y2, x1:x2]
    mask = mask_fn(patch)
    cnt = int(np.sum(mask))
    total = max(1, patch.shape[0] * patch.shape[1])
    return cnt >= 80 and (cnt / float(total)) >= 0.22


def _find_color_boxes(
    mask: np.ndarray,
    min_w: int = 28,
    min_h: int = 16,
    max_w: int = 500,
    max_h: int = 140,
    min_fill: float = 0.35,
) -> list[tuple[int, int, int, int, int]]:
    """Find rectangular solid-color UI components (x, y, w, h, area) in a boolean mask."""
    if mask.size == 0 or not bool(mask.any()):
        return []

    boxes: list[tuple[int, int, int, int, int]] = []
    try:
        import cv2

        num, _labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for idx in range(1, num):
            x, y, w, h, area = (int(v) for v in stats[idx])
            if (
                min_w <= w <= max_w
                and min_h <= h <= max_h
                and (area / float(max(1, w * h))) >= min_fill
            ):
                boxes.append((x, y, w, h, area))
        return boxes
    except ImportError:
        pass

    h, w = mask.shape
    scale = 2 if max(w, h) >= 1200 else 1
    m = mask[::scale, ::scale] if scale > 1 else mask
    mh, mw = m.shape
    visited = np.zeros_like(m, dtype=bool)
    max_area_scaled = max(1, (max_w * max_h) // (scale * scale))

    for r in np.flatnonzero(m.any(axis=1)):
        for c in np.flatnonzero(m[r] & ~visited[r]):
            if visited[r, c]:
                continue
            q: deque[tuple[int, int]] = deque([(int(r), int(c))])
            visited[r, c] = True
            min_r = max_r = int(r)
            min_c = max_c = int(c)
            area = 0
            while q:
                cr, cc = q.popleft()
                area += 1
                if cr < min_r:
                    min_r = cr
                if cr > max_r:
                    max_r = cr
                if cc < min_c:
                    min_c = cc
                if cc > max_c:
                    max_c = cc
                if area > max_area_scaled * 3:
                    continue
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < mh and 0 <= nc < mw and m[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            bx = min_c * scale
            by = min_r * scale
            bw = (max_c - min_c + 1) * scale
            bh = (max_r - min_r + 1) * scale
            barea = area * scale * scale
            if (
                min_w <= bw <= max_w
                and min_h <= bh <= max_h
                and (barea / float(max(1, bw * bh))) >= min_fill
            ):
                boxes.append((bx, by, bw, bh, barea))
    return boxes


def _prepare_colored_box_for_ocr(
    image: Image.Image,
    box: tuple[int, int, int, int],
    bg_channel: str = "red",
    binary_sharp: bool = False,
) -> Image.Image | None:
    """Extract white/light text inside a solid red or green button into high-contrast black-on-white."""
    x, y, w, h = box
    crop = image.crop((x, y, x + w, y + h)).convert("RGB")
    carr_u8 = np.asarray(crop)
    if carr_u8.size == 0:
        return None
    carr = carr_u8.astype(np.float32)
    if bg_channel == "green":
        fg_signal = 0.5 * (carr[:, :, 0] + carr[:, :, 2])
        bg_mask = _green_banner_mask(carr_u8)
    else:
        fg_signal = 0.5 * (carr[:, :, 1] + carr[:, :, 2])
        bg_mask = _red_button_mask(carr_u8)

    lo = float(np.percentile(fg_signal, 25))
    hi = float(np.percentile(fg_signal, 98))
    if hi - lo < 18.0:
        return None

    # Suppress bright pixels outside the rounded button contour so outer corners stay white when inverted.
    try:
        import cv2

        contours, _ = cv2.findContours(
            bg_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            inside = np.zeros(bg_mask.shape, dtype=np.uint8)
            cv2.drawContours(inside, contours, -1, 1, thickness=-1)
            fg_signal = np.where(inside > 0, fg_signal, lo)
    except Exception:
        pass

    norm = np.clip((fg_signal - lo) / max(10.0, hi - lo), 0.0, 1.0)
    if binary_sharp:
        inv_gray = np.where(norm >= 0.42, 0, 255).astype(np.uint8)
        scale = max(3, min(5, round(96.0 / max(1, h))))
        border = 48
    else:
        inv_gray = (255.0 * (1.0 - norm)).astype(np.uint8)
        scale = max(2, min(4, round(72.0 / max(1, h))))
        border = 32
    soft_img = Image.fromarray(inv_gray).convert("RGB")
    upscaled = soft_img.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
    return ImageOps.expand(upscaled, border=border, fill=(255, 255, 255))


def find_red_button(
    image: Image.Image | None,
    region: Region,
    ocr_items: list[dict[str, Any]],
    target: str,
    ocr_engine: OCREngine | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Locate a solid red 'Gửi' (target='submit') or 'CONTINUE' (target='continue') button."""
    if image is None:
        return None, ""

    img_rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(img_rgb)

    # 1. Fast path: existing OCR items that match target text AND sit on a solid red button background
    for it in ocr_items:
        txt = it.get("text", "")
        if not match_action_button_text(txt, target, allow_short_red=True):
            continue
        cx, cy = int(it.get("center_x", -1)), int(it.get("center_y", -1))
        if not region.contains_point(cx, cy):
            continue
        if _is_color_button_patch(arr, region, it.get("bbox") or [], mask_fn=_red_button_mask):
            return it, "OCR + nền đỏ"

    # 2. Fallback: detect red rectangular button blobs directly and OCR white-on-red text
    if ocr_engine is None:
        return None, ""

    red_mask = _red_button_mask(arr)
    candidates = _find_color_boxes(
        red_mask,
        min_w=22,
        min_h=14,
        max_w=500,
        max_h=140,
        min_fill=0.35,
    )
    h_img, w_img = arr.shape[:2]
    filtered = [
        (x, y, w, h, area)
        for (x, y, w, h, area) in candidates
        if 0.85 <= (w / float(max(1, h))) <= 10.0
        and not (x > w_img - 140 and y < 50)
    ]
    # Prefer buttons in lower/larger regions first (max 16 blobs to handle pages with red icons)
    filtered.sort(key=lambda b: (b[1], b[4]), reverse=True)

    for x, y, w, h, _area in filtered[:16]:
        matched_txt = ""
        for sharp_pass in (False, True):
            prep = _prepare_colored_box_for_ocr(
                img_rgb, (x, y, w, h), bg_channel="red", binary_sharp=sharp_pass
            )
            if prep is None:
                continue
            sub_items, sub_text = ocr_engine.scan_image(prep)
            if match_action_button_text(sub_text, target, allow_short_red=True):
                matched_txt = sub_text
                break
            for sit in sub_items:
                if match_action_button_text(sit.get("text", ""), target, allow_short_red=True):
                    matched_txt = sit.get("text", "")
                    break
            if matched_txt:
                break
        if matched_txt:
            cx = int(region.left + x + w // 2)
            cy = int(region.top + y + h // 2)
            if not region.contains_point(cx, cy):
                continue
            btn_item = {
                "index": -1,
                "text": normalize_whitespace(matched_txt),
                "score": 0.95,
                "bbox": [
                    [float(region.left + x), float(region.top + y)],
                    [float(region.left + x + w), float(region.top + y)],
                    [float(region.left + x + w), float(region.top + y + h)],
                    [float(region.left + x), float(region.top + y + h)],
                ],
                "center_x": cx,
                "center_y": cy,
            }
            return btn_item, "Nhận diện vùng nút đỏ + OCR"

    return None, ""


def find_feedback_anchor(
    ocr_items: list[dict[str, Any]],
    pre_submit_text: str = "",
) -> tuple[int, int] | None:
    """Locate (center_x, center_y) of an already-confirmed 'correct' feedback OCR item."""
    pre_lines = [
        _normalize_alnum_ascii(ln)
        for ln in (pre_submit_text or "").splitlines()
        if _normalize_alnum_ascii(ln)
    ]

    def _scan(items_pool: list[dict[str, Any]], allow_medium: bool) -> tuple[int, int] | None:
        matches: list[tuple[int, int]] = []
        for it in items_pool:
            raw = it.get("text", "")
            norm = _normalize_alnum_ascii(raw)
            if not norm or _is_question_prompt_line(norm, raw):
                continue
            is_hit = (
                _match_phrase_list(norm, _STRONG_CORRECT_FEEDBACK_PHRASES) is not None
                or bool(re.search(r"\btr[a-z]?\s*l[a-z0-9\s]{0,6}\s*d[uo0i]?n?g\b", norm))
                or bool(re.search(r"\bdung\s+\d+(?:\s+\d+){1,2}\s+diem\b", norm))
            )
            if not is_hit and allow_medium:
                med = _match_phrase_list(norm, _MEDIUM_CORRECT_FEEDBACK_PHRASES)
                if med is not None and (med != "dung" or len(norm.split()) <= 5):
                    is_hit = True
            if is_hit:
                cx, cy = int(it.get("center_x", -1)), int(it.get("center_y", -1))
                if cx >= 0 and cy >= 0:
                    matches.append((cx, cy))
        if not matches:
            return None
        matches.sort(key=lambda pt: pt[1], reverse=True)
        return matches[0]

    items = ocr_items or []
    if pre_lines:
        new_items = [
            it
            for it in items
            if (norm := _normalize_alnum_ascii(it.get("text", "")))
            and norm not in pre_lines
            and not any(text_similarity(norm, p) >= 0.88 for p in pre_lines)
        ]
        hit = _scan(new_items, allow_medium=True)
        if hit is not None:
            return hit
    return _scan(items, allow_medium=not bool(pre_lines))


def find_continue_button(
    image: Image.Image | None,
    region: Region,
    ocr_items: list[dict[str, Any]],
    ocr_engine: OCREngine | None = None,
    feedback_anchor: tuple[int, int] | None = None,
    submit_pos: tuple[int, int] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Locate 'CONTINUE' / 'Tiếp tục' button (red, OCR text, or red white-text box opposite feedback)."""
    btn, method = find_red_button(
        image, region, ocr_items, target="continue", ocr_engine=ocr_engine
    )
    if btn is not None:
        return btn, method

    cands: list[dict[str, Any]] = []
    for it in ocr_items:
        txt = it.get("text", "")
        alnum = _normalize_alnum_ascii(txt)
        if not alnum or len(alnum.split()) > 4:
            continue
        if not match_action_button_text(txt, "continue"):
            continue
        cx, cy = int(it.get("center_x", -1)), int(it.get("center_y", -1))
        if not region.contains_point(cx, cy):
            continue
        cands.append(it)

    if cands:
        cands.sort(key=lambda it: (int(it.get("center_y", 0)), int(it.get("center_x", 0))), reverse=True)
        return cands[0], "OCR nút CONTINUE (sau khi xác nhận Đúng)"

    # Pass 3 (Positional Opposite Red-Button Fallback — only when 'correct' feedback anchor is confirmed)
    if image is not None and feedback_anchor is not None:
        img_rgb = image.convert("RGB") if image.mode != "RGB" else image
        arr = np.asarray(img_rgb)
        h_img, w_img = arr.shape[:2]
        red_boxes = _find_color_boxes(
            _red_button_mask(arr),
            min_w=55,
            min_h=20,
            max_w=320,
            max_h=90,
            min_fill=0.45,
        )
        fb_x, fb_y = feedback_anchor
        row_matches: list[tuple[bool, int, int, int, int, int, int]] = []
        for x, y, w, h, _area in red_boxes:
            if y < int(h_img * 0.18) or (x > w_img - 140 and y < 50):
                continue
            ratio = w / float(max(1, h))
            if not (1.45 <= ratio <= 7.0):
                continue
            cx = int(region.left + x + w // 2)
            cy = int(region.top + y + h // 2)
            if not region.contains_point(cx, cy):
                continue
            if abs(cy - fb_y) > 115 or cx <= fb_x + 40:
                continue
            if submit_pos is not None and abs(cx - submit_pos[0]) <= 60 and abs(cy - submit_pos[1]) <= 40:
                continue
            overlap_submit = any(
                abs(int(it.get("center_x", -1)) - cx) <= w // 2 + 8
                and abs(int(it.get("center_y", -1)) - cy) <= h // 2 + 8
                and (
                    match_action_button_text(it.get("text", ""), "submit", allow_short_red=True)
                    or "huy" in _normalize_alnum_ascii(it.get("text", ""))
                )
                for it in (ocr_items or [])
            )
            if overlap_submit:
                continue
            patch = arr[y : y + h, x : x + w].astype(np.float32)
            if patch.size == 0:
                continue
            fg_sig = 0.5 * (patch[:, :, 1] + patch[:, :, 2])
            lo = float(np.percentile(fg_sig, 25))
            hi = float(np.percentile(fg_sig, 98))
            if hi - lo < 40.0:
                continue
            white_ratio = float((fg_sig > lo + 0.50 * (hi - lo)).mean())
            if not (0.02 <= white_ratio <= 0.50):
                continue
            row_matches.append((abs(cy - fb_y) <= 65, cx, cy, x, y, w, h))

        if row_matches:
            row_matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _same_row, cx, cy, x, y, w, h = row_matches[0]
            btn_item = {
                "index": -1,
                "text": "CONTINUE",
                "score": 0.90,
                "bbox": [
                    [float(region.left + x), float(region.top + y)],
                    [float(region.left + x + w), float(region.top + y)],
                    [float(region.left + x + w), float(region.top + y + h)],
                    [float(region.left + x), float(region.top + y + h)],
                ],
                "center_x": cx,
                "center_y": cy,
            }
            return btn_item, "Nút đỏ chữ trắng đối diện 'Trả lời đúng'"

    return None, ""


def _is_question_prompt_line(norm_line: str, raw_line: str = "") -> bool:
    if raw_line.strip().endswith("?"):
        return True
    if _OPTION_LINE_RE.match(raw_line) or re.match(
        r"^\s*(?:[✓✔×✗xXoO0•●○☐□\[\]\-\*\s]+)?[A-Da-d][\.\)\:]\s+",
        raw_line,
    ):
        return True
    return any(snip in norm_line for snip in _QUESTION_PROMPT_SNIPPETS)


def _match_phrase_list(line: str, phrases: tuple[str, ...]) -> str | None:
    for phrase in phrases:
        if re.search(rf"\b{re.escape(phrase)}\b", line):
            return phrase
    return None


def detect_answer_feedback(
    ocr_items: list[dict[str, Any]],
    full_text: str,
    pre_submit_text: str = "",
    image: Image.Image | None = None,
    region: Region | None = None,
    ocr_engine: OCREngine | None = None,
) -> tuple[str, str]:
    """Evaluate post-submit screen text/banners for 'correct', 'incorrect', or 'pending'."""
    pre_lines = [
        _normalize_alnum_ascii(ln)
        for ln in (pre_submit_text or "").splitlines()
        if _normalize_alnum_ascii(ln)
    ]

    raw_lines: list[str] = [
        it.get("text", "") for it in ocr_items if normalize_whitespace(it.get("text", ""))
    ]
    if not raw_lines and full_text:
        raw_lines = [ln for ln in full_text.splitlines() if normalize_whitespace(ln)]

    cur_pairs: list[tuple[str, str]] = []
    for raw in raw_lines:
        norm = _normalize_alnum_ascii(raw)
        if norm:
            cur_pairs.append((norm, raw))

    if pre_lines:
        new_pairs = [
            (norm, raw)
            for norm, raw in cur_pairs
            if norm not in pre_lines and not any(text_similarity(norm, p) >= 0.88 for p in pre_lines)
        ]
    else:
        new_pairs = list(cur_pairs)

    def _evaluate_pairs(pairs: list[tuple[str, str]], allow_medium: bool) -> tuple[str, str] | None:
        # 1. Strong unambiguous incorrect phrases first (skip long quiz option sentences for loose 'khong dung')
        for norm, raw in pairs:
            if _is_question_prompt_line(norm, raw):
                continue
            neg = _match_phrase_list(norm, _INCORRECT_FEEDBACK_PHRASES)
            if neg is not None:
                if neg in ("khong dung", "chua dung", "wrong") and len(norm.split()) > 6:
                    continue
                return "incorrect", neg
            if re.search(r"\btr[a-z]?\s*l[a-z0-9\s]{0,6}\s*sai\b", norm):
                return "incorrect", "tra loi sai"

        # 2. Strong unambiguous correct phrases (including RapidOCR 'tr li dung' / 'tra l i dung')
        for norm, raw in pairs:
            if _is_question_prompt_line(norm, raw):
                continue
            pos = _match_phrase_list(norm, _STRONG_CORRECT_FEEDBACK_PHRASES)
            if pos is not None:
                return "correct", pos
            if re.search(r"\btr[a-z]?\s*l[a-z0-9\s]{0,6}\s*d[uo0i]?n?g\b", norm):
                return "correct", "tra loi dung"
            if re.search(r"\bdung\s+\d+(?:\s+\d+){1,2}\s+diem\b", norm):
                return "correct", "dung diem"

        # 3. Short/medium feedback phrases only after strong phrases did not match
        if allow_medium:
            for norm, raw in pairs:
                if _is_question_prompt_line(norm, raw):
                    continue
                if re.search(r"\bsai\b", norm) and len(norm.split()) <= 4:
                    return "incorrect", "sai"
                med = _match_phrase_list(norm, _MEDIUM_CORRECT_FEEDBACK_PHRASES)
                if med is not None and (med != "dung" or len(norm.split()) <= 5):
                    return "correct", med
        return None

    # 1. Prioritize newly appeared lines after clicking 'Gửi'
    if new_pairs:
        res = _evaluate_pairs(new_pairs, allow_medium=True)
        if res is not None:
            return res

    # 2. Fallback to full current lines using strong unambiguous feedback phrases only
    res_all = _evaluate_pairs(cur_pairs, allow_medium=False)
    if res_all is not None:
        return res_all

    # 3. Fallback: inspect solid green banners AND text right next to green checkmark icons ('tích xanh')
    if image is not None and region is not None and ocr_engine is not None:
        img_rgb = image.convert("RGB") if image.mode != "RGB" else image
        arr = np.asarray(img_rgb)
        green_mask = _green_banner_mask(arr)
        g_boxes = _find_color_boxes(
            green_mask,
            min_w=45,
            min_h=18,
            max_w=700,
            max_h=140,
            min_fill=0.35,
        )
        g_boxes.sort(key=lambda b: b[4], reverse=True)
        banner_pairs: list[tuple[str, str]] = []
        for box in g_boxes[:3]:
            prep = _prepare_colored_box_for_ocr(img_rgb, box[:4], bg_channel="green")
            if prep is None:
                continue
            _, g_txt = ocr_engine.scan_image(prep)
            gnorm = _normalize_alnum_ascii(g_txt)
            if gnorm:
                banner_pairs.append((gnorm, g_txt))
        if banner_pairs:
            res_green = _evaluate_pairs(banner_pairs, allow_medium=True)
            if res_green is not None:
                return res_green

        # Check text adjacent to small green checkmark icons ('tích xanh')
        check_boxes = _find_color_boxes(
            green_mask,
            min_w=10,
            min_h=10,
            max_w=80,
            max_h=80,
            min_fill=0.12,
        )
        w_img, h_img = img_rgb.size
        check_boxes.sort(
            key=lambda b: (1 if int(h_img * 0.12) <= b[1] <= int(h_img * 0.92) else 0, b[1]),
            reverse=True,
        )
        icon_pairs: list[tuple[str, str]] = []
        for gx, gy, gw, gh, _ in check_boxes[:8]:
            x1 = max(0, gx - 12)
            y1 = max(0, gy - 14)
            x2 = min(w_img, gx + gw + 360)
            y2 = min(h_img, gy + gh + 14)
            if x2 - x1 < 40 or y2 - y1 < 16:
                continue
            strip = img_rgb.crop((x1, y1, x2, y2))
            sw, sh = strip.size
            if sh < 80:
                strip = strip.resize((sw * 2, sh * 2), Image.Resampling.LANCZOS)
            sub_items, sub_txt = ocr_engine.scan_image(strip)
            for sit in sub_items:
                sn = _normalize_alnum_ascii(sit.get("text", ""))
                if sn:
                    icon_pairs.append((sn, sit.get("text", "")))
            if not sub_items and sub_txt:
                sn = _normalize_alnum_ascii(sub_txt)
                if sn:
                    icon_pairs.append((sn, sub_txt))
        if icon_pairs:
            res_icon = _evaluate_pairs(icon_pairs, allow_medium=True)
            if res_icon is not None:
                return res_icon

    return "pending", ""


def has_active_quiz_ui(
    image: Image.Image | None,
    region: Region,
    ocr_items: list[dict[str, Any]],
    full_text: str = "",
) -> bool:
    """Fast zero-OCR check returning True if an interactive quiz UI ('Gửi', 'CONTINUE', options, feedback) is visible."""
    if (
        find_red_button(image, region, ocr_items, target="submit", ocr_engine=None)[0] is not None
        or find_red_button(image, region, ocr_items, target="continue", ocr_engine=None)[0] is not None
    ):
        return True

    option_markers: set[str] = set()
    for it in ocr_items or []:
        txt = it.get("text", "")
        if not txt:
            continue
        cx, cy = int(it.get("center_x", -1)), int(it.get("center_y", -1))
        in_reg = region.contains_point(cx, cy) if cx >= 0 and cy >= 0 else True
        if in_reg:
            if match_action_button_text(txt, "submit", allow_short_red=False):
                return True
            alnum = _normalize_alnum_ascii(txt)
            if len(alnum.split()) <= 4 and match_action_button_text(txt, "continue"):
                return True
        m = _OPTION_LINE_RE.match(txt)
        if m:
            option_markers.add(m.group(1).upper())

    if len(option_markers) >= 2:
        return True

    fb_status, _ = detect_answer_feedback(
        ocr_items,
        full_text,
        pre_submit_text="",
        image=None,
        region=None,
        ocr_engine=None,
    )
    return fb_status != "pending"
