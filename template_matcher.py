"""Custom button/element screenshot template library with color-aware multi-scale CV2 matching."""

from __future__ import annotations

import base64
from datetime import datetime
import io
import json
from pathlib import Path
import sys
import threading
from typing import Any
import uuid

import numpy as np
from PIL import Image

from ocr_engine import Region, capture_region, normalize_whitespace

_APP_ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DEFAULT_TEMPLATES_DIR = _APP_ROOT / "templates"


def _image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class TemplateLibrary:
    """Stores user-snipped button PNG templates and runs color+structure matching on screen."""

    def __init__(self, templates_dir: Path | str = DEFAULT_TEMPLATES_DIR) -> None:
        self.templates_dir = Path(templates_dir)
        self.index_path = self.templates_dir / "index.json"
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._cache: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            self._entries = []
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._entries = [e for e in raw if isinstance(e, dict) and e.get("id")]
            else:
                self._entries = []
        except Exception:
            self._entries = []

    def _save_index(self) -> None:
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _find_entry(self, template_id_or_name: str) -> dict[str, Any] | None:
        key = normalize_whitespace(template_id_or_name).lower()
        for e in self._entries:
            if str(e.get("id", "")).lower() == key:
                return e
        for e in self._entries:
            if normalize_whitespace(str(e.get("name", ""))).lower() == key:
                return e
        return None

    def _get_cached_template(self, tid: str) -> dict[str, Any] | None:
        with self._lock:
            cached = self._cache.get(tid)
            if cached is not None:
                return cached

        png_path = self.templates_dir / f"{tid}.png"
        if not png_path.exists():
            return None
        try:
            with Image.open(png_path) as im:
                rgb_im = im.convert("RGB")
                rgb = np.asarray(rgb_im)
                preview_b64 = _image_to_data_url(rgb_im)
        except Exception:
            return None

        bgr = rgb[:, :, ::-1]
        r_f = rgb.astype(np.float32)
        gray = np.round(0.299 * r_f[:, :, 0] + 0.587 * r_f[:, :, 1] + 0.114 * r_f[:, :, 2]).astype(np.uint8)
        bundle = {"preview_b64": preview_b64, "rgb": rgb, "bgr": bgr, "gray": gray}
        with self._lock:
            self._cache[tid] = bundle
        return bundle

    def list_templates(self) -> list[dict[str, Any]]:
        with self._lock:
            snapshot = [dict(e) for e in self._entries]
        out: list[dict[str, Any]] = []
        for item in snapshot:
            cached = self._get_cached_template(str(item["id"]))
            item["preview_b64"] = cached["preview_b64"] if cached else ""
            out.append(item)
        return out

    def save_template(
        self,
        name: str,
        image: Image.Image,
        threshold: float = 0.78,
    ) -> dict[str, Any]:
        clean_name = normalize_whitespace(name) or f"Nút mẫu {len(self._entries) + 1}"
        tid = f"tpl_{uuid.uuid4().hex[:8]}"
        rgb_im = image.convert("RGB")
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        png_path = self.templates_dir / f"{tid}.png"
        rgb_im.save(png_path, format="PNG")
        rgb_arr = np.asarray(rgb_im)
        r_f = rgb_arr.astype(np.float32)
        gray_arr = np.round(0.299 * r_f[:, :, 0] + 0.587 * r_f[:, :, 1] + 0.114 * r_f[:, :, 2]).astype(np.uint8)
        b64 = _image_to_data_url(rgb_im)

        entry = {
            "id": tid,
            "name": clean_name,
            "width": int(rgb_im.width),
            "height": int(rgb_im.height),
            "threshold": max(0.45, min(0.98, float(threshold))),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self._lock:
            self._entries.append(entry)
            self._cache[tid] = {"preview_b64": b64, "rgb": rgb_arr, "bgr": rgb_arr[:, :, ::-1], "gray": gray_arr}
            self._save_index()
        res = dict(entry)
        res["preview_b64"] = b64
        return res

    def save_template_from_bytes(
        self,
        name: str,
        raw_bytes: bytes,
        threshold: float = 0.78,
    ) -> dict[str, Any]:
        """Decode an uploaded image file (PNG/JPG/WEBP/BMP) and store it as a template."""
        if not raw_bytes:
            raise ValueError("Dữ liệu ảnh trống.")
        with Image.open(io.BytesIO(raw_bytes)) as im:
            if im.width < 6 or im.height < 6:
                raise ValueError(f"Ảnh nút quá nhỏ ({im.width}×{im.height}px, tối thiểu 6×6px).")
            if im.width > 4096 or im.height > 4096:
                raise ValueError(f"Ảnh nút quá lớn ({im.width}×{im.height}px, tối đa 4096×4096px).")
            rgb_im = im.convert("RGB")
        return self.save_template(name=name, image=rgb_im, threshold=threshold)

    def capture_from_region(
        self,
        name: str,
        region: Region,
        threshold: float = 0.78,
    ) -> dict[str, Any]:
        img = capture_region(region)
        return self.save_template(name=name, image=img, threshold=threshold)

    def update_template(
        self,
        template_id: str,
        name: str | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            entry = self._find_entry(template_id)
            if entry is None:
                return None
            if name is not None and normalize_whitespace(name):
                entry["name"] = normalize_whitespace(name)
            if threshold is not None:
                entry["threshold"] = max(0.45, min(0.98, float(threshold)))
            self._save_index()
            res = dict(entry)
        cached = self._get_cached_template(str(res["id"]))
        res["preview_b64"] = cached["preview_b64"] if cached else ""
        return res

    def delete_template(self, template_id: str) -> bool:
        with self._lock:
            entry = self._find_entry(template_id)
            if entry is None:
                return False
            tid = str(entry["id"])
            self._entries = [e for e in self._entries if e.get("id") != tid]
            self._cache.pop(tid, None)
            self._save_index()
        png_path = self.templates_dir / f"{tid}.png"
        try:
            if png_path.exists():
                png_path.unlink()
        except Exception:
            pass
        return True

    def match_template(
        self,
        template_id_or_name: str,
        screen_image: Image.Image,
        region: Region,
        threshold: float | None = None,
        scales: tuple[float, ...] = (0.80, 0.90, 1.0, 1.10, 1.22),
    ) -> dict[str, Any] | None:
        """Match a saved template against screen_image using joint BGR color + structure score."""
        if screen_image is None or not template_id_or_name:
            return None

        with self._lock:
            entry = self._find_entry(template_id_or_name)
            if entry is None:
                return None
            tid = str(entry["id"])
            tname = str(entry.get("name", tid))
            eff_thresh = float(threshold if threshold is not None else entry.get("threshold", 0.78))

        cached = self._get_cached_template(tid)
        if cached is None:
            return None

        import cv2

        tpl_rgb = cached["rgb"]
        scr_rgb = np.asarray(screen_image.convert("RGB"))
        sh, sw = scr_rgb.shape[:2]
        th0, tw0 = tpl_rgb.shape[:2]
        if sh < 12 or sw < 12 or th0 < 6 or tw0 < 6:
            return None

        scr_bgr = scr_rgb[:, :, ::-1]
        scr_gray = cv2.cvtColor(scr_rgb, cv2.COLOR_RGB2GRAY)

        best_score = -1.0
        best_rect: tuple[int, int, int, int] | None = None

        for sc in scales:
            nw = max(6, int(round(tw0 * sc)))
            nh = max(6, int(round(th0 * sc)))
            if nw >= sw or nh >= sh:
                continue
            if abs(sc - 1.0) < 1e-4:
                t_rgb_s = tpl_rgb
            else:
                interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
                t_rgb_s = cv2.resize(tpl_rgb, (nw, nh), interpolation=interp)

            t_bgr_s = t_rgb_s[:, :, ::-1]
            t_gray_s = cv2.cvtColor(t_rgb_s, cv2.COLOR_RGB2GRAY)

            # Channel-wise color correlation guards active red buttons against disabled gray ones.
            res_b = cv2.matchTemplate(scr_bgr[:, :, 0], t_bgr_s[:, :, 0], cv2.TM_CCOEFF_NORMED)
            res_g = cv2.matchTemplate(scr_bgr[:, :, 1], t_bgr_s[:, :, 1], cv2.TM_CCOEFF_NORMED)
            res_r = cv2.matchTemplate(scr_bgr[:, :, 2], t_bgr_s[:, :, 2], cv2.TM_CCOEFF_NORMED)
            color_map = (res_b + res_g + res_r) / 3.0
            gray_map = cv2.matchTemplate(scr_gray, t_gray_s, cv2.TM_CCOEFF_NORMED)
            combined = 0.65 * color_map + 0.35 * gray_map

            # Inspect top local peaks to verify mean RGB color fidelity (reject flat tint drift)
            flat_idx = int(np.argmax(combined))
            py, px = divmod(flat_idx, combined.shape[1])
            cand_score = float(combined[py, px])
            if cand_score < eff_thresh:
                continue

            patch_rgb = scr_rgb[py : py + nh, px : px + nw]
            if patch_rgb.shape[:2] != t_rgb_s.shape[:2]:
                continue
            mean_diff = float(np.mean(np.abs(patch_rgb.astype(np.float32) - t_rgb_s.astype(np.float32))))
            if mean_diff > 48.0:
                continue
            # Also penalize large saturation mismatch (e.g., vibrant red template vs dull gray disabled button)
            tpl_chroma = float(np.mean(t_rgb_s.max(axis=2) - t_rgb_s.min(axis=2)))
            patch_chroma = float(np.mean(patch_rgb.max(axis=2) - patch_rgb.min(axis=2)))
            if tpl_chroma >= 35.0 and patch_chroma < tpl_chroma * 0.45:
                continue

            if cand_score > best_score:
                best_score = cand_score
                best_rect = (int(px), int(py), int(nw), int(nh))

        if best_rect is None or best_score < eff_thresh:
            return None

        rx, ry, rw, rh = best_rect
        cx = int(region.left + rx + rw // 2)
        cy = int(region.top + ry + rh // 2)
        if not region.contains_point(cx, cy):
            return None

        bbox = [
            [float(region.left + rx), float(region.top + ry)],
            [float(region.left + rx + rw), float(region.top + ry)],
            [float(region.left + rx + rw), float(region.top + ry + rh)],
            [float(region.left + rx), float(region.top + ry + rh)],
        ]
        return {
            "template_id": tid,
            "name": tname,
            "score": round(best_score, 3),
            "center_x": cx,
            "center_y": cy,
            "bbox": bbox,
        }
