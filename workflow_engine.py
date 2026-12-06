"""Lego-style Modular Visual Workflow Engine for customizable AI Quiz & OS Automation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable
import uuid

import pyautogui

from ai_solver import clean_search_query
from deepseek_bridge import call_deepseek_api, format_question_for_deepseek, parse_deepseek_reply
from lesson_navigator import detect_video_progress, find_video_play_point
from ocr_engine import (
    Region,
    detect_answer_feedback,
    find_continue_button,
    find_feedback_anchor,
    find_red_button,
    has_active_quiz_ui,
    normalize_whitespace,
    strip_vietnamese_accents,
    text_similarity,
)
from security_utils import sanitize_hotkeys

_APP_ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DEFAULT_WORKFLOWS_PATH = _APP_ROOT / "workflows" / "workflows.json"

BLOCK_CATALOG: list[dict[str, Any]] = [
    {
        "type": "if_template",
        "title": "Nếu Thấy Ảnh Nút",
        "category": "auto",
        "icon": "🔍",
        "color": "#ec4899",
        "desc": "Tìm ảnh nút đã gửi/chụp: Có thì click & đi nhánh Đúng ●, không thấy rẽ nhánh Sai ●.",
        "default_params": {
            "template_id": "",
            "timeout_sec": 2.5,
            "auto_click": True,
            "click_type": "left",
        },
    },
    {
        "type": "click_template",
        "title": "Nhấn Nút Theo Ảnh",
        "category": "auto",
        "icon": "🖼",
        "color": "#e11d48",
        "desc": "Tìm đúng ảnh nút đã tải lên/chụp trên màn hình rồi nhấn (Trái/Đúp/Phải + lệch tọa độ).",
        "default_params": {
            "template_id": "",
            "timeout_sec": 3.0,
            "optional": True,
            "click_type": "left",
            "offset_x": 0,
            "offset_y": 0,
        },
    },
    {
        "type": "click_point",
        "title": "Click Tọa Độ / Lặp",
        "category": "auto",
        "icon": "📍",
        "color": "#f43f5e",
        "desc": "Click cố định theo % vị trí vùng quét, hỗ trợ click lặp nhiều lần như Auto-Clicker.",
        "default_params": {
            "x_pct": 50,
            "y_pct": 50,
            "click_type": "left",
            "repeat": 1,
            "interval_sec": 0.2,
        },
    },
    {
        "type": "drag_template",
        "title": "Kéo Thả (Ảnh / Offset)",
        "category": "auto",
        "icon": "🧲",
        "color": "#8b5cf6",
        "desc": "Kéo từ ảnh nguồn sang ảnh đích hoặc kéo lệch (offset_x, offset_y) pixel.",
        "default_params": {
            "from_template_id": "",
            "to_template_id": "",
            "offset_x": 0,
            "offset_y": 0,
            "duration_sec": 0.35,
        },
    },
    {
        "type": "type_text",
        "title": "Nhập / Dán Chữ",
        "category": "auto",
        "icon": "⌨",
        "color": "#0284c7",
        "desc": "Tùy chọn click ô nhập theo ảnh mẫu rồi dán đoạn chữ cố định + nhấn Enter.",
        "default_params": {"template_id": "", "text": "", "press_enter": False},
    },
    {
        "type": "click_text_button",
        "title": "Nhấn Nút Theo Chữ",
        "category": "auto",
        "icon": "🔴",
        "color": "#dc2626",
        "desc": "Tìm và nhấn nút chứa chữ bất kỳ (vd: Xác nhận, Tiếp tục, Gửi, Play, Nhận...).",
        "default_params": {"text": "Tiếp tục", "red_only": False, "timeout_sec": 2.0, "optional": True},
    },
    {
        "type": "scroll",
        "title": "Cuộn Trang",
        "category": "auto",
        "icon": "🖱",
        "color": "#0d9488",
        "desc": "Cuộn xuống (nấc âm) hoặc lên (nấc dương) sau khi xử lý xong.",
        "default_params": {"notches": -5, "steps": 6},
    },
    {
        "type": "press_key",
        "title": "Nhấn Phím Tắt",
        "category": "auto",
        "icon": "⌨",
        "color": "#4f46e5",
        "desc": "Gửi phím tắt Windows/Trình duyệt (vd: Enter, Space, PageDown, Ctrl+V).",
        "default_params": {"keys": "enter"},
    },
    {
        "type": "wait_condition",
        "title": "Chờ Điều Kiện",
        "category": "control",
        "icon": "⏳",
        "color": "#d97706",
        "desc": "Đợi thấy ảnh nút, mất ảnh loading, thấy chữ hoặc báo Đúng (rẽ nhánh Đúng/Sai).",
        "default_params": {
            "condition": "template_visible",
            "value": "",
            "timeout_sec": 5.0,
            "on_fail": "continue",
        },
    },
    {
        "type": "delay",
        "title": "Nghỉ (Giây)",
        "category": "control",
        "icon": "⏱",
        "color": "#f59e0b",
        "desc": "Tạm dừng chính xác theo số giây tùy chỉnh.",
        "default_params": {"seconds": 1.0},
    },
    {
        "type": "branch_confidence",
        "title": "Rẽ Nhánh Tin Cậy",
        "category": "control",
        "icon": "🔀",
        "color": "#9333ea",
        "desc": "Đạt mức Cao đi cổng Cao ●, chưa đạt rẽ sang cổng Thấp ●.",
        "default_params": {"min_level": "Cao"},
    },
    {
        "type": "wait_video_end",
        "title": "Chờ Video Xong",
        "category": "control",
        "icon": "🎬",
        "color": "#db2777",
        "desc": "Tự Play video nếu đang dừng và chờ tới khi xong hoặc hiện câu hỏi.",
        "default_params": {"timeout_sec": 30.0, "auto_play": True},
    },
    {
        "type": "scan",
        "title": "Quét màn hình",
        "category": "ai",
        "icon": "👁",
        "color": "#00b8d9",
        "desc": "Đọc chữ theo Option 1 (PC/UIA nhanh) hoặc Option 2 (Ảnh OCR).",
        "default_params": {"engine": "inherit", "use_delta_gate": True},
    },
    {
        "type": "lookup_docs",
        "title": "Tra nhanh Tài liệu",
        "category": "ai",
        "icon": "📚",
        "color": "#16a34a",
        "desc": "Tra cứu siêu tốc (~5ms) trong kho PDF/DOCX/TXT không cần gọi AI.",
        "default_params": {"top_k": 4},
    },
    {
        "type": "lookup_web",
        "title": "Search Web & Tóm tắt",
        "category": "ai",
        "icon": "🌐",
        "color": "#0284c7",
        "desc": "Tìm kiếm Bing/DuckDuckGo/SearXNG + FlashRank lọc kết quả.",
        "default_params": {"max_results": 4, "synthesize": True},
    },
    {
        "type": "solve_ai",
        "title": "Giải bằng AI / DeepSeek",
        "category": "ai",
        "icon": "🧠",
        "color": "#7928ca",
        "desc": "Giải đa định dạng (Trắc nghiệm, Điền từ, Nối cặp, Tự luận) bằng Local AI / DeepSeek.",
        "default_params": {"provider": "local_router", "tier": "auto", "use_vision": True},
    },
    {
        "type": "answer_action",
        "title": "Xử lý Đáp án AI",
        "category": "ai",
        "icon": "🎯",
        "color": "#ff3366",
        "desc": "Tự click trắc nghiệm, dán từ điền, kéo nối cặp hoặc hiện Bảng chọn.",
        "default_params": {"mode": "auto_click"},
    },
    {
        "type": "lens_read",
        "title": "Đọc & Trả Đáp Án (Google Lens)",
        "category": "ai",
        "icon": "🔭",
        "color": "#06b6d4",
        "desc": "Đọc tự do mọi đề/ảnh trên màn hình rồi hiện đáp án ngay — không gò bó định dạng, không tự click.",
        "default_params": {"instruction": "", "provider": "inherit", "use_vision": True},
    },
    {
        "type": "paste_answer",
        "title": "Dán Đáp Án (Điền từ / Tự luận)",
        "category": "ai",
        "icon": "📋",
        "color": "#0ea5e9",
        "desc": "Copy đáp án AI, click ô nhập mẫu (nếu chọn) rồi nhấn Ctrl+V để điền.",
        "default_params": {"template_id": "", "press_enter": False},
    },
]


def _outputs_for_block_type(block_type: str) -> list[str]:
    if block_type in ("wait_condition", "wait_video_end", "if_template"):
        return ["true", "false"]
    if block_type == "branch_confidence":
        return ["high", "low"]
    return ["out"]


def _make_block(block_type: str, x: int = 0, y: int = 0, **overrides: Any) -> dict[str, Any]:
    meta = next((b for b in BLOCK_CATALOG if b["type"] == block_type), BLOCK_CATALOG[0])
    params = copy.deepcopy(meta["default_params"])
    params.update(overrides)
    outputs = _outputs_for_block_type(block_type)
    return {
        "id": f"blk_{uuid.uuid4().hex[:6]}",
        "type": block_type,
        "enabled": True,
        "x": int(x),
        "y": int(y),
        "outputs": outputs,
        "params": params,
    }


def _auto_wire_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign default grid positions and sequential edges for preset workflows."""
    edges: list[dict[str, Any]] = []
    for i, blk in enumerate(blocks):
        if "x" not in blk or not blk.get("x"):
            col = i % 3
            row = i // 3
            blk["x"] = 40 + col * 320
            blk["y"] = 40 + row * 220
        if "outputs" not in blk:
            blk["outputs"] = _outputs_for_block_type(str(blk.get("type") or ""))
        if i + 1 < len(blocks):
            btype = str(blk.get("type") or "")
            if btype in ("wait_condition", "wait_video_end", "if_template"):
                out_port = "true"
            elif btype == "branch_confidence":
                out_port = "high"
            else:
                out_port = "out"
            edges.append(
                {
                    "id": f"edg_{i}_{blk['id']}",
                    "from_node": blk["id"],
                    "from_port": out_port,
                    "to_node": blocks[i + 1]["id"],
                    "to_port": "in",
                }
            )
    return edges


DEFAULT_WORKFLOW_PRESETS: list[dict[str, Any]] = [
    {
        "id": "preset_mcq_standard",
        "name": "1. Trắc nghiệm Chuẩn (AI -> Click -> Gửi -> Continue)",
        "builtin": True,
        "loop_delay": 1.0,
        "blocks": [
            _make_block("scan", engine="inherit"),
            _make_block("solve_ai", provider="local_router", tier="auto", use_vision=True),
            _make_block("answer_action", mode="auto_click"),
            _make_block("delay", seconds=0.5),
            _make_block("click_text_button", text="Gửi", red_only=True, timeout_sec=2.0, optional=True),
            _make_block("wait_condition", condition="feedback_correct", timeout_sec=4.5, on_fail="continue"),
            _make_block("click_text_button", text="CONTINUE", red_only=True, timeout_sec=1.8, optional=True),
        ],
    },
    {
        "id": "preset_quick_doc_picker",
        "name": "2. Tra Nhanh Tài Liệu -> Hiện Bảng Chọn",
        "builtin": True,
        "loop_delay": 1.0,
        "blocks": [
            _make_block("scan", engine="inherit"),
            _make_block("lookup_docs", top_k=4),
            _make_block("answer_action", mode="show_picker"),
        ],
    },
    {
        "id": "preset_deepseek_picker",
        "name": "3. Đẩy DeepSeek Web -> Hiện Bảng Chọn",
        "builtin": True,
        "loop_delay": 1.2,
        "blocks": [
            _make_block("scan", engine="inherit"),
            _make_block("solve_ai", provider="deepseek_web", tier="reasoning", use_vision=False),
            _make_block("answer_action", mode="show_picker"),
        ],
    },
    {
        "id": "preset_multi_scroll_exam",
        "name": "4. Đề Thi Dài (AI -> Click -> Cuộn 1.5s)",
        "builtin": True,
        "loop_delay": 0.9,
        "blocks": [
            _make_block("scan", engine="inherit"),
            _make_block("solve_ai", provider="local_router", tier="fast_text", use_vision=True),
            _make_block("answer_action", mode="auto_click"),
            _make_block("delay", seconds=0.4),
            _make_block("scroll", notches=-6, steps=6),
            _make_block("delay", seconds=1.5),
        ],
    },
    {
        "id": "preset_custom_template_loop",
        "name": "5. Quy Trình Nút Chụp Mẫu (Tùy Biến)",
        "builtin": True,
        "loop_delay": 1.2,
        "blocks": [
            _make_block("scan", engine="inherit"),
            _make_block("solve_ai", provider="local_router", tier="auto", use_vision=True),
            _make_block("answer_action", mode="auto_click"),
            _make_block("delay", seconds=0.5),
            _make_block("click_template", template_id="", timeout_sec=3.0, optional=True),
            _make_block("delay", seconds=1.2),
            _make_block("scroll", notches=-5, steps=5),
        ],
    },
]

def _build_smart_branch_preset() -> dict[str, Any]:
    b_scan = _make_block("scan", x=40, y=130, engine="inherit")
    b_local = _make_block("solve_ai", x=360, y=130, provider="local_router", tier="auto", use_vision=True)
    b_branch = _make_block("branch_confidence", x=680, y=130, min_level="Cao")
    b_click = _make_block("answer_action", x=1000, y=40, mode="auto_click")
    b_ds = _make_block("solve_ai", x=680, y=350, provider="deepseek_web", tier="reasoning", use_vision=False)
    b_pick = _make_block("answer_action", x=1000, y=350, mode="show_picker")
    return {
        "id": "preset_smart_branch",
        "name": "6. Rẽ Nhánh Thông Minh (Cao -> Tự Click | Thấp -> DeepSeek)",
        "builtin": True,
        "loop_delay": 1.0,
        "blocks": [b_scan, b_local, b_branch, b_click, b_ds, b_pick],
        "edges": [
            {"id": "sb_1", "from_node": b_scan["id"], "from_port": "out", "to_node": b_local["id"], "to_port": "in"},
            {"id": "sb_2", "from_node": b_local["id"], "from_port": "out", "to_node": b_branch["id"], "to_port": "in"},
            {"id": "sb_hi", "from_node": b_branch["id"], "from_port": "high", "to_node": b_click["id"], "to_port": "in"},
            {"id": "sb_lo", "from_node": b_branch["id"], "from_port": "low", "to_node": b_ds["id"], "to_port": "in"},
            {"id": "sb_3", "from_node": b_ds["id"], "from_port": "out", "to_node": b_pick["id"], "to_port": "in"},
        ],
    }


def _build_autoclick_image_preset() -> dict[str, Any]:
    b_find = _make_block("if_template", x=40, y=130, template_id="", timeout_sec=2.5, auto_click=True, click_type="left")
    b_wait_hit = _make_block("delay", x=370, y=40, seconds=0.6)
    b_next = _make_block("click_template", x=690, y=40, template_id="", timeout_sec=3.0, optional=True, click_type="left")
    b_wait_miss = _make_block("scroll", x=370, y=280, notches=-4, steps=5)
    b_rest = _make_block("delay", x=690, y=280, seconds=1.0)
    return {
        "id": "preset_autoclick_image_flow",
        "name": "⚡ Auto-Click Theo Ảnh Nút (Tìm -> Click -> Rẽ Nhánh)",
        "builtin": True,
        "loop_delay": 0.8,
        "blocks": [b_find, b_wait_hit, b_next, b_wait_miss, b_rest],
        "edges": [
            {"id": "ac_t", "from_node": b_find["id"], "from_port": "true", "to_node": b_wait_hit["id"], "to_port": "in"},
            {"id": "ac_t2", "from_node": b_wait_hit["id"], "from_port": "out", "to_node": b_next["id"], "to_port": "in"},
            {"id": "ac_f", "from_node": b_find["id"], "from_port": "false", "to_node": b_wait_miss["id"], "to_port": "in"},
            {"id": "ac_f2", "from_node": b_wait_miss["id"], "from_port": "out", "to_node": b_rest["id"], "to_port": "in"},
        ],
    }


DEFAULT_WORKFLOW_PRESETS.append(_build_smart_branch_preset())
DEFAULT_WORKFLOW_PRESETS.append(_build_autoclick_image_preset())
DEFAULT_WORKFLOW_PRESETS.append(
    {
        "id": "preset_fill_blank_essay",
        "name": "✍ Điền Chỗ Trống / Tự Luận (AI -> Click Ô -> Dán -> Gửi)",
        "builtin": True,
        "loop_delay": 1.2,
        "blocks": [
            _make_block("scan", engine="inherit"),
            _make_block("solve_ai", provider="local_router", tier="auto", use_vision=True),
            _make_block("paste_answer", template_id="", press_enter=False),
            _make_block("delay", seconds=0.4),
            _make_block("click_text_button", text="Gửi", red_only=False, timeout_sec=2.0, optional=True),
        ],
    }
)
DEFAULT_WORKFLOW_PRESETS.append(
    {
        "id": "preset_google_lens_auto",
        "name": "🔭 Google Lens Tự Động (Chỉ đọc màn hình -> Trả đáp án)",
        "builtin": True,
        "loop_delay": 1.0,
        "blocks": [
            _make_block("lens_read", instruction="", provider="inherit", use_vision=True),
        ],
    }
)
DEFAULT_WORKFLOW_PRESETS.append(
    {
        "id": "preset_drag_drop_matching",
        "name": "🧲 Kéo Thả / Nối Cặp Theo Ảnh Mẫu",
        "builtin": True,
        "loop_delay": 1.0,
        "blocks": [
            _make_block("drag_template", from_template_id="", to_template_id="", offset_x=0, offset_y=0, duration_sec=0.35),
            _make_block("delay", seconds=0.5),
            _make_block("click_template", template_id="", timeout_sec=2.5, optional=True, click_type="left"),
        ],
    }
)

for _preset in DEFAULT_WORKFLOW_PRESETS:
    if "edges" not in _preset:
        _preset["edges"] = _auto_wire_blocks(_preset["blocks"])


class WorkflowStore:
    """Manages built-in + user-created Lego workflows persisted in JSON."""

    def __init__(self, store_path: Path | str = DEFAULT_WORKFLOWS_PATH) -> None:
        self.store_path = Path(store_path)
        self._lock = threading.Lock()
        self._workflows: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        presets = copy.deepcopy(DEFAULT_WORKFLOW_PRESETS)
        if not self.store_path.exists():
            self._workflows = presets
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                loaded = [w for w in raw if isinstance(w, dict) and w.get("id")]
                existing_ids = {str(w.get("id")) for w in loaded}
                for p in presets:
                    if str(p.get("id")) not in existing_ids:
                        loaded.append(p)
                self._workflows = loaded
            else:
                self._workflows = presets
        except Exception:
            self._workflows = presets

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps(self._workflows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_workflows(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._workflows)

    def get_workflow(self, wf_id: str) -> dict[str, Any] | None:
        with self._lock:
            for wf in self._workflows:
                if wf.get("id") == wf_id:
                    return copy.deepcopy(wf)
            return None

    def save_workflow(self, wf_data: dict[str, Any]) -> dict[str, Any]:
        clean = copy.deepcopy(wf_data)
        wf_id = str(clean.get("id") or f"wf_{uuid.uuid4().hex[:8]}")
        clean["id"] = wf_id
        clean["name"] = normalize_whitespace(str(clean.get("name") or "Quy trình mới"))
        clean["loop_delay"] = max(0.3, min(30.0, float(clean.get("loop_delay", 1.0))))
        blocks = clean.get("blocks") or []
        norm_blocks: list[dict[str, Any]] = []
        for idx, blk in enumerate(blocks):
            if not isinstance(blk, dict):
                continue
            btype = str(blk.get("type") or "delay")
            meta = next((m for m in BLOCK_CATALOG if m["type"] == btype), BLOCK_CATALOG[0])
            params = copy.deepcopy(meta["default_params"])
            if isinstance(blk.get("params"), dict):
                params.update(blk["params"])
            norm_blocks.append(
                {
                    "id": str(blk.get("id") or f"blk_{idx}_{uuid.uuid4().hex[:4]}"),
                    "type": btype,
                    "enabled": bool(blk.get("enabled", True)),
                    "x": int(blk.get("x", 40 + (idx % 3) * 320)),
                    "y": int(blk.get("y", 40 + (idx // 3) * 220)),
                    "outputs": list(blk.get("outputs") or _outputs_for_block_type(btype)),
                    "params": params,
                }
            )
        clean["blocks"] = norm_blocks

        block_ids = {b["id"] for b in norm_blocks}
        raw_edges = clean.get("edges")
        if isinstance(raw_edges, list):
            clean["edges"] = [
                {
                    "id": str(e.get("id") or f"edg_{uuid.uuid4().hex[:6]}"),
                    "from_node": str(e.get("from_node")),
                    "from_port": str(e.get("from_port") or "out"),
                    "to_node": str(e.get("to_node")),
                    "to_port": str(e.get("to_port") or "in"),
                }
                for e in raw_edges
                if isinstance(e, dict) and e.get("from_node") in block_ids and e.get("to_node") in block_ids
            ]
        else:
            clean["edges"] = _auto_wire_blocks(norm_blocks)

        with self._lock:
            replaced = False
            for i, existing in enumerate(self._workflows):
                if existing.get("id") == wf_id:
                    self._workflows[i] = clean
                    replaced = True
                    break
            if not replaced:
                self._workflows.append(clean)
            self._save()
        return copy.deepcopy(clean)

    def delete_workflow(self, wf_id: str) -> bool:
        with self._lock:
            before = len(self._workflows)
            self._workflows = [w for w in self._workflows if w.get("id") != wf_id]
            if not self._workflows:
                self._workflows = copy.deepcopy(DEFAULT_WORKFLOW_PRESETS)
            deleted = len(self._workflows) < before
            self._save()
            return deleted


class WorkflowRunner:
    """Executes a user-assembled Lego block pipeline cleanly step-by-step."""

    @staticmethod
    def _wait_interruptible(seconds: float, stop_event: threading.Event | None) -> bool:
        sec = max(0.0, float(seconds))
        if sec <= 0:
            return not (stop_event is not None and stop_event.is_set())
        if stop_event is not None:
            stop_event.wait(sec)
            return not stop_event.is_set()
        time.sleep(sec)
        return True

    def run_once(
        self,
        workflow: dict[str, Any],
        ctx: dict[str, Any],
        services: dict[str, Any],
        on_event: Callable[[dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run all enabled Lego blocks sequentially and return final execution summary."""
        region: Region = ctx["region"]
        scan_fn: Callable[[Region, str], tuple[Any, list[dict[str, Any]], str, str]] = services["scan_fn"]
        click_fn: Callable[..., tuple[int, int]] = services["click_fn"]
        drag_fn: Callable[..., Any] | None = services.get("drag_fn")
        lens_solve_fn: Callable[..., dict[str, Any]] | None = services.get("lens_solve_fn")
        ai_solver = services["ai_solver"]
        local_kb = services.get("local_kb")
        mouse_controller = services["mouse_controller"]
        ocr_engine = services["ocr_engine"]
        template_lib = services.get("template_lib")
        deepseek_bridge = services.get("deepseek_bridge")
        picker_fn: Callable[[list[dict[str, Any]], dict[str, Any], str], dict[str, Any]] | None = services.get("picker_fn")
        copy_fn: Callable[[str], None] | None = services.get("copy_fn")
        settings: dict[str, Any] = services.get("settings") or {}

        def _emit(
            block_id: str,
            btype: str,
            status: str,
            detail: str,
            ms: int = 0,
            edge_id: str | None = None,
        ) -> None:
            if on_event is not None:
                ev: dict[str, Any] = {
                    "workflow_id": workflow.get("id"),
                    "block_id": block_id,
                    "type": btype,
                    "status": status,
                    "detail": detail,
                    "elapsed_ms": ms,
                }
                if edge_id:
                    ev["edge_id"] = edge_id
                on_event(ev)

        blocks = workflow.get("blocks") or []
        edges = workflow.get("edges") or []
        summary: dict[str, Any] = {
            "ok": True,
            "aborted": False,
            "steps_run": 0,
            "last_detail": "",
            "ctx": ctx,
        }

        def _run_block(blk: dict[str, Any]) -> tuple[bool, bool]:
            """Return (executed_ok, should_break)."""
            nonlocal summary
            bid = str(blk.get("id") or "")
            btype = str(blk.get("type") or "")
            params = blk.get("params") or {}
            if not blk.get("enabled", True):
                _emit(bid, btype, "skipped", "Thẻ đang tắt")
                return True, False

            t0 = time.perf_counter()
            _emit(bid, btype, "running", "Đang chạy...")
            try:
                detail, should_abort = self._execute_block(
                    btype=btype,
                    params=params,
                    ctx=ctx,
                    region=region,
                    scan_fn=scan_fn,
                    click_fn=click_fn,
                    drag_fn=drag_fn,
                    lens_solve_fn=lens_solve_fn,
                    ai_solver=ai_solver,
                    local_kb=local_kb,
                    mouse_controller=mouse_controller,
                    ocr_engine=ocr_engine,
                    template_lib=template_lib,
                    deepseek_bridge=deepseek_bridge,
                    picker_fn=picker_fn,
                    copy_fn=copy_fn,
                    settings=settings,
                    stop_event=stop_event,
                )
                ms = int(round((time.perf_counter() - t0) * 1000))
                summary["steps_run"] += 1
                summary["last_detail"] = detail
                if should_abort:
                    _emit(bid, btype, "error", detail, ms)
                    summary["aborted"] = True
                    summary["ok"] = False
                    return False, True
                _emit(bid, btype, "done", detail, ms)
                return True, False
            except Exception as exc:
                ms = int(round((time.perf_counter() - t0) * 1000))
                err_msg = f"Lỗi thẻ {btype}: {exc}"
                _emit(bid, btype, "error", err_msg, ms)
                summary["ok"] = False
                summary["last_detail"] = err_msg
                return False, True

        # Directed wire-graph execution when user connected edges on the 2D canvas
        block_map = {str(b.get("id") or ""): b for b in blocks if b.get("id")}
        valid_edges = [
            e
            for e in edges
            if str(e.get("from_node")) in block_map and str(e.get("to_node")) in block_map
        ]
        if valid_edges and blocks:
            incoming = {str(e.get("to_node")) for e in valid_edges}
            start_nodes = [b for b in blocks if str(b.get("id")) not in incoming]
            cur: dict[str, Any] | None = start_nodes[0] if start_nodes else blocks[0]
            max_hops = 40
            hops = 0
            while cur is not None and hops < max_hops:
                if stop_event is not None and stop_event.is_set():
                    summary["aborted"] = True
                    break
                hops += 1
                ctx.pop("_branch", None)
                ok_step, should_break = _run_block(cur)
                if should_break or not ok_step:
                    break
                cur_id = str(cur.get("id"))
                out_edges = [e for e in valid_edges if str(e.get("from_node")) == cur_id]
                if not out_edges:
                    break
                desired_branch = str(ctx.get("_branch") or "")
                chosen_edge = None
                if desired_branch:
                    chosen_edge = next(
                        (e for e in out_edges if str(e.get("from_port") or "out") == desired_branch),
                        None,
                    )
                    if chosen_edge is None and desired_branch in ("false", "low"):
                        # Explicit false/low branch with no wired target ends cleanly
                        break
                if chosen_edge is None:
                    chosen_edge = out_edges[0]
                if chosen_edge.get("id"):
                    _emit(cur_id, str(cur.get("type") or ""), "wire", "→", edge_id=str(chosen_edge["id"]))
                cur = block_map.get(str(chosen_edge.get("to_node")))
            return summary

        for blk in blocks:
            if stop_event is not None and stop_event.is_set():
                summary["aborted"] = True
                break
            _ok_s, should_break = _run_block(blk)
            if should_break:
                break

        return summary

    @staticmethod
    def _click_with_mode(
        click_fn: Callable[..., tuple[int, int]],
        x: int,
        y: int,
        bbox: Any = None,
        click_type: str = "left",
    ) -> tuple[int, int]:
        if click_type == "double":
            return click_fn(int(x), int(y), bbox=bbox, button="left", click_count=2)
        if click_type == "right":
            return click_fn(int(x), int(y), bbox=bbox, button="right", click_count=1)
        return click_fn(int(x), int(y), bbox=bbox)

    def _execute_block(
        self,
        *,
        btype: str,
        params: dict[str, Any],
        ctx: dict[str, Any],
        region: Region,
        scan_fn: Callable[[Region, str], tuple[Any, list[dict[str, Any]], str, str]],
        click_fn: Callable[..., tuple[int, int]],
        drag_fn: Callable[..., Any] | None,
        lens_solve_fn: Callable[..., dict[str, Any]] | None,
        ai_solver: Any,
        local_kb: Any,
        mouse_controller: Any,
        ocr_engine: Any,
        template_lib: Any,
        deepseek_bridge: Any,
        picker_fn: Any,
        copy_fn: Any,
        settings: dict[str, Any],
        stop_event: threading.Event | None,
    ) -> tuple[str, bool]:
        if btype == "scan":
            engine = str(params.get("engine") or "inherit")
            img, items, txt, used_src = scan_fn(region, engine)
            ctx["image"] = img
            ctx["ocr_items"] = items
            ctx["full_text"] = txt
            ctx["scan_source"] = used_src
            return f"Quét ({used_src}): {len(items)} dòng", False

        if btype == "lens_read":
            use_vis = bool(params.get("use_vision", True))
            img = ctx.get("image")
            items = ctx.get("ocr_items") or []
            if img is None and not items:
                img, items, txt, _ = scan_fn(region, "visual_ocr" if use_vis else "inherit")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
            instr = str(params.get("instruction") or "")
            prov = str(params.get("provider") or "inherit")
            if lens_solve_fn is not None:
                res = lens_solve_fn(img, items, region, custom_instruction=instr, provider_override=prov)
            else:
                res = ai_solver.solve_lens_screen(
                    ocr_items=items,
                    image=img,
                    custom_instruction=instr,
                    use_vision=use_vis,
                    use_rag=bool(settings.get("use_rag", True)),
                    local_kb=local_kb,
                    use_local_rag=bool(settings.get("use_local_rag", True)),
                    prefer_local_kb=bool(settings.get("prefer_local_kb", True)),
                    searxng_url=str(settings.get("searxng_url", "")),
                    redact_pii_enabled=bool(settings.get("privacy_redact_pii", True)),
                    use_cache=bool(settings.get("answer_cache_enabled", True)),
                )
            ctx["result"] = res
            ans_preview = f"{res.get('answer_letter') + '. ' if res.get('answer_letter') else ''}{str(res.get('answer_text') or '')[:36]}"
            return f"Lens -> {ans_preview}", False

        if btype == "lookup_docs":
            items = ctx.get("ocr_items") or []
            if not items:
                img, items, txt, used_src = scan_fn(region, "inherit")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
            top_k = int(params.get("top_k", 4))
            res = ai_solver.quick_lookup_docs(items, local_kb=local_kb, top_k=top_k)
            ctx["doc_hits"] = res.get("excerpts") or []
            ctx["lookup_result"] = res
            if res.get("result"):
                ctx["result"] = res["result"]
            return f"Tài liệu: {len(ctx['doc_hits'])} đoạn khớp ({res.get('elapsed_ms', 0)}ms)", False

        if btype == "lookup_web":
            items = ctx.get("ocr_items") or []
            if not items:
                img, items, txt, _ = scan_fn(region, "inherit")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
            max_r = int(params.get("max_results", 4))
            synth = bool(params.get("synthesize", True))
            res = ai_solver.quick_lookup_search(
                items,
                searxng_url=str(settings.get("searxng_url", "")),
                max_results=max_r,
                synthesize=synth,
            )
            ctx["web_hits"] = res.get("excerpts") or []
            ctx["lookup_result"] = res
            if res.get("result"):
                ctx["result"] = res["result"]
            return f"Web Search: {len(ctx['web_hits'])} kết quả ({res.get('elapsed_ms', 0)}ms)", False

        if btype == "solve_ai":
            items = ctx.get("ocr_items") or []
            img = ctx.get("image")
            if not items:
                img, items, txt, _ = scan_fn(region, "inherit")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
            provider = str(params.get("provider") or "local_router")
            tier = str(params.get("tier") or "auto")
            use_vis = bool(params.get("use_vision", True))

            extra_ctx_lines: list[str] = []
            for ex in ctx.get("doc_hits") or []:
                extra_ctx_lines.append(f"- {ex.get('title', 'Doc')}: {ex.get('snippet', '')}")
            for ex in ctx.get("web_hits") or []:
                extra_ctx_lines.append(f"- {ex.get('title', 'Web')}: {ex.get('snippet', '')}")
            extra_ctx = "\n".join(extra_ctx_lines[:5])

            redact = bool(settings.get("privacy_redact_pii", True))
            if provider == "deepseek_web":
                if deepseek_bridge is None:
                    raise RuntimeError("DeepSeek Web Bridge chưa sẵn sàng.")
                prompt = format_question_for_deepseek(items, extra_context=extra_ctx, region=region, redact_pii_enabled=redact)
                ok_ds, raw_ds = deepseek_bridge.send_and_wait_reply(prompt, timeout_sec=45.0, stop_event=stop_event)
                if not ok_ds:
                    raise RuntimeError(raw_ds)
                res = parse_deepseek_reply(raw_ds, items, region=region)
                ctx["result"] = res
                return f"DeepSeek Web -> {res.get('answer_letter') or res.get('answer_text', '')[:32]}", False

            if provider == "deepseek_api":
                prompt = format_question_for_deepseek(items, extra_context=extra_ctx, region=region, redact_pii_enabled=redact)
                raw_api = call_deepseek_api(
                    prompt,
                    api_key=str(settings.get("deepseek_api_key", "")),
                    base_url=str(settings.get("deepseek_api_url", "https://api.deepseek.com")),
                    model=str(settings.get("deepseek_api_model", "deepseek-chat")),
                )
                res = parse_deepseek_reply(raw_api, items, region=region)
                ctx["result"] = res
                return f"DeepSeek API -> {res.get('answer_letter') or res.get('answer_text', '')[:32]}", False

            if provider == "custom_openai":
                res = ai_solver.solve_with_openai_compatible(
                    ocr_items=items,
                    image=img,
                    base_url=str(settings.get("custom_api_url", "")),
                    api_key=str(settings.get("custom_api_key", "")),
                    model=str(settings.get("custom_api_model", "")),
                    use_vision=bool(settings.get("custom_api_use_vision", False)),
                    extra_context=extra_ctx,
                    redact_pii_enabled=redact,
                    use_cache=bool(settings.get("answer_cache_enabled", True)),
                )
                ctx["result"] = res
                return f"Custom API ({res.get('_model_used', '')}) -> {res.get('answer_letter') or res.get('answer_text', '')[:32]}", False

            res = ai_solver.solve_quiz(
                ocr_items=items,
                image=img,
                use_vision=use_vis,
                use_rag=bool(settings.get("use_rag", True)) and not bool(ctx.get("web_hits")),
                local_kb=local_kb,
                use_local_rag=bool(settings.get("use_local_rag", True)),
                prefer_local_kb=bool(settings.get("prefer_local_kb", True)),
                searxng_url=str(settings.get("searxng_url", "")),
                tier=tier,
            )
            ctx["result"] = res
            return f"AI ({res.get('_model_used', ai_solver.model)}) -> {res.get('answer_letter') or res.get('answer_text', '')[:32]}", False

        if btype == "answer_action":
            res = ctx.get("result") or {}
            items = ctx.get("ocr_items") or []
            mode = str(params.get("mode") or "auto_click")
            if mode == "show_picker" and picker_fn is not None and items:
                payload = picker_fn(items, res, str(res.get("_rag_summary") or "AI"))
                ctx["picker_payload"] = payload
                return f"Đã hiện Bảng chọn ({len(payload.get('choices', []))} đáp án)", False
            if not res or not res.get("is_quiz", True):
                return "Không có câu hỏi để xử lý", False
            q_type = str(res.get("question_type") or "single_choice")
            if q_type == "matching" and res.get("action_pairs") and items:
                acted_pairs = 0
                for src_txt, dst_txt in res.get("action_pairs") or []:
                    src_item = next(
                        (it for it in items if text_similarity(str(src_txt), str(it.get("text", ""))) >= 0.55),
                        None,
                    )
                    dst_item = next(
                        (it for it in items if text_similarity(str(dst_txt), str(it.get("text", ""))) >= 0.55),
                        None,
                    )
                    if src_item and dst_item:
                        sx, sy = int(src_item["center_x"]), int(src_item["center_y"])
                        ex, ey = int(dst_item["center_x"]), int(dst_item["center_y"])
                        if drag_fn is not None:
                            drag_fn(sx, sy, ex, ey, duration=0.35)
                        else:
                            mouse_controller.drag_and_drop(sx, sy, ex, ey, duration=0.35)
                        acted_pairs += 1
                        self._wait_interruptible(0.18, stop_event)
                if acted_pairs:
                    return f"Đã kéo nối {acted_pairs} cặp", False
            if mode == "copy_only" or q_type == "essay":
                txt = str(res.get("answer_text") or "")
                if copy_fn and txt:
                    copy_fn(txt)
                return "Đã copy đáp án vào Clipboard", False
            if q_type == "fill_blank":
                txt = str(res.get("answer_text") or "").strip()
                if not txt:
                    return "Chưa có đáp án điền từ", False
                if copy_fn:
                    copy_fn(txt)
                targets = res.get("_target_items") or []
                if targets:
                    click_fn(int(targets[0]["center_x"]), int(targets[0]["center_y"]), bbox=targets[0].get("bbox"))
                    self._wait_interruptible(0.12, stop_event)
                    pyautogui.hotkey("ctrl", "v", _pause=False)
                    return f"Đã điền '{txt[:24]}' vào ô", False
                return f"Đã copy đáp án điền từ '{txt[:24]}'", False
            targets = res.get("_target_items") or []
            if not targets:
                return "Chưa khớp được dòng OCR để click", False
            clicked = []
            for t in targets:
                kx, ky = click_fn(int(t["center_x"]), int(t["center_y"]), bbox=t.get("bbox"))
                clicked.append(f"({kx},{ky})")
                self._wait_interruptible(0.14, stop_event)
            ctx["last_click"] = clicked[-1]
            return f"Đã click đáp án tại {', '.join(clicked)}", False

        if btype == "if_template":
            tpl_id = str(params.get("template_id") or "").strip()
            timeout_sec = float(params.get("timeout_sec", 2.5))
            auto_click = bool(params.get("auto_click", True))
            click_type = str(params.get("click_type") or "left")
            if not tpl_id or template_lib is None:
                ctx["_branch"] = "false"
                return "Chưa chọn ảnh nút mẫu -> nhánh Sai", False
            deadline = time.monotonic() + max(0.2, timeout_sec)
            hit = None
            while time.monotonic() <= deadline:
                if stop_event is not None and stop_event.is_set():
                    return "Đã dừng", True
                img, items, txt, _ = scan_fn(region, "visual_ocr")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
                hit = template_lib.match_template(tpl_id, img, region)
                if hit is not None:
                    break
                if not self._wait_interruptible(0.30, stop_event):
                    return "Đã dừng", True
            if hit is not None:
                ctx["_branch"] = "true"
                if auto_click:
                    kx, ky = self._click_with_mode(click_fn, hit["center_x"], hit["center_y"], bbox=hit["bbox"], click_type=click_type)
                    return f"Thấy & click '{hit['name']}' ({hit['score']:.0%}) tại ({kx}, {ky})", False
                return f"Thấy ảnh '{hit['name']}' ({hit['score']:.0%}) -> nhánh Đúng", False
            ctx["_branch"] = "false"
            return f"Không thấy mẫu '{tpl_id}' -> nhánh Sai", False

        if btype == "click_template":
            tpl_id = str(params.get("template_id") or "").strip()
            timeout_sec = float(params.get("timeout_sec", 3.0))
            optional = bool(params.get("optional", True))
            click_type = str(params.get("click_type") or "left")
            off_x = int(params.get("offset_x", 0) or 0)
            off_y = int(params.get("offset_y", 0) or 0)
            if not tpl_id or template_lib is None:
                return "Chưa chọn Ảnh nút mẫu — bỏ qua", False
            deadline = time.monotonic() + max(0.2, timeout_sec)
            hit = None
            while time.monotonic() <= deadline:
                if stop_event is not None and stop_event.is_set():
                    return "Đã dừng", True
                img, items, txt, _ = scan_fn(region, "visual_ocr")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
                hit = template_lib.match_template(tpl_id, img, region)
                if hit is not None:
                    break
                if not self._wait_interruptible(0.30, stop_event):
                    return "Đã dừng", True
            if hit is None:
                if optional:
                    return f"Không thấy mẫu '{tpl_id}' (tùy chọn -> đi tiếp)", False
                return f"Không tìm thấy mẫu '{tpl_id}'", True
            tx = int(hit["center_x"]) + off_x
            ty = int(hit["center_y"]) + off_y
            bbox = hit["bbox"] if (off_x == 0 and off_y == 0) else None
            kx, ky = self._click_with_mode(click_fn, tx, ty, bbox=bbox, click_type=click_type)
            return f"Đã nhấn ({click_type}) '{hit['name']}' ({hit['score']:.0%}) tại ({kx}, {ky})", False

        if btype == "click_point":
            x_pct = max(0.0, min(100.0, float(params.get("x_pct", 50))))
            y_pct = max(0.0, min(100.0, float(params.get("y_pct", 50))))
            click_type = str(params.get("click_type") or "left")
            repeat = max(1, min(50, int(params.get("repeat", 1))))
            interval_sec = max(0.05, float(params.get("interval_sec", 0.2)))
            tx = int(round(region.left + region.width * (x_pct / 100.0)))
            ty = int(round(region.top + region.height * (y_pct / 100.0)))
            kx, ky = tx, ty
            for i in range(repeat):
                if stop_event is not None and stop_event.is_set():
                    return "Đã dừng", True
                kx, ky = self._click_with_mode(click_fn, tx, ty, bbox=None, click_type=click_type)
                if i + 1 < repeat and not self._wait_interruptible(interval_sec, stop_event):
                    return "Đã dừng", True
            return f"Đã click {repeat}x ({click_type}) tại ({kx}, {ky}) [{x_pct:.0f}%, {y_pct:.0f}%]", False

        if btype == "drag_template":
            from_id = str(params.get("from_template_id") or "").strip()
            to_id = str(params.get("to_template_id") or "").strip()
            off_x = int(params.get("offset_x", 0) or 0)
            off_y = int(params.get("offset_y", 0) or 0)
            duration_sec = max(0.15, min(2.0, float(params.get("duration_sec", 0.35))))
            if not from_id or template_lib is None:
                return "Chưa chọn ảnh nguồn để kéo thả — bỏ qua", False
            img, items, txt, _ = scan_fn(region, "visual_ocr")
            ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
            hit_from = template_lib.match_template(from_id, img, region)
            if hit_from is None:
                return f"Không thấy ảnh nguồn '{from_id}'", False
            sx, sy = int(hit_from["center_x"]), int(hit_from["center_y"])
            if to_id:
                hit_to = template_lib.match_template(to_id, img, region)
                if hit_to is None:
                    return f"Không thấy ảnh đích '{to_id}'", False
                ex, ey = int(hit_to["center_x"]) + off_x, int(hit_to["center_y"]) + off_y
            else:
                if off_x == 0 and off_y == 0:
                    return "Chưa chọn ảnh đích hoặc offset_x/offset_y", False
                ex, ey = sx + off_x, sy + off_y
            if drag_fn is not None:
                drag_fn(sx, sy, ex, ey, duration=duration_sec)
            else:
                mouse_controller.drag_and_drop(sx, sy, ex, ey, duration=duration_sec)
            return f"Đã kéo thả ({sx},{sy}) → ({ex},{ey})", False

        if btype == "type_text":
            tpl_id = str(params.get("template_id") or "").strip()
            txt = str(params.get("text") or "")
            if not txt:
                return "Chưa nhập nội dung chữ — bỏ qua", False
            if tpl_id and template_lib is not None:
                img, items, full_t, _ = scan_fn(region, "visual_ocr")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, full_t
                hit = template_lib.match_template(tpl_id, img, region)
                if hit is not None:
                    click_fn(hit["center_x"], hit["center_y"], bbox=hit["bbox"])
                    self._wait_interruptible(0.15, stop_event)
            if copy_fn:
                copy_fn(txt)
            pyautogui.hotkey("ctrl", "v", _pause=False)
            if bool(params.get("press_enter", False)):
                self._wait_interruptible(0.1, stop_event)
                pyautogui.press("enter", _pause=False)
            return f"Đã nhập/dán '{txt[:28]}'", False

        if btype == "click_text_button":
            btn_text = normalize_whitespace(str(params.get("text") or "Gửi"))
            red_only = bool(params.get("red_only", True))
            timeout_sec = float(params.get("timeout_sec", 2.0))
            optional = bool(params.get("optional", True))
            deadline = time.monotonic() + max(0.2, timeout_sec)
            hit_item = None
            method = ""
            while time.monotonic() <= deadline:
                if stop_event is not None and stop_event.is_set():
                    return "Đã dừng", True
                img, items, txt, _ = scan_fn(region, "inherit")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
                low = strip_vietnamese_accents(btn_text).lower()
                if "gui" in low or "submit" in low:
                    hit_item, method = find_red_button(img, region, items, target="submit", ocr_engine=ocr_engine)
                elif "continue" in low or "tiep" in low:
                    fb_anchor = find_feedback_anchor(items)
                    hit_item, method = find_continue_button(
                        img, region, items, ocr_engine=ocr_engine if red_only else ocr_engine, feedback_anchor=fb_anchor
                    )
                if hit_item is None and not red_only:
                    for it in items:
                        it_low = strip_vietnamese_accents(it.get("text", "")).lower()
                        if low in it_low or text_similarity(low, it_low) >= 0.78:
                            hit_item = it
                            method = "OCR chữ nút"
                            break
                if hit_item is not None:
                    break
                if not self._wait_interruptible(0.35, stop_event):
                    return "Đã dừng", True
            if hit_item is None:
                if optional:
                    return f"Không thấy nút '{btn_text}' (bỏ qua)", False
                return f"Không thấy nút '{btn_text}'", True
            kx, ky = click_fn(int(hit_item["center_x"]), int(hit_item["center_y"]), bbox=hit_item.get("bbox"))
            return f"Đã nhấn '{btn_text}' tại ({kx}, {ky}) [{method}]", False

        if btype == "wait_condition":
            cond = str(params.get("condition") or "feedback_correct")
            val = str(params.get("value") or "")
            timeout_sec = float(params.get("timeout_sec", 5.0))
            on_fail = str(params.get("on_fail") or "continue")
            deadline = time.monotonic() + max(0.3, timeout_sec)
            matched = False
            while time.monotonic() <= deadline:
                if stop_event is not None and stop_event.is_set():
                    return "Đã dừng", True
                img, items, txt, _ = scan_fn(region, "inherit")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
                if cond == "feedback_correct":
                    st, _ = detect_answer_feedback(items, txt, image=img, region=region, ocr_engine=ocr_engine)
                    if st == "correct":
                        matched = True
                        break
                elif cond == "text_contains":
                    needle = strip_vietnamese_accents(val).lower()
                    hay = strip_vietnamese_accents(txt).lower()
                    if needle and needle in hay:
                        matched = True
                        break
                elif cond == "template_visible" and template_lib is not None and val:
                    if template_lib.match_template(val, img, region) is not None:
                        matched = True
                        break
                elif cond == "template_gone" and template_lib is not None and val:
                    if template_lib.match_template(val, img, region) is None:
                        matched = True
                        break
                if not self._wait_interruptible(0.45, stop_event):
                    return "Đã dừng", True
            if matched:
                ctx["_branch"] = "true"
                return f"Đạt điều kiện '{cond}'", False
            ctx["_branch"] = "false"
            if on_fail == "abort":
                return f"Hết giờ chờ điều kiện '{cond}'", True
            return f"Hết giờ '{cond}' (nhánh Sai)", False

        if btype == "scroll":
            notches = int(params.get("notches", -5))
            steps = max(1, int(params.get("steps", 6)))
            sx = int(region.left + region.width * 0.5)
            sy = int(region.top + region.height * 0.5)
            mouse_controller.scroll_down_at(sx, sy, amount=notches * 120, steps=steps)
            return f"Đã cuộn {notches} nấc ({steps} bước)", False

        if btype == "delay":
            sec = float(params.get("seconds", 1.0))
            ok = self._wait_interruptible(sec, stop_event)
            return f"Đã chờ {sec:.1f}s", not ok

        if btype == "press_key":
            raw_keys = normalize_whitespace(str(params.get("keys") or "enter")).lower()
            parts = sanitize_hotkeys(raw_keys)
            if len(parts) > 1:
                pyautogui.hotkey(*parts, _pause=False)
            elif parts:
                pyautogui.press(parts[0], _pause=False)
            return f"Đã nhấn phím '{'+'.join(parts)}'", False

        if btype == "branch_confidence":
            res = ctx.get("result") or {}
            conf = str(res.get("confidence") or "Thấp")
            min_lvl = str(params.get("min_level") or "Cao")
            ranks = {"Thấp": 1, "Trung bình": 2, "Cao": 3}
            req_rank = 3 if min_lvl == "Cao" else 2
            is_high = ranks.get(conf, 1) >= req_rank and bool(res.get("is_quiz", True))
            ctx["_branch"] = "high" if is_high else "low"
            return f"Tin cậy '{conf}' -> nhánh {'Cao' if is_high else 'Thấp'}", False

        if btype == "paste_answer":
            res = ctx.get("result") or {}
            txt = str(res.get("answer_text") or "").strip()
            if not txt:
                return "Chưa có đáp án text để dán", False
            if copy_fn:
                copy_fn(txt)
            tpl_id = str(params.get("template_id") or "").strip()
            if tpl_id and template_lib is not None:
                img, items, full_t, _ = scan_fn(region, "visual_ocr")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, full_t
                hit = template_lib.match_template(tpl_id, img, region)
                if hit is not None:
                    click_fn(hit["center_x"], hit["center_y"], bbox=hit["bbox"])
                    self._wait_interruptible(0.15, stop_event)
            pyautogui.hotkey("ctrl", "v", _pause=False)
            if bool(params.get("press_enter", False)):
                self._wait_interruptible(0.1, stop_event)
                pyautogui.press("enter", _pause=False)
            return f"Đã dán đáp án ({len(txt)} ký tự)", False

        if btype == "wait_video_end":
            timeout_sec = float(params.get("timeout_sec", 30.0))
            auto_play = bool(params.get("auto_play", True))
            deadline = time.monotonic() + max(1.0, timeout_sec)
            clicked_play = False
            while time.monotonic() <= deadline:
                if stop_event is not None and stop_event.is_set():
                    return "Đã dừng", True
                img, items, txt, _ = scan_fn(region, "visual_ocr")
                ctx["image"], ctx["ocr_items"], ctx["full_text"] = img, items, txt
                if has_active_quiz_ui(img, region, items, txt):
                    ctx["_branch"] = "true"
                    return "Video xong / Hiện câu hỏi", False
                prog = detect_video_progress(items, txt)
                if prog.get("ended"):
                    ctx["_branch"] = "true"
                    return "Video đã kết thúc", False
                if auto_play and not clicked_play:
                    pt = find_video_play_point(img, region, items)
                    if pt is not None:
                        click_fn(pt[0], pt[1])
                        clicked_play = True
                if not self._wait_interruptible(1.0, stop_event):
                    return "Đã dừng", True
            ctx["_branch"] = "false"
            return "Hết giờ chờ video (nhánh Sai)", False

        return f"Bỏ qua thẻ lạ '{btype}'", False
