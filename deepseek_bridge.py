"""Smart quiz extraction + DeepSeek Web (chat.deepseek.com) & API Bridge."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Callable

import requests

from ai_solver import _extract_json_object_text, _strip_code_fences, parse_json_response, resolve_target_ocr_items
from ocr_engine import (
    Region,
    _OPTION_LINE_RE,
    _filter_navigator_sidebar,
    is_dangerous_click_target,
    is_question_header,
    normalize_whitespace,
    split_ocr_into_question_blocks,
    strip_vietnamese_accents,
)
from security_utils import redact_pii, validate_http_url

DEEPSEEK_WEB_URL = "https://chat.deepseek.com/"
DEEPSEEK_API_DEFAULT_URL = "https://api.deepseek.com"

_UI_NOISE_PHRASES = (
    "danh dau trang nay",
    "bookmark this page",
    "trang truoc",
    "trang sau",
    "previous",
    "next",
    "toc do",
    "youtube",
    "continue",
    "nop bai",
    "tab moi",
    "new tab",
    "tai lai",
    "reload",
    "bookmarks",
    "cai dat",
    "settings",
    "lich su",
    "history",
    "tra loi dung",
    "ban da tra loi",
    "hien thi ket qua",
)
_TIMESTAMP_LIKE_RE = re.compile(r"^\d{1,2}:\d{2}(?:\s*/\s*\d{1,2}:\d{2})?$")


def _is_lms_or_browser_chrome(text: str) -> bool:
    clean = normalize_whitespace(text)
    if not clean:
        return True
    if _TIMESTAMP_LIKE_RE.match(clean):
        return True
    if len(clean) <= 2 and not _OPTION_LINE_RE.match(clean):
        return True
    ascii_low = strip_vietnamese_accents(clean).lower()
    if any(proto in ascii_low for proto in ("http://", "https://", "chrome://", "edge://", "www.")):
        return True
    if len(ascii_low.split()) <= 5 and any(p in ascii_low for p in _UI_NOISE_PHRASES):
        return True
    if is_dangerous_click_target(clean) and not _OPTION_LINE_RE.match(clean):
        return True
    return False


def extract_clean_quiz_payload(
    ocr_items: list[dict[str, Any]],
    region: Region | None = None,
) -> dict[str, Any]:
    """Filter out browser/LMS chrome & extract ONLY the focused question stem and answer options."""
    items = list(ocr_items or [])
    if region is not None and items:
        items = _filter_navigator_sidebar(items, region)

    cleaned_pool = [it for it in items if not _is_lms_or_browser_chrome(str(it.get("text", "")))]
    if not cleaned_pool:
        cleaned_pool = list(items)

    # 1. Try block parser first for structured exams / quizzes with 'Câu X:' headers
    focused_items: list[dict[str, Any]] = []
    if region is not None and cleaned_pool:
        blocks = split_ocr_into_question_blocks(cleaned_pool, region, image=None, allow_single=True)
        usable = [b for b in blocks if not b.is_cut_off and (b.option_count >= 2 or len(b.items) >= 2)]
        if usable:
            focused_items = list(usable[0].items)

    # 2. Fallback: find clustered options (_OPTION_LINE_RE) & take up to 5 stem lines directly above them
    if not focused_items and cleaned_pool:
        ordered = sorted(
            cleaned_pool,
            key=lambda it: (int(it.get("center_y", 0)), int(it.get("center_x", 0))),
        )
        opt_positions = [i for i, it in enumerate(ordered) if _OPTION_LINE_RE.match(str(it.get("text", "")))]
        if opt_positions:
            first_opt = opt_positions[0]
            # Stop options cluster at the next question header if multiple questions exist
            last_opt = opt_positions[0]
            for pos in opt_positions[1:]:
                between = ordered[last_opt + 1 : pos]
                if any(is_question_header(str(b.get("text", ""))) for b in between):
                    break
                last_opt = pos
            stem_start = max(0, first_opt - 5)
            # If there is a clear question header above first_opt, start right at that header
            for j in range(first_opt - 1, max(-1, first_opt - 8), -1):
                if is_question_header(str(ordered[j].get("text", ""))):
                    stem_start = j
                    break
            focused_items = ordered[stem_start : last_opt + 1]
        else:
            focused_items = ordered[:10]

    question_lines: list[str] = []
    option_items: list[dict[str, Any]] = []
    for it in focused_items:
        txt = normalize_whitespace(str(it.get("text", "")))
        if not txt:
            continue
        if _OPTION_LINE_RE.match(txt) or option_items:
            if not is_dangerous_click_target(txt) or _OPTION_LINE_RE.match(txt):
                option_items.append(it)
            continue
        question_lines.append(txt)

    return {
        "question": " ".join(question_lines).strip(),
        "question_lines": question_lines,
        "options": option_items,
        "clean_items": focused_items,
    }


def format_question_for_deepseek(
    ocr_items: list[dict[str, Any]],
    extra_context: str = "",
    region: Region | None = None,
    redact_pii_enabled: bool = True,
) -> str:
    """Build a crisp, zero-noise Vietnamese/English prompt containing ONLY the question & options."""
    extracted = extract_clean_quiz_payload(ocr_items, region=region)
    q_text = extracted["question"]
    opts = extracted["options"]
    clean_items = extracted["clean_items"]

    if q_text and opts:
        opt_lines = "\n".join(
            f"[{it.get('index', i)}] {normalize_whitespace(str(it.get('text', '')))}"
            for i, it in enumerate(opts)
        )
        body = f"CÂU HỎI:\n{q_text}\n\nCÁC PHƯƠNG ÁN:\n{opt_lines}"
    else:
        lines = "\n".join(
            f"[{it.get('index', i)}] {normalize_whitespace(str(it.get('text', '')))}"
            for i, it in enumerate(clean_items)
            if normalize_whitespace(str(it.get("text", "")))
        )
        body = f"NỘI DUNG CÂU HỎI:\n{lines}"

    if redact_pii_enabled:
        body = redact_pii(body)

    ctx_clean = extra_context.strip()
    if redact_pii_enabled and ctx_clean:
        ctx_clean = redact_pii(ctx_clean)
    ctx_block = f"\nTÀI LIỆU THAM KHẢO:\n{ctx_clean}\n" if ctx_clean else ""
    return (
        "Giải chính xác câu hỏi dưới đây. Chỉ chọn đáp án đúng từ danh sách phương án.\n"
        f"{ctx_block}\n{body}\n\n"
        "CHỈ trả về 1 khối JSON chuẩn (không dài dòng):\n"
        '{"question_type":"single_choice|multi_choice|true_false|essay",'
        '"answer_letter":"B","answer_letters":["B"],'
        '"answer_text":"Chép đúng nội dung phương án đúng",'
        '"matched_ocr_indices":[2],"confidence":"Cao","reason":"Giải thích 1 câu"}'
    )


def parse_deepseek_reply(
    raw_reply: str,
    ocr_items: list[dict[str, Any]],
    region: Region | None = None,
) -> dict[str, Any]:
    """Parse JSON or prose DeepSeek answer and resolve exact clickable OCR option(s)."""
    extracted = extract_clean_quiz_payload(ocr_items or [], region=region)
    match_pool = extracted["options"] or extracted["clean_items"] or list(ocr_items or [])

    raw_clean = (raw_reply or "").strip()
    if not raw_clean:
        return {
            "is_quiz": False,
            "question_type": "single_choice",
            "already_answered": False,
            "question": extracted["question"],
            "answer_letter": "",
            "answer_letters": [],
            "answer_text": "",
            "answer_texts": [],
            "matched_ocr_index": None,
            "matched_ocr_indices": [],
            "confidence": "Thấp",
            "reason": "DeepSeek không trả về nội dung.",
            "_target_items": [],
            "_target_item": None,
            "_match_method": "",
            "_raw_response": raw_clean,
            "_rag_summary": "DeepSeek",
        }

    cleaned = _strip_code_fences(raw_clean)
    candidate_json = _extract_json_object_text(cleaned)
    parsed_json = False
    try:
        obj = json.loads(candidate_json)
        if isinstance(obj, dict) and ("answer_letter" in obj or "answer_text" in obj or "answer_letters" in obj):
            parsed_json = True
    except Exception:
        parsed_json = False

    if parsed_json:
        res = parse_json_response(raw_clean)
        if not res.get("question") and extracted["question"]:
            res["question"] = extracted["question"]
    else:
        letters: list[str] = []
        ans_text = ""
        reason = ""
        ascii_txt = strip_vietnamese_accents(cleaned)
        m_explicit = re.search(
            r"(?:dap\s*an(?:\s*dung)?|lua\s*chon|tra\s*loi|ket\s*qua|chon|answer)\s*[:\-\*]?\s*\*?\*?\s*([A-D](?:\s*[,/&+vàva\s]+\s*[A-D])*)",
            ascii_txt,
            flags=re.IGNORECASE,
        )
        if m_explicit:
            raw_ltrs = m_explicit.group(1)
            letters = [tok.upper() for tok in re.findall(r"\b([A-D])\b", raw_ltrs)]
            for ln in cleaned.splitlines():
                ln_ascii = strip_vietnamese_accents(ln)
                if letters and re.search(rf"\b{letters[0]}\b", ln_ascii):
                    ans_text = re.sub(
                        r"^\s*(?:đáp\s*án(?:\s*đúng)?|chọn|answer)\s*[:\-\*]?\s*\*?\*?",
                        "",
                        ln.strip(),
                        flags=re.IGNORECASE,
                    ).strip("* ")
                    break
        else:
            m_lead = re.search(r"(?:^|\n)\s*\*?\*?\s*([A-D])[\.\)\:]\s+([^\n]+)", cleaned)
            if m_lead:
                letters = [m_lead.group(1).upper()]
                ans_text = m_lead.group(2).strip("* ")

        # Deduplicate letters preserving order
        seen_l: set[str] = set()
        letters = [l for l in letters if not (l in seen_l or seen_l.add(l))]

        if not ans_text:
            first_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            ans_text = first_lines[0][:240] if first_lines else cleaned[:240]
            if len(first_lines) > 1:
                reason = " ".join(first_lines[1:3])[:240]
        else:
            other_lines = [
                ln.strip()
                for ln in cleaned.splitlines()
                if ln.strip() and ans_text not in ln
            ]
            reason = " ".join(other_lines[:2])[:240]

        q_type = "multi_choice" if len(letters) > 1 else "single_choice"
        res = {
            "is_quiz": True,
            "question_type": q_type,
            "already_answered": False,
            "question": extracted["question"],
            "answer_letter": ", ".join(letters) if len(letters) > 1 else (letters[0] if letters else ""),
            "answer_letters": letters,
            "answer_text": ans_text,
            "answer_texts": [ans_text] if ans_text else [],
            "matched_ocr_index": None,
            "matched_ocr_indices": [],
            "confidence": "Cao" if letters else "Trung bình",
            "reason": reason or "Đáp án lấy từ DeepSeek.",
        }

    # Resolve target OCR items strictly against cleaned quiz options first (never LMS chrome!)
    target_items, match_method = resolve_target_ocr_items(match_pool, res)
    if not target_items and match_pool is not ocr_items:
        target_items, match_method = resolve_target_ocr_items(ocr_items or [], res)

    if target_items and not res.get("answer_text"):
        res["answer_text"] = normalize_whitespace(str(target_items[0].get("text", "")))

    res["_target_items"] = target_items
    res["_target_item"] = target_items[0] if target_items else None
    res["_match_method"] = match_method
    res["_raw_response"] = raw_clean
    res["_rag_summary"] = "DeepSeek"
    return res


def call_deepseek_api(
    prompt: str,
    api_key: str,
    base_url: str = DEEPSEEK_API_DEFAULT_URL,
    model: str = "deepseek-chat",
    timeout: int = 45,
) -> str:
    """Call DeepSeek OpenAI-compatible /chat/completions endpoint."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Chưa nhập DeepSeek API Key.")
    safe_base = validate_http_url(base_url or DEEPSEEK_API_DEFAULT_URL, allow_empty=False)
    url = f"{safe_base}/chat/completions"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": (model or "deepseek-chat").strip(),
        "messages": [
            {"role": "system", "content": "Bạn là trợ lý giải câu hỏi chính xác, súc tích."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 550,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code == 401:
        raise RuntimeError("DeepSeek API Key không hợp lệ hoặc đã hết hạn (HTTP 401).")
    if resp.status_code == 402:
        raise RuntimeError("Tài khoản DeepSeek API không đủ số dư (HTTP 402).")
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("DeepSeek API không trả về choices.")
    return str((choices[0].get("message") or {}).get("content", "")).strip()


class DeepSeekWebBridge:
    """Manages an optional secondary pywebview window logged into chat.deepseek.com."""

    def __init__(self) -> None:
        self._window: Any = None
        self._lock = threading.Lock()
        self._window_factory: Callable[[], Any] | None = None

    def set_window_factory(self, factory: Callable[[], Any]) -> None:
        self._window_factory = factory

    def attach_window(self, win: Any) -> None:
        with self._lock:
            self._window = win

    def is_open(self) -> bool:
        with self._lock:
            if self._window is None:
                return False
            try:
                _ = self._window.title
                return True
            except Exception:
                self._window = None
                return False

    def open_window(self) -> tuple[bool, str]:
        with self._lock:
            if self._window is not None:
                try:
                    self._window.show()
                    return True, "Đã mở/hiển thị cửa sổ DeepSeek Web."
                except Exception:
                    self._window = None
            factory = self._window_factory

        if factory is None:
            return False, "DeepSeek Web chỉ hoạt động khi chạy chế độ cửa sổ desktop pywebview."
        try:
            win = factory()
            with self._lock:
                self._window = win
            return True, "Đã mở cửa sổ DeepSeek Web (chat.deepseek.com) — hãy đăng nhập 1 lần."
        except Exception as exc:
            return False, f"Không mở được cửa sổ DeepSeek Web: {exc}"

    def _eval_js(self, script: str) -> Any:
        with self._lock:
            win = self._window
        if win is None:
            raise RuntimeError("Cửa sổ DeepSeek Web chưa mở.")
        return win.evaluate_js(script)

    def send_and_wait_reply(
        self,
        prompt: str,
        timeout_sec: float = 45.0,
        stop_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Inject prompt into embedded chat.deepseek.com and wait cleanly for the final answer."""
        if not self.is_open():
            ok, msg = self.open_window()
            if not ok:
                return False, msg
            return (
                False,
                "Vừa mở cửa sổ DeepSeek Web — hãy đăng nhập chat.deepseek.com rồi bấm đẩy câu hỏi lại.",
            )

        probe_js = """
        (() => {
            const ta = document.querySelector('textarea');
            const bodyTxt = (document.body && document.body.innerText || '').toLowerCase();
            const needsAuth = !ta && (bodyTxt.includes('log in') || bodyTxt.includes('sign in') || bodyTxt.includes('đăng nhập'));
            const challenge = bodyTxt.includes('verify you are human') || !!document.querySelector('iframe[src*="turnstile"], iframe[src*="captcha"]');
            const answers = Array.from(document.querySelectorAll('.ds-markdown')).filter(el => !el.closest('.ds-think-content, [class*="think"]'));
            return {hasInput: !!ta, needsAuth, challenge, msgCount: answers.length};
        })()
        """
        try:
            state = self._eval_js(probe_js) or {}
        except Exception as exc:
            return False, f"Không đọc được trang DeepSeek Web: {exc}"

        if state.get("challenge"):
            return (
                False,
                "Trang DeepSeek Web đang hiện xác minh bảo mật — bạn hãy xác minh trực tiếp trong cửa sổ DeepSeek rồi thử lại.",
            )
        if state.get("needsAuth") or not state.get("hasInput"):
            return (
                False,
                "Cửa sổ DeepSeek Web chưa đăng nhập (không thấy ô chat). Hãy đăng nhập 1 lần rồi bấm lại.",
            )

        prev_count = int(state.get("msgCount", 0))
        prompt_json = json.dumps(prompt)
        inject_js = f"""
        (() => {{
            const ta = document.querySelector('textarea');
            if (!ta) return false;
            const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
            ta.focus();
            setter.call(ta, {prompt_json});
            ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
            setTimeout(() => {{
                const sendBtn = Array.from(document.querySelectorAll('div[role="button"], button')).find(el => {{
                    const lbl = ((el.getAttribute('aria-label') || '') + ' ' + (el.innerText || '')).toLowerCase();
                    return lbl.includes('send') || lbl.includes('gửi');
                }});
                if (sendBtn && !sendBtn.hasAttribute('disabled') && sendBtn.getAttribute('aria-disabled') !== 'true') {{
                    sendBtn.click();
                }} else {{
                    ta.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }}));
                }}
            }}, 90);
            return true;
        }})()
        """
        try:
            sent = bool(self._eval_js(inject_js))
        except Exception as exc:
            return False, f"Không gửi được câu hỏi vào DeepSeek Web: {exc}"
        if not sent:
            return False, "Không tìm thấy ô nhập liệu trên DeepSeek Web."

        poll_js = f"""
        (() => {{
            const nodes = Array.from(document.querySelectorAll('.ds-markdown')).filter(el => !el.closest('.ds-think-content, [class*="think"]'));
            if (nodes.length <= {prev_count}) return {{ready: false, text: '', generating: true}};
            const last = nodes[nodes.length - 1];
            const txt = (last.innerText || '').trim();
            const stopBtn = Array.from(document.querySelectorAll('div[role="button"], button')).some(el => {{
                const lbl = ((el.getAttribute('aria-label') || '') + ' ' + (el.innerText || '')).toLowerCase();
                return lbl.includes('stop') || lbl.includes('dừng');
            }});
            return {{ready: txt.length > 0, text: txt, generating: stopBtn}};
        }})()
        """

        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        last_text = ""
        stable_hits = 0
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False, "Đã dừng chờ DeepSeek."
            time.sleep(0.55)
            try:
                cur = self._eval_js(poll_js) or {}
            except Exception:
                continue
            cur_text = str(cur.get("text") or "").strip()
            generating = bool(cur.get("generating", False))
            if cur.get("ready") and cur_text:
                if cur_text == last_text:
                    stable_hits += 1
                    if (not generating and stable_hits >= 1) or stable_hits >= 3:
                        return True, cur_text
                else:
                    last_text = cur_text
                    stable_hits = 0

        if last_text:
            return True, last_text
        return False, "Hết thời gian chờ phản hồi từ DeepSeek Web."
