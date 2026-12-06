"""Local Ollama solver (Vision + Text) with parallel race RAG, FlashRank ONNX rerank & pipelined batching."""

from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait as futures_wait
import copy
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

from PIL import Image
import requests

from ocr_engine import (
    is_dangerous_click_target,
    is_ocr_text_garbled,
    is_question_header,
    normalize_whitespace,
    strip_vietnamese_accents,
)
from security_utils import redact_pii, validate_http_url

try:
    from rapidfuzz import fuzz as _rf_fuzz
except Exception:
    _rf_fuzz = None

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "gemma3:4b"
MAX_VISION_EDGE = 1280
FLASHRANK_MODEL_NAME = "ms-marco-TinyBERT-L-2-v2"

_OPTION_PREFIX_RE = re.compile(
    r"^\s*(?:\[\s*[xX✓✔]?\s*\]\s*|[O0o○●•☐□☑✓✔]\s*)?([A-Za-z])[\.\)\:\-\s]\s*(.*)$"
)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
_VN_STOPWORDS = {
    "la", "gi", "cua", "co", "may", "nao", "cac", "cho", "rang", "va",
    "duoc", "goi", "theo", "trong", "mot", "hai", "ba", "bon", "sau", "day",
    "cau", "hoi", "chon", "dap", "an", "dung", "nhat", "khong", "phai", "ve",
    "tu", "den", "voi", "khi", "nhu", "the", "thi", "nay", "kia", "nhung",
}
_SEARCH_CACHE: dict[str, list[dict[str, str]]] = {}
_SEARCH_CACHE_MAX = 160
_SEARCH_CACHE_LOCK = threading.Lock()

_FLASHRANK_LOCK = threading.Lock()
_FLASHRANK_RANKER: Any = None
_FLASHRANK_INIT_ATTEMPTED = False


def _resolve_flashrank_cache_dir() -> Path | None:
    """Locate pre-cached FlashRank ONNX directory (works in dev & PyInstaller bundle)."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "models" / "flashrank")
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "models" / "flashrank")
    candidates.append(Path(__file__).resolve().parent / "models" / "flashrank")
    for c in candidates:
        if (c / FLASHRANK_MODEL_NAME).exists():
            return c
    return None


def _get_flashrank_ranker() -> Any:
    """Lazy-load tiny ~3.3 MB ONNX FlashRank ranker without PyTorch or blocking downloads."""
    global _FLASHRANK_RANKER, _FLASHRANK_INIT_ATTEMPTED
    if _FLASHRANK_INIT_ATTEMPTED:
        return _FLASHRANK_RANKER
    with _FLASHRANK_LOCK:
        if _FLASHRANK_INIT_ATTEMPTED:
            return _FLASHRANK_RANKER
        _FLASHRANK_INIT_ATTEMPTED = True
        cache_dir = _resolve_flashrank_cache_dir()
        if cache_dir is None:
            return None
        try:
            from flashrank import Ranker

            _FLASHRANK_RANKER = Ranker(
                model_name=FLASHRANK_MODEL_NAME,
                cache_dir=str(cache_dir),
            )
        except Exception:
            _FLASHRANK_RANKER = None
        return _FLASHRANK_RANKER


def is_flashrank_ready() -> bool:
    """Return True if the pre-cached tiny FlashRank ONNX model is available on disk."""
    return _resolve_flashrank_cache_dir() is not None


def _string_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b)) / 100.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _token_set_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if _rf_fuzz is not None:
        return float(_rf_fuzz.token_set_ratio(a, b)) / 100.0
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(min(len(ta), len(tb)))


def _is_local_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")
    except Exception:
        return False


def _ollama_url_candidates(base_url: str) -> list[str]:
    """Return URL candidates preferring 127.0.0.1 over localhost to skip Windows IPv6 stall."""
    raw = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    candidates: list[str] = []
    try:
        parsed = urlparse(raw)
        if (parsed.hostname or "").lower() == "localhost":
            netloc = parsed.netloc.replace("localhost", "127.0.0.1", 1)
            candidates.append(parsed._replace(netloc=netloc).geturl().rstrip("/"))
    except Exception:
        pass
    if raw and raw not in candidates:
        candidates.append(raw)
    return candidates


_HTTP_TLS = threading.local()


def _make_session(base_url: str) -> requests.Session:
    """Create a requests.Session bypassing system/VPN proxies for local Ollama URLs."""
    session = requests.Session()
    if _is_local_url(base_url):
        session.trust_env = False
    return session


def _get_http_session(base_url: str) -> requests.Session:
    """Return a thread-local persistent Keep-Alive requests.Session."""
    is_loc = _is_local_url(base_url)
    attr = "local_session" if is_loc else "remote_session"
    sess = getattr(_HTTP_TLS, attr, None)
    if sess is None:
        sess = _make_session(base_url)
        setattr(_HTTP_TLS, attr, sess)
    return sess


def _list_ollama_models_cli() -> list[str]:
    """Read installed models via `ollama list` CLI when HTTP daemon is sleeping."""
    exe = find_ollama_executable()
    if not exe:
        return []
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            [exe, "list"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
            creationflags=creation_flags,
        )
        if proc.returncode != 0:
            return []
        models: list[str] = []
        for idx, line in enumerate((proc.stdout or "").splitlines()):
            parts = line.strip().split()
            if not parts:
                continue
            if idx == 0 and parts[0].upper() == "NAME":
                continue
            if parts[0]:
                models.append(parts[0])
        return models
    except Exception:
        return []


def find_ollama_executable() -> str | None:
    """Locate ollama.exe on PATH or standard Windows install path."""
    found = shutil.which("ollama")
    if found:
        return found
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidate = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
            if candidate.exists():
                return str(candidate)
    return None


def start_ollama_server(
    base_url: str = DEFAULT_OLLAMA_URL,
    wait_seconds: float = 8.0,
) -> tuple[bool, str]:
    """Start headless `ollama serve` in the background and wait until /api/tags responds."""
    solver = AISolver(base_url=base_url)
    ok, models, _ = solver.check_connection()
    if ok:
        return True, f"Ollama đang chạy sẵn ({len(models)} model)."

    exe = find_ollama_executable()
    if not exe:
        return False, "Không tìm thấy ollama.exe trên máy. Hãy cài đặt từ https://ollama.com."

    creation_flags = 0
    if sys.platform == "win32":
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )

    env = os.environ.copy()
    # Cap parallel slots & context length so Ollama doesn't allocate 20k-token 5-slot RAM/VRAM.
    env.setdefault("OLLAMA_NUM_PARALLEL", "1")
    env.setdefault("OLLAMA_MAX_LOADED_MODELS", "1")
    env.setdefault("OLLAMA_CONTEXT_LENGTH", "4096")

    try:
        subprocess.Popen(
            [exe, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            env=env,
            creationflags=creation_flags,
        )
    except Exception as exc:
        return False, f"Không thể khởi chạy ollama serve: {exc}"

    deadline = time.monotonic() + max(1.0, wait_seconds)
    while time.monotonic() < deadline:
        ok, models, _ = solver.check_connection()
        if ok:
            return True, f"Đã khởi động Ollama local ({len(models)} model)."
        time.sleep(0.4)

    return False, "Đã gọi `ollama serve` nhưng hết thời gian chờ kết nối cổng 11434."


def pick_best_available_model(preferred: str, installed: list[str]) -> tuple[str, bool]:
    """Return (selected_model, matched_preferred) given user preference and installed list."""
    pref = (preferred or DEFAULT_MODEL).strip()
    if not installed:
        return pref, False

    for m in installed:
        if m == pref or m.startswith(f"{pref}:"):
            return m, True

    priority_prefixes = (
        "gemma3:4b",
        "qwen3.5:4b",
        "qwen2.5vl",
        "qwen3-vl",
        "llama3.2-vision",
        "minicpm-v",
        "qwen3:",
        "gemma3:",
    )
    for prefix in priority_prefixes:
        for m in installed:
            if m.lower().startswith(prefix):
                return m, False

    return installed[0], False


def _estimate_model_params_b(name: str) -> float:
    m = re.search(r":(\d+(?:\.\d+)?)b\b", (name or "").lower())
    if m:
        return float(m.group(1))
    m2 = re.search(r"(\d+(?:\.\d+)?)b\b", (name or "").lower())
    return float(m2.group(1)) if m2 else 4.0


def recommend_models_for_tasks(available_models: list[str]) -> dict[str, str]:
    """Recommend best installed Ollama models for 3 tiers: fast_text, vision, reasoning."""
    models = [m.strip() for m in (available_models or []) if str(m).strip()]
    if not models:
        return {"fast_text": "", "vision": "", "reasoning": ""}

    def _pick_prefix(prefixes: tuple[str, ...]) -> str:
        for pref in prefixes:
            for m in models:
                if pref in m.lower():
                    return m
        return ""

    fast_text = _pick_prefix(
        ("qwen2.5:3b", "llama3.2:3b", "phi4-mini", "qwen3:1.7b", "gemma3:4b", "qwen3:4b", "qwen3.5:4b", "gemma3:1b", "llama3.2:1b")
    )
    if not fast_text:
        fast_text = min(models, key=_estimate_model_params_b)

    vision = _pick_prefix(
        ("qwen2.5vl", "qwen2-vl", "qwen3-vl", "llama3.2-vision", "minicpm-v", "llava", "moondream", "gemma3:4b", "gemma3:12b", "gemma3:", "-vl")
    )
    if not vision:
        vision = models[0]

    reasoning = _pick_prefix(
        ("qwen3:14b", "qwen3:8b", "deepseek-r1:14b", "deepseek-r1:8b", "deepseek-r1", "qwen2.5:14b", "qwen2.5:7b", "gemma3:27b", "gemma3:12b", "qwq")
    )
    if not reasoning:
        reasoning = max(models, key=_estimate_model_params_b)

    return {
        "fast_text": fast_text,
        "vision": vision,
        "reasoning": reasoning,
    }


def prepare_image_base64(image: Image.Image, max_edge: int = MAX_VISION_EDGE) -> str:
    """Resize PIL image preserving aspect ratio (max edge <= max_edge) and encode as JPEG base64."""
    img = image.convert("RGB") if image.mode != "RGB" else image.copy()
    width, height = img.size
    longest = max(width, height)
    if longest > max_edge and longest > 0:
        scale = max_edge / float(longest)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _strip_think_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def clean_search_query(raw_text: str, max_words: int = 20) -> str:
    """Normalize a raw question string into a clean 1-line search query capped at max_words."""
    cleaned = _strip_think_tags(raw_text)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""
    line = lines[0]
    line = re.sub(
        r"^(?:câu\s*hỏi|cau\s*hoi|question|query)\s*[:\-]\s*",
        "",
        line,
        flags=re.IGNORECASE,
    )
    line = line.strip(" \"'`*-•")
    words = line.split()
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


def extract_query_from_ocr(ocr_items: list[dict[str, Any]], max_words: int = 20) -> str:
    """Fallback query builder using the first 1-2 non-option OCR lines."""
    candidate_lines: list[str] = []
    for item in ocr_items:
        txt = normalize_whitespace(item.get("text", ""))
        if not txt:
            continue
        if _OPTION_PREFIX_RE.match(txt) and candidate_lines:
            break
        if _OPTION_PREFIX_RE.match(txt):
            continue
        candidate_lines.append(txt)
        if len(candidate_lines) >= 2:
            break

    if not candidate_lines and ocr_items:
        candidate_lines = [normalize_whitespace(item.get("text", "")) for item in ocr_items[:2]]

    return clean_search_query(" ".join(candidate_lines), max_words=max_words)


def _import_ddgs_class() -> Any:
    """Import DDGS from ddgs (preferred) or duckduckgo_search (fallback)."""
    try:
        from ddgs import DDGS

        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS

        return DDGS


def search_searxng_rag(
    query: str,
    searxng_url: str,
    max_results: int = 4,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, str]]:
    """Query a local/self-hosted SearXNG JSON endpoint if configured."""
    base = (searxng_url or "").strip().rstrip("/")
    cleaned_query = redact_pii(clean_search_query(query, max_words=20))
    if not base or not cleaned_query:
        return []
    endpoint = base if base.endswith("/search") else f"{base}/search"
    try:
        session = _get_http_session(base)
        resp = session.get(
            endpoint,
            params={"q": cleaned_query, "format": "json", "language": "vi-VN"},
            timeout=4.0,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_items = data.get("results", []) if isinstance(data, dict) else []
    except Exception as exc:
        if log_fn:
            log_fn(f"Lỗi SearXNG ({exc}) — tự chuyển sang Web Search.")
        return []

    normalized: list[dict[str, str]] = []
    for entry in raw_items[: max(6, max_results)]:
        if not isinstance(entry, dict):
            continue
        title = normalize_whitespace(str(entry.get("title", "")))
        snippet = normalize_whitespace(str(entry.get("content") or entry.get("snippet") or ""))
        href = str(entry.get("url") or "")
        if len(snippet) > 260:
            snippet = snippet[:257] + "..."
        if title or snippet:
            normalized.append({"title": title, "snippet": snippet, "href": href})
    return rerank_rag_snippets(cleaned_query, normalized, top_k=max_results)


def _keyword_tokens(text: str) -> set[str]:
    ascii_low = strip_vietnamese_accents(text or "").lower()
    return {w for w in re.findall(r"[a-z0-9]{2,}", ascii_low) if w not in _VN_STOPWORDS}


def _search_relevance_score(query: str, title: str, snippet: str) -> float:
    q_toks = _keyword_tokens(query)
    if not q_toks:
        return 0.5
    doc_toks = _keyword_tokens(f"{title} {snippet}")
    if not doc_toks:
        return 0.0
    return len(q_toks & doc_toks) / float(len(q_toks))


def _trim_snippet_to_relevant_window(query: str, snippet: str, max_chars: int = 230) -> str:
    """Keep the highest-signal sentence/window of a snippet to save Ollama context & boost accuracy."""
    cleaned = normalize_whitespace(snippet)
    if len(cleaned) <= max_chars:
        return cleaned
    q_toks = _keyword_tokens(query)
    sentences = [s.strip() for s in re.split(r"(?<=[\.\!\?\;])\s+", cleaned) if s.strip()]
    if len(sentences) >= 2 and q_toks:
        scored_sents = sorted(
            sentences,
            key=lambda s: len(q_toks & _keyword_tokens(s)),
            reverse=True,
        )
        picked = scored_sents[0]
        for s in scored_sents[1:]:
            if len(picked) + len(s) + 1 <= max_chars:
                picked = f"{picked} {s}"
        if len(picked) <= max_chars:
            return picked
        return picked[: max_chars - 3] + "..."
    return cleaned[: max_chars - 3] + "..."


def rerank_rag_snippets(
    query: str,
    snippets: list[dict[str, str]],
    top_k: int = 3,
    use_flashrank: bool = True,
) -> list[dict[str, str]]:
    """Rerank RAG snippets via Vietnamese lexical overlap + RapidFuzz + tiny FlashRank ONNX."""
    if not snippets:
        return []

    q_ascii = strip_vietnamese_accents(normalize_whitespace(query)).lower()
    flash_scores: dict[int, float] = {}

    if use_flashrank and len(snippets) > 1 and q_ascii:
        ranker = _get_flashrank_ranker()
        if ranker is not None:
            try:
                from flashrank import RerankRequest

                passages = [
                    {
                        "id": idx,
                        "text": strip_vietnamese_accents(
                            f"{item.get('title', '')}. {item.get('snippet', '')}"
                        )[:320],
                    }
                    for idx, item in enumerate(snippets)
                ]
                reranked = ranker.rerank(RerankRequest(query=q_ascii, passages=passages))
                for r in reranked:
                    flash_scores[int(r["id"])] = float(r.get("score", 0.0))
            except Exception:
                flash_scores.clear()

    scored: list[tuple[float, dict[str, str]]] = []
    has_flash = bool(flash_scores)
    for idx, item in enumerate(snippets):
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        lex = _search_relevance_score(query, title, snippet)
        doc_ascii = strip_vietnamese_accents(f"{title} {snippet}").lower()
        fuzzy = _token_set_similarity(q_ascii, doc_ascii) if q_ascii else 0.5
        if has_flash:
            fl = flash_scores.get(idx, 0.0)
            total = 0.45 * lex + 0.25 * fuzzy + 0.30 * fl
        else:
            total = 0.60 * lex + 0.40 * fuzzy
        compact = dict(item)
        compact["snippet"] = _trim_snippet_to_relevant_window(query, snippet, max_chars=230)
        scored.append((total, compact))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def _remember_search_cache(key: str, results: list[dict[str, str]]) -> None:
    with _SEARCH_CACHE_LOCK:
        if len(_SEARCH_CACHE) >= _SEARCH_CACHE_MAX:
            oldest = next(iter(_SEARCH_CACHE))
            _SEARCH_CACHE.pop(oldest, None)
        _SEARCH_CACHE[key] = list(results)


def _get_search_cache(key: str, max_results: int) -> list[dict[str, str]] | None:
    with _SEARCH_CACHE_LOCK:
        cached = _SEARCH_CACHE.get(key)
        return list(cached[:max_results]) if cached is not None else None


def _search_bing_rss(
    query: str,
    max_results: int = 5,
    timeout: float = 1.8,
) -> list[dict[str, str]]:
    """Fast (~0.2-0.6s) Vietnamese web search via Bing RSS XML with strict relevance filtering."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.5",
        }
        resp = requests.get(
            "https://www.bing.com/search",
            params={"q": query, "format": "rss", "mkt": "vi-VN", "setlang": "vi"},
            headers=headers,
            timeout=timeout,
        )
        if resp.status_code != 200 or not resp.text.lstrip().startswith("<"):
            return []
        root = ET.fromstring(resp.text)
    except Exception:
        return []

    scored: list[tuple[float, dict[str, str]]] = []
    for item in root.findall(".//item"):
        title = normalize_whitespace(item.findtext("title") or "")
        snippet = normalize_whitespace(item.findtext("description") or "")
        href = (item.findtext("link") or "").strip()
        if not title and not snippet:
            continue
        rel = _search_relevance_score(query, title, snippet)
        if rel < 0.30:
            continue
        if len(snippet) > 280:
            snippet = snippet[:277] + "..."
        scored.append((rel, {"title": title, "snippet": snippet, "href": href}))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:max_results]]


def _search_ddgs_single_backend(
    ddgs_cls: Any,
    query: str,
    backend: str,
    max_results: int,
) -> list[dict[str, str]]:
    try:
        client = ddgs_cls()
        kwargs: dict[str, Any] = {
            "region": "wt-wt" if backend != "auto" else "vn-vi",
            "max_results": max_results,
        }
        if backend != "auto":
            kwargs["backend"] = backend
        try:
            raw_results = client.text(query, **kwargs)
        except TypeError:
            raw_results = client.text(query, region="vn-vi", max_results=max_results)
        items = list(raw_results) if raw_results is not None else []
    except Exception:
        return []

    out: list[dict[str, str]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        title = normalize_whitespace(str(entry.get("title", "")))
        snippet = normalize_whitespace(str(entry.get("body") or entry.get("snippet") or ""))
        href = str(entry.get("href") or entry.get("url") or "")
        if not title and not snippet:
            continue
        rel = _search_relevance_score(query, title, snippet)
        if rel < 0.22:
            continue
        if len(snippet) > 280:
            snippet = snippet[:277] + "..."
        out.append({"title": title, "snippet": snippet, "href": href})
    return out


def search_web_rag(
    query: str,
    max_results: int = 3,
    log_fn: Callable[[str], None] | None = None,
    race_timeout: float = 2.0,
) -> list[dict[str, str]]:
    """Fast, bounded-latency Vietnamese search: Cache -> Bing RSS -> Parallel DDGS race + FlashRank."""
    cleaned_query = redact_pii(clean_search_query(query, max_words=20))
    if not cleaned_query:
        return []

    cache_key = strip_vietnamese_accents(cleaned_query).lower()
    cached = _get_search_cache(cache_key, max_results)
    if cached is not None:
        return cached

    # 1. Fast path (~0.2-0.6s): Bing RSS XML filtered by Vietnamese keyword overlap
    bing_hits = _search_bing_rss(
        cleaned_query,
        max_results=max(5, max_results + 2),
        timeout=min(1.8, race_timeout),
    )
    if len(bing_hits) >= 2:
        ranked = rerank_rag_snippets(cleaned_query, bing_hits, top_k=max_results)
        _remember_search_cache(cache_key, ranked)
        return ranked

    # 2. Bounded parallel race fallback: DDGS(bing) vs DDGS(yandex) with hard timeout
    try:
        ddgs_cls = _import_ddgs_class()
    except ImportError:
        if bing_hits:
            ranked = rerank_rag_snippets(cleaned_query, bing_hits, top_k=max_results)
            _remember_search_cache(cache_key, ranked)
            return ranked
        if log_fn:
            log_fn("Thiếu thư viện ddgs/duckduckgo_search — bỏ qua bước Web RAG.")
        return []

    merged: list[dict[str, str]] = list(bing_hits)
    seen_titles = {h["title"].lower() for h in merged}

    race_backends = ("bing", "yandex")
    pool = ThreadPoolExecutor(max_workers=len(race_backends))
    try:
        futs = [
            pool.submit(_search_ddgs_single_backend, ddgs_cls, cleaned_query, b, max_results + 2)
            for b in race_backends
        ]
        done, _ = futures_wait(futs, timeout=max(1.2, race_timeout))
        for fut in done:
            try:
                for entry in fut.result():
                    tkey = entry["title"].lower()
                    if tkey not in seen_titles:
                        seen_titles.add(tkey)
                        merged.append(entry)
            except Exception:
                continue
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # Last quick try if both race backends timed out or returned empty
    if not merged:
        for entry in _search_ddgs_single_backend(ddgs_cls, cleaned_query, "google", max_results + 1):
            tkey = entry["title"].lower()
            if tkey not in seen_titles:
                seen_titles.add(tkey)
                merged.append(entry)

    ranked = rerank_rag_snippets(cleaned_query, merged, top_k=max_results)
    if ranked:
        _remember_search_cache(cache_key, ranked)
    elif log_fn:
        log_fn("Web RAG không tìm được đoạn khớp liên quan — giải bằng Local AI.")
    return ranked


def _strip_code_fences(raw_text: str) -> str:
    """Remove <think> blocks and ```json ... ``` wrappers if present."""
    text = _strip_think_tags(raw_text)
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _extract_json_object_text(text: str) -> str:
    """Extract the outermost {...} JSON substring from noisy LLM output."""
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    end = text.rfind("}")
    if end > start:
        return text[start : end + 1]
    return text[start:]


def _normalize_confidence(value: Any) -> str:
    raw = strip_vietnamese_accents(str(value or "")).lower().strip()
    if "cao" in raw or "high" in raw:
        return "Cao"
    if "thap" in raw or "low" in raw:
        return "Thấp"
    return "Trung bình"


def _normalize_question_type(value: Any, answer_letter: str) -> str:
    raw = strip_vietnamese_accents(str(value or "")).lower().strip()
    if any(k in raw for k in ("fill_blank", "fill_in", "dien", "blank", "numeric")):
        return "fill_blank"
    if any(k in raw for k in ("matching", "drag_drop", "ordering", "noi_cap", "sap_xep")):
        return "matching"
    if any(k in raw for k in ("essay", "tu luan", "short_answer", "open", "text")):
        return "essay"
    if any(k in raw for k in ("multi", "nhieu")):
        return "multi_choice"
    if any(k in raw for k in ("true_false", "dung_sai", "boolean")):
        return "true_false"
    if raw == "single_choice" or answer_letter:
        return "single_choice"
    return "single_choice"


def _normalize_single_answer_dict(parsed: dict[str, Any]) -> dict[str, Any]:
    raw_is_quiz = parsed.get("is_quiz", False)
    if isinstance(raw_is_quiz, str):
        is_quiz = raw_is_quiz.strip().lower() in ("true", "1", "yes", "có")
    else:
        is_quiz = bool(raw_is_quiz)

    raw_answered = parsed.get("already_answered", False)
    if isinstance(raw_answered, str):
        already_answered = raw_answered.strip().lower() in ("true", "1", "yes", "có")
    else:
        already_answered = bool(raw_answered)

    raw_letter = str(parsed.get("answer_letter") or "").strip().upper()
    answer_letters: list[str] = []
    single_letter_m = re.match(r"^([A-Z])(?:[\.\)\:\s]|$)", raw_letter)
    if single_letter_m and not re.search(r"[,\s;/&\+][A-Z]\b", raw_letter):
        answer_letters = [single_letter_m.group(1)]
    else:
        for tok in re.findall(r"(?<![A-Z0-9])([A-Z])(?=[\.\)\:\s,;/&\+]|$)", raw_letter):
            if tok not in answer_letters:
                answer_letters.append(tok)
        if not answer_letters and re.fullmatch(r"[A-D]{2,4}", raw_letter):
            answer_letters = list(dict.fromkeys(raw_letter))
    answer_letter = ", ".join(answer_letters)

    raw_index = parsed.get("matched_ocr_index")
    matched_ocr_index: int | None = None
    if isinstance(raw_index, int) and not isinstance(raw_index, bool):
        matched_ocr_index = raw_index
    elif isinstance(raw_index, str) and raw_index.strip().isdigit():
        matched_ocr_index = int(raw_index.strip())

    raw_indices = parsed.get("matched_ocr_indices")
    matched_ocr_indices: list[int] = []
    if isinstance(raw_indices, list):
        for val in raw_indices:
            if isinstance(val, int) and not isinstance(val, bool):
                if val not in matched_ocr_indices:
                    matched_ocr_indices.append(val)
            elif isinstance(val, str) and val.strip().isdigit():
                iv = int(val.strip())
                if iv not in matched_ocr_indices:
                    matched_ocr_indices.append(iv)
    if not matched_ocr_indices and matched_ocr_index is not None:
        matched_ocr_indices = [matched_ocr_index]

    question_type = _normalize_question_type(parsed.get("question_type"), answer_letter)
    if question_type not in ("essay", "fill_blank", "matching") and (
        len(matched_ocr_indices) >= 2 or len(answer_letters) >= 2
    ):
        question_type = "multi_choice"

    action_pairs: list[list[str]] = []
    raw_pairs = parsed.get("action_pairs")
    if isinstance(raw_pairs, list):
        for pair in raw_pairs:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                a_s = normalize_whitespace(str(pair[0] or ""))
                b_s = normalize_whitespace(str(pair[1] or ""))
                if a_s and b_s:
                    action_pairs.append([a_s, b_s])

    ordered_items: list[str] = []
    raw_ordered = parsed.get("ordered_items")
    if isinstance(raw_ordered, list):
        ordered_items = [normalize_whitespace(str(x)) for x in raw_ordered if normalize_whitespace(str(x))]

    raw_ans_val = parsed.get("answer_text")
    answer_texts: list[str] = []
    if isinstance(raw_ans_val, list):
        answer_texts = [normalize_whitespace(str(x)) for x in raw_ans_val if normalize_whitespace(str(x))]
        raw_answer_text = " | ".join(answer_texts)
    else:
        raw_answer_text = str(raw_ans_val or "").strip()
        if question_type == "multi_choice" and raw_answer_text:
            parts = [
                normalize_whitespace(p)
                for p in re.split(r"\s*\|\s*|\s*;\s*|\n+", raw_answer_text)
                if normalize_whitespace(p)
            ]
            if len(parts) >= 2:
                answer_texts = parts
    if not raw_answer_text and action_pairs:
        raw_answer_text = " | ".join(f"{a} -> {b}" for a, b in action_pairs)
    elif not raw_answer_text and ordered_items:
        raw_answer_text = " -> ".join(ordered_items)
    answer_text = raw_answer_text if question_type == "essay" else normalize_whitespace(raw_answer_text)

    clear_choice_fields = question_type in ("essay", "fill_blank", "matching")
    out: dict[str, Any] = {
        "is_quiz": is_quiz,
        "question_type": question_type,
        "already_answered": already_answered,
        "question": normalize_whitespace(str(parsed.get("question") or "")),
        "answer_letter": "" if clear_choice_fields else answer_letter,
        "answer_letters": [] if clear_choice_fields else answer_letters,
        "answer_text": answer_text,
        "answer_texts": [] if clear_choice_fields else answer_texts,
        "matched_ocr_index": matched_ocr_index if question_type != "essay" else None,
        "matched_ocr_indices": [] if clear_choice_fields else matched_ocr_indices,
        "action_pairs": action_pairs,
        "ordered_items": ordered_items,
        "confidence": _normalize_confidence(parsed.get("confidence")),
        "reason": normalize_whitespace(str(parsed.get("reason") or "")),
        "_parse_error": False,
    }
    raw_bid = parsed.get("block_id")
    if isinstance(raw_bid, int) and not isinstance(raw_bid, bool):
        out["block_id"] = raw_bid
    elif isinstance(raw_bid, str) and raw_bid.strip().isdigit():
        out["block_id"] = int(raw_bid.strip())
    return out


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse and normalize Ollama JSON output (single choice, multi choice, or essay)."""
    cleaned = _strip_code_fences(raw_text)
    candidate = _extract_json_object_text(cleaned)
    candidate_no_trailing = re.sub(r",\s*([}\]])", r"\1", candidate)

    parsed: dict[str, Any] | None = None
    for attempt in (cleaned, candidate, candidate_no_trailing):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                parsed = obj
                break
        except json.JSONDecodeError:
            continue

    if parsed is None:
        return {
            "is_quiz": False,
            "question_type": "single_choice",
            "already_answered": False,
            "question": "",
            "answer_letter": "",
            "answer_text": "",
            "matched_ocr_index": None,
            "matched_ocr_indices": [],
            "confidence": "Thấp",
            "reason": "Model trả về dữ liệu không đúng định dạng JSON.",
            "_parse_error": True,
        }

    return _normalize_single_answer_dict(parsed)


def parse_batch_json_response(raw_text: str) -> dict[int, dict[str, Any]]:
    """Parse batch JSON response {'answers': [{block_id: 1, ...}, ...]} into {block_id: normalized_dict}."""
    cleaned = _strip_code_fences(raw_text)
    candidate = _extract_json_object_text(cleaned)
    candidate_no_trailing = re.sub(r",\s*([}\]])", r"\1", candidate)

    raw_list: list[Any] = []
    for attempt in (cleaned, candidate, candidate_no_trailing):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict) and isinstance(obj.get("answers"), list):
                raw_list = obj["answers"]
                break
            if isinstance(obj, list):
                raw_list = obj
                break
        except json.JSONDecodeError:
            continue

    by_block: dict[int, dict[str, Any]] = {}
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        norm = _normalize_single_answer_dict(entry)
        bid = norm.get("block_id")
        if isinstance(bid, int):
            by_block[bid] = norm
    return by_block


def _strip_option_label(text: str) -> str:
    m = _OPTION_PREFIX_RE.match(text or "")
    return m.group(2).strip() if m else (text or "").strip()


def resolve_target_ocr_items(
    ocr_items: list[dict[str, Any]],
    ai_result: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    """Resolve safe click target(s) using RapidFuzz matching while blocking dangerous buttons."""
    if not ocr_items:
        return [], "Không có dòng OCR nào."

    if ai_result.get("question_type") == "essay":
        return [], "Câu hỏi tự luận — không click tự động."

    # Guardrail 1: Exclude dangerous navigation/submit buttons (Nộp bài, Bắt đầu, Tiếp theo...).
    safe_items = [it for it in ocr_items if not is_dangerous_click_target(it.get("text", ""))]
    if not safe_items:
        return [], "Bị chặn bởi rào an toàn (chỉ thấy nút điều hướng/nộp bài)."

    # Guardrail 2: Prefer real option lines over question headers/stems ending with '?' and tiny icon noise.
    option_candidates = [
        it
        for it in safe_items
        if not is_question_header(it.get("text", ""))
        and not normalize_whitespace(it.get("text", "")).endswith("?")
        and (len(normalize_whitespace(it.get("text", ""))) >= 3 or _OPTION_PREFIX_RE.match(it.get("text", "")))
    ]
    pool = option_candidates if option_candidates else safe_items
    by_index = {int(it["index"]): it for it in pool}

    def _score_candidate(
        item: dict[str, Any],
        target_letter: str,
        target_text: str,
    ) -> float:
        raw_txt = normalize_whitespace(item.get("text", ""))
        item_ascii = strip_vietnamese_accents(raw_txt).lower()
        body_ascii = strip_vietnamese_accents(_strip_option_label(raw_txt)).lower()
        t_ascii = strip_vietnamese_accents(normalize_whitespace(target_text)).lower()
        t_body = strip_vietnamese_accents(_strip_option_label(target_text)).lower()

        score = 0.0
        prefix_match = _OPTION_PREFIX_RE.match(raw_txt)
        if target_letter and prefix_match and prefix_match.group(1).upper() == target_letter:
            score += 0.45

        if t_body and body_ascii:
            if t_body == body_ascii:
                score += 0.70
            elif t_body in body_ascii or body_ascii in t_body:
                score += 0.58
            else:
                ratio_sim = _string_similarity(t_body, body_ascii)
                tok_sim = _token_set_similarity(t_body, body_ascii)
                score += 0.52 * max(ratio_sim, 0.90 * tok_sim)

        if t_ascii and item_ascii:
            score = max(score, 0.56 * _string_similarity(t_ascii, item_ascii))

        return score

    raw_indices = ai_result.get("matched_ocr_indices") or []
    answer_letters = list(ai_result.get("answer_letters") or [])
    if not answer_letters and ai_result.get("answer_letter"):
        answer_letters = [
            tok.strip().upper()
            for tok in re.split(r"[,;\s/&+]+", str(ai_result.get("answer_letter") or ""))
            if len(tok.strip()) == 1 and tok.strip().isalpha()
        ]
    answer_texts = list(ai_result.get("answer_texts") or [])

    if ai_result.get("question_type") == "multi_choice":
        chosen_multi: list[dict[str, Any]] = []
        seen: set[int] = set()
        for idx in raw_indices:
            if isinstance(idx, int) and idx in by_index and idx not in seen:
                chosen_multi.append(by_index[idx])
                seen.add(idx)

        # Fallback / supplement using answer_letters and answer_texts when indices are missing
        if len(chosen_multi) < max(len(answer_letters), len(answer_texts)):
            for ltr in answer_letters:
                best_l = max(
                    (
                        (_score_candidate(it, ltr, ""), it)
                        for it in pool
                        if int(it["index"]) not in seen
                    ),
                    key=lambda pair: pair[0],
                    default=(0.0, None),
                )
                if best_l[1] is not None and best_l[0] >= 0.40:
                    chosen_multi.append(best_l[1])
                    seen.add(int(best_l[1]["index"]))

            for txt_snip in answer_texts:
                best_t = max(
                    (
                        (_score_candidate(it, "", txt_snip), it)
                        for it in pool
                        if int(it["index"]) not in seen
                    ),
                    key=lambda pair: pair[0],
                    default=(0.0, None),
                )
                if best_t[1] is not None and best_t[0] >= 0.42:
                    chosen_multi.append(best_t[1])
                    seen.add(int(best_t[1]["index"]))

        if chosen_multi:
            chosen_multi.sort(key=lambda it: int(it["index"]))
            return chosen_multi, f"Chọn nhiều đáp án / Checkbox ({len(chosen_multi)} mục an toàn)"

    answer_letter = answer_letters[0] if answer_letters else (ai_result.get("answer_letter") or "").strip().upper()
    answer_text = normalize_whitespace(ai_result.get("answer_text") or "")

    scored = [(_score_candidate(item, answer_letter, answer_text), item) for item in pool]
    best_score, best_item = max(scored, key=lambda pair: pair[0])

    idx = ai_result.get("matched_ocr_index")
    if isinstance(idx, int) and idx in by_index:
        indexed_item = by_index[idx]
        indexed_score = _score_candidate(indexed_item, answer_letter, answer_text)
        if indexed_score >= 0.30 or best_score < 0.55:
            return [indexed_item], f"Ánh xạ trực tiếp matched_ocr_index={idx}"

    if best_score >= 0.35:
        return [best_item], f"Khớp RapidFuzz ({best_score:.0%}) -> index={best_item['index']}"

    if isinstance(idx, int) and idx in by_index:
        return [by_index[idx]], f"Fallback matched_ocr_index={idx}"

    return [], "Không tìm thấy dòng đáp án an toàn khớp với kết quả AI."


def resolve_target_ocr_item(
    ocr_items: list[dict[str, Any]],
    ai_result: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """Single-target wrapper around resolve_target_ocr_items for backward compatibility."""
    items, method = resolve_target_ocr_items(ocr_items, ai_result)
    return (items[0] if items else None), method


def call_openai_compatible_api(
    prompt: str,
    api_key: str,
    base_url: str,
    model: str,
    image_b64: str | None = None,
    timeout: int = 45,
) -> str:
    """Call any OpenAI-compatible /chat/completions endpoint (Gemini, Groq, OpenRouter, LM Studio)."""
    safe_base = validate_http_url(base_url, allow_empty=False)
    url = safe_base if safe_base.endswith("/chat/completions") else f"{safe_base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    clean_key = (api_key or "").strip()
    if clean_key:
        headers["Authorization"] = f"Bearer {clean_key}"

    content: Any = prompt
    if image_b64:
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]

    payload = {
        "model": (model or "gpt-4o-mini").strip(),
        "messages": [
            {"role": "system", "content": "Bạn là trợ lý giải trắc nghiệm chính xác, chỉ trả JSON hợp lệ."},
            {"role": "user", "content": content},
        ],
        "temperature": 0.1,
        "max_tokens": 550,
    }
    sess = _get_http_session(safe_base)
    resp = sess.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code == 401:
        raise RuntimeError("Custom OpenAI API Key không hợp lệ (HTTP 401).")
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Custom API không trả về choices.")
    return str((choices[0].get("message") or {}).get("content", "")).strip()


def cross_check_results(
    primary: dict[str, Any],
    secondary: dict[str, Any],
    ocr_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare primary & secondary AI answers: upgrade confidence on agreement or escalate on higher confidence."""
    if not secondary or not secondary.get("is_quiz"):
        return primary
    if not primary or not primary.get("is_quiz"):
        return secondary

    p_letter = str(primary.get("answer_letter") or "").strip().upper()
    s_letter = str(secondary.get("answer_letter") or "").strip().upper()
    p_text = strip_vietnamese_accents(normalize_whitespace(str(primary.get("answer_text") or ""))).lower()
    s_text = strip_vietnamese_accents(normalize_whitespace(str(secondary.get("answer_text") or ""))).lower()

    agreed = False
    if p_letter and s_letter:
        agreed = p_letter == s_letter
    elif p_text and s_text:
        agreed = _string_similarity(p_text, s_text) >= 0.78 or (p_text in s_text) or (s_text in p_text)

    if agreed:
        merged = dict(primary)
        merged["confidence"] = "Cao"
        reason_cur = str(merged.get("reason") or "").strip()
        tag = f"✓ Xác nhận chéo đồng thuận ({secondary.get('_model_used') or secondary.get('_rag_summary') or 'AI 2'})"
        merged["reason"] = f"{reason_cur} • {tag}".strip(" •")
        merged["_rag_summary"] = f"{primary.get('_rag_summary', 'AI')} + CrossCheck ✓"
        return merged

    rank_map = {"Thấp": 1, "Trung bình": 2, "Cao": 3}
    if rank_map.get(str(secondary.get("confidence")), 1) >= rank_map.get(str(primary.get("confidence")), 1):
        out = dict(secondary)
        t_items, m_method = resolve_target_ocr_items(ocr_items, out)
        if t_items:
            out["_target_items"] = t_items
            out["_target_item"] = t_items[0]
            out["_match_method"] = m_method
        out["reason"] = (
            f"[Kiểm chứng chéo chọn {secondary.get('_model_used') or 'AI 2'} thay vì "
            f"{p_letter or p_text[:25]}] {secondary.get('reason') or ''}"
        ).strip()
        return out

    return primary


class AISolver:
    """Local Ollama solver combining optional Vision, Local BM25 RAG & parallel Web RAG + FlashRank."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_MODEL,
        timeout: int = 90,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._resolved_url: str = ""
        self.model = model.strip() or DEFAULT_MODEL
        self.timeout = timeout
        self.fast_text_model: str = ""
        self.vision_model: str = ""
        self.reasoning_model: str = ""
        self.enable_auto_escalation: bool = True
        self.answer_cache_enabled: bool = True
        self._answer_cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._cache_lock = threading.Lock()

    def clear_answer_cache(self) -> None:
        with self._cache_lock:
            self._answer_cache.clear()

    @staticmethod
    def _make_cache_key(ocr_items: list[dict[str, Any]], provider_tag: str = "") -> str:
        lines = [
            strip_vietnamese_accents(normalize_whitespace(str(it.get("text", "")))).lower()
            for it in (ocr_items or [])
            if normalize_whitespace(str(it.get("text", "")))
        ]
        blob = f"{provider_tag}|" + "|".join(lines[:40])
        return hashlib.sha256(blob.encode("utf-8", errors="ignore")).hexdigest()[:24]

    def _get_cached_answer(
        self, key: str, ocr_items: list[dict[str, Any]], ttl_sec: float = 1200.0
    ) -> dict[str, Any] | None:
        if not self.answer_cache_enabled:
            return None
        with self._cache_lock:
            pair = self._answer_cache.get(key)
            if pair is None:
                return None
            ts, saved = pair
            if time.monotonic() - ts > ttl_sec:
                self._answer_cache.pop(key, None)
                return None
            self._answer_cache.move_to_end(key)
            cloned = copy.deepcopy(saved)
        if cloned.get("is_quiz") and cloned.get("question_type") != "essay":
            t_items, m_method = resolve_target_ocr_items(ocr_items, cloned)
            cloned["_target_items"] = t_items
            cloned["_target_item"] = t_items[0] if t_items else None
            if m_method:
                cloned["_match_method"] = f"Cache (<5ms) • {m_method}"
        cloned["_cache_hit"] = True
        return cloned

    def _store_cached_answer(self, key: str, result: dict[str, Any], max_size: int = 128) -> None:
        if not self.answer_cache_enabled or not result.get("is_quiz") or result.get("_parse_error"):
            return
        with self._cache_lock:
            if len(self._answer_cache) >= max_size:
                self._answer_cache.popitem(last=False)
            self._answer_cache[key] = (time.monotonic(), copy.deepcopy(result))

    def prewarm_fast_model(self) -> bool:
        """Send tiny 1-token keep_alive request to keep fast model hot in Ollama RAM/VRAM."""
        model_name = self.select_model_for_task("fast_text") or self.model
        for cand_url in self._effective_urls():
            try:
                sess = _get_http_session(cand_url)
                resp = sess.post(
                    f"{cand_url}/api/generate",
                    json={"model": model_name, "prompt": "hi", "stream": False, "keep_alive": "5m", "options": {"num_predict": 1}},
                    timeout=6,
                )
                if resp.ok:
                    self._resolved_url = cand_url
                    return True
            except Exception:
                continue
        return False

    def configure(self, base_url: str, model: str) -> None:
        self.base_url = (base_url or DEFAULT_OLLAMA_URL).strip().rstrip("/")
        self._resolved_url = ""
        self.model = (model or DEFAULT_MODEL).strip()

    def _effective_urls(self) -> list[str]:
        urls = _ollama_url_candidates(self.base_url)
        if self._resolved_url and self._resolved_url in urls:
            urls.remove(self._resolved_url)
            urls.insert(0, self._resolved_url)
        return urls

    def configure_router(
        self,
        fast_text_model: str = "",
        vision_model: str = "",
        reasoning_model: str = "",
        enable_auto_escalation: bool = True,
    ) -> None:
        self.fast_text_model = (fast_text_model or "").strip()
        self.vision_model = (vision_model or "").strip()
        self.reasoning_model = (reasoning_model or "").strip()
        self.enable_auto_escalation = bool(enable_auto_escalation)

    def select_model_for_task(
        self,
        task: str,
        available_models: list[str] | None = None,
    ) -> str:
        """Pick the configured model for 'fast_text', 'vision', or 'reasoning', with auto recommendation."""
        t = (task or "fast_text").strip().lower()
        explicit = {
            "fast_text": self.fast_text_model,
            "vision": self.vision_model,
            "reasoning": self.reasoning_model,
        }.get(t, "")
        if explicit:
            return explicit
        if available_models:
            rec = recommend_models_for_tasks(available_models)
            if rec.get(t):
                return rec[t]
        return self.model

    def check_connection(self) -> tuple[bool, list[str], str]:
        """Verify Ollama server availability (trying 127.0.0.1 first, bypassing proxies) and list models."""
        last_exc: Exception | None = None
        for cand_url in self._effective_urls():
            try:
                session = _get_http_session(cand_url)
                resp = session.get(f"{cand_url}/api/tags", timeout=3.0)
                resp.raise_for_status()
                data = resp.json()
                self._resolved_url = cand_url
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                if not models:
                    models = _list_ollama_models_cli()
                return True, models, f"Đã kết nối Ollama ({len(models)} model: {', '.join(models) or 'trống'})."
            except requests.exceptions.ConnectionError as exc:
                last_exc = exc
                continue
            except Exception as exc:
                return False, [], f"Lỗi kiểm tra Ollama tại {cand_url}: {exc}"

        cli_models = _list_ollama_models_cli()
        if cli_models:
            return (
                False,
                cli_models,
                f"Tìm thấy {len(cli_models)} model ({', '.join(cli_models)}) nhưng Ollama server chưa chạy — bấm 'Bật Ollama Server'.",
            )
        return (
            False,
            [],
            f"Không kết nối được Ollama tại {self.base_url} (Ollama chưa chạy — bấm 'Bật Ollama' hoặc mở app Ollama).",
        )

    def list_running_models(self, timeout: float = 2.5) -> list[str]:
        """Return names of models currently loaded in Ollama RAM/VRAM (/api/ps)."""
        for cand_url in self._effective_urls():
            try:
                session = _get_http_session(cand_url)
                resp = session.get(f"{cand_url}/api/ps", timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                self._resolved_url = cand_url
                return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            except Exception:
                continue
        return []

    def unload_all_models(self, timeout: float = 3.5) -> tuple[bool, str]:
        """Immediately unload all models from Ollama (keep_alive=0) to free llama-server RAM/VRAM."""
        running = self.list_running_models(timeout=min(2.0, timeout))
        if not running:
            return True, "Không có model AI nào đang chiếm RAM/VRAM."

        unloaded: list[str] = []
        last_err = ""
        target_url = self._effective_urls()[0]
        session = _get_http_session(target_url)
        for model_name in running:
            try:
                resp = session.post(
                    f"{target_url}/api/generate",
                    json={"model": model_name, "prompt": "", "stream": False, "keep_alive": 0},
                    timeout=timeout,
                )
                resp.raise_for_status()
                unloaded.append(model_name)
            except Exception as exc:
                last_err = str(exc)

        if unloaded:
            return True, f"Đã xả RAM/VRAM cho: {', '.join(unloaded)}."
        return False, f"Không xả được model khỏi RAM: {last_err}"

    def _is_thinking_model(self, model_name: str | None = None) -> bool:
        m = (model_name or self.model).lower()
        return any(k in m for k in ("qwen3", "deepseek-r1", "qwq"))

    def _call_ollama(
        self,
        prompt: str,
        images: list[str] | None = None,
        json_mode: bool = False,
        num_predict: int | None = None,
        num_ctx: int = 3072,
        model_override: str | None = None,
    ) -> str:
        """Call Ollama /api/generate with capped num_ctx (cuts ~2.5 GB RAM) & proxy-free session."""
        active_model = (model_override or self.model).strip() or self.model
        options: dict[str, Any] = {
            "temperature": 0.1,
            "num_ctx": int(max(1024, num_ctx)),
        }
        if num_predict is not None and num_predict > 0:
            options["num_predict"] = int(num_predict)

        payload: dict[str, Any] = {
            "model": active_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "2m",
            "options": options,
        }
        if images:
            payload["images"] = images
        if json_mode:
            payload["format"] = "json"
        if self._is_thinking_model(active_model):
            payload["think"] = False

        last_conn_err: Exception | None = None
        for cand_url in self._effective_urls():
            url = f"{cand_url}/api/generate"
            try:
                session = _get_http_session(cand_url)
                resp = session.post(url, json=payload, timeout=self.timeout)
                if resp.status_code == 400 and ("think" in payload or "format" in payload):
                    payload.pop("think", None)
                    if resp.status_code == 400:
                        resp = session.post(url, json=payload, timeout=self.timeout)
                    if resp.status_code == 400 and json_mode:
                        payload.pop("format", None)
                        resp = session.post(url, json=payload, timeout=self.timeout)

                if resp.status_code == 404:
                    raise RuntimeError(
                        f"Model '{active_model}' chưa có trong Ollama. "
                        f"Hãy chọn model có sẵn hoặc chạy: ollama pull {active_model}"
                    )
                resp.raise_for_status()
                self._resolved_url = cand_url
                data = resp.json()
                return str(data.get("response", "")).strip()
            except requests.exceptions.ConnectionError as exc:
                last_conn_err = exc
                continue
        if last_conn_err is not None:
            raise last_conn_err
        return ""

    def extract_search_query(
        self,
        ocr_items: list[dict[str, Any]],
        image: Image.Image | None,
        use_vision: bool,
        force_vision_query: bool = False,
    ) -> str:
        """Extract a clean accented search query; uses Vision if OCR text is garbled."""
        ocr_query = extract_query_from_ocr(ocr_items, max_words=20)
        scores = [float(it.get("score", 1.0)) for it in ocr_items[:3] if it.get("text")]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        garbled = is_ocr_text_garbled(ocr_query)

        if not force_vision_query and not garbled and len(ocr_query) >= 18 and avg_score >= 0.72:
            return ocr_query

        if use_vision and image is not None:
            try:
                img_b64 = prepare_image_base64(image, max_edge=MAX_VISION_EDGE)
                vision_prompt = (
                    "Nhìn vào ảnh chụp màn hình câu hỏi trắc nghiệm này. "
                    "Hãy trích xuất DUY NHẤT 1 dòng câu hỏi bằng tiếng Việt chuẩn có dấu "
                    "(KHÔNG kèm các đáp án A/B/C/D, KHÔNG giải thích, tối đa 20 từ) để dùng tìm kiếm web."
                )
                raw = self._call_ollama(
                    vision_prompt, images=[img_b64], json_mode=False, num_predict=60
                )
                query = clean_search_query(raw, max_words=20)
                if query:
                    return query
            except Exception:
                pass

        return ocr_query

    def _restore_queries_from_vision_batch(
        self,
        blocks: list[Any],
        full_image: Image.Image,
    ) -> dict[int, str]:
        """Restore clean accented Vietnamese questions for all blocks in 1 compact Vision call."""
        try:
            img_b64 = prepare_image_base64(full_image, max_edge=MAX_VISION_EDGE)
            block_hints = ", ".join(f"{b.block_id} ({b.header_text})" for b in blocks)
            prompt = (
                f"Nhìn ảnh chụp màn hình đề thi có các câu: {block_hints}. "
                "Đọc chính xác câu hỏi chuẩn tiếng Việt có dấu (KHÔNG kèm A/B/C/D) của từng block_id "
                "và CHỈ trả về JSON: {\"queries\": [{\"block_id\": 1, \"q\": \"...\"}]}"
            )
            raw = self._call_ollama(prompt, images=[img_b64], json_mode=True, num_predict=260)
            cleaned = _strip_code_fences(raw)
            obj = json.loads(_extract_json_object_text(cleaned))
            out: dict[int, str] = {}
            for entry in obj.get("queries", []):
                if isinstance(entry, dict) and entry.get("block_id") is not None:
                    q = clean_search_query(str(entry.get("q") or ""), max_words=20)
                    if q:
                        out[int(entry["block_id"])] = q
            return out
        except Exception:
            return {}

    def solve_quiz(
        self,
        ocr_items: list[dict[str, Any]],
        image: Image.Image | None = None,
        use_vision: bool = True,
        use_rag: bool = True,
        local_kb: Any = None,
        use_local_rag: bool = True,
        prefer_local_kb: bool = True,
        searxng_url: str = "",
        log_fn: Callable[[str], None] | None = None,
        tier: str = "auto",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Solve a quiz question using OCR lines, LRU cache, routed Vision/Text models, Local KB & Web RAG."""
        cache_key = self._make_cache_key(ocr_items, provider_tag=f"ollama:{self.model}:{tier}")
        if use_cache:
            cached_hit = self._get_cached_answer(cache_key, ocr_items)
            if cached_hit is not None:
                if log_fn:
                    log_fn("Khớp Answer Cache (<5ms) — bỏ qua gọi lại LLM.")
                return cached_hit

        numbered_ocr = "\n".join(
            f"[{item['index']}] {item['text']}" for item in ocr_items
        )

        search_query = ""
        local_results: list[dict[str, Any]] = []
        web_results: list[dict[str, str]] = []
        need_query = bool(use_rag) or (bool(use_local_rag) and local_kb is not None and local_kb.total_chunks > 0)

        if need_query:
            search_query = self.extract_search_query(
                ocr_items=ocr_items,
                image=image,
                use_vision=use_vision,
            )
            if log_fn and search_query:
                log_fn(f"Từ khóa tra cứu: \"{search_query}\"")

        # 1. Local Document Knowledge Base (PDF/TXT/MD/DOCX) — ~2ms offline
        if use_local_rag and local_kb is not None and local_kb.total_chunks > 0 and search_query:
            local_results = local_kb.search(search_query, top_k=3)
            if log_fn:
                log_fn(f"Kho tài liệu nội bộ tìm thấy {len(local_results)} đoạn khớp.")

        local_cutoff = 1.5 if prefer_local_kb else 6.0
        strong_local = bool(local_results and float(local_results[0].get("score", 0.0)) >= local_cutoff)

        # 2. Web Search (skipped when online search is OFF or when Local KB already matched)
        if use_rag and search_query and not strong_local:
            if searxng_url.strip():
                web_results = search_searxng_rag(
                    search_query, searxng_url=searxng_url, max_results=3, log_fn=log_fn
                )
            if not web_results:
                web_results = search_web_rag(search_query, max_results=3, log_fn=log_fn)
            if log_fn:
                log_fn(f"Web RAG thu được {len(web_results)} kết quả đã lọc.")
        elif strong_local and use_rag and log_fn:
            log_fn("Ưu tiên Kho tài liệu nội bộ — bỏ qua tra cứu online.")

        rag_sections: list[str] = []
        if local_results:
            rag_sections.append(
                "TÀI LIỆU ÔN THI NỘI BỘ (ƯU TIÊN CAO):\n"
                + "\n".join(
                    f"- ({idx + 1}) {res['title']}: {res['snippet']}"
                    for idx, res in enumerate(local_results)
                )
            )
        if web_results:
            rag_sections.append(
                "KẾT QUẢ TRA CỨU WEB:\n"
                + "\n".join(
                    f"- ({idx + 1}) {res['title']}: {res['snippet']}"
                    for idx, res in enumerate(web_results)
                )
            )
        rag_block = (
            "\n\n".join(rag_sections)
            if rag_sections
            else "(Không có dữ liệu RAG — hãy tự suy luận chính xác.)"
        )

        prompt = f"""Bạn là trợ lý giải câu hỏi trắc nghiệm VÀ tự luận trên màn hình.
Dưới đây là danh sách các dòng chữ OCR đã đánh số thứ tự [index] (có thể bị thiếu dấu tiếng Việt do OCR) và thông tin tham khảo (tài liệu nội bộ / web).

DANH SÁCH DÒNG OCR:
{numbered_ocr}

NGUỒN THAM KHẢO (RAG):
{rag_block}

YÊU CẦU QUAN TRỌNG:
1. Xác định đây có phải là câu hỏi cần giải không ("is_quiz": true/false). Nếu chỉ là phụ đề video, menu, tiêu đề chung thì đặt "is_quiz": false.
2. Phân loại chính xác "question_type":
   - "single_choice": trắc nghiệm chọn 1 đáp án (nút tròn / A, B, C, D hoặc danh sách lựa chọn).
   - "multi_choice": câu hỏi CHECKBOX / ô vuông chọn NHIỀU đáp án đúng (có thể có A/B/C/D hoặc chỉ có các ô vuông/dòng lựa chọn không ghi chữ cái, ví dụ "chọn tất cả", "chọn các đáp án đúng", "select all that apply").
   - "true_false": câu hỏi Đúng / Sai.
   - "fill_blank": câu hỏi điền từ, điền số, điền chỗ trống (___ hoặc ô input ngắn gọn 1 từ/số/cụm từ).
   - "matching": câu hỏi nối cặp (Cột A <-> Cột B), kéo thả ghép cặp hoặc sắp xếp thứ tự.
   - "essay": câu hỏi TỰ LUẬN viết đoạn văn giải thích.
3. Nếu nhìn ảnh thấy câu hỏi đã có đáp án được tô màu/tích sẵn đủ rồi, đặt "already_answered": true; ngược lại false.
4. Nếu là trắc nghiệm hoặc CHECKBOX:
   - Chọn đáp án đúng nhất dựa trên kiến thức chính xác + ảnh (nếu có) + tài liệu nội bộ + kết quả Web RAG.
   - Với "single_choice": điền "matched_ocr_index" là số [index] của DÒNG ĐÁP ÁN và "matched_ocr_indices": [index].
   - Với "multi_choice" (CHECKBOX chọn nhiều): điền TẤT CẢ các số [index] của từng dòng lựa chọn đúng vào "matched_ocr_indices" (ví dụ [2, 4]), "matched_ocr_index" là phần tử đầu tiên, "answer_letter" liệt kê chữ cái cách nhau dấu phẩy (ví dụ "A, C" hoặc "" nếu không có chữ cái), và "answer_text" chép ngắn gọn các phương án đúng nối bằng " | " (ví dụ "Ý 1 | Ý 3").
   - Tuyệt đối KHÔNG chọn dòng tiêu đề câu hỏi hay nút 'Nộp bài'/'Bắt đầu'/'Tiếp theo'/'Gửi'/'CONTINUE'.
5. Nếu là ĐIỀN CHỖ TRỐNG ("fill_blank"): đặt "answer_text" là ĐÚNG chuỗi/số cần gõ vào ô trống (ngắn gọn, không giải thích thừa) và "matched_ocr_index" là [index] dòng chứa ô trống (nếu thấy, không thì null). Nếu là NỐI CẶP / KÉO THẢ ("matching"): điền "action_pairs": [["vế trái 1", "vế phải 1"], ...] hoặc "ordered_items": ["mục 1", "mục 2", ...]. Nếu là TỰ LUẬN ("essay"): đặt "answer_letter": "", "matched_ocr_index": null, "matched_ocr_indices": [], viết trả lời rõ ý (3-6 câu) trong "answer_text".
6. CHỈ TRẢ VỀ DUY NHẤT 1 KHỐI JSON HỢP LỆ theo đúng cấu trúc sau:
{{
  "is_quiz": true,
  "question_type": "single_choice",
  "already_answered": false,
  "question": "Nội dung câu hỏi đã khôi phục chuẩn dấu tiếng Việt",
  "answer_letter": "A hoặc B/C/D (rỗng nếu không phải trắc nghiệm)",
  "answer_text": "Nội dung chính xác ngắn gọn của đáp án (hoặc từ điền / bài làm tự luận)",
  "matched_ocr_index": 3,
  "matched_ocr_indices": [3],
  "action_pairs": [],
  "ordered_items": [],
  "confidence": "Cao | Trung bình | Thấp",
  "reason": "Giải thích ngắn tối đa 1 câu"
}}"""

        # Multi-model task routing: choose fast_text, vision, or reasoning tier cleanly
        raw_ocr_joined = " ".join(it.get("text", "") for it in ocr_items[:3])
        need_vision_tier = (
            tier == "vision"
            or (
                tier == "auto"
                and use_vision
                and image is not None
                and (not ocr_items or is_ocr_text_garbled(search_query or raw_ocr_joined))
            )
        )
        if tier == "reasoning":
            chosen_model = self.select_model_for_task("reasoning")
            send_vision = bool(use_vision and image is not None)
            ctx_budget = 3072
        elif need_vision_tier and use_vision and image is not None:
            chosen_model = self.select_model_for_task("vision")
            send_vision = True
            ctx_budget = 3072
        else:
            chosen_model = self.select_model_for_task("fast_text") if (self.fast_text_model or tier == "fast_text") else self.model
            send_vision = bool(use_vision and image is not None and tier == "auto" and not self.fast_text_model)
            ctx_budget = 2048 if not send_vision else 3072

        images_payload = (
            [prepare_image_base64(image, max_edge=MAX_VISION_EDGE)]
            if send_vision and image is not None
            else None
        )
        raw_response = self._call_ollama(
            prompt,
            images=images_payload,
            json_mode=True,
            num_predict=450,
            num_ctx=ctx_budget,
            model_override=chosen_model,
        )
        result = parse_json_response(raw_response)

        # Optional auto-escalation to heavier reasoning model on low confidence or essay
        if (
            tier == "auto"
            and self.enable_auto_escalation
            and self.reasoning_model
            and self.reasoning_model != chosen_model
            and (result.get("confidence") == "Thấp" or result.get("question_type") == "essay")
        ):
            if log_fn:
                log_fn(f"Tự động nâng cấp sang model suy luận sâu: {self.reasoning_model}...")
            try:
                esc_raw = self._call_ollama(
                    prompt,
                    images=images_payload,
                    json_mode=True,
                    num_predict=520,
                    num_ctx=3072,
                    model_override=self.reasoning_model,
                )
                esc_res = parse_json_response(esc_raw)
                if esc_res.get("is_quiz"):
                    result = esc_res
                    raw_response = esc_raw
                    chosen_model = self.reasoning_model
            except Exception:
                pass

        target_items: list[dict[str, Any]] = []
        match_method = ""
        if result["is_quiz"] and result["question_type"] != "essay":
            target_items, match_method = resolve_target_ocr_items(ocr_items, result)

        rag_tags: list[str] = []
        if local_results:
            rag_tags.append(f"Tài liệu ({len(local_results)})")
        if web_results:
            rag_tags.append(f"Web ({len(web_results)})")

        result["_search_query"] = search_query
        result["_local_rag_count"] = len(local_results)
        result["_web_rag_count"] = len(web_results)
        result["_rag_count"] = len(local_results) + len(web_results)
        result["_rag_summary"] = " + ".join(rag_tags) if rag_tags else "AI nội bộ"
        result["_local_excerpts"] = [
            {"title": r.get("title", ""), "snippet": r.get("snippet", ""), "score": r.get("score", 0.0)}
            for r in local_results
        ]
        result["_web_excerpts"] = [
            {"title": r.get("title", ""), "snippet": r.get("snippet", "")}
            for r in web_results
        ]
        result["_target_items"] = target_items
        result["_target_item"] = target_items[0] if target_items else None
        result["_match_method"] = match_method
        result["_raw_response"] = raw_response
        result["_model_used"] = chosen_model
        if use_cache:
            self._store_cached_answer(cache_key, result)
        return result

    def solve_lens_screen(
        self,
        ocr_items: list[dict[str, Any]],
        image: Image.Image | None = None,
        custom_instruction: str = "",
        use_vision: bool = True,
        use_rag: bool = True,
        local_kb: Any = None,
        use_local_rag: bool = True,
        prefer_local_kb: bool = True,
        searxng_url: str = "",
        log_fn: Callable[[str], None] | None = None,
        redact_pii_enabled: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Free-form Google Lens-style screen reader: reads any problem/text/image and answers immediately."""
        if not ocr_items and image is None:
            raise ValueError("Không có nội dung chữ hoặc ảnh trên màn hình để đọc.")

        instr = normalize_whitespace(custom_instruction) or (
            "Đọc đề bài, câu hỏi hoặc nội dung chính trên màn hình rồi trả ra đáp án chính xác, ngắn gọn, dễ hiểu nhất."
        )
        can_cache = bool(use_cache and ocr_items and image is None)
        cache_key = self._make_cache_key(ocr_items or [], provider_tag=f"lens:{instr[:80]}")
        if can_cache:
            hit = self._get_cached_answer(cache_key, ocr_items)
            if hit is not None:
                return hit

        ocr_lines = [
            f"[{it.get('index', idx)}] {normalize_whitespace(str(it.get('text', '')))}"
            for idx, it in enumerate(ocr_items or [])
            if normalize_whitespace(str(it.get("text", "")))
        ]
        numbered_ocr = "\n".join(ocr_lines) if ocr_lines else "(Không có chữ OCR rõ — hãy đọc trực tiếp từ ảnh đính kèm)"
        if redact_pii_enabled and ocr_lines:
            numbered_ocr = redact_pii(numbered_ocr)

        search_query = extract_query_from_ocr(ocr_items, max_words=26) if ocr_items else ""
        local_results: list[dict[str, Any]] = []
        web_results: list[dict[str, Any]] = []

        if use_local_rag and local_kb is not None and getattr(local_kb, "total_chunks", 0) > 0 and search_query:
            local_results = local_kb.search(search_query, top_k=3)
            if local_results and log_fn:
                log_fn(f"[Lens • Tài liệu] Tìm thấy {len(local_results)} đoạn tham khảo.")

        skip_web = bool(prefer_local_kb and local_results and float(local_results[0].get("score", 0.0)) >= 1.2)
        if use_rag and not skip_web and search_query and len(search_query.split()) >= 3:
            if searxng_url.strip():
                web_results = search_searxng_rag(search_query, searxng_url=searxng_url, max_results=3, log_fn=log_fn)
            if not web_results:
                web_results = search_web_rag(search_query, max_results=3, log_fn=log_fn)

        rag_lines: list[str] = []
        for idx, hit in enumerate(local_results, 1):
            rag_lines.append(f"[Tài liệu {idx} - {hit.get('title', 'Doc')}] {hit.get('snippet', '')}")
        for idx, hit in enumerate(web_results, 1):
            rag_lines.append(f"[Web {idx} - {hit.get('title', '')}] {hit.get('snippet', '')}")
        rag_block = "\n".join(rag_lines)
        if redact_pii_enabled and rag_block:
            rag_block = redact_pii(rag_block)

        prompt = (
            "Bạn là trợ lý thị giác thông minh giống Google Lens Tự Động.\n"
            f"YÊU CẦU: {instr}\n\n"
            f"CHỮ ĐỌC ĐƯỢC TRÊN MÀN HÌNH:\n{numbered_ocr}\n"
            + (f"\nTHÔNG TIN THAM KHẢO:\n{rag_block}\n" if rag_block else "")
            + "\nQUY TẮC:\n"
            "- Không từ chối hay lọc bỏ; luôn đọc nội dung/câu hỏi/đề bài chính đang hiển thị và đưa ra câu trả lời.\n"
            "- Nếu có lựa chọn A/B/C/D thì nêu rõ chữ cái ở `answer_letter` và nội dung đáp án ở `answer_text`.\n"
            "- Nếu là bài toán, điền từ, dịch thuật, code, câu hỏi mở hay đoạn văn: viết đáp án ngắn gọn, trực diện ở `answer_text`.\n"
            "Trả về JSON hợp lệ theo mẫu:\n"
            '{"question":"Tóm tắt đề/nội dung chính","answer_letter":"","answer_text":"Đáp án chính xác & ngắn gọn","matched_ocr_index":null,"confidence":"Cao | Trung bình | Thấp","reason":"Giải thích ngắn gọn 1-2 câu"}'
        )

        send_vision = bool(use_vision and image is not None)
        if send_vision:
            chosen_model = self.select_model_for_task("vision")
            ctx_budget = 3072
        else:
            chosen_model = self.select_model_for_task("fast_text") if self.fast_text_model else self.model
            ctx_budget = 2560

        images_payload = [prepare_image_base64(image, max_edge=MAX_VISION_EDGE)] if send_vision and image is not None else None
        raw_response = self._call_ollama(
            prompt,
            images=images_payload,
            json_mode=True,
            num_predict=550,
            num_ctx=ctx_budget,
            model_override=chosen_model,
        )
        result = parse_json_response(raw_response)
        if result.get("_parse_error") or not str(result.get("answer_text") or "").strip():
            plain = normalize_whitespace(raw_response)
            result["answer_text"] = plain or "Không đọc được nội dung."
            result["confidence"] = "Trung bình"
            result["_parse_error"] = False

        result["is_quiz"] = True
        result["question_type"] = "lens"
        result["already_answered"] = False
        if not str(result.get("question") or "").strip():
            result["question"] = search_query or "Nội dung trên màn hình (Google Lens)"

        target_items: list[dict[str, Any]] = []
        match_method = ""
        if ocr_items and (result.get("answer_letter") or result.get("answer_text")):
            target_items, match_method = resolve_target_ocr_items(ocr_items, result)

        rag_tags: list[str] = []
        if local_results:
            rag_tags.append(f"Tài liệu ({len(local_results)})")
        if web_results:
            rag_tags.append(f"Web ({len(web_results)})")

        result["_search_query"] = search_query
        result["_local_rag_count"] = len(local_results)
        result["_web_rag_count"] = len(web_results)
        result["_rag_count"] = len(local_results) + len(web_results)
        result["_rag_summary"] = "Google Lens • " + (" + ".join(rag_tags) if rag_tags else chosen_model)
        result["_local_excerpts"] = [
            {"title": r.get("title", ""), "snippet": r.get("snippet", ""), "score": r.get("score", 0.0)}
            for r in local_results
        ]
        result["_web_excerpts"] = [
            {"title": r.get("title", ""), "snippet": r.get("snippet", "")}
            for r in web_results
        ]
        result["_target_items"] = target_items
        result["_target_item"] = target_items[0] if target_items else None
        result["_match_method"] = match_method
        result["_raw_response"] = raw_response
        result["_model_used"] = chosen_model
        if can_cache:
            self._store_cached_answer(cache_key, result)
        return result

    def solve_with_openai_compatible(
        self,
        ocr_items: list[dict[str, Any]],
        image: Image.Image | None = None,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        use_vision: bool = False,
        extra_context: str = "",
        redact_pii_enabled: bool = True,
        use_cache: bool = True,
        lens_mode: bool = False,
        custom_instruction: str = "",
    ) -> dict[str, Any]:
        """Solve a quiz or free-form Lens screen using any OpenAI-compatible chat/completions endpoint."""
        safe_base = validate_http_url(base_url, allow_empty=False)
        eff_model = (model or "gpt-4o-mini").strip()
        mode_tag = f"lens:{custom_instruction[:40]}" if lens_mode else "quiz"
        can_cache = bool(use_cache and ocr_items and not (lens_mode and image is not None))
        cache_key = self._make_cache_key(ocr_items or [], provider_tag=f"oai:{mode_tag}:{safe_base}:{eff_model}")
        if can_cache:
            hit = self._get_cached_answer(cache_key, ocr_items)
            if hit is not None:
                return hit

        lines = "\n".join(
            f"[{it.get('index', i)}] {normalize_whitespace(str(it.get('text', '')))}"
            for i, it in enumerate(ocr_items or [])
            if normalize_whitespace(str(it.get("text", "")))
        )
        if redact_pii_enabled:
            lines = redact_pii(lines)
            extra_context = redact_pii(extra_context)
        ctx = f"\nTÀI LIỆU THAM KHẢO:\n{extra_context.strip()}\n" if extra_context.strip() else ""
        if lens_mode:
            instr = normalize_whitespace(custom_instruction) or (
                "Đọc đề bài / câu hỏi / nội dung chính trên màn hình và trả ra đáp án chính xác, ngắn gọn nhất."
            )
            prompt = (
                f"Trợ lý Google Lens: {instr}\n"
                f"{ctx}\nNỘI DUNG:\n{lines or '(Xem ảnh đính kèm)'}\n\n"
                "Trả về JSON: "
                '{"question":"Tóm tắt đề","answer_letter":"","answer_text":"Đáp án ngắn gọn","matched_ocr_index":null,"confidence":"Cao","reason":"Giải thích ngắn"}'
            )
        else:
            prompt = (
                "Giải chính xác câu hỏi dưới đây trên màn hình.\n"
                f"{ctx}\nNỘI DUNG:\n{lines}\n\n"
                "CHỈ trả về 1 khối JSON hợp lệ:\n"
                '{"is_quiz":true,"question_type":"single_choice|multi_choice|true_false|fill_blank|matching|essay",'
                '"question":"...","answer_letter":"B","answer_letters":["B"],'
                '"answer_text":"...","matched_ocr_index":2,"matched_ocr_indices":[2],"confidence":"Cao","reason":"..."}'
            )
        img_b64 = prepare_image_base64(image, max_edge=MAX_VISION_EDGE) if (use_vision or (lens_mode and not ocr_items)) and image is not None else None
        raw = call_openai_compatible_api(
            prompt=prompt,
            api_key=api_key,
            base_url=safe_base,
            model=eff_model,
            image_b64=img_b64,
        )
        result = parse_json_response(raw)
        if lens_mode:
            if result.get("_parse_error") or not str(result.get("answer_text") or "").strip():
                result["answer_text"] = normalize_whitespace(raw)
                result["confidence"] = "Trung bình"
                result["_parse_error"] = False
            result["is_quiz"] = True
            result["question_type"] = "lens"
        if not result.get("question") and ocr_items:
            result["question"] = extract_query_from_ocr(ocr_items, max_words=24)
        t_items: list[dict[str, Any]] = []
        m_method = ""
        if result.get("is_quiz") and result.get("question_type") != "essay" and ocr_items:
            t_items, m_method = resolve_target_ocr_items(ocr_items, result)
        result["_target_items"] = t_items
        result["_target_item"] = t_items[0] if t_items else None
        result["_match_method"] = m_method
        result["_raw_response"] = raw
        result["_model_used"] = eff_model
        result["_rag_summary"] = ("Google Lens • " if lens_mode else "") + f"OpenAI API ({eff_model})"
        if can_cache:
            self._store_cached_answer(cache_key, result)
        return result

    def match_existing_answer_on_screen(
        self,
        ocr_items: list[dict[str, Any]],
        answer: dict[str, Any],
        image: Image.Image | None = None,
        use_vision: bool = True,
    ) -> tuple[list[dict[str, Any]], str]:
        """Match a previously known answer onto current screen items, escalating to Local AI if needed."""
        if not ocr_items or not answer:
            return [], "Thiếu nội dung màn hình hoặc đáp án."

        ans_letter = str(answer.get("answer_letter") or "").strip()
        ans_text = str(answer.get("answer_text") or "").strip()
        ans_letters = list(answer.get("answer_letters") or [])
        ans_texts = list(answer.get("answer_texts") or [])
        q_type = str(answer.get("question_type") or "single_choice")

        # 1. Fast deterministic matching against current screen items (clear stale indices from older scans)
        probe = {
            "question_type": q_type,
            "answer_letter": ans_letter,
            "answer_letters": ans_letters,
            "answer_text": ans_text,
            "answer_texts": ans_texts,
            "matched_ocr_index": None,
            "matched_ocr_indices": [],
        }
        items, method = resolve_target_ocr_items(ocr_items, probe)
        if items:
            return items, method

        # 2. Ask Local Ollama (Fast Text or Vision) to inspect screen & locate exact clickable option(s)
        safe_lines = "\n".join(
            f"[{it.get('index', i)}] {normalize_whitespace(str(it.get('text', '')))}"
            for i, it in enumerate(ocr_items)
            if normalize_whitespace(str(it.get("text", "")))
            and not is_dangerous_click_target(str(it.get("text", "")))
        )
        if not safe_lines:
            return [], "Không có dòng lựa chọn an toàn nào trên màn hình."

        known_hint = f"{ans_letter + '. ' if ans_letter else ''}{ans_text}".strip()
        if not known_hint:
            return [], "Đáp án hiện tại đang trống."

        prompt = (
            "Người dùng đã có đáp án đúng cho câu hỏi trên màn hình:\n"
            f"ĐÁP ÁN ĐÚNG ĐÃ BIẾT: {known_hint}\n\n"
            "Các dòng chữ/tùy chọn đang hiển thị trên màn hình:\n"
            f"{safe_lines}\n\n"
            "Hãy đối chiếu đáp án đúng với màn hình (và ảnh chụp nếu kèm theo) để chọn CHÍNH XÁC dòng lựa chọn cần click.\n"
            "Không chọn tiêu đề câu hỏi hay nút Nộp bài/Gửi/CONTINUE.\n"
            'CHỈ trả về 1 khối JSON: {"question_type":"'
            + q_type
            + '","answer_letter":"'
            + ans_letter
            + '","answer_text":"'
            + ans_text.replace('"', "'")[:160]
            + '","matched_ocr_indices":[2]}'
        )

        raw_joined = " ".join(it.get("text", "") for it in ocr_items[:4])
        need_vis = bool(use_vision and image is not None and (len(ocr_items) < 3 or is_ocr_text_garbled(raw_joined)))
        chosen_model = self.select_model_for_task("vision" if need_vis else "fast_text")
        imgs = [prepare_image_base64(image, max_edge=MAX_VISION_EDGE)] if need_vis and image is not None else None

        try:
            raw = self._call_ollama(
                prompt,
                images=imgs,
                json_mode=True,
                num_predict=180,
                num_ctx=2048,
                model_override=chosen_model,
            )
            picked = parse_json_response(raw)
            picked["is_quiz"] = True
            if not picked.get("answer_text"):
                picked["answer_text"] = ans_text
            if not picked.get("answer_letter"):
                picked["answer_letter"] = ans_letter
            ai_items, ai_method = resolve_target_ocr_items(ocr_items, picked)
            if ai_items:
                return ai_items, f"Local AI ({chosen_model}) dò màn hình -> {ai_method}"
        except Exception as exc:
            return [], f"Không khớp được & Local AI chưa phản hồi ({exc})"

        return [], "Local AI chưa tìm thấy dòng lựa chọn khớp với đáp án."

    def _score_options_against_snippets(
        self,
        ocr_items: list[dict[str, Any]],
        snippets: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Score scanned option lines directly against retrieved doc/web snippets (0 LLM calls)."""
        doc_blob = strip_vietnamese_accents(
            " ".join(f"{s.get('title', '')} {s.get('snippet', '')}" for s in (snippets or []))
        ).lower()
        doc_tokens = set(re.findall(r"[a-z0-9]{2,}", doc_blob))
        candidates: list[dict[str, Any]] = []
        for it in ocr_items or []:
            raw = normalize_whitespace(str(it.get("text", "")))
            if not raw or is_dangerous_click_target(raw) or is_question_header(raw) or raw.endswith("?"):
                continue
            m = _OPTION_PREFIX_RE.match(raw)
            if not m and len(raw) < 6:
                continue
            body = _strip_option_label(raw)
            body_ascii = strip_vietnamese_accents(body).lower()
            opt_tokens = [t for t in re.findall(r"[a-z0-9]{2,}", body_ascii) if t not in _VN_STOPWORDS]
            overlap = sum(1 for t in opt_tokens if t in doc_tokens)
            score = overlap / float(max(1, len(opt_tokens))) if opt_tokens else 0.0
            if len(body_ascii) >= 6 and body_ascii in doc_blob:
                score += 0.65
            candidates.append(
                {
                    "index": it.get("index"),
                    "letter": m.group(1).upper() if m else "",
                    "text": raw,
                    "score": round(min(1.0, score), 3),
                    "center_x": it.get("center_x"),
                    "center_y": it.get("center_y"),
                    "bbox": it.get("bbox"),
                }
            )
        candidates.sort(key=lambda c: c["score"], reverse=True)
        return candidates

    def quick_lookup_docs(
        self,
        ocr_items: list[dict[str, Any]],
        local_kb: Any,
        top_k: int = 4,
    ) -> dict[str, Any]:
        """Instant offline lookup against Local Knowledge Base (~5-50ms, zero LLM latency)."""
        t0 = time.perf_counter()
        query = extract_query_from_ocr(ocr_items or [], max_words=20)
        excerpts: list[dict[str, Any]] = []
        if local_kb is not None and local_kb.total_chunks > 0 and query:
            excerpts = local_kb.search(query, top_k=top_k)

        scored_opts = self._score_options_against_snippets(ocr_items, excerpts)
        best = scored_opts[0] if scored_opts and scored_opts[0]["score"] > 0.15 else None
        suggested_res: dict[str, Any] | None = None
        if best is not None:
            matched = [it for it in (ocr_items or []) if it.get("index") == best["index"]]
            suggested_res = {
                "is_quiz": True,
                "question_type": "single_choice",
                "already_answered": False,
                "question": query,
                "answer_letter": best["letter"],
                "answer_letters": [best["letter"]] if best["letter"] else [],
                "answer_text": best["text"],
                "answer_texts": [best["text"]],
                "matched_ocr_index": best["index"],
                "matched_ocr_indices": [best["index"]] if best["index"] is not None else [],
                "confidence": "Cao" if best["score"] >= 0.45 else "Trung bình",
                "reason": f"Khớp trực tiếp tài liệu ({excerpts[0].get('source', 'KB')})" if excerpts else "",
                "_target_items": matched,
                "_target_item": matched[0] if matched else None,
                "_match_method": "Tra nhanh Tài liệu",
                "_rag_summary": f"Tài liệu ({len(excerpts)})",
            }
        ms = int(round((time.perf_counter() - t0) * 1000))
        return {
            "mode": "quick_docs",
            "query": query,
            "excerpts": excerpts,
            "options": scored_opts,
            "suggested_option": best,
            "result": suggested_res,
            "elapsed_ms": ms,
        }

    def quick_lookup_search(
        self,
        ocr_items: list[dict[str, Any]],
        searxng_url: str = "",
        max_results: int = 4,
        synthesize: bool = True,
    ) -> dict[str, Any]:
        """Fast Web Search + FlashRank rerank with optional fast-model 1-line synthesis."""
        t0 = time.perf_counter()
        query = extract_query_from_ocr(ocr_items or [], max_words=20)
        excerpts: list[dict[str, str]] = []
        if query:
            if searxng_url.strip():
                excerpts = search_searxng_rag(query, searxng_url=searxng_url, max_results=max_results)
            if not excerpts:
                excerpts = search_web_rag(query, max_results=max_results)

        scored_opts = self._score_options_against_snippets(ocr_items, excerpts)
        best = scored_opts[0] if scored_opts and scored_opts[0]["score"] > 0.15 else None
        result_dict: dict[str, Any] | None = None

        if synthesize and excerpts:
            numbered = "\n".join(f"[{it.get('index', i)}] {it.get('text', '')}" for i, it in enumerate(ocr_items or []))
            rag_lines = "\n".join(f"- {r.get('title', '')}: {r.get('snippet', '')}" for r in excerpts)
            prompt = (
                f"Câu hỏi: {query}\nCác lựa chọn:\n{numbered}\n\nKết quả Search:\n{rag_lines}\n\n"
                'CHỈ trả về JSON: {"is_quiz":true,"question_type":"single_choice","answer_letter":"A",'
                '"answer_text":"...","matched_ocr_index":1,"confidence":"Cao","reason":"Tóm tắt ngắn 1 câu từ Search"}'
            )
            try:
                fast_m = self.select_model_for_task("fast_text")
                raw = self._call_ollama(
                    prompt,
                    images=None,
                    json_mode=True,
                    num_predict=220,
                    num_ctx=2048,
                    model_override=fast_m,
                )
                result_dict = parse_json_response(raw)
                t_items, method = resolve_target_ocr_items(ocr_items or [], result_dict)
                result_dict["_target_items"] = t_items
                result_dict["_target_item"] = t_items[0] if t_items else None
                result_dict["_match_method"] = method
                result_dict["_rag_summary"] = f"Web Search ({len(excerpts)})"
                result_dict["_model_used"] = fast_m
            except Exception:
                result_dict = None

        if result_dict is None and best is not None:
            matched = [it for it in (ocr_items or []) if it.get("index") == best["index"]]
            result_dict = {
                "is_quiz": True,
                "question_type": "single_choice",
                "already_answered": False,
                "question": query,
                "answer_letter": best["letter"],
                "answer_letters": [best["letter"]] if best["letter"] else [],
                "answer_text": best["text"],
                "answer_texts": [best["text"]],
                "matched_ocr_index": best["index"],
                "matched_ocr_indices": [best["index"]] if best["index"] is not None else [],
                "confidence": "Trung bình",
                "reason": excerpts[0].get("snippet", "")[:180] if excerpts else "",
                "_target_items": matched,
                "_target_item": matched[0] if matched else None,
                "_match_method": "Khớp kết quả Search",
                "_rag_summary": f"Web Search ({len(excerpts)})",
            }

        ms = int(round((time.perf_counter() - t0) * 1000))
        return {
            "mode": "quick_web",
            "query": query,
            "excerpts": excerpts,
            "options": scored_opts,
            "suggested_option": best,
            "result": result_dict,
            "elapsed_ms": ms,
        }

    def solve_quiz_batch(
        self,
        blocks: list[Any],
        full_image: Image.Image | None = None,
        use_vision: bool = True,
        use_rag: bool = True,
        local_kb: Any = None,
        use_local_rag: bool = True,
        prefer_local_kb: bool = True,
        searxng_url: str = "",
        log_fn: Callable[[str], None] | None = None,
        on_chunk_ready: Callable[[list[Any], dict[int, dict[str, Any]]], None] | None = None,
        stop_event: Any = None,
    ) -> dict[int, dict[str, Any]]:
        """Pipelined 2-stage solver: prefetches RAG for next micro-batch while GPU solves & clicks overlap."""
        if not blocks:
            return {}

        if len(blocks) == 1:
            blk = blocks[0]
            single = self.solve_quiz(
                ocr_items=blk.items,
                image=full_image,
                use_vision=use_vision,
                use_rag=use_rag,
                local_kb=local_kb,
                use_local_rag=use_local_rag,
                prefer_local_kb=prefer_local_kb,
                searxng_url=searxng_url,
                log_fn=log_fn,
            )
            single["block_id"] = blk.block_id
            chunk_map = {blk.block_id: single}
            if on_chunk_ready is not None:
                on_chunk_ready([blk], chunk_map)
            return chunk_map

        # Step 0: If OCR garbled Vietnamese text on any block, restore clean queries in 1 fast Vision call
        vision_queries: dict[int, str] = {}
        raw_ocr_queries = {blk.block_id: extract_query_from_ocr(blk.items, max_words=18) for blk in blocks}
        do_rag = bool(use_rag) or (bool(use_local_rag) and local_kb is not None and local_kb.total_chunks > 0)
        if (
            use_vision
            and full_image is not None
            and do_rag
            and any(is_ocr_text_garbled(q) for q in raw_ocr_queries.values())
        ):
            if log_fn:
                log_fn("Phát hiện OCR mất dấu tiếng Việt — dùng Vision khôi phục câu hỏi chuẩn để tìm kiếm chính xác...")
            vision_queries = self._restore_queries_from_vision_batch(blocks, full_image)

        def _fetch_rag_for_block(blk: Any) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]]:
            query = vision_queries.get(blk.block_id) or raw_ocr_queries.get(blk.block_id, "")
            loc_res: list[dict[str, Any]] = []
            web_res: list[dict[str, str]] = []
            if use_local_rag and local_kb is not None and local_kb.total_chunks > 0 and query:
                loc_res = local_kb.search(query, top_k=2)

            local_cutoff = 1.5 if prefer_local_kb else 6.0
            strong_local = bool(loc_res and float(loc_res[0].get("score", 0.0)) >= local_cutoff)
            if use_rag and query and not strong_local:
                if searxng_url.strip():
                    web_res = search_searxng_rag(query, searxng_url=searxng_url, max_results=3)
                if not web_res:
                    web_res = search_web_rag(query, max_results=3)
            return query, loc_res, web_res

        images_payload = (
            [prepare_image_base64(full_image, max_edge=MAX_VISION_EDGE)]
            if use_vision and full_image is not None
            else None
        )

        chunk_size = 3
        chunks = [blocks[i : i + chunk_size] for i in range(0, len(blocks), chunk_size)]

        # Step 1: Launch non-blocking RAG prefetch futures for ALL blocks upfront so Chunk 2 searches
        # while GPU is already solving Chunk 1!
        rag_pool = ThreadPoolExecutor(max_workers=min(4, len(blocks))) if do_rag else None
        rag_futures: dict[int, Future[tuple[str, list[dict[str, Any]], list[dict[str, str]]]]] = {}
        if rag_pool is not None:
            if log_fn:
                log_fn(f"Khởi chạy tra cứu RAG cuốn chiếu cho {len(blocks)} câu hỏi...")
            for blk in blocks:
                rag_futures[blk.block_id] = rag_pool.submit(_fetch_rag_for_block, blk)

        def _solve_one_chunk(chunk: list[Any]) -> dict[int, dict[str, Any]]:
            rag_by_block: dict[int, tuple[str, list[dict[str, Any]], list[dict[str, str]]]] = {}
            for blk in chunk:
                fut = rag_futures.get(blk.block_id)
                if fut is not None:
                    try:
                        rag_by_block[blk.block_id] = fut.result()
                    except Exception:
                        rag_by_block[blk.block_id] = (raw_ocr_queries.get(blk.block_id, ""), [], [])
                else:
                    rag_by_block[blk.block_id] = ("", [], [])

            sections: list[str] = []
            for blk in chunk:
                lines_str = "\n".join(f"  [{it['index']}] {it['text']}" for it in blk.items)
                v_q, loc_res, web_res = rag_by_block.get(blk.block_id, ("", [], []))
                rag_lines: list[str] = []
                for r in loc_res:
                    rag_lines.append(f"  * {r['title']}: {r['snippet'][:220]}")
                for r in web_res:
                    rag_lines.append(f"  * [Web] {r['title']}: {r['snippet'][:210]}")
                rag_text = "\n".join(rag_lines) if rag_lines else "  (Không có — tự suy luận kỹ)"
                q_hint = f"\nCÂU HỎI CHUẨN: {v_q}" if v_q else ""
                sections.append(
                    f"=== BLOCK block_id={blk.block_id} ({blk.header_text}) ==={q_hint}\n"
                    f"OCR:\n{lines_str}\n"
                    f"THAM KHẢO:\n{rag_text}"
                )

            blocks_payload = "\n\n".join(sections)
            prompt = f"""Bạn là chuyên gia giải trắc nghiệm / tự luận chính xác cao.
Dưới đây là {len(chunk)} khối câu hỏi (mỗi khối có block_id và danh sách dòng OCR [index] riêng) kèm dữ liệu tham khảo RAG.

{blocks_payload}

YÊU CẦU:
1. Giải TẤT CẢ {len(chunk)} khối câu hỏi trên trong MỘT LẦN trả lời JSON duy nhất.
2. Với mỗi block_id:
   - Suy nghĩ cẩn thận theo kiến thức chuẩn và tài liệu THAM KHẢO trước khi chốt chữ cái đáp án.
   - matched_ocr_index là số [index] DÒNG ĐÁP ÁN nằm TRONG chính block đó; nếu là CHECKBOX nhiều đáp án ("question_type": "multi_choice") hãy điền TẤT CẢ các [index] đúng vào "matched_ocr_indices" (ví dụ [2, 4]) và nối các phương án đúng bằng " | " trong "answer_text" (KHÔNG chọn tiêu đề câu hỏi hay nút 'Nộp bài'/'Bắt đầu'/'Tiếp theo'/'Gửi').
   - "answer_text" với chọn đáp án CHỈ chép nguyên văn NGẮN GỌN phương án đó (KHÔNG viết giải thích vào đây).
   - Nếu là điền chỗ trống: đặt "question_type": "fill_blank", "answer_text" chỉ chứa ĐÚNG từ/số cần điền. Nếu là nối cặp / sắp xếp: đặt "question_type": "matching", điền "action_pairs": [["A1","B1"], ...]. Nếu là tự luận: đặt "question_type": "essay", "matched_ocr_index": null, "answer_letter": "" và viết đáp án ngắn gọn vào "answer_text".
   - Nếu trên ảnh thấy câu đó đã tích chọn sẵn, đặt "already_answered": true.
3. CHỈ TRẢ VỀ DUY NHẤT 1 KHỐI JSON HỢP LỆ theo mẫu:
{{
  "answers": [
    {{
      "block_id": 1,
      "is_quiz": true,
      "question_type": "single_choice",
      "already_answered": false,
      "question": "Nội dung câu hỏi chuẩn dấu",
      "answer_letter": "A",
      "answer_text": "Nội dung ngắn gọn của đáp án",
      "matched_ocr_index": 2,
      "matched_ocr_indices": [2],
      "confidence": "Cao | Trung bình | Thấp",
      "reason": "Giải thích ngắn tối đa 1 câu"
    }}
  ]
}}"""

            if log_fn:
                log_fn(f"Gửi 1 yêu cầu AI gộp giải {len(chunk)} câu ({', '.join(b.header_text for b in chunk)})...")
            raw_response = self._call_ollama(
                prompt,
                images=images_payload,
                json_mode=True,
                num_predict=180 * len(chunk),
                num_ctx=4096,
            )
            parsed_map = parse_batch_json_response(raw_response)

            chunk_results: dict[int, dict[str, Any]] = {}
            for blk in chunk:
                entry = parsed_map.get(blk.block_id)
                if entry is None:
                    if log_fn:
                        log_fn(f"[{blk.header_text}] Thiếu trong phản hồi gộp — giải bổ sung riêng...")
                    entry = self.solve_quiz(
                        ocr_items=blk.items,
                        image=full_image,
                        use_vision=False,
                        use_rag=False,
                        local_kb=local_kb,
                        use_local_rag=use_local_rag,
                    )
                    entry["block_id"] = blk.block_id
                    chunk_results[blk.block_id] = entry
                    continue

                target_items: list[dict[str, Any]] = []
                match_method = ""
                if entry["is_quiz"] and entry["question_type"] != "essay":
                    target_items, match_method = resolve_target_ocr_items(blk.items, entry)

                query, loc_res, web_res = rag_by_block.get(blk.block_id, ("", [], []))
                rag_tags: list[str] = []
                if loc_res:
                    rag_tags.append(f"Tài liệu ({len(loc_res)})")
                if web_res:
                    rag_tags.append(f"Web ({len(web_res)})")

                entry["_search_query"] = query
                entry["_local_rag_count"] = len(loc_res)
                entry["_web_rag_count"] = len(web_res)
                entry["_rag_count"] = len(loc_res) + len(web_res)
                entry["_rag_summary"] = " + ".join(rag_tags) if rag_tags else "AI gộp"
                entry["_local_excerpts"] = [
                    {"title": r.get("title", ""), "snippet": r.get("snippet", ""), "score": r.get("score", 0.0)}
                    for r in loc_res
                ]
                entry["_web_excerpts"] = [
                    {"title": r.get("title", ""), "snippet": r.get("snippet", "")}
                    for r in web_res
                ]
                entry["_target_items"] = target_items
                entry["_target_item"] = target_items[0] if target_items else None
                entry["_match_method"] = match_method
                entry["_raw_response"] = raw_response
                chunk_results[blk.block_id] = entry

            return chunk_results

        # Step 2: Single-slot GPU pipeline (respects OLLAMA_NUM_PARALLEL=1) overlapping
        # clicking of Chunk N with Ollama inference of Chunk N+1!
        results: dict[int, dict[str, Any]] = {}
        llm_pool = ThreadPoolExecutor(max_workers=1)
        try:
            cur_future: Future[dict[int, dict[str, Any]]] | None = llm_pool.submit(_solve_one_chunk, chunks[0])
            for ci, chunk in enumerate(chunks):
                if cur_future is None:
                    break
                chunk_res = cur_future.result()
                results.update(chunk_res)

                next_future: Future[dict[int, dict[str, Any]]] | None = None
                if ci + 1 < len(chunks) and not (stop_event is not None and stop_event.is_set()):
                    next_future = llm_pool.submit(_solve_one_chunk, chunks[ci + 1])

                if on_chunk_ready is not None:
                    on_chunk_ready(chunk, chunk_res)

                if stop_event is not None and stop_event.is_set():
                    if next_future is not None:
                        next_future.cancel()
                    break
                cur_future = next_future
        finally:
            llm_pool.shutdown(wait=False, cancel_futures=True)
            if rag_pool is not None:
                rag_pool.shutdown(wait=False, cancel_futures=True)

        return results
