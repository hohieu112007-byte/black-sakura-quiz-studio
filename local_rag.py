"""Fast offline Local Document RAG (PDF via PyMuPDF, TXT, MD, DOCX) with cached BM25Okapi search."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

from ocr_engine import normalize_whitespace, strip_vietnamese_accents
from security_utils import safe_read_zip_member

try:
    from rank_bm25 import BM25Okapi as _BM25Okapi
except Exception:
    _BM25Okapi = None

_APP_ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DEFAULT_KB_PATH = _APP_ROOT / "knowledge_base" / "index.json"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _tokenize_vietnamese(text: str) -> list[str]:
    """Tokenize into accent-stripped unigrams + bigrams for robust Vietnamese OCR matching."""
    ascii_lower = strip_vietnamese_accents(text or "").lower()
    words = _TOKEN_RE.findall(ascii_lower)
    if len(words) <= 1:
        return words
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def _read_docx_text(path: Path) -> str:
    """Extract plain text from a .docx file with Zip Bomb & XXE guards."""
    xml_bytes = safe_read_zip_member(path, "word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
            if texts:
                paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def extract_document_text(path: Path, ocr_engine: Any = None) -> str:
    """Read text from PDF (PyMuPDF + optional OCR fallback for scanned pages), TXT, MD, or DOCX."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        import fitz  # PyMuPDF
        from PIL import Image

        parts: list[str] = []
        with fitz.open(str(path)) as doc:
            for page in doc:
                txt = (page.get_text("text") or "").strip()
                if len(txt) < 20 and ocr_engine is not None:
                    try:
                        pix = page.get_pixmap(dpi=150)
                        im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        _items, ocr_txt = ocr_engine.scan_image(im)
                        if ocr_txt and ocr_txt.strip():
                            txt = ocr_txt.strip()
                    except Exception:
                        pass
                if txt:
                    parts.append(txt)
        return "\n\n".join(parts)

    if ext in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="ignore")

    if ext == ".docx":
        return _read_docx_text(path)

    raise ValueError(f"Định dạng chưa hỗ trợ: {ext} (hỗ trợ PDF, TXT, MD, DOCX).")


def chunk_text(text: str, chunk_size: int = 520, overlap: int = 80) -> list[str]:
    """Split text into overlapping readable chunks."""
    paragraphs = [normalize_whitespace(p) for p in re.split(r"\n{2,}", text or "") if p.strip()]
    chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                chunks.append(buffer.strip())
                buffer = ""
            start = 0
            while start < len(para):
                end = min(len(para), start + chunk_size)
                piece = para[start:end].strip()
                if len(piece) >= 20:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start = max(start + 1, end - overlap)
            continue

        if buffer and len(buffer) + len(para) + 1 > chunk_size:
            chunks.append(buffer.strip())
            tail = buffer[-overlap:].strip() if overlap > 0 else ""
            buffer = f"{tail} {para}".strip() if tail else para
        else:
            buffer = f"{buffer}\n{para}".strip() if buffer else para

    if buffer and len(buffer.strip()) >= 20:
        chunks.append(buffer.strip())

    return chunks


class LocalKnowledgeBase:
    """Lightweight persistent local document RAG using cached accent-insensitive BM25Okapi."""

    def __init__(self, index_path: Path = DEFAULT_KB_PATH) -> None:
        self.index_path = Path(index_path)
        self.meta_path = self.index_path.with_name("meta.json")
        self.chunks: list[dict[str, Any]] = []
        self.disabled_sources: set[str] = set()
        self._doc_tokens: list[list[str]] = []
        self._doc_ascii: list[str] = []
        self._bm25: Any = None
        self._load()

    def _rebuild_bm25(self) -> None:
        self._doc_tokens = [_tokenize_vietnamese(c["text"]) for c in self.chunks]
        self._doc_ascii = [strip_vietnamese_accents(c["text"]).lower() for c in self.chunks]
        if _BM25Okapi is not None and self._doc_tokens:
            try:
                self._bm25 = _BM25Okapi(self._doc_tokens)
            except Exception:
                self._bm25 = None
        else:
            self._bm25 = None

    def _load(self) -> None:
        if not self.index_path.exists():
            self.chunks = []
            self._rebuild_bm25()
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self.chunks = [c for c in raw if isinstance(c, dict) and c.get("text")]
        except Exception:
            self.chunks = []
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.disabled_sources = set(str(s) for s in (meta.get("disabled_sources") or []))
            except Exception:
                self.disabled_sources = set()
        self._rebuild_bm25()

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self.chunks, ensure_ascii=False),
            encoding="utf-8",
        )
        self.meta_path.write_text(
            json.dumps({"disabled_sources": sorted(self.disabled_sources)}, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_file(self, file_path: str | Path, ocr_engine: Any = None) -> tuple[str, int]:
        """Extract, chunk, and index a document file. Replaces existing chunks from same file."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp: {path}")

        source_name = path.name
        raw_text = extract_document_text(path, ocr_engine=ocr_engine)
        pieces = chunk_text(raw_text)

        self.chunks = [c for c in self.chunks if c.get("source") != source_name]
        self.disabled_sources.discard(source_name)
        for idx, piece in enumerate(pieces):
            self.chunks.append(
                {
                    "source": source_name,
                    "chunk_id": idx,
                    "text": piece,
                }
            )
        self._rebuild_bm25()
        self._save()
        return source_name, len(pieces)

    def add_folder(self, folder_path: str | Path) -> list[tuple[str, int]]:
        """Recursively index all supported documents inside a folder."""
        root = Path(folder_path)
        added: list[tuple[str, int]] = []
        if not root.exists():
            return added
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    added.append(self.add_file(p))
                except Exception:
                    continue
        return added

    def list_sources(self) -> list[tuple[str, int]]:
        """Return list of (source_filename, chunk_count)."""
        counts = Counter(c.get("source", "unknown") for c in self.chunks)
        return sorted(counts.items())

    def list_sources_detailed(self) -> list[dict[str, Any]]:
        """Return list of per-source metadata with enabled state."""
        return [
            {"source": s, "chunks": cnt, "enabled": s not in self.disabled_sources}
            for s, cnt in self.list_sources()
        ]

    def set_source_enabled(self, source_name: str, enabled: bool) -> bool:
        sources = {s for s, _ in self.list_sources()}
        if source_name not in sources:
            return False
        if enabled:
            self.disabled_sources.discard(source_name)
        else:
            self.disabled_sources.add(source_name)
        self._save()
        return True

    def remove_source(self, source_name: str) -> bool:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.get("source") != source_name]
        self.disabled_sources.discard(source_name)
        if len(self.chunks) == before:
            return False
        self._rebuild_bm25()
        self._save()
        return True

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    def clear(self) -> None:
        self.chunks = []
        self.disabled_sources.clear()
        self._rebuild_bm25()
        self._save()

    def _score_python_bm25(self, q_tokens: list[str]) -> list[float]:
        n_docs = len(self._doc_tokens)
        avgdl = sum(len(t) for t in self._doc_tokens) / max(1, n_docs)
        q_unique = set(q_tokens)
        df: dict[str, int] = {tok: 0 for tok in q_unique}
        for toks in self._doc_tokens:
            tok_set = set(toks)
            for tok in q_unique:
                if tok in tok_set:
                    df[tok] += 1

        k1 = 1.5
        b = 0.75
        scores: list[float] = []
        for toks in self._doc_tokens:
            if not toks:
                scores.append(0.0)
                continue
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for tok in q_tokens:
                freq = tf.get(tok, 0)
                if freq <= 0:
                    continue
                idf = math.log((n_docs - df[tok] + 0.5) / (df[tok] + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                score += idf * (freq * (k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 3, use_rerank: bool = True) -> list[dict[str, Any]]:
        """Retrieve top_k relevant chunks via cached BM25Okapi + optional FlashRank semantic rerank."""
        if not self.chunks:
            return []
        q_tokens = _tokenize_vietnamese(query)
        if not q_tokens:
            return []

        if len(self._doc_tokens) != len(self.chunks):
            self._rebuild_bm25()

        q_ascii = strip_vietnamese_accents(normalize_whitespace(query)).lower()
        q_tok_set = set(q_tokens)

        if self._bm25 is not None:
            raw_scores = [float(s) for s in self._bm25.get_scores(q_tokens)]
        else:
            raw_scores = self._score_python_bm25(q_tokens)

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, (chunk, base_score) in enumerate(zip(self.chunks, raw_scores)):
            if chunk.get("source") in self.disabled_sources:
                continue
            toks = self._doc_tokens[idx]
            if not toks:
                continue
            overlap_cnt = len(q_tok_set.intersection(toks))
            if overlap_cnt == 0:
                continue
            # Ensure tiny corpora (1-2 chunks where standard BM25Okapi IDF can be <=0) still score cleanly.
            score = base_score if base_score > 0.0 else (0.5 * overlap_cnt)
            if len(q_ascii) >= 12 and q_ascii in self._doc_ascii[idx]:
                score *= 1.45
            scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        pool_limit = max(top_k * 3, 10)
        top_pool = scored[:pool_limit]

        # Optional FlashRank ONNX semantic rerank on top BM25 candidates
        if use_rerank and len(top_pool) > 1:
            try:
                from ai_solver import _get_flashrank_ranker
                from flashrank import RerankRequest

                ranker = _get_flashrank_ranker()
                if ranker is not None:
                    passages = [
                        {"id": i, "text": ch["text"][:450], "meta": {"bm25": sc, "chunk": ch}}
                        for i, (sc, ch) in enumerate(top_pool)
                    ]
                    reranked = ranker.rerank(RerankRequest(query=query, passages=passages))
                    max_bm25 = max((sc for sc, _ in top_pool), default=1.0) or 1.0
                    blended: list[tuple[float, dict[str, Any]]] = []
                    for item in reranked:
                        bm = float(item["meta"]["bm25"]) / max_bm25
                        fr = float(item.get("score", 0.0))
                        ch = item["meta"]["chunk"]
                        blended.append((0.45 * bm + 0.55 * fr, ch))
                    blended.sort(key=lambda pair: pair[0], reverse=True)
                    top_pool = blended
            except Exception:
                pass

        results: list[dict[str, Any]] = []
        for score, chunk in top_pool[:top_k]:
            snippet = chunk["text"]
            if len(snippet) > 360:
                snippet = snippet[:357] + "..."
            results.append(
                {
                    "title": f"[Tài liệu] {chunk['source']}",
                    "snippet": snippet,
                    "source": chunk["source"],
                    "score": round(score, 3),
                }
            )
        return results
