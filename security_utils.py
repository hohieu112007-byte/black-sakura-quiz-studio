"""Security primitives: DPAPI secret encryption, session tokens, Origin/Host/URL/Hotkey/Zip/PII guards."""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import hmac
from pathlib import Path
import re
import secrets
import sys
from urllib.parse import urlparse
import zipfile

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DOCX_XML_BYTES = 20 * 1024 * 1024

_DPAPI_PREFIX = "dpapi:"
_CRYPTPROTECT_UI_FORBIDDEN = 0x1

DANGEROUS_HOTKEY_COMBOS = frozenset(
    {
        "win+r",
        "win+x",
        "win+l",
        "alt+f4",
        "ctrl+alt+del",
        "ctrl+alt+delete",
        "ctrl+shift+esc",
        "cmd+q",
        "super+r",
    }
)

_ALLOWED_SINGLE_KEY_RE = re.compile(r"^[a-z0-9_]{1,20}$")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_SECRET_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_STUDENT_ID_RE = re.compile(
    r"(?i)(\b(?:mssv|ma\s*sv|mã\s*sv|student\s*id|ma\s*hoc\s*vien|mã\s*học\s*viên)\b\s*[:#\-]?\s*)([A-Za-z0-9_-]{4,20})"
)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)(?:[\s.\-]?\d){8,10}(?!\d)")


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


def _make_blob(raw_bytes: bytes) -> tuple[_DATA_BLOB, ctypes.Array[ctypes.c_ubyte]]:
    buf = (ctypes.c_ubyte * len(raw_bytes)).from_buffer_copy(raw_bytes)
    blob = _DATA_BLOB(cbData=len(raw_bytes), pbData=ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    return blob, buf


def encrypt_secret(plain: str) -> str:
    """Encrypt secret string with Windows DPAPI (falls back safely if unavailable)."""
    txt = str(plain or "")
    if not txt:
        return ""
    if txt.startswith(_DPAPI_PREFIX):
        return txt
    if sys.platform != "win32":
        return txt
    try:
        raw = txt.encode("utf-8")
        in_blob, _buf_ref = _make_blob(raw)
        out_blob = _DATA_BLOB()
        ok = ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            None,
            None,
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            return txt
        try:
            enc_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return _DPAPI_PREFIX + base64.b64encode(enc_bytes).decode("ascii")
        finally:
            if out_blob.pbData:
                ctypes.windll.kernel32.LocalFree(out_blob.pbData)
    except Exception:
        return txt


def decrypt_secret(stored: str) -> str:
    """Decrypt DPAPI-protected secret (transparently returns legacy plaintext values)."""
    txt = str(stored or "")
    if not txt:
        return ""
    if not txt.startswith(_DPAPI_PREFIX):
        return txt
    if sys.platform != "win32":
        return ""
    b64 = txt[len(_DPAPI_PREFIX) :]
    try:
        enc_bytes = base64.b64decode(b64)
        in_blob, _buf_ref = _make_blob(enc_bytes)
        out_blob = _DATA_BLOB()
        ok = ctypes.windll.crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            None,
            None,
            None,
            _CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            return ""
        try:
            plain_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return plain_bytes.decode("utf-8")
        finally:
            if out_blob.pbData:
                ctypes.windll.kernel32.LocalFree(out_blob.pbData)
    except Exception:
        return ""


def mask_secret(plain: str) -> str:
    """Return UI-safe masked representation of an API key."""
    txt = str(plain or "").strip()
    if not txt:
        return ""
    if len(txt) >= 10:
        return f"{txt[:3]}••••{txt[-4:]}"
    return "••••"


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


def verify_token(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(str(provided), str(expected))


def _strip_host_port(host_header: str) -> tuple[str, str]:
    raw = (host_header or "").strip().lower()
    if not raw:
        return "", ""
    if raw.startswith("["):
        end_br = raw.find("]")
        if end_br != -1:
            host = raw[: end_br + 1]
            rest = raw[end_br + 1 :]
            port = rest[1:] if rest.startswith(":") else ""
            return host, port
    if ":" in raw:
        host, port = raw.rsplit(":", 1)
        return host, port
    return raw, ""


def is_allowed_loopback_host(host: str, allow_testserver: bool = False) -> bool:
    hostname, _port = _strip_host_port(host)
    if hostname in ("127.0.0.1", "localhost", "[::1]", "::1"):
        return True
    if allow_testserver and hostname == "testserver":
        return True
    return False


def is_allowed_origin(origin: str, expected_host: str = "") -> bool:
    raw = (origin or "").strip()
    if not raw:
        return True
    try:
        parsed = urlparse(raw)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host_only = (parsed.hostname or "").lower()
    if host_only not in ("127.0.0.1", "localhost", "::1"):
        return False
    if expected_host:
        _exp_host, exp_port = _strip_host_port(expected_host)
        orig_port = str(parsed.port or "")
        if exp_port and orig_port and exp_port != orig_port:
            return False
    return True


def validate_http_url(url: str, allow_empty: bool = True) -> str:
    """Validate URL uses http/https with valid host and no control characters."""
    cleaned = (url or "").strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError("URL không được để trống.")
    if any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("URL chứa ký tự điều khiển không hợp lệ.")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"URL không hợp lệ (chỉ chấp nhận http/https): {cleaned}")
    return cleaned.rstrip("/")


def sanitize_hotkeys(raw_keys: str) -> list[str]:
    """Validate keyboard shortcut tokens and reject OS-destructive combinations."""
    parts = [p.strip().lower() for p in (raw_keys or "").split("+") if p.strip()]
    if not parts:
        raise ValueError("Tổ hợp phím không được để trống.")
    alias_map = {
        "windows": "win",
        "winleft": "win",
        "winright": "win",
        "lwin": "win",
        "rwin": "win",
        "control": "ctrl",
        "return": "enter",
    }
    norm_parts = [alias_map.get(p, p) for p in parts]
    for tok in norm_parts:
        if not _ALLOWED_SINGLE_KEY_RE.match(tok):
            raise ValueError(f"Tên phím không hợp lệ: '{tok}'.")
    combo = "+".join(norm_parts)
    if combo in DANGEROUS_HOTKEY_COMBOS:
        raise ValueError(f"Tổ hợp phím '{combo}' bị chặn vì lý do an toàn hệ thống.")
    return norm_parts


def redact_pii(text: str) -> str:
    """Mask emails, phone numbers, labeled student IDs, and API secret tokens."""
    out = str(text or "")
    if not out:
        return ""
    out = _API_SECRET_RE.sub("[SECRET]", out)
    out = _EMAIL_RE.sub("[EMAIL]", out)
    out = _STUDENT_ID_RE.sub(r"\1[ID]", out)
    out = _PHONE_RE.sub("[PHONE]", out)
    return out


def validate_upload_size(raw_bytes: bytes, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
    if len(raw_bytes) > max_bytes:
        mb = round(max_bytes / (1024 * 1024), 1)
        raise ValueError(f"Tệp tải lên vượt quá giới hạn an toàn ({mb} MB).")


def safe_read_zip_member(
    zip_path: Path,
    member_name: str,
    max_bytes: int = MAX_DOCX_XML_BYTES,
) -> bytes:
    """Safely read a ZIP entry enforcing size bounds and blocking XML DOCTYPE/ENTITY expansion."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        info = zf.getinfo(member_name)
        if info.file_size > max_bytes:
            raise ValueError(f"Nội dung '{member_name}' vượt quá giới hạn giải nén ({max_bytes} bytes).")
        with zf.open(info, "r") as stream:
            data = stream.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"Dữ liệu giải nén '{member_name}' vượt quá giới hạn an toàn.")
    head_sample = data[:4096].upper()
    if b"<!DOCTYPE" in head_sample or b"<!ENTITY" in head_sample:
        raise ValueError("Phát hiện khai báo XML DOCTYPE/ENTITY không an toàn trong tệp.")
    return data
