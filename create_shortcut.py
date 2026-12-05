"""Generate minimalist Black & White app icon (.ico) and create a Windows Desktop shortcut (.lnk)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR / "assets"
DEFAULT_ICON_PATH = ASSETS_DIR / "app_icon.ico"
DEFAULT_DESKTOP_ICON_PATH = ASSETS_DIR / "app_icon_desktop_bw.ico"
DEFAULT_PREVIEW_PATH = ASSETS_DIR / "app_icon_preview.png"
DEFAULT_SHORTCUT_NAME = "Visual Quiz Assistant.lnk"


def generate_app_icon(icon_path: Path = DEFAULT_ICON_PATH) -> Path:
    """Create a 4x supersampled ultra-clean Black & White multi-resolution .ico icon."""
    icon_path = Path(icon_path)
    icon_path.parent.mkdir(parents=True, exist_ok=True)

    hi = 1024
    canvas = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    pure_black = (10, 10, 12, 255)   # #0A0A0C solid crisp ink black
    pure_white = (255, 255, 255, 255)

    pad = 52
    radius = 228

    # 1. Pure solid black rounded squircle base with crisp white inner frame
    draw.rounded_rectangle(
        [pad, pad, hi - pad, hi - pad],
        radius=radius,
        fill=pure_black,
        outline=pure_white,
        width=28,
    )
    draw.rounded_rectangle(
        [pad + 26, pad + 26, hi - pad - 26, hi - pad - 26],
        radius=radius - 26,
        outline=pure_white,
        width=18,
    )

    # 2. Sharp pure-white corner viewfinder brackets (clean crisp rectangles)
    bx1, by1, bx2, by2 = 190, 190, hi - 190, hi - 190
    arm = 96
    bw = 36
    # Top-left
    draw.rectangle([bx1, by1, bx1 + arm, by1 + bw], fill=pure_white)
    draw.rectangle([bx1, by1, bx1 + bw, by1 + arm], fill=pure_white)
    # Top-right
    draw.rectangle([bx2 - arm, by1, bx2, by1 + bw], fill=pure_white)
    draw.rectangle([bx2 - bw, by1, bx2, by1 + arm], fill=pure_white)
    # Bottom-left
    draw.rectangle([bx1, by2 - bw, bx1 + arm, by2], fill=pure_white)
    draw.rectangle([bx1, by2 - arm, bx1 + bw, by2], fill=pure_white)
    # Bottom-right
    draw.rectangle([bx2 - arm, by2 - bw, bx2, by2], fill=pure_white)
    draw.rectangle([bx2 - bw, by2 - arm, bx2, by2], fill=pure_white)

    # 3. Bold pure-white lightning bolt center mark (zero color tint, high contrast)
    bolt_pts = [
        (560, 205),
        (345, 535),
        (488, 535),
        (422, 820),
        (692, 468),
        (542, 468),
    ]
    draw.polygon(bolt_pts, fill=pure_white)
    draw.line(bolt_pts + [bolt_pts[0]], fill=pure_white, width=18, joint="curve")

    # Sharp black inner slash detail inside the white bolt
    draw.line([(536, 295), (425, 472)], fill=pure_black, width=22)

    out_256 = canvas.resize((256, 256), Image.Resampling.LANCZOS)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    out_256.save(icon_path, format="ICO", sizes=sizes)

    if icon_path.resolve() == DEFAULT_ICON_PATH.resolve():
        try:
            out_256.save(DEFAULT_DESKTOP_ICON_PATH, format="ICO", sizes=sizes)
            out_256.save(DEFAULT_PREVIEW_PATH, format="PNG")
        except Exception:
            pass

    return icon_path


def get_desktop_dir() -> Path:
    """Resolve the real Windows Desktop folder path using SHGetFolderPathW."""
    if sys.platform == "win32":
        try:
            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            hr = ctypes.windll.shell32.SHGetFolderPathW(0, 0x0010, 0, 0, buf)
            if hr == 0 and buf.value:
                return Path(buf.value)
        except Exception:
            pass
    return Path.home() / "Desktop"


def _find_pythonw() -> Path:
    exe = Path(sys.executable)
    candidate = exe.with_name("pythonw.exe")
    if candidate.exists():
        return candidate
    return exe


def create_desktop_shortcut(shortcut_name: str = DEFAULT_SHORTCUT_NAME) -> Path:
    """Generate the minimalist B&W icon and write/refresh a Windows Desktop .lnk shortcut."""
    icon_path = generate_app_icon(DEFAULT_ICON_PATH)
    desktop_icon = DEFAULT_DESKTOP_ICON_PATH if DEFAULT_DESKTOP_ICON_PATH.exists() else icon_path
    desktop_dir = get_desktop_dir()
    desktop_dir.mkdir(parents=True, exist_ok=True)
    shortcut_path = desktop_dir / shortcut_name

    # Delete existing .lnk first so Explorer flushes stale icon binding cleanly
    if shortcut_path.exists():
        try:
            shortcut_path.unlink()
        except Exception:
            pass

    standalone_exe = PROJECT_DIR / "dist" / "Visual Quiz Assistant" / "Visual Quiz Assistant.exe"
    if standalone_exe.exists():
        target_exe = str(standalone_exe)
        arguments = ""
        work_dir = str(standalone_exe.parent)
    else:
        target_exe = str(_find_pythonw())
        arguments = f'"{PROJECT_DIR / "main.py"}"'
        work_dir = str(PROJECT_DIR)

    # Always point shortcut IconLocation to dedicated monochrome .ico so Explorer doesn't reuse stale .exe cache
    icon_str = str(desktop_icon)

    def _ps_escape(val: str) -> str:
        return val.replace("'", "''")

    ps_script = (
        "$WshShell = New-Object -ComObject WScript.Shell; "
        f"$Shortcut = $WshShell.CreateShortcut('{_ps_escape(str(shortcut_path))}'); "
        f"$Shortcut.TargetPath = '{_ps_escape(target_exe)}'; "
        f"$Shortcut.Arguments = '{_ps_escape(arguments)}'; "
        f"$Shortcut.WorkingDirectory = '{_ps_escape(work_dir)}'; "
        f"$Shortcut.IconLocation = '{_ps_escape(icon_str)},0'; "
        "$Shortcut.Description = 'Visual Quiz Assistant — Sakuga Studio v2'; "
        "$Shortcut.Save()"
    )

    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not shortcut_path.exists():
        err = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"Không thể tạo shortcut tại {shortcut_path}: {err}")

    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
            subprocess.run(["ie4uinit.exe", "-show"], capture_output=True, check=False)
        except Exception:
            pass

    return shortcut_path


if __name__ == "__main__":
    created = create_desktop_shortcut()
    print(f"Đã tạo shortcut thành công: {created}")
