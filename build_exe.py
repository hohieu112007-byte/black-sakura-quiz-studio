"""Build standalone Windows app `dist/Visual Quiz Assistant/Visual Quiz Assistant.exe` via PyInstaller."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

from create_shortcut import DEFAULT_ICON_PATH, PROJECT_DIR, generate_app_icon


def build_standalone_exe() -> Path:
    icon_path = generate_app_icon(DEFAULT_ICON_PATH)
    main_script = PROJECT_DIR / "main.py"
    dist_dir = PROJECT_DIR / "dist" / "Visual Quiz Assistant"
    dist_exe = dist_dir / "Visual Quiz Assistant.exe"
    stage_dist = PROJECT_DIR / "build" / "_stage_dist"
    stage_dir = stage_dist / "Visual Quiz Assistant"
    flashrank_dir = PROJECT_DIR / "models" / "flashrank"
    web_ui_dir = PROJECT_DIR / "web_ui"

    shutil.rmtree(stage_dist, ignore_errors=True)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--distpath",
        str(stage_dist),
        "--name",
        "Visual Quiz Assistant",
        "--icon",
        str(icon_path),
        "--add-data",
        f"{icon_path};assets",
        "--add-data",
        f"{web_ui_dir};web_ui",
        "--collect-all",
        "webview",
        "--collect-all",
        "fastapi",
        "--collect-all",
        "uvicorn",
        "--collect-all",
        "starlette",
        "--collect-all",
        "websockets",
        "--collect-all",
        "pywinauto",
        "--collect-all",
        "comtypes",
        "--collect-all",
        "rapidocr",
        "--collect-binaries",
        "onnxruntime",
        "--collect-data",
        "onnxruntime",
        "--collect-all",
        "rapidfuzz",
        "--collect-all",
        "flashrank",
        "--collect-all",
        "tokenizers",
        "--collect-all",
        "rank_bm25",
        "--collect-all",
        "winrt",
        "--collect-all",
        "ddgs",
        "--collect-all",
        "primp",
        "--collect-all",
        "pynput",
        "--collect-all",
        "pymupdf",
        "--hidden-import",
        "fitz",
        "--hidden-import",
        "mss.windows",
        "--hidden-import",
        "PIL._tkinter_finder",
    ]

    if flashrank_dir.exists():
        cmd.extend(["--add-data", f"{flashrank_dir};models/flashrank"])

    cmd.append(str(main_script))

    result = subprocess.run(cmd, cwd=str(PROJECT_DIR), check=False)
    if result.returncode != 0 or not (stage_dir / "Visual Quiz Assistant.exe").exists():
        raise RuntimeError(f"PyInstaller build thất bại (exit={result.returncode}).")

    dist_dir.mkdir(parents=True, exist_ok=True)
    # Remove replaceable app binaries/logs inside dist_dir without rmdir-ing dist_dir itself
    shutil.rmtree(dist_dir / "_internal", ignore_errors=True)
    for stale_file in ("Visual Quiz Assistant.exe", "app_error.log"):
        target = dist_dir / stale_file
        if target.exists():
            target.unlink()

    shutil.copytree(stage_dir, dist_dir, dirs_exist_ok=True)
    shutil.rmtree(stage_dist, ignore_errors=True)

    if not dist_exe.exists():
        raise RuntimeError(f"Không tìm thấy file sau đóng gói: {dist_exe}")

    return dist_exe


if __name__ == "__main__":
    exe = build_standalone_exe()
    print(f"Đã đóng gói thành công: {exe}")
