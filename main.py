"""Entry point for Visual Quiz Assistant (standalone EXE & Python source)."""

from __future__ import annotations

from pathlib import Path
import sys
import traceback

from display_utils import enable_dpi_awareness


def _get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _run_self_test(out_path: str | None = None) -> int:
    """Verify bundled imports, FastAPI v2 app creation & legacy UI boot for standalone EXE verification."""
    import ai_solver  # noqa: F401
    import app_backend  # noqa: F401
    import ddgs  # noqa: F401
    import deepseek_bridge  # noqa: F401
    import fastapi  # noqa: F401
    import fitz  # noqa: F401
    import hotkeys  # noqa: F401
    import lesson_navigator  # noqa: F401
    import local_rag  # noqa: F401
    import mouse_controller  # noqa: F401
    import mss  # noqa: F401
    import onnxruntime  # noqa: F401
    import overlay_glow  # noqa: F401
    import pynput  # noqa: F401
    import pywinauto  # noqa: F401
    import rapidocr  # noqa: F401
    import security_utils  # noqa: F401
    import template_matcher  # noqa: F401
    import tkinter as tk
    from ui import VisualQuizApp
    import uia_scanner  # noqa: F401
    import uvicorn  # noqa: F401
    import webview  # noqa: F401
    import workflow_engine  # noqa: F401

    ctrl = app_backend.AppController(self_test=True)
    _api = app_backend.create_api_app(ctrl)
    ctrl.close()

    root = tk.Tk()
    root.withdraw()
    app = VisualQuizApp(root=root, self_test=True)
    app.var_unload_on_exit.set(False)
    app.close()

    if out_path:
        Path(out_path).write_text("SELF_TEST_OK\n", encoding="utf-8")
    else:
        print("SELF_TEST_OK")
    return 0


class _NullStream:
    """Fallback stream for PyInstaller --windowed builds where sys.stdout/stderr are None."""

    encoding = "utf-8"

    def write(self, data: str) -> int:
        return len(data) if data else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def main() -> None:
    if sys.stdout is None:
        sys.stdout = _NullStream()  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _NullStream()  # type: ignore[assignment]

    # Must run before importing tkinter/webview so multi-monitor coordinates stay 1:1 physical pixels.
    enable_dpi_awareness()

    if "--snip-region" in sys.argv:
        from app_backend import run_snip_region_helper

        raise SystemExit(run_snip_region_helper())

    if "--self-test" in sys.argv:
        out_path: str | None = None
        if "--self-test-out" in sys.argv:
            idx = sys.argv.index("--self-test-out")
            if idx + 1 < len(sys.argv):
                out_path = sys.argv[idx + 1]
        raise SystemExit(_run_self_test(out_path=out_path))

    try:
        if "--legacy-ui" in sys.argv:
            from ui import VisualQuizApp

            app = VisualQuizApp()
            app.run()
        else:
            from app_backend import run_sakuga_desktop_app

            run_sakuga_desktop_app(web_only=("--web-only" in sys.argv))
    except Exception:
        err_text = traceback.format_exc()
        log_path = _get_app_dir() / "app_error.log"
        try:
            log_path.write_text(err_text, encoding="utf-8")
        except Exception:
            pass
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "Visual Quiz Assistant - Lỗi khởi chạy",
                f"Ứng dụng gặp lỗi khi khởi động.\nChi tiết đã lưu tại: {log_path}\n\n{err_text[:600]}",
            )
            root.destroy()
        except Exception:
            raise


if __name__ == "__main__":
    main()
