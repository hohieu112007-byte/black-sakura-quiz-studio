"""Unit and integration tests for Visual Quiz Assistant v2 (Sakuga Studio features)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient  # noqa: F401
from PIL import Image, ImageDraw
import zipfile

import ai_solver
import app_backend
import deepseek_bridge
from local_rag import LocalKnowledgeBase
from mouse_controller import MouseController
import ocr_engine
from ocr_engine import Region
import security_utils
from template_matcher import TemplateLibrary
import uia_scanner
from workflow_engine import BLOCK_CATALOG, WorkflowRunner, WorkflowStore


class TestV2Features(unittest.TestCase):
    def test_frame_delta_and_fast_click(self) -> None:
        img1 = Image.new("RGB", (320, 180), (245, 245, 245))
        img2 = img1.copy()
        self.assertLess(uia_scanner.compute_frame_delta(img1, img2), 0.1)

        img3 = Image.new("RGB", (320, 180), (40, 40, 40))
        self.assertGreater(uia_scanner.compute_frame_delta(img1, img3), 100.0)
        self.assertEqual(uia_scanner.compute_frame_delta(None, img1), 255.0)

        mc = MouseController(dry_run=True)
        mc.move_and_click = MagicMock(return_value=(120, 240))
        kx, ky = uia_scanner.fast_click_point(120, 240, mc, instant=True)
        self.assertEqual((kx, ky), (120, 240))
        mc.move_and_click.assert_called_once()

    def test_template_library_color_match_and_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib = TemplateLibrary(templates_dir=Path(td))
            tpl_img = Image.new("RGB", (90, 38), (210, 24, 34))
            tdraw = ImageDraw.Draw(tpl_img)
            tdraw.rectangle([18, 12, 72, 26], fill=(255, 255, 255))

            saved = lib.save_template("Nút Gửi Đỏ", tpl_img, threshold=0.76)
            self.assertEqual(saved["width"], 90)
            self.assertTrue(saved["preview_b64"].startswith("data:image/png;base64,"))
            self.assertEqual(len(lib.list_templates()), 1)

            # Screen with identical red button at (500, 300) and gray button of same shape at (120, 300)
            screen = Image.new("RGB", (800, 500), (240, 244, 248))
            sd = ImageDraw.Draw(screen)
            sd.rectangle([120, 300, 210, 338], fill=(150, 150, 150))
            sd.rectangle([138, 312, 192, 326], fill=(255, 255, 255))
            sd.rectangle([500, 300, 590, 338], fill=(210, 24, 34))
            sd.rectangle([518, 312, 572, 326], fill=(255, 255, 255))

            reg = Region(100, 50, 800, 500)
            hit = lib.match_template(saved["id"], screen, reg)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit["center_x"], 100 + 545)
            self.assertEqual(hit["center_y"], 50 + 319)

            # Gray-only screen must NOT false-match the red template!
            gray_screen = Image.new("RGB", (800, 500), (240, 244, 248))
            gd = ImageDraw.Draw(gray_screen)
            gd.rectangle([500, 300, 590, 338], fill=(150, 150, 150))
            gd.rectangle([518, 312, 572, 326], fill=(255, 255, 255))
            self.assertIsNone(lib.match_template("Nút Gửi Đỏ", gray_screen, reg))

            self.assertTrue(lib.delete_template(saved["id"]))
            self.assertEqual(len(lib.list_templates()), 0)

    def test_multi_model_router_and_quick_lookups(self) -> None:
        models = ["qwen2.5:3b", "qwen2.5vl:7b", "qwen3:14b"]
        rec = ai_solver.recommend_models_for_tasks(models)
        self.assertEqual(rec["fast_text"], "qwen2.5:3b")
        self.assertEqual(rec["vision"], "qwen2.5vl:7b")
        self.assertEqual(rec["reasoning"], "qwen3:14b")

        solver = ai_solver.AISolver(model="gemma3:4b")
        solver.configure_router(
            fast_text_model="qwen2.5:3b",
            vision_model="qwen2.5vl:7b",
            reasoning_model="qwen3:14b",
            enable_auto_escalation=True,
        )
        self.assertEqual(solver.select_model_for_task("fast_text"), "qwen2.5:3b")
        self.assertEqual(solver.select_model_for_task("vision"), "qwen2.5vl:7b")
        self.assertEqual(solver.select_model_for_task("reasoning"), "qwen3:14b")

        with tempfile.TemporaryDirectory() as td:
            doc = Path(td) / "ontap.txt"
            doc.write_text(
                "Chiến thắng Điện Biên Phủ diễn ra vào năm 1954 đánh dấu thắng lợi lịch sử.\n",
                encoding="utf-8",
            )
            kb = LocalKnowledgeBase(index_path=Path(td) / "kb.json")
            kb.add_file(doc)
            items = [
                {"index": 0, "text": "Chiến thắng Điện Biên Phủ năm nào?", "center_x": 100, "center_y": 50},
                {"index": 1, "text": "A. 1945", "center_x": 100, "center_y": 90},
                {"index": 2, "text": "B. 1954", "center_x": 100, "center_y": 130},
            ]
            res_doc = solver.quick_lookup_docs(items, kb)
            self.assertGreaterEqual(len(res_doc["excerpts"]), 1)
            self.assertEqual(res_doc["suggested_option"]["letter"], "B")

        with patch("ai_solver.search_web_rag", return_value=[{"title": "Lịch sử VN", "snippet": "Năm 1954 chiến thắng Điện Biên Phủ", "href": "https://ex.vn"}]):
            res_web = solver.quick_lookup_search(items, synthesize=False)
            self.assertEqual(len(res_web["excerpts"]), 1)
            self.assertEqual(res_web["suggested_option"]["letter"], "B")

    def test_deepseek_prompt_and_reply_parsers(self) -> None:
        noisy_items = [
            {"index": 0, "text": "https://lms.edu.vn/course/1", "center_x": 300, "center_y": 20},
            {"index": 1, "text": "< Trang trước", "center_x": 850, "center_y": 40},
            {"index": 2, "text": "Trang sau >", "center_x": 960, "center_y": 40},
            {"index": 3, "text": "Đánh dấu trang này", "center_x": 150, "center_y": 90},
            {"index": 4, "text": "15:22 / 15:23", "center_x": 220, "center_y": 540},
            {"index": 5, "text": "Thủ đô của Nhật Bản là gì?", "center_x": 260, "center_y": 200},
            {"index": 6, "text": "A. Osaka", "center_x": 260, "center_y": 250},
            {"index": 7, "text": "B. Tokyo", "center_x": 260, "center_y": 290},
        ]
        extracted = deepseek_bridge.extract_clean_quiz_payload(noisy_items, region=Region(0, 0, 1080, 720))
        self.assertIn("Thủ đô của Nhật Bản", extracted["question"])
        self.assertEqual(len(extracted["options"]), 2)

        prompt = deepseek_bridge.format_question_for_deepseek(noisy_items, extra_context="Gợi ý: Tokyo", region=Region(0, 0, 1080, 720))
        self.assertIn("Thủ đô của Nhật Bản", prompt)
        self.assertNotIn("Đánh dấu trang này", prompt)
        self.assertNotIn("https://", prompt)

        res_prose = deepseek_bridge.parse_deepseek_reply(
            "Đáp án: B. Tokyo\nVì Tokyo là thủ đô Nhật Bản từ 1868.",
            noisy_items,
            region=Region(0, 0, 1080, 720),
        )
        self.assertEqual(res_prose["answer_letter"], "B")
        self.assertEqual(res_prose["_target_item"]["index"], 7)

        res_json = deepseek_bridge.parse_deepseek_reply(
            '```json\n{"question_type":"single_choice","answer_letter":"B","answer_text":"Tokyo","confidence":"Cao","reason":"OK"}\n```',
            noisy_items,
            region=Region(0, 0, 1080, 720),
        )
        self.assertEqual(res_json["answer_letter"], "B")
        self.assertEqual(res_json["_target_item"]["index"], 7)

    def test_workflow_store_and_lego_runner(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = WorkflowStore(store_path=Path(td) / "wf.json")
            all_wfs = store.list_workflows()
            self.assertGreaterEqual(len(all_wfs), 5)
            self.assertGreaterEqual(len(BLOCK_CATALOG), 10)

            custom = store.save_workflow(
                {
                    "name": "Test Lego Flow",
                    "loop_delay": 0.5,
                    "blocks": [
                        {"type": "scan", "enabled": True, "params": {"engine": "inherit"}},
                        {"type": "lookup_docs", "enabled": True, "params": {"top_k": 2}},
                        {"type": "answer_action", "enabled": True, "params": {"mode": "show_picker"}},
                        {"type": "delay", "enabled": True, "params": {"seconds": 0.05}},
                    ],
                }
            )
            self.assertEqual(custom["name"], "Test Lego Flow")
            self.assertIsNotNone(store.get_workflow(custom["id"]))

            doc = Path(td) / "note.txt"
            doc.write_text("Mặt trời mọc ở hướng Đông mỗi buổi sáng.\n", encoding="utf-8")
            kb = LocalKnowledgeBase(index_path=Path(td) / "kb.json")
            kb.add_file(doc)

            img = Image.new("RGB", (600, 300), (255, 255, 255))
            items = [
                {"index": 0, "text": "Mặt trời mọc hướng nào?", "center_x": 100, "center_y": 50},
                {"index": 1, "text": "A. Tây", "center_x": 100, "center_y": 90},
                {"index": 2, "text": "B. Đông", "center_x": 100, "center_y": 130},
            ]
            events = []
            runner = WorkflowRunner()
            picker_calls = []
            res = runner.run_once(
                workflow=custom,
                ctx={"region": Region(0, 0, 600, 300)},
                services={
                    "scan_fn": lambda _r, _e: (img, items, "Mặt trời mọc hướng nào?\nA. Tây\nB. Đông", "mock"),
                    "click_fn": lambda x, y, bbox=None: (x, y),
                    "ai_solver": ai_solver.AISolver(),
                    "local_kb": kb,
                    "mouse_controller": MouseController(dry_run=True),
                    "ocr_engine": MagicMock(),
                    "picker_fn": lambda its, r, src: picker_calls.append((its, r, src)) or {"choices": its},
                },
                on_event=events.append,
                stop_event=threading.Event(),
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["steps_run"], 4)
            self.assertEqual(len(picker_calls), 1)
            self.assertTrue(any(ev["status"] == "done" and ev["type"] == "lookup_docs" for ev in events))

            # Wire-graph branching execution test (node order reversed in array, executed strictly by wires!)
            wired_wf = store.save_workflow(
                {
                    "name": "Wired Branch Test",
                    "blocks": [
                        {"id": "n_end", "type": "delay", "enabled": True, "params": {"seconds": 0.01}},
                        {"id": "n_cond", "type": "wait_condition", "enabled": True, "params": {"condition": "text_contains", "value": "hướng nào", "timeout_sec": 0.4}},
                        {"id": "n_scan", "type": "scan", "enabled": True, "params": {"engine": "inherit"}},
                    ],
                    "edges": [
                        {"id": "e1", "from_node": "n_scan", "from_port": "out", "to_node": "n_cond", "to_port": "in"},
                        {"id": "e2", "from_node": "n_cond", "from_port": "true", "to_node": "n_end", "to_port": "in"},
                    ],
                }
            )
            wire_events = []
            w_res = runner.run_once(
                workflow=wired_wf,
                ctx={"region": Region(0, 0, 600, 300)},
                services={
                    "scan_fn": lambda _r, _e: (img, items, "Mặt trời mọc hướng nào?\nA. Tây\nB. Đông", "mock"),
                    "click_fn": lambda x, y, bbox=None: (x, y),
                    "ai_solver": ai_solver.AISolver(),
                    "local_kb": kb,
                    "mouse_controller": MouseController(dry_run=True),
                    "ocr_engine": MagicMock(),
                },
                on_event=wire_events.append,
                stop_event=threading.Event(),
            )
            self.assertTrue(w_res["ok"])
            done_seq = [e["block_id"] for e in wire_events if e["status"] == "done"]
            self.assertEqual(done_seq, ["n_scan", "n_cond", "n_end"])

            self.assertTrue(store.delete_workflow(custom["id"]))

    @patch("app_backend.GlobalHotkeyManager.start", return_value=(True, "mocked"))
    def test_fastapi_endpoints_and_picker_flow(self, _mock_hk: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = app_backend.AppController(self_test=True, app_root=Path(td))
            api = app_backend.create_api_app(ctrl)

            route_paths = {getattr(r, "path", "") for r in api.routes}
            for expected in (
                "/",
                "/ws",
                "/api/state",
                "/api/settings",
                "/api/workflows",
                "/api/templates",
                "/api/lookup/docs",
                "/api/lookup/web",
                "/api/lookup/deepseek",
                "/api/picker/choose",
                "/api/answer/auto_click",
                "/api/kb/upload_base64",
            ):
                self.assertIn(expected, route_paths)

            web_index = (app_backend._get_web_ui_dir() / "index.html").read_text(encoding="utf-8")
            self.assertIn("SAKUGA v2", web_index)
            self.assertIn("flow-cuts-layer", web_index)
            self.assertIn("btn-auto-click-ans", web_index)
            self.assertIn("btn-wf-clearwires", web_index)

            st = ctrl.get_state()
            self.assertIn("workflows", st)
            self.assertIn("block_catalog", st)

            updated = ctrl.update_settings({"scan_engine": "direct_uia", "theme": "dark"})
            self.assertEqual(updated["scan_engine"], "direct_uia")
            self.assertEqual(updated["theme"], "dark")

            picker = ctrl.build_picker_payload(
                [
                    {"index": 0, "text": "Câu 1: Chọn?", "center_x": 100, "center_y": 60},
                    {"index": 1, "text": "A. Đúng", "center_x": 100, "center_y": 110},
                    {"index": 2, "text": "B. Sai", "center_x": 100, "center_y": 150},
                ],
                {"question": "Chọn?", "answer_letter": "A", "answer_text": "Đúng", "matched_ocr_indices": [1]},
                source_label="Test",
            )
            self.assertEqual(len(picker["choices"]), 2)
            self.assertTrue(picker["choices"][0]["recommended"])

            ctrl.click_target = MagicMock(return_value=(100, 110))
            res_pick = ctrl.execute_picker_choice(0, also_submit=False)
            self.assertEqual(res_pick["clicked"], [100, 110])
            self.assertIsNone(ctrl.pending_picker)
            ctrl.close()

    def test_windowed_null_stdout_streams_and_uvicorn_config(self) -> None:
        import main
        import sys
        import uvicorn

        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            sys.stdout = None  # type: ignore[assignment]
            sys.stderr = None  # type: ignore[assignment]
            if sys.stdout is None:
                sys.stdout = main._NullStream()  # type: ignore[assignment]
            if sys.stderr is None:
                sys.stderr = main._NullStream()  # type: ignore[assignment]
            self.assertFalse(sys.stdout.isatty())
            self.assertFalse(sys.stderr.isatty())
            ctrl = app_backend.AppController(self_test=True)
            api = app_backend.create_api_app(ctrl)
            cfg = uvicorn.Config(api, host="127.0.0.1", port=0, log_level="warning", log_config=None, use_colors=False)
            cfg.load()
            ctrl.close()
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

    @patch("app_backend.GlobalHotkeyManager.start", return_value=(True, "mocked"))
    def test_ollama_localhost_preference_and_auto_click_existing_answer(self, _mock_hk: MagicMock) -> None:
        cands = ai_solver._ollama_url_candidates("http://localhost:11434")
        self.assertEqual(cands[0], "http://127.0.0.1:11434")
        self.assertIn("http://localhost:11434", cands)

        solver = ai_solver.AISolver(model="qwen3.5:4b")
        items = [
            {"index": 0, "text": "Ngôn ngữ nào chạy trên trình duyệt?", "center_x": 150, "center_y": 50},
            {"index": 1, "text": "Python", "center_x": 150, "center_y": 110},
            {"index": 2, "text": "JavaScript", "center_x": 150, "center_y": 150},
        ]
        # Case A: deterministic paraphrase doesn't match -> Local AI resolves index=2
        with patch.object(solver, "_call_ollama", return_value='{"matched_ocr_indices":[2],"answer_text":"JavaScript"}') as mock_llm:
            matched, method = solver.match_existing_answer_on_screen(
                ocr_items=items,
                answer={"question_type": "single_choice", "answer_letter": "", "answer_text": "JS ngôn ngữ web phía client"},
            )
            mock_llm.assert_called_once()
            self.assertEqual([m["index"] for m in matched], [2])
            self.assertIn("Local AI", method)

        # Case B: AppController.auto_click_current_answer re-scans & clicks matched item
        with tempfile.TemporaryDirectory() as td:
            ctrl = app_backend.AppController(self_test=True, app_root=Path(td))
            ctrl.region = Region(0, 0, 800, 600)
            ctrl.settings["auto_submit_continue"] = False
            ctrl.last_answer = {
                "is_quiz": True,
                "question_type": "single_choice",
                "answer_letter": "",
                "answer_text": "JavaScript",
            }
            img = Image.new("RGB", (800, 600), (255, 255, 255))
            ctrl.scan_screen = MagicMock(return_value=(img, items, "txt", "mock"))
            ctrl.click_target = MagicMock(return_value=(150, 150))
            res = ctrl.auto_click_current_answer()
            self.assertTrue(res["ok"])
            self.assertEqual(res["clicked_count"], 1)
            ctrl.click_target.assert_called_once_with(150, 150, bbox=None)
            ctrl.close()

    def test_security_dpapi_url_hotkeys_pii_and_zip_guards(self) -> None:
        raw_secret = "sk-test-secret-1234567890"
        enc = security_utils.encrypt_secret(raw_secret)
        self.assertNotEqual(enc, raw_secret)
        self.assertEqual(security_utils.decrypt_secret(enc), raw_secret)
        self.assertEqual(security_utils.decrypt_secret("legacy_plain"), "legacy_plain")
        self.assertEqual(security_utils.mask_secret(raw_secret), "sk-••••7890")

        with self.assertRaises(ValueError):
            security_utils.validate_http_url("file:///C:/Windows/win.ini", allow_empty=False)
        self.assertEqual(security_utils.validate_http_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")

        for bad in ("win+r", "alt+f4", "ctrl+alt+del"):
            with self.assertRaises(ValueError):
                security_utils.sanitize_hotkeys(bad)
        self.assertEqual(security_utils.sanitize_hotkeys("Ctrl+V"), ["ctrl", "v"])

        redacted = security_utils.redact_pii(
            "Email: sv01@uni.edu.vn SĐT 0912345678 MSSV: B21DCCN001 Key: sk-abcdefghijklmnop"
        )
        self.assertIn("[EMAIL]", redacted)
        self.assertIn("[PHONE]", redacted)
        self.assertIn("[ID]", redacted)
        self.assertIn("[SECRET]", redacted)
        self.assertNotIn("sv01@uni.edu.vn", redacted)

        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "xxe.docx"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><doc/>')
            with self.assertRaises(ValueError):
                security_utils.safe_read_zip_member(zpath, "word/document.xml")

    @patch("app_backend.GlobalHotkeyManager.start", return_value=(True, "mocked"))
    def test_fastapi_auth_csp_and_secret_masking(self, _mock_hk: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as td:
            ctrl = app_backend.AppController(self_test=True, app_root=Path(td))
            ctrl.update_settings({"deepseek_api_key": "sk-secretkey999999"})
            api = app_backend.create_api_app(ctrl)
            client = TestClient(api)

            # Unauthenticated /api request must fail with 401
            r_unauth = client.get("/api/state")
            self.assertEqual(r_unauth.status_code, 401)

            # Cross-origin request must be blocked with 403
            r_evil = client.get("/api/state", headers={"Origin": "https://evil.com", "X-Sakuga-Token": ctrl.session_token})
            self.assertEqual(r_evil.status_code, 403)

            # Authenticated request returns 200 with masked secret and no plaintext leak
            r_ok = client.get("/api/state", headers={"X-Sakuga-Token": ctrl.session_token})
            self.assertEqual(r_ok.status_code, 200)
            body = r_ok.json()
            self.assertEqual(body["settings"]["deepseek_api_key"], "")
            self.assertTrue(body["secrets_meta"]["has_deepseek_key"])
            self.assertEqual(body["secrets_meta"]["deepseek_key_masked"], "sk-••••9999")

            # HTML index + HUD must include meta token + CSP header
            r_html = client.get("/")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("Content-Security-Policy", r_html.headers)
            self.assertIn(ctrl.session_token, r_html.text)
            r_hud = client.get("/hud")
            self.assertEqual(r_hud.status_code, 200)
            self.assertIn("Sakuga Mini HUD", r_hud.text)
            ctrl.close()

    def test_speed_caches_and_pruned_helpers(self) -> None:
        solver = ai_solver.AISolver(model="qwen3.5:4b")
        items = [
            {"index": 0, "text": "2 + 2 bằng mấy?", "center_x": 100, "center_y": 50},
            {"index": 1, "text": "A. 3", "center_x": 100, "center_y": 90},
            {"index": 2, "text": "B. 4", "center_x": 100, "center_y": 130},
        ]
        mock_json = '{"is_quiz":true,"question_type":"single_choice","question":"2+2","answer_letter":"B","answer_text":"4","matched_ocr_index":2,"confidence":"Cao","reason":"OK"}'
        with patch.object(solver, "_call_ollama", return_value=mock_json) as mock_call:
            res1 = solver.solve_quiz(items, use_vision=False, use_rag=False)
            res2 = solver.solve_quiz(items, use_vision=False, use_rag=False)
            self.assertEqual(mock_call.call_count, 1)
            self.assertTrue(res2.get("_cache_hit"))
            self.assertEqual(res1["answer_letter"], "B")
            self.assertEqual(res2["_target_item"]["index"], 2)

        with tempfile.TemporaryDirectory() as td:
            lib = TemplateLibrary(templates_dir=Path(td))
            saved = lib.save_template("Btn", Image.new("RGB", (30, 20), (200, 30, 30)))
            self.assertIn(saved["id"], lib._cache)
            lib.delete_template(saved["id"])
            self.assertNotIn(saved["id"], lib._cache)

            doc1 = Path(td) / "a.txt"
            doc2 = Path(td) / "b.txt"
            doc1.write_text("Quang hợp ở thực vật cần ánh sáng mặt trời và diệp lục.\n", encoding="utf-8")
            doc2.write_text("Thủ đô của Pháp là Paris nổi tiếng với tháp Eiffel.\n", encoding="utf-8")
            kb = LocalKnowledgeBase(index_path=Path(td) / "kb.json")
            kb.add_file(doc1)
            kb.add_file(doc2)
            self.assertTrue(kb.set_source_enabled("a.txt", False))
            self.assertEqual(kb.search("quang hợp diệp lục", top_k=2, use_rerank=False), [])
            self.assertTrue(kb.set_source_enabled("a.txt", True))
            self.assertGreaterEqual(len(kb.search("quang hợp diệp lục", top_k=2, use_rerank=False)), 1)
            self.assertTrue(kb.remove_source("b.txt"))
            self.assertEqual([s for s, _ in kb.list_sources()], ["a.txt"])

        full = Image.new("RGB", (400, 300), (255, 255, 255))
        cropped = ocr_engine.crop_subregion(full, Region(100, 50, 400, 300), Region(150, 90, 120, 80))
        self.assertEqual(cropped.size, (120, 80))

    @patch("app_backend.GlobalHotkeyManager.start", return_value=(True, "mocked"))
    def test_new_workflow_blocks_profiles_and_history_export(self, _mock_hk: MagicMock) -> None:
        runner = WorkflowRunner()
        wf = {
            "id": "wf_branch_test",
            "blocks": [
                {"id": "b_branch", "type": "branch_confidence", "enabled": True, "params": {"min_level": "Cao"}},
                {"id": "b_high", "type": "delay", "enabled": True, "params": {"seconds": 0.01}},
                {"id": "b_low", "type": "delay", "enabled": True, "params": {"seconds": 0.01}},
            ],
            "edges": [
                {"id": "e_hi", "from_node": "b_branch", "from_port": "high", "to_node": "b_high", "to_port": "in"},
                {"id": "e_lo", "from_node": "b_branch", "from_port": "low", "to_node": "b_low", "to_port": "in"},
            ],
        }
        events = []
        services = {
            "scan_fn": lambda _r, _e: (None, [], "", "mock"),
            "click_fn": lambda x, y, bbox=None: (x, y),
            "ai_solver": ai_solver.AISolver(),
            "mouse_controller": MouseController(dry_run=True),
            "ocr_engine": MagicMock(),
            "copy_fn": MagicMock(),
        }
        res_low = runner.run_once(
            wf,
            ctx={"region": Region(0, 0, 500, 400), "result": {"is_quiz": True, "confidence": "Thấp", "answer_text": "Essay ans"}},
            services=services,
            on_event=events.append,
            stop_event=threading.Event(),
        )
        self.assertTrue(res_low["ok"])
        done_ids = [e["block_id"] for e in events if e["status"] == "done"]
        self.assertEqual(done_ids, ["b_branch", "b_low"])

        # Dangerous hotkey must abort cleanly
        bad_wf = {"id": "wf_bad_key", "blocks": [{"id": "bk", "type": "press_key", "enabled": True, "params": {"keys": "win+r"}}], "edges": []}
        res_bad = runner.run_once(bad_wf, ctx={"region": Region(0, 0, 100, 100)}, services=services, stop_event=threading.Event())
        self.assertFalse(res_bad["ok"])

        with tempfile.TemporaryDirectory() as td:
            ctrl = app_backend.AppController(self_test=True, app_root=Path(td))
            ctrl.update_settings({"scan_engine": "direct_uia"})
            prof = ctrl.save_profile("LMS UIT")
            ctrl.update_settings({"scan_engine": "visual_ocr"})
            ctrl.apply_profile(prof["id"])
            self.assertEqual(ctrl.settings["scan_engine"], "direct_uia")

            ctrl._publish_answer({
                "is_quiz": True,
                "question": "1+1?",
                "answer_letter": "A",
                "answer_text": "2",
                "confidence": "Cao",
                "reason": "Cơ bản",
            })
            md_txt, _, _ = ctrl.export_history("md")
            csv_txt, _, _ = ctrl.export_history("csv")
            anki_txt, _, _ = ctrl.export_history("anki")
            self.assertIn("1+1?", md_txt)
            self.assertIn("Timestamp,Question", csv_txt)
            self.assertIn("1+1?\tA. 2", anki_txt)
            ctrl.close()

    def test_screen_edge_glow_overlay_bgra_and_toggle(self) -> None:
        import numpy as np
        import app_backend
        from overlay_glow import (
            ScreenEdgeGlowOverlay,
            build_edge_glow_bgra,
            precompute_edge_geometry,
        )

        buf = build_edge_glow_bgra(
            "top",
            width=200,
            height=44,
            glow_depth=44,
            phase=0.25,
            style="aurora",
            state="monitoring",
            opacity_scale=1.0,
        )
        self.assertEqual(buf.shape, (44, 200, 4))
        self.assertEqual(buf.dtype, np.uint8)

        # Premultiplied alpha invariant: B, G, R <= A at every pixel
        alpha = buf[..., 3]
        self.assertTrue(np.all(buf[..., 0] <= alpha))
        self.assertTrue(np.all(buf[..., 1] <= alpha))
        self.assertTrue(np.all(buf[..., 2] <= alpha))

        # Outer screen edge is brighter than inner fade boundary (which fades cleanly to 0)
        self.assertGreater(int(alpha[0, 100]), 120)
        self.assertEqual(int(alpha[43, 100]), 0)

        # Seamless corner profile continuity between bottom row of top strip & top row of left strip
        g_top = precompute_edge_geometry("top", 200, 32, 32)
        g_left = precompute_edge_geometry("left", 32, 100, 32)
        np.testing.assert_allclose(g_top.halo_profile[31, :32], g_left.halo_profile[0, :32], atol=1e-4)

        glow = ScreenEdgeGlowOverlay(headless=True)
        glow.show(style="sakura", state="thinking")
        self.assertTrue(glow.enabled)
        self.assertEqual(glow.style, "sakura")
        self.assertEqual(glow.state, "thinking")
        glow.hide()
        self.assertFalse(glow.enabled)
        glow.destroy()

        with tempfile.TemporaryDirectory() as td:
            ctrl = app_backend.AppController(self_test=True, app_root=Path(td))
            self.assertTrue(ctrl.settings["screen_glow_enabled"])
            self.assertTrue(ctrl.settings["screen_glow_active_only"])
            # Active-only by default: hidden while idle, visible when monitoring/thinking
            self.assertFalse(ctrl.screen_glow.enabled)

            ctrl._sync_screen_glow("monitoring")
            self.assertTrue(ctrl.screen_glow.enabled)
            self.assertEqual(ctrl.screen_glow.state, "monitoring")
            ctrl._sync_screen_glow()
            self.assertFalse(ctrl.screen_glow.enabled)

            ctrl.update_settings({"screen_glow_active_only": False, "screen_glow_style": "cyber_blue"})
            self.assertTrue(ctrl.screen_glow.enabled)
            self.assertEqual(ctrl.screen_glow.style, "cyber_blue")

            ctrl.update_settings({"screen_glow_enabled": False})
            self.assertFalse(ctrl.screen_glow.enabled)

            ctrl.update_settings({
                "screen_glow_enabled": True,
                "screen_glow_active_only": True,
                "screen_glow_style": "cyber_blue",
            })
            # Idle while active-only -> stays hidden
            self.assertFalse(ctrl.screen_glow.enabled)
            ctrl._sync_screen_glow("thinking")
            self.assertTrue(ctrl.screen_glow.enabled)
            self.assertEqual(ctrl.screen_glow.style, "cyber_blue")
            self.assertEqual(ctrl.screen_glow.state, "thinking")
            ctrl._sync_screen_glow()
            self.assertFalse(ctrl.screen_glow.enabled)
            ctrl.close()

    def test_template_upload_bytes_and_multiscale_match(self) -> None:
        import base64
        import io
        from PIL import Image, ImageDraw
        import app_backend
        from ocr_engine import Region
        from template_matcher import TemplateLibrary

        with tempfile.TemporaryDirectory() as td:
            lib = TemplateLibrary(templates_dir=Path(td) / "tpls")

            # Tiny image below 6x6 must fail cleanly
            tiny_buf = io.BytesIO()
            Image.new("RGB", (4, 4), (255, 0, 0)).save(tiny_buf, format="PNG")
            with self.assertRaises(ValueError):
                lib.save_template_from_bytes("Tiny", tiny_buf.getvalue())

            # Create distinctive 40x24 uploaded button image
            btn = Image.new("RGB", (40, 24), (220, 40, 80))
            d = ImageDraw.Draw(btn)
            d.rectangle([4, 4, 35, 19], outline=(255, 255, 255), width=2)
            d.ellipse([15, 7, 24, 16], fill=(255, 230, 80))
            btn_buf = io.BytesIO()
            btn.save(btn_buf, format="PNG")

            tpl = lib.save_template_from_bytes("NutNhan", btn_buf.getvalue(), threshold=0.72)
            self.assertEqual(tpl["width"], 40)
            self.assertEqual(tpl["height"], 24)

            # Place 1.1x scaled button onto a 300x200 screen canvas
            screen = Image.new("RGB", (300, 200), (240, 244, 248))
            btn_scaled = btn.resize((44, 26), Image.Resampling.BILINEAR)
            screen.paste(btn_scaled, (120, 80))

            hit = lib.match_template(tpl["id"], screen, Region(left=100, top=50, width=300, height=200))
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(225 <= hit["center_x"] <= 260)
            self.assertTrue(130 <= hit["center_y"] <= 158)

            # Also verify upload_template_base64 via AppController + /api/templates/upload_base64
            ctrl = app_backend.AppController(self_test=True, app_root=Path(td) / "app")
            b64_data = "data:image/png;base64," + base64.b64encode(btn_buf.getvalue()).decode("ascii")
            uploaded = ctrl.upload_template_base64("claim.png", b64_data, name="Nút Nhận", threshold=0.75)
            self.assertEqual(uploaded["name"], "Nút Nhận")
            self.assertEqual(len(ctrl.template_lib.list_templates()), 1)
            ctrl.close()

    def test_general_autoclick_workflow_blocks_and_multiformat_solver(self) -> None:
        from PIL import Image, ImageDraw
        from ai_solver import _normalize_single_answer_dict
        from mouse_controller import MouseController
        from ocr_engine import OCREngine, Region
        from template_matcher import TemplateLibrary
        from workflow_engine import DEFAULT_WORKFLOW_PRESETS, WorkflowRunner

        # Multi-format AI solver normalization: fill_blank & matching
        fb = _normalize_single_answer_dict({
            "is_quiz": True,
            "question_type": "fill_blank",
            "question": "Thủ đô của Pháp là ___",
            "answer_text": "Paris",
            "confidence": "Cao",
        })
        self.assertEqual(fb["question_type"], "fill_blank")
        self.assertEqual(fb["answer_text"], "Paris")
        self.assertEqual(fb["answer_letter"], "")

        mc = _normalize_single_answer_dict({
            "is_quiz": True,
            "question_type": "matching",
            "question": "Nối quốc gia với thủ đô",
            "action_pairs": [["Việt Nam", "Hà Nội"], ["Nhật Bản", "Tokyo"]],
            "confidence": "Cao",
        })
        self.assertEqual(mc["question_type"], "matching")
        self.assertEqual(len(mc["action_pairs"]), 2)

        preset_ids = {p["id"] for p in DEFAULT_WORKFLOW_PRESETS}
        self.assertIn("preset_autoclick_image_flow", preset_ids)
        self.assertIn("preset_fill_blank_essay", preset_ids)
        self.assertIn("preset_drag_drop_matching", preset_ids)

        with tempfile.TemporaryDirectory() as td:
            lib = TemplateLibrary(templates_dir=Path(td) / "tpls")
            src_img = Image.new("RGB", (36, 22), (34, 197, 94))
            d1 = ImageDraw.Draw(src_img)
            d1.rectangle([4, 4, 31, 17], outline=(255, 255, 255), width=2)
            dst_img = Image.new("RGB", (36, 22), (59, 130, 246))
            d2 = ImageDraw.Draw(dst_img)
            d2.ellipse([8, 4, 27, 17], fill=(255, 255, 255))

            tpl_src = lib.save_template("SourceBtn", src_img, threshold=0.72)
            tpl_dst = lib.save_template("TargetSlot", dst_img, threshold=0.72)

            canvas = Image.new("RGB", (320, 220), (245, 245, 250))
            canvas.paste(src_img, (40, 50))
            canvas.paste(dst_img, (210, 140))

            clicks: list[tuple[int, int, str, int]] = []
            drags: list[tuple[int, int, int, int]] = []

            def fake_scan(_reg, _eng="inherit"):
                return canvas, [{"index": 0, "text": "Button", "center_x": 58, "center_y": 61}], "Button", "Fake"

            def fake_click(x, y, bbox=None, button="left", click_count=1):
                clicks.append((int(x), int(y), str(button), int(click_count)))
                return int(x), int(y)

            def fake_drag(sx, sy, ex, ey, duration=0.35):
                drags.append((int(sx), int(sy), int(ex), int(ey)))
                return (int(sx), int(sy)), (int(ex), int(ey))

            services = {
                "scan_fn": fake_scan,
                "click_fn": fake_click,
                "drag_fn": fake_drag,
                "ai_solver": object(),
                "mouse_controller": MouseController(dry_run=True),
                "ocr_engine": OCREngine(),
                "template_lib": lib,
                "settings": {},
            }

            wf = {
                "id": "wf_auto_test",
                "name": "Auto Image Test",
                "blocks": [
                    {
                        "id": "b_if",
                        "type": "if_template",
                        "enabled": True,
                        "params": {"template_id": tpl_src["id"], "timeout_sec": 0.4, "auto_click": True, "click_type": "double"},
                    },
                    {
                        "id": "b_pt",
                        "type": "click_point",
                        "enabled": True,
                        "params": {"x_pct": 50, "y_pct": 50, "click_type": "right", "repeat": 2, "interval_sec": 0.05},
                    },
                    {
                        "id": "b_drag",
                        "type": "drag_template",
                        "enabled": True,
                        "params": {"from_template_id": tpl_src["id"], "to_template_id": tpl_dst["id"], "offset_x": 0, "offset_y": 0, "duration_sec": 0.2},
                    },
                    {
                        "id": "b_miss",
                        "type": "click_point",
                        "enabled": True,
                        "params": {"x_pct": 10, "y_pct": 10, "click_type": "left", "repeat": 1, "interval_sec": 0.05},
                    },
                ],
                "edges": [
                    {"id": "e1", "from_node": "b_if", "from_port": "true", "to_node": "b_pt", "to_port": "in"},
                    {"id": "e2", "from_node": "b_pt", "from_port": "out", "to_node": "b_drag", "to_port": "in"},
                    {"id": "e3", "from_node": "b_if", "from_port": "false", "to_node": "b_miss", "to_port": "in"},
                ],
            }

            res = WorkflowRunner().run_once(wf, {"region": Region(left=0, top=0, width=320, height=220)}, services)
            self.assertTrue(res["ok"])
            self.assertEqual(res["steps_run"], 3)
            # 1 double click from if_template + 2 right clicks from click_point (missed branch skipped!)
            self.assertEqual(len(clicks), 3)
            self.assertEqual(clicks[0][2:], ("left", 2))
            self.assertEqual(clicks[1], (160, 110, "right", 1))
            self.assertEqual(len(drags), 1)
            self.assertEqual(drags[0], (58, 61, 228, 151))

    def test_google_lens_auto_mode_and_lens_workflow_block(self) -> None:
        from workflow_engine import DEFAULT_WORKFLOW_PRESETS

        self.assertIn("lens_read", {b["type"] for b in BLOCK_CATALOG})
        preset_ids = {p["id"] for p in DEFAULT_WORKFLOW_PRESETS}
        self.assertIn("preset_google_lens_auto", preset_ids)

        solver = ai_solver.AISolver(model="qwen2.5:3b")
        solver.vision_model = "qwen2.5vl:3b"
        img = Image.new("RGB", (240, 120), (255, 255, 255))

        # 1) Image-only Lens call (no OCR text) returns clean structured result
        with patch.object(
            solver,
            "_call_ollama",
            return_value='{"question":"Tính 12 * 12","answer_letter":"","answer_text":"144","confidence":"Cao","reason":"12 nhân 12 bằng 144."}',
        ) as mock_call:
            res = solver.solve_lens_screen(image=img, ocr_items=[], custom_instruction="Tính nhẩm", use_vision=True)
            self.assertTrue(res["is_quiz"])
            self.assertEqual(res["question_type"], "lens")
            self.assertEqual(res["answer_text"], "144")
            self.assertEqual(res["confidence"], "Cao")
            self.assertIsNotNone(mock_call.call_args.kwargs.get("images"))

        # 2) Plain prose fallback when model omits JSON wrapper
        with patch.object(ai_solver, "search_web_rag", return_value=[]):
            with patch.object(solver, "_call_ollama", return_value="Thủ đô của Pháp là Paris."):
                res2 = solver.solve_lens_screen(
                    image=None,
                    ocr_items=[{"index": 0, "text": "Capital of France?"}],
                    use_vision=False,
                    use_rag=True,
                )
            self.assertTrue(res2["is_quiz"])
            self.assertEqual(res2["question_type"], "lens")
            self.assertFalse(res2.get("_parse_error"))
            self.assertIn("Paris", res2["answer_text"])

        # 3) AppController _apply_solved_result in lens_answer mode never auto-clicks
        with patch("app_backend.GlobalHotkeyManager.start", return_value=(True, "mocked")):
            with tempfile.TemporaryDirectory() as td:
                ctrl = app_backend.AppController(self_test=True, app_root=Path(td))
                ctrl.settings["action_mode"] = "lens_answer"
                ctrl.mouse_controller.move_and_click = MagicMock()
                ok_apply = ctrl._apply_solved_result(
                    {
                        "is_quiz": True,
                        "question_type": "lens",
                        "question": "Thủ đô Nhật Bản?",
                        "answer_letter": "",
                        "answer_text": "Tokyo",
                        "confidence": "Cao",
                    },
                    region=Region(left=0, top=0, width=240, height=120),
                    ocr_items=[{"index": 0, "text": "Tokyo", "center_x": 50, "center_y": 50, "bbox": [10, 10, 90, 90]}],
                )
                self.assertTrue(ok_apply)
                ctrl.mouse_controller.move_and_click.assert_not_called()
                self.assertEqual(ctrl.last_answer["answer_text"], "Tokyo")
                self.assertEqual(ctrl.last_answer["question_type"], "lens")

        # 4) WorkflowRunner executes preset_google_lens_auto (lens_read block)
        lens_preset = next(p for p in DEFAULT_WORKFLOW_PRESETS if p["id"] == "preset_google_lens_auto")
        lens_called: list[str] = []

        def fake_scan(_reg, _eng="inherit"):
            return img, [{"index": 0, "text": "2 + 3 = ?", "center_x": 40, "center_y": 40}], "2 + 3 = ?", "Fake"

        def fake_lens_solve(image, items, reg, custom_instruction="", provider_override=None, use_vision=True):
            lens_called.append(f"{provider_override}|{len(items)}|{bool(image)}")
            return {
                "is_quiz": True,
                "question_type": "lens",
                "question": "2 + 3 = ?",
                "answer_letter": "",
                "answer_text": "5",
                "confidence": "Cao",
            }

        res_wf = WorkflowRunner().run_once(
            lens_preset,
            {"region": Region(left=0, top=0, width=240, height=120)},
            {
                "scan_fn": fake_scan,
                "click_fn": lambda x, y, bbox=None: (x, y),
                "lens_solve_fn": fake_lens_solve,
                "ai_solver": solver,
                "mouse_controller": MouseController(dry_run=True),
                "ocr_engine": ocr_engine.OCREngine(),
                "settings": {"lens_prompt": ""},
            },
        )
        self.assertTrue(res_wf["ok"])
        self.assertEqual(res_wf["steps_run"], 1)
        self.assertEqual(len(lens_called), 1)


if __name__ == "__main__":
    unittest.main()
