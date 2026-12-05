"""Unit tests for Visual Quiz Assistant core modules (offline, mocked)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
import pyautogui

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ai_solver
import create_shortcut
import display_utils
import hotkeys
import lesson_navigator
import local_rag
import main as app_main
import mouse_controller
import ocr_engine
import overlay_glow


class TestOCREngine(unittest.TestCase):
    def test_normalize_new_rapidocr_object_and_absolute_coords(self) -> None:
        raw_obj = types.SimpleNamespace(
            boxes=[
                [[10, 20], [110, 20], [110, 40], [10, 40]],
                [[12, 80], [92, 80], [92, 100], [12, 100]],
            ],
            txts=["Cau hoi 1: Thu do Viet Nam la gi?", "A. Ha Noi"],
            scores=[0.98, 0.95],
        )
        items = ocr_engine.normalize_ocr_output(raw_obj, region_left=500, region_top=300)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["index"], 0)
        self.assertEqual(items[0]["center_x"], 560)
        self.assertEqual(items[0]["center_y"], 330)
        self.assertEqual(items[1]["index"], 1)
        self.assertEqual(items[1]["center_x"], 552)
        self.assertEqual(items[1]["center_y"], 390)
        self.assertEqual(items[1]["bbox"][0], [512.0, 380.0])

        # Verify 2x upscaled OCR coordinates divide back cleanly to 1:1 physical pixels
        scaled_items = ocr_engine.normalize_ocr_output(
            raw_obj, region_left=500, region_top=300, coord_scale=2.0
        )
        self.assertEqual(scaled_items[0]["center_x"], 530)
        self.assertEqual(scaled_items[0]["center_y"], 315)

    def test_normalize_legacy_rapidocr_onnxruntime_tuple(self) -> None:
        raw_tuple = (
            [
                [[[200, 100], [300, 100], [300, 120], [200, 120]], "B. Ho Chi Minh", 0.91],
                [[[10, 100], [110, 100], [110, 120], [10, 120]], "A. Ha Noi", 0.97],
                [[[10, 20], [310, 20], [310, 40], [10, 40]], "Thu do Viet Nam la thanh pho nao?", 0.99],
            ],
            0.12,
        )
        items = ocr_engine.normalize_ocr_output(raw_tuple, region_left=100, region_top=50)
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["text"], "Thu do Viet Nam la thanh pho nao?")
        self.assertEqual(items[1]["text"], "A. Ha Noi")
        self.assertEqual(items[2]["text"], "B. Ho Chi Minh")
        self.assertEqual([it["index"] for it in items], [0, 1, 2])

    def test_is_potential_quiz_filters(self) -> None:
        short_items = [{"text": "Hello"}, {"text": "World"}]
        ok, _ = ocr_engine.is_potential_quiz(short_items, "Hello\nWorld", enable_signal_filter=True)
        self.assertFalse(ok)

        one_line = [{"text": "Day la mot cau hoi rat dai nhung chi co mot dong duy nhat?"}]
        ok, _ = ocr_engine.is_potential_quiz(
            one_line,
            "Day la mot cau hoi rat dai nhung chi co mot dong duy nhat?",
            enable_signal_filter=True,
        )
        self.assertFalse(ok)

        subtitle_items = [
            {"text": "Hom nay troi dep qua chung ta"},
            {"text": "cung nhau di dao quanh ho guom"},
        ]
        subtitle_txt = "\n".join(it["text"] for it in subtitle_items)
        ok_filtered, _ = ocr_engine.is_potential_quiz(subtitle_items, subtitle_txt, enable_signal_filter=True)
        self.assertFalse(ok_filtered)
        ok_unfiltered, _ = ocr_engine.is_potential_quiz(subtitle_items, subtitle_txt, enable_signal_filter=False)
        self.assertTrue(ok_unfiltered)

        quiz_items = [
            {"text": "Thanh pho nao la thu do cua Viet Nam"},
            {"text": "A. Ha Noi"},
            {"text": "B. Da Nang"},
        ]
        ok_quiz, _ = ocr_engine.is_potential_quiz(
            quiz_items,
            "\n".join(it["text"] for it in quiz_items),
            enable_signal_filter=True,
        )
        self.assertTrue(ok_quiz)

    def test_stability_tracker_two_frames_and_dedup(self) -> None:
        tracker = ocr_engine.StabilityTracker(stability_threshold=0.85, dedup_threshold=0.80)

        s1, _ = tracker.evaluate("Phu de video thu nhat dang chay nhanh tren man hinh")
        s2, _ = tracker.evaluate("Phu de video tiep theo hoan toan khac biet luc nay")
        self.assertEqual(s1, "waiting_stability")
        self.assertEqual(s2, "waiting_stability")

        q1_a = "Cau hoi 1: Nuoc nao dong dan nhat Dong Nam A?\nA. Viet Nam\nB. Indonesia"
        q1_b = "Cau hoi 1: Nuoc nao dong dan nhat Dong Nam A?\nA. Viet Nam\nB. Indonesia."
        self.assertEqual(tracker.evaluate(q1_a)[0], "waiting_stability")
        state, sim = tracker.evaluate(q1_b)
        self.assertEqual(state, "stable_new")
        self.assertGreaterEqual(sim, 0.85)

        tracker.mark_answered(q1_b)
        self.assertEqual(tracker.evaluate(q1_a)[0], "duplicate")

        q2 = "Cau hoi 2: Hanh tinh nao gan Mat Troi nhat?\nA. Sao Thuy\nB. Sao Kim"
        self.assertEqual(tracker.evaluate(q2)[0], "waiting_stability")
        self.assertEqual(tracker.evaluate(q2)[0], "stable_new")

        # Non-quiz slide lock must break immediately when a pop-up quiz appears over the slide
        slide_txt = "Gioi thieu ve an ninh mang va phong chong tin gia tren mang xa hoi?"
        tracker.mark_non_quiz(slide_txt)
        self.assertEqual(tracker.evaluate(slide_txt)[0], "duplicate")
        slide_with_popup = slide_txt + "\nA. Dung\nB. Sai"
        self.assertEqual(tracker.evaluate(slide_with_popup)[0], "waiting_stability")
        self.assertEqual(tracker.evaluate(slide_with_popup)[0], "stable_new")

        # Even if static course chrome makes full-screen similarity >= 0.80, changed options must NOT dedup
        screen_q1 = "Tieu de khoa hoc dai\nMenu dieu huong\nThanh ben trai\nCau hoi: Chon A?\nA. Lua chon 1\nB. Lua chon 2"
        screen_q2 = "Tieu de khoa hoc dai\nMenu dieu huong\nThanh ben trai\nCau hoi: Chon B?\nA. Phuong an X\nB. Phuong an Y"
        tracker2 = ocr_engine.StabilityTracker(stability_threshold=0.85, dedup_threshold=0.80)
        tracker2.mark_answered(screen_q1)
        self.assertNotEqual(tracker2.evaluate(screen_q2)[0], "duplicate")

    def test_question_code_headers_and_allow_single_list_mode(self) -> None:
        reg = ocr_engine.Region(left=0, top=0, width=1200, height=800)
        self.assertTrue(ocr_engine.is_question_header("Câu hỏi Q102"))
        self.assertTrue(ocr_engine.is_question_header("Câu hỏi: MH-05"))
        self.assertTrue(ocr_engine.is_question_header("Câu hỏi #A12"))
        self.assertEqual(ocr_engine.extract_question_number("Câu hỏi: MH-05"), 5)

        items = [
            {"index": 0, "text": "Câu hỏi: MH-01", "center_x": 120, "center_y": 100, "bbox": [[40, 90], [200, 90], [200, 110], [40, 110]]},
            {"index": 1, "text": "Giao thức nào dùng truyền tải trang web an toàn?", "center_x": 260, "center_y": 130, "bbox": [[40, 120], [480, 120], [480, 140], [40, 140]]},
            {"index": 2, "text": "A. HTTP", "center_x": 100, "center_y": 165, "bbox": [[40, 155], [160, 155], [160, 175], [40, 175]]},
            {"index": 3, "text": "B. HTTPS", "center_x": 100, "center_y": 195, "bbox": [[40, 185], [160, 185], [160, 205], [40, 185]]},
        ]
        # With allow_single=True (List mode), even 1 visible question on screen returns 1 block so auto-scroll runs!
        self.assertEqual(len(ocr_engine.split_ocr_into_question_blocks(items, reg, allow_single=False)), 0)
        blocks_single = ocr_engine.split_ocr_into_question_blocks(items, reg, allow_single=True)
        self.assertEqual(len(blocks_single), 1)
        self.assertEqual(blocks_single[0].option_count, 2)

    def test_multi_question_split_sidebar_filter_and_cutoff_guard(self) -> None:
        region = ocr_engine.Region(left=0, top=0, width=1920, height=1000)
        items = [
            # Question 1 (complete 4 options)
            {"index": 0, "text": "Câu 1:", "center_x": 80, "center_y": 100, "bbox": [[40, 90], [120, 90], [120, 110], [40, 110]]},
            {"index": 1, "text": "Vấn đề cơ bản của triết học có mấy mặt?", "center_x": 220, "center_y": 125, "bbox": [[40, 115], [400, 115], [400, 135], [40, 135]]},
            {"index": 2, "text": "A. Một mặt.", "center_x": 100, "center_y": 155, "bbox": [[50, 145], [150, 145], [150, 165], [50, 165]]},
            {"index": 3, "text": "B. Hai mặt.", "center_x": 100, "center_y": 185, "bbox": [[50, 175], [150, 175], [150, 195], [50, 195]]},
            {"index": 4, "text": "C. Ba mặt.", "center_x": 100, "center_y": 215, "bbox": [[50, 205], [150, 205], [150, 225], [50, 225]]},
            {"index": 5, "text": "D. Bốn mặt.", "center_x": 100, "center_y": 245, "bbox": [[50, 235], [150, 235], [150, 255], [50, 255]]},
            # Question 2 (cut off at bottom edge: only A, B, C visible)
            {"index": 6, "text": "Câu 2:", "center_x": 80, "center_y": 870, "bbox": [[40, 860], [120, 860], [120, 880], [40, 880]]},
            {"index": 7, "text": "Thuyết triết học nào thừa nhận một thực thể?", "center_x": 220, "center_y": 895, "bbox": [[40, 885], [400, 885], [400, 905], [40, 905]]},
            {"index": 8, "text": "A. Nhất nguyên luận.", "center_x": 120, "center_y": 925, "bbox": [[50, 915], [190, 915], [190, 935], [50, 935]]},
            {"index": 9, "text": "B. Nhị nguyên luận.", "center_x": 120, "center_y": 950, "bbox": [[50, 940], [190, 940], [190, 960], [50, 960]]},
            {"index": 10, "text": "C. Đa nguyên luận.", "center_x": 120, "center_y": 975, "bbox": [[50, 965], [190, 965], [190, 985], [50, 985]]},
            # Right-side floating navigator sidebar (should be excluded!)
            {"index": 11, "text": "Câu hỏi", "center_x": 1700, "center_y": 80, "bbox": [[1650, 70], [1750, 70], [1750, 90], [1650, 90]]},
            {"index": 12, "text": "1", "center_x": 1620, "center_y": 140, "bbox": [[1610, 130], [1630, 130], [1630, 150], [1610, 150]]},
            {"index": 13, "text": "2", "center_x": 1660, "center_y": 140, "bbox": [[1650, 130], [1670, 130], [1670, 150], [1650, 150]]},
            {"index": 14, "text": "3", "center_x": 1700, "center_y": 140, "bbox": [[1690, 130], [1710, 130], [1710, 150], [1690, 150]]},
            {"index": 15, "text": "Tiếp theo", "center_x": 1750, "center_y": 290, "bbox": [[1710, 280], [1790, 280], [1790, 300], [1710, 300]]},
            {"index": 16, "text": "Bắt đầu", "center_x": 1700, "center_y": 330, "bbox": [[1650, 320], [1750, 320], [1750, 340], [1650, 340]]},
        ]
        blocks = ocr_engine.split_ocr_into_question_blocks(items, region)
        self.assertEqual(len(blocks), 2)
        self.assertFalse(blocks[0].is_cut_off)
        self.assertEqual(blocks[0].option_count, 4)
        self.assertTrue(blocks[1].is_cut_off)
        # Ensure sidebar buttons did not leak into any block
        all_texts = " ".join(it["text"] for b in blocks for it in b.items)
        self.assertNotIn("Bắt đầu", all_texts)
        self.assertNotIn("Tiếp theo", all_texts)

    def test_dangerous_click_blocker_and_visual_radio_detection(self) -> None:
        self.assertTrue(ocr_engine.is_dangerous_click_target("Nộp bài"))
        self.assertTrue(ocr_engine.is_dangerous_click_target("Bắt đầu"))
        self.assertTrue(ocr_engine.is_dangerous_click_target("Tiếp theo"))
        self.assertTrue(ocr_engine.is_dangerous_click_target("25"))
        self.assertFalse(ocr_engine.is_dangerous_click_target("A. Bắt đầu từ thời kỳ cổ đại"))

        # Synthetic image with a green radio circle to the left of option A
        from PIL import ImageDraw

        img = Image.new("RGB", (400, 180), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.ellipse([22, 42, 34, 54], fill=(34, 197, 94))  # green selected dot for A
        draw.ellipse([22, 82, 34, 94], outline=(160, 160, 160))  # gray unselected dot for B
        reg = ocr_engine.Region(left=0, top=0, width=400, height=180)
        blk_items = [
            {"index": 0, "text": "A. Thời kỳ Phục Hưng.", "bbox": [[40, 40], [200, 40], [200, 56], [40, 56]]},
            {"index": 1, "text": "B. Thời kỳ cổ đại.", "bbox": [[40, 80], [200, 80], [200, 96], [40, 96]]},
        ]
        self.assertTrue(ocr_engine.detect_selected_radio_in_block(img, reg, blk_items))

    def test_garbled_ocr_detection_and_ocr_typo_header_and_radio_prefix(self) -> None:
        self.assertTrue(
            ocr_engine.is_ocr_text_garbled(
                "Theo tvit hoc Mic-Lénin. ván dè co bán cie tiét hpe có mšy möt?"
            )
        )
        self.assertFalse(
            ocr_engine.is_ocr_text_garbled(
                "Theo triết học Mác-Lênin, vấn đề cơ bản của triết học có mấy mặt?"
            )
        )

        # Simulate RapidOCR dropping 'âu' in 'Câu 1:' -> 'Clu 1:' and adding radio 'O' before 'D.'
        reg = ocr_engine.Region(left=0, top=0, width=1024, height=600)
        items = [
            {"index": 0, "text": "Clu 1:", "center_x": 60, "center_y": 80, "bbox": [[30, 70], [90, 70], [90, 90], [30, 90]]},
            {"index": 1, "text": "Theo triết học Mác-Lênin vấn đề cơ bản có mấy mặt?", "center_x": 200, "center_y": 100, "bbox": [[30, 92], [380, 92], [380, 110], [30, 110]]},
            {"index": 2, "text": "A. Một mặt.", "center_x": 90, "center_y": 125, "bbox": [[35, 115], [145, 115], [145, 135], [35, 135]]},
            {"index": 3, "text": "OB. Hai mặt.", "center_x": 90, "center_y": 150, "bbox": [[35, 140], [145, 140], [145, 160], [35, 160]]},
            {"index": 4, "text": "Cis 2:", "center_x": 60, "center_y": 210, "bbox": [[30, 200], [90, 200], [90, 220], [30, 220]]},
            {"index": 5, "text": "Chủ nghĩa duy tâm gồm có mấy phái?", "center_x": 200, "center_y": 230, "bbox": [[30, 222], [350, 222], [350, 240], [30, 240]]},
            {"index": 6, "text": "OA. Một phái.", "center_x": 90, "center_y": 255, "bbox": [[35, 245], [145, 245], [145, 265], [35, 265]]},
            {"index": 7, "text": "OD. Hai phái.", "center_x": 90, "center_y": 280, "bbox": [[35, 270], [145, 270], [145, 290], [35, 290]]},
        ]
        blocks = ocr_engine.split_ocr_into_question_blocks(items, reg)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].option_count, 2)
        self.assertEqual(blocks[1].option_count, 2)

    def test_two_layer_scroll_dedup_and_left_sidebar_halfscreen(self) -> None:
        # Half-screen window (width=640) with left navigator sidebar should still be filtered cleanly
        half_reg = ocr_engine.Region(left=0, top=0, width=640, height=700)
        items = [
            # Left navigator sidebar (x <= 28% -> <= 179)
            {"index": 0, "text": "Câu hỏi", "center_x": 70, "center_y": 50, "bbox": [[30, 42], [110, 42], [110, 58], [30, 58]]},
            {"index": 1, "text": "1", "center_x": 50, "center_y": 90, "bbox": [[40, 82], [60, 82], [60, 98], [40, 98]]},
            {"index": 2, "text": "2", "center_x": 85, "center_y": 90, "bbox": [[75, 82], [95, 82], [95, 98], [75, 98]]},
            {"index": 3, "text": "3", "center_x": 120, "center_y": 90, "bbox": [[110, 82], [130, 82], [130, 98], [110, 98]]},
            {"index": 4, "text": "Nộp bài", "center_x": 80, "center_y": 150, "bbox": [[40, 140], [120, 140], [120, 160], [40, 160]]},
            # Main questions on right side of split screen
            {"index": 5, "text": "Câu 1:", "center_x": 240, "center_y": 80, "bbox": [[210, 72], [270, 72], [270, 88], [210, 88]]},
            {"index": 6, "text": "Vấn đề cơ bản của triết học có mấy mặt?", "center_x": 400, "center_y": 105, "bbox": [[210, 97], [590, 97], [590, 113], [210, 113]]},
            {"index": 7, "text": "A. Một mặt.", "center_x": 280, "center_y": 135, "bbox": [[220, 127], [340, 127], [340, 143], [220, 143]]},
            {"index": 8, "text": "B. Hai mặt.", "center_x": 280, "center_y": 165, "bbox": [[220, 157], [340, 157], [340, 173], [220, 173]]},
            {"index": 9, "text": "Câu 2:", "center_x": 240, "center_y": 240, "bbox": [[210, 232], [270, 232], [270, 248], [210, 248]]},
            {"index": 10, "text": "Chủ nghĩa duy tâm gồm có mấy phái?", "center_x": 400, "center_y": 265, "bbox": [[210, 257], [560, 257], [560, 273], [210, 273]]},
            {"index": 11, "text": "A. Một phái.", "center_x": 280, "center_y": 295, "bbox": [[220, 287], [340, 287], [340, 303], [220, 303]]},
            {"index": 12, "text": "B. Hai phái.", "center_x": 280, "center_y": 325, "bbox": [[220, 317], [340, 317], [340, 333], [220, 333]]},
        ]
        blocks = ocr_engine.split_ocr_into_question_blocks(items, half_reg)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].question_num, 1)
        self.assertEqual(blocks[1].question_num, 2)
        self.assertNotIn("Nộp bài", " ".join(it["text"] for b in blocks for it in b.items))

        # 2-layer dedup: survives heavy OCR jitter after scrolling!
        tracker = ocr_engine.StabilityTracker()
        orig_q = "Câu 3:\nChủ nghĩa duy vật chất phác là kết quả nhận thức của các nhà triết học duy vật thời nào?\nA. Thời kỳ Phục Hưng.\nB. Thời kỳ trung cổ.\nC. Thời cổ đại."
        tracker.mark_question_answered(orig_q, header_text="Câu 3:")

        # After scroll, header OCR misreads 'Câu 3:' -> 'Clia 3:' and option letters shift 'OA.'
        scrolled_q = "Clia 3:\nChu nghia duy vat chat phac la ket qua nhan thuc cua cac nha triet hoc duy vat thoi nao?\nOA. Thoi ky Phuc Hung.\nOB. Thoi ky trung co."
        self.assertTrue(tracker.is_question_answered(scrolled_q, header_text="Clia 3:"))

        # A genuinely different question (even if numbered Câu 3 in a new quiz!) must NOT be blocked
        brand_new_q3 = "Câu 3:\nChiến thắng Điện Biên Phủ diễn ra vào năm nào trong lịch sử Việt Nam?\nA. 1945\nB. 1954"
        self.assertFalse(tracker.is_question_answered(brand_new_q3, header_text="Câu 3:"))

        # Anchor Y tracker finds shifted line after scroll
        after_items = [
            {"index": 0, "text": "Chu nghia duy vat chat phac la ket qua nhan thuc", "center_y": 135},
            {"index": 1, "text": "A. Thoi ky Phuc Hung", "center_y": 170},
        ]
        y_found = ocr_engine.find_anchor_y_in_items(
            "Chủ nghĩa duy vật chất phác là kết quả nhận thức", after_items
        )
        self.assertEqual(y_found, 135)

    def test_red_button_detection_and_feedback_matching(self) -> None:
        from PIL import ImageDraw

        # 1. Button text matching (including Vietnamese accent/OCR quirks like RapidOCR 'Gi')
        self.assertTrue(ocr_engine.match_action_button_text("Gửi", "submit"))
        self.assertTrue(ocr_engine.match_action_button_text("Güi", "submit"))
        self.assertTrue(ocr_engine.match_action_button_text("Gi", "submit", allow_short_red=True))
        self.assertFalse(ocr_engine.match_action_button_text("Gi", "submit", allow_short_red=False))
        self.assertTrue(ocr_engine.match_action_button_text("CONTINUE", "continue"))
        self.assertTrue(ocr_engine.match_action_button_text("Tiếp tục >", "continue"))
        self.assertFalse(ocr_engine.match_action_button_text("Hủy", "submit"))
        self.assertFalse(ocr_engine.match_action_button_text("Next", "continue"))

        # Browser chrome / URL bar must be blocked by is_dangerous_click_target
        for chrome_txt in ("https://example.edu.vn/course", "Tab mới", "Reload", "Bookmarks"):
            self.assertTrue(ocr_engine.is_dangerous_click_target(chrome_txt))

        reg = ocr_engine.Region(left=100, top=100, width=600, height=220)
        img = Image.new("RGB", (600, 220), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        # Solid red 'Gửi' button at (40, 120)-(120, 155)
        draw.rectangle([40, 120, 120, 155], fill=(205, 18, 28))
        # White bar inside to simulate white text contrast
        draw.rectangle([65, 132, 95, 142], fill=(250, 250, 250))
        # Disabled gray 'Gửi' button at (200, 120)-(280, 155)
        draw.rectangle([200, 120, 280, 155], fill=(160, 160, 160))
        # Solid red 'CONTINUE' button at (440, 120)-(550, 155)
        draw.rectangle([440, 120, 550, 155], fill=(215, 22, 32))
        draw.rectangle([455, 132, 535, 142], fill=(250, 250, 250))

        # Fast-path: gray button must be rejected, red button accepted
        gray_items = [
            {"index": 0, "text": "Gửi", "center_x": 340, "center_y": 237, "bbox": [[310, 226], [370, 226], [370, 248], [310, 248]]}
        ]
        found_gray, _ = ocr_engine.find_red_button(img, reg, gray_items, target="submit")
        self.assertIsNone(found_gray)

        red_items = [
            {"index": 0, "text": "Gửi", "center_x": 180, "center_y": 237, "bbox": [[150, 226], [210, 226], [210, 248], [150, 248]]},
            {"index": 1, "text": "CONTINUE", "center_x": 595, "center_y": 237, "bbox": [[555, 226], [635, 226], [635, 248], [555, 248]]},
        ]
        found_submit, _ = ocr_engine.find_red_button(img, reg, red_items, target="submit")
        self.assertIsNotNone(found_submit)
        assert found_submit is not None
        self.assertEqual(found_submit["center_x"], 180)

        found_cont, _ = ocr_engine.find_red_button(img, reg, red_items, target="continue")
        self.assertIsNotNone(found_cont)
        assert found_cont is not None
        self.assertEqual(found_cont["center_x"], 595)

        # Fallback path when full-screen OCR missed white-on-red text
        fake_engine = MagicMock()
        fake_engine.scan_image.side_effect = [
            ([{"text": "CONTINUE"}], "CONTINUE"),
            ([{"text": "Güi"}], "Güi"),
        ]
        fallback_submit, method = ocr_engine.find_red_button(
            img, reg, [], target="submit", ocr_engine=fake_engine
        )
        self.assertIsNotNone(fallback_submit)
        self.assertIn("nút đỏ", method)
        assert fallback_submit is not None
        self.assertTrue(reg.contains_point(fallback_submit["center_x"], fallback_submit["center_y"]))

        # Feedback detection: question prompt must NOT trigger false positive
        pre_txt = "Câu 1: Chọn đáp án đúng nhất?\nA. Hà Nội\nB. Huế"
        st_q, _ = ocr_engine.detect_answer_feedback(
            [{"text": "Câu 1: Chọn đáp án đúng nhất?"}],
            pre_txt,
            pre_submit_text=pre_txt,
        )
        self.assertEqual(st_q, "pending")

        st_ok, _ = ocr_engine.detect_answer_feedback(
            [
                {"text": "Câu 1: Chọn đáp án đúng nhất?"},
                {"text": "Bạn đã trả lời đúng!"},
            ],
            pre_txt + "\nBạn đã trả lời đúng!",
            pre_submit_text=pre_txt,
        )
        self.assertEqual(st_ok, "correct")

        st_bad, _ = ocr_engine.detect_answer_feedback(
            [
                {"text": "Câu 1: Chọn đáp án đúng nhất?"},
                {"text": "Chưa chính xác! Đáp án đúng là A."},
            ],
            pre_txt + "\nChưa chính xác! Đáp án đúng là A.",
            pre_submit_text=pre_txt,
        )
        self.assertEqual(st_bad, "incorrect")

        # RapidOCR 'ð' typo on 6+ word feedback + changed option line containing 'sai' must still resolve 'correct'
        st_garbled_and_opt, _ = ocr_engine.detect_answer_feedback(
            [
                {"text": "OB. Phát biểu trên là sai"},
                {"text": "✓ Bạn đã trà lði đúng!"},
            ],
            "OB. Phát biểu trên là sai\n✓ Bạn đã trà lði đúng!",
            pre_submit_text="Câu 1: Chọn đáp án đúng?\nB. Phát biểu trên là sai",
        )
        self.assertEqual(st_garbled_and_opt, "correct")

        # Green checkmark ('tích xanh') fallback reads adjacent text when full-screen OCR missed it
        chk_img = Image.new("RGB", (500, 140), (255, 255, 255))
        chk_draw = ImageDraw.Draw(chk_img)
        chk_draw.ellipse([30, 50, 54, 74], fill=(34, 197, 94))
        fake_chk_ocr = MagicMock()
        fake_chk_ocr.scan_image.return_value = ([{"text": "Trả lời đúng"}], "Trả lời đúng")
        st_chk, _ = ocr_engine.detect_answer_feedback(
            [],
            "",
            pre_submit_text="",
            image=chk_img,
            region=ocr_engine.Region(0, 0, 500, 140),
            ocr_engine=fake_chk_ocr,
        )
        self.assertIsNotNone(st_chk)
        self.assertEqual(st_chk, "correct")

        # RapidOCR typo ('Cui') inside red box must match 'submit'; long option with 'khong dung' must stay pending
        typo_submit, _ = ocr_engine.find_red_button(
            img,
            reg,
            [
                {
                    "text": "Cui",
                    "center_x": 180,
                    "center_y": 237,
                    "bbox": [[150, 226], [210, 226], [210, 248], [150, 248]],
                }
            ],
            target="submit",
            ocr_engine=None,
        )
        self.assertIsNotNone(typo_submit)

        st_long_opt, _ = ocr_engine.detect_answer_feedback(
            [{"text": "B. Thông tin đó không đúng với thực tế và chưa được kiểm chứng"}],
            "Câu 1: Chọn đáp án?\nB. Thông tin đó không đúng với thực tế và chưa được kiểm chứng",
            pre_submit_text="Câu 1: Chọn đáp án?",
        )
        self.assertEqual(st_long_opt, "pending")

        # RapidOCR heavy typo ('Trà l6i dng!') & darker Bootstrap green checkmark (#198754)
        st_typo_fb, _ = ocr_engine.detect_answer_feedback(
            [{"text": "✓ Trà l6i dng!"}],
            "✓ Trà l6i dng!",
            pre_submit_text="",
        )
        self.assertEqual(st_typo_fb, "correct")

        dark_chk_img = Image.new("RGB", (500, 140), (255, 255, 255))
        dark_chk_draw = ImageDraw.Draw(dark_chk_img)
        dark_chk_draw.ellipse([30, 50, 54, 74], fill=(25, 135, 84))
        st_dark_chk, _ = ocr_engine.detect_answer_feedback(
            [],
            "",
            pre_submit_text="",
            image=dark_chk_img,
            region=ocr_engine.Region(0, 0, 500, 140),
            ocr_engine=fake_chk_ocr,
        )
        self.assertEqual(st_dark_chk, "correct")

        # find_continue_button finds non-red 'Tiếp tục >' fallback when full-screen OCR has it
        dark_cont_img = Image.new("RGB", (600, 220), (245, 245, 245))
        plain_cont_items = [
            {
                "index": 0,
                "text": "Tiếp tục >",
                "center_x": 520,
                "center_y": 240,
                "bbox": [[460, 224], [580, 224], [580, 256], [460, 256]],
            }
        ]
        found_plain_cont, _ = ocr_engine.find_continue_button(dark_cont_img, reg, plain_cont_items)
        self.assertIsNotNone(found_plain_cont)

        # Popup quiz without '?' or 'A./B.' must pass filter when has_submit_button=True
        popup_items = [{"text": "Xác nhận lựa chọn của bạn", "center_x": 200, "center_y": 140}, {"text": "Gửi", "center_x": 200, "center_y": 200}]
        ok_popup, _ = ocr_engine.is_potential_quiz(
            popup_items, "Xác nhận lựa chọn của bạn\nGửi", enable_signal_filter=True, has_submit_button=True
        )
        self.assertTrue(ok_popup)
        self.assertTrue(ocr_engine.has_active_quiz_ui(dark_cont_img, reg, popup_items))

        # RapidOCR dropped 'ả'/'ờ' in 6-word '✓ Tr li đúng (1/1 điểm)' & dark forest green checkmark (32,65,16)
        st_tr_li, _ = ocr_engine.detect_answer_feedback(
            [{"text": "✓ Tr li đúng (1/1 điểm)"}],
            "✓ Tr li đúng (1/1 điểm)",
            pre_submit_text="",
        )
        self.assertEqual(st_tr_li, "correct")

        forest_chk_img = Image.new("RGB", (500, 140), (245, 245, 245))
        ImageDraw.Draw(forest_chk_img).ellipse([30, 50, 54, 74], fill=(32, 65, 16))
        st_forest_chk, _ = ocr_engine.detect_answer_feedback(
            [],
            "",
            pre_submit_text="",
            image=forest_chk_img,
            region=ocr_engine.Region(0, 0, 500, 140),
            ocr_engine=fake_chk_ocr,
        )
        self.assertEqual(st_forest_chk, "correct")

        # Pass 3 positional fallback: clicks blank-OCR red white-text button opposite 'Tr li đúng', ignoring 'Gửi'
        opp_reg = ocr_engine.Region(left=0, top=0, width=900, height=500)
        opp_img = Image.new("RGB", (900, 500), (245, 245, 245))
        opp_draw = ImageDraw.Draw(opp_img)
        opp_draw.rectangle([80, 140, 180, 185], fill=(185, 20, 30))  # Gửi at top-left
        opp_draw.rectangle([100, 156, 160, 168], fill=(250, 250, 250))
        opp_draw.rectangle([680, 340, 820, 385], fill=(175, 18, 28))  # CONTINUE at bottom-right (white text)
        opp_draw.rectangle([705, 356, 795, 368], fill=(250, 250, 250))
        opp_items = [
            {"text": "Gửi", "center_x": 130, "center_y": 162, "bbox": [[100, 152], [160, 152], [160, 172], [100, 172]]},
            {"text": "✓ Tr li đúng (1/1 điểm)", "center_x": 200, "center_y": 362, "bbox": [[80, 350], [320, 350], [320, 374], [80, 374]]},
        ]
        fb_anchor = ocr_engine.find_feedback_anchor(opp_items)
        self.assertIsNotNone(fb_anchor)
        opp_btn, opp_method = ocr_engine.find_continue_button(
            opp_img,
            opp_reg,
            opp_items,
            ocr_engine=None,
            feedback_anchor=fb_anchor,
            submit_pos=(130, 162),
        )
        self.assertIsNotNone(opp_btn)
        assert opp_btn is not None
        self.assertEqual(opp_btn["center_x"], 750)
        self.assertIn("đối diện", opp_method)


class TestAISolver(unittest.TestCase):
    def test_parse_json_response_fenced_and_trailing_comma(self) -> None:
        raw = """Dưới đây là kết quả:
```json
{
  "is_quiz": true,
  "question": "Thủ đô của Việt Nam là gì?",
  "answer_letter": "b.",
  "answer_text": "Hà Nội",
  "matched_ocr_index": 2,
  "confidence": "Cao",
  "reason": "Hà Nội là thủ đô của nước CHXHCN Việt Nam.",
}
```
"""
        parsed = ai_solver.parse_json_response(raw)
        self.assertFalse(parsed["_parse_error"])
        self.assertTrue(parsed["is_quiz"])
        self.assertEqual(parsed["answer_letter"], "B")
        self.assertEqual(parsed["answer_text"], "Hà Nội")
        self.assertEqual(parsed["matched_ocr_index"], 2)
        self.assertEqual(parsed["confidence"], "Cao")

    def test_resolve_target_ocr_item_fallback_matching(self) -> None:
        items = [
            {"index": 0, "text": "Thu do cua Viet Nam la gi?", "center_x": 200, "center_y": 100},
            {"index": 1, "text": "A. Da Nang", "center_x": 200, "center_y": 150},
            {"index": 2, "text": "B. Ha Noi", "center_x": 200, "center_y": 200},
            {"index": 3, "text": "C. Hue", "center_x": 200, "center_y": 250},
        ]
        result = {
            "is_quiz": True,
            "answer_letter": "B",
            "answer_text": "Hà Nội",
            "matched_ocr_index": None,
        }
        chosen, _ = ai_solver.resolve_target_ocr_item(items, result)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen["index"], 2)

    def test_prepare_image_base64_resizes_above_1280(self) -> None:
        large_img = Image.new("RGB", (2560, 1440), color=(20, 40, 60))
        b64 = ai_solver.prepare_image_base64(large_img, max_edge=1280)
        import base64
        import io

        decoded = Image.open(io.BytesIO(base64.b64decode(b64)))
        self.assertEqual(decoded.size, (1280, 720))

    @patch("ai_solver.search_web_rag")
    @patch("ai_solver.requests.Session.post")
    def test_solve_quiz_vision_and_rag(self, mock_post: MagicMock, mock_rag: MagicMock) -> None:
        mock_rag.return_value = [
            {"title": "Wikipedia", "snippet": "Thủ đô của Việt Nam là Hà Nội.", "href": "https://example.com"}
        ]
        resp_solve = MagicMock(status_code=200)
        resp_solve.json.return_value = {
            "response": (
                '<think>kiem tra</think>\n{"is_quiz": true, "question": "Thủ đô của Việt Nam là thành phố nào?", '
                '"answer_letter": "A", "answer_text": "Hà Nội", '
                '"matched_ocr_index": 1, "confidence": "Cao", "reason": "Theo thông tin tra cứu."}'
            )
        }
        mock_post.return_value = resp_solve

        solver = ai_solver.AISolver(model="qwen3.5:4b")
        # Clear OCR (default score=1.0) skips redundant Vision query call -> only 1 Ollama call!
        items = [
            {"index": 0, "text": "Thu do cua Viet Nam la thanh pho nao?", "center_x": 300, "center_y": 100, "score": 0.96},
            {"index": 1, "text": "A. Ha Noi", "center_x": 300, "center_y": 160, "score": 0.95},
            {"index": 2, "text": "B. Can Tho", "center_x": 300, "center_y": 210, "score": 0.95},
        ]
        img = Image.new("RGB", (800, 600), color=(0, 0, 0))
        result = solver.solve_quiz(items, image=img, use_vision=True, use_rag=True)

        self.assertTrue(result["is_quiz"])
        self.assertEqual(result["_rag_count"], 1)
        self.assertEqual(result["_target_item"]["index"], 1)
        self.assertEqual(mock_post.call_count, 1)

    @patch("ai_solver.search_web_rag")
    @patch("ai_solver.requests.Session.post")
    def test_solve_quiz_batch_single_ollama_call_and_parallel_rag(
        self, mock_post: MagicMock, mock_rag: MagicMock
    ) -> None:
        mock_rag.return_value = [
            {"title": "Tài liệu", "snippet": "Thông tin tham khảo chính xác.", "href": "https://example.com"}
        ]
        batch_resp = MagicMock(status_code=200)
        batch_resp.json.return_value = {
            "response": """{
              "answers": [
                {"block_id": 1, "is_quiz": true, "question_type": "single_choice", "already_answered": false,
                 "question": "Vấn đề cơ bản của triết học có mấy mặt?", "answer_letter": "B",
                 "answer_text": "Hai mặt.", "matched_ocr_index": 2, "confidence": "Cao", "reason": "Gồm 2 mặt."},
                {"block_id": 2, "is_quiz": true, "question_type": "single_choice", "already_answered": false,
                 "question": "Chủ nghĩa duy tâm gồm có mấy phái?", "answer_letter": "B",
                 "answer_text": "Hai phái.", "matched_ocr_index": 2, "confidence": "Cao", "reason": "Chủ quan và khách quan."}
              ]
            }"""
        }
        mock_post.return_value = batch_resp

        blk1 = ocr_engine.QuestionBlock(
            block_id=1,
            header_text="Câu 1:",
            items=[
                {"index": 0, "text": "Câu 1: Vấn đề cơ bản của triết học có mấy mặt?", "center_x": 200, "center_y": 100},
                {"index": 1, "text": "A. Một mặt.", "center_x": 120, "center_y": 130},
                {"index": 2, "text": "B. Hai mặt.", "center_x": 120, "center_y": 160},
            ],
            full_text="Câu 1: Vấn đề cơ bản của triết học có mấy mặt?\nA. Một mặt.\nB. Hai mặt.",
            top_y=90,
            bottom_y=170,
            option_count=2,
        )
        blk2 = ocr_engine.QuestionBlock(
            block_id=2,
            header_text="Câu 2:",
            items=[
                {"index": 0, "text": "Câu 2: Chủ nghĩa duy tâm gồm có mấy phái?", "center_x": 200, "center_y": 250},
                {"index": 1, "text": "A. Một phái.", "center_x": 120, "center_y": 280},
                {"index": 2, "text": "B. Hai phái.", "center_x": 120, "center_y": 310},
            ],
            full_text="Câu 2: Chủ nghĩa duy tâm gồm có mấy phái?\nA. Một phái.\nB. Hai phái.",
            top_y=240,
            bottom_y=320,
            option_count=2,
        )

        solver = ai_solver.AISolver(model="qwen3.5:4b")
        img = Image.new("RGB", (1000, 600), color=(255, 255, 255))
        results = solver.solve_quiz_batch([blk1, blk2], full_image=img, use_vision=True, use_rag=True)

        # Must solve ALL visible blocks with ONLY 1 Ollama call!
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(mock_rag.call_count, 2)
        self.assertEqual(results[1]["answer_letter"], "B")
        self.assertEqual(results[1]["_target_item"]["center_y"], 160)
        self.assertEqual(results[2]["answer_letter"], "B")
        self.assertEqual(results[2]["_target_item"]["center_y"], 310)

    def test_pick_best_available_model(self) -> None:
        chosen, matched = ai_solver.pick_best_available_model(
            "gemma3:4b", ["qwen3:0.6b", "qwen3:1.7b", "qwen3.5:4b"]
        )
        self.assertEqual(chosen, "qwen3.5:4b")
        self.assertFalse(matched)

        chosen2, matched2 = ai_solver.pick_best_available_model(
            "gemma3:4b", ["qwen3.5:4b", "gemma3:4b"]
        )
        self.assertEqual(chosen2, "gemma3:4b")
        self.assertTrue(matched2)

    def test_essay_parsing_and_danger_button_guard(self) -> None:
        raw_essay = """{
          "is_quiz": true,
          "question_type": "essay",
          "already_answered": false,
          "question": "Trình bày hai mặt của vấn đề cơ bản của triết học.",
          "answer_letter": "",
          "answer_text": "- Mặt thứ nhất (bản thể luận): giữa vật chất và ý thức cái nào có trước.\\n- Mặt thứ hai (nhận thức luận): con người có khả năng nhận thức được thế giới hay không.",
          "matched_ocr_index": 1,
          "confidence": "Cao",
          "reason": "Theo giáo trình Triết học Mác-Lênin."
        }"""
        parsed = ai_solver.parse_json_response(raw_essay)
        self.assertEqual(parsed["question_type"], "essay")
        self.assertIsNone(parsed["matched_ocr_index"])
        self.assertEqual(parsed["matched_ocr_indices"], [])
        self.assertIn("bản thể luận", parsed["answer_text"])

        # Danger button guardrail must refuse to click 'Nộp bài' or 'Bắt đầu'
        danger_items = [
            {"index": 0, "text": "Câu 1: Chọn đáp án?", "center_x": 100, "center_y": 50},
            {"index": 1, "text": "Nộp bài", "center_x": 500, "center_y": 300},
            {"index": 2, "text": "Bắt đầu", "center_x": 500, "center_y": 350},
        ]
        targets, _ = ai_solver.resolve_target_ocr_items(
            danger_items,
            {"question_type": "single_choice", "answer_letter": "", "answer_text": "Nộp bài", "matched_ocr_index": 1},
        )
        self.assertEqual(targets, [])

    def test_checkbox_multi_choice_parsing_matching_and_checked_filter(self) -> None:
        from PIL import ImageDraw

        raw_cb = """{
          "is_quiz": true,
          "question_type": "multi_choice",
          "already_answered": false,
          "question": "Chọn các thành phố trực thuộc trung ương?",
          "answer_letter": "A, C",
          "answer_text": "Hà Nội | Đà Nẵng",
          "matched_ocr_index": 1,
          "matched_ocr_indices": [],
          "confidence": "Cao",
          "reason": "Hà Nội và Đà Nẵng."
        }"""
        parsed = ai_solver.parse_json_response(raw_cb)
        self.assertEqual(parsed["question_type"], "multi_choice")
        self.assertEqual(parsed["answer_letters"], ["A", "C"])
        self.assertEqual(parsed["answer_texts"], ["Hà Nội", "Đà Nẵng"])

        # Checkboxes WITHOUT A/B/C/D letters and with incomplete matched_ocr_indices
        cb_items = [
            {"index": 0, "text": "Chọn tất cả các đáp án đúng:", "center_x": 200, "center_y": 60, "bbox": [[40, 50], [360, 50], [360, 70], [40, 70]]},
            {"index": 1, "text": "Hà Nội", "center_x": 110, "center_y": 110, "bbox": [[60, 100], [160, 100], [160, 120], [60, 120]]},
            {"index": 2, "text": "Nha Trang", "center_x": 110, "center_y": 150, "bbox": [[60, 140], [160, 140], [160, 160], [60, 160]]},
            {"index": 3, "text": "Đà Nẵng", "center_x": 110, "center_y": 190, "bbox": [[60, 180], [160, 180], [160, 200], [60, 200]]},
        ]
        targets, _ = ai_solver.resolve_target_ocr_items(cb_items, parsed)
        self.assertEqual([t["index"] for t in targets], [1, 3])

        # Visual checked-checkbox filter: option 1 already has a blue checked square on the left
        reg = ocr_engine.Region(left=0, top=0, width=400, height=240)
        img = Image.new("RGB", (400, 240), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([36, 102, 50, 116], fill=(37, 99, 235))  # checked blue box for Hà Nội
        draw.rectangle([36, 142, 50, 156], outline=(150, 150, 150))  # unchecked
        draw.rectangle([36, 182, 50, 196], outline=(150, 150, 150))  # unchecked Đà Nẵng

        to_click, already = ocr_engine.filter_unchecked_checkbox_targets(img, reg, cb_items, targets)
        self.assertEqual([t["index"] for t in already], [1])
        self.assertEqual([t["index"] for t in to_click], [3])

    @patch("ai_solver.requests.get")
    def test_search_relevance_filter_and_bing_rss_cache(self, mock_get: MagicMock) -> None:
        ai_solver._SEARCH_CACHE.clear()
        q = "Chủ nghĩa duy vật chất phác là kết quả nhận thức của các nhà triết học duy vật thời nào"
        self.assertLess(
            ai_solver._search_relevance_score(
                q, "Claire Danes - Wikipedia", "Claire Catherine Danes is an American actress"
            ),
            0.30,
        )
        self.assertGreaterEqual(
            ai_solver._search_relevance_score(
                q,
                "Chủ nghĩa duy vật chất phác thời cổ đại",
                "Chủ nghĩa duy vật chất phác là kết quả nhận thức của các nhà triết học duy vật thời cổ đại.",
            ),
            0.50,
        )

        rss_xml = """<?xml version="1.0" encoding="utf-8" ?>
        <rss version="2.0"><channel>
          <item>
            <title>Claire Danes - Wikipedia</title>
            <description>American actress born in 1979</description>
            <link>https://en.wikipedia.org/wiki/Claire_Danes</link>
          </item>
          <item>
            <title>Chủ nghĩa duy vật chất phác là gì?</title>
            <description>Chủ nghĩa duy vật chất phác là kết quả nhận thức của các nhà triết học duy vật thời cổ đại.</description>
            <link>https://example.com/1</link>
          </item>
          <item>
            <title>Các hình thức cơ bản của chủ nghĩa duy vật</title>
            <description>Gồm duy vật chất phác thời cổ đại, duy vật siêu hình và duy vật biện chứng.</description>
            <link>https://example.com/2</link>
          </item>
        </channel></rss>"""
        mock_get.return_value = MagicMock(status_code=200, text=rss_xml)

        hits1 = ai_solver.search_web_rag(q, max_results=3)
        hits2 = ai_solver.search_web_rag(q, max_results=3)
        self.assertEqual(len(hits1), 2)
        self.assertNotIn("Claire Danes", hits1[0]["title"])
        self.assertEqual(hits1, hits2)
        # Second identical search hits in-memory cache (0ms)
        self.assertEqual(mock_get.call_count, 1)

    @patch("ai_solver.requests.Session.post")
    @patch("ai_solver.requests.Session.get")
    def test_unload_all_models_sends_keep_alive_zero(
        self, mock_get: MagicMock, mock_post: MagicMock
    ) -> None:
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: {"models": [{"name": "qwen3.5:4b"}]},
        )
        mock_post.return_value = MagicMock(status_code=200)

        solver = ai_solver.AISolver()
        ok, msg = solver.unload_all_models()
        self.assertTrue(ok)
        self.assertIn("qwen3.5:4b", msg)
        mock_post.assert_called_once()
        sent_json = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent_json["model"], "qwen3.5:4b")
        self.assertEqual(sent_json["keep_alive"], 0)

    @patch("ai_solver.subprocess.Popen")
    @patch("ai_solver.find_ollama_executable", return_value="C:\\Ollama\\ollama.exe")
    @patch("ai_solver.AISolver.check_connection")
    def test_start_ollama_server_sets_single_parallel_slot(
        self,
        mock_check: MagicMock,
        _mock_exe: MagicMock,
        mock_popen: MagicMock,
    ) -> None:
        mock_check.side_effect = [
            (False, [], "offline"),
            (True, ["qwen3.5:4b"], "ok"),
        ]
        ok, _ = ai_solver.start_ollama_server(wait_seconds=2.0)
        self.assertTrue(ok)
        env = mock_popen.call_args.kwargs["env"]
        self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "1")
        self.assertEqual(env["OLLAMA_MAX_LOADED_MODELS"], "1")
        self.assertEqual(env["OLLAMA_CONTEXT_LENGTH"], "4096")

    def test_flashrank_rerank_and_pipelined_batch_callback(self) -> None:
        q = "Vấn đề cơ bản của triết học Mác-Lênin có mấy mặt"
        snippets = [
            {"title": "Dự báo thời tiết", "snippet": "Hôm nay trời nắng nhẹ, nhiệt độ 28 độ C.", "href": ""},
            {
                "title": "Triết học Mác-Lênin Chương 1",
                "snippet": "Theo Ph. Ăngghen, vấn đề cơ bản lớn của mọi triết học có hai mặt: bản thể luận và nhận thức luận.",
                "href": "",
            },
        ]
        ranked = ai_solver.rerank_rag_snippets(q, snippets, top_k=2)
        self.assertEqual(len(ranked), 2)
        self.assertIn("Triết học", ranked[0]["title"])

        # Verify pipelined on_chunk_ready fires per 3-question micro-batch in order
        blocks = [
            ocr_engine.QuestionBlock(
                block_id=i,
                header_text=f"Câu {i}:",
                items=[
                    {"index": 0, "text": f"Câu {i}: Câu hỏi mẫu số {i}?", "center_x": 200, "center_y": 100 * i},
                    {"index": 1, "text": "A. Đáp án A", "center_x": 150, "center_y": 100 * i + 30},
                ],
                full_text=f"Câu {i}: Câu hỏi mẫu số {i}?\nA. Đáp án A",
                top_y=100 * i - 10,
                bottom_y=100 * i + 40,
                option_count=1,
            )
            for i in range(1, 5)
        ]

        chunk_events: list[list[int]] = []

        def fake_post(*_args: object, **kwargs: object) -> MagicMock:
            prompt = kwargs["json"]["prompt"]
            bids = [int(b) for b in __import__("re").findall(r"block_id=(\d+)", prompt)]
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "response": __import__("json").dumps(
                    {
                        "answers": [
                            {
                                "block_id": bid,
                                "is_quiz": True,
                                "question_type": "single_choice",
                                "already_answered": False,
                                "question": f"Câu {bid}",
                                "answer_letter": "A",
                                "answer_text": "Đáp án A",
                                "matched_ocr_index": 1,
                                "confidence": "Cao",
                                "reason": "OK",
                            }
                            for bid in bids
                        ]
                    }
                )
            }
            return resp

        solver = ai_solver.AISolver(model="qwen3.5:4b")
        with patch("ai_solver.requests.Session.post", side_effect=fake_post):
            res = solver.solve_quiz_batch(
                blocks,
                use_vision=False,
                use_rag=False,
                on_chunk_ready=lambda ch, _m: chunk_events.append([b.block_id for b in ch]),
            )
        self.assertEqual(chunk_events, [[1, 2, 3], [4]])
        self.assertEqual(len(res), 4)

    @patch("ai_solver.search_web_rag")
    @patch("ai_solver.requests.Session.post")
    def test_prefer_local_kb_skips_web_and_returns_excerpts(
        self, mock_post: MagicMock, mock_web_rag: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            doc_path = tmp / "giao_trinh.txt"
            doc_path.write_text(
                "Chiến thắng Điện Biên Phủ diễn ra ngày 7 tháng 5 năm 1954.\n\n"
                "Hà Nội là thủ đô của Việt Nam.\n\n"
                "Sông Mê Kông chảy qua đồng bằng sông Cửu Long.",
                encoding="utf-8",
            )
            kb = local_rag.LocalKnowledgeBase(index_path=tmp / "index.json")
            kb.add_file(doc_path)

            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "response": (
                    '{"is_quiz": true, "question": "Chiến thắng Điện Biên Phủ năm nào?", '
                    '"answer_letter": "B", "answer_text": "1954", '
                    '"matched_ocr_index": 2, "confidence": "Cao", "reason": "Theo giáo trình."}'
                )
            }
            mock_post.return_value = resp

            solver = ai_solver.AISolver(model="qwen3.5:4b")
            items = [
                {"index": 0, "text": "Chiến thắng Điện Biên Phủ diễn ra vào năm nào?", "center_x": 200, "center_y": 100, "score": 0.98},
                {"index": 1, "text": "A. 1945", "center_x": 150, "center_y": 140, "score": 0.98},
                {"index": 2, "text": "B. 1954", "center_x": 150, "center_y": 180, "score": 0.98},
            ]
            result = solver.solve_quiz(
                items,
                use_vision=False,
                use_rag=True,
                local_kb=kb,
                use_local_rag=True,
                prefer_local_kb=True,
            )
            # Local KB matched strongly -> online web search must be skipped!
            mock_web_rag.assert_not_called()
            self.assertGreaterEqual(len(result["_local_excerpts"]), 1)
            self.assertIn("1954", result["_local_excerpts"][0]["snippet"])


class TestMouseController(unittest.TestCase):
    def test_failsafe_enabled_and_bezier_path_reaches_target(self) -> None:
        self.assertTrue(pyautogui.FAILSAFE)
        path = mouse_controller.generate_bezier_path((100, 100), (650, 420), steps=25)
        self.assertEqual(len(path), 25)
        self.assertEqual(path[-1], (650, 420))

    def test_pick_target_point_stays_inside_bbox(self) -> None:
        bbox = [[200, 300], [400, 300], [400, 340], [200, 340]]
        for _ in range(30):
            tx, ty = mouse_controller.pick_target_point(300, 320, bbox=bbox)
            self.assertGreaterEqual(tx, 230)
            self.assertLessEqual(tx, 370)
            self.assertGreaterEqual(ty, 306)
            self.assertLessEqual(ty, 334)

    def test_dry_run_does_not_click(self) -> None:
        ctrl = mouse_controller.MouseController()
        tx, ty = ctrl.move_and_click(500, 400, dry_run=True)
        self.assertIsInstance(tx, int)
        self.assertIsInstance(ty, int)

    @patch("mouse_controller.time.sleep")
    @patch("mouse_controller.pyautogui.click")
    @patch("mouse_controller.pyautogui.failSafeCheck")
    @patch("mouse_controller.pyautogui.moveTo")
    @patch("mouse_controller.set_cursor_pos_physical")
    @patch("mouse_controller.get_cursor_pos_physical")
    @patch("mouse_controller.pick_target_point", return_value=(2200, 450))
    def test_cross_dpi_drift_realigned_before_click(
        self,
        _mock_pick: MagicMock,
        mock_get_pos: MagicMock,
        mock_set_pos: MagicMock,
        _mock_move: MagicMock,
        _mock_failsafe: MagicMock,
        mock_click: MagicMock,
        _mock_sleep: MagicMock,
    ) -> None:
        # Simulate start at (300, 300), drifted end at (2150, 440), then corrected to (2200, 450)
        mock_get_pos.side_effect = [(300, 300), (2150, 440), (2200, 450)]
        ctrl = mouse_controller.MouseController()
        tx, ty = ctrl.move_and_click(2200, 450)

        self.assertEqual((tx, ty), (2200, 450))
        mock_set_pos.assert_called_once_with(2200, 450)
        mock_click.assert_called_once_with(button="left")

    def test_scroll_calibrator_adapts_across_resolutions_and_calibrates(self) -> None:
        cal = mouse_controller.ScrollCalibrator(initial_px_per_notch=100.0)
        reg_2k = ocr_engine.Region(left=0, top=0, width=2560, height=1440)
        blk1 = ocr_engine.QuestionBlock(
            block_id=1,
            header_text="Câu 1:",
            items=[{"index": 0, "text": "Câu 1: Nội dung dài của câu hỏi 1?", "center_x": 320, "center_y": 200}],
            full_text="Câu 1: Nội dung dài của câu hỏi 1?",
            top_y=180,
            bottom_y=360,
            option_count=4,
        )
        blk_cut = ocr_engine.QuestionBlock(
            block_id=2,
            header_text="Câu 6:",
            items=[{"index": 0, "text": "Thuyết triết học nào chỉ thừa nhận một thực thể?", "center_x": 340, "center_y": 1240}],
            full_text="Câu 6:\nThuyết triết học nào chỉ thừa nhận một thực thể?",
            top_y=1210,
            bottom_y=1420,
            option_count=3,
            is_cut_off=True,
        )
        plan = cal.compute_scroll_plan(reg_2k, [blk1, blk_cut], cut_off_block=blk_cut)
        # On 2K, bringing y=1210 up to ~11% (~158px) needs ~1052px (much larger than old fixed -560!)
        self.assertGreaterEqual(plan.desired_px, 950)
        self.assertLess(plan.wheel_amount, -1000)
        self.assertIn("Thuyết triết học", plan.anchor_text)

        # Simulate real browser moving 720px for -960 wheel units (8 notches -> 90 px/notch)
        new_ppn = cal.update_calibration(before_y=1240, after_y=520, wheel_amount=-960)
        self.assertEqual(new_ppn, 90.0)
        self.assertTrue(cal.calibrated)

        # On a small half-screen 720p window, desired_px scales down proportionally so no questions are skipped
        reg_half = ocr_engine.Region(left=0, top=0, width=640, height=680)
        plan_small = cal.compute_scroll_plan(reg_half, [blk1], cut_off_block=None)
        self.assertLessEqual(plan_small.desired_px, int(680 * 0.86))
        self.assertGreaterEqual(plan_small.desired_px, int(680 * 0.25))


class TestDisplayUtilsAndOverlay(unittest.TestCase):
    def test_enumerate_monitors_and_find_rect(self) -> None:
        mons = display_utils.enumerate_monitors()
        self.assertGreaterEqual(len(mons), 1)
        self.assertTrue(all(m.width > 0 and m.height > 0 for m in mons))

        fake_mons = [
            display_utils.MonitorInfo(1, "DISPLAY1", 0, 0, 1920, 1080, 120, 120, 125, True),
            display_utils.MonitorInfo(2, "DISPLAY2", 1920, 0, 2560, 1440, 96, 96, 100, False),
        ]
        found = display_utils.find_monitor_for_rect(2100, 200, 600, 400, fake_mons)
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.index, 2)
        self.assertEqual(found.scale_pct, 100)

        # Safe full-screen bounds must exclude top browser chrome and Windows taskbar (rcWork)
        mon_125 = display_utils.MonitorInfo(
            1, "DISPLAY1", 0, 0, 1920, 1080, 120, 120, 125, True,
            work_left=0, work_top=0, work_width=1920, work_height=1020,
        )
        sx, sy, sw, sh = display_utils.compute_fullscreen_safe_region(mon_125)
        self.assertGreater(sx, 0)
        self.assertGreaterEqual(sy, 100)
        self.assertLess(sx + sw, 1920)
        self.assertLess(sy + sh, 1020)

        mon_100 = display_utils.MonitorInfo(
            1, "DISPLAY1", 0, 0, 1280, 720, 96, 96, 100, True,
            work_left=0, work_top=0, work_width=1280, work_height=680,
        )
        _, sy2, _, sh2 = display_utils.compute_fullscreen_safe_region(mon_100)
        self.assertGreaterEqual(sy2, 80)
        self.assertLess(sy2 + sh2, 680)

    def test_glow_overlay_lifecycle_headless(self) -> None:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        overlay = overlay_glow.ActiveBorderOverlay(root)
        mon = display_utils.MonitorInfo(1, "DISPLAY1", 0, 0, 1280, 720, 96, 96, 100, True)
        reg = ocr_engine.Region(left=100, top=100, width=400, height=300)

        overlay.show(mon, region=reg, state="monitoring")
        self.assertTrue(overlay.is_visible)
        self.assertEqual(overlay.state, "monitoring")
        self.assertEqual(len(overlay._monitor_strips), 4)
        self.assertEqual(len(overlay._region_strips), 4)
        self.assertGreater(len(overlay._edge_segments), 30)
        self.assertIsNotNone(overlay._pill_win)

        overlay.set_state("thinking")
        self.assertEqual(overlay.state, "thinking")

        overlay.set_state("clicked", flash_seconds=1.0, pill_text="✓ Đáp án A")
        self.assertEqual(overlay.state, "clicked")

        overlay.hide()
        self.assertFalse(overlay.is_visible)
        self.assertEqual(len(overlay._monitor_strips), 0)
        self.assertIsNone(overlay._pill_win)
        overlay.destroy()
        root.destroy()


class TestLocalRAGAndHotkeys(unittest.TestCase):
    def test_local_knowledge_base_add_and_bm25_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            doc_path = tmp / "on_tap_lich_su.txt"
            doc_path.write_text(
                "Chiến thắng Điện Biên Phủ diễn ra vào ngày 7 tháng 5 năm 1954.\n\n"
                "Thủ đô của nước Cộng hòa Xã hội Chủ nghĩa Việt Nam là Hà Nội, "
                "nằm bên bờ sông Hồng.",
                encoding="utf-8",
            )
            kb = local_rag.LocalKnowledgeBase(index_path=tmp / "index.json")
            name, count = kb.add_file(doc_path)
            self.assertEqual(name, "on_tap_lich_su.txt")
            self.assertGreaterEqual(count, 1)

            # Accent-stripped OCR query still matches accented Vietnamese doc
            hits = kb.search("Chien thang Dien Bien Phu dien ra nam nao", top_k=2)
            self.assertGreaterEqual(len(hits), 1)
            self.assertIn("1954", hits[0]["snippet"])

            kb.clear()
            self.assertEqual(kb.total_chunks, 0)

    def test_hotkey_manager_lifecycle(self) -> None:
        mgr = hotkeys.GlobalHotkeyManager(lambda: None, lambda: None, lambda: None)
        self.assertFalse(mgr.is_running)
        mgr.stop()
        self.assertFalse(mgr.is_running)


class TestIconAndAppBootstrap(unittest.TestCase):
    def test_dpi_awareness_callable(self) -> None:
        mode = app_main.enable_dpi_awareness()
        self.assertIsInstance(mode, str)

    def test_generate_app_icon_creates_valid_ico(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            icon_file = Path(tmpdir) / "test_icon.ico"
            out = create_shortcut.generate_app_icon(icon_file)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 1000)
            with Image.open(out) as ico:
                self.assertEqual(ico.format, "ICO")

    @patch("ui.GlobalHotkeyManager.start", return_value=(True, "mocked"))
    @patch("ui.VisualQuizApp.check_ollama_async")
    def test_ui_smoke_instantiation(self, _mock_check: MagicMock, _mock_hk: MagicMock) -> None:
        import tkinter as tk
        from ui import VisualQuizApp

        root = tk.Tk()
        root.withdraw()
        app = VisualQuizApp(root=root)
        self.assertTrue(bool(app.var_topmost.get()))
        self.assertTrue(bool(app.var_glow_border.get()))
        self.assertTrue(bool(app.var_use_local_rag.get()))
        self.assertTrue(bool(app.var_auto_submit_continue.get()))
        self.assertFalse(bool(app.var_auto_next_lesson.get()))
        self.assertEqual(app.var_interval.get(), "1.0")
        self.assertEqual(app._get_interval(), 1.0)
        app.select_fullscreen_region()
        self.assertIsNotNone(app.region)
        assert app.region is not None and app.active_monitor is not None
        self.assertGreaterEqual(app.region.top, app.active_monitor.top + 80)
        self.assertLessEqual(app.region.top + app.region.height, app.active_monitor.bottom)
        app.close()

    @patch("ui.time.sleep")
    @patch("ui.GlobalHotkeyManager.start", return_value=(True, "mocked"))
    @patch("ui.VisualQuizApp.check_ollama_async")
    def test_auto_submit_red_and_continue_on_correct(
        self,
        _mock_check: MagicMock,
        _mock_hk: MagicMock,
        _mock_sleep: MagicMock,
    ) -> None:
        from PIL import ImageDraw
        import tkinter as tk
        from ui import VisualQuizApp

        root = tk.Tk()
        root.withdraw()
        app = VisualQuizApp(root=root, self_test=True)
        app.var_auto_click.set(True)
        app.var_auto_submit_continue.set(True)

        reg = ocr_engine.Region(left=0, top=0, width=800, height=400)
        img = Image.new("RGB", (800, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([60, 310, 140, 345], fill=(205, 18, 28))    # Red Gửi
        draw.rectangle([620, 310, 730, 345], fill=(215, 22, 32))  # Red CONTINUE

        gui_item = {"index": 3, "text": "Gửi", "center_x": 100, "center_y": 327, "bbox": [[60, 310], [140, 310], [140, 345], [60, 345]]}
        cont_item = {"index": 4, "text": "CONTINUE", "center_x": 675, "center_y": 327, "bbox": [[620, 310], [730, 310], [730, 345], [620, 345]]}

        app.ocr_engine.scan_region = MagicMock(
            side_effect=[
                (img, [gui_item], "Câu 1: Thủ đô Việt Nam?\nA. Hà Nội\nGửi"),
                (img, [gui_item, {"index": 5, "text": "Trả lời đúng!"}, cont_item], "Câu 1: Thủ đô Việt Nam?\nTrả lời đúng!\nCONTINUE"),
            ]
        )
        app.mouse_controller.move_and_click = MagicMock(side_effect=[(120, 180), (100, 327), (675, 327)])

        result = {
            "is_quiz": True,
            "question_type": "single_choice",
            "already_answered": False,
            "question": "Thủ đô Việt Nam?",
            "answer_letter": "A",
            "answer_text": "Hà Nội",
            "confidence": "Cao",
            "reason": "OK",
            "_target_items": [
                {"index": 1, "text": "A. Hà Nội", "center_x": 120, "center_y": 180, "bbox": [[80, 170], [200, 170], [200, 190], [80, 190]]}
            ],
            "_match_method": "Exact",
        }
        acted = app._apply_solved_result(result, reg, one_shot=True)
        self.assertTrue(acted)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 3)

        # If feedback is incorrect, CONTINUE must NOT be clicked
        app.ocr_engine.scan_region = MagicMock(
            side_effect=[
                (img, [gui_item], "Câu 1: Thủ đô Việt Nam?\nGửi"),
                (img, [gui_item, {"index": 5, "text": "Trả lời sai!"}, cont_item], "Câu 1: Thủ đô Việt Nam?\nTrả lời sai!\nCONTINUE"),
            ]
        )
        app.mouse_controller.move_and_click = MagicMock(side_effect=[(120, 180), (100, 327)])
        app._apply_solved_result(result, reg, one_shot=True)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 2)

        # Multi-choice checkbox: clicks BOTH unchecked checkboxes -> red Gửi -> red CONTINUE
        cb_result = {
            "is_quiz": True,
            "question_type": "multi_choice",
            "already_answered": False,
            "question": "Chọn các đáp án đúng?",
            "answer_letter": "A, B",
            "answer_text": "Ý 1 | Ý 2",
            "confidence": "Cao",
            "reason": "OK",
            "_target_items": [
                {"index": 1, "text": "Ý 1", "center_x": 120, "center_y": 140, "bbox": [[80, 130], [200, 130], [200, 150], [80, 150]]},
                {"index": 2, "text": "Ý 2", "center_x": 120, "center_y": 180, "bbox": [[80, 170], [200, 170], [200, 190], [80, 190]]},
            ],
            "_match_method": "Checkbox",
        }
        app.ocr_engine.scan_region = MagicMock(
            side_effect=[
                (img, [gui_item], "Chọn các đáp án đúng?\nGửi"),
                (img, [gui_item, {"index": 5, "text": "Chính xác!"}, cont_item], "Chọn các đáp án đúng?\nChính xác!\nCONTINUE"),
            ]
        )
        app.mouse_controller.move_and_click = MagicMock(
            side_effect=[(120, 140), (120, 180), (100, 327), (675, 327)]
        )
        acted_cb = app._apply_solved_result(cb_result, reg, one_shot=True, image=img)
        self.assertTrue(acted_cb)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 4)

        # Dark-hovered / non-red CONTINUE button after 'Trả lời đúng!' must still be clicked
        hover_img = Image.new("RGB", (800, 400), (255, 255, 255))
        hover_draw = ImageDraw.Draw(hover_img)
        hover_draw.rectangle([60, 310, 140, 345], fill=(205, 18, 28))     # Red Gửi
        hover_draw.rectangle([620, 310, 730, 345], fill=(120, 120, 128))  # Non-red hovered CONTINUE
        app.ocr_engine.scan_region = MagicMock(
            side_effect=[
                (hover_img, [gui_item], "Câu 1: Thủ đô Việt Nam?\nGửi"),
                (
                    hover_img,
                    [gui_item, {"index": 5, "text": "✓ Trả lời đúng!"}, cont_item],
                    "Câu 1: Thủ đô Việt Nam?\n✓ Trả lời đúng!\nCONTINUE",
                ),
            ]
        )
        app.mouse_controller.move_and_click = MagicMock(side_effect=[(120, 180), (100, 327), (675, 327)])
        app._last_continue_click_ts = 0.0
        acted_hover = app._apply_solved_result(result, reg, one_shot=True)
        self.assertTrue(acted_hover)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 3)

        # Dangling CONTINUE recovery clicks when 'Trả lời đúng!' + 'CONTINUE' are already visible
        app._last_continue_click_ts = 0.0
        app.mouse_controller.move_and_click = MagicMock(return_value=(675, 327))
        did_dangling = app._try_click_dangling_continue(
            hover_img,
            [{"index": 5, "text": "✓ Trả lời đúng!"}, cont_item],
            "✓ Trả lời đúng!\nCONTINUE",
            reg,
        )
        self.assertTrue(did_dangling)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 1)

        # Dangling recovery must ALSO work when 'Tr li đúng (1/1 điểm)' is in OCR items
        # and red white-text 'CONTINUE' is ONLY visible visually opposite it (missed by full-screen OCR)
        opp_dang_img = Image.new("RGB", (800, 400), (245, 245, 245))
        od = ImageDraw.Draw(opp_dang_img)
        od.rectangle([60, 110, 140, 145], fill=(185, 20, 30))   # Gửi above
        od.rectangle([80, 122, 120, 133], fill=(250, 250, 250))
        od.rectangle([580, 290, 720, 335], fill=(175, 18, 28))  # Unlabeled red CONTINUE on bottom-right
        od.rectangle([605, 306, 695, 318], fill=(250, 250, 250))
        app._last_continue_click_ts = 0.0
        app.ocr_engine.scan_image = MagicMock(return_value=([], ""))
        app.mouse_controller.move_and_click = MagicMock(return_value=(650, 312))
        did_opp_dang = app._try_click_dangling_continue(
            opp_dang_img,
            [
                {"index": 0, "text": "Gửi", "center_x": 100, "center_y": 127, "bbox": [[80, 118], [120, 118], [120, 136], [80, 136]]},
                {"index": 1, "text": "✓ Tr li đúng (1/1 điểm)", "center_x": 180, "center_y": 312, "bbox": [[60, 300], [300, 300], [300, 324], [60, 324]]},
            ],
            "Gửi\n✓ Tr li đúng (1/1 điểm)",
            reg,
        )
        self.assertTrue(did_opp_dang)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 1)
        app.close()


class TestLessonNavigator(unittest.TestCase):
    @staticmethod
    def _make_sequence_screen(
        tab_specs: list[tuple[str, bool]],
        timestamp_text: str = "15:22 / 15:23",
    ) -> tuple[Image.Image, ocr_engine.Region, list[dict[str, object]]]:
        from PIL import ImageDraw

        img = Image.new("RGB", (1200, 720), (245, 247, 250))
        d = ImageDraw.Draw(img)
        x0, y0, tw, th = 140, 28, 72, 34
        for idx, (kind, is_active) in enumerate(tab_specs):
            tx = x0 + idx * (tw + 1)
            bg = (188, 16, 28) if is_active else (255, 255, 255)
            fg = (255, 255, 255) if is_active else (40, 40, 40)
            d.rectangle([tx, y0, tx + tw, y0 + th], fill=bg, outline=(200, 200, 200))
            cx, cy = tx + tw // 2, y0 + th // 2
            if kind == "pencil":
                d.rectangle([cx - 8, cy - 5, cx + 4, cy + 7], outline=fg, width=2)
                d.line([(cx - 1, cy + 1), (cx + 8, cy - 8)], fill=fg, width=2)
                d.line([(cx, cy + 2), (cx + 9, cy - 7)], fill=fg, width=2)
            else:
                d.rectangle([cx - 8, cy - 7, cx + 8, cy + 7], outline=fg, width=2)
                d.line([(cx - 4, cy - 7), (cx - 4, cy + 7)], fill=fg, width=1)
                d.line([(cx + 4, cy - 7), (cx + 4, cy + 7)], fill=fg, width=1)
                d.line([(cx - 4, cy), (cx + 4, cy)], fill=fg, width=1)
                for dy in (-4, 0, 4):
                    d.line([(cx - 8, cy + dy), (cx - 4, cy + dy)], fill=fg, width=1)
                    d.line([(cx + 4, cy + dy), (cx + 8, cy + dy)], fill=fg, width=1)

        # Enabled 'Trang sau >' text contrast box & dark video player + control bar
        d.rectangle([1010, 32, 1110, 58], fill=(255, 255, 255), outline=(180, 180, 180))
        d.line([(1025, 45), (1095, 45)], fill=(30, 30, 30), width=3)
        d.rectangle([140, 180, 1040, 660], fill=(18, 28, 48))
        d.rectangle([140, 620, 1040, 660], fill=(15, 15, 18))

        reg = ocr_engine.Region(0, 0, 1200, 720)
        ocr_items: list[dict[str, object]] = [
            {"index": 0, "text": "< Trang trước", "center_x": 920, "center_y": 45, "bbox": [[870, 32], [970, 32], [970, 58], [870, 58]]},
            {"index": 1, "text": "Trang sau >", "center_x": 1060, "center_y": 45, "bbox": [[1010, 32], [1110, 32], [1110, 58], [1010, 58]]},
            {"index": 2, "text": "Video", "center_x": 165, "center_y": 155, "bbox": [[140, 145], [190, 145], [190, 165], [140, 165]]},
            {"index": 3, "text": timestamp_text, "center_x": 230, "center_y": 640, "bbox": [[185, 632], [275, 632], [275, 648], [185, 648]]},
        ]
        return img, reg, ocr_items

    def test_timestamp_parsing_and_tab_classification(self) -> None:
        p1 = lesson_navigator.parse_timestamp_text("15:22/15:23")
        self.assertIsNotNone(p1)
        assert p1 is not None
        self.assertEqual((p1[0], p1[1]), (922, 923))

        p2 = lesson_navigator.parse_timestamp_text("01:02:10 / 01:02:11")
        self.assertIsNotNone(p2)
        assert p2 is not None
        self.assertEqual((p2[0], p2[1]), (3730, 3731))

        # Active on tab #0 (pencil), with another pencil at #1 and 3 films at #2..#4
        img1, reg1, ocr1 = self._make_sequence_screen(
            [("pencil", True), ("pencil", False), ("film", False), ("film", False), ("film", False)]
        )
        tabs1 = lesson_navigator.parse_lesson_tabs(img1, reg1, ocr1)
        self.assertEqual(len(tabs1), 5)
        self.assertEqual([t.kind for t in tabs1], ["pencil", "pencil", "film", "film", "film"])
        self.assertTrue(tabs1[0].is_active)

        tracker = lesson_navigator.LessonNavigationTracker(confirm_frames=2)
        next_btn = lesson_navigator.find_next_page_button(img1, reg1, ocr1)
        self.assertIsNotNone(next_btn)

        # Next action when another pencil tab exists to the right -> click next pencil tab (#1)
        act1 = tracker.decide_next_tab_action(tabs1, next_page_btn=next_btn)
        self.assertEqual(act1.action, "click_pencil_tab")
        self.assertEqual(act1.tab_index, 1)

        # Active on last pencil tab (#1), only films #2..#4 remain -> click RIGHTMOST film (#4)
        img2, reg2, ocr2 = self._make_sequence_screen(
            [("pencil", False), ("pencil", True), ("film", False), ("film", False), ("film", False)]
        )
        tabs2 = lesson_navigator.parse_lesson_tabs(img2, reg2, ocr2)
        act2 = tracker.decide_next_tab_action(tabs2, next_page_btn=next_btn)
        self.assertEqual(act2.action, "click_last_film_tab")
        self.assertEqual(act2.tab_index, 4)

        # Mid-lesson start: user manually picked tab #1 (red), tab #0 is left (ignored!), tab #2 is next pencil
        img3, reg3, ocr3 = self._make_sequence_screen(
            [("pencil", False), ("pencil", True), ("pencil", False), ("film", False), ("film", False)]
        )
        tabs3 = lesson_navigator.parse_lesson_tabs(img3, reg3, ocr3)
        self.assertEqual([t.kind for t in tabs3], ["pencil", "pencil", "pencil", "film", "film"])
        act3 = tracker.decide_next_tab_action(tabs3, next_page_btn=next_btn)
        self.assertEqual(act3.action, "click_pencil_tab")
        self.assertEqual(act3.tab_index, 2)  # strictly left-to-right from active red #1, never backward to #0

        # Lone stray red box near top with no nav alignment & no adjacent tabs must be ignored
        stray_img = Image.new("RGB", (1200, 720), (245, 247, 250))
        from PIL import ImageDraw

        ImageDraw.Draw(stray_img).rectangle([100, 40, 160, 72], fill=(210, 24, 34))
        self.assertEqual(lesson_navigator.parse_lesson_tabs(stray_img, reg1, []), [])

    @patch("ui.GlobalHotkeyManager.start", return_value=(True, "mocked"))
    @patch("ui.VisualQuizApp.check_ollama_async")
    def test_ui_auto_lesson_navigation_full_cycle(
        self,
        _mock_check: MagicMock,
        _mock_hk: MagicMock,
    ) -> None:
        import tkinter as tk
        from ui import VisualQuizApp

        root = tk.Tk()
        root.withdraw()
        app = VisualQuizApp(root=root, self_test=True)
        app.mouse_controller.move_and_click = MagicMock(
            side_effect=lambda center_x, center_y, bbox=None: (center_x, center_y)
        )

        # When toggle is OFF (default), auto navigation MUST do nothing even if video ended
        img_end, reg, ocr_end = self._make_sequence_screen(
            [("pencil", False), ("pencil", True), ("film", False), ("film", False), ("film", False)],
            timestamp_text="15:22 / 15:23",
        )
        self.assertFalse(bool(app.var_auto_next_lesson.get()))
        self.assertFalse(app._step_auto_lesson_navigation(img_end, ocr_end, reg))
        self.assertFalse(app._step_auto_lesson_navigation(img_end, ocr_end, reg))
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 0)

        app.var_auto_next_lesson.set(True)

        # Step 1: Video ended at tab #1 (last pencil) -> 2 frames confirm -> clicks rightmost film tab #4
        self.assertFalse(app._step_auto_lesson_navigation(img_end, ocr_end, reg))  # frame 1 confirm
        self.assertTrue(app._step_auto_lesson_navigation(img_end, ocr_end, reg))   # frame 2 -> click tab #4
        self.assertTrue(app.lesson_nav.awaiting_next_page_after_film)

        # Step 2: After cooldown, clicks 'Trang sau >'
        app.lesson_nav.cooldown_until = 0.0
        self.assertTrue(app._step_auto_lesson_navigation(img_end, ocr_end, reg))
        self.assertTrue(app.lesson_nav.awaiting_play_after_nav)

        # Step 3: On new page with video paused at 0:00 / 10:00 -> clicks Play!
        app.lesson_nav.cooldown_until = 0.0
        img_new, _, ocr_new = self._make_sequence_screen(
            [("pencil", True), ("pencil", False), ("film", False)],
            timestamp_text="0:00 / 10:00",
        )
        self.assertTrue(app._step_auto_lesson_navigation(img_new, ocr_new, reg))
        self.assertFalse(app.lesson_nav.awaiting_play_after_nav)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 3)

        # Step 4: Detect YouTube red Play button on paused video & click it even without timestamp
        from PIL import ImageDraw

        yt_img = Image.new("RGB", (1000, 600), (240, 244, 248))
        yd = ImageDraw.Draw(yt_img)
        yd.rectangle([150, 150, 850, 520], fill=(20, 30, 50))
        yd.rounded_rectangle([466, 311, 534, 359], radius=10, fill=(220, 20, 20))
        yd.polygon([(492, 323), (492, 347), (512, 335)], fill=(255, 255, 255))
        app.lesson_nav.reset()
        app.lesson_nav.cooldown_until = 0.0
        self.assertTrue(
            app._step_auto_lesson_navigation(yt_img, [], ocr_engine.Region(0, 0, 1000, 600))
        )
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 4)

        # Step 5: Detect unhovered dark-charcoal YouTube Play button (#212121) & click it
        yt_dark = Image.new("RGB", (1000, 600), (240, 244, 248))
        yd2 = ImageDraw.Draw(yt_dark)
        yd2.rectangle([150, 150, 850, 520], fill=(32, 65, 130))
        yd2.rounded_rectangle([466, 311, 534, 359], radius=10, fill=(33, 33, 33))
        yd2.polygon([(492, 323), (492, 347), (512, 335)], fill=(255, 255, 255))
        app.lesson_nav.reset()
        app.lesson_nav.cooldown_until = 0.0
        self.assertTrue(
            app._step_auto_lesson_navigation(yt_dark, [], ocr_engine.Region(0, 0, 1000, 600))
        )
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 5)

        # Step 6: Quiz guardrail refuses to click another tab if red 'Gửi' button is on screen
        q_img, _, q_ocr = self._make_sequence_screen(
            [("pencil", True), ("pencil", False), ("film", False)],
            timestamp_text="15:23 / 15:23",
        )
        qd = ImageDraw.Draw(q_img)
        qd.rectangle([160, 400, 260, 440], fill=(208, 34, 52))
        q_ocr.append(
            {
                "text": "Gửi",
                "center_x": 210,
                "center_y": 420,
                "bbox": [[190, 410], [230, 410], [230, 430], [190, 430]],
            }
        )
        app.lesson_nav.reset()
        app.lesson_nav.cooldown_until = 0.0
        self.assertFalse(app._step_auto_lesson_navigation(q_img, q_ocr, reg))
        self.assertFalse(app._step_auto_lesson_navigation(q_img, q_ocr, reg))
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 5)

        # Step 7: Tracker play-click cooldown & max consecutive clicks stop Play/Pause toggle loop
        nav_loop = lesson_navigator.LessonNavigationTracker()
        p_t1 = lesson_navigator.VideoProgress(current_sec=0, total_sec=100, raw_text="0:00 / 1:40")
        self.assertTrue(nav_loop.detect_paused_video(p_t1, has_play_button=True, now=10.0))
        nav_loop.mark_clicked_play(now=10.0, play_cooldown=6.0)
        self.assertFalse(nav_loop.detect_paused_video(p_t1, has_play_button=True, now=12.0))
        self.assertTrue(nav_loop.detect_paused_video(p_t1, has_play_button=True, now=17.0))
        nav_loop.mark_clicked_play(now=17.0, play_cooldown=6.0)
        # Reached 2 consecutive play clicks -> suppressed until timestamp advances!
        self.assertFalse(nav_loop.detect_paused_video(p_t1, has_play_button=True, now=25.0))
        # Timestamp advances -> video is playing, counter resets, still never click Play!
        p_t2 = lesson_navigator.VideoProgress(current_sec=5, total_sec=100, raw_text="0:05 / 1:40")
        self.assertFalse(nav_loop.detect_paused_video(p_t2, has_play_button=True, now=26.0))
        self.assertEqual(nav_loop._consecutive_play_clicks, 0)

        # Step 8: Top quiz guardrail prevents clicking Play even on paused video (0:00 / 10:00) if quiz UI is visible
        q_play_img, _, q_play_ocr = self._make_sequence_screen(
            [("pencil", True), ("pencil", False), ("film", False)],
            timestamp_text="0:00 / 10:00",
        )
        ImageDraw.Draw(q_play_img).rectangle([160, 400, 260, 440], fill=(208, 34, 52))
        q_play_ocr.append(
            {
                "text": "Gửi",
                "center_x": 210,
                "center_y": 420,
                "bbox": [[190, 410], [230, 410], [230, 430], [190, 430]],
            }
        )
        app.lesson_nav.reset()
        app.lesson_nav.awaiting_play_after_nav = True
        self.assertFalse(app._step_auto_lesson_navigation(q_play_img, q_play_ocr, reg))
        self.assertFalse(app.lesson_nav.awaiting_play_after_nav)
        self.assertEqual(app.mouse_controller.move_and_click.call_count, 5)
        app.close()


if __name__ == "__main__":
    unittest.main()
