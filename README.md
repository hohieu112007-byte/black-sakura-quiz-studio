# Black Sakura Quiz Studio (Visual Quiz Assistant v2)

[![Tải App Windows (Latest Release)](https://img.shields.io/badge/TẢI_APP_NGAY-Release_v2.0.0_(Windows)-f43f5e?style=for-the-badge&logo=github)](https://github.com/hohieu112007-byte/black-sakura-quiz-studio/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

**Black Sakura Quiz Studio** là ứng dụng desktop chạy trên Windows hỗ trợ đọc câu hỏi, tra cứu tài liệu offline, tìm kiếm nhanh, giải trắc nghiệm/tự luận bằng **Local AI (Ollama)** hoặc **DeepSeek / OpenAI-compatible API**, kèm bộ dựng quy trình kéo-nối dây 2D **100% ở tầng hệ điều hành (OS-level)** — không can thiệp DOM trình duyệt, extension hay gói tin mạng.

> **👉 Tải nhanh cho người dùng (không cần cài Python):** Bấm nút **[TẢI APP NGAY (Release v2.0.0)](https://github.com/hohieu112007-byte/black-sakura-quiz-studio/releases/latest)** -> tải **`Black-Sakura-Quiz-Studio-v2.0.0-Windows-Standalone.zip`**, giải nén và chạy **`Visual Quiz Assistant.exe`**!

---

## Ảnh chụp giao diện thực tế

### 1. Trang chủ gọn gàng (4 Chế độ 1 chạm + Kết quả trực tiếp)
![Trang chủ Black Sakura Quiz Studio](docs/screenshots/01-home.png)

### 2. Sơ đồ Nối Dây Quy Trình Tự Động 2D (Lego Wire Studio)
![Sơ đồ nối dây 2D](docs/screenshots/02-workflow.png)

---

## Tính năng nổi bật

- **Giao diện sạch, phân tầng trực quan (Topbar + Sidebar + Sub-tabs + Mini HUD):**
  - 4 thẻ chọn chế độ tức thì cho mọi nhu cầu: **🔭 Google Lens Tự Động** (đọc bất kỳ màn hình/ảnh/văn bản nào và trả đáp án ngay không ép click), **🤖 AI Tự giải (Đa dạng)**, **🎯 Auto-Click Ảnh & Quy trình**, **🃏 Hiện bảng chọn (phím 1–4)**.
  - Các thiết lập chuyên sâu được gom vào mục mở rộng gọn gàng và **Mini HUD nổi trên cùng** (`🪟 HUD`).
  - Hỗ trợ song ngữ **Tiếng Việt / Tiếng Anh (`VI / EN`)** và giao diện **Sáng / Tối**.
- **Auto-Click Theo Ảnh Nút Gửi Lên & Bộ Quy Trình Đa Năng (`template_matcher.py`, `workflow_engine.py`):**
  - **Tải ảnh nút từ máy**, **dán trực tiếp `Ctrl+V` từ Clipboard**, hoặc **cắt chụp từ màn hình**, hỗ trợ đa tỷ lệ DPI (`0.80x`–`1.22x`) và thử `🔍 Tìm thử` / `🎯 Tìm & Click` tức thì.
  - **19 thẻ ghép nối dây 2D** chia 3 nhóm (`Auto-Click`, `Điều khiển`, `AI & Học`), gồm thẻ mới **🔭 Google Lens Đọc & Trả Đáp Án** (`lens_read` — 1 thẻ duy nhất đọc tự do không cần chọn vùng trắc nghiệm), **Nếu Thấy Ảnh Nút** (rẽ nhánh Đúng/Sai), **Nhấn Nút Theo Ảnh** (Trái/Đúp/Phải + lệch tọa độ), **Click Tọa Độ / Lặp**, **Kéo Thả (Ảnh / Offset)**, **Nhập / Dán Chữ**, **Chờ Điều Kiện** (thấy ảnh / mất ảnh / chứa chữ).
- **AI Giải Đa Định Dạng (OS-level):**
  - Hỗ trợ **Trắc nghiệm chọn 1 (`single_choice`)**, **Checkbox chọn nhiều (`multi_choice`)**, **Đúng/Sai (`true_false`)**, **Điền chỗ trống / Điền số (`fill_blank`)**, **Nối cặp / Kéo thả (`matching`)** và **Tự luận (`essay`)**.
- **2 Tùy chọn đọc màn hình (OS-level) & Hỗ trợ đa màn hình DPI:**
  - **Option 1 — Direct PC / UIA:** Đọc cây phần tử Windows Accessibility (`uia_scanner.py`) siêu nhanh + click trực tiếp, tự fallback sang OCR nếu trang web chặn UIA.
  - **Option 2 — Visual OCR + Mouse:** Chụp vùng chọn (`mss`, `WDA_EXCLUDEFROMCAPTURE` giúp app tự tàng hình trước OCR), nhận diện văn bản bằng RapidOCR / WinRT OCR và di chuột đường cong Bezier mượt.
- **Định tuyến AI Local 3 Tầng (Ollama) + DeepSeek & Custom OpenAI API:**
  - Tự nhận diện model Ollama đang cài (`http://localhost:11434` / tự khởi động kèm `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`) và phân tầng **Tầng 1 (Fast Text)** -> **Tầng 2 (Vision)** -> **Tầng 3 (Reasoning)** để không bị bó cứng vào 1 model nặng.
  - **DeepSeek Web Bridge & API:** Trích lọc riêng câu hỏi + các đáp án sạch (`extract_clean_quiz_payload`) trước khi gửi và phân tích kết quả trả về để tự chọn đúng đáp án.
  - Hỗ trợ bất kỳ **Custom OpenAI-compatible API** nào (Gemini, Groq, LM Studio...).
- **Kho Tài liệu Offline siêu tốc (~5ms) & Web Search + FlashRank:**
  - Nạp file `PDF`, `DOCX`, `TXT`, `MD` -> lập chỉ mục BM25 không dấu + FlashRank rerank (`local_rag.py`) để tra cứu tức thì không cần mạng.
- **Sơ đồ Nối Dây 2D & Kho Ảnh Nút Bấm (`workflow_engine.py`, `template_matcher.py`):**
  - Kéo thẻ, nối dây có điều kiện rẽ nhánh (`Đúng / Sai`, `Độ tin cậy Cao / Thấp`), bấm `✂` trên dây để cắt hoặc chuyển chế độ Xếp dọc Lego, Undo/Redo, Zoom, Xuất/Nhập JSON.
  - Chụp ảnh mẫu các nút bấm tùy biến (`Gửi`, `Submit`, `Continue`, `Next`...) để AI nhận diện theo hình dáng + màu sắc.
- **Hiệu ứng Viền Sáng Màn Hình Blur Mượt (`overlay_glow.py`):**
  - Sử dụng 4 cửa sổ Win32 Layered (`UpdateLayeredWindow` + alpha Gaussian 2 lớp, ~3.3ms/frame ở 2560×1440), **xuyên chuột** và **tàng hình trước OCR**.
  - Có công tắc bật/tắt nhanh `🌈 Viền sáng` trên app & Mini HUD; **mặc định chỉ sáng khi bạn đang bật theo dõi (`F8`), đang quét (`F9`) hoặc chạy quy trình**, kèm 3 bảng màu (`Aurora`, `Cyber Blue`, `Sakura Neon`).
- **An toàn & Bảo mật cục bộ (`security_utils.py`):**
  - Xác thực Bearer Token ngẫu nhiên + kiểm tra `Host`/`Origin` + CSP chặt chẽ cho FastAPI local server.
  - Mã hóa API Key bằng **Windows DPAPI**, mặc định ẩn PII (SĐT, Email, MSSV) trước khi gửi AI, chặn Zip-Slip và chặn click nhầm nút nguy hiểm.

---

## Cài đặt & Chạy từ mã nguồn

Yêu cầu: **Windows 10/11** và **Python 3.12+**.

```powershell
git clone https://github.com/hohieu112007-byte/black-sakura-quiz-studio.git
cd black-sakura-quiz-studio
pip install -r requirements.txt
python main.py
```

Hoặc nháy đúp `Start_Black_Sakura_Quiz_Studio.bat`.

### Đóng gói thành `.exe` độc lập & tạo Shortcut Desktop

```powershell
python build_exe.py
python create_shortcut.py
```

### Phím tắt toàn cục

| Phím | Chức năng |
| :--- | :--- |
| `F8` | Bắt đầu / Tạm dừng theo dõi tự động |
| `F9` | Quét & xử lý 1 lần ngay lập tức |
| `F10` | Dừng khẩn cấp mọi tiến trình quét & quy trình |

---

## Kiểm thử đơn vị

```powershell
python -m unittest discover -s tests -v
python main.py --self-test
```

---

## Giấy phép

Phát hành theo giấy phép **MIT** — xem chi tiết tại [LICENSE](LICENSE).
