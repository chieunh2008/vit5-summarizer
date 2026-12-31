# ViT5 Summarizer

Ứng dụng tóm tắt văn bản tiếng Việt (Abstractive Text Summarization) được trích xuất từ dự án [vietai/ViT5](https://github.com/vietai/ViT5) (`VietAI/vit5-base-vietnews-summarization`), xuất sang **ONNX INT8** để chạy hoàn toàn **offline** trên cả **Android (`.apk`)** và **Windows (`.exe`, viết bằng Python)** với giao diện và tính năng đồng nhất 1:1.

## Tính năng chính

- **Model tóm tắt độc lập**: Nhận đầu vào là văn bản tiếng Việt (`vietnews: <text>`) và trả về văn bản tóm tắt thông qua `encoder_model_quantized.onnx` + `decoder_model_merged_quantized.onnx` (có KV-cache).
- **Hỗ trợ văn bản dài (> 1024 token)**:
  - Cửa sổ ngữ cảnh mặc định nâng lên **1024 token** (giới hạn gốc của ViT5).
  - Văn bản vượt quá 1024 token tự động được chia theo ranh giới câu thành các đoạn **800 token** (overlap **100 token**), tóm tắt từng đoạn rồi tổng hợp lại qua `summarize_long_text()`.
- **Giải mã chất lượng cao & chống lạc đề**:
  - Hỗ trợ **Batched Beam Search** (`num_beams=4`, `length_penalty=1.0`) với KV-cache để hạn chế tối đa ảo giác so với greedy decoding.
  - Tham số sinh mặc định: `max_new_tokens=256`, `min_new_tokens=20`, `repetition_penalty=1.25`, `no_repeat_ngram_size=3`.
  - Cơ chế kiểm tra độ trùng khớp từ khóa (`compute_keyword_overlap`): tự động thử lại với tham số dự phòng nếu phát hiện tóm tắt có nguy cơ lạc đề, kèm cảnh báo hiển thị trên giao diện và log chi tiết.
- **Tự động tải model lần đầu**: File cài đặt `.apk` và `.exe` gọn nhẹ. Ở lần chạy đầu tiên, ứng dụng tự động tải bộ model ONNX INT8 (~430 MB) từ GitHub Releases và lưu cục bộ để sử dụng hoàn toàn offline về sau.
- **Giao diện & chức năng giống nhau giữa Android và Windows**:
  - Thanh tiêu đề + trạng thái model (`Sẵn sàng`, `Chưa tải model`, `Đang tải...`, `Đang tóm tắt...`)
  - Ô nhập văn bản gốc kèm bộ đếm từ/ký tự, 3 bài mẫu tiếng Việt (Công nghệ AI, Kinh tế, Khoa học), nút **Dán** và **Xóa**
  - Tuỳ chọn độ dài tóm tắt tối đa: **Ngắn (128)**, **Vừa (256)**, **Dài (384)** token (Windows có thêm tuỳ chọn bật/tắt Beam Search)
  - Ô kết quả tóm tắt kèm thống kê số từ, tỷ lệ rút gọn (%), số đoạn xử lý (nếu chia chunk), thời gian suy luận, cảnh báo lạc đề (nếu có) và nút **Sao chép kết quả**

## Tải bản Demo

Tải trực tiếp tại trang **[GitHub Releases](https://github.com/chieunh2008/vit5-summarizer/releases)**:
- `ViT5Summarizer-Android.apk` — Bản cài đặt cho Android (API 26+)
- `ViT5Summarizer-Windows.exe` — Bản chạy trực tiếp cho Windows (64-bit, đóng gói bằng PyInstaller)

## Cấu trúc dự án

```text
vit5-summarizer/
├── model/
│   ├── export_onnx.py           # Xuất VietAI/vit5-base-vietnews-summarization -> ONNX INT8
│   └── test_onnx_parity.py      # Kiểm thử parity tokenizer, chất lượng tóm tắt & văn bản dài >1000 token
├── vit5_summarizer/             # Thư viện Python lõi (nhận văn bản -> trả về bản tóm tắt)
│   ├── tokenizer.py             # SentencePiece BPE thuần Python đọc tokenizer.json
│   ├── model.py                 # ViT5Summarizer (ONNX Runtime + KV-cache + Beam Search + chunking + fallback)
│   └── downloader.py            # Tải và cache model từ GitHub Releases
├── windows_app/                 # Ứng dụng demo Windows (Python + Tkinter + PyInstaller)
│   ├── app.py
│   ├── requirements.txt
│   └── build_exe.spec
├── android_app/                 # Ứng dụng demo Android (Kotlin + Jetpack Compose + ONNX Runtime)
└── .github/workflows/release.yml
```

## Sử dụng nhanh bằng Python

```python
from vit5_summarizer import ViT5Summarizer, ensure_model_files

model_dir = ensure_model_files()
summarizer = ViT5Summarizer(model_dir)

# Tự động dùng 1024 token hoặc chia chunk (800 token, overlap 100) nếu văn bản dài hơn
result = summarizer.summarize(
    "Trí tuệ nhân tạo (AI) đang tạo ra những thay đổi sâu rộng trong giáo dục đại học...",
    max_new_tokens=256,
    num_beams=4,
)
print(result.summary)
print(f"Chunks: {result.chunks_processed}, Overlap: {result.keyword_overlap:.2f}")
```

### Bảng tham số sinh (`ViT5Summarizer.summarize`)

| Tham số | Mặc định | Mô tả |
| :--- | :---: | :--- |
| `max_input_tokens` | `1024` | Giới hạn token đầu vào gốc của ViT5; vượt quá sẽ tự động chia chunk |
| `chunk_size` / `chunk_overlap` | `800` / `100` | Kích thước mỗi đoạn và phần gối đầu khi tóm tắt văn bản dài |
| `max_new_tokens` | `256` | Số token tối đa của bản tóm tắt |
| `min_new_tokens` | `20` | Độ dài tối thiểu để tránh tóm tắt bị cụt |
| `num_beams` | `4` | Số nhánh Beam Search (`1` = greedy nhanh, `4` = bám sát ngữ nghĩa hơn) |
| `length_penalty` | `1.0` | Hệ số phạt độ dài cho Beam Search |
| `repetition_penalty` | `1.25` | Hệ số phạt lặp token |
| `no_repeat_ngram_size` | `3` | Chặn lặp cụm n-gram |
| `min_keyword_overlap` | `0.25` | Ngưỡng trùng khớp từ khóa tối thiểu trước khi kích hoạt retry dự phòng |

Chạy giao diện desktop trực tiếp từ mã nguồn:

```bash
pip install -r windows_app/requirements.txt
python windows_app/app.py
```

## Nhật ký phiên bản (Release Notes)

### v1.1.0 (nhánh `fix/summarization-quality`)
- Nâng giới hạn đầu vào `max_input_tokens` từ `512` lên `1024` và bổ sung `summarize_long_text()` tự động chia chunk theo câu (800 token/chunk, overlap 100 token) rồi tổng hợp lại.
- Bổ sung **Batched Beam Search** (`num_beams=4`, `length_penalty=1.0`) có KV-cache, khắc phục tình trạng ảo giác/lạc đề của greedy decoding.
- Cập nhật tham số sinh mặc định (`max_new_tokens=256`, `min_new_tokens=20`, `repetition_penalty=1.25`) và cập nhật preset UI trên cả Windows & Android (`128 / 256 / 384`).
- Thêm cơ chế kiểm tra độ trùng khớp từ khóa (`compute_keyword_overlap`), tự động retry khi phát hiện lạc đề và hiển thị cảnh báo nếu cần.
- Bổ sung kiểm thử tự động trong `model/test_onnx_parity.py` cho parity tokenizer HuggingFace, nội dung từ khóa tóm tắt và văn bản dài >1000 token.

### v1.0.0
- Bản phát hành đầu tiên: xuất `VietAI/vit5-base-vietnews-summarization` sang ONNX INT8 và build demo Android `.apk` + Windows `.exe`.

## Tham khảo

- Gốc dự án: [vietai/ViT5](https://github.com/vietai/ViT5)
- Checkpoint: [VietAI/vit5-base-vietnews-summarization](https://huggingface.co/VietAI/vit5-base-vietnews-summarization)
