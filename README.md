# ViT5 Summarizer

Ứng dụng tóm tắt văn bản tiếng Việt (Abstractive Text Summarization) được trích xuất từ dự án [vietai/ViT5](https://github.com/vietai/ViT5) (`VietAI/vit5-base-vietnews-summarization`), xuất sang **ONNX INT8** để chạy hoàn toàn **offline** trên cả **Android (`.apk`)** và **Windows (`.exe`, viết bằng Python)** với giao diện và tính năng đồng nhất 1:1.

## Tính năng chính

- **Model tóm tắt độc lập**: Nhận đầu vào là văn bản tiếng Việt (`vietnews: <text>`) và trả về văn bản tóm tắt thông qua `encoder_model_quantized.onnx` + `decoder_model_merged_quantized.onnx` (có KV-cache).
- **Tự động tải model lần đầu**: File cài đặt `.apk` và `.exe` gọn nhẹ (~20–30 MB). Ở lần chạy đầu tiên, ứng dụng tự động tải bộ model ONNX INT8 (~430 MB) từ GitHub Releases và lưu cục bộ để sử dụng hoàn toàn offline về sau.
- **Giao diện & chức năng giống nhau giữa Android và Windows**:
  - Thanh tiêu đề + trạng thái model (`Sẵn sàng`, `Chưa tải model`, `Đang tải...`, `Đang tóm tắt...`)
  - Ô nhập văn bản gốc kèm bộ đếm từ/ký tự, 3 bài mẫu tiếng Việt (Công nghệ AI, Kinh tế, Khoa học), nút **Dán** và **Xóa**
  - Tuỳ chọn độ dài tóm tắt tối đa: **Ngắn (64)**, **Vừa (128)**, **Dài (256)** token
  - Ô kết quả tóm tắt kèm thống kê số từ, tỷ lệ rút gọn (%), thời gian suy luận và nút **Sao chép kết quả**

## Tải bản Demo

Tải trực tiếp tại trang **[GitHub Releases](https://github.com/chieunh2008/vit5-summarizer/releases)**:
- `ViT5Summarizer-Android.apk` — Bản cài đặt cho Android (API 26+)
- `ViT5Summarizer-Windows.exe` — Bản chạy trực tiếp cho Windows (64-bit, đóng gói bằng PyInstaller)

## Cấu trúc dự án

```text
vit5-summarizer/
├── model/
│   ├── export_onnx.py           # Xuất VietAI/vit5-base-vietnews-summarization -> ONNX INT8
│   └── test_onnx_parity.py      # Kiểm thử suy luận ONNX & độ khớp tokenizer
├── vit5_summarizer/             # Thư viện Python lõi (nhận văn bản -> trả về bản tóm tắt)
│   ├── tokenizer.py             # SentencePiece BPE thuần Python đọc tokenizer.json
│   ├── model.py                 # ViT5Summarizer dùng ONNX Runtime + KV-cache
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
result = summarizer.summarize(
    "VietAI là tổ chức phi lợi nhuận với sứ mệnh ươm mầm tài năng về trí tuệ nhân tạo tại Việt Nam.",
    max_new_tokens=128,
)
print(result.summary)
```

Chạy giao diện desktop trực tiếp từ mã nguồn:

```bash
pip install -r windows_app/requirements.txt
python windows_app/app.py
```

## Tự xuất lại model ONNX INT8

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "optimum[onnxruntime]" "transformers<5" sentencepiece onnx onnxruntime
python model/export_onnx.py --output-dir models_onnx
```

## Tham khảo

- Gốc dự án: [vietai/ViT5](https://github.com/vietai/ViT5)
- Checkpoint: [VietAI/vit5-base-vietnews-summarization](https://huggingface.co/VietAI/vit5-base-vietnews-summarization)
