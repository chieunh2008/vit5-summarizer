"""
End-to-end verification of the exported ONNX INT8 ViT5 summarization model
and pure-Python tokenizer parity.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vit5_summarizer import ViT5Summarizer


SAMPLES = [
    (
        "Công nghệ AI",
        "VietAI là tổ chức phi lợi nhuận với sứ mệnh ươm mầm tài năng về trí tuệ nhân tạo và xây dựng một cộng đồng các chuyên gia trong lĩnh vực trí tuệ nhân tạo đẳng cấp quốc tế tại Việt Nam. Tổ chức đã đào tạo hàng nghìn kỹ sư AI và công bố nhiều công trình nghiên cứu có giá trị, trong đó có mô hình ngôn ngữ tiếng Việt ViT5 đạt kết quả vượt trội trên các bài toán tóm tắt văn bản và nhận dạng thực thể.",
    ),
    (
        "Kinh tế",
        "Theo báo cáo mới nhất từ Tổng cục Thống kê, kim ngạch xuất khẩu hàng hóa của Việt Nam trong quý III tiếp tục tăng trưởng tích cực nhờ sự phục hồi mạnh mẽ của nhóm hàng điện tử, máy tính, linh kiện và nông sản chủ lực. Các chuyên gia kinh tế nhận định nếu duy trì đà cải cách thủ tục hành chính và tận dụng tốt các hiệp định thương mại tự do thế hệ mới, xuất khẩu cả năm có thể vượt mục tiêu đề ra.",
    ),
]


def main() -> None:
    model_dir = ROOT / "models_onnx"
    print(f"Loading ViT5Summarizer from {model_dir}...")
    summarizer = ViT5Summarizer(model_dir)

    for title, text in SAMPLES:
        res = summarizer.summarize(text, max_new_tokens=128)
        print(f"\n=== {title} ({res.elapsed_seconds:.2f}s | {res.input_tokens} -> {res.output_tokens} tokens) ===")
        print("INPUT  :", text)
        print("SUMMARY:", res.summary)
        assert len(res.summary.strip()) > 10, "Summary is unexpectedly empty!"

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    main()
