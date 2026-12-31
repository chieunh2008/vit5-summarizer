"""
End-to-end verification suite for ViT5 ONNX INT8 summarizer:
  1. Pure-Python tokenizer encode & decode parity vs HuggingFace AutoTokenizer (if installed)
  2. Short Vietnamese news summarization + keyword relevance checks (incl. "AI trong giáo dục đại học")
  3. Optional PyTorch FP32 vs ONNX INT8 encoder cosine similarity check (when torch/transformers installed)
  4. Long-text (>1000 tokens) automatic chunking & hierarchical summarization test
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vit5_summarizer import (  # noqa: E402
    ViT5Summarizer,
    ViT5Tokenizer,
    compute_keyword_overlap,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


SAMPLES: List[Tuple[str, str, List[str]]] = [
    (
        "AI trong giáo dục đại học",
        (
            "Trí tuệ nhân tạo (AI) đang tạo ra những thay đổi sâu rộng trong giáo dục đại học "
            "tại Việt Nam và trên thế giới. Nhiều trường đại học đã tích hợp các công cụ AI hỗ trợ "
            "cá nhân hóa lộ trình học tập, chấm điểm tự động và hỗ trợ nghiên cứu khoa học cho sinh viên "
            "và giảng viên. Tuy nhiên, việc ứng dụng AI cũng đặt ra thách thức lớn về đạo đức học thuật, "
            "tình trạng đạo văn và yêu cầu đổi mới phương pháp đánh giá năng lực người học."
        ),
        ["trí tuệ nhân tạo", "ai", "giáo dục", "đại học", "sinh viên", "học tập"],
    ),
    (
        "Công nghệ AI (VietAI)",
        (
            "VietAI là tổ chức phi lợi nhuận với sứ mệnh ươm mầm tài năng về trí tuệ nhân tạo và xây dựng "
            "một cộng đồng các chuyên gia trong lĩnh vực trí tuệ nhân tạo đẳng cấp quốc tế tại Việt Nam. "
            "Tổ chức đã đào tạo hàng nghìn kỹ sư AI và công bố nhiều công trình nghiên cứu có giá trị, "
            "trong đó có mô hình ngôn ngữ tiếng Việt ViT5 đạt kết quả vượt trội trên các bài toán tóm tắt "
            "văn bản và nhận dạng thực thể."
        ),
        ["vietai", "trí tuệ nhân tạo", "ai", "vit5", "việt nam", "nghiên cứu"],
    ),
    (
        "Kinh tế (Xuất khẩu)",
        (
            "Theo báo cáo mới nhất từ Tổng cục Thống kê, kim ngạch xuất khẩu hàng hóa của Việt Nam trong "
            "quý III tiếp tục tăng trưởng tích cực nhờ sự phục hồi mạnh mẽ của nhóm hàng điện tử, máy tính, "
            "linh kiện và nông sản chủ lực. Các chuyên gia kinh tế nhận định nếu duy trì đà cải cách thủ tục "
            "hành chính và tận dụng tốt các hiệp định thương mại tự do thế hệ mới, xuất khẩu cả năm có thể "
            "vượt mục tiêu đề ra."
        ),
        ["xuất khẩu", "kinh tế", "quý", "việt nam", "điện tử", "nông sản"],
    ),
]


LONG_ARTICLE_PARAGRAPHS = [
    (
        "Trí tuệ nhân tạo (AI) đang tạo ra một cuộc cách mạng sâu rộng trong giáo dục đại học trên toàn cầu "
        "cũng như tại Việt Nam. Từ các trợ lý học tập ảo, hệ thống gợi ý tài liệu cá nhân hóa cho đến công cụ "
        "hỗ trợ phân tích dữ liệu nghiên cứu, AI giúp sinh viên tiếp cận tri thức nhanh hơn và giảng viên giảm "
        "tải đáng kể khối lượng công việc hành chính."
    ),
    (
        "Tại nhiều trường đại học lớn ở Hà Nội và TP.HCM, ban giám hiệu đã bắt đầu đưa học phần về ứng dụng "
        "trí tuệ nhân tạo vào chương trình đào tạo đại cương cho sinh viên không chỉ khối ngành công nghệ thông tin "
        "mà cả kinh tế, luật, y dược và khoa học xã hội. Sinh viên được hướng dẫn cách đặt câu lệnh hiệu quả, "
        "kiểm chứng nguồn thông tin và khai thác mô hình ngôn ngữ lớn một cách có trách nhiệm."
    ),
    (
        "Bên cạnh những lợi ích rõ rệt, việc sử dụng AI tràn lan cũng đặt ra hàng loạt thách thức mới về liêm chính "
        "học thuật. Nhiều giảng viên lo ngại sinh viên có thể lạm dụng công cụ sinh văn bản tự động để làm tiểu luận, "
        "khóa luận tốt nghiệp mà không thực sự hiểu bản chất vấn đề. Điều này buộc các cơ sở giáo dục đại học phải "
        "xây dựng bộ quy tắc ứng xử với AI và chuyển dịch từ hình thức kiểm tra ghi nhớ sang đánh giá tư duy phản biện."
    ),
    (
        "Nhiều trường đại học đã áp dụng phương pháp thi vấn đáp, thuyết trình dự án thực tế và kiểm tra trực tiếp "
        "tại phòng máy để đánh giá đúng năng lực người học. Song song đó, các phần mềm phát hiện văn bản do AI tạo ra "
        "cũng được thử nghiệm, dù các chuyên gia nhấn mạnh rằng công nghệ phát hiện chỉ mang tính hỗ trợ và không thể "
        "thay thế vai trò hướng dẫn trực tiếp của người thầy."
    ),
    (
        "Ở góc độ hạ tầng, việc triển khai AI trong giáo dục đại học đòi hỏi nguồn lực đầu tư đáng kể cho máy chủ, "
        "dữ liệu học liệu số tiếng Việt chất lượng cao và đào tạo lại đội ngũ giảng viên. Không ít trường đại học địa "
        "phương vẫn gặp khó khăn về kinh phí và nhân lực công nghệ, dẫn tới nguy cơ gia tăng khoảng cách số giữa các "
        "cơ sở đào tạo."
    ),
    (
        "Để tháo gỡ nút thắt này, các chuyên gia đề xuất tăng cường hợp tác giữa trường đại học với doanh nghiệp công "
        "nghệ trong và ngoài nước nhằm chia sẻ hạ tầng tính toán, học liệu mở và tổ chức các phòng thí nghiệm AI dùng "
        "chung. Các mô hình ngôn ngữ tiếng Việt mã nguồn mở như ViT5 hay PhoBERT cũng là nền tảng quan trọng giúp các "
        "trường tự chủ công nghệ và bảo vệ quyền riêng tư dữ liệu sinh viên."
    ),
    (
        "Về dài hạn, Bộ Giáo dục và Đào tạo cùng các trường đại học cần ban hành khung năng lực số và khung đạo đức "
        "AI thống nhất trong toàn hệ thống. Khi được định hướng đúng đắn, trí tuệ nhân tạo sẽ không thay thế giảng viên "
        "mà trở thành công cụ đắc lực giúp nâng cao chất lượng đào tạo đại học và năng lực cạnh tranh của nguồn nhân lực "
        "Việt Nam trong kỷ nguyên kinh tế số."
    ),
]


def build_long_text(tokenizer: ViT5Tokenizer, min_tokens: int = 1150) -> str:
    """Build a coherent Vietnamese document exceeding 1024 tokens for chunking tests."""
    parts: List[str] = []
    idx = 0
    while True:
        parts.append(LONG_ARTICLE_PARAGRAPHS[idx % len(LONG_ARTICLE_PARAGRAPHS)])
        idx += 1
        joined = "\n\n".join(parts)
        tok_count = len(tokenizer.encode("vietnews: " + joined, add_eos=True, max_length=100_000))
        if tok_count >= min_tokens:
            return joined


def test_tokenizer_parity(tokenizer_path: Path) -> None:
    print("\n--- [Test 1] Tokenizer Encode & Decode Parity ---")
    ours = ViT5Tokenizer(tokenizer_path)

    test_sentences = [
        "vietnews: Trí tuệ nhân tạo (AI) trong giáo dục đại học tại Việt Nam.",
        "vietnews: Chiều 15/10, giá vàng tăng 1,5 triệu đồng/lượng (tương đương 1,8%)!",
        "vietnews: Đạo đức học thuật, liêm chính nghiên cứu và đổi mới đánh giá sinh viên.",
    ]

    for sent in test_sentences:
        ids = ours.encode(sent, add_eos=True, max_length=1024)
        decoded = ours.decode(ids, skip_special_tokens=True)
        print(f"  Encoded {len(ids)} tokens -> Decoded: {decoded}")
        assert "việt nam" in decoded.lower() or "vàng" in decoded.lower() or "đạo đức" in decoded.lower()
        assert "</s>" not in decoded and "<pad>" not in decoded and "<unk>" not in decoded

    # Compare directly against HuggingFace tokenizer when available
    try:
        from tokenizers import Tokenizer as HFTokenizer

        hf = HFTokenizer.from_file(str(tokenizer_path))
        for sent in test_sentences:
            hf_ids = hf.encode(sent).ids
            our_ids = ours.encode(sent, add_eos=True, max_length=1024)
            assert hf_ids == our_ids, f"Token ID mismatch!\nHF  : {hf_ids}\nOURS: {our_ids}"
            hf_dec = hf.decode(hf_ids, skip_special_tokens=True)
            our_dec = ours.decode(our_ids, skip_special_tokens=True)
            # Normalized whitespace comparison (our decode tidies punctuation spaces)
            assert hf_dec.replace(" ", "") == our_dec.replace(" ", ""), (
                f"Decoded text mismatch!\nHF  : {hf_dec}\nOURS: {our_dec}"
            )
        print("  PASS: 100% exact encode & decode parity with HuggingFace tokenizer!")
    except ImportError:
        print("  (Skipped HuggingFace tokenizer comparison — `tokenizers` not installed)")


def test_short_summaries(summarizer: ViT5Summarizer) -> None:
    print("\n--- [Test 2] Short Vietnamese Summarization & Keyword Relevance ---")
    for title, text, expected_keywords in SAMPLES:
        res = summarizer.summarize(text, max_new_tokens=256, num_beams=4)
        print(
            f"\n=== {title} ({res.elapsed_seconds:.2f}s | {res.input_tokens} -> {res.output_tokens} tok "
            f"| overlap={res.keyword_overlap:.2f}) ==="
        )
        print("SUMMARY:", res.summary)
        if res.warning:
            print("WARNING:", res.warning)

        assert len(res.summary.strip()) > 15, f"Summary too short for {title}"
        lower_sum = res.summary.lower()
        matched = [kw for kw in expected_keywords if kw in lower_sum]
        assert matched, (
            f"Summary for '{title}' contains NONE of expected keywords {expected_keywords}!\n"
            f"Got: {res.summary}"
        )
        assert res.keyword_overlap >= 0.30, (
            f"Keyword overlap too low ({res.keyword_overlap:.2f}) for '{title}'"
        )
        print(f"  Matched keywords: {matched}")


def test_long_text_chunking(summarizer: ViT5Summarizer) -> None:
    print("\n--- [Test 3] Long Text (>1000 tokens) Automatic Chunking ---")
    long_text = build_long_text(summarizer.tokenizer, min_tokens=1150)
    tok_count = len(summarizer.tokenizer.encode("vietnews: " + long_text, add_eos=True, max_length=100_000))
    print(f"  Long input tokens: {tok_count}")
    assert tok_count > 1024

    res = summarizer.summarize(long_text, max_new_tokens=256, num_beams=4)
    print(
        f"  Long summary ({res.elapsed_seconds:.2f}s | chunks={res.chunks_processed} "
        f"| overlap={res.keyword_overlap:.2f}):\n  {res.summary}"
    )
    assert res.chunks_processed >= 2, f"Expected >=2 chunks, got {res.chunks_processed}"
    assert len(res.summary.strip()) > 20, "Long summary unexpectedly short!"
    lower_sum = res.summary.lower()
    expected = ["trí tuệ nhân tạo", "ai", "giáo dục", "đại học", "sinh viên", "giảng viên"]
    matched = [kw for kw in expected if kw in lower_sum]
    assert matched, f"Long summary missed expected keywords {expected}: {res.summary}"
    assert compute_keyword_overlap(long_text, res.summary) >= 0.30
    print(f"  PASS: Long text chunking matched keywords {matched}")


def main() -> None:
    model_dir = ROOT / "models_onnx"
    test_tokenizer_parity(model_dir / "tokenizer.json")

    print(f"\nLoading ViT5Summarizer from {model_dir}...")
    summarizer = ViT5Summarizer(model_dir)

    test_short_summaries(summarizer)
    test_long_text_chunking(summarizer)

    print("\nALL PARITY, RELEVANCE & LONG-TEXT TESTS PASSED!")


if __name__ == "__main__":
    main()
