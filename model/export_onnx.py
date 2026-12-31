"""
Export VietAI/vit5-base-vietnews-summarization to INT8 quantized ONNX models
for cross-platform offline inference (Windows Python + Android Kotlin).

Produces:
  - encoder_model_quantized.onnx
  - decoder_model_merged_quantized.onnx  (single merged decoder supporting KV-cache)
  - tokenizer.json
  - config.json
"""

import argparse
import os
import shutil
from pathlib import Path

from optimum.onnxruntime import ORTModelForSeq2SeqLM
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer


DEFAULT_MODEL_ID = "VietAI/vit5-base-vietnews-summarization"


def export_and_quantize(model_id: str, output_dir: Path) -> None:
    fp32_dir = output_dir / "_fp32_tmp"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Exporting {model_id} to ONNX (merged decoder with KV-cache)...")
    model = ORTModelForSeq2SeqLM.from_pretrained(
        model_id,
        export=True,
        use_cache=True,
        use_merged=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(fp32_dir)

    print("[2/4] Inspecting exported FP32 files:")
    for p in sorted(fp32_dir.iterdir()):
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  - {p.name}: {size_mb:.1f} MB")

    encoder_fp32 = fp32_dir / "encoder_model.onnx"
    decoder_merged_fp32 = fp32_dir / "decoder_model_merged.onnx"
    if not decoder_merged_fp32.exists():
        # Fallback if Optimum used a different filename
        candidates = list(fp32_dir.glob("decoder*merged*.onnx"))
        if not candidates:
            raise FileNotFoundError(
                f"Merged decoder ONNX not found in {fp32_dir}. Files: {list(fp32_dir.iterdir())}"
            )
        decoder_merged_fp32 = candidates[0]

    encoder_q8 = output_dir / "encoder_model_quantized.onnx"
    decoder_q8 = output_dir / "decoder_model_merged_quantized.onnx"

    print("[3/4] Quantizing encoder to INT8 (QUInt8)...")
    quantize_dynamic(
        model_input=str(encoder_fp32),
        model_output=str(encoder_q8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    print("[4/4] Quantizing merged decoder to INT8 (QUInt8, EnableSubgraph=True)...")
    quantize_dynamic(
        model_input=str(decoder_merged_fp32),
        model_output=str(decoder_q8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"EnableSubgraph": True},
    )

    # Copy tokenizer & config files needed at runtime
    for fname in ["tokenizer.json", "config.json", "special_tokens_map.json", "tokenizer_config.json"]:
        src = fp32_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    # Clean up temporary FP32 files to save disk space
    shutil.rmtree(fp32_dir, ignore_errors=True)

    print("\nExport complete! Quantized artifacts:")
    total = 0.0
    for p in sorted(output_dir.iterdir()):
        size_mb = p.stat().st_size / (1024 * 1024)
        total += size_mb
        print(f"  - {p.name}: {size_mb:.2f} MB")
    print(f"Total size: {total:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ViT5 summarization model to INT8 ONNX")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HuggingFace model ID")
    parser.add_argument("--output-dir", default="models_onnx", help="Output directory")
    args = parser.parse_args()
    export_and_quantize(args.model_id, Path(args.output_dir))
