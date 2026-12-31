"""
ViT5 Vietnamese Text Summarizer (ONNX Runtime).

Clean standalone summarization library extracted from VietAI/ViT5:
  input text -> summarized text
"""

from .model import (
    SummaryResult,
    ViT5Summarizer,
    compute_keyword_overlap,
    extract_keywords,
)
from .tokenizer import ViT5Tokenizer
from .downloader import DEFAULT_MODEL_DIR, ensure_model_files, get_missing_files

__all__ = [
    "ViT5Summarizer",
    "SummaryResult",
    "ViT5Tokenizer",
    "DEFAULT_MODEL_DIR",
    "ensure_model_files",
    "get_missing_files",
    "compute_keyword_overlap",
    "extract_keywords",
]
