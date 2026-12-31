"""
Model downloader for ViT5 INT8 ONNX summarization assets.

Downloads quantized ONNX models + tokenizer from GitHub Releases on first run
and caches them locally for 100% offline inference afterwards.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

RELEASE_BASE_URL = (
    "https://github.com/chieunh2008/vit5-summarizer/releases/download/v1.0.0"
)

REQUIRED_FILES = [
    "tokenizer.json",
    "encoder_model_quantized.onnx",
    "decoder_model_merged_quantized.onnx",
]


def _default_model_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "ViT5Summarizer" / "models"
    return Path.home() / ".vit5_summarizer" / "models"


DEFAULT_MODEL_DIR = _default_model_dir()


def find_existing_model_dir(preferred: Optional[Path] = None) -> Optional[Path]:
    """Check candidate locations for an already-complete model directory."""
    candidates: List[Path] = []
    if preferred is not None:
        candidates.append(Path(preferred))
    # Bundled or local repo folder next to executable / cwd
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "models_onnx")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "models_onnx")
    candidates.append(Path.cwd() / "models_onnx")
    candidates.append(DEFAULT_MODEL_DIR)

    for d in candidates:
        if d.is_dir() and not get_missing_files(d):
            return d
    return None


def get_missing_files(model_dir: Path) -> List[str]:
    model_dir = Path(model_dir)
    missing = []
    for fname in REQUIRED_FILES:
        p = model_dir / fname
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(fname)
    return missing


ProgressCallback = Callable[[str, int, int, int, int], None]


def ensure_model_files(
    model_dir: Optional[Path] = None,
    base_url: str = RELEASE_BASE_URL,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Path:
    """
    Ensure all required ONNX model files exist in `model_dir`, downloading any
    missing files from GitHub Releases.

    Args:
        model_dir: Target directory (defaults to DEFAULT_MODEL_DIR).
        base_url: Base URL hosting the release assets.
        progress_cb: Optional callback(filename, downloaded, total, idx, count).
        cancel_check: Optional callable returning True to abort download.

    Returns:
        Path to the directory containing all model files.
    """
    target_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    missing = get_missing_files(target_dir)
    total_files = len(missing)
    if total_files == 0:
        return target_dir

    for idx, fname in enumerate(missing, start=1):
        url = f"{base_url.rstrip('/')}/{fname}"
        dest = target_dir / fname
        tmp_dest = target_dir / f"{fname}.part"

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ViT5Summarizer/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                total_bytes = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                chunk_size = 256 * 1024  # 256 KB
                with open(tmp_dest, "wb") as f:
                    while True:
                        if cancel_check and cancel_check():
                            raise InterruptedError("Download cancelled by user.")
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(fname, downloaded, total_bytes, idx, total_files)
            os.replace(tmp_dest, dest)
        except Exception:
            if tmp_dest.exists():
                try:
                    tmp_dest.unlink()
                except OSError:
                    pass
            raise

    return target_dir
