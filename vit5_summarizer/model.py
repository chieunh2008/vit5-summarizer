"""
ViT5 Summarizer inference engine powered by ONNX Runtime (CPU, INT8 quantized).

Takes raw Vietnamese text as input and returns a concise abstractive summary.
Uses merged T5 decoder with KV-caching (`use_cache_branch`) for fast autoregressive decoding.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from .tokenizer import ViT5Tokenizer


NUM_DECODER_LAYERS = 12
NUM_HEADS = 12
HEAD_DIM = 64
DECODER_START_TOKEN_ID = 0
EOS_TOKEN_ID = 1


@dataclass
class SummaryResult:
    summary: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float


class ViT5Summarizer:
    """Standalone ViT5 Vietnamese text summarization model (ONNX Runtime)."""

    def __init__(
        self,
        model_dir: str | Path,
        num_threads: Optional[int] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        tok_path = self.model_dir / "tokenizer.json"
        enc_path = self.model_dir / "encoder_model_quantized.onnx"
        dec_path = self.model_dir / "decoder_model_merged_quantized.onnx"

        for p in (tok_path, enc_path, dec_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required model file not found: {p}")

        self.tokenizer = ViT5Tokenizer(tok_path)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        threads = num_threads or max(1, min(4, (os.cpu_count() or 4)))
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1

        providers = ["CPUExecutionProvider"]
        self.encoder_sess = ort.InferenceSession(
            str(enc_path), sess_options=sess_opts, providers=providers
        )
        self.decoder_sess = ort.InferenceSession(
            str(dec_path), sess_options=sess_opts, providers=providers
        )

    def summarize(
        self,
        text: str,
        max_new_tokens: int = 128,
        min_new_tokens: int = 12,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 3,
        max_input_tokens: int = 512,
    ) -> SummaryResult:
        """Summarize Vietnamese text into a concise abstractive summary."""
        cleaned = text.strip()
        if not cleaned:
            return SummaryResult("", 0, 0, 0.0)

        t0 = time.perf_counter()

        # ViT5 Vietnews prompt format: "vietnews: <text>" (+ </s> appended by tokenizer)
        prompt = cleaned if cleaned.lower().startswith("vietnews:") else f"vietnews: {cleaned}"
        input_ids_list = self.tokenizer.encode(prompt, add_eos=True, max_length=max_input_tokens)
        seq_len = len(input_ids_list)

        input_ids = np.array([input_ids_list], dtype=np.int64)
        attention_mask = np.ones((1, seq_len), dtype=np.int64)

        # 1. Run Encoder
        encoder_hidden_states = self.encoder_sess.run(
            ["last_hidden_state"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
        )[0]

        # 2. Autoregressive Decoding with KV-cache
        empty_kv = np.zeros((1, NUM_HEADS, 0, HEAD_DIM), dtype=np.float32)
        past_dec_k: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS
        past_dec_v: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS
        past_enc_k: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS
        past_enc_v: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS

        generated: List[int] = [DECODER_START_TOKEN_ID]
        decoder_output_names = [o.name for o in self.decoder_sess.get_outputs()]

        for step in range(max_new_tokens):
            dec_input_ids = np.array([[generated[-1]]], dtype=np.int64)
            use_cache = np.array([step > 0], dtype=np.bool_)

            feeds: Dict[str, np.ndarray] = {
                "encoder_attention_mask": attention_mask,
                "input_ids": dec_input_ids,
                "encoder_hidden_states": encoder_hidden_states,
                "use_cache_branch": use_cache,
            }
            for layer in range(NUM_DECODER_LAYERS):
                feeds[f"past_key_values.{layer}.decoder.key"] = past_dec_k[layer]
                feeds[f"past_key_values.{layer}.decoder.value"] = past_dec_v[layer]
                feeds[f"past_key_values.{layer}.encoder.key"] = past_enc_k[layer]
                feeds[f"past_key_values.{layer}.encoder.value"] = past_enc_v[layer]

            outputs = self.decoder_sess.run(decoder_output_names, feeds)
            logits = outputs[0][0, -1, :].copy()

            # Update KV-cache from outputs
            for layer in range(NUM_DECODER_LAYERS):
                base = 1 + layer * 4
                past_dec_k[layer] = outputs[base]
                past_dec_v[layer] = outputs[base + 1]
                if step == 0:
                    past_enc_k[layer] = outputs[base + 2]
                    past_enc_v[layer] = outputs[base + 3]

            # Apply repetition penalty
            if repetition_penalty != 1.0 and len(generated) > 1:
                for tok_id in set(generated[1:]):
                    if logits[tok_id] < 0:
                        logits[tok_id] *= repetition_penalty
                    else:
                        logits[tok_id] /= repetition_penalty

            # Prevent repeating n-grams
            if no_repeat_ngram_size > 0 and len(generated) >= no_repeat_ngram_size:
                banned = _get_banned_ngram_tokens(generated, no_repeat_ngram_size)
                for tok_id in banned:
                    logits[tok_id] = -1e9

            # Prevent premature EOS
            if step < min_new_tokens:
                logits[EOS_TOKEN_ID] = -1e9

            next_token = int(np.argmax(logits))
            if next_token == EOS_TOKEN_ID:
                break
            generated.append(next_token)

        summary_text = self.tokenizer.decode(generated[1:], skip_special_tokens=True)
        elapsed = time.perf_counter() - t0
        return SummaryResult(
            summary=summary_text,
            input_tokens=seq_len,
            output_tokens=len(generated) - 1,
            elapsed_seconds=elapsed,
        )


def _get_banned_ngram_tokens(tokens: List[int], n: int) -> List[int]:
    if len(tokens) < n:
        return []
    prefix = tuple(tokens[-(n - 1) :])
    banned: List[int] = []
    limit = len(tokens) - n + 1
    for i in range(limit):
        if tuple(tokens[i : i + n - 1]) == prefix:
            banned.append(tokens[i + n - 1])
    return banned
