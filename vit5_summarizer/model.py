"""
ViT5 Summarizer inference engine powered by ONNX Runtime (CPU, INT8 quantized).

Takes raw Vietnamese text as input and returns a concise abstractive summary.
Features:
  - Native 1024-token ViT5 context window + automatic overlapping chunking for long texts
  - Merged T5 decoder with KV-caching (`use_cache_branch`)
  - Batched Beam Search (`num_beams >= 1`) with `length_penalty`, `repetition_penalty`,
    `no_repeat_ngram_size`, and `min_new_tokens`
  - Keyword-overlap off-topic detection with automatic retry fallback and structured logging
"""

from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import onnxruntime as ort

from .tokenizer import ViT5Tokenizer


logger = logging.getLogger("vit5_summarizer")

NUM_DECODER_LAYERS = 12
NUM_HEADS = 12
HEAD_DIM = 64
DECODER_START_TOKEN_ID = 0
EOS_TOKEN_ID = 1

DEFAULT_MAX_INPUT_TOKENS = 1024
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_MIN_NEW_TOKENS = 20
DEFAULT_REPETITION_PENALTY = 1.25
DEFAULT_NO_REPEAT_NGRAM_SIZE = 3
DEFAULT_NUM_BEAMS = 4
DEFAULT_LENGTH_PENALTY = 1.0
DEFAULT_MIN_KEYWORD_OVERLAP = 0.25

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…\n])\s+")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# Common Vietnamese function words excluded from keyword-overlap checks
_VI_STOPWORDS: Set[str] = {
    "và", "của", "là", "các", "có", "được", "trong", "cho", "với", "những",
    "một", "đã", "không", "tại", "từ", "về", "để", "này", "khi", "đến",
    "cũng", "như", "trên", "sau", "theo", "nhiều", "người", "sẽ", "vào",
    "ra", "lại", "nhưng", "hay", "hoặc", "nếu", "thì", "vì", "do", "bởi",
    "bị", "đang", "rất", "hơn", "nhất", "còn", "chỉ", "mới", "qua", "giữa",
    "theo", "đó", "đây", "tôi", "bạn", "chúng", "họ", "nó", "ông", "bà",
    "năm", "ngày", "tháng", "việc", "sự", "nhằm", "cùng", "rằng", "thêm",
}


@dataclass
class SummaryResult:
    summary: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    chunks_processed: int = 1
    keyword_overlap: float = 1.0
    warning: Optional[str] = None


def extract_keywords(text: str) -> Set[str]:
    """Extract normalized Vietnamese content words for relevance checking."""
    norm = unicodedata.normalize("NFC", text).lower()
    words = _WORD_RE.findall(norm)
    return {w for w in words if len(w) >= 2 and w not in _VI_STOPWORDS}


def compute_keyword_overlap(source_text: str, summary_text: str) -> float:
    """
    Compute the fraction of summary content keywords that appear in the source text.
    Returns a score in [0.0, 1.0]. Low scores indicate potential off-topic hallucination.
    """
    src_kw = extract_keywords(source_text)
    sum_kw = extract_keywords(summary_text)
    if not src_kw or not sum_kw:
        return 0.0
    shared = src_kw.intersection(sum_kw)
    return len(shared) / len(sum_kw)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    max_x = np.max(x, axis=-1, keepdims=True)
    shifted = x - max_x
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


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
        self._decoder_output_names = [o.name for o in self.decoder_sess.get_outputs()]

    def summarize(
        self,
        text: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        min_new_tokens: int = DEFAULT_MIN_NEW_TOKENS,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        no_repeat_ngram_size: int = DEFAULT_NO_REPEAT_NGRAM_SIZE,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        num_beams: int = DEFAULT_NUM_BEAMS,
        length_penalty: float = DEFAULT_LENGTH_PENALTY,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_keyword_overlap: float = DEFAULT_MIN_KEYWORD_OVERLAP,
    ) -> SummaryResult:
        """
        Summarize Vietnamese text into a concise abstractive summary.

        Automatically switches to hierarchical chunked summarization (`summarize_long_text`)
        when the input exceeds `max_input_tokens` (default 1024), and applies off-topic
        keyword-overlap detection with an automatic fallback retry if needed.
        """
        cleaned = text.strip()
        if not cleaned:
            return SummaryResult("", 0, 0, 0.0)

        t0 = time.perf_counter()
        prompt = self._format_prompt(cleaned)
        # Check full token length without truncating
        full_ids = self.tokenizer.encode(prompt, add_eos=True, max_length=100_000)

        logger.info(
            "summarize() called: chars=%d, tokens=%d, max_input=%d, max_new=%d, beams=%d",
            len(cleaned),
            len(full_ids),
            max_input_tokens,
            max_new_tokens,
            num_beams,
        )

        if len(full_ids) > max_input_tokens:
            return self.summarize_long_text(
                cleaned,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_input_tokens=max_input_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                min_keyword_overlap=min_keyword_overlap,
            )

        res = self._summarize_with_fallback(
            cleaned,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            max_input_tokens=max_input_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            min_keyword_overlap=min_keyword_overlap,
        )
        res.elapsed_seconds = time.perf_counter() - t0
        logger.info(
            "summarize() done: out_tokens=%d, overlap=%.2f, elapsed=%.2fs, summary=%r",
            res.output_tokens,
            res.keyword_overlap,
            res.elapsed_seconds,
            res.summary[:160],
        )
        return res

    def summarize_long_text(
        self,
        text: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        min_new_tokens: int = DEFAULT_MIN_NEW_TOKENS,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        no_repeat_ngram_size: int = DEFAULT_NO_REPEAT_NGRAM_SIZE,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        num_beams: int = DEFAULT_NUM_BEAMS,
        length_penalty: float = DEFAULT_LENGTH_PENALTY,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_keyword_overlap: float = DEFAULT_MIN_KEYWORD_OVERLAP,
    ) -> SummaryResult:
        """
        Hierarchically summarize long Vietnamese text (> max_input_tokens):
          1. Split into overlapping chunks (~800 tokens each, 100 token overlap) along sentence boundaries.
          2. Summarize each chunk independently.
          3. Combine chunk summaries and run a final synthesis pass.
        """
        cleaned = text.strip()
        if not cleaned:
            return SummaryResult("", 0, 0, 0.0)

        t0 = time.perf_counter()
        full_tokens = len(
            self.tokenizer.encode(self._format_prompt(cleaned), add_eos=True, max_length=100_000)
        )
        chunks = self._split_into_chunks(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        logger.info(
            "summarize_long_text(): total_tokens=%d -> %d chunks (size=%d, overlap=%d)",
            full_tokens,
            len(chunks),
            chunk_size,
            chunk_overlap,
        )

        if len(chunks) == 1:
            res = self._summarize_with_fallback(
                chunks[0],
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_input_tokens=max_input_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                min_keyword_overlap=min_keyword_overlap,
            )
            res.elapsed_seconds = time.perf_counter() - t0
            return res

        # Summarize each chunk with proportional output budget
        per_chunk_max = max(96, min(160, max_new_tokens))
        per_chunk_min = min(min_new_tokens, 20)
        chunk_summaries: List[str] = []

        for idx, chunk in enumerate(chunks, start=1):
            c_res = self._summarize_with_fallback(
                chunk,
                max_new_tokens=per_chunk_max,
                min_new_tokens=per_chunk_min,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_input_tokens=max_input_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                min_keyword_overlap=min_keyword_overlap,
            )
            logger.debug("Chunk %d/%d summary: %r", idx, len(chunks), c_res.summary[:120])
            if c_res.summary:
                chunk_summaries.append(c_res.summary)

        combined = " ".join(chunk_summaries).strip()
        combined_tokens = len(
            self.tokenizer.encode(self._format_prompt(combined), add_eos=True, max_length=100_000)
        )

        # If combined summaries still exceed context limit, recursively condense
        if combined_tokens > max_input_tokens:
            final_res = self.summarize_long_text(
                combined,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_input_tokens=max_input_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                min_keyword_overlap=min_keyword_overlap,
            )
        else:
            final_res = self._summarize_with_fallback(
                combined,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_input_tokens=max_input_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                min_keyword_overlap=min_keyword_overlap,
            )

        # Measure overlap against the full original text
        overlap = compute_keyword_overlap(cleaned, final_res.summary)
        warning = None
        if overlap < min_keyword_overlap:
            warning = (
                f"Cảnh báo: Bản tóm tắt có độ trùng khớp từ khóa thấp ({overlap * 100:.0f}%) "
                "so với văn bản gốc."
            )

        return SummaryResult(
            summary=final_res.summary,
            input_tokens=full_tokens,
            output_tokens=final_res.output_tokens,
            elapsed_seconds=time.perf_counter() - t0,
            chunks_processed=len(chunks),
            keyword_overlap=overlap,
            warning=warning,
        )

    def _split_into_chunks(
        self,
        text: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> List[str]:
        """Split text into sentence-aligned chunks with token overlap."""
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            return [text]

        sent_tokens = [
            len(self.tokenizer.encode(s, add_eos=False, max_length=100_000))
            for s in sentences
        ]

        chunks: List[str] = []
        i = 0
        n = len(sentences)
        while i < n:
            cur_sents: List[str] = []
            cur_len = 0
            start_i = i

            while i < n:
                s_len = sent_tokens[i]
                if cur_sents and cur_len + s_len > chunk_size:
                    break
                cur_sents.append(sentences[i])
                cur_len += s_len
                i += 1

            # Handle single oversized sentence by word-splitting
            if len(cur_sents) == 1 and cur_len > chunk_size:
                words = cur_sents[0].split()
                step = max(1, int(len(words) * (chunk_size / max(cur_len, 1))))
                ov_words = max(0, int(step * (chunk_overlap / max(chunk_size, 1))))
                w_idx = 0
                while w_idx < len(words):
                    chunks.append(" ".join(words[w_idx : w_idx + step]))
                    if w_idx + step >= len(words):
                        break
                    w_idx += max(1, step - ov_words)
            else:
                chunks.append(" ".join(cur_sents))

            if i >= n:
                break

            # Step back by overlap tokens for the next chunk
            back_tokens = 0
            back_idx = i
            while back_idx > start_i + 1 and back_tokens < chunk_overlap:
                back_idx -= 1
                back_tokens += sent_tokens[back_idx]
            i = back_idx

        return chunks

    @staticmethod
    def _format_prompt(text: str) -> str:
        return text if text.lower().startswith("vietnews:") else f"vietnews: {text}"

    def _summarize_with_fallback(
        self,
        text: str,
        max_new_tokens: int,
        min_new_tokens: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        max_input_tokens: int,
        num_beams: int,
        length_penalty: float,
        min_keyword_overlap: float,
    ) -> SummaryResult:
        primary = self._summarize_single_chunk(
            text=text,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            max_input_tokens=max_input_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
        )
        primary.keyword_overlap = compute_keyword_overlap(text, primary.summary)

        if primary.keyword_overlap >= min_keyword_overlap:
            return primary

        logger.warning(
            "Low keyword overlap (%.2f < %.2f) on primary summary %r; retrying with fallback params...",
            primary.keyword_overlap,
            min_keyword_overlap,
            primary.summary[:120],
        )

        # Fallback: relax repetition penalty, ensure beam search, expand output budget
        fallback_beams = max(4, num_beams)
        fallback_max_tokens = min(384, max(max_new_tokens + 64, 256))
        fallback_rep_penalty = max(1.0, min(repetition_penalty - 0.15, 1.1))
        retry = self._summarize_single_chunk(
            text=text,
            max_new_tokens=fallback_max_tokens,
            min_new_tokens=min(min_new_tokens, 16),
            repetition_penalty=fallback_rep_penalty,
            no_repeat_ngram_size=2 if no_repeat_ngram_size >= 3 else no_repeat_ngram_size,
            max_input_tokens=max_input_tokens,
            num_beams=fallback_beams,
            length_penalty=max(1.0, length_penalty),
        )
        retry.keyword_overlap = compute_keyword_overlap(text, retry.summary)

        best = retry if retry.keyword_overlap > primary.keyword_overlap else primary
        if best.keyword_overlap < min_keyword_overlap:
            best.warning = (
                f"Cảnh báo: Bản tóm tắt có độ trùng khớp từ khóa thấp "
                f"({best.keyword_overlap * 100:.0f}%) so với văn bản gốc."
            )
            logger.warning("Fallback still had low overlap: %.2f", best.keyword_overlap)
        return best

    def _summarize_single_chunk(
        self,
        text: str,
        max_new_tokens: int,
        min_new_tokens: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        max_input_tokens: int,
        num_beams: int,
        length_penalty: float,
    ) -> SummaryResult:
        t0 = time.perf_counter()
        prompt = self._format_prompt(text)
        input_ids_list = self.tokenizer.encode(prompt, add_eos=True, max_length=max_input_tokens)
        seq_len = len(input_ids_list)

        input_ids = np.array([input_ids_list], dtype=np.int64)
        attention_mask = np.ones((1, seq_len), dtype=np.int64)

        # 1. Run Encoder once
        encoder_hidden_states = self.encoder_sess.run(
            ["last_hidden_state"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
        )[0]

        # 2. Decode (greedy when num_beams <= 1, batched beam search otherwise)
        if num_beams <= 1:
            output_tokens = self._decode_greedy(
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
        else:
            output_tokens = self._decode_beam_search(
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                num_beams=num_beams,
                length_penalty=length_penalty,
            )

        summary_text = self.tokenizer.decode(output_tokens, skip_special_tokens=True)
        return SummaryResult(
            summary=summary_text,
            input_tokens=seq_len,
            output_tokens=len(output_tokens),
            elapsed_seconds=time.perf_counter() - t0,
        )

    def _decode_greedy(
        self,
        encoder_hidden_states: np.ndarray,
        attention_mask: np.ndarray,
        max_new_tokens: int,
        min_new_tokens: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
    ) -> List[int]:
        empty_kv = np.zeros((1, NUM_HEADS, 0, HEAD_DIM), dtype=np.float32)
        past_dec_k: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS
        past_dec_v: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS
        past_enc_k: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS
        past_enc_v: List[np.ndarray] = [empty_kv] * NUM_DECODER_LAYERS

        generated: List[int] = [DECODER_START_TOKEN_ID]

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

            outputs = self.decoder_sess.run(self._decoder_output_names, feeds)
            logits = outputs[0][0, -1, :].copy()

            for layer in range(NUM_DECODER_LAYERS):
                base = 1 + layer * 4
                past_dec_k[layer] = outputs[base]
                past_dec_v[layer] = outputs[base + 1]
                if step == 0:
                    past_enc_k[layer] = outputs[base + 2]
                    past_enc_v[layer] = outputs[base + 3]

            _apply_logit_constraints(
                logits,
                generated,
                step=step,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

            next_token = int(np.argmax(logits))
            if next_token == EOS_TOKEN_ID:
                break
            generated.append(next_token)

        return generated[1:]

    def _decode_beam_search(
        self,
        encoder_hidden_states: np.ndarray,
        attention_mask: np.ndarray,
        max_new_tokens: int,
        min_new_tokens: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        num_beams: int,
        length_penalty: float,
    ) -> List[int]:
        """Batched beam search with KV-cache reordering across beams."""
        # Step 0: single forward pass from DECODER_START_TOKEN_ID to initialize beams & encoder KV
        empty_kv = np.zeros((1, NUM_HEADS, 0, HEAD_DIM), dtype=np.float32)
        feeds0: Dict[str, np.ndarray] = {
            "encoder_attention_mask": attention_mask,
            "input_ids": np.array([[DECODER_START_TOKEN_ID]], dtype=np.int64),
            "encoder_hidden_states": encoder_hidden_states,
            "use_cache_branch": np.array([False], dtype=np.bool_),
        }
        for layer in range(NUM_DECODER_LAYERS):
            feeds0[f"past_key_values.{layer}.decoder.key"] = empty_kv
            feeds0[f"past_key_values.{layer}.decoder.value"] = empty_kv
            feeds0[f"past_key_values.{layer}.encoder.key"] = empty_kv
            feeds0[f"past_key_values.{layer}.encoder.value"] = empty_kv

        out0 = self.decoder_sess.run(self._decoder_output_names, feeds0)
        logits0 = out0[0][0, -1, :].copy()
        _apply_logit_constraints(
            logits0,
            [DECODER_START_TOKEN_ID],
            step=0,
            min_new_tokens=min_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        log_probs0 = _log_softmax(logits0)

        top_ids = np.argpartition(log_probs0, -num_beams)[-num_beams:]
        top_ids = top_ids[np.argsort(log_probs0[top_ids])[::-1]]

        beam_seqs: List[List[int]] = [[DECODER_START_TOKEN_ID, int(tid)] for tid in top_ids]
        beam_scores: np.ndarray = log_probs0[top_ids].astype(np.float64)
        finished: List[Tuple[float, List[int]]] = []

        # Tile encoder tensors and KV-cache to [num_beams, ...]
        enc_hidden_b = np.repeat(encoder_hidden_states, num_beams, axis=0)
        attn_mask_b = np.repeat(attention_mask, num_beams, axis=0)
        past_dec_k = [np.repeat(out0[1 + l * 4], num_beams, axis=0) for l in range(NUM_DECODER_LAYERS)]
        past_dec_v = [np.repeat(out0[1 + l * 4 + 1], num_beams, axis=0) for l in range(NUM_DECODER_LAYERS)]
        past_enc_k = [np.repeat(out0[1 + l * 4 + 2], num_beams, axis=0) for l in range(NUM_DECODER_LAYERS)]
        past_enc_v = [np.repeat(out0[1 + l * 4 + 3], num_beams, axis=0) for l in range(NUM_DECODER_LAYERS)]

        use_cache_true = np.array([True], dtype=np.bool_)

        for step in range(1, max_new_tokens):
            dec_input_ids = np.array([[seq[-1]] for seq in beam_seqs], dtype=np.int64)
            feeds: Dict[str, np.ndarray] = {
                "encoder_attention_mask": attn_mask_b,
                "input_ids": dec_input_ids,
                "encoder_hidden_states": enc_hidden_b,
                "use_cache_branch": use_cache_true,
            }
            for layer in range(NUM_DECODER_LAYERS):
                feeds[f"past_key_values.{layer}.decoder.key"] = past_dec_k[layer]
                feeds[f"past_key_values.{layer}.decoder.value"] = past_dec_v[layer]
                feeds[f"past_key_values.{layer}.encoder.key"] = past_enc_k[layer]
                feeds[f"past_key_values.{layer}.encoder.value"] = past_enc_v[layer]

            outputs = self.decoder_sess.run(self._decoder_output_names, feeds)
            logits_b = outputs[0][:, -1, :].copy()

            # Collect top candidates across all beams
            candidates: List[Tuple[float, int, int]] = []  # (score, beam_idx, token_id)
            k_per_beam = num_beams * 2
            for b in range(num_beams):
                _apply_logit_constraints(
                    logits_b[b],
                    beam_seqs[b],
                    step=step,
                    min_new_tokens=min_new_tokens,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )
                lp = _log_softmax(logits_b[b])
                top_k = np.argpartition(lp, -k_per_beam)[-k_per_beam:]
                for tid in top_k:
                    candidates.append((float(beam_scores[b] + lp[tid]), b, int(tid)))

            candidates.sort(key=lambda x: x[0], reverse=True)

            next_seqs: List[List[int]] = []
            next_scores: List[float] = []
            parent_indices: List[int] = []

            for score, b_idx, tid in candidates:
                if tid == EOS_TOKEN_ID:
                    seq_out = beam_seqs[b_idx][1:]
                    norm_score = score / (max(1, len(seq_out)) ** length_penalty)
                    finished.append((norm_score, seq_out))
                    continue
                next_seqs.append(beam_seqs[b_idx] + [tid])
                next_scores.append(score)
                parent_indices.append(b_idx)
                if len(next_seqs) == num_beams:
                    break

            if not next_seqs:
                break

            # Reorder decoder KV-cache according to surviving parent beams
            order = np.array(parent_indices, dtype=np.int64)
            for layer in range(NUM_DECODER_LAYERS):
                base = 1 + layer * 4
                past_dec_k[layer] = outputs[base][order]
                past_dec_v[layer] = outputs[base + 1][order]

            beam_seqs = next_seqs
            beam_scores = np.array(next_scores, dtype=np.float64)

            # Early stopping once we have enough finished hypotheses and best active cannot beat them
            if len(finished) >= num_beams:
                best_finished = max(finished, key=lambda x: x[0])[0]
                best_active_possible = float(beam_scores[0]) / (
                    max(1, len(beam_seqs[0]) - 1) ** length_penalty
                )
                if best_finished >= best_active_possible:
                    break

        if finished:
            finished.sort(key=lambda x: x[0], reverse=True)
            return finished[0][1]

        # No beam hit EOS before max_new_tokens: pick best normalized active beam
        best_idx = int(
            np.argmax(
                [
                    beam_scores[i] / (max(1, len(beam_seqs[i]) - 1) ** length_penalty)
                    for i in range(len(beam_seqs))
                ]
            )
        )
        return beam_seqs[best_idx][1:]


def _apply_logit_constraints(
    logits: np.ndarray,
    generated: List[int],
    step: int,
    min_new_tokens: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> None:
    """In-place repetition penalty, no-repeat n-gram blocking, and min-length EOS masking."""
    if repetition_penalty != 1.0 and len(generated) > 1:
        for tok_id in set(generated[1:]):
            if logits[tok_id] < 0:
                logits[tok_id] *= repetition_penalty
            else:
                logits[tok_id] /= repetition_penalty

    if no_repeat_ngram_size > 0 and len(generated) >= no_repeat_ngram_size:
        for tok_id in _get_banned_ngram_tokens(generated, no_repeat_ngram_size):
            logits[tok_id] = -1e9

    if step < min_new_tokens:
        logits[EOS_TOKEN_ID] = -1e9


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
