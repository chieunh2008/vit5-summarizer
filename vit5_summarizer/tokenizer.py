"""
Pure-Python SentencePiece BPE tokenizer for ViT5 (loaded directly from tokenizer.json).

Zero native dependencies (no `tokenizers` or `sentencepiece` C++ wheel required),
so it runs identically in Python (Windows .exe) and mirrors our pure-Kotlin
Android implementation 1:1.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple


METASPACE = "\u2581"  # '▁'
_MULTI_SPACE_RE = re.compile(r"\s+")


class ViT5Tokenizer:
    """SentencePiece BPE tokenizer compatible with VietAI/vit5-base-vietnews-summarization."""

    def __init__(self, tokenizer_json_path: str | Path) -> None:
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = data["model"]
        self.vocab: Dict[str, int] = model["vocab"]
        self.id_to_token: List[str] = [""] * len(self.vocab)
        for tok, idx in self.vocab.items():
            if 0 <= idx < len(self.id_to_token):
                self.id_to_token[idx] = tok

        self.pad_token_id: int = self.vocab.get("<pad>", 0)
        self.eos_token_id: int = self.vocab.get("</s>", 1)
        self.unk_token_id: int = self.vocab.get("<unk>", 2)
        self.fuse_unk: bool = bool(model.get("fuse_unk", True))

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, merge in enumerate(model.get("merges", [])):
            if isinstance(merge, str):
                parts = merge.split(" ", 1)
                if len(parts) == 2:
                    self.bpe_ranks[(parts[0], parts[1])] = rank
            elif isinstance(merge, (list, tuple)) and len(merge) == 2:
                self.bpe_ranks[(merge[0], merge[1])] = rank

        self._bpe_cache: Dict[str, List[str]] = {}

    @staticmethod
    def _normalize(text: str) -> str:
        # SentencePiece NFKC + collapse runs of whitespace
        text = unicodedata.normalize("NFKC", text)
        text = _MULTI_SPACE_RE.sub(" ", text).strip()
        return text

    @staticmethod
    def _pre_tokenize(text: str) -> List[str]:
        if not text:
            return []
        # Metaspace pre-tokenizer: replace spaces with '▁', prepend '▁', split before each '▁'
        replaced = METASPACE + text.replace(" ", METASPACE)
        pieces: List[str] = []
        start = 0
        for i in range(1, len(replaced)):
            if replaced[i] == METASPACE:
                pieces.append(replaced[start:i])
                start = i
        pieces.append(replaced[start:])
        return pieces

    def _bpe(self, piece: str) -> List[str]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached

        symbols = list(piece)
        if len(symbols) <= 1:
            self._bpe_cache[piece] = symbols
            return symbols

        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            a, b = best_pair
            merged = a + b
            new_symbols: List[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        self._bpe_cache[piece] = symbols
        return symbols

    def encode(
        self,
        text: str,
        add_eos: bool = True,
        max_length: int = 1024,
    ) -> List[int]:
        normalized = self._normalize(text)
        ids: List[int] = []
        for piece in self._pre_tokenize(normalized):
            for tok in self._bpe(piece):
                tid = self.vocab.get(tok)
                if tid is None:
                    if not (self.fuse_unk and ids and ids[-1] == self.unk_token_id):
                        ids.append(self.unk_token_id)
                else:
                    ids.append(tid)

        if add_eos:
            if len(ids) >= max_length:
                ids = ids[: max_length - 1]
            ids.append(self.eos_token_id)
        else:
            if len(ids) > max_length:
                ids = ids[:max_length]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        special = {self.pad_token_id, self.eos_token_id, self.unk_token_id}
        pieces: List[str] = []
        for tid in ids:
            if skip_special_tokens and tid in special:
                continue
            if 0 <= tid < len(self.id_to_token):
                pieces.append(self.id_to_token[tid])
        text = "".join(pieces).replace(METASPACE, " ")
        text = unicodedata.normalize("NFC", text)
        text = _MULTI_SPACE_RE.sub(" ", text).strip()
        # Clean up Vietnamese punctuation spacing produced by Vietnews training data
        text = re.sub(r"\s+([.,;:!?%)\]])", r"\1", text)
        text = re.sub(r"([(\[])\s+", r"\1", text)
        return text
