# Copyright 2025 BAAI and Xiaomi Robotics. SPDX-License-Identifier: Apache-2.0
"""Tiktoken-based tokenizer for Xiaomi-Robotics-U1.

Self-contained so it can be loaded with ``AutoTokenizer.from_pretrained(..., trust_remote_code=True)``.
Special tokens (text extras, image markers and the 131072 visual tokens) are generated in code;
only the BPE ranks file ``u1.tiktoken`` is needed.
"""
from __future__ import annotations

import base64
import os
import unicodedata
from typing import Collection, Optional, Union

import tiktoken
from transformers import AddedToken, PreTrainedTokenizer

VOCAB_FILES_NAMES = {"vocab_file": "u1.tiktoken"}
PAT_STR = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)
SPECIAL_START_ID = 151643
VISUAL_VOCAB_SIZE = 131072


def _special_tokens() -> list[str]:
    return (
        ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        + [f"<|extra_{i}|>" for i in range(205)]
        + ["<|image token|>", "<|image start|>", "<|image end|>"]
        + [f"<|visual token {i:06d}|>" for i in range(VISUAL_VOCAB_SIZE)]
    )


def _load_ranks(path: str) -> dict[bytes, int]:
    with open(path, "rb") as f:
        return {base64.b64decode(tok): int(rank) for tok, rank in (line.split() for line in f.read().splitlines() if line)}


class U1Tokenizer(PreTrainedTokenizer):
    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file: str, errors: str = "replace", **kwargs):
        self.errors = errors
        self.mergeable_ranks = _load_ranks(vocab_file)
        self.special_tokens = {tok: i for i, tok in enumerate(_special_tokens(), start=SPECIAL_START_ID)}
        self.encoding = tiktoken.Encoding(
            "xiaomi_u1", pat_str=PAT_STR, mergeable_ranks=self.mergeable_ranks, special_tokens=self.special_tokens
        )
        self.decoder: dict[int, Union[bytes, str]] = {v: k for k, v in self.mergeable_ranks.items()}
        self.decoder.update({v: k for k, v in self.special_tokens.items()})
        kwargs.setdefault("bos_token", "<|extra_203|>")
        kwargs.setdefault("eos_token", "<|extra_204|>")
        kwargs.setdefault("pad_token", "<|endoftext|>")
        super().__init__(errors=errors, **kwargs)

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["encoding"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.encoding = tiktoken.Encoding(
            "xiaomi_u1", pat_str=PAT_STR, mergeable_ranks=self.mergeable_ranks, special_tokens=self.special_tokens
        )

    # ------------------------------------------------------------------ vocab
    @property
    def vocab_size(self) -> int:
        return self.encoding.n_vocab

    def __len__(self) -> int:
        return self.encoding.n_vocab

    def get_vocab(self) -> dict:
        vocab = {k.decode("utf-8", errors="replace") if isinstance(k, bytes) else k: v for k, v in self.mergeable_ranks.items()}
        vocab.update(self.special_tokens)
        return vocab

    def _add_tokens(self, new_tokens: list[Union[str, AddedToken]], special_tokens: bool = False) -> int:
        for tok in new_tokens:
            surface = tok.content if isinstance(tok, AddedToken) else tok
            if surface not in self.special_tokens:
                raise ValueError(f"U1Tokenizer cannot add new token {surface!r}")
        return 0

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> tuple[str]:
        path = os.path.join(save_directory, (filename_prefix + "-" if filename_prefix else "") + "u1.tiktoken")
        with open(path, "w", encoding="utf8") as f:
            for tok, rank in self.mergeable_ranks.items():
                f.write(base64.b64encode(tok).decode("utf8") + " " + str(rank) + "\n")
        return (path,)

    # ------------------------------------------------------------- encoding
    def encode_text(self, text: str) -> list[int]:
        """Fast path: text (special tokens allowed) -> ids, without HF overhead."""
        return self.encoding.encode(unicodedata.normalize("NFC", text), allowed_special="all")

    def tokenize(
        self, text: str, allowed_special: Union[set, str] = "all", disallowed_special: Union[Collection, str] = (), **kwargs
    ) -> list[Union[bytes, str]]:
        text = unicodedata.normalize("NFC", text)
        ids = self.encoding.encode(text, allowed_special=allowed_special, disallowed_special=disallowed_special)
        return [self.decoder[i] for i in ids]

    def convert_tokens_to_string(self, tokens: list[Union[bytes, str]]) -> str:
        out, buf = "", b""
        for t in tokens:
            if isinstance(t, bytes):
                buf += t
                continue
            if buf:
                out, buf = out + buf.decode("utf-8", errors=self.errors), b""
            out += t
        return out + (buf.decode("utf-8", errors=self.errors) if buf else "")

    def _convert_token_to_id(self, token: Union[bytes, str]) -> int:
        if token in self.special_tokens:
            return self.special_tokens[token]
        if token in self.mergeable_ranks:
            return self.mergeable_ranks[token]
        raise ValueError(f"unknown token {token!r}")

    def _convert_id_to_token(self, index: int) -> Union[bytes, str]:
        if index in self.decoder:
            return self.decoder[index]
        raise ValueError(f"unknown id {index}")

    def _tokenize(self, text: str, **kwargs):
        raise NotImplementedError

    def _decode(self, token_ids: Union[int, list[int]], skip_special_tokens: bool = False, errors: Optional[str] = None, **kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if skip_special_tokens:
            token_ids = [i for i in token_ids if i < SPECIAL_START_ID]
        return self.encoding.decode(token_ids, errors=errors or self.errors)
