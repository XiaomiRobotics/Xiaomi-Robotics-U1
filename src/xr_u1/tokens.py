"""Special tokens and ids of the U1 vocabulary (single source of truth).

Vocabulary layout (282926 ids):
    [0, 151643)          Qwen BPE text tokens
    151643..151645       <|endoftext|>, <|im_start|>, <|im_end|>
    151646..151850       <|extra_0|> .. <|extra_204|>
    151851..151853       <|image token|>, <|image start|>, <|image end|>
    151854..282925       <|visual token 000000|> .. <|visual token 131071|>
"""
from __future__ import annotations

from dataclasses import dataclass

SPECIAL_START_ID = 151643
NUM_EXTRA = 205
VISUAL_VOCAB_SIZE = 131072

PAD = "<|endoftext|>"
BOS = "<|extra_203|>"
EOS = "<|extra_204|>"
BSS = "<|extra_100|>"  # start of supervised / generated segment
ESS = "<|extra_101|>"  # end of supervised / generated segment
EOL = "<|extra_200|>"  # end of an image row
EOF = "<|extra_201|>"
IMG = "<|image token|>"  # ends the "H*W" image header
BOI = "<|image start|>"
EOI = "<|image end|>"
VIS_PLACEHOLDER = "<|VIS_PLH|>"  # marks an input image inside a prompt string; never tokenized


def visual_token(code: int) -> str:
    return f"<|visual token {code:06d}|>"


def special_token_strings() -> list[str]:
    """All special tokens in id order, starting at SPECIAL_START_ID."""
    return (
        [PAD, "<|im_start|>", "<|im_end|>"]
        + [f"<|extra_{i}|>" for i in range(NUM_EXTRA)]
        + [IMG, BOI, EOI]
        + [visual_token(i) for i in range(VISUAL_VOCAB_SIZE)]
    )


def _id(token: str) -> int:
    if token.startswith("<|extra_"):
        return SPECIAL_START_ID + 3 + int(token[len("<|extra_"):-2])
    return {PAD: 151643, IMG: 151851, BOI: 151852, EOI: 151853}[token]


@dataclass(frozen=True)
class TokenIds:
    pad: int = _id(PAD)
    bos: int = _id(BOS)
    eos: int = _id(EOS)
    bss: int = _id(BSS)
    ess: int = _id(ESS)
    eol: int = _id(EOL)
    eof: int = _id(EOF)
    img: int = _id(IMG)
    boi: int = _id(BOI)
    eoi: int = _id(EOI)
    visual_offset: int = 151854
    visual_vocab_size: int = VISUAL_VOCAB_SIZE

    @property
    def vocab_size(self) -> int:
        return self.visual_offset + self.visual_vocab_size

    def is_visual(self, token_id: int) -> bool:
        return token_id >= self.visual_offset


IDS = TokenIds()
assert IDS.bos == 151849 and IDS.eos == 151850 and IDS.bss == 151746 and IDS.eol == 151846
assert IDS.vocab_size == 282926
