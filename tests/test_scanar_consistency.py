"""ScanAR training layout (one masked forward) must give the same predictions as step-wise decoding.

A tiny random Qwen3 model in fp32 is driven through ``U1Generator`` with sampling replaced by teacher
forcing. Every hidden state used to predict a visual token is recorded and compared with the hidden
state that the training layout reads for the same token.
"""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from xr_u1.generation import hf as hfgen  # noqa: E402
from xr_u1.generation.sampling import SamplingConfig  # noqa: E402
from xr_u1.processing import EncodedPrompt  # noqa: E402
from xr_u1.scanar import rules  # noqa: E402
from xr_u1.tokens import IDS  # noqa: E402

VOCAB = IDS.vocab_size


class _Proc:
    """Minimal processor: header digits are single ids (as with the real tokenizer)."""

    DIGIT0 = 15  # id of "0" in the Qwen BPE; "*" is 9

    def encode_text(self, s):
        return [9 if ch == "*" else self.DIGIT0 + int(ch) for ch in s]

    def header_ids(self, h, w):
        return [IDS.boi, *self.encode_text(f"{h}*{w}"), IDS.img]

    def parse_header(self, ids):
        s = "".join("*" if i == 9 else str(i - self.DIGIT0) for i in ids)
        h, _, w = s.partition("*")
        return int(h), int(w)


def _tiny_model():
    cfg = transformers.Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                                   tie_word_embeddings=False, pad_token_id=IDS.pad, bos_token_id=IDS.bos, eos_token_id=IDS.eos)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM._from_config(cfg, attn_implementation="sdpa").eval()
    return model


@pytest.mark.parametrize("shapes", [[(3, 4)], [(2, 3), (1, 5), (4, 2)]])
def test_layout_matches_decoding(shapes, monkeypatch):
    torch.manual_seed(1)
    model = _tiny_model()
    proc = _Proc()
    gen = hfgen.U1Generator(model, proc, decoding="scanar")

    prompt = [IDS.bos, *torch.randint(0, 1000, (7,)).tolist(), IDS.bss]
    target: list[int] = []
    grids = []
    for h, w in shapes:
        grid = torch.randint(0, 100, (h, w)) + IDS.visual_offset
        grids.append(grid)
        target += proc.header_ids(h, w)
        for r in range(h):
            target += grid[r].tolist() + ([IDS.eol] if r < h - 1 else [])
        target.append(IDS.eoi)
    target += [IDS.ess, IDS.eos]

    # teacher forcing: text sampler and visual sampler return the reference tokens
    recorded = []  # (hidden [B, ..., D], tokens)
    visual_queue = []
    for grid in grids:
        h, w = grid.shape
        visual_queue += [grid[0, c:c + 1] for c in range(w)] + [grid[r] for r in range(1, h)]
    # header / control tokens are fed by the generator itself; keep only sampled text tokens
    text_queue = [IDS.boi] * len(shapes) + [IDS.ess, IDS.eos]
    header_queue = []
    for h, w in shapes:
        header_queue += proc.encode_text(f"{h}*{w}") + [IDS.img]

    def fake_text_sample(logits, temperature, top_k, top_p, generator=None):
        if logits.shape[-1] == len(gen._header_ids):
            tok = header_queue.pop(0)
            return (gen._header_ids == tok).nonzero()[0, 0]
        return torch.tensor(text_queue.pop(0))

    def fake_visual(hidden, sampling, g):
        toks = visual_queue.pop(0)
        recorded.append((hidden[0].reshape(-1, hidden.shape[-1]).clone(), toks.clone()))
        return toks.view(hidden.shape[1:-1]) if hidden.dim() == 3 else toks.view(())

    monkeypatch.setattr(hfgen, "sample", fake_text_sample)
    monkeypatch.setattr(gen, "_sample_visual", fake_visual)
    out = gen.generate_ids(EncodedPrompt(prompt), None, SamplingConfig(guidance_scale=1.0, max_new_tokens=10_000))
    assert out == target

    # training layout over the full sequence
    seq = torch.tensor(prompt + target)
    spans = [s for s in rules.find_images(seq, IDS.boi, IDS.img, IDS.eoi, IDS.eol, IDS.visual_offset) if s.boi > len(prompt) - 1]
    layout = rules.build_layout(seq, spans)
    mask = rules.dense_mask(layout)
    with torch.no_grad():
        hid = model.model(input_ids=layout.input_ids[None], position_ids=layout.position_ids[None],
                          attention_mask=mask[None, None]).last_hidden_state[0]
    vis_positions = torch.cat([s.visual_positions().flatten() for s in spans])
    train_h = hid[layout.source[vis_positions]]
    dec_h = torch.cat([h for h, _ in recorded])
    assert torch.allclose(train_h, dec_h, atol=1e-4), (train_h - dec_h).abs().max()


def test_rules_match_reference_semantics():
    """Spot checks of the attention rule on a 3x2 image."""
    seq = torch.tensor([IDS.bos, 5, IDS.bss, IDS.boi, 18, 9, 17, IDS.img,
                        IDS.visual_offset, IDS.visual_offset + 1, IDS.eol,
                        IDS.visual_offset + 2, IDS.visual_offset + 3, IDS.eol,
                        IDS.visual_offset + 4, IDS.visual_offset + 5, IDS.eoi])
    spans = rules.find_images(seq, IDS.boi, IDS.img, IDS.eoi, IDS.eol, IDS.visual_offset)
    assert [(s.height, s.width) for s in spans] == [(3, 2)]
    lay = rules.build_layout(seq, spans)
    m = rules.dense_mask(lay)
    v = spans[0].visual_positions()  # [[8, 9], [11, 12], [14, 15]]
    copy = torch.arange(17, 19)
    assert m[v[0, 0], v[0, 1]] == False  # noqa: E712  row 0 is causal
    assert m[v[1, 0], v[1, 1]] and m[v[1, 1], v[1, 0]]  # rows >= 1 see the whole row
    assert not m[v[1, 0], 13]  # but not their own EOL
    assert m[13, v[1, 1]] and m[v[2, 0], 13]  # EOL causal; next row sees it
    assert m[copy[0], copy[1]] and not m[copy[0], v[0, 0]] and m[copy[0], 7]  # commit: prefix + copy only
    assert not m[v[2, 0], copy[0]]  # nobody sees the commit copy
    assert lay.source[v[1]].tolist() == copy.tolist() and lay.source[v[2]].tolist() == v[1].tolist()
    assert lay.source[v[0, 0]] == 7 and lay.source[v[0, 1]] == v[0, 0]
    assert lay.position_ids[copy].tolist() == v[0].tolist()
