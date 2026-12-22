import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.embeddings import (
    LearnablePositionalEmbedding, TokenEmbeddingPipeline, collate_fn,
    sinusoidal_positional_encoding,
)
from modules.attention import MultiHeadAttention, scaled_dot_product_attention
from modules.transformer import TransformerEncoder, TransformerEncoderBlock


@pytest.mark.parametrize("cls", [BPETokenizer, SmilesTokenizer])
def test_unfitted(cls):
    tok = cls()
    with pytest.raises(RuntimeError):
        tok.encode("C")
    with pytest.raises(RuntimeError):
        tok.decode([])


def test_weighted_merges_and_refit():
    bpe = BPETokenizer()
    with pytest.raises(ValueError):
        bpe.fit(["ab"], 0)
    bpe.fit(["xy ab ab ab"], 5)
    assert bpe._merges == [("a", "b</w>")]
    assert len(bpe.encode("ab xy")) == 3
    assert bpe.decode(bpe.encode("   xy   ab  ")) == "xy ab"
    bpe.vocab.clear()
    assert len(bpe.vocab) == 5
    with pytest.raises(KeyError):
        bpe.encode("z")
    with pytest.raises(KeyError):
        bpe.decode([-1])
    bpe.fit(["мама мыла раму"], 1000)
    assert len(bpe.encode("мама мыла раму")) == 3
    assert bpe.decode(bpe.encode("мама мыла раму")) == "мама мыла раму"
    assert "ab</w>" not in bpe.vocab


def test_smiles():
    t = SmilesTokenizer()
    assert t.tokenize("Cl[C@@H](Br)[nH]") == ["Cl", "[C@@H]", "(", "Br", ")", "[nH]"]
    t.fit(["ClCBr", "CC(=O)[O-]"])
    assert list(t.vocab) == t.SPECIAL_TOKENS + sorted({"Cl", "C", "Br", "(", "=", "O", ")", "[O-]"})
    assert t.encode("F") == [2, 1, 3]
    assert t.decode([2, 1, 90, 3], False) == "<bos><unk><eos>"
    assert t.decode(t.encode("CC(=O)[O-]")) == "CC(=O)[O-]"
    assert t.encode("Cl", False) == [t.vocab["Cl"]]
    t.vocab.clear()
    assert t.vocab_size == 12


@pytest.mark.parametrize("dim", [1, 4, 7])
def test_positions(dim):
    pe = sinusoidal_positional_encoding(5, dim)
    expected = torch.tensor([
        [(math.sin if i % 2 == 0 else math.cos)(p / 10000 ** (2 * (i // 2) / dim))
         for i in range(dim)] for p in range(5)
    ])
    torch.testing.assert_close(pe, expected)
    learned = LearnablePositionalEmbedding(5, dim)
    y = learned(torch.zeros(2, 3, dim))
    torch.testing.assert_close(y[0], y[1])
    y.sum().backward()
    assert next(learned.parameters()).grad.abs().sum() > 0
    with pytest.raises(ValueError):
        learned(torch.zeros(1, 6, dim))


@pytest.mark.parametrize("shape", [(0, 4), (2, -1)])
def test_bad_dimensions(shape):
    for fn in (sinusoidal_positional_encoding, LearnablePositionalEmbedding):
        with pytest.raises(ValueError):
            fn(*shape)


def test_batch_and_embedding_order():
    ids, mask = collate_fn([[2, 3], [], [4]], pad_id=9)
    assert ids.tolist() == [[2, 3], [9, 9], [4, 9]]
    assert torch.equal(mask, ids != 9)
    assert collate_fn([[], []])[0].shape == (2, 0)
    with pytest.raises(ValueError):
        collate_fn([])
    pipe = TokenEmbeddingPipeline(10, 4, 2, dropout=0, layer_norm=False, pad_idx=9)
    assert "pe" not in pipe.state_dict()
    torch.testing.assert_close(pipe(ids), pipe.token_embedding(ids) * 2 + sinusoidal_positional_encoding(2, 4))
    learned = TokenEmbeddingPipeline(10, 4, 2, pos_encoding="learnable", dropout=0)
    assert learned(ids).shape == (3, 2, 4)
    with pytest.raises(ValueError):
        pipe(torch.ones(1, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        TokenEmbeddingPipeline(10, 4, 2, pos_encoding="bad")


def test_attention_with_broadcast_and_empty_mask():
    q = torch.randn(2, 3, 2, 5, requires_grad=True)
    k = torch.randn(2, 3, 4, 5, requires_grad=True)
    v = torch.randn(2, 3, 4, 6, requires_grad=True)
    mask = torch.tensor([True, True, False, False]).expand(2, 1, 1, 4)
    out, weights = scaled_dot_product_attention(q, k, v, mask)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, expected)
    assert weights[..., 2:].count_nonzero() == 0
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3, 2))
    empty, _ = scaled_dot_product_attention(q, k, v, torch.zeros_like(mask))
    assert empty.count_nonzero() == 0
    out.square().sum().backward()
    for x in (q, k, v):
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("heads", [1, 3])
def test_multihead_cross_attention(heads):
    with pytest.raises(ValueError):
        MultiHeadAttention(7, 2)
    mha = MultiHeadAttention(6, heads)
    assert sum(p.numel() for p in mha.parameters()) == 4 * (36 + 6)
    ref = nn.MultiheadAttention(6, heads, batch_first=True)
    with torch.no_grad():
        projections = [mha.w_q, mha.w_k, mha.w_v]
        ref.in_proj_weight.copy_(torch.cat([p.weight for p in projections]))
        ref.in_proj_bias.copy_(torch.cat([p.bias for p in projections]))
        ref.out_proj.load_state_dict(mha.w_o.state_dict())
    q, k, v = torch.randn(2, 3, 6), torch.randn(2, 5, 6), torch.randn(2, 5, 6)
    mask = torch.tensor([[True, True, False, False, False], [True] * 5])
    expected, _ = ref(q, k, v, key_padding_mask=~mask)
    torch.testing.assert_close(mha(q, k, v, mask[:, None]), expected)


def test_pre_norm_and_residual():
    block = TransformerEncoderBlock(6, 2, 10, dropout=0.1).eval()
    assert sum(isinstance(m, nn.Dropout) for m in block.modules()) == 3
    x = torch.randn(3, 4, 6)
    normed = block.norm1(x)
    h = x + block.self_attn(normed, normed, normed)
    torch.testing.assert_close(block(x), h + block.linear2(F.gelu(block.linear1(block.norm2(h)))))
    block(x).square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
    with torch.no_grad():
        for param in block.parameters():
            param.zero_()
    torch.testing.assert_close(block(x), x)


def test_encoder_stack_and_mask():
    model = TransformerEncoder(10, 8, 2, 12, 3, 10).eval()
    assert len({id(layer) for layer in model.layers}) == 3
    ids = torch.tensor([[1, 2, 3, 0, 0]])
    full = model(ids, ids != 0)
    torch.testing.assert_close(full[:, :3], model(ids[:, :3]))
    assert not torch.allclose(full, model(ids))
    torch.testing.assert_close(full, model(ids, (ids != 0).unsqueeze(1)))
