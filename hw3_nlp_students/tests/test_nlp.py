"""Локальные проверки без сети и весов RuBERT."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset
from torch import nn
from torch.utils.data import RandomSampler, SequentialSampler

from modules.text_classifier import TextClassifier, masked_mean_pooling
from scripts import train_text as tt


def test_masked_mean_and_gradient():
    x = torch.tensor([[[1.], [3.], [100.]], [[4.], [1.], [1.]]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    out = masked_mean_pooling(x, mask)
    torch.testing.assert_close(out, torch.tensor([[2.], [0.]]))
    out.sum().backward()
    torch.testing.assert_close(x.grad[..., 0], mask.float() / 2)


@pytest.mark.parametrize("shape", [(2,), (1, 3), (2, 4), (2, 3, 1)])
def test_incompatible_shapes(shape):
    with pytest.raises(ValueError):
        masked_mean_pooling(torch.ones(2, 3, 4), torch.ones(shape, dtype=torch.bool))
    with pytest.raises(ValueError):
        masked_mean_pooling(torch.ones(2, 3), torch.ones(2, 3, dtype=torch.bool))


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_classifier_padding_and_grad(pooling):
    model = TextClassifier(20, 3, d_model=8, d_ff=12, pooling=pooling, pad_idx=19).eval()
    short = torch.tensor([[2, 7, 3]])
    batch = torch.tensor([[2, 7, 3, 19, 19], [1, 8, 6, 5, 3]])
    logits = model(batch)
    assert logits.shape == (2, 3)
    torch.testing.assert_close(logits[:1], model(short, short != 19))
    hidden = model.encoder(batch, batch != 19)
    expected = hidden[:, 0] if pooling == "cls" else masked_mean_pooling(hidden, batch != 19)
    torch.testing.assert_close(logits, model.head(expected))
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in model.encoder.parameters()) + 8 * 3 + 3
    assert torch.isfinite(model(torch.full_like(batch, 19))).all()
    logits.square().sum().backward()
    emb = next(m for m in model.encoder.modules() if isinstance(m, nn.Embedding))
    assert emb.weight.grad[7].abs().sum() > 0
    assert emb.weight.grad[19].abs().sum() == 0


class TinyBackbone(nn.Module):
    config = SimpleNamespace(hidden_size=4)

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 4)

    def forward(self, input_ids, attention_mask):
        self.mask = attention_mask
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def test_invalid_pooling():
    with pytest.raises(ValueError):
        TextClassifier(20, 2, pooling="sum")
    with pytest.raises(ValueError):
        tt.PretrainedTextClassifier(TinyBackbone(), 2, pooling="sum")


@pytest.mark.parametrize("freeze", [True, False])
@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_pretrained(freeze, pooling, capsys):
    with patch.object(tt.AutoModel, "from_pretrained", return_value=TinyBackbone()) as load:
        model = tt.get_pretrained_encoder(2, freeze, pooling)
    load.assert_called_once_with(tt.PRETRAINED_NAME)
    assert f"Trainable parameters: {10 if freeze else 90}" in capsys.readouterr().out
    for name, param in model.named_parameters():
        assert param.requires_grad == (not freeze or name.startswith("head."))
    model.eval()
    x = torch.tensor([[1, 2, 0]])
    mask = x.ne(0)
    actual = model(x, mask)
    assert model.backbone.mask is mask
    h = model.backbone.emb(x)
    expected = h[:, 0] if pooling == "cls" else h[:, :2].mean(1)
    torch.testing.assert_close(actual, model.head(expected))


class Tokenizer:
    pad_token_id = 19

    def __call__(self, texts, truncation, max_length):
        assert truncation
        return {"input_ids": [[2, int(t) % 10, 3][:max_length] for t in texts]}


def test_batches():
    batch = tt.batch_collate([([2, 5, 3], 1), ([2, 3], 0)], pad_id=19)
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].tolist() == [[2, 5, 3], [2, 3, 19]]
    assert batch["labels"].dtype == batch["input_ids"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.bool
    assert batch["labels"].tolist() == [1, 0]
    assert torch.equal(batch["attention_mask"], batch["input_ids"].ne(19))


@pytest.mark.parametrize("fast", [False, True])
def test_loaders(fast):
    ids = list(map(str, range(555)))
    split = Dataset.from_dict({"text": ids, "id": ids, "label": ["alarm"] * len(ids)})
    with patch.object(tt, "load_dataset", return_value=dict.fromkeys(tt.FAST_SUBSET, split)) as load:
        loaders = tt.get_dataloaders(Tokenizer(), batch_size=17, num_workers=0, max_len=2, fast=fast)
    load.assert_called_once_with(tt.DATASET_NAME, "ru")
    for i, (name, loader) in enumerate(zip(tt.FAST_SUBSET, loaders)):
        assert isinstance(loader.sampler, RandomSampler if i == 0 else SequentialSampler)
        assert loader.drop_last == (i == 0)
        assert loader.dataset.ids == (tt._subset(split, tt.FAST_SUBSET[name])["id"][:] if fast else ids)
        assert next(iter(loader))["input_ids"].shape == (17, 2)
        if i:
            assert sum(len(b["labels"]) for b in loader) == len(loader.dataset)


def test_training_reproducible_and_frozen():
    batch = tt.batch_collate([([1], 0), ([2], 1)] * 8, 0)

    def run():
        tt.set_seed(5)
        model = tt.PretrainedTextClassifier(TinyBackbone(), 2)
        model.backbone.requires_grad_(False)
        before = model.backbone.emb.weight.clone()
        history = tt.train(model, [batch] * 4, [batch], 5, 0.08, "cpu")
        assert not model.training
        torch.testing.assert_close(model.backbone.emb.weight, before)
        assert history["val_loss"][-1] < history["val_loss"][0]
        assert set(history) == {"train_loss", "val_loss", "val_acc"}
        assert all(len(v) == 5 for v in history.values())
        return history

    assert run() == run()


def test_weighted_loss():
    model = tt.PretrainedTextClassifier(TinyBackbone(), 2, dropout=0.)
    batches = [tt.batch_collate([([1], 0)] * 3, 0), tt.batch_collate([([1], 1)], 0)]
    expected = tt.evaluate(model, batches, nn.CrossEntropyLoss(), "cpu")[0]
    history = tt.train(model, batches, batches, epochs=1, lr=0., device="cpu")
    assert history["train_loss"][0] == pytest.approx(expected)
