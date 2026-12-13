"""Батчи и входной слой для автономного запуска раздела 4N."""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def collate_fn(sequences: list[list[int]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("Empty batch")
    ids = [torch.tensor(seq, dtype=torch.long) for seq in sequences]
    padded = pad_sequence(ids, batch_first=True, padding_value=pad_id)
    # Длины я уже знаю до паддинга, по ним и отмечаю настоящие токены.
    lengths = torch.tensor([len(seq) for seq in sequences])
    mask = torch.arange(padded.size(1))[None, :] < lengths[:, None]
    return padded, mask


class TokenEmbeddingPipeline(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=128, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        positions = torch.arange(max_len)[:, None]
        freq = torch.exp(-math.log(10000) * torch.arange(0, d_model, 2) / d_model)
        angles = positions * freq
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = angles.sin()
        # При нечётном d_model для косинусов на одно место меньше.
        pe[:, 1::2] = angles[:, :d_model // 2].cos()
        self.register_buffer("pe", pe)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        length = input_ids.size(1)
        if length > self.pe.size(0):
            raise ValueError(f"Sequence length {length} exceeds max_len={self.pe.size(0)}")
        return self.dropout(self.norm(self.embedding(input_ids) + self.pe[:length]))
