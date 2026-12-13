"""Pre-norm Transformer для классификатора 4N."""

from torch import nn

from modules.attention import MultiHeadSelfAttention
from modules.embeddings import TokenEmbeddingPipeline


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        return x + self.dropout(self.ffn(self.norm2(x)))


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 max_len=128, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embeddings = TokenEmbeddingPipeline(vocab_size, d_model, max_len, dropout, pad_idx)
        self.layers = nn.ModuleList(
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids, attention_mask=None):
        x = self.embeddings(input_ids)
        # Для всех запросов в одной фразе закрываю одни и те же ключи.
        mask = None if attention_mask is None else attention_mask.unsqueeze(1)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
