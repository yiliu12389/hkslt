import math

import torch
from torch import Tensor, nn


def build_activation(name):
    name = name.lower()
    if name == "relu":
        return nn.ReLU
    if name == "gelu":
        return nn.GELU
    if name == "tanh":
        return nn.Tanh
    if name == "swish":
        return nn.SiLU
    raise ValueError(f"Unknown activation: {name}")


def subsequent_mask(size, device=None):
    return torch.tril(
        torch.ones(size, size, dtype=torch.bool, device=device)
    ).unsqueeze(0)


class PositionalEncoding(nn.Module):
    def __init__(self, size=512, max_len=5000):
        super().__init__()

        if size % 2 != 0:
            raise ValueError("Sinusoidal positional encoding needs even size")

        pe = torch.zeros(max_len, size)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, size, 2, dtype=torch.float32)
            * (-math.log(10000.0) / size)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        # x: [B,T,D]
        return x + self.pe[:, :x.size(1)]


class MultiHeadedAttention(nn.Module):
    def __init__(self, num_heads, size, dropout=0.1):
        super().__init__()

        if size % num_heads != 0:
            raise ValueError("hidden size must be divisible by num_heads")

        self.num_heads = num_heads
        self.head_size = size // num_heads
        self.model_size = size

        self.k_layer = nn.Linear(size, size)
        self.v_layer = nn.Linear(size, size)
        self.q_layer = nn.Linear(size, size)
        self.output_layer = nn.Linear(size, size)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, k, v, q, mask=None, return_weights=False):
        batch_size = k.size(0)
        key_len = k.size(1)
        query_len = q.size(1)

        k = self.k_layer(k).view(
            batch_size, key_len, self.num_heads, self.head_size
        ).transpose(1, 2)
        v = self.v_layer(v).view(
            batch_size, key_len, self.num_heads, self.head_size
        ).transpose(1, 2)
        q = self.q_layer(q).view(
            batch_size, query_len, self.num_heads, self.head_size
        ).transpose(1, 2)

        scores = torch.matmul(
            q / math.sqrt(self.head_size),
            k.transpose(2, 3),
        )

        if mask is not None:
            scores = scores.masked_fill(
                ~mask.unsqueeze(1),
                float("-inf"),
            )

        weights = self.softmax(scores)
        context = torch.matmul(self.dropout(weights), v)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, query_len, self.model_size
        )

        output = self.output_layer(context)

        if return_weights:
            return output, weights.mean(dim=1)
        return output, None


class PositionwiseFeedForward(nn.Module):
    def __init__(
        self,
        input_size,
        ff_size,
        dropout=0.1,
        alpha=1.0,
        layer_norm="post",
        activation="relu",
    ):
        super().__init__()

        activation_fn = build_activation(activation)
        self.layer_norm = nn.LayerNorm(input_size, eps=1e-6)
        self.pwff_layer = nn.Sequential(
            nn.Linear(input_size, ff_size),
            activation_fn(),
            nn.Dropout(dropout),
            nn.Linear(ff_size, input_size),
            nn.Dropout(dropout),
        )
        self.alpha = alpha
        self.layer_norm_position = layer_norm

    def forward(self, x):
        residual = x

        if self.layer_norm_position == "pre":
            x = self.layer_norm(x)

        x = self.pwff_layer(x) + self.alpha * residual

        if self.layer_norm_position == "post":
            x = self.layer_norm(x)

        return x


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        size=512,
        ff_size=1024,
        num_heads=8,
        dropout=0.1,
        alpha=1.0,
        layer_norm="post",
        activation="relu",
    ):
        super().__init__()

        self.layer_norm = nn.LayerNorm(size, eps=1e-6)
        self.self_attention = MultiHeadedAttention(
            num_heads,
            size,
            dropout,
        )
        self.feed_forward = PositionwiseFeedForward(
            size,
            ff_size,
            dropout,
            alpha,
            layer_norm,
            activation,
        )
        self.dropout = nn.Dropout(dropout)
        self.alpha = alpha
        self.layer_norm_position = layer_norm

    def forward(self, x, mask):
        residual = x

        if self.layer_norm_position == "pre":
            x = self.layer_norm(x)

        x, _ = self.self_attention(x, x, x, mask)
        x = self.dropout(x) + self.alpha * residual

        if self.layer_norm_position == "post":
            x = self.layer_norm(x)

        return self.feed_forward(x)


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        hidden_size=512,
        ff_size=1024,
        num_layers=2,
        num_heads=8,
        dropout=0.1,
        emb_dropout=0.1,
        layer_norm="post",
        activation="relu",
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                size=hidden_size,
                ff_size=ff_size,
                num_heads=num_heads,
                dropout=dropout,
                layer_norm=layer_norm,
                activation=activation,
            )
            for _ in range(num_layers)
        ])
        self.pe = PositionalEncoding(hidden_size)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.layer_norm = (
            nn.LayerNorm(hidden_size, eps=1e-6)
            if layer_norm == "pre" else None
        )

    def forward(self, x, src_length=None, mask=None):
        del src_length

        x = self.pe(x)
        x = self.emb_dropout(x)

        for layer in self.layers:
            x = layer(x, mask)

        if self.layer_norm is not None:
            x = self.layer_norm(x)

        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        size=512,
        ff_size=1024,
        num_heads=8,
        dropout=0.1,
        alpha=1.0,
        layer_norm="post",
        activation="relu",
    ):
        super().__init__()

        self.layer_norm = nn.LayerNorm(size, eps=1e-6)
        self.self_attention = MultiHeadedAttention(num_heads, size, dropout)
        self.cross_attention = MultiHeadedAttention(num_heads, size, dropout)
        self.feed_forward = PositionwiseFeedForward(
            size,
            ff_size,
            dropout,
            alpha,
            layer_norm,
            activation,
        )
        self.dropout = nn.Dropout(dropout)
        self.alpha = alpha
        self.layer_norm_position = layer_norm

    def forward(self, x, memory, src_mask, trg_mask):
        residual = x

        if self.layer_norm_position == "pre":
            x = self.layer_norm(x)

        x, _ = self.self_attention(x, x, x, trg_mask)
        x = self.dropout(x) + self.alpha * residual

        if self.layer_norm_position == "post":
            x = self.layer_norm(x)

        residual = x

        if self.layer_norm_position == "pre":
            x = self.layer_norm(x)

        x, _ = self.cross_attention(memory, memory, x, src_mask)
        x = self.dropout(x) + self.alpha * residual

        if self.layer_norm_position == "post":
            x = self.layer_norm(x)

        return self.feed_forward(x)


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        hidden_size=512,
        ff_size=1024,
        num_layers=2,
        num_heads=8,
        dropout=0.1,
        emb_dropout=0.1,
        layer_norm="post",
        activation="relu",
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            TransformerDecoderLayer(
                size=hidden_size,
                ff_size=ff_size,
                num_heads=num_heads,
                dropout=dropout,
                layer_norm=layer_norm,
                activation=activation,
            )
            for _ in range(num_layers)
        ])
        self.pe = PositionalEncoding(hidden_size)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.layer_norm = (
            nn.LayerNorm(hidden_size, eps=1e-6)
            if layer_norm == "pre" else None
        )

    def forward(self, trg_embed, encoder_output, src_mask, trg_mask):
        x = self.pe(trg_embed)
        x = self.emb_dropout(x)
        trg_mask = trg_mask & subsequent_mask(
            trg_embed.size(1),
            device=trg_embed.device,
        )

        attention = None
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, trg_mask)

        if self.layer_norm is not None:
            x = self.layer_norm(x)

        return x, attention
