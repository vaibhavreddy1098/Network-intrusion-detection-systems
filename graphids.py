"""GraphIDS model: edge-aware GraphSAGE with a masked Transformer autoencoder."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GraphIDSConfig:
    feature_dim: int
    edge_embedding_dim: int = 64
    transformer_dim: int = 32
    attention_heads: int = 4
    transformer_layers: int = 1
    window_size: int = 512
    gnn_dropout: float = 0.5
    transformer_dropout: float = 0.2
    mask_ratio: float = 0.15
    positional_encoding: str = "none"

    def as_dict(self):
        return asdict(self)


class EdgeGraphSAGE(nn.Module):
    """Mean-aggregate incoming flow features and embed each directed edge."""

    def __init__(self, feature_dim, embedding_dim, dropout):
        super().__init__()
        self.node_projection = nn.Linear(feature_dim, feature_dim)
        self.edge_projection = nn.Linear(feature_dim * 2, embedding_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_normal_(self.node_projection.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_normal_(self.edge_projection.weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, node_features, sources, destinations):
        nodes = F.relu(self.node_projection(node_features))
        edge_context = torch.cat((nodes[sources], nodes[destinations]), dim=1)
        return self.dropout(self.edge_projection(edge_context))


class PositionalEncoding(nn.Module):
    def __init__(self, dimension, max_length, kind):
        super().__init__()
        self.kind = kind
        if kind == "learnable":
            self.values = nn.Parameter(torch.empty(max_length, dimension))
            nn.init.xavier_uniform_(self.values)
        elif kind == "sinusoidal":
            position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
            scale = torch.exp(
                torch.arange(0, dimension, 2, dtype=torch.float32)
                * (-torch.log(torch.tensor(10000.0)) / dimension)
            )
            values = torch.zeros(max_length, dimension)
            values[:, 0::2] = torch.sin(position * scale)
            values[:, 1::2] = torch.cos(position * scale[: values[:, 1::2].shape[1]])
            self.register_buffer("values", values)
        elif kind != "none":
            raise ValueError("positional_encoding must be none, learnable, or sinusoidal")

    def forward(self, values):
        if self.kind == "none":
            return values
        return values + self.values[: values.shape[1]]


class TransformerMaskedAutoencoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.transformer_dim % config.attention_heads:
            raise ValueError("transformer_dim must be divisible by attention_heads")
        self.window_size = config.window_size
        self.mask_ratio = config.mask_ratio
        self.input_projection = nn.Linear(config.edge_embedding_dim, config.transformer_dim)
        self.position = PositionalEncoding(
            config.transformer_dim, config.window_size, config.positional_encoding
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.transformer_dim,
            nhead=config.attention_heads,
            dim_feedforward=256,
            dropout=config.transformer_dropout,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.transformer_dim,
            nhead=config.attention_heads,
            dim_feedforward=256,
            dropout=config.transformer_dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, config.transformer_layers, enable_nested_tensor=False
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, config.transformer_layers)
        self.output_projection = nn.Linear(config.transformer_dim, config.edge_embedding_dim)
        self._initialize_transformer()

    def _initialize_transformer(self):
        for layer in (self.encoder, self.decoder):
            for name, parameter in layer.named_parameters():
                if "weight" in name and parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def _attention_mask(self, length, device):
        upper = torch.triu(
            torch.rand(length, length, device=device) < self.mask_ratio,
            diagonal=1,
        )
        return upper | upper.T

    def forward(self, embeddings, valid_mask=None):
        projected = self.position(self.input_projection(embeddings))
        padding_mask = None if valid_mask is None else ~valid_mask
        mask = (
            self._attention_mask(projected.shape[1], projected.device)
            if self.training and self.mask_ratio > 0
            else None
        )
        memory = self.encoder(projected, mask=mask, src_key_padding_mask=padding_mask)
        decoded = self.decoder(
            projected,
            memory,
            tgt_mask=mask,
            tgt_key_padding_mask=padding_mask,
            memory_key_padding_mask=padding_mask,
        )
        return self.output_projection(decoded)


class GraphIDS(nn.Module):
    """Jointly trained GraphSAGE encoder and Transformer masked autoencoder."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = EdgeGraphSAGE(
            config.feature_dim, config.edge_embedding_dim, config.gnn_dropout
        )
        self.transformer = TransformerMaskedAutoencoder(config)

    def encode(self, node_features, sources, destinations):
        return self.encoder(node_features, sources, destinations)

    def reconstruct(self, embeddings, valid_mask=None):
        return self.transformer(embeddings, valid_mask)


def incoming_edge_means(features, destinations, node_count, fanout=None):
    """Mean-aggregate incoming flow features, optionally limiting each host's fanout."""
    if fanout is not None:
        if fanout < 1:
            raise ValueError("fanout must be positive")
        counts = torch.bincount(destinations, minlength=node_count)
        if counts.numel() and int(counts.max()) > fanout:
            permutation = torch.randperm(len(destinations), device=destinations.device)
            ranked = permutation[destinations[permutation].argsort(stable=True)]
            offsets = counts.cumsum(0) - counts
            ranks = torch.arange(len(ranked), device=destinations.device) - offsets[
                destinations[ranked]
            ]
            selected = ranked[ranks < fanout]
            features = features[selected]
            destinations = destinations[selected]
    sums = features.new_zeros((node_count, features.shape[1]))
    sums.index_add_(0, destinations, features)
    counts = features.new_zeros(node_count)
    counts.index_add_(0, destinations, features.new_ones(len(destinations)))
    return sums / counts.clamp_min(1).unsqueeze(1)
