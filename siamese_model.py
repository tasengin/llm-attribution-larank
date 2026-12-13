"""Siamese transformer architecture used to extract general-purpose 128-d document embeddings."""
from typing import List

import torch
import torch.nn as nn
from transformers import AutoModel


class SiameseTransformer(nn.Module):
    def __init__(
        self,
        model_name: str,
        layers: List[int] = (512, 128),
        dropout: float = 0.15,
        use_contrastive: bool = True,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.use_contrastive = use_contrastive

        seq_layers = []
        current_dim = hidden_size
        for hidden_dim in layers:
            seq_layers.append(nn.Linear(current_dim, hidden_dim))
            seq_layers.append(nn.ReLU())
            seq_layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        self.feature_extractor = nn.Sequential(*seq_layers)
        self.feature_dim = current_dim

        if not use_contrastive:
            self.classifier = nn.Sequential(
                nn.Dropout(dropout * 0.5),
                nn.Linear(current_dim, 1),
            )

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]

    def forward(self, input_ids_a, attention_mask_a, input_ids_b, attention_mask_b):
        input_ids = torch.cat([input_ids_a, input_ids_b], dim=0)
        attention_mask = torch.cat([attention_mask_a, attention_mask_b], dim=0)
        encoded = self.encode(input_ids, attention_mask)
        split_index = input_ids_a.size(0)
        za, zb = encoded[:split_index], encoded[split_index:]
        feat_a = self.feature_extractor(za)
        feat_b = self.feature_extractor(zb)
        if self.use_contrastive:
            return feat_a, feat_b
        distance = torch.abs(feat_a - feat_b)
        return self.classifier(distance).squeeze(-1)
