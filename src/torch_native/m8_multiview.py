"""M8 multi-view phase-preserving model (research only; torch-only).

Views:
  raw phase curves (purge, analyte, air/post-purge, heating, cooling) with masks
  current compensated X[36,100] + masks
  M7 shape+relative features
  M7 mask/support features
Each view has its own encoder; a fusion MLP produces the classifier logits and
a 64-d embedding used by optional representation-learning losses.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class M8Config:
    hidden_channels: int = 16
    dropout: float = 0.20
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    supcon_weight: float = 0.3
    supcon_temperature: float = 0.2
    metric_weight: float = 0.3
    metric_margin: float = 0.2


class ConvViewEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(features)
        return torch.cat(
            (self.avg_pool(encoded).flatten(1), self.max_pool(encoded).flatten(1)), dim=1
        )


class M8MultiViewNet(nn.Module):
    def __init__(
        self,
        *,
        m7_shape_relative_dim: int = 182,
        m7_mask_dim: int = 68,
        hidden_channels: int = 16,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.m7_shape_relative_dim = int(m7_shape_relative_dim)
        self.m7_mask_dim = int(m7_mask_dim)
        self.dropout_probability = float(dropout)
        self.purge_encoder = ConvViewEncoder(16, hidden_channels, dropout)  # 8 signal + 8 mask
        self.analyte_encoder = ConvViewEncoder(16, hidden_channels, dropout)
        self.air_encoder = ConvViewEncoder(16, hidden_channels, dropout)
        self.heating_encoder = ConvViewEncoder(24, hidden_channels, dropout)  # 12 + 12
        self.cooling_encoder = ConvViewEncoder(24, hidden_channels, dropout)
        self.compensated_encoder = ConvViewEncoder(70, hidden_channels, dropout)  # 36 X + 34 mask
        self.m7_shape_encoder = nn.Sequential(
            nn.Linear(self.m7_shape_relative_dim, 64), nn.GELU(), nn.Dropout(dropout)
        )
        self.m7_mask_encoder = nn.Sequential(
            nn.Linear(self.m7_mask_dim, 32), nn.GELU(), nn.Dropout(dropout)
        )
        fusion_input = 5 * 2 * hidden_channels + 2 * hidden_channels + 64 + 32
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(64, 7)

    @staticmethod
    def _phase_view(
        curves: torch.Tensor,
        masks: torch.Tensor,
        phase_index: int,
        direction_index: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if direction_index is None:
            signal = curves[:, phase_index]
            mask = masks[:, phase_index]
        else:
            signal = curves[:, phase_index, direction_index]
            mask = masks[:, phase_index, direction_index]
        n = signal.shape[0]
        signal = signal.reshape(n, -1, signal.shape[-1]) * mask.reshape(n, -1, mask.shape[-1]).float()
        mask_flat = mask.reshape(n, -1, mask.shape[-1]).float()
        return torch.cat((signal, mask_flat), dim=1), mask.reshape(n, -1, mask.shape[-1])

    @staticmethod
    def _heating_cooling_view(
        curves: torch.Tensor, masks: torch.Tensor, direction_index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        signal = curves[:, :, direction_index]  # [N, phases, channels, T]
        mask = masks[:, :, direction_index]
        n = signal.shape[0]
        signal = signal.reshape(n, -1, signal.shape[-1]) * mask.reshape(n, -1, mask.shape[-1]).float()
        mask_flat = mask.reshape(n, -1, mask.shape[-1]).float()
        return torch.cat((signal, mask_flat), dim=1), mask_flat

    @staticmethod
    def _compensated_view(
        x: torch.Tensor, feature_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # X already has masked signal cells zeroed; append flattened 34 validity rows.
        mask_flat = feature_mask.reshape(x.shape[0], -1, x.shape[-1]).float()
        return torch.cat((x, mask_flat), dim=1), mask_flat

    def encode(
        self,
        phase_curves: torch.Tensor,
        phase_masks: torch.Tensor,
        compensated_x: torch.Tensor,
        compensated_masks: torch.Tensor,
        m7_shape_relative: torch.Tensor,
        m7_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        purge, _ = self._phase_view(phase_curves, phase_masks, 0, None)
        analyte, _ = self._phase_view(phase_curves, phase_masks, 1, None)
        air, _ = self._phase_view(phase_curves, phase_masks, 2, None)
        heating, _ = self._heating_cooling_view(phase_curves, phase_masks, 1)
        cooling, _ = self._heating_cooling_view(phase_curves, phase_masks, 0)
        compensated, _ = self._compensated_view(compensated_x, compensated_masks)
        purge_e = self.purge_encoder(purge)
        analyte_e = self.analyte_encoder(analyte)
        air_e = self.air_encoder(air)
        heating_e = self.heating_encoder(heating)
        cooling_e = self.cooling_encoder(cooling)
        compensated_e = self.compensated_encoder(compensated)
        shape_e = self.m7_shape_encoder(m7_shape_relative)
        mask_e = self.m7_mask_encoder(m7_mask)
        fused = torch.cat(
            (purge_e, analyte_e, air_e, heating_e, cooling_e, compensated_e, shape_e, mask_e),
            dim=1,
        )
        embedding = self.fusion(fused)
        return embedding, (purge_e, analyte_e, air_e, heating_e, cooling_e, compensated_e, shape_e, mask_e)

    def forward(
        self,
        phase_curves: torch.Tensor,
        phase_masks: torch.Tensor,
        compensated_x: torch.Tensor,
        compensated_masks: torch.Tensor,
        m7_shape_relative: torch.Tensor,
        m7_mask: torch.Tensor,
        *,
        return_embedding: bool = False,
    ):
        embedding, _ = self.encode(
            phase_curves, phase_masks, compensated_x, compensated_masks, m7_shape_relative, m7_mask
        )
        logits = self.classifier(embedding)
        return (logits, embedding) if return_embedding else logits


def _supervised_contrastive_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, temperature: float
) -> torch.Tensor:
    z = F.normalize(embeddings, p=2, dim=1)
    similarity = (z @ z.T) / max(float(temperature), 1e-6)
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    similarity = similarity.masked_fill(eye, -1e9)
    positive = (labels[:, None] == labels[None, :]) & ~eye
    log_prob = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    positives = positive.sum(dim=1)
    valid = positives > 0
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    per_anchor = -(log_prob * positive.float()).sum(dim=1) / positives.clamp(min=1)
    return per_anchor[valid].mean()


def _triplet_metric_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, margin: float
) -> torch.Tensor:
    z = F.normalize(embeddings, p=2, dim=1)
    distances = torch.cdist(z, z, p=2)
    positive = labels[:, None] == labels[None, :]
    negative = ~positive
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    positive = positive & ~eye
    losses = []
    for index in range(z.shape[0]):
        pos = distances[index][positive[index]]
        neg = distances[index][negative[index]]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        losses.append(F.relu(pos[:, None] - neg[None, :] + float(margin)).mean())
    if not losses:
        return embeddings.sum() * 0.0
    return torch.stack(losses).mean()


def train_m8_model(
    train_views: dict[str, torch.Tensor],
    train_labels: torch.Tensor,
    *,
    config: M8Config,
    mode: str = "ce",
    seed: int | None = None,
) -> M8MultiViewNet:
    if mode not in ("ce", "supcon", "metric"):
        raise ValueError("mode must be ce, supcon or metric.")
    torch.manual_seed(int(config.seed if seed is None else seed))
    model = M8MultiViewNet(
        m7_shape_relative_dim=int(train_views["m7_shape_relative"].shape[1]),
        m7_mask_dim=int(train_views["m7_mask"].shape[1]),
        hidden_channels=config.hidden_channels,
        dropout=config.dropout,
    )
    model.train()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(int(config.seed if seed is None else seed))
    n = int(train_labels.shape[0])
    for _epoch in range(config.epochs):
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, config.batch_size):
            indices = order[start : start + config.batch_size]
            if indices.numel() < 2:
                continue
            batch = {key: value.index_select(0, indices) for key, value in train_views.items()}
            labels = train_labels.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            logits, embedding = model(
                batch["phase_curves"], batch["phase_masks"], batch["compensated_x"],
                batch["compensated_masks"], batch["m7_shape_relative"], batch["m7_mask"],
                return_embedding=True,
            )
            loss = F.cross_entropy(logits, labels)
            if mode == "supcon":
                loss = loss + config.supcon_weight * _supervised_contrastive_loss(
                    embedding, labels, config.supcon_temperature
                )
            elif mode == "metric":
                loss = loss + config.metric_weight * _triplet_metric_loss(
                    embedding, labels, config.metric_margin
                )
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def predict_m8_model(model: M8MultiViewNet, views: dict[str, torch.Tensor]) -> torch.Tensor:
    model.eval()
    logits = model(
        views["phase_curves"], views["phase_masks"], views["compensated_x"],
        views["compensated_masks"], views["m7_shape_relative"], views["m7_mask"],
    )
    return logits.argmax(dim=1).detach().cpu()


@torch.no_grad()
def embed_m8_model(model: M8MultiViewNet, views: dict[str, torch.Tensor]) -> torch.Tensor:
    model.eval()
    embedding, _ = model.encode(
        views["phase_curves"], views["phase_masks"], views["compensated_x"],
        views["compensated_masks"], views["m7_shape_relative"], views["m7_mask"],
    )
    return embedding.detach().cpu()


__all__ = ["M8Config", "M8MultiViewNet", "embed_m8_model", "predict_m8_model", "train_m8_model"]
