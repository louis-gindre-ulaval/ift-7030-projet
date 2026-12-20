"""Architecture Phase 1 : Encodeur Transformer (style PatchTST) + Tête MLP partagée pour prédire HR(t).

Flux (Figure 1 du projet) :
    Power window (B, 300) -> PatchTSTEncoder (patchs + attention globale) -> (B, T, D) -> MLPHead -> HR(t) (B,)

Même interface que `LSTMEncoder` (`d_model`, sortie `(B, T, d_model)`, `save_encoder`) afin de
brancher indifféremment l'encodeur LSTM ou PatchTST dans la Phase 1 et la Phase 2.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .lstm import MLPHead


class PatchTSTEncoder(nn.Module):
    """Encodeur Transformer inspiré de PatchTST pour séries temporelles 1D (300 s à 1 Hz).

    1. Découpe la fenêtre en patchs temporels (ex. 15 s, pas 10 s -> 29 tokens) via une Conv1d.
    2. Ajoute des encodages positionnels appris.
    3. Applique `num_layers` couches TransformerEncoder (attention globale, pré-LayerNorm, GELU).

    Entrée  : x de forme (B, L) ou (B, L, 1), puissance normalisée par athlète.
    Sortie  : h de forme (B, T, d_model).
    """

    def __init__(
        self,
        seq_len: int = 300,
        patch_len: int = 15,
        stride: int = 10,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.config = {
            "seq_len": seq_len,
            "patch_len": patch_len,
            "stride": stride,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
        }
        self.d_model = d_model
        n_tokens = (seq_len - patch_len) // stride + 1
        self.patch_embed = nn.Conv1d(1, d_model, kernel_size=patch_len, stride=stride)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.in_drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(-1)                              # (B, L, 1) -> (B, L)
        h = self.patch_embed(x.unsqueeze(1)).transpose(1, 2)  # (B, T, d_model)
        h = self.in_drop(h + self.pos_embed[:, : h.shape[1], :])
        return self.norm(self.encoder(h))


class Phase1TransformerHRModel(nn.Module):
    """Modèle complet de Phase 1 : PatchTSTEncoder + même MLPHead que le LSTM -> HR(t) normalisée."""

    def __init__(
        self,
        seq_len: int = 300,
        patch_len: int = 15,
        stride: int = 10,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        head_hidden: int = 64,
        pooling: str = "last_mean",
    ):
        super().__init__()
        self.encoder = PatchTSTEncoder(
            seq_len=seq_len,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.head = MLPHead(
            d_model=self.encoder.d_model,
            hidden_dim=head_hidden,
            dropout=dropout,
            pooling=pooling,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))

    def save_encoder(self, path: str | Path, extra: dict | None = None) -> None:
        """Sauvegarde les poids de l'encodeur PatchTST seul (+ config) pour le transfert en Phase 2."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "patchtst",
            "encoder_config": self.encoder.config,
            "encoder": self.encoder.state_dict(),
        }
        if extra:
            payload["meta"] = extra
        torch.save(payload, path)
