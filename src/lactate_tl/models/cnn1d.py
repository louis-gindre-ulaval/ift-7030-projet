"""Architecture Phase 1 : Encodeur CNN 1D (blocs résiduels dilatés causaux) + Tête MLP pour prédire HR(t).

Flux (Figure 1 du projet) :
    Power window (B, 300) -> CNN1DEncoder (Conv1d causales dilatées) -> (B, 300, D) -> MLPHead -> HR(t) (B,)

Même interface que `LSTMEncoder` et `PatchTSTEncoder` (`d_model`, sortie `(B, T, d_model)`, `save_encoder`)
afin de brancher indifféremment LSTM, PatchTST ou CNN 1D en Phase 1 et en Phase 2.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lstm import MLPHead


class CausalConv1d(nn.Module):
    """Convolution 1D causale (padding uniquement à gauche pour ne pas voir le futur ni pad à droite à t)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ResidualConv1DBlock(nn.Module):
    """Bloc résiduel 1D (style TCN / ResNet-1D) : deux convolutions causales dilatées + BatchNorm + GELU + Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dilation1: int = 1,
        dilation2: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=dilation2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.bn1(self.conv1(x))))
        h = self.drop(self.act(self.bn2(self.conv2(h))))
        return self.act(h + self.skip(x))


class CNN1DEncoder(nn.Module):
    """Encodeur convolutionnel 1D causal et dilaté sur une fenêtre de puissance (300 s à 1 Hz).

    Chaque bloc résiduel contient deux convolutions 1D causales dont la dilatation double à chaque
    couche (1, 2, 4, 8, ...), permettant de capturer à la fois les variations locales (sprints,
    relances) et la dynamique cardio-métabolique à moyen terme.

    Entrée  : x de forme (B, L) ou (B, L, 1), puissance normalisée par athlète.
    Sortie  : h de forme (B, L, d_model), représentation latente à chaque seconde.
    """

    def __init__(
        self,
        input_size: int = 1,
        d_model: int = 64,
        num_layers: int = 2,
        kernel_size: int = 7,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.config = {
            "input_size": input_size,
            "d_model": d_model,
            "num_layers": num_layers,
            "kernel_size": kernel_size,
            "dropout": dropout,
        }
        self.d_model = d_model

        blocks = []
        in_ch = input_size
        for i in range(num_layers):
            blocks.append(
                ResidualConv1DBlock(
                    in_channels=in_ch,
                    out_channels=d_model,
                    kernel_size=kernel_size,
                    dilation1=2 ** (2 * i),
                    dilation2=2 ** (2 * i + 1),
                    dropout=dropout,
                )
            )
            in_ch = d_model
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)  # (B, L) -> (B, 1, L)
        elif x.ndim == 3:
            x = x.transpose(1, 2)  # (B, L, C) -> (B, C, L)
        else:
            raise ValueError(f"Entrée attendue (B, L) ou (B, L, C), reçu {tuple(x.shape)}")

        h = self.blocks(x).transpose(1, 2)  # (B, L, d_model)
        return self.norm(h)


class Phase1CNN1DHRModel(nn.Module):
    """Modèle complet de Phase 1 : CNN1DEncoder + même MLPHead que LSTM/PatchTST -> HR(t) normalisée."""

    def __init__(
        self,
        d_model: int = 64,
        num_layers: int = 2,
        kernel_size: int = 7,
        dropout: float = 0.2,
        head_hidden: int = 64,
        pooling: str = "last_mean",
    ):
        super().__init__()
        self.encoder = CNN1DEncoder(
            input_size=1,
            d_model=d_model,
            num_layers=num_layers,
            kernel_size=kernel_size,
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
        """Sauvegarde les poids de l'encodeur CNN 1D seul (+ config) pour le transfert en Phase 2."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "cnn1d",
            "encoder_config": self.encoder.config,
            "encoder": self.encoder.state_dict(),
        }
        if extra:
            payload["meta"] = extra
        torch.save(payload, path)
