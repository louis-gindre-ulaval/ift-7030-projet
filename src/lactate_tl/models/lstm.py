"""Architecture Phase 1 : Encodeur LSTM + Tête MLP pour prédire HR(t) à partir de 300 s de puissance.

Flux (Figure 1 du projet) :
    Power window (B, 300) -> LSTMEncoder -> (B, 300, D) -> MLPHead -> HR(t) (B,)

L'encodeur et la tête sont séparés afin de sauvegarder uniquement les poids de `LSTMEncoder`
à la fin de la Phase 1 et de les transférer directement vers la Phase 2 (prédiction du lactate).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
    """Encodeur séquentiel LSTM sur une fenêtre de puissance 1D (300 s à 1 Hz).

    Entrée  : x de forme (B, L) ou (B, L, 1), puissance normalisée par athlète.
    Sortie  : h de forme (B, L, d_model), représentation latente à chaque seconde.
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.config = {
            "input_size": input_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "bidirectional": bidirectional,
        }
        self.d_model = hidden_size * (2 if bidirectional else 1)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)  # (B, L) -> (B, L, 1)
        out, _ = self.lstm(x)    # (B, L, d_model)
        return self.norm(out)


class MLPHead(nn.Module):
    """Tête de régression MLP (Linear -> BatchNorm -> ReLU -> Dropout) -> scalaire HR(t).

    Utilise le dernier état caché `z[:, -1]` (état physiologique à l'instant t) concaténé
    avec la moyenne temporelle `z.mean(dim=1)` (charge cumulée sur les 300 s), ou uniquement
    le dernier état si `pooling="last"`.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        pooling: str = "last_mean",
    ):
        super().__init__()
        if pooling not in {"last", "last_mean"}:
            raise ValueError(f"pooling inconnu : {pooling} (attendu 'last' ou 'last_mean')")
        self.pooling = pooling
        in_dim = d_model * 2 if pooling == "last_mean" else d_model
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.pooling == "last_mean":
            feat = torch.cat([z[:, -1, :], z.mean(dim=1)], dim=1)
        else:
            feat = z[:, -1, :]
        return self.net(feat).squeeze(-1)


class Phase1HRModel(nn.Module):
    """Modèle complet de Phase 1 : LSTMEncoder + MLPHead -> HR(t) normalisée."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
        head_hidden: int = 64,
        pooling: str = "last_mean",
    ):
        super().__init__()
        self.encoder = LSTMEncoder(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        self.head = MLPHead(
            d_model=self.encoder.d_model,
            hidden_dim=head_hidden,
            dropout=dropout,
            pooling=pooling,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.head(z)

    def save_encoder(self, path: str | Path, extra: dict | None = None) -> None:
        """Sauvegarde les poids de l'encodeur seul (+ sa config) pour le transfert en Phase 2."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "lstm",
            "encoder_config": self.encoder.config,
            "encoder": self.encoder.state_dict(),
        }
        if extra:
            payload["meta"] = extra
        torch.save(payload, path)
