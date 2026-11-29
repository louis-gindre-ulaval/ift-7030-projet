"""Encodeurs (fenêtre de puissance -> vecteur) et tête de régression commune.

Contrat d'un encodeur, à respecter par le Transformer pour qu'il suive exactement le même protocole :
  * entrée  : (B, L) puissance normalisée (ou (B, L, C) si plusieurs canaux) ;
  * sortie  : (B, out_dim), un vecteur par fenêtre ;
  * attribut `out_dim` ;
  * constructeur appelable par mots-clés depuis `configs/default.yaml` (section models.<nom>) ;
  * enregistré dans ENCODERS via @register_encoder("<nom>").

Le modèle complet est Regressor(encodeur, MLPHead) : la tête est la même pour tous les encodeurs
(phase 1 : FC ; phase 2 : on garde l'encodeur et on remplace la tête par une neuve pour le lactate).
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

ENCODERS: dict[str, Callable[..., nn.Module]] = {}


def register_encoder(name: str):
    def deco(cls):
        ENCODERS[name] = cls
        return cls
    return deco


def _as_3d(x: torch.Tensor) -> torch.Tensor:
    """(B, L) -> (B, L, 1) ; (B, L, C) inchangé."""
    return x.unsqueeze(-1) if x.dim() == 2 else x


@register_encoder("lstm")
class LSTMEncoder(nn.Module):
    """LSTM empilé sur la série à 1 Hz.

    pooling = "last" : état caché final (la cible phase 1 est la FC à la DERNIÈRE seconde de la fenêtre) ;
              bidirectionnel : concaténation des états finaux avant et arrière.
    pooling = "mean" : moyenne des sorties sur les L pas de temps.
    """

    def __init__(self, in_channels: int = 1, hidden: int = 64, num_layers: int = 2, dropout: float = 0.1,
                 bidirectional: bool = False, pooling: str = "last"):
        super().__init__()
        assert pooling in {"last", "mean"}, pooling
        self.pooling = pooling
        self.lstm = nn.LSTM(in_channels, hidden, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        self.out_dim = hidden * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, (h_n, _) = self.lstm(_as_3d(x))
        if self.pooling == "mean":
            return out.mean(1)
        if self.lstm.bidirectional:
            return torch.cat([h_n[-2], h_n[-1]], dim=1)       # dernière couche, avant et arrière
        return h_n[-1]


class MLPHead(nn.Module):
    """Tête de régression à 2 couches : Linear -> GELU -> Dropout -> Linear(1)."""

    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class Regressor(nn.Module):
    """encodeur + tête ; forward : (B, L) -> (B,)."""

    def __init__(self, encoder: nn.Module, head: nn.Module):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def build_model(name: str, models_cfg: dict) -> Regressor:
    """Construit encodeur `name` + tête commune à partir de la section `models` de la config."""
    if name not in ENCODERS:
        raise KeyError(f"Encodeur inconnu : {name}. Disponibles : {sorted(ENCODERS)}")
    encoder = ENCODERS[name](**models_cfg.get(name, {}))
    return Regressor(encoder, MLPHead(encoder.out_dim, **models_cfg.get("head", {})))


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
