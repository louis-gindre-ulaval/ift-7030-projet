"""Phase 2 : Transfer Learning avec injection du contexte cardiaque (FC réelle + Zones Z1–Z5).

Flux :
    power_window (B, 300) ──▶ Encoder pré-entraîné (gelé ou fine-tuné) ──▶ latent_vector (B, D)
                                                                                 │
    current_hr   (B, 1)   ───────────────────────────────────────────────────────┤──▶ torch.cat ──▶ lactate_head (MLP) ──▶ Lactate (B,)
    hr_zones     (B, 5)   ───────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn1d import CNN1DEncoder
from .lstm import LSTMEncoder
from .transformer import PatchTSTEncoder

# Bornes standard des 5 zones cardiaques en fraction de FC max :
# Z1 : < 60 % | Z2 : 60–70 % | Z3 : 70–80 % | Z4 : 80–90 % | Z5 : >= 90 %
DEFAULT_ZONE_EDGES = (0.60, 0.70, 0.80, 0.90)


class HRZoneFeatureExtractor(nn.Module):
    """Calcule la FC normalisée (% FC max) et le vecteur One-Hot des zones cardiaques Z1–Z5.

    Exemples de zones (bornes par défaut) :
      - Z1 : < 60 % FC max (récupération)
      - Z2 : 60–70 % FC max (endurance fondamentale)
      - Z3 : 70–80 % FC max (tempo)
      - Z4 : 80–90 % FC max (seuil anaérobie)
      - Z5 : >= 90 % FC max (VO2max / maximal)
    """

    def __init__(self, zone_edges: tuple[float, ...] = DEFAULT_ZONE_EDGES):
        super().__init__()
        self.num_zones = len(zone_edges) + 1
        self.register_buffer("edges", torch.tensor(zone_edges, dtype=torch.float32))

    def forward(
        self,
        hr_bpm: torch.Tensor,
        hr_max: float | torch.Tensor = 190.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transforme une FC brute (bpm) en contexte physiologique prêt pour le MLP.

        Paramètres
        ----------
        hr_bpm : Tensor de forme (B,) ou (B, 1) — fréquence cardiaque réelle en bpm.
        hr_max : float ou Tensor de forme (B,) ou (B, 1) — FC maximale du cycliste en bpm.

        Retourne
        --------
        hr_pct   : Tensor (B, 1) — FC normalisée (hr_bpm / hr_max), bornée à [0, 1.2].
        hr_zones : Tensor (B, 5) — encodage One-Hot de la zone cardiaque (Z1..Z5).
        """
        hr = torch.as_tensor(hr_bpm, dtype=torch.float32)
        if hr.ndim == 1:
            hr = hr.unsqueeze(-1)  # (B,) -> (B, 1)
        elif hr.ndim != 2 or hr.shape[1] != 1:
            raise ValueError(f"hr_bpm doit être de forme (B,) ou (B, 1), reçu {tuple(hr.shape)}")

        hmax = torch.as_tensor(hr_max, dtype=torch.float32, device=hr.device)
        if hmax.ndim == 1:
            hmax = hmax.unsqueeze(-1)
        hmax = hmax.clamp_min(1.0)

        hr_pct = (hr / hmax).clamp(0.0, 1.2)                           # (B, 1)
        edges = self.edges.to(hr.device)
        zone_idx = torch.bucketize(hr_pct.squeeze(-1), edges)          # (B,) dans {0, 1, 2, 3, 4}
        hr_zones = F.one_hot(zone_idx, num_classes=self.num_zones).to(torch.float32)  # (B, 5)
        return hr_pct, hr_zones


def compute_hr_context(
    hr_bpm: torch.Tensor,
    hr_max: float | torch.Tensor = 190.0,
    zone_edges: tuple[float, ...] = DEFAULT_ZONE_EDGES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raccourci fonctionnel vers `HRZoneFeatureExtractor`."""
    return HRZoneFeatureExtractor(zone_edges)(hr_bpm, hr_max)


class LactateTransferModel(nn.Module):
    """Modèle de Phase 2 : Encodeur pré-entraîné + injection de contexte cardiaque + MLP Lactate.

    Supporte aussi bien :
      - un encodeur qui renvoie une séquence `(B, T, latent_dim)` (ex. `LSTMEncoder` de Phase 1) ;
      - un encodeur qui renvoie directement un vecteur `(B, latent_dim)`.
    """

    def __init__(
        self,
        encoder: nn.Module,
        latent_dim: int,
        freeze_encoder: bool = True,
        pooling: str = "last_mean",
        head_hidden: int = 64,
        dropout: float = 0.25,
        use_hr_context: bool = True,
        num_hr_zones: int = 5,
        extra_context_dim: int = 0,
    ):
        super().__init__()
        if pooling not in {"last", "last_mean", "none"}:
            raise ValueError(f"pooling inconnu : {pooling} (attendu 'last', 'last_mean' ou 'none')")

        self.encoder = encoder
        self.latent_dim = latent_dim
        self.freeze_encoder = freeze_encoder
        self.pooling = pooling
        self.use_hr_context = use_hr_context
        self.num_hr_zones = num_hr_zones
        self.extra_context_dim = extra_context_dim

        # Gel de l'encodeur pré-entraîné si demandé
        for p in self.encoder.parameters():
            p.requires_grad = not freeze_encoder

        pooled_dim = latent_dim * 2 if pooling == "last_mean" else latent_dim
        hr_dim = (1 + num_hr_zones) if use_hr_context else 0
        in_dim = pooled_dim + hr_dim + extra_context_dim

        self.lactate_head = nn.Sequential(
            nn.Linear(in_dim, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.BatchNorm1d(head_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden // 2, 1),
        )
        # Connexion résiduelle linéaire (Wide & Deep) : permet d'extrapoler linéairement
        # quand une séance de test (ex. sprints 778 W) dépasse la plage vue en entraînement.
        self.linear_skip = nn.Linear(in_dim, 1)

    def train(self, mode: bool = True):
        """Garde l'encodeur gelé en mode eval() (évite dropout et dérive de normalisation)."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def _pool_latent(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            if self.pooling == "last_mean":
                return torch.cat([z, z], dim=1)
            return z
        if z.ndim == 3:
            if self.pooling == "last_mean":
                return torch.cat([z[:, -1, :], z.mean(dim=1)], dim=1)
            return z[:, -1, :]
        raise ValueError(f"Sortie encodeur inattendue de forme {tuple(z.shape)}")

    def forward(
        self,
        power_window: torch.Tensor,
        current_hr: torch.Tensor | None = None,
        hr_zones: torch.Tensor | None = None,
        extra_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Prédit le taux de lactate (B,) à partir de la fenêtre de puissance et du contexte physiologique.

        Paramètres
        ----------
        power_window  : Tensor (B, 300) ou (B, 300, 1) — puissance mécanique normalisée.
        current_hr    : Tensor (B,) ou (B, 1) — FC normalisée (% FC max), requise si use_hr_context=True.
        hr_zones      : Tensor (B, 5) — vecteur One-Hot des zones Z1–Z5, requis si use_hr_context=True.
        extra_context : Tensor (B, extra_context_dim) — ex. charge cumulée / fatigue longue de la séance.
        """
        # a) Passage dans l'encodeur pré-entraîné
        with torch.set_grad_enabled(not self.freeze_encoder and self.training):
            z = self.encoder(power_window)
        latent_vector = self._pool_latent(z)  # (B, pooled_dim)

        # b) Concaténation avec la FC réelle normalisée, les zones Z1–Z5 et le contexte long
        parts = [latent_vector]
        batch_size = latent_vector.shape[0]
        if self.use_hr_context:
            if current_hr is None or hr_zones is None:
                raise ValueError("current_hr et hr_zones sont requis quand use_hr_context=True.")
            if current_hr.ndim == 1:
                current_hr = current_hr.unsqueeze(-1)
            if current_hr.shape != (batch_size, 1):
                raise ValueError(f"current_hr attendu ({batch_size}, 1), reçu {tuple(current_hr.shape)}")
            if hr_zones.shape != (batch_size, self.num_hr_zones):
                raise ValueError(
                    f"hr_zones attendu ({batch_size}, {self.num_hr_zones}), reçu {tuple(hr_zones.shape)}"
                )
            parts.extend([current_hr.to(latent_vector.dtype), hr_zones.to(latent_vector.dtype)])
        if self.extra_context_dim > 0:
            if extra_context is None:
                raise ValueError("extra_context requis quand extra_context_dim > 0.")
            if extra_context.shape != (batch_size, self.extra_context_dim):
                raise ValueError(
                    f"extra_context attendu ({batch_size}, {self.extra_context_dim}), reçu {tuple(extra_context.shape)}"
                )
            parts.append(extra_context.to(latent_vector.dtype))
        features = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

        # c) Prédiction du lactate via la tête MLP + connexion résiduelle linéaire
        return (self.lactate_head(features) + self.linear_skip(features)).squeeze(-1)


def load_phase1_encoder(ckpt_path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, int, str]:
    """Charge un encodeur pré-entraîné de Phase 1 (LSTM, PatchTST ou CNN 1D) depuis son checkpoint."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = payload.get("arch", "lstm")
    if arch == "lstm":
        enc = LSTMEncoder(**payload["encoder_config"])
    elif arch == "patchtst":
        enc = PatchTSTEncoder(**payload["encoder_config"])
    elif arch == "cnn1d":
        enc = CNN1DEncoder(**payload["encoder_config"])
    else:
        raise ValueError(f"Architecture inconnue dans le checkpoint : {arch}")
    enc.load_state_dict(payload["encoder"])
    return enc.to(device), enc.d_model, arch


def load_phase1_lstm_encoder(ckpt_path: str | Path, device: str | torch.device = "cpu") -> tuple[LSTMEncoder, int]:
    """Alias conservé pour compatibilité : charge un `LSTMEncoder` de Phase 1."""
    enc, d_model, _ = load_phase1_encoder(ckpt_path, device=device)
    return enc, d_model
