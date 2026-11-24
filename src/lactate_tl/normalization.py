"""Normalisation par athlète de la FC (cible) et de la puissance (entrée), à partir de données de CALIBRATION.

Pourquoi normaliser les deux :
  * FC : la FC de repos et la FC max varient d'une personne à l'autre ; la puissance ne les révèle pas.
  * Puissance : 200 W ne représentent pas le même effort pour un cycliste qui tient 180 W ou 320 W.
    Sans normalisation de la puissance, la ridge ne bat pas la prédiction de la moyenne en phase 1
    (leave-one-athlete-out, Golden Cheetah) ; avec, l'erreur baisse nettement (voir results/real/).

Règle anti-fuite : les statistiques d'un athlète sont calculées UNIQUEMENT sur ses sorties de calibration
(Golden Cheetah : les premières sorties chronologiques, cf. `calibration_mask`) ou sur ses AUTRES séances
(Kaggle). Ces données de calibration ne sont jamais évaluées. En pratique, cela correspond à connaître
la FC de repos / FC max et une puissance de référence (≈ FTP) d'un athlète avant de l'utiliser.
"""

from __future__ import annotations

import numpy as np

HR_MODES = {"none", "zscore", "hrmax"}
POWER_MODES = {"none", "ref"}


class HRNormalizer:
    """Normalise la FC par athlète et sait revenir en bpm pour rapporter les erreurs.

    hrmax : FC / FCmax_athlète (FCmax ≈ 99,5e centile des FC de calibration).
    zscore: (FC − moyenne_athlète) / écart-type_athlète.
    none  : FC brute en bpm.
    """

    def __init__(self, mode: str = "zscore"):
        assert mode in HR_MODES, mode
        self.mode = mode
        self.stats: dict[str, tuple[float, float]] = {}

    def fit(self, y_bpm: np.ndarray, groups: np.ndarray) -> "HRNormalizer":
        """`y_bpm`, `groups` : données de CALIBRATION uniquement."""
        y_bpm, groups = np.asarray(y_bpm, float), np.asarray(groups)
        for g in np.unique(groups):
            v = y_bpm[groups == g]
            if self.mode == "zscore":
                self.stats[g] = (float(v.mean()), float(v.std() + 1e-6))
            elif self.mode == "hrmax":
                self.stats[g] = (0.0, float(np.percentile(v, 99.5)))
            else:
                self.stats[g] = (0.0, 1.0)
        return self

    def _ab(self, groups):
        a = np.array([self.stats[g][0] for g in groups])
        b = np.array([self.stats[g][1] for g in groups])
        return a, b

    def transform(self, y_bpm, groups):
        a, b = self._ab(groups)
        return (np.asarray(y_bpm, float) - a) / b

    def inverse(self, y_norm, groups):
        a, b = self._ab(groups)
        return np.asarray(y_norm, float) * b + a


class PowerNormalizer:
    """Divise la puissance par une puissance de référence propre à l'athlète.

    ref : q-ième centile (90 par défaut) de la puissance moyenne des fenêtres de 300 s de calibration,
          soit grossièrement la puissance qu'il tient sur un effort soutenu (proche d'une FTP).
    none: puissance brute en W.
    """

    def __init__(self, mode: str = "ref", q: float = 90.0):
        assert mode in POWER_MODES, mode
        self.mode, self.q = mode, q
        self.ref: dict[str, float] = {}

    def fit(self, X: np.ndarray, groups: np.ndarray) -> "PowerNormalizer":
        """`X` (n, L) fenêtres de puissance de CALIBRATION, `groups` (n,)."""
        X, groups = np.asarray(X, float), np.asarray(groups)
        for g in np.unique(groups):
            if self.mode == "ref":
                r = float(np.percentile(X[groups == g].mean(1), self.q))
                self.ref[g] = r if r > 0 else 1.0
            else:
                self.ref[g] = 1.0
        return self

    def transform(self, X: np.ndarray, groups: np.ndarray) -> np.ndarray:
        r = np.array([self.ref[g] for g in groups], dtype=float)
        return np.asarray(X, float) / r[:, None]


def calibration_mask(groups: np.ndarray, rides: np.ndarray, frac: float = 0.2) -> np.ndarray:
    """True pour les fenêtres des sorties de calibration : les ceil(frac × n_sorties) PREMIÈRES sorties
    chronologiques de chaque athlète (au moins une). Les noms de sorties Golden Cheetah sont des
    horodatages (AAAA_MM_JJ_hh_mm_ss.csv), donc l'ordre alphabétique est l'ordre chronologique.
    """
    groups, rides = np.asarray(groups), np.asarray(rides)
    mask = np.zeros(groups.size, bool)
    for g in np.unique(groups):
        in_g = groups == g
        uniq = np.unique(rides[in_g])                          # trié = chronologique
        k = max(1, int(np.ceil(frac * uniq.size)))
        mask |= in_g & np.isin(rides, uniq[:k])
    return mask
