"""Jeu Kaggle « Cycling [La] » (andreazignoli/cycling-la).

Ce que dit la data card Kaggle (vérifié le 23/11/2026) :
  * 3 fichiers = 3 séances indépendantes (sous-titre : « high intensity interval training »),
    8 818 s au total ; la data card ne décrit pas chaque séance individuellement ;
  * puissance et cadence à 1 Hz ; FC, VO2, FR souffle par souffle ;
  * lactate mesuré UNE FOIS PAR MINUTE, puis tout est interpolé à 1 Hz (« spline » selon la data card) ;
  * licence « Data files © Original Authors » : les CSV ne doivent pas être redistribués dans le repo.

Ce que montrent les fichiers (vérifié le 23/11/2026) :
  * le lactate est interpolé LINÉAIREMENT (dérivée seconde nulle entre les nœuds, aux arrondis près),
    avec des nœuds à t = 60, 120, 180 … s (indice 59, 119, … en base 0) ;
  * les 180 premières secondes sont au repos (0 W) ; day1 enchaîne des paliers de 4 min (100 → 260 W),
    un repos, une rampe (100 → ~326 W), un repos puis 100 W ; day1 n'est donc pas un simple test
    incrémental jusqu'à épuisement.

Conséquence : la colonne lactate à 1 Hz est presque entièrement fabriquée par l'interpolation.
On ne garde comme cibles que les instants de prélèvement réels (≈ 1 par minute).
Entraîner sur les valeurs interpolées gonfle artificiellement N et crée une fuite entre fenêtres
voisines (elles partagent la même mesure sous-jacente).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Mots-clés -> nom de colonne canonique. Les en-têtes diffèrent légèrement d'un fichier à l'autre.
_COLUMN_PATTERNS = [
    ("time", r"^time"),
    ("power", r"power"),
    ("vo2", r"vo2"),
    ("cadence", r"cadence"),
    ("lactate", r"lact|^la\b|\[la\]"),
    ("rf", r"^rf|breath|resp"),
    ("hr", r"heart|^hr\b|heart_rate"),
    ("sat", r"sat"),
]


def canonical_columns(columns) -> dict[str, str]:
    """Associe chaque colonne brute à un nom canonique (time, power, lactate, hr, ...)."""
    mapping: dict[str, str] = {}
    for raw in columns:
        low = str(raw).strip().lower()
        for canon, pattern in _COLUMN_PATTERNS:
            if canon in mapping.values():
                continue
            if re.search(pattern, low):
                mapping[raw] = canon
                break
    missing = {"time", "power", "lactate"} - set(mapping.values())
    if missing:
        raise ValueError(f"Colonnes introuvables {missing} parmi {list(columns)}")
    return mapping


def load_session(path: str | Path) -> pd.DataFrame:
    """Lit un CSV de séance, renomme les colonnes et vérifie la grille à 1 Hz."""
    df = pd.read_csv(path)
    df = df.rename(columns=canonical_columns(df.columns))
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    dt = np.diff(df["time"].to_numpy(float))
    if not np.allclose(dt, 1.0):
        warnings.warn(f"{path}: temps non régulier (pas de {dt.min():g} à {dt.max():g} s) — "
                      "rééchantillonnage linéaire à 1 Hz")
        t = df["time"].to_numpy(float)
        grid = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1)
        num = df.select_dtypes("number").columns
        df = pd.DataFrame({c: np.interp(grid, t, df[c].to_numpy(float)) for c in num})
    df["session"] = Path(path).stem.split("_")[0]  # "day1", "day2", "day3"
    return df


def load_all_sessions(kaggle_dir: str | Path) -> dict[str, pd.DataFrame]:
    files = sorted(Path(kaggle_dir).glob("*lactate_challenge*.csv"))
    if not files:
        raise FileNotFoundError(
            f"Aucun CSV dans {kaggle_dir}. Téléchargez andreazignoli/cycling-la "
            "(scripts/00_download_data.py) ou copiez les 3 fichiers day*_lactate_challenge.csv."
        )
    sessions = [load_session(f) for f in files]
    return {df["session"].iat[0]: df for df in sessions}


# --------------------------------------------------------------------------------------
# Retrouver les vrais instants de prélèvement dans une série interpolée
# --------------------------------------------------------------------------------------
@dataclass
class SampleDetection:
    times: np.ndarray            # indices (0-based) des prélèvements retenus
    period: int                  # période supposée (s)
    phase: int                   # décalage estimé (s)
    contrast: float              # erreur médiane des phases / erreur à la phase retenue (≫ 1 = fiable)
    reliable: bool
    notes: list[str] = field(default_factory=list)


def phase_scores(la: np.ndarray, period: int = 60) -> np.ndarray:
    """Erreur quadratique moyenne d'un ajustement cubique par morceaux, pour chaque phase candidate.

    Une interpolation linéaire (cas du jeu Kaggle), PCHIP ou spline cubique est EXACTEMENT un polynôme de degré ≤ 3
    entre deux nœuds consécutifs. Si on découpe la série aux bons instants (phase φ, puis φ + 60, …),
    chaque morceau est parfaitement ajusté par un cubique ; avec une mauvaise phase, chaque morceau
    chevauche un nœud et l'ajustement se dégrade. L'erreur est donc minimale à la bonne phase.
    """
    la = np.asarray(la, dtype=float)
    x = np.arange(period + 1) - period / 2
    V = np.vander(x, 4)
    proj = V @ np.linalg.pinv(V)                     # projection sur les cubiques
    out = np.full(period, np.inf)
    for ph in range(period):
        starts = np.arange(ph, la.size - period, period)
        if starts.size < 2:
            continue
        segs = np.stack([la[a:a + period + 1] for a in starts])
        res = segs - segs @ proj.T
        out[ph] = (res ** 2).mean()
    return out


def detect_sample_times(la: np.ndarray, period: int = 60, min_contrast: float = 2.0) -> SampleDetection:
    """Estime où tombent les vraies mesures de lactate dans une série interpolée à 1 Hz.

    Validé sur des séries simulées (spline cubique, PCHIP, linéaire ; arrondies à 3 ou 5 décimales) :
    la phase est retrouvée à ±1 s près. Si le contraste est faible, on retombe sur φ = 0 et on le signale.
    """
    la = np.asarray(la, dtype=float)
    notes: list[str] = []
    scores = phase_scores(la, period)
    finite = np.isfinite(scores)
    if not finite.any():
        notes.append("série trop courte pour détecter les nœuds")
        ph, contrast = 0, 0.0
    else:
        ph = int(np.nanargmin(np.where(finite, scores, np.nan)))
        contrast = float(np.median(scores[finite]) / max(scores[ph], 1e-18))
    reliable = contrast >= min_contrast
    if not reliable:
        notes.append(f"contraste faible ({contrast:.2f}) : on suppose des prélèvements à t = 0, 60, 120…")
        ph = 0
    times = np.arange(ph, la.size, period)
    return SampleDetection(times=times, period=period, phase=ph, contrast=contrast,
                           reliable=reliable, notes=notes)


# --------------------------------------------------------------------------------------
# Fenêtres d'entrée / cibles
# --------------------------------------------------------------------------------------
@dataclass
class WindowSet:
    X: np.ndarray        # (n, L) puissance en W
    y: np.ndarray        # (n,) cible
    groups: np.ndarray   # (n,) groupe pour la validation croisée (séance ou athlète)
    t_end: np.ndarray    # (n,) indice de la dernière seconde de la fenêtre
    hr: np.ndarray | None = None  # (n, L) FC, utile pour les analyses

    def __len__(self):
        return len(self.y)


def build_lactate_windows(sessions: dict[str, pd.DataFrame], length: int = 300, period: int = 60,
                          label_mode: str = "true_samples", dense_stride: int = 1
                          ) -> tuple[WindowSet, dict[str, SampleDetection]]:
    """Fenêtres de `length` s de puissance se terminant à chaque prélèvement de lactate.

    label_mode="true_samples" : une fenêtre par vraie mesure (à utiliser pour tous les résultats).
    label_mode="dense"        : une fenêtre par seconde avec l'étiquette interpolée
                                 (uniquement pour montrer à quel point ça gonfle les scores).
    """
    Xs, ys, gs, ts, hrs, detections = [], [], [], [], [], {}
    for name, df in sessions.items():
        p = df["power"].to_numpy(float)
        la = df["lactate"].to_numpy(float)
        hr = df["hr"].to_numpy(float) if "hr" in df else None
        det = detect_sample_times(la, period=period)
        detections[name] = det
        ends = det.times if label_mode == "true_samples" else np.arange(0, la.size, dense_stride)
        ends = ends[ends >= length - 1]
        for t in ends:
            sl = slice(t - length + 1, t + 1)
            Xs.append(p[sl]); ys.append(la[t]); gs.append(name); ts.append(t)
            if hr is not None:
                hrs.append(hr[sl])
    ws = WindowSet(X=np.asarray(Xs), y=np.asarray(ys), groups=np.asarray(gs), t_end=np.asarray(ts),
                   hr=np.asarray(hrs) if hrs else None)
    return ws, detections


def summarize_sessions(sessions: dict[str, pd.DataFrame], detections: dict[str, SampleDetection],
                       length: int = 300) -> pd.DataFrame:
    rows = []
    for name, df in sessions.items():
        det = detections[name]
        rows.append({
            "session": name,
            "duree_s": len(df),
            "lactate_min": round(df["lactate"].min(), 2),
            "lactate_max": round(df["lactate"].max(), 2),
            "puissance_max_W": round(df["power"].max(), 0),
            "prelevements_estimes": int(det.times.size),
            "cibles_utilisables_(>=300s_historique)": int((det.times >= length - 1).sum()),
            "phase_s": det.phase,
            "contraste": round(det.contrast, 1),
            "detection_fiable": det.reliable,
        })
    return pd.DataFrame(rows)
