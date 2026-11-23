"""Jeu Golden Cheetah (Hugging Face : ajto/GoldenCheetah, sous-ensemble « default »).

Schéma (vérifié le 23/11/2026) : athlete_id, source_file, secs, km, power, hr, cad, alt
— 13,2 M lignes, 10 athlètes, plusieurs sports mélangés. On garde les secondes où puissance ET FC
existent. Inventaire par athlète : docs/inventaire_donnees.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["athlete_id", "source_file", "secs", "power", "hr"]


# --------------------------------------------------------------------------------------
# Lecture
# --------------------------------------------------------------------------------------
def find_parquet_files(gc_dir: str | Path) -> list[Path]:
    """Fichiers parquet du sous-ensemble à 1 Hz (ceux qui ont les colonnes secs et hr)."""
    import pyarrow.parquet as pq

    keep = []
    for f in sorted(Path(gc_dir).rglob("*.parquet")):
        names = set(pq.read_schema(f).names)
        if {"secs", "hr", "power", "athlete_id"} <= names:
            keep.append(f)
    if not keep:
        raise FileNotFoundError(
            f"Aucun parquet Golden Cheetah (avec secs/hr/power) dans {gc_dir}. "
            "Lancez scripts/00_download_data.py."
        )
    return keep


def load_raw(gc_dir: str | Path, athletes: list[str] | None = None) -> pd.DataFrame:
    import pyarrow.parquet as pq

    frames = []
    for f in find_parquet_files(gc_dir):
        t = pq.read_table(f, columns=COLUMNS)
        df = t.to_pandas(strings_to_categorical=True)   # évite ~1,5 Go de chaînes Python sur 13 M lignes
        if athletes is not None:
            df = df[df["athlete_id"].isin(athletes)]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["athlete_id"] = df["athlete_id"].astype("category")
    df["source_file"] = df["source_file"].astype("category")
    return df


# --------------------------------------------------------------------------------------
# Nettoyage d'une sortie
# --------------------------------------------------------------------------------------
def _fill_short_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpole linéairement les trous de NaN de longueur <= max_gap ; laisse les autres en NaN."""
    x = x.astype(float).copy()
    isn = np.isnan(x)
    if not isn.any() or isn.all():
        return x
    idx = np.arange(x.size)
    # bornes des séquences de NaN
    edges = np.diff(np.concatenate([[0], isn.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    good = ~isn
    for s, e in zip(starts, ends):
        if e - s <= max_gap and s > 0 and e < x.size:   # trou intérieur et court
            x[s:e] = np.interp(idx[s:e], idx[good], x[good])
    return x


def clean_ride(ride: pd.DataFrame, min_hr=40, max_hr=220, max_power=2000, max_gap_fill_s=5
               ) -> pd.DataFrame:
    """Remet une sortie sur une grille entière à 1 Hz et invalide les valeurs aberrantes.

    Retourne un DataFrame (sec, power, hr, valid). `valid` = puissance et FC présentes et plausibles.
    """
    sec = np.round(ride["secs"].to_numpy(float)).astype(np.int64)
    g = pd.DataFrame({"sec": sec, "power": ride["power"].to_numpy(float),
                      "hr": ride["hr"].to_numpy(float)}).groupby("sec").mean()
    grid = np.arange(g.index.min(), g.index.max() + 1)
    g = g.reindex(grid)
    p, h = g["power"].to_numpy(dtype=float, copy=True), g["hr"].to_numpy(dtype=float, copy=True)
    p[(p < 0) | (p > max_power)] = np.nan
    h[(h < min_hr) | (h > max_hr)] = np.nan
    p = _fill_short_gaps(p, max_gap_fill_s)
    h = _fill_short_gaps(h, max_gap_fill_s)
    valid = ~np.isnan(p) & ~np.isnan(h)
    return pd.DataFrame({"sec": grid, "power": p, "hr": h, "valid": valid})


def window_ends(valid: np.ndarray, power: np.ndarray, length: int, stride: int,
                max_zero_frac: float) -> np.ndarray:
    """Indices de fin des fenêtres entièrement valides, espacées d'au moins `stride` s."""
    valid = np.asarray(valid, bool)
    n = valid.size
    if n < length:
        return np.empty(0, dtype=np.int64)
    idx = np.arange(n)
    last_invalid = np.maximum.accumulate(np.where(~valid, idx, -1))
    run = idx - last_invalid                       # longueur de la séquence valide finissant en i
    first_end = last_invalid + length              # première fin possible dans ce segment
    cand = (run >= length) & ((idx - first_end) % stride == 0)
    zeros = np.concatenate([[0], np.cumsum(np.nan_to_num(power) == 0)])
    ends = idx[cand]
    zfrac = (zeros[ends + 1] - zeros[ends + 1 - length]) / length
    return ends[zfrac <= max_zero_frac].astype(np.int64)


# --------------------------------------------------------------------------------------
# Construction du jeu de fenêtres
# --------------------------------------------------------------------------------------
@dataclass
class GCWindows:
    X: np.ndarray          # (n, L) puissance (W), float32
    y_bpm: np.ndarray      # (n,) FC cible en bpm
    groups: np.ndarray     # (n,) athlete_id
    ride: np.ndarray       # (n,) source_file
    t_end: np.ndarray      # (n,) seconde de fin dans la sortie

    def __len__(self):
        return len(self.y_bpm)


def build_gc_windows(df: pd.DataFrame, length=300, stride=60, hr_target="last", min_hr=40, max_hr=220,
                     max_power=2000, max_gap_fill_s=5, max_zero_frac=0.5,
                     log_every: int = 0) -> GCWindows:
    Xs, ys, gs, rs, ts = [], [], [], [], []
    rides = df.groupby(["athlete_id", "source_file"], observed=True, sort=False)
    for k, ((ath, src), ride) in enumerate(rides):
        if ride["power"].notna().sum() < length or ride["hr"].notna().sum() < length:
            continue
        c = clean_ride(ride, min_hr, max_hr, max_power, max_gap_fill_s)
        p, h, v = c["power"].to_numpy(), c["hr"].to_numpy(), c["valid"].to_numpy()
        for e in window_ends(v, p, length, stride, max_zero_frac):
            Xs.append(p[e - length + 1:e + 1].astype(np.float32))
            ys.append(h[e] if hr_target == "last" else h[e - 9:e + 1].mean())
            gs.append(ath); rs.append(src); ts.append(e)
        if log_every and k % log_every == 0:
            print(f"  sortie {k}/{rides.ngroups} — {len(ys)} fenêtres")
    return GCWindows(X=np.asarray(Xs, dtype=np.float32).reshape(-1, length),
                     y_bpm=np.asarray(ys, float), groups=np.asarray(gs, dtype=str),
                     ride=np.asarray(rs, dtype=str), t_end=np.asarray(ts))


# --------------------------------------------------------------------------------------
# Normalisation de la FC par athlète
# --------------------------------------------------------------------------------------
class HRNormalizer:
    """Normalise la FC par athlète, et sait revenir en bpm pour rapporter les erreurs.

    hrmax : FC / FCmax_athlète (FCmax ≈ 99,5e centile observé) — l'équivalent d'un %FCmax connu en pratique.
    zscore: (FC − moyenne_athlète) / écart-type_athlète.
    none  : FC brute en bpm.
    Les statistiques d'un athlète de test viennent de ses propres données : c'est de la « calibration »
    (en pratique on connaît la FCmax d'un athlète), pas une fuite de cibles vers l'entraînement.
    """

    def __init__(self, mode: str = "hrmax"):
        assert mode in {"none", "zscore", "hrmax"}
        self.mode = mode
        self.stats: dict[str, tuple[float, float]] = {}

    def fit(self, y_bpm: np.ndarray, groups: np.ndarray) -> "HRNormalizer":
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
        a = np.array([self.stats[g][0] for g in groups]); b = np.array([self.stats[g][1] for g in groups])
        return a, b

    def transform(self, y_bpm, groups):
        a, b = self._ab(groups)
        return (y_bpm - a) / b

    def inverse(self, y_norm, groups):
        a, b = self._ab(groups)
        return y_norm * b + a


def inventory(df: pd.DataFrame, length=300, min_hr=40) -> pd.DataFrame:
    """Compte rapide par athlète (même définition que la requête SQL de docs/inventaire_donnees.md)."""
    ok = (df["power"] > 0) & (df["hr"] > min_hr)
    per_file = df.assign(ok=ok).groupby(["athlete_id", "source_file"], observed=True)["ok"].sum()
    out = per_file.groupby(level=0, observed=True).agg(
        sorties="size", sorties_utiles=lambda s: int((s >= length).sum()),
        secondes_puissance_fc="sum",
        fenetres_300s_disjointes=lambda s: int((s[s >= length] // length).sum()))
    return out.reset_index()
