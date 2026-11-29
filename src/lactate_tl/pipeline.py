"""Chargement + mise en cache des fenêtres, partagé par tous les scripts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import REPO_ROOT
from .data import goldencheetah as gc
from .data import kaggle_lactate as kl
from .normalization import HRNormalizer, PowerNormalizer, calibration_mask
from .splits import Fold, gc_athlete_folds


def data_dirs(cfg: dict, synthetic: bool) -> tuple[Path, Path, str]:
    if synthetic:
        base = REPO_ROOT / "data" / "synthetic"
        return base / "kaggle", base / "goldencheetah", "synthetic"
    return cfg["paths"]["kaggle_dir"], cfg["paths"]["gc_dir"], "real"


def get_kaggle(cfg: dict, synthetic: bool = False, label_mode: str | None = None):
    kdir, _, _ = data_dirs(cfg, synthetic)
    sessions = kl.load_all_sessions(kdir)
    ws, det = kl.build_lactate_windows(sessions, length=cfg["window"]["length_s"],
                                       period=cfg["kaggle"]["sample_period_s"],
                                       label_mode=label_mode or cfg["kaggle"]["label_mode"])
    return sessions, ws, det


def get_gc_windows(cfg: dict, synthetic: bool = False, rebuild: bool = False) -> gc.GCWindows:
    _, gdir, tag = data_dirs(cfg, synthetic)
    w, g = cfg["window"], cfg["goldencheetah"]
    cache = cfg["paths"]["processed_dir"] / f"gc_windows_{tag}_L{w['length_s']}_S{w['gc_stride_s']}_{w['hr_target']}.npz"
    if cache.exists() and not rebuild:
        z = np.load(cache, allow_pickle=False)
        return gc.GCWindows(X=z["X"], y_bpm=z["y_bpm"], groups=z["groups"], ride=z["ride"], t_end=z["t_end"])
    print(f"Construction des fenêtres Golden Cheetah depuis {gdir} …")
    df = gc.load_raw(gdir)
    win = gc.build_gc_windows(df, length=w["length_s"], stride=w["gc_stride_s"], hr_target=w["hr_target"],
                              min_hr=g["min_hr"], max_hr=g["max_hr"], max_power=g["max_power"],
                              max_gap_fill_s=g["max_gap_fill_s"], max_zero_frac=g["max_zero_frac"],
                              log_every=200)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=win.X, y_bpm=win.y_bpm, groups=win.groups, ride=win.ride, t_end=win.t_end)
    print(f"  {len(win)} fenêtres, mises en cache dans {cache}")
    return win


def results_dir(cfg: dict, synthetic: bool) -> Path:
    d = cfg["paths"]["results_dir"] / ("synthetic" if synthetic else "real")
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------------------
# Normalisation par athlète (calibration jamais évaluée)
# --------------------------------------------------------------------------------------
@dataclass
class NormalizedGC:
    X: np.ndarray            # puissance normalisée (n, L)
    y: np.ndarray            # FC normalisée (n,)
    calib: np.ndarray        # (n,) True = fenêtre d'une sortie de calibration (jamais en test)
    hr: HRNormalizer
    power: PowerNormalizer


def normalize_gc(cfg: dict, win: gc.GCWindows, hr_norm: str | None = None,
                 power_norm: str | None = None) -> NormalizedGC:
    """Calcule les statistiques de chaque athlète sur ses sorties de calibration, puis normalise tout."""
    n = cfg["normalization"]
    calib = calibration_mask(win.groups, win.ride, n["calib_frac"])
    hrn = HRNormalizer(hr_norm or n["hr_norm"]).fit(win.y_bpm[calib], win.groups[calib])
    pn = PowerNormalizer(power_norm or n["power_norm"], n["power_ref_q"]).fit(win.X[calib], win.groups[calib])
    return NormalizedGC(X=pn.transform(win.X, win.groups), y=hrn.transform(win.y_bpm, win.groups),
                        calib=calib, hr=hrn, power=pn)


def phase1_folds(cfg: dict, win: gc.GCWindows, nz: NormalizedGC) -> list[Fold]:
    """Plis leave-one-athlete-out de la phase 1, communs aux baselines et aux réseaux.

    Ne dépendent pas de la normalisation choisie (seulement du masque de calibration).
    """
    folds = gc_athlete_folds(win.groups, win.ride, win.t_end, cfg["window"]["length_s"],
                             cfg["goldencheetah"]["min_test_windows"], test_mask=~nz.calib)
    if not folds:
        raise SystemExit("Aucun athlète testable : baissez goldencheetah.min_test_windows dans la config.")
    return folds


def kaggle_calibration(cfg: dict, X: np.ndarray, hr_end: np.ndarray, sessions: np.ndarray, test_session: str,
                       hr_norm: str | None = None, power_norm: str | None = None
                       ) -> tuple[HRNormalizer, PowerNormalizer]:
    """Normaliseurs du sujet Kaggle pour évaluer `test_session`, ajustés sur les AUTRES séances.

    Même filtre de repos que Golden Cheetah (max_zero_frac) pour que la puissance de référence soit
    définie de la même façon dans les deux jeux.
    """
    n = cfg["normalization"]
    zf = cfg["goldencheetah"]["max_zero_frac"]
    cal = (np.asarray(sessions) != test_session) & ((np.asarray(X) == 0).mean(1) <= zf)
    g = np.full(int(cal.sum()), KAGGLE_SUBJECT)
    hrn = HRNormalizer(hr_norm or n["hr_norm"]).fit(hr_end[cal], g)
    pn = PowerNormalizer(power_norm or n["power_norm"], n["power_ref_q"]).fit(X[cal], g)
    return hrn, pn


KAGGLE_SUBJECT = "kaggle_sujet"
