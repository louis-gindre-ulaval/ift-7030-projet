"""Chargement + mise en cache des fenêtres, partagé par tous les scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import REPO_ROOT
from .data import goldencheetah as gc
from .data import kaggle_lactate as kl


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
