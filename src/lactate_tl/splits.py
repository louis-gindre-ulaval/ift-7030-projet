"""Découpages train/test SANS fuite.

Règle : une même personne (Golden Cheetah) ou une même séance (Kaggle) n'est jamais à la fois
en entraînement et en test. Les fenêtres chevauchantes d'une même sortie partagent 240 s de signal sur 300 :
les mélanger entre train et test revient à évaluer sur des données vues.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Fold:
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray


def leave_one_group_out(groups: np.ndarray, eligible_test: set | None = None) -> list[Fold]:
    """Un pli par groupe. Les groupes hors `eligible_test` (trop petits) restent toujours en train."""
    groups = np.asarray(groups)
    folds = []
    for g in np.unique(groups):
        if eligible_test is not None and g not in eligible_test:
            continue
        test = np.flatnonzero(groups == g)
        train = np.flatnonzero(groups != g)
        folds.append(Fold(name=str(g), train_idx=train, test_idx=test))
    check_no_leakage(folds, groups)
    return folds


def gc_athlete_folds(groups: np.ndarray, min_test_windows: int = 100) -> list[Fold]:
    """Leave-one-athlete-out ; un athlète doit avoir >= min_test_windows fenêtres pour servir de test."""
    names, counts = np.unique(groups, return_counts=True)
    eligible = {n for n, c in zip(names, counts) if c >= min_test_windows}
    return leave_one_group_out(groups, eligible)


def kaggle_session_folds(groups: np.ndarray) -> list[Fold]:
    """Leave-one-session-out sur day1/day2/day3 (3 plis)."""
    return leave_one_group_out(groups)


def check_no_leakage(folds: list[Fold], groups: np.ndarray) -> None:
    groups = np.asarray(groups)
    for f in folds:
        inter = set(groups[f.train_idx]) & set(groups[f.test_idx])
        if inter:
            raise AssertionError(f"Fuite dans le pli {f.name} : groupes {inter} en train ET en test")
        if np.intersect1d(f.train_idx, f.test_idx).size:
            raise AssertionError(f"Fuite dans le pli {f.name} : indices partagés")
