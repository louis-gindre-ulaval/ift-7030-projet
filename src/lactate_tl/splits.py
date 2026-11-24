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


def leave_one_group_out(groups: np.ndarray, eligible_test: set | None = None,
                        test_mask: np.ndarray | None = None) -> list[Fold]:
    """Un pli par groupe. Les groupes hors `eligible_test` (trop petits) restent toujours en train.

    `test_mask` (optionnel) : seules les fenêtres où il vaut True peuvent être évaluées (ex. on exclut
    les sorties de calibration de l'athlète de test). L'entraînement n'utilise jamais le groupe de test.
    """
    groups = np.asarray(groups)
    test_mask = np.ones(groups.size, bool) if test_mask is None else np.asarray(test_mask, bool)
    folds = []
    for g in np.unique(groups):
        if eligible_test is not None and g not in eligible_test:
            continue
        test = np.flatnonzero((groups == g) & test_mask)
        train = np.flatnonzero(groups != g)
        if test.size:
            folds.append(Fold(name=str(g), train_idx=train, test_idx=test))
    check_no_leakage(folds, groups)
    return folds


def count_disjoint_windows(groups: np.ndarray, rides: np.ndarray, t_end: np.ndarray,
                           length: int = 300) -> dict[str, int]:
    """Nombre de fenêtres DEUX À DEUX DISJOINTES par groupe (glouton, sortie par sortie).

    Avec un pas de 60 s, une fenêtre de 300 s en chevauche 8 autres : compter les fenêtres chevauchantes
    surestime d'environ 5× la quantité d'information indépendante d'un athlète.
    """
    groups, rides, t_end = np.asarray(groups), np.asarray(rides), np.asarray(t_end)
    out: dict[str, int] = {str(g): 0 for g in np.unique(groups)}
    order = np.lexsort((t_end, rides, groups))
    last_key, last_end = None, None
    for i in order:
        key = (groups[i], rides[i])
        if key != last_key or t_end[i] - last_end >= length:
            out[str(groups[i])] += 1
            last_key, last_end = key, t_end[i]
    return out


def testable_athletes(groups, rides, t_end, length: int = 300, min_test_windows: int = 100,
                      test_mask: np.ndarray | None = None) -> dict[str, int]:
    """Athlètes ayant au moins `min_test_windows` fenêtres disjointes ÉVALUABLES (hors calibration).

    Utilisé à la fois par l'inventaire et par les expériences : un seul critère dans tout le projet.
    """
    groups, rides, t_end = np.asarray(groups), np.asarray(rides), np.asarray(t_end)
    m = np.ones(groups.size, bool) if test_mask is None else np.asarray(test_mask, bool)
    counts = count_disjoint_windows(groups[m], rides[m], t_end[m], length)
    return {g: c for g, c in counts.items() if c >= min_test_windows}


def gc_athlete_folds(groups: np.ndarray, rides: np.ndarray, t_end: np.ndarray, length: int = 300,
                     min_test_windows: int = 100, test_mask: np.ndarray | None = None) -> list[Fold]:
    """Leave-one-athlete-out. Un athlète sert de test s'il a >= min_test_windows fenêtres disjointes
    hors calibration ; ses fenêtres de calibration ne sont jamais évaluées."""
    eligible = set(testable_athletes(groups, rides, t_end, length, min_test_windows, test_mask))
    return leave_one_group_out(groups, eligible, test_mask)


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
