"""Semaine 1 — les deux jeux de données sont-ils compatibles ? (demande du correcteur)

  python scripts/02_compatibility.py [--synthetic]

Sorties : results/<real|synthetic>/compatibilite.csv, compatibilite.png, compatibilite.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import load_config  # noqa: E402
from lactate_tl.compat import cosine_table, domain_classifier_auc, plot_compatibility  # noqa: E402
from lactate_tl.pipeline import get_gc_windows, get_kaggle, results_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    out = results_dir(cfg, args.synthetic)

    _, kag, _ = get_kaggle(cfg, args.synthetic)
    gcw = get_gc_windows(cfg, args.synthetic)
    n = min(cfg["compat"]["n_gc_windows"], len(gcw))
    sel = rng.choice(len(gcw), n, replace=False)
    X_gc = gcw.X[sel]
    rides_gc = np.char.add(np.char.add(gcw.groups[sel].astype(str), "/"), gcw.ride[sel].astype(str))
    X_kg = kag.X

    rows = cosine_table(X_gc, X_kg, rng, gc_rides=rides_gc)
    auc = domain_classifier_auc(X_gc, X_kg, seed=cfg["seed"])
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "compatibilite.csv", index=False)
    plot_compatibility(X_gc, X_kg, rows, auc, out / "compatibilite.png")

    def stats(X):
        return f"moyenne {X.mean():.0f} W, médiane {np.median(X):.0f} W, P90 {np.percentile(X, 90):.0f} W, " \
               f"{100 * (X == 0).mean():.0f} % de zéros"

    zf = cfg["goldencheetah"]["max_zero_frac"]
    rest_kg = int(((X_kg == 0).mean(1) > zf).sum())
    txt = [tab.to_string(index=False), "",
           f"AUC du classifieur de domaine (GC vs Kaggle, sur indicateurs) : {auc:.3f}",
           f"Puissance GC     : {stats(X_gc)}",
           f"Puissance Kaggle : {stats(X_kg)}",
           f"Fenêtres Kaggle à plus de {zf:.0%} de zéros (repos) : {rest_kg}/{len(X_kg)} — "
           "ce type de fenêtre est EXCLU du préentraînement GC par le filtre max_zero_frac.",
           "",
           "Lecture : si Kaggle→GC (plus proche voisin) ≈ GC→GC (voisin pris dans une AUTRE sortie), chaque fenêtre Kaggle a un équivalent "
           "dans les données de préentraînement ; si l'AUC est proche de 1, un modèle distingue "
           "facilement les deux domaines."]
    (out / "compatibilite.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
