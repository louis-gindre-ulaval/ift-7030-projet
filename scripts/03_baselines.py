"""Semaine 1 — baselines non profondes (moyenne, ridge sur indicateurs).

  python scripts/03_baselines.py [--synthetic]

Trois expériences, toutes sans fuite :
  A. Phase 1 : puissance -> FC sur Golden Cheetah, leave-one-athlete-out.
  B. Transfert « zéro-coup » de la tâche FC : modèle entraîné sur tout GC, testé sur la FC des séances Kaggle.
     -> mesure directe du décalage de domaine, sur la MÊME tâche.
  C. Phase 2 : puissance -> lactate sur Kaggle, leave-one-session-out, vraies cibles seulement.
  D. Démonstration (à ne pas rapporter comme résultat) : étiquettes interpolées + découpage aléatoire.
Sorties : results/<real|synthetic>/baselines_*.csv et baselines_resume.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import load_config  # noqa: E402
from lactate_tl.baselines import cross_validate, make_models, summarize  # noqa: E402
from lactate_tl.data.goldencheetah import HRNormalizer  # noqa: E402
from lactate_tl.features import window_features  # noqa: E402
from lactate_tl.metrics import regression_metrics  # noqa: E402
from lactate_tl.pipeline import get_gc_windows, get_kaggle, results_dir  # noqa: E402
from lactate_tl.splits import Fold, gc_athlete_folds, kaggle_session_folds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = results_dir(cfg, args.synthetic)
    models = make_models(cfg["baselines"]["ridge_alphas"])
    report = []

    # ---------------- A. Phase 1 : FC sur Golden Cheetah ----------------
    gcw = get_gc_windows(cfg, args.synthetic)
    norm = HRNormalizer(cfg["goldencheetah"]["hr_norm"]).fit(gcw.y_bpm, gcw.groups)
    y = norm.transform(gcw.y_bpm, gcw.groups)
    F, names = window_features(gcw.X)
    folds = gc_athlete_folds(gcw.groups, cfg["goldencheetah"]["min_test_windows"])
    per_fold, preds = cross_validate(models, F, y, folds,
                                     to_unit=lambda v, idx: norm.inverse(v, gcw.groups[idx]))
    per_fold.to_csv(out / "baselines_A_fc_gc_par_athlete.csv", index=False)
    report += ["A. Puissance -> FC (bpm), Golden Cheetah, leave-one-athlete-out "
               f"({len(folds)} athlètes testés, {len(gcw)} fenêtres, normalisation FC = {norm.mode})",
               summarize(per_fold).to_string(index=False), ""]

    # ---------------- B. Transfert zéro-coup de la tâche FC vers Kaggle ----------------
    sessions, kag, _ = get_kaggle(cfg, args.synthetic, label_mode="dense")
    if kag.hr is not None:
        step = 10                                               # une fenêtre toutes les 10 s suffit ici
        sel = np.arange(0, len(kag), step)
        hr_end = kag.hr[sel, -1]
        kag_groups = np.full(sel.size, "kaggle_athlete")
        k_norm = HRNormalizer(norm.mode).fit(hr_end, kag_groups)
        Fk, _ = window_features(kag.X[sel])
        rows = []
        for name, factory in models.items():
            m = factory().fit(F, y)
            pred = k_norm.inverse(m.predict(Fk), kag_groups)
            for s in np.unique(kag.groups[sel]):
                mask = kag.groups[sel] == s
                rows.append({"modele": name, "seance": s, **regression_metrics(hr_end[mask], pred[mask])})
        zb = pd.DataFrame(rows)
        zb.to_csv(out / "baselines_B_fc_transfert_kaggle.csv", index=False)
        report += ["B. Transfert zéro-coup de la tâche FC : entraîné sur tout GC, testé sur la FC Kaggle (bpm)",
                   zb.round(3).to_string(index=False), ""]

    # ---------------- C. Phase 2 : lactate sur Kaggle ----------------
    _, kw, _ = get_kaggle(cfg, args.synthetic, label_mode="true_samples")
    Fk, _ = window_features(kw.X)
    pf, pr = cross_validate(models, Fk, kw.y, kaggle_session_folds(kw.groups))
    pf.to_csv(out / "baselines_C_lactate_vraies_mesures.csv", index=False)
    pr.to_csv(out / "baselines_C_lactate_predictions.csv", index=False)
    report += [f"C. Puissance -> lactate (mmol/L), Kaggle, leave-one-session-out, vraies mesures (n = {len(kw)})"
               " — À RAPPORTER",
               pf.round(3).to_string(index=False), summarize(pf).to_string(index=False), ""]

    # ---------------- D. Ce qu'il ne faut PAS faire ----------------
    # Étiquettes interpolées à chaque seconde + découpage aléatoire : des fenêtres décalées d'une seconde
    # se retrouvent en train et en test. Le score s'améliore artificiellement.
    _, kd, _ = get_kaggle(cfg, args.synthetic, label_mode="dense")
    Fd, _ = window_features(kd.X)
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(kd))
    leaky = [Fold(name=f"aleatoire_{i}", train_idx=np.setdiff1d(perm, chunk), test_idx=chunk)
             for i, chunk in enumerate(np.array_split(perm, 5))]
    pfd, _ = cross_validate(models, Fd, kd.y, leaky)
    pfd.to_csv(out / "baselines_D_lactate_fuite_demo.csv", index=False)
    report += [f"D. NE PAS RAPPORTER — démonstration de fuite : étiquettes interpolées (n = {len(kd)}) + "
               "découpage aléatoire en 5 plis",
               summarize(pfd).to_string(index=False), ""]

    (out / "baselines_resume.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
