"""Semaine 1 — baselines non profondes (moyenne, ridge sur indicateurs).

  python scripts/03_baselines.py [--synthetic]

Expériences, toutes sans fuite :
  A.  Phase 1 : puissance -> FC sur Golden Cheetah, leave-one-athlete-out, avec la normalisation de la config.
  A'. Ablation de la normalisation (FC : none / hrmax / zscore × puissance : none / ref), mêmes plis.
  B.  Transfert « zéro-coup » de la tâche FC : modèle entraîné sur tout GC, testé sur la FC des séances
      Kaggle (calibration du sujet sur les deux AUTRES séances) -> décalage de domaine sur la MÊME tâche.
  C.  Phase 2 : puissance -> lactate sur Kaggle, leave-one-session-out, vraies cibles seulement.
  D.  Démonstration de fuite (à ne pas rapporter comme résultat), en séparant les deux effets :
      D1 = étiquettes interpolées + découpage par séance ; D2 = étiquettes interpolées + découpage aléatoire.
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
from lactate_tl.features import window_features  # noqa: E402
from lactate_tl.metrics import regression_metrics  # noqa: E402
from lactate_tl.pipeline import (KAGGLE_SUBJECT, get_gc_windows, get_kaggle, kaggle_calibration,  # noqa: E402
                                 normalize_gc, results_dir)
from lactate_tl.splits import Fold, gc_athlete_folds, kaggle_session_folds  # noqa: E402


def phase1_cv(cfg, gcw, models, hr_norm=None, power_norm=None):
    """Leave-one-athlete-out sur GC ; erreurs rapportées en bpm. Les plis ne dépendent pas de la normalisation."""
    nz = normalize_gc(cfg, gcw, hr_norm, power_norm)
    F, _ = window_features(nz.X)
    folds = gc_athlete_folds(gcw.groups, gcw.ride, gcw.t_end, cfg["window"]["length_s"],
                             cfg["goldencheetah"]["min_test_windows"], test_mask=~nz.calib)
    if not folds:
        raise SystemExit("Aucun athlète testable : baissez goldencheetah.min_test_windows dans la config.")
    per_fold, _ = cross_validate(models, F, nz.y, folds,
                                 to_unit=lambda v, idx: nz.hr.inverse(v, gcw.groups[idx]))
    return nz, F, folds, per_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = results_dir(cfg, args.synthetic)
    models = make_models(cfg["baselines"]["ridge_alphas"])
    ncfg = cfg["normalization"]
    report = []

    # ---------------- A. Phase 1 : FC sur Golden Cheetah ----------------
    gcw = get_gc_windows(cfg, args.synthetic)
    nz, F, folds, per_fold = phase1_cv(cfg, gcw, models)
    per_fold.to_csv(out / "baselines_A_fc_gc_par_athlete.csv", index=False)
    n_test = sum(len(f.test_idx) for f in folds)
    report += ["A. Puissance -> FC (bpm), Golden Cheetah, leave-one-athlete-out "
               f"({len(folds)} athlètes testés, {len(gcw)} fenêtres dont {n_test} évaluées ; "
               f"normalisation FC = {ncfg['hr_norm']}, puissance = {ncfg['power_norm']} ; "
               f"statistiques sur les {ncfg['calib_frac']:.0%} premières sorties de chaque athlète, jamais évaluées)",
               summarize(per_fold).to_string(index=False), "",
               per_fold[per_fold.modele == "ridge_indicateurs"].round(3).to_string(index=False), ""]

    # ---------------- A'. Ablation de la normalisation ----------------
    rows = []
    for hn in ("none", "hrmax", "zscore"):
        for pn in ("none", "ref"):
            _, _, _, pf = phase1_cv(cfg, gcw, models, hn, pn)
            s = pf.groupby("modele")["MAE"].agg(["mean", "std"])
            rows.append({"norm_FC": hn, "norm_puissance": pn,
                         "MAE_moyenne": s.loc["moyenne", "mean"],
                         "MAE_ridge": s.loc["ridge_indicateurs", "mean"],
                         "MAE_ridge_std": s.loc["ridge_indicateurs", "std"],
                         "r_ridge": pf[pf.modele == "ridge_indicateurs"]["Pearson_r"].mean()})
    abl = pd.DataFrame(rows).round(3)
    abl.to_csv(out / "baselines_A_ablation_normalisation.csv", index=False)
    report += ["A'. Ablation de la normalisation (MAE en bpm, moyenne entre athlètes testés, mêmes plis)",
               abl.to_string(index=False), ""]

    # ---------------- B. Transfert zéro-coup de la tâche FC vers Kaggle ----------------
    sessions, kag, _ = get_kaggle(cfg, args.synthetic, label_mode="dense")
    if kag.hr is not None:
        step = 10                                               # une fenêtre toutes les 10 s suffit ici
        sel = np.arange(0, len(kag), step)
        Xk, hr_end, sess = kag.X[sel], kag.hr[sel, -1], kag.groups[sel]
        fitted = {name: factory().fit(F, nz.y) for name, factory in models.items()}
        rows = []
        for s in np.unique(sess):
            hrn, pwn = kaggle_calibration(cfg, Xk, hr_end, sess, s)
            m = sess == s
            g = np.full(int(m.sum()), KAGGLE_SUBJECT)
            Fk, _ = window_features(pwn.transform(Xk[m], g))
            for name, model in fitted.items():
                pred = hrn.inverse(model.predict(Fk), g)
                rows.append({"modele": name, "seance": s, **regression_metrics(hr_end[m], pred)})
        zb = pd.DataFrame(rows)
        zb.to_csv(out / "baselines_B_fc_transfert_kaggle.csv", index=False)
        report += ["B. Transfert zéro-coup de la tâche FC : entraîné sur tout GC, testé sur la FC Kaggle (bpm) ; "
                   "calibration du sujet sur les deux autres séances",
                   zb.round(3).to_string(index=False), ""]

    # ---------------- C. Phase 2 : lactate sur Kaggle ----------------
    # Un seul sujet : diviser la puissance par une référence commune à train et test ne change rien
    # pour une ridge standardisée. On garde donc les watts ici ; la normalisation comptera pour le transfert.
    _, kw, _ = get_kaggle(cfg, args.synthetic, label_mode="true_samples")
    Fk, _ = window_features(kw.X)
    pf, pr = cross_validate(models, Fk, kw.y, kaggle_session_folds(kw.groups))
    pf.to_csv(out / "baselines_C_lactate_vraies_mesures.csv", index=False)
    pr.to_csv(out / "baselines_C_lactate_predictions.csv", index=False)
    report += [f"C. Puissance -> lactate (mmol/L), Kaggle, leave-one-session-out, vraies mesures (n = {len(kw)})"
               " — À RAPPORTER",
               pf.round(3).to_string(index=False), summarize(pf).to_string(index=False), ""]

    # ---------------- D. Ce qu'il ne faut PAS faire ----------------
    # D1 isole l'effet des étiquettes interpolées (même découpage par séance que C) ;
    # D2 y ajoute un découpage aléatoire : des fenêtres décalées d'une seconde se retrouvent en train et en test.
    _, kd, _ = get_kaggle(cfg, args.synthetic, label_mode="dense")
    Fd, _ = window_features(kd.X)
    pf1, _ = cross_validate(models, Fd, kd.y, kaggle_session_folds(kd.groups))
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(kd))
    leaky = [Fold(name=f"aleatoire_{i}", train_idx=np.setdiff1d(perm, chunk), test_idx=chunk)
             for i, chunk in enumerate(np.array_split(perm, 5))]
    pf2, _ = cross_validate(models, Fd, kd.y, leaky)
    pd.concat([pf1.assign(variante="D1_seance"), pf2.assign(variante="D2_aleatoire")]).to_csv(
        out / "baselines_D_lactate_fuite_demo.csv", index=False)
    report += [f"D. NE PAS RAPPORTER — démonstration de fuite, étiquettes interpolées (n = {len(kd)})",
               "D1 : découpage par séance (seul effet : étiquettes interpolées, évaluées sur toutes les secondes)",
               summarize(pf1).to_string(index=False),
               "D2 : découpage aléatoire en 5 plis (fenêtres quasi identiques en train et en test)",
               summarize(pf2).to_string(index=False), ""]

    (out / "baselines_resume.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
