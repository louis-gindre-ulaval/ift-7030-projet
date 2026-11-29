"""Semaine 2 — phase 1 : puissance -> FC sur Golden Cheetah avec un réseau (LSTM, puis Transformer).

  python scripts/04_train_phase1.py --model lstm [--synthetic] [--seeds 0 1 2] [--epochs N] [--folds 0 3]

Même protocole que l'expérience A des baselines (scripts/03_baselines.py) :
  * mêmes fenêtres, même normalisation par athlète (statistiques sur les sorties de calibration),
  * mêmes plis leave-one-athlete-out (`pipeline.phase1_folds`), sorties de calibration jamais évaluées,
  * erreurs rapportées en bpm.
Spécifique aux réseaux : 15 % des sorties de chaque athlète d'ENTRAÎNEMENT servent à l'arrêt précoce.

Sorties (results/<real|synthetic>/) :
  phase1_<model>_par_athlete.csv     une ligne par (athlète testé, graine) ; colonnes des baselines + ressources
  phase1_<model>_predictions.csv.gz  prédictions en bpm (idx = indice de la fenêtre dans le cache GC)
  phase1_<model>_historique.csv      pertes par époque
  phase1_<model>_resume.txt          résumé, comparaison athlète par athlète avec la ridge
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import load_config  # noqa: E402
from lactate_tl.baselines import summarize  # noqa: E402
from lactate_tl.models import ENCODERS, build_model, n_parameters  # noqa: E402
from lactate_tl.pipeline import get_gc_windows, normalize_gc, phase1_folds, results_dir  # noqa: E402
from lactate_tl.train import TrainConfig, average_seeds, cross_validate_deep, resolve_device  # noqa: E402


def compare_with_baselines(out: Path, ours: pd.DataFrame, fold_names: list[str]) -> list[str]:
    """Tableau de synthèse + comparaison appariée (même athlète) avec la ridge, si les baselines existent."""
    f = out / "baselines_A_fc_gc_par_athlete.csv"
    if not f.exists():
        return [f"(baselines absentes : lancez scripts/03_baselines.py pour obtenir {f.name})", ""]
    base = pd.read_csv(f)
    base = base[base.pli_test.isin(fold_names)]
    lines = ["Synthèse (moyenne ± écart-type ENTRE athlètes testés ; graines moyennées par athlète)",
             summarize(pd.concat([base, ours], ignore_index=True)).to_string(index=False), ""]
    ridge = base[base.modele == "ridge_indicateurs"].set_index("pli_test")["MAE"]
    if not ridge.empty:
        m = ours.set_index("pli_test")["MAE"]
        d = (m - ridge.reindex(m.index)).dropna()
        lines += [f"Écart de MAE avec la ridge, même athlète (négatif = le réseau fait mieux) : "
                  f"{d.mean():+.3f} ± {d.std():.3f} bpm ; meilleur sur {(d < 0).sum()}/{len(d)} athlètes",
                  pd.DataFrame({"MAE_ridge": ridge.reindex(m.index), "MAE_reseau": m, "ecart": m - ridge.reindex(m.index)})
                  .round(3).to_string(), ""]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", help="remplace train.seeds de la config")
    ap.add_argument("--epochs", type=int, help="remplace train.epochs de la config")
    ap.add_argument("--device", help="cpu | cuda | auto")
    ap.add_argument("--folds", type=int, nargs="+", help="indices des plis à exécuter (test rapide) ; défaut : tous")
    ap.add_argument("--verbose", action="store_true", help="affiche les pertes à chaque époque")
    args = ap.parse_args()

    cfg = load_config()
    out = results_dir(cfg, args.synthetic)
    tc = TrainConfig.from_dict(cfg["train"], seeds=args.seeds, epochs=args.epochs, device=args.device)

    gcw = get_gc_windows(cfg, args.synthetic)
    nz = normalize_gc(cfg, gcw)
    folds = phase1_folds(cfg, gcw, nz)
    if args.folds:
        folds = [folds[i] for i in args.folds]
    units = np.char.add(np.char.add(gcw.groups.astype(str), "/"), gcw.ride.astype(str))   # sortie = athlète/fichier

    build = lambda: build_model(args.model, cfg["models"])  # noqa: E731
    per_fold, preds, hist = cross_validate_deep(
        args.model, build, nz.X.astype(np.float32), nz.y, folds, tc,
        val_units=units, val_strata=gcw.groups,
        to_unit=lambda v, idx: nz.hr.inverse(v, gcw.groups[idx]), verbose_epochs=args.verbose)

    stem = f"phase1_{args.model}"
    per_fold.to_csv(out / f"{stem}_par_athlete.csv", index=False)
    preds.to_csv(out / f"{stem}_predictions.csv.gz", index=False)
    hist.to_csv(out / f"{stem}_historique.csv", index=False)

    ours = average_seeds(per_fold)
    res = per_fold.groupby("modele")[["duree_s", "epoques", "epoque_retenue", "memoire_gpu_mo"]].mean()
    n_test = sum(len(f.test_idx) for f in folds)
    report = [f"Phase 1 — {args.model} : puissance -> FC (bpm), Golden Cheetah, leave-one-athlete-out "
              f"({len(folds)} athlètes testés, {len(gcw)} fenêtres dont {n_test} évaluées ; graines {tc.seeds} ; "
              f"{resolve_device(tc.device)})",
              f"Modèle : {cfg['models'].get(args.model, {})} + tête {cfg['models'].get('head', {})} ; "
              f"{n_parameters(build())} paramètres",
              f"Entraînement : {asdict(tc)}",
              f"Ressources moyennes par entraînement : {res.iloc[0]['duree_s']:.0f} s, "
              f"{res.iloc[0]['epoques']:.1f} époques (meilleure : {res.iloc[0]['epoque_retenue']:.1f}), "
              f"mémoire GPU max {res.iloc[0]['memoire_gpu_mo']:.0f} Mo", "",
              "Par athlète (moyenne des graines)", ours.round(3).to_string(index=False), ""]
    report += compare_with_baselines(out, ours, [f.name for f in folds])
    (out / f"{stem}_resume.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
