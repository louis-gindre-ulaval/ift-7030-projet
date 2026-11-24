"""Semaine 1 — inventaire : combien de VRAIES cibles lactate, combien de fenêtres FC par athlète.

  python scripts/01_inventory.py               # vraies données (data/raw)
  python scripts/01_inventory.py --synthetic   # test du pipeline

Sorties dans results/<real|synthetic>/ :
  inventaire_kaggle.csv, inventaire_gc.csv (borne sup., définition SQL), inventaire_gc_testables.csv,
  detection_prelevements.png, decision_go_no_go.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import load_config  # noqa: E402
from lactate_tl.data import goldencheetah as gc  # noqa: E402
from lactate_tl.data import kaggle_lactate as kl  # noqa: E402
from lactate_tl.normalization import calibration_mask  # noqa: E402
from lactate_tl.pipeline import data_dirs, get_gc_windows, get_kaggle, results_dir  # noqa: E402
from lactate_tl.splits import count_disjoint_windows, testable_athletes  # noqa: E402

# Seuils de la décision go/no-go (plan de match, semaine 1)
MIN_TRUE_LABELS = 50
MIN_SUBJECTS = 4


def plot_detection(sessions, detections, out_path, length):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(sessions), 1, figsize=(11, 2.6 * len(sessions)), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, (name, df) in zip(axes, sessions.items()):
        det = detections[name]
        t = np.arange(len(df))
        ax2 = ax.twinx()
        ax2.fill_between(t, df["power"], color="0.85", step="mid", label="puissance")
        ax2.set_ylabel("W", color="0.5")
        ax.plot(t, df["lactate"], lw=1, label="lactate interpolé (1 Hz)")
        usable = det.times[det.times >= length - 1]
        ax.plot(det.times, df["lactate"].to_numpy()[det.times], "o", ms=3, color="C3",
                label=f"prélèvements estimés ({det.times.size}, dont {usable.size} utilisables)")
        ax.axvspan(0, length - 1, color="C1", alpha=.08, label="< 300 s d'historique")
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax.set(title=f"{name} — contraste de détection {det.contrast:.1f} "
                     f"({'fiable' if det.reliable else 'NON fiable'})", ylabel="mmol/L")
        ax.legend(loc="upper left", fontsize=7)
    axes[-1].set_xlabel("temps (s)")
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = results_dir(cfg, args.synthetic)
    L = cfg["window"]["length_s"]

    # ---------------- Kaggle ----------------
    sessions, ws, det = get_kaggle(cfg, args.synthetic)
    kag = kl.summarize_sessions(sessions, det, length=L)
    kag.to_csv(out / "inventaire_kaggle.csv", index=False)
    plot_detection(sessions, det, out / "detection_prelevements.png", L)
    _, dense, _ = get_kaggle(cfg, args.synthetic, label_mode="dense")
    print("\n=== Kaggle Cycling [La] ===")
    print(kag.to_string(index=False))
    print(f"Cibles réelles utilisables : {len(ws)}   (vs {len(dense)} si on prenait chaque seconde interpolée)")

    # ---------------- Golden Cheetah ----------------
    _, gdir, _ = data_dirs(cfg, args.synthetic)
    try:
        df = gc.load_raw(gdir)
        inv = gc.inventory(df, length=L, min_hr=cfg["goldencheetah"]["min_hr"])
        inv.to_csv(out / "inventaire_gc.csv", index=False)
        print("\n=== Golden Cheetah ===")
        print(inv.to_string(index=False))
        # Athlètes testables : même critère que les expériences (fenêtres disjointes hors calibration).
        gcw = get_gc_windows(cfg, args.synthetic)
        calib = calibration_mask(gcw.groups, gcw.ride, cfg["normalization"]["calib_frac"])
        disj = count_disjoint_windows(gcw.groups, gcw.ride, gcw.t_end, L)
        disj_test = count_disjoint_windows(gcw.groups[~calib], gcw.ride[~calib], gcw.t_end[~calib], L)
        mtw = cfg["goldencheetah"]["min_test_windows"]
        ok = testable_athletes(gcw.groups, gcw.ride, gcw.t_end, L, mtw, test_mask=~calib)
        tab = pd.DataFrame({"athlete_id": list(disj), "fenetres_disjointes_contigues": list(disj.values()),
                            "dont_hors_calibration": [disj_test.get(a, 0) for a in disj],
                            "testable": [a in ok for a in disj]})
        tab.to_csv(out / "inventaire_gc_testables.csv", index=False)
        print(tab.to_string(index=False))
        gc_line = (f"Golden Cheetah : {sum(disj.values())} fenêtres disjointes contiguës de {L} s "
                   f"({len(gcw)} avec un pas de {cfg['window']['gc_stride_s']} s), "
                   f"{len(ok)} athlètes testables (>= {mtw} fenêtres disjointes hors calibration).")
    except FileNotFoundError as e:
        gc_line = f"Golden Cheetah : non disponible ({e})"
        print("\n" + gc_line)

    # ---------------- Décision ----------------
    n_labels = len(ws)
    n_subjects = 1  # data card : une seule personne (remerciements à « A.F. ») — à confirmer auprès de l'auteur
    go = n_labels >= MIN_TRUE_LABELS and n_subjects >= MIN_SUBJECTS
    lines = [
        "DÉCISION GO / NO-GO — semaine 1",
        f"Kaggle : {len(sessions)} séances, {n_subjects} sujet(s) [supposé], {n_labels} vraies cibles lactate "
        f"avec 300 s d'historique.",
        gc_line,
        f"Seuils : >= {MIN_TRUE_LABELS} cibles ET >= {MIN_SUBJECTS} sujets.",
        "=> GO plan A (transfert vers le lactate comme résultat principal)" if go else
        "=> PLAN B : la phase 1 (puissance -> FC, LSTM vs Transformer) devient le cœur du papier ; "
        "la phase 2 (lactate) est une étude de faisabilité en très peu de données, validée séance par séance.",
    ]
    (out / "decision_go_no_go.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
