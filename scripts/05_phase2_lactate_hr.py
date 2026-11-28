"""Phase 2 (Kaggle Cycling [La]) — Transfer Learning avec injection de FC réelle et Zones cardiaques Z1–Z5.

Compare en leave-one-session-out (vraies mesures de lactate, 3 séances × 3 graines) :
  1. lstm_gele_puissance         : encodeur Phase 1 gelé + MLP (puissance seule)
  2. lstm_gele_puissance_fc      : encodeur Phase 1 gelé + MLP + FC réelle (% FC max) + Zones Z1–Z5
  3. lstm_finetune_puissance_fc  : encodeur Phase 1 fine-tuné (lr/10) + MLP + FC réelle + Zones Z1–Z5

Anti-fuite :
  * Uniquement les vraies mesures de lactate (une par minute, n ≈ 134).
  * Leave-one-session-out : entraînement sur 2 séances, test sur la 3e.
  * Normalisation puissance (P90), cible lactate (z-score) et FC max calculés sur les 2 séances d'entraînement.

Utilisation
-----------
  python scripts/05_phase2_lactate_hr.py --synthetic
  python scripts/05_phase2_lactate_hr.py --encoder-ckpt results/real/checkpoints/lstm_encoder_phase1.pt
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import load_config  # noqa: E402
from lactate_tl.metrics import regression_metrics  # noqa: E402
from lactate_tl.models import (  # noqa: E402
    HRZoneFeatureExtractor,
    LactateTransferModel,
    load_phase1_encoder,
)
from lactate_tl.pipeline import get_kaggle, results_dir  # noqa: E402
from lactate_tl.splits import kaggle_session_folds  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_predict(
    model: LactateTransferModel,
    X_tr: torch.Tensor,
    hr_tr: torch.Tensor,
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    hr_te: torch.Tensor,
    z_te: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    finetune: bool,
) -> np.ndarray:
    model.to(DEVICE)
    if finetune:
        param_groups = [
            {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr * 0.1},
            {"params": model.lactate_head.parameters(), "lr": lr},
        ]
    else:
        param_groups = [{"params": model.lactate_head.parameters(), "lr": lr}]

    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    loss_fn = nn.HuberLoss(delta=1.0)

    n = len(X_tr)
    drop_last = n > batch_size
    n_batches = n // batch_size if drop_last else -(-n // batch_size)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for k in range(n_batches):
            idx = perm[k * batch_size : (k + 1) * batch_size]
            if len(idx) < 2:
                continue  # BatchNorm1d nécessite au moins 2 exemples
            opt.zero_grad(set_to_none=True)
            pred = model(X_tr[idx], hr_tr[idx], z_tr[idx])
            loss = loss_fn(pred, y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        return model(X_te, hr_te, z_te).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--encoder-ckpts", nargs="+", default=None,
                    help="un ou plusieurs checkpoints Phase 1 (ex. lstm_encoder_phase1.pt patchtst_encoder_phase1.pt). "
                         "Si omis : charge automatiquement ceux présents dans results/<real|synthetic>/checkpoints/.")
    ap.add_argument("--hr-max", type=float, default=None,
                    help="FC max fixe en bpm (ex. 190). Si omis : 99,5e centile des séances d'entraînement.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--head-hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.25)
    args = ap.parse_args()

    cfg = load_config()
    out = results_dir(cfg, args.synthetic)
    if args.encoder_ckpts:
        ckpts = [Path(p) for p in args.encoder_ckpts]
    else:
        ckpt_dir = out / "checkpoints"
        ckpts = [p for p in [ckpt_dir / "lstm_encoder_phase1.pt", ckpt_dir / "patchtst_encoder_phase1.pt"] if p.exists()]
    if not ckpts:
        raise FileNotFoundError(
            f"Aucun checkpoint trouvé dans {out / 'checkpoints'}. "
            "Lancez d'abord scripts/04_phase1_lstm.py --arch both."
        )

    print(f"Device : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    encoders = []
    for p in ckpts:
        enc, d_model, arch = load_phase1_encoder(p, device=DEVICE)
        encoders.append((arch, enc, d_model, p))
        print(f"Encodeur chargé : {arch.upper()} (d_model={d_model}) <- {p}")

    _, kag, _ = get_kaggle(cfg, args.synthetic)
    if kag.hr is None:
        raise ValueError("Les fichiers Kaggle ne contiennent pas de colonne FC (hr).")
    hr_end = kag.hr[:, -1].astype(np.float32)  # FC réelle au moment exact du prélèvement de lactate
    folds = kaggle_session_folds(kag.groups)
    zone_extractor = HRZoneFeatureExtractor().to(DEVICE)

    print(f"Kaggle [La] : {len(kag)} vraies mesures sur {len(folds)} séances | "
          f"FC {hr_end.min():.0f}–{hr_end.max():.0f} bpm | lactate {kag.y.min():.2f}–{kag.y.max():.2f} mmol/L\n")

    variants = [
        ("gele_puissance", True, False),
        ("gele_puissance_fc", True, True),
        ("finetune_puissance_fc", False, True),
    ]

    fold_rows = []
    for f in folds:
        # Calibration sans fuite : uniquement sur les séances d'entraînement
        X_tr_raw, X_te_raw = kag.X[f.train_idx], kag.X[f.test_idx]
        active = (X_tr_raw == 0).mean(1) <= cfg["goldencheetah"]["max_zero_frac"]
        p_ref = float(np.percentile(X_tr_raw[active].mean(1), cfg["normalization"]["power_ref_q"]))
        hr_max = float(args.hr_max) if args.hr_max is not None else float(np.percentile(kag.hr[f.train_idx], 99.5))

        y_tr_raw, y_te_raw = kag.y[f.train_idx], kag.y[f.test_idx]
        y_mean, y_std = float(y_tr_raw.mean()), float(y_tr_raw.std() + 1e-6)

        X_tr = torch.as_tensor(X_tr_raw / p_ref, dtype=torch.float32, device=DEVICE)
        X_te = torch.as_tensor(X_te_raw / p_ref, dtype=torch.float32, device=DEVICE)
        y_tr = torch.as_tensor((y_tr_raw - y_mean) / y_std, dtype=torch.float32, device=DEVICE)

        hr_tr_pct, z_tr = zone_extractor(torch.as_tensor(hr_end[f.train_idx], device=DEVICE), hr_max)
        hr_te_pct, z_te = zone_extractor(torch.as_tensor(hr_end[f.test_idx], device=DEVICE), hr_max)

        print(f"Pli test = {f.name} (train={len(f.train_idx)}, test={len(f.test_idx)}, "
              f"P90={p_ref:.0f} W, FCmax={hr_max:.0f} bpm)")

        for arch, base_encoder, latent_dim, _ in encoders:
            for suffix, freeze, use_hr in variants:
                name = f"{arch}_{suffix}"
                for seed in args.seeds:
                    set_seed(seed)
                    model = LactateTransferModel(
                        encoder=copy.deepcopy(base_encoder),
                        latent_dim=latent_dim,
                        freeze_encoder=freeze,
                        pooling="last_mean",
                        head_hidden=args.head_hidden,
                        dropout=args.dropout,
                        use_hr_context=use_hr,
                    )
                    pred_norm = train_and_predict(
                        model, X_tr, hr_tr_pct, z_tr, y_tr, X_te, hr_te_pct, z_te,
                        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                        weight_decay=args.weight_decay, finetune=not freeze,
                    )
                    pred_la = pred_norm * y_std + y_mean
                    m = regression_metrics(y_te_raw, pred_la)
                    fold_rows.append({"modele": name, "encodeur": arch, "graine": seed, "pli_test": f.name, **m})
                sub = [r for r in fold_rows if r["modele"] == name and r["pli_test"] == f.name]
                print(f"  {name:32s} | MAE={np.mean([r['MAE'] for r in sub]):.3f}  "
                      f"RMSE={np.mean([r['RMSE'] for r in sub]):.3f}  "
                      f"r={np.mean([r['Pearson_r'] for r in sub]):.3f}")

    df = pd.DataFrame(fold_rows)
    df.to_csv(out / "phase2_lactate_par_seance.csv", index=False)

    # Agrégation par modèle (moyenne entre séances puis moyenne ± écart-type sur les graines)
    sum_rows = []
    for name, g in df.groupby("modele", sort=False):
        per_seed = g.groupby("graine")[["MAE", "RMSE", "Pearson_r"]].mean()
        sum_rows.append({
            "modele": name,
            "MAE_mean": per_seed["MAE"].mean(),
            "MAE_std_graines": per_seed["MAE"].std(ddof=0),
            "RMSE_mean": per_seed["RMSE"].mean(),
            "RMSE_std_graines": per_seed["RMSE"].std(ddof=0),
            "Pearson_r_mean": per_seed["Pearson_r"].mean(),
        })
    summary = pd.DataFrame(sum_rows).sort_values("MAE_mean").reset_index(drop=True)
    summary.round(3).to_csv(out / "phase2_lactate_resume.csv", index=False)

    lines = [
        "=" * 95,
        f"PHASE 2 — Transfer Learning Lactate ({'SYNTHÉTIQUE' if args.synthetic else 'RÉEL'}, "
        f"leave-one-session-out, graines {args.seeds})",
        "=" * 95,
        summary.round(3).to_string(index=False),
    ]
    base_csv = out / "baselines_C_lactate_vraies_mesures.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        lines.append("")
        lines.append("Rappel baselines Semaine 1 (puissance seule, mêmes plis) :")
        for mname, g in bdf.groupby("modele", sort=False):
            lines.append(
                f"  {mname:22s}: MAE = {g['MAE'].mean():.3f} | RMSE = {g['RMSE'].mean():.3f} | "
                f"Pearson r = {g['Pearson_r'].mean():.3f}"
            )
    lines.append("=" * 95)
    report = "\n".join(lines)
    (out / "phase2_lactate_resume.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
