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


def compute_causal_fatigue(
    sessions: dict[str, pd.DataFrame],
    groups: np.ndarray,
    t_end: np.ndarray,
    p_ref: float,
) -> np.ndarray:
    """Calcule 3 indicateurs CAUSAUX de fatigue cumulée (0..t_end, zéro fuite) pour chaque fenêtre :
      1. ewma_15m      : moyenne exponentielle de P/P90 (tau = 900 s = 15 min)
      2. anaerobic_20m : charge anaérobie au-dessus du seuil max(0, P/P90 - 0.9)^2 (tau = 1200 s = 20 min)
      3. elapsed_h     : temps écoulé dans la séance (en heures)
    """
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    a15, a20 = 1.0 - np.exp(-1.0 / 900.0), 1.0 - np.exp(-1.0 / 1200.0)
    for name, df in sessions.items():
        p = df["power"].to_numpy(float) / max(p_ref, 1.0)
        supra = np.maximum(0.0, p - 0.9) ** 2
        e15 = np.empty_like(p)
        e20 = np.empty_like(p)
        v15 = v20 = 0.0
        for i in range(len(p)):
            v15 = (1.0 - a15) * v15 + a15 * p[i]
            v20 = (1.0 - a20) * v20 + a20 * supra[i]
            e15[i], e20[i] = v15, v20
        cache[name] = (e15, e20)

    out = np.zeros((len(groups), 3), dtype=np.float32)
    for idx, (g, t) in enumerate(zip(groups, t_end)):
        e15, e20 = cache[str(g)]
        ti = min(int(t), len(e15) - 1)
        out[idx] = [e15[ti], e20[ti], ti / 3600.0]
    return out


def augment_phase2_batch(
    xb: torch.Tensor,
    scale_std: float = 0.06,
    jitter_std: float = 0.02,
    warp_strength: float = 0.10,
) -> torch.Tensor:
    """Augmentation physiologique sur les fenêtres de puissance (Phase 2, entraînement uniquement) :
      1. Magnitude Scaling : multiplication par un facteur aléatoire N(1, scale_std), borné à [0.85, 1.15]
         (modéré pour rester cohérent avec la cible lactate y inchangée).
      2. Time Warping      : étirement/contraction douce de l'axe temporel (alignée sur la fin t).
      3. Jittering         : léger bruit gaussien (bruit capteur / variations de pédalage).
    """
    B, L = xb.shape
    x = xb.clone()

    # 1. Time Warping (grille temporelle monotone déformée, fixée à 0 et L-1)
    if warp_strength > 0:
        t_base = torch.linspace(0.0, 1.0, L, device=x.device).unsqueeze(0).expand(B, L)
        amp = (torch.rand(B, 1, device=x.device) * 2.0 - 1.0) * warp_strength
        t_warp = (t_base + amp * torch.sin(np.pi * t_base)).clamp(0.0, 1.0) * (L - 1)
        idx0 = t_warp.floor().long().clamp(0, L - 2)
        frac = t_warp - idx0.float()
        x = x.gather(1, idx0) * (1.0 - frac) + x.gather(1, idx0 + 1) * frac

    # 2. Magnitude Scaling
    if scale_std > 0:
        alpha = torch.empty((B, 1), device=x.device).normal_(1.0, scale_std).clamp_(0.85, 1.15)
        x = x * alpha

    # 3. Jittering (uniquement là où le cycliste pédale, x > 0)
    if jitter_std > 0:
        noise = torch.randn_like(x) * jitter_std
        x = torch.where(x > 0, (x + noise).clamp_min(0.0), x)

    return x


def train_and_predict(
    model: LactateTransferModel,
    X_tr: torch.Tensor,
    hr_tr: torch.Tensor,
    z_tr: torch.Tensor,
    fat_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    hr_te: torch.Tensor,
    z_te: torch.Tensor,
    fat_te: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    finetune: bool,
    augment: bool = False,
) -> np.ndarray:
    model.to(DEVICE)
    head_params = list(model.lactate_head.parameters()) + list(model.linear_skip.parameters())
    if finetune:
        param_groups = [
            {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr * 0.1},
            {"params": head_params, "lr": lr},
        ]
    else:
        param_groups = [{"params": head_params, "lr": lr}]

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
            xb_in = augment_phase2_batch(X_tr[idx]) if augment else X_tr[idx]
            pred = model(xb_in, hr_tr[idx], z_tr[idx], fat_tr[idx])
            loss = loss_fn(pred, y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        return model(X_te, hr_te, z_te, fat_te).cpu().numpy()


def _arch_color(model_name: str) -> str:
    if model_name.startswith("lstm"):
        return "#1f77b4"
    if model_name.startswith("patchtst"):
        return "#ff7f0e"
    if model_name.startswith("cnn1d"):
        return "#2ca02c"
    return "#9467bd"


def plot_comparison_bars(summary: pd.DataFrame, base_csv: Path, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, max(4.2, 0.42 * len(summary) + 1.4)))
    dfp = summary.iloc[::-1].reset_index(drop=True)  # meilleur en haut
    colors = [_arch_color(m) for m in dfp["modele"]]

    axes[0].barh(dfp["modele"], dfp["MAE_mean"], xerr=dfp["MAE_std_graines"], color=colors, alpha=0.88)
    axes[0].set(title="MAE (mmol/L) — plus bas = meilleur", xlabel="MAE (mmol/L)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(dfp["modele"], dfp["Pearson_r_mean"], color=colors, alpha=0.88)
    axes[1].set(title="Corrélation de Pearson r — plus haut = meilleur", xlabel="Pearson r", xlim=(0, 1.0))
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].set_yticklabels([])

    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        for mname, style, col in [("ridge_indicateurs", "--", "green"), ("moyenne", ":", "gray")]:
            g = bdf[bdf["modele"] == mname]
            if len(g):
                axes[0].axvline(g["MAE"].mean(), ls=style, color=col, lw=1.6, label=f"{mname} ({g['MAE'].mean():.2f})")
                if g["Pearson_r"].notna().any():
                    axes[1].axvline(g["Pearson_r"].mean(), ls=style, color=col, lw=1.6,
                                    label=f"{mname} ({g['Pearson_r'].mean():.2f})")
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)

    legend_parts = []
    if any(m.startswith("lstm") for m in dfp["modele"]):
        legend_parts.append("bleu = LSTM")
    if any(m.startswith("patchtst") for m in dfp["modele"]):
        legend_parts.append("orange = PatchTST")
    if any(m.startswith("cnn1d") for m in dfp["modele"]):
        legend_parts.append("vert = CNN 1D")
    fig.suptitle(f"Phase 2 — Comparatif des encodeurs ({', '.join(legend_parts)})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_session_timeseries(
    session_name: str,
    t_min: np.ndarray,
    y_true: np.ndarray,
    power_mean: np.ndarray,
    hr_bpm: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax1.plot(t_min, y_true, "k-o", lw=2.0, ms=4, label="Lactate réel (prélèvements)")

    # Sélectionne le meilleur modèle par famille d'encodeur (LSTM, PatchTST, CNN 1D) sur cette séance
    plotted = set()
    for prefix, color in [("lstm", "#1f77b4"), ("patchtst", "#ff7f0e"), ("cnn1d", "#2ca02c")]:
        cands = {k: v for k, v in preds_by_model.items() if k.startswith(prefix)}
        if not cands:
            continue
        best_k = min(cands, key=lambda k: np.abs(cands[k] - y_true).mean())
        plotted.add(best_k)
        mae = np.abs(cands[best_k] - y_true).mean()
        r = float(np.corrcoef(y_true, cands[best_k])[0, 1]) if len(y_true) > 2 else float("nan")
        ax1.plot(t_min, cands[best_k], "-", lw=2.0, color=color,
                 label=f"{best_k} (MAE={mae:.2f}, r={r:.2f})")
    fat_k = "lstm_finetune_puissance_fc_fatigue"
    if fat_k in preds_by_model and fat_k not in plotted:
        mae = np.abs(preds_by_model[fat_k] - y_true).mean()
        r = float(np.corrcoef(y_true, preds_by_model[fat_k])[0, 1]) if len(y_true) > 2 else float("nan")
        ax1.plot(t_min, preds_by_model[fat_k], "--", lw=2.0, color="#9467bd",
                 label=f"{fat_k} (MAE={mae:.2f}, r={r:.2f})")

    ax1.set(title=f"Train : autres séances → Test : {session_name} — Lactate réel vs prédit",
            ylabel="Lactate (mmol/L)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=9)

    ax2.plot(t_min, power_mean, color="#2ca02c", lw=1.6, label="Puissance moy. 300 s (W)")
    ax2.set(xlabel="Temps dans la séance (min)", ylabel="Puissance (W)")
    ax2.grid(alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(t_min, hr_bpm, color="#d62728", lw=1.5, ls="--", label="FC réelle (bpm)")
    ax2_r.set_ylabel("FC (bpm)", color="#d62728")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--encoder-ckpts", nargs="+", default=None,
                    help="un ou plusieurs checkpoints Phase 1 (ex. lstm_encoder_phase1.pt patchtst_encoder_phase1.pt "
                         "cnn1d_encoder_phase1.pt). Si omis : charge automatiquement ceux présents dans "
                         "results/<real|synthetic>/checkpoints/.")
    ap.add_argument("--hr-max", type=float, default=None,
                    help="FC max fixe en bpm (ex. 190). Si omis : calibrée sur le 99,5e centile du train (recommandé).")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--head-hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--test-session", default=None,
                    help="ex. 'day3' pour entraîner uniquement sur day1+day2 et tester sur day3 (sinon LOAO complet)")
    ap.add_argument("--calibrate-first-min", type=float, default=0.0,
                    help="si > 0 (ex. 10), ajoute les X premières minutes de la séance de test en calibration "
                         "avec un tampon strict (embargo) de 5 min (300 s) jeté avant le test.")
    ap.add_argument("--augment", action="store_true",
                    help="active Time Warping + Magnitude Scaling + Jittering en entraînement Phase 2")
    args = ap.parse_args()

    cfg = load_config()
    out = results_dir(cfg, args.synthetic)
    if args.encoder_ckpts:
        ckpts = [Path(p) for p in args.encoder_ckpts]
    else:
        ckpt_dir = out / "checkpoints"
        ckpts = [
            p
            for p in [
                ckpt_dir / "lstm_encoder_phase1.pt",
                ckpt_dir / "patchtst_encoder_phase1.pt",
                ckpt_dir / "cnn1d_encoder_phase1.pt",
            ]
            if p.exists()
        ]
    if not ckpts:
        raise FileNotFoundError(
            f"Aucun checkpoint trouvé dans {out / 'checkpoints'}. "
            "Lancez d'abord scripts/04_phase1_lstm.py --arch all."
        )

    print(f"Device : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    encoders = []
    for p in ckpts:
        enc, d_model, arch = load_phase1_encoder(p, device=DEVICE)
        encoders.append((arch, enc, d_model, p))
        print(f"Encodeur chargé : {arch.upper()} (d_model={d_model}) <- {p}")

    sessions, kag, _ = get_kaggle(cfg, args.synthetic)
    if kag.hr is None:
        raise ValueError("Les fichiers Kaggle ne contiennent pas de colonne FC (hr).")
    hr_end = kag.hr[:, -1].astype(np.float32)  # FC réelle au moment exact du prélèvement de lactate
    folds = kaggle_session_folds(kag.groups)
    if args.test_session:
        folds = [f for f in folds if f.name == args.test_session]
        if not folds:
            raise ValueError(f"Séance '{args.test_session}' introuvable parmi {np.unique(kag.groups)}")
    zone_extractor = HRZoneFeatureExtractor().to(DEVICE)

    print(f"Kaggle [La] : {len(kag)} vraies mesures sur {len(folds)} séances | "
          f"FC {hr_end.min():.0f}–{hr_end.max():.0f} bpm | lactate {kag.y.min():.2f}–{kag.y.max():.2f} mmol/L\n")

    variants = [
        ("gele_puissance", True, False, False),
        ("gele_puissance_fc", True, True, False),
        ("finetune_puissance_fc", False, True, False),
        ("finetune_puissance_fc_fatigue", False, True, True),
    ]

    fold_rows = []
    session_preds: dict[str, dict[str, np.ndarray]] = {}
    session_meta: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for f in folds:
        tr_idx, te_idx = f.train_idx, f.test_idx
        if args.calibrate_first_min > 0:
            t_te = kag.t_end[te_idx]
            cut_s = args.calibrate_first_min * 60.0
            embargo_s = float(cfg["window"]["length_s"])  # 300 s : aucune seconde de puissance partagée
            cal_local = te_idx[t_te <= cut_s]
            eval_local = te_idx[t_te >= cut_s + embargo_s]
            if len(cal_local) and len(eval_local):
                assert kag.t_end[eval_local].min() - kag.t_end[cal_local].max() >= embargo_s
                tr_idx = np.concatenate([tr_idx, cal_local])
                te_idx = eval_local

        # Calibration sans fuite : uniquement sur les indices d'entraînement
        X_tr_raw, X_te_raw = kag.X[tr_idx], kag.X[te_idx]
        active = (X_tr_raw == 0).mean(1) <= cfg["goldencheetah"]["max_zero_frac"]
        p_ref = float(np.percentile(X_tr_raw[active].mean(1), cfg["normalization"]["power_ref_q"]))
        hr_max = float(args.hr_max) if args.hr_max is not None else float(np.percentile(kag.hr[tr_idx], 99.5))

        # Indicateurs causaux de fatigue longue (0..t_end), standardisés sur le train uniquement
        fat_all = compute_causal_fatigue(sessions, kag.groups, kag.t_end, p_ref)
        f_mu, f_sd = fat_all[tr_idx].mean(0), fat_all[tr_idx].std(0) + 1e-6
        fat_tr = torch.as_tensor((fat_all[tr_idx] - f_mu) / f_sd, dtype=torch.float32, device=DEVICE)
        fat_te = torch.as_tensor((fat_all[te_idx] - f_mu) / f_sd, dtype=torch.float32, device=DEVICE)

        y_tr_raw, y_te_raw = kag.y[tr_idx], kag.y[te_idx]
        y_mean, y_std = float(y_tr_raw.mean()), float(y_tr_raw.std() + 1e-6)
        session_preds[f.name] = {}
        session_meta[f.name] = (kag.t_end[te_idx] / 60.0, y_te_raw, X_te_raw.mean(1), hr_end[te_idx])

        X_tr = torch.as_tensor(X_tr_raw / p_ref, dtype=torch.float32, device=DEVICE)
        X_te = torch.as_tensor(X_te_raw / p_ref, dtype=torch.float32, device=DEVICE)
        y_tr = torch.as_tensor((y_tr_raw - y_mean) / y_std, dtype=torch.float32, device=DEVICE)

        hr_tr_pct, z_tr = zone_extractor(torch.as_tensor(hr_end[tr_idx], device=DEVICE), hr_max)
        hr_te_pct, z_te = zone_extractor(torch.as_tensor(hr_end[te_idx], device=DEVICE), hr_max)

        cal_note = f", cal={args.calibrate_first_min:.0f}m+embargo 5m" if args.calibrate_first_min > 0 else ""
        print(f"Pli test = {f.name} (train={len(tr_idx)}, test={len(te_idx)}, "
              f"P90={p_ref:.0f} W, FCmax={hr_max:.0f} bpm{cal_note})")

        for arch, base_encoder, latent_dim, _ in encoders:
            for suffix, freeze, use_hr, use_fat in variants:
                name = f"{arch}_{suffix}"
                seed_preds = []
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
                        extra_context_dim=3 if use_fat else 0,
                    )
                    pred_norm = train_and_predict(
                        model, X_tr, hr_tr_pct, z_tr, fat_tr, y_tr, X_te, hr_te_pct, z_te, fat_te,
                        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                        weight_decay=args.weight_decay, finetune=not freeze, augment=args.augment,
                    )
                    pred_la = pred_norm * y_std + y_mean
                    seed_preds.append(pred_la)
                    m = regression_metrics(y_te_raw, pred_la)
                    fold_rows.append({"modele": name, "encodeur": arch, "graine": seed, "pli_test": f.name, **m})
                session_preds[f.name][name] = np.mean(seed_preds, axis=0)
                sub = [r for r in fold_rows if r["modele"] == name and r["pli_test"] == f.name]
                print(f"  {name:38s} | MAE={np.mean([r['MAE'] for r in sub]):.3f}  "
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

    base_csv = out / "baselines_C_lactate_vraies_mesures.csv"
    bars_path = out / "phase2_comparatif_barres.png"
    plot_comparison_bars(summary, base_csv, bars_path)

    # Graphique temporel réel vs prédit (priorité à day3 = train day1+day2 -> test day3)
    target_ses = args.test_session or ("day3" if "day3" in session_preds else next(iter(session_preds)))
    t_min, y_t, p_m, hr_s = session_meta[target_ses]
    ts_path = out / f"phase2_train_autres_test_{target_ses}.png"
    plot_session_timeseries(target_ses, t_min, y_t, p_m, hr_s, session_preds[target_ses], ts_path)

    lines = [
        "=" * 95,
        f"PHASE 2 — Transfer Learning Lactate ({'SYNTHÉTIQUE' if args.synthetic else 'RÉEL'}, "
        f"{'test=' + args.test_session if args.test_session else 'leave-one-session-out'}, graines {args.seeds})",
        "=" * 95,
        summary.round(3).to_string(index=False),
    ]
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        if args.test_session:
            bdf = bdf[bdf["pli_test"] == args.test_session]
        lines.append("")
        lines.append("Rappel baselines Semaine 1 (puissance seule, mêmes plis) :")
        for mname, g in bdf.groupby("modele", sort=False):
            lines.append(
                f"  {mname:22s}: MAE = {g['MAE'].mean():.3f} | RMSE = {g['RMSE'].mean():.3f} | "
                f"Pearson r = {g['Pearson_r'].mean():.3f}"
            )
    lines.append(f"\nGraphiques générés :\n  - {bars_path}\n  - {ts_path}")
    lines.append("=" * 95)
    report = "\n".join(lines)
    (out / "phase2_lactate_resume.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
