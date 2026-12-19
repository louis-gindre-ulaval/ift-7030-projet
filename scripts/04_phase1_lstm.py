"""Phase 1 (GoldenCheetah uniquement) — Pré-entraînement de l'encodeur LSTM + tête MLP pour prédire HR(t).

Dataset : Hugging Face `ajto/GoldenCheetah` (fichiers parquet `measurements.parquet`, 1 Hz, puissance + FC).
Flux    : Power window (300 s @ 1 Hz) -> LSTMEncoder -> MLPHead -> HR(t) (bpm)

Ce script :
  1. Charge (ou télécharge avec --download) les fenêtres 300 s de GoldenCheetah ;
  2. Applique la normalisation par athlète sans fuite (stats sur les 20 % premières sorties de calibration) ;
  3. Évalue le modèle en leave-one-athlete-out (mêmes plis que les baselines de la semaine 1) avec un jeu de
     validation interne groupé par sortie pour l'early stopping (aucune fuite avec l'athlète de test) ;
  4. Compare automatiquement MAE / RMSE / Pearson r (en bpm) face à la baseline Ridge si disponible ;
  5. Pré-entraîne un encodeur final sur tous les athlètes GC et sauvegarde ses poids pour la Phase 2.

Utilisation
-----------
  python scripts/04_phase1_lstm.py --synthetic                         # test rapide sans téléchargement
  python scripts/04_phase1_lstm.py --download                          # télécharge ajto/GoldenCheetah + lance
  python scripts/04_phase1_lstm.py --epochs 30 --batch-size 256        # sur données déjà téléchargées

Sorties (dans results/<real|synthetic>/) :
  phase1_lstm_par_athlete.csv
  phase1_lstm_resume.txt
  phase1_lstm_courbes.png
  checkpoints/lstm_encoder_phase1.pt
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import load_config  # noqa: E402
from lactate_tl.metrics import regression_metrics  # noqa: E402
from lactate_tl.models import Phase1CNN1DHRModel, Phase1HRModel, Phase1TransformerHRModel  # noqa: E402
from lactate_tl.pipeline import get_gc_windows, normalize_gc, results_dir  # noqa: E402
from lactate_tl.splits import gc_athlete_folds  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


# --------------------------------------------------------------------------------------
# Outils d'entraînement
# --------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_download_gc(gc_dir: Path) -> None:
    """Télécharge ajto/GoldenCheetah depuis Hugging Face si le dossier ne contient pas encore de parquet."""
    if any(gc_dir.rglob("*.parquet")):
        return
    from huggingface_hub import snapshot_download

    print(f"Téléchargement de ajto/GoldenCheetah dans {gc_dir} …")
    gc_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="ajto/GoldenCheetah",
        repo_type="dataset",
        local_dir=gc_dir,
        allow_patterns=["*.parquet", "*.md"],
    )


def split_train_val_by_ride(
    train_idx: np.ndarray, groups: np.ndarray, rides: np.ndarray, val_frac: float = 0.15, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Découpe train_idx en (train, val) par SORTIE complète (jamais deux fenêtres d'une même sortie séparées)."""
    ride_keys = np.char.add(np.char.add(groups[train_idx].astype(str), "/"), rides[train_idx].astype(str))
    uniq_rides = np.unique(ride_keys)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq_rides)
    n_val = max(1, int(round(len(uniq_rides) * val_frac)))
    val_rides = set(uniq_rides[:n_val])
    is_val = np.isin(ride_keys, list(val_rides))
    return train_idx[~is_val], train_idx[is_val]


class TensorBatcher:
    """Itérateur de mini-lots vectorisé (évite l'overhead du DataLoader Python sur des tableaux numpy/tenseurs)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, drop_last: bool):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last and len(self.X) > batch_size

    def __len__(self) -> int:
        n = len(self.X)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        idx = torch.randperm(len(self.X)) if self.shuffle else torch.arange(len(self.X))
        for k in range(len(self)):
            sl = idx[k * self.batch_size : (k + 1) * self.batch_size]
            yield self.X[sl].to(DEVICE, non_blocking=True), self.y[sl].to(DEVICE, non_blocking=True)


@torch.no_grad()
def predict_model(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32, device=DEVICE)
        with torch.amp.autocast(DEVICE.type, enabled=USE_AMP):
            out = model(xb)
        preds.append(out.float().cpu().numpy())
    return np.concatenate(preds)


def augment_power_batch(xb: torch.Tensor, scale_std: float = 0.08, pause_prob: float = 0.15) -> torch.Tensor:
    """Augmentation légère pour rapprocher GC des protocoles par paliers de Kaggle (uniquement en train).

    - Légère variation d'échelle (×[0.85, 1.15]) : robustesse aux petites erreurs de P90.
    - Pause courte à 0 W (20–60 s) sur `pause_prob` des fenêtres, loin des 20 dernières secondes
      pour ne pas invalider la cible HR(t) à la fin de la fenêtre.
    """
    x = xb.clone()
    scale = torch.empty((len(x), 1), device=x.device).normal_(1.0, scale_std).clamp_(0.85, 1.15)
    x = x * scale
    if pause_prob > 0 and x.shape[1] >= 120:
        mask = torch.rand(len(x), device=x.device) < pause_prob
        for i in torch.nonzero(mask, as_tuple=False).flatten():
            dur = int(torch.randint(20, 61, (1,), device=x.device).item())
            start = int(torch.randint(0, x.shape[1] - dur - 30, (1,), device=x.device).item())
            x[i, start : start + dur] = 0.0
    return x


def build_phase1_model(arch: str, args: argparse.Namespace, seq_len: int) -> nn.Module:
    if arch == "lstm":
        return Phase1HRModel(
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            bidirectional=args.bidirectional,
            head_hidden=args.head_hidden,
            pooling=args.pooling,
        )
    if arch == "patchtst":
        return Phase1TransformerHRModel(
            seq_len=seq_len,
            patch_len=args.patch_len,
            stride=args.patch_stride,
            d_model=args.hidden_size,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.hidden_size * 2,
            dropout=args.dropout,
            head_hidden=args.head_hidden,
            pooling=args.pooling,
        )
    if arch == "cnn1d":
        return Phase1CNN1DHRModel(
            d_model=args.hidden_size,
            num_layers=args.num_layers,
            kernel_size=args.cnn_kernel_size,
            dropout=args.dropout,
            head_hidden=args.head_hidden,
            pooling=args.pooling,
        )
    raise ValueError(f"Architecture inconnue : {arch}")


def train_one_model(
    arch: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> tuple[nn.Module, list[dict]]:
    """Entraîne un modèle Phase 1 (LSTM ou PatchTST) avec AdamW, CosineAnnealingLR, AMP et early stopping."""
    set_seed(seed)
    model = build_phase1_model(arch, args, seq_len=X_tr.shape[1]).to(DEVICE)

    tr_loader = TensorBatcher(X_tr, y_tr, args.batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    loss_fn = nn.SmoothL1Loss(beta=1.0)  # Huber sur FC z-normalisée : robuste aux artefacts capteur

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for xb, yb in tr_loader:
            if args.augment:
                xb = augment_power_batch(xb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(DEVICE.type, enabled=USE_AMP):
                pred = model(xb)
                loss = loss_fn(pred, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_sum += float(loss.detach()) * len(xb)
            tr_n += len(xb)
        sched.step()

        # Validation
        val_pred = predict_model(model, X_val, batch_size=max(512, args.batch_size))
        val_t = torch.as_tensor(val_pred, dtype=torch.float32)
        val_y = torch.as_tensor(y_val, dtype=torch.float32)
        val_loss = float(loss_fn(val_t, val_y))
        tr_loss = tr_sum / max(tr_n, 1)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss})

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    model.load_state_dict(best_state)
    return model, history


def plot_curves(histories: dict[str, list[dict]], out_path: Path, arch: str = "lstm") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, hist in histories.items():
        eps = [h["epoch"] for h in hist]
        ax.plot(eps, [h["val_loss"] for h in hist], label=f"{name[:10]} (val)", alpha=0.8)
    ax.set(title=f"Phase 1 {arch.upper()} — Perte de validation par pli (SmoothL1 sur FC normalisée)",
           xlabel="Époque", ylabel="Val loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=["lstm", "patchtst", "cnn1d", "both", "all"], default="lstm",
                    help="architecture d'encodeur à entraîner (lstm, patchtst, cnn1d, both=lstm+patchtst, all=les 3)")
    ap.add_argument("--synthetic", action="store_true", help="utilise data/synthetic/goldencheetah")
    ap.add_argument("--download", action="store_true", help="télécharge ajto/GoldenCheetah si absent")
    ap.add_argument("--hidden-size", type=int, default=64, help="hidden_size (LSTM) ou d_model (PatchTST/CNN 1D)")
    ap.add_argument("--num-layers", type=int, default=2, help="couches LSTM/Transformer ou blocs résiduels CNN 1D")
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--nhead", type=int, default=4, help="nombre de têtes d'attention (PatchTST)")
    ap.add_argument("--patch-len", type=int, default=15, help="longueur d'un patch en secondes (PatchTST)")
    ap.add_argument("--patch-stride", type=int, default=10, help="pas entre deux patchs en secondes (PatchTST)")
    ap.add_argument("--cnn-kernel-size", type=int, default=7, help="taille du noyau convolutionnel 1D (CNN 1D)")
    ap.add_argument("--head-hidden", type=int, default=64)
    ap.add_argument("--pooling", choices=["last", "last_mean"], default="last_mean")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-zero-frac", type=float, default=None,
                    help="remplace configs/default.yaml (ex. 0.9 pour inclure les fenêtres de repos)")
    ap.add_argument("--augment", action="store_true",
                    help="active l'augmentation (échelle puissance + courtes pauses à 0 W)")
    ap.add_argument("--skip-full-encoder", action="store_true", help="ne réentraîne pas l'encodeur final sur tout GC")
    args = ap.parse_args()

    cfg = load_config()
    if args.max_zero_frac is not None:
        cfg["goldencheetah"]["max_zero_frac"] = args.max_zero_frac
    seed = cfg["seed"]
    out = results_dir(cfg, args.synthetic)

    if args.download and not args.synthetic:
        maybe_download_gc(cfg["paths"]["gc_dir"])

    print(f"Device : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    gcw = get_gc_windows(cfg, args.synthetic)
    norm = normalize_gc(cfg, gcw)
    folds = gc_athlete_folds(
        gcw.groups,
        gcw.ride,
        gcw.t_end,
        length=cfg["window"]["length_s"],
        min_test_windows=cfg["goldencheetah"]["min_test_windows"],
        test_mask=~norm.calib,
    )
    print(f"GoldenCheetah : {len(gcw)} fenêtres ({len(np.unique(gcw.groups))} athlètes), "
          f"{len(folds)} athlètes testables en leave-one-athlete-out.\n")

    if args.arch == "both":
        arches = ["lstm", "patchtst"]
    elif args.arch == "all":
        arches = ["lstm", "patchtst", "cnn1d"]
    else:
        arches = [args.arch]
    all_summaries = {}
    t_all = time.time()

    for arch in arches:
        tmp = build_phase1_model(arch, args, seq_len=cfg["window"]["length_s"])
        n_enc = sum(p.numel() for p in tmp.encoder.parameters())
        n_head = sum(p.numel() for p in tmp.head.parameters())
        print(f"--- Phase 1 : {arch.upper()} + MLPHead ({n_enc:,} params encodeur + {n_head:,} tête = {n_enc + n_head:,}) ---")

        rows, histories = [], {}
        for i, f in enumerate(folds):
            t0 = time.time()
            tr_idx, val_idx = split_train_val_by_ride(f.train_idx, gcw.groups, gcw.ride, val_frac=0.15, seed=seed + i)
            model, hist = train_one_model(arch, norm.X[tr_idx], norm.y[tr_idx], norm.X[val_idx], norm.y[val_idx],
                                          args, seed=seed + i)
            pred_norm = predict_model(model, norm.X[f.test_idx])
            pred_bpm = norm.hr.inverse(pred_norm, gcw.groups[f.test_idx])
            m = regression_metrics(gcw.y_bpm[f.test_idx], pred_bpm)
            dt = time.time() - t0
            histories[f.name] = hist
            rows.append({"modele": f"{arch}_mlp", "pli_test": f.name, **m, "epoque_stop": hist[-1]["epoch"],
                         "secondes": round(dt, 1)})
            print(f"  [{i + 1}/{len(folds)}] {f.name:38s} | n={m['n']:5d} | "
                  f"MAE={m['MAE']:5.2f} bpm | RMSE={m['RMSE']:5.2f} bpm | r={m['Pearson_r']:.3f} | "
                  f"{hist[-1]['epoch']:2d} ép. ({dt:.1f}s)")

        df_folds = pd.DataFrame(rows)
        df_folds.to_csv(out / f"phase1_{arch}_par_athlete.csv", index=False)
        plot_curves(histories, out / f"phase1_{arch}_courbes.png", arch=arch)

        summary = {
            "MAE_mean": df_folds["MAE"].mean(),
            "MAE_std": df_folds["MAE"].std(ddof=0),
            "RMSE_mean": df_folds["RMSE"].mean(),
            "RMSE_std": df_folds["RMSE"].std(ddof=0),
            "Pearson_r_mean": df_folds["Pearson_r"].mean(),
            "Pearson_r_std": df_folds["Pearson_r"].std(ddof=0),
        }
        all_summaries[arch] = summary

        ckpt_path = out / "checkpoints" / f"{arch}_encoder_phase1.pt"
        if not args.skip_full_encoder:
            print(f"\nPré-entraînement de l'encodeur final ({arch}) sur tous les athlètes GoldenCheetah …")
            all_idx = np.arange(len(gcw))
            tr_idx, val_idx = split_train_val_by_ride(all_idx, gcw.groups, gcw.ride, val_frac=0.10, seed=seed)
            full_model, full_hist = train_one_model(arch, norm.X[tr_idx], norm.y[tr_idx], norm.X[val_idx], norm.y[val_idx],
                                                    args, seed=seed)
            full_model.save_encoder(
                ckpt_path,
                extra={
                    "dataset": "ajto/GoldenCheetah" if not args.synthetic else "synthetic",
                    "n_windows": int(len(gcw)),
                    "loao_summary": {k: round(float(v), 4) for k, v in summary.items()},
                    "best_val_loss": round(min(h["val_loss"] for h in full_hist), 5),
                },
            )
            print(f"  Encodeur sauvegardé : {ckpt_path}\n")

    lines = [
        "=" * 95,
        f"PHASE 1 — Comparatif GoldenCheetah ({'SYNTHÉTIQUE' if args.synthetic else 'RÉEL'}, "
        f"leave-one-athlete-out, {len(folds)} athlètes)",
        "=" * 95,
    ]
    for arch, s in all_summaries.items():
        lines.append(
            f"  {arch.upper() + ' + MLPHead':27s}: MAE = {s['MAE_mean']:.3f} ± {s['MAE_std']:.3f} bpm | "
            f"RMSE = {s['RMSE_mean']:.3f} ± {s['RMSE_std']:.3f} bpm | "
            f"Pearson r = {s['Pearson_r_mean']:.3f} ± {s['Pearson_r_std']:.3f}"
        )

    base_csv = out / "baselines_A_fc_gc_par_athlete.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        for mname, g in bdf.groupby("modele", sort=False):
            lines.append(
                f"  Baseline {mname:18s}: MAE = {g['MAE'].mean():.3f} ± {g['MAE'].std(ddof=0):.3f} bpm | "
                f"RMSE = {g['RMSE'].mean():.3f} ± {g['RMSE'].std(ddof=0):.3f} bpm | "
                f"Pearson r = {g['Pearson_r'].mean():.3f}"
            )

    lines.append(f"Durée totale : {time.time() - t_all:.1f} s")
    lines.append("=" * 95)
    report = "\n".join(lines)
    tag = "comparatif" if len(arches) > 1 else arches[0]
    (out / f"phase1_{tag}_resume.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
