"""Boucle d'entraînement générique, partagée par tous les encodeurs (LSTM, Transformer) et les deux phases.

Protocole identique pour chaque modèle :
  * plis fournis par l'appelant (les MÊMES `splits.Fold` que les baselines) ;
  * validation pour l'arrêt précoce tirée UNIQUEMENT des indices d'entraînement du pli, par unités entières
    (une sortie GC entière, jamais des fenêtres isolées : deux fenêtres chevauchantes d'une même sortie ne
    peuvent pas être l'une en train, l'autre en validation) ; le groupe de test n'est jamais vu ;
  * AdamW, réduction du taux d'apprentissage sur plateau de la perte de validation, arrêt précoce,
    restauration des meilleurs poids ;
  * métriques dans l'unité de rapport via `to_unit`, au même format que `baselines.cross_validate`.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, fields
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from .metrics import regression_metrics
from .models import n_parameters
from .splits import Fold


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6              # époques sans amélioration de la validation avant l'arrêt
    lr_patience: int = 2           # époques sans amélioration avant de diviser le lr par 2
    grad_clip: float = 1.0
    val_frac: float = 0.15         # fraction des unités (sorties) de chaque athlète d'entraînement ; 0 = pas de validation
    loss: str = "mse"              # mse | huber
    device: str = "auto"
    seeds: list[int] = field(default_factory=lambda: [0])

    @classmethod
    def from_dict(cls, d: dict, **overrides) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"Clés inconnues dans la section train : {sorted(unknown)}")
        return cls(**{**d, **{k: v for k, v in overrides.items() if v is not None}})


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Validation interne sans fuite
# --------------------------------------------------------------------------------------
def grouped_val_split(train_idx: np.ndarray, units: np.ndarray, frac: float, rng: np.random.Generator,
                      strata: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Coupe `train_idx` en (entraînement, validation) par unités entières.

    `units[i]` : unité de la fenêtre i (ex. "athlète/sortie"). `strata[i]` (optionnel, ex. athlète) :
    on tire `frac` des unités DANS chaque strate, pour que chaque athlète d'entraînement soit représenté.
    Une strate avec une seule unité reste entièrement en entraînement.
    """
    train_idx = np.asarray(train_idx)
    if frac <= 0:
        return train_idx, train_idx[:0]
    u = np.asarray(units)[train_idx]
    s = np.zeros(u.size, int) if strata is None else np.asarray(strata)[train_idx]
    val_units = []
    for st in np.unique(s):
        cand = np.unique(u[s == st])
        if cand.size < 2:
            continue
        k = min(cand.size - 1, max(1, int(round(frac * cand.size))))
        val_units.extend(rng.choice(cand, size=k, replace=False))
    is_val = np.isin(u, np.asarray(val_units, dtype=u.dtype))
    return train_idx[~is_val], train_idx[is_val]


# --------------------------------------------------------------------------------------
# Entraînement / prédiction
# --------------------------------------------------------------------------------------
@dataclass
class FitResult:
    best_epoch: int
    best_val_loss: float
    history: list[dict]
    seconds: float


def _loss_fn(name: str) -> nn.Module:
    return {"mse": nn.MSELoss(), "huber": nn.HuberLoss()}[name]


def _to_tensor(a: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, np.float32), device=device)


@torch.no_grad()
def _eval_loss(model, X, y, loss_fn, batch_size) -> float:
    model.eval()
    total = 0.0
    for i in range(0, len(X), batch_size):
        total += loss_fn(model(X[i:i + batch_size]), y[i:i + batch_size]).item() * len(X[i:i + batch_size])
    return total / len(X)


def fit(model: nn.Module, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray | None, y_va: np.ndarray | None,
        tc: TrainConfig, device: torch.device, seed: int = 0, log: Callable[[str], None] | None = None
        ) -> FitResult:
    """Entraîne `model` en place. Sans validation (X_va vide ou None) : `tc.epochs` époques, poids finaux."""
    t0 = time.perf_counter()
    # Sur CPU, le gradient rétropropagé sur 300 pas depuis la DERNIÈRE seconde devient dénormalisé (< 1e-38) :
    # x86 traite ces nombres ~8× plus lentement. Les arrondir à 0 ne change rien aux poids. Sans effet sur GPU.
    torch.set_flush_denormal(True)
    model.to(device)
    Xt, yt = _to_tensor(X_tr, device), _to_tensor(y_tr, device)
    has_val = X_va is not None and len(X_va) > 0
    if has_val:
        Xv, yv = _to_tensor(X_va, device), _to_tensor(y_va, device)
    loss_fn = _loss_fn(tc.loss)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=tc.lr_patience)
    gen = torch.Generator().manual_seed(seed)

    best, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(1, tc.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(device)
        total = 0.0
        for i in range(0, len(perm), tc.batch_size):
            b = perm[i:i + tc.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            if tc.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            total += loss.item() * len(b)
        train_loss = total / len(Xt)
        val_loss = _eval_loss(model, Xv, yv, loss_fn, 4 * tc.batch_size) if has_val else float("nan")
        history.append({"epoque": epoch, "perte_train": train_loss, "perte_val": val_loss,
                        "lr": opt.param_groups[0]["lr"], "duree_s": time.perf_counter() - t0})
        if log:
            log(f"    époque {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  lr {opt.param_groups[0]['lr']:.1e}")
        if not has_val:
            continue
        sched.step(val_loss)
        if val_loss < best:
            best, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= tc.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best, best_epoch = float("nan"), len(history)
    return FitResult(best_epoch, best, history, time.perf_counter() - t0)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    model.eval().to(device)
    out = [model(_to_tensor(X[i:i + batch_size], device)).cpu().numpy() for i in range(0, len(X), batch_size)]
    return np.concatenate(out).astype(float) if out else np.empty(0)


# --------------------------------------------------------------------------------------
# Validation croisée (même sortie que baselines.cross_validate)
# --------------------------------------------------------------------------------------
def cross_validate_deep(name: str, build: Callable[[], nn.Module], X: np.ndarray, y: np.ndarray,
                        folds: list[Fold], tc: TrainConfig, val_units: np.ndarray,
                        val_strata: np.ndarray | None = None,
                        to_unit: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
                        log: Callable[[str], None] | None = print, verbose_epochs: bool = False
                        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Entraîne un modèle neuf par (pli, graine) et l'évalue sur le groupe de test du pli.

    Retourne (métriques par pli et graine, prédictions, historique par époque). Les colonnes
    modele, pli_test, n, MAE, RMSE, Pearson_r sont celles des baselines ; s'y ajoutent graine et ressources.
    """
    device = resolve_device(tc.device)
    rows, preds, hist = [], [], []
    for k, fold in enumerate(folds):
        for seed in tc.seeds:
            set_seed(seed)
            rng = np.random.default_rng([seed, k])
            tr, va = grouped_val_split(fold.train_idx, val_units, tc.val_frac, rng, val_strata)
            assert not np.isin(fold.test_idx, tr).any() and not np.isin(fold.test_idx, va).any()
            model = build()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if log:
                log(f"[{name}] pli {k + 1}/{len(folds)} ({fold.name}), graine {seed} : "
                    f"{len(tr)} train / {len(va)} val / {len(fold.test_idx)} test, {device}")
            res = fit(model, X[tr], y[tr], X[va], y[va], tc, device, seed, log if verbose_epochs else None)
            p, yt = predict(model, X[fold.test_idx], device), np.asarray(y[fold.test_idx], float)
            if to_unit is not None:
                p, yt = to_unit(p, fold.test_idx), to_unit(yt, fold.test_idx)
            m = regression_metrics(yt, p)
            mem = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else float("nan")
            rows.append({"modele": name, "pli_test": fold.name, **m, "graine": seed,
                         "epoque_retenue": res.best_epoch, "epoques": len(res.history),
                         "perte_val": res.best_val_loss, "duree_s": res.seconds,
                         "n_params": n_parameters(model), "memoire_gpu_mo": mem})
            preds.append(pd.DataFrame({"modele": name, "pli_test": fold.name, "idx": fold.test_idx,
                                       "y_true": yt, "y_pred": p, "graine": seed}))
            hist.append(pd.DataFrame(res.history).assign(modele=name, pli_test=fold.name, graine=seed))
            if log:
                log(f"    -> MAE {m['MAE']:.3f}  RMSE {m['RMSE']:.3f}  r {m['Pearson_r']:.3f}  "
                    f"(époque {res.best_epoch}/{len(res.history)}, {res.seconds:.0f} s)")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), pd.concat(hist, ignore_index=True)


def average_seeds(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Moyenne des graines par (modèle, pli) : une ligne par pli, comparable aux baselines.

    L'écart-type de `summarize` reste ainsi un écart-type ENTRE athlètes, pas entre graines.
    """
    cols = ["n", "MAE", "RMSE", "Pearson_r"]
    return per_fold.groupby(["modele", "pli_test"], sort=False, as_index=False)[cols].mean()
