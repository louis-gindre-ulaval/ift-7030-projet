"""
Étape 2 — Phase 2 : comparer les têtes de régression du lactate sur un encodeur pré-entraîné GELÉ
================================================================================================

Script autonome PyTorch (Colab/CUDA si disponible). Il compare trois têtes branchées sur le même encodeur :
    * "mlp"         : MLP robuste (pooling moyenne+max -> [Linear, BatchNorm, ReLU, Dropout] x2 -> Linear)
    * "lstm"        : LSTM bidirectionnel sur la séquence de tokens de l'encodeur
    * "transformer" : jeton [CLS] + encodeur Transformer (attention) sur la séquence de tokens
et deux références non profondes, indispensables pour interpréter les chiffres :
    * "moyenne"     : prédit la moyenne du lactate d'entraînement
    * "ridge"       : régression ridge sur les embeddings poolés (= « linear probe »)

Protocole (pourquoi il est fait ainsi)
--------------------------------------
* Kaggle [La] = ~134 VRAIES mesures (une par minute) sur 3 séances d'un seul sujet. On évalue donc en
  leave-one-session-out : on entraîne sur 2 séances, on teste sur la 3e. Un découpage aléatoire des fenêtres
  serait une fuite (les fenêtres voisines partagent 240 s sur 300).
* Pas de sélection d'époque sur la séance de test (ce serait encore une fuite) : nombre d'époques fixe.
* Encodeur gelé => ses sorties sont calculées UNE fois par pli puis mises en cache : seules les têtes
  s'entraînent, ce qui rend la comparaison rapide (quelques secondes par tête sur GPU).
* Plusieurs graines (--seeds) : avec ~45 points de test par pli, l'écart entre deux têtes peut être du bruit.
* MAE et RMSE sont rapportées en mmol/L (on dé-standardise les prédictions).

Utilisation
-----------
    python validation/etape2_tetes_lactate.py                                  # données simulées + encodeur aléatoire
    python validation/etape2_tetes_lactate.py --kaggle-dir data/raw/kaggle \
        --encoder-ckpt checkpoints/encodeur_phase1.pt                          # vraies données + encodeur Phase 1
    python validation/etape2_tetes_lactate.py --finetune ...                   # dégèle l'encodeur (fine-tuning)

    ATTENTION : sans --encoder-ckpt, l'encodeur est initialisé ALÉATOIREMENT. Les chiffres valident alors le
    pipeline, pas le transfert. Remplacez `PowerEncoder` par votre encodeur de Phase 1 (LSTM ou Transformer) :
    il doit seulement renvoyer une séquence (B, T, D) et exposer l'attribut `d_model`.
"""

from __future__ import annotations

import argparse
import copy
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from torch.utils.data import DataLoader, TensorDataset

WIN = 300
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"            # précision mixte uniquement sur GPU
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True  # entrées de taille fixe -> cuDNN choisit les noyaux les plus rapides


# =============================================================================================
# 1. Données : fenêtres de 300 s de puissance -> lactate (mmol/L) mesuré à la fin de la fenêtre
# =============================================================================================
def simulate_kaggle_lactate(rng, n_sessions: int = 3, cp: float = 230.0):
    """Séances incrémentales simulées + cinétique de lactate simplifiée (production au-dessus du seuil,
    élimination exponentielle). Sert uniquement à tester le code."""
    X, y, g = [], [], []
    for s in range(n_sessions):
        parts = [np.full(600, 100.0)]
        for k in range(int(rng.integers(8, 12))):
            parts.append(np.full(180, 120 + 25 * k + rng.normal(0, 5)))
            if k % 3 == 2:
                parts.append(np.zeros(60))
        parts.append(np.full(600, 60.0))
        p = np.clip(np.concatenate(parts) + rng.normal(0, 12, sum(map(len, parts))), 0, None)
        lac = np.empty(len(p)); L = 1.0
        for t, pt in enumerate(p):  # dL/dt = production(p) - élimination(L) ; plateau ~8 mmol/L au max
            L += 0.003 * np.exp((pt - cp) / 60.0) - 0.006 * (L - 1.0)
            lac[t] = L
        for end in range(WIN, len(p) + 1, 60):  # une mesure par minute
            X.append(p[end - WIN:end]); y.append(lac[end - 1] + rng.normal(0, 0.15)); g.append(f"seance{s}")
    return np.stack(X).astype(np.float32), np.array(y, np.float32), np.array(g)


def _find_col(cols, pattern):
    for c in cols:
        if re.search(pattern, str(c), re.I):
            return c
    raise KeyError(f"Colonne /{pattern}/ introuvable parmi {list(cols)}")


def load_kaggle_lactate(kaggle_dir: str):
    """Garde seulement les VRAIES mesures (t multiple de 60 s) ; le reste du fichier est interpolé."""
    X, y, g = [], [], []
    for f in sorted(Path(kaggle_dir).glob("*.csv")):
        df = pd.read_csv(f)
        t = df[_find_col(df.columns, r"time|sec")].to_numpy(float)
        grid = np.arange(t.min(), t.max() + 1)
        p = np.interp(grid, t, df[_find_col(df.columns, r"power|watt")].to_numpy(float))
        la = np.interp(grid, t, df[_find_col(df.columns, r"lact|\[la\]")].to_numpy(float))
        t0 = int(t.min())
        for end in range(60, len(p) + t0 + 1, 60):
            i = end - t0
            if i >= WIN and i <= len(p):
                X.append(p[i - WIN:i]); y.append(la[i - 1]); g.append(f.stem)
    return np.stack(X).astype(np.float32), np.array(y, np.float32), np.array(g)


def load_npz(path: str):
    d = np.load(path, allow_pickle=True)
    return d["X"].astype(np.float32), d["y"].astype(np.float32), np.asarray(d["groups"]).astype(str)


# =============================================================================================
# 2. Encodeur (à remplacer par celui de la Phase 1)
# =============================================================================================
class PowerEncoder(nn.Module):
    """Encodeur de démonstration : patchs de 10 s -> 30 tokens de dimension d_model.

    Interface attendue par les têtes : forward(x: (B, 300)) -> (B, T, d_model).
    """

    def __init__(self, d_model: int = 64, patch: int = 10):
        super().__init__()
        self.d_model = d_model
        self.patch = nn.Conv1d(1, d_model, kernel_size=patch, stride=patch)          # (B, D, 30)
        self.mix = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1), nn.GELU(),
            nn.Conv1d(d_model, d_model, 3, padding=1), nn.GELU(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch(x.unsqueeze(1))
        h = h + self.mix(h)                       # connexion résiduelle
        return self.norm(h.transpose(1, 2))       # (B, T, D)


def load_encoder(ckpt: str | None, d_model: int) -> nn.Module:
    enc = PowerEncoder(d_model)
    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        state = state.get("encoder", state.get("state_dict", state))  # formats de checkpoint courants
        missing, unexpected = enc.load_state_dict(state, strict=False)
        print(f"Encodeur chargé depuis {ckpt} (clés manquantes : {len(missing)}, inattendues : {len(unexpected)})")
        if missing:
            print("  ATTENTION : poids manquants -> une partie de l'encodeur reste aléatoire :", missing[:5])
    else:
        print("ATTENTION : aucun --encoder-ckpt -> encodeur ALÉATOIRE (test du pipeline uniquement).")
    return enc.to(DEVICE)


# =============================================================================================
# 3. Têtes de régression — toutes : (B, T, D) -> (B,)
# =============================================================================================
class MLPHead(nn.Module):
    """Pooling moyenne + max sur le temps, puis MLP [Linear -> BatchNorm -> ReLU -> Dropout] x 2."""

    def __init__(self, d_model: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([z.mean(1), z.amax(1)], dim=1)
        return self.net(pooled).squeeze(-1)


class LSTMHead(nn.Module):
    """LSTM bidirectionnel : lit la séquence de tokens ; on concatène les derniers états avant/arrière."""

    def __init__(self, d_model: int, hidden: int = 64, num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(d_model, hidden, num_layers=num_layers, batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(z)                    # h : (num_layers * 2, B, hidden)
        last = torch.cat([h[-2], h[-1]], dim=1)     # dernière couche, sens avant + arrière
        return self.out(last).squeeze(-1)


class TransformerHead(nn.Module):
    """Jeton [CLS] + positions apprises + encodeur Transformer ; on régresse depuis la sortie du [CLS]."""

    def __init__(self, d_model: int, n_tokens: int, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.cls.expand(len(z), -1, -1), z], dim=1) + self.pos[:, : z.shape[1] + 1]
        return self.out(self.encoder(h)[:, 0]).squeeze(-1)


def build_head(name: str, d_model: int, n_tokens: int) -> nn.Module:
    """Registre des têtes : ajouter une nouvelle tête = ajouter une ligne ici."""
    heads = {
        "mlp": lambda: MLPHead(d_model),
        "lstm": lambda: LSTMHead(d_model),
        "transformer": lambda: TransformerHead(d_model, n_tokens),
    }
    return heads[name]()


class LactateRegressor(nn.Module):
    """Encodeur (gelé ou non) + tête. Utilisé pour le fine-tuning de bout en bout (--finetune)."""

    def __init__(self, encoder: nn.Module, head: nn.Module, freeze_encoder: bool = True):
        super().__init__()
        self.encoder, self.head, self.frozen = encoder, head, freeze_encoder
        for p in self.encoder.parameters():
            p.requires_grad = not freeze_encoder

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()  # encodeur gelé : pas de dropout ni de mise à jour des stats BatchNorm
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(not self.frozen and self.training):
            z = self.encoder(x)
        return self.head(z)


@torch.no_grad()
def encode(encoder: nn.Module, X: torch.Tensor, batch: int = 512) -> torch.Tensor:
    """Sorties de l'encodeur gelé, calculées une seule fois (cache)."""
    encoder.eval()
    return torch.cat([encoder(X[i:i + batch]) for i in range(0, len(X), batch)]).float()


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# =============================================================================================
# 4. Entraînement et évaluation
# =============================================================================================
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean()))}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, y_mean: float, y_std: float):
    """Prédictions dé-standardisées (mmol/L) + MAE / RMSE."""
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        with torch.autocast(DEVICE.type, enabled=USE_AMP):
            out = model(xb)
        preds.append(out.float().cpu()); trues.append(yb.cpu())
    p = torch.cat(preds).numpy() * y_std + y_mean
    t = torch.cat(trues).numpy() * y_std + y_mean
    return p, regression_metrics(t, p)


def training_loop(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader | None,
                  y_mean: float, y_std: float, epochs: int = 150, lr: float = 1e-3,
                  weight_decay: float = 1e-2, encoder_lr: float | None = None, verbose: bool = False):
    """Entraîne `model` (cible standardisée, perte de Huber) et suit MAE / RMSE en mmol/L.

    - AdamW + schéma OneCycle, écrêtage du gradient, précision mixte sur GPU.
    - `val_loader` sert uniquement au SUIVI (historique) ; on ne choisit PAS l'époque dessus, car dans le
      protocole leave-one-session-out ce serait la séance de test.
    - `encoder_lr` : taux plus faible pour l'encodeur en fine-tuning (évite d'écraser le pré-entraînement).
    Retourne l'historique (liste de dicts par époque).
    """
    model.to(DEVICE)
    if encoder_lr is not None and hasattr(model, "encoder"):
        groups = [{"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": encoder_lr},
                  {"params": model.head.parameters(), "lr": lr}]
        max_lr = [encoder_lr, lr]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
        max_lr = lr
    opt = torch.optim.AdamW(groups, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs,
                                                steps_per_epoch=len(train_loader))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    loss_fn = nn.HuberLoss(delta=1.0)  # robuste aux mesures de lactate aberrantes

    history = []
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=USE_AMP):
                loss = loss_fn(model(xb).float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.detach() * len(xb); n += len(xb)   # pas de .item() par lot : évite une synchro GPU
        rec = {"epoch": ep, "train_loss": float(tot) / n}
        if val_loader is not None and (ep % 10 == 0 or ep == epochs):
            _, m = evaluate(model, val_loader, y_mean, y_std)
            rec.update({f"val_{k}": v for k, v in m.items()})
            if verbose:
                print(f"    époque {ep:4d} | perte {rec['train_loss']:.4f} | MAE {m['MAE']:.3f} | RMSE {m['RMSE']:.3f}")
        history.append(rec)
    return history


# =============================================================================================
# 5. Comparaison leave-one-session-out
# =============================================================================================
class GPUBatches:
    """Itérateur de mini-lots pour des tenseurs déjà sur le device.

    Les données Kaggle tiennent entièrement en mémoire GPU : un DataLoader classique indexerait les
    échantillons un par un puis les empilerait (très lent). Ici, un lot = une seule indexation vectorisée.
    drop_last évite un lot de taille 1, qui fait planter BatchNorm en entraînement.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch: int, shuffle: bool, drop_last: bool):
        self.x, self.y, self.batch, self.shuffle = x, y, batch, shuffle
        self.drop_last = drop_last and len(x) > batch

    def __len__(self):
        n = len(self.x)
        return n // self.batch if self.drop_last else -(-n // self.batch)

    def __iter__(self):
        idx = torch.randperm(len(self.x), device=self.x.device) if self.shuffle else \
            torch.arange(len(self.x), device=self.x.device)
        for k in range(len(self)):
            i = idx[k * self.batch:(k + 1) * self.batch]
            yield self.x[i], self.y[i]


def make_loader(x: torch.Tensor, y: torch.Tensor, batch: int, train: bool) -> GPUBatches:
    # Pour de gros jeux qui ne tiennent pas sur le GPU, remplacer par
    # DataLoader(TensorDataset(x_cpu, y_cpu), batch, shuffle=train, pin_memory=True, num_workers=2).
    return GPUBatches(x, y, batch, shuffle=train, drop_last=train)


def run_comparison(X, y, groups, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    encoder0 = load_encoder(args.encoder_ckpt, args.d_model)
    n_tokens = encoder0(torch.zeros(1, WIN, device=DEVICE)).shape[1]
    fold_rows, pred_rows = [], []

    for test_g in np.unique(groups):
        tr, te = groups != test_g, groups == test_g
        # Normalisation de la puissance avec les séances d'ENTRAÎNEMENT seulement (P90 des moyennes de fenêtre)
        p_ref = float(np.percentile(X[tr].mean(1), 90))
        y_mean, y_std = float(y[tr].mean()), float(y[tr].std() + 1e-6)
        Xtr = torch.as_tensor(X[tr] / p_ref, device=DEVICE); Xte = torch.as_tensor(X[te] / p_ref, device=DEVICE)
        ytr = torch.as_tensor((y[tr] - y_mean) / y_std, device=DEVICE)
        yte = torch.as_tensor((y[te] - y_mean) / y_std, device=DEVICE)
        print(f"\nPli test = {test_g} : {tr.sum()} fenêtres d'entraînement, {te.sum()} de test")

        def record(name, seed, pred, n_par, secs):
            m = regression_metrics(y[te], pred)
            fold_rows.append({"tete": name, "graine": seed, "pli_test": test_g, **m, "n_params": n_par,
                              "secondes": round(secs, 1)})
            pred_rows.extend({"tete": name, "graine": seed, "pli_test": test_g, "y_vrai": a, "y_pred": b}
                             for a, b in zip(y[te], pred))
            print(f"  {name:12s} graine {seed} : MAE {m['MAE']:.3f}  RMSE {m['RMSE']:.3f} mmol/L")

        # --- Références non profondes ---
        record("moyenne", 0, np.full(te.sum(), y_mean), 0, 0.0)
        Ztr, Zte = encode(encoder0, Xtr), encode(encoder0, Xte)
        pool = lambda Z: torch.cat([Z.mean(1), Z.amax(1)], 1).cpu().numpy()
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(pool(Ztr), y[tr])
        record("ridge", 0, ridge.predict(pool(Zte)), 0, 0.0)

        # --- Têtes neuronales ---
        for name in args.heads:
            for seed in args.seeds:
                torch.manual_seed(seed); np.random.seed(seed)
                t0 = time.time()
                head = build_head(name, encoder0.d_model, n_tokens)
                if args.finetune:   # encodeur entraînable : copie fraîche à chaque essai
                    model = LactateRegressor(copy.deepcopy(encoder0), head, freeze_encoder=False)
                    tr_l, te_l = make_loader(Xtr, ytr, args.batch, True), make_loader(Xte, yte, 256, False)
                    enc_lr = args.lr / 10
                else:               # encodeur gelé : on entraîne la tête sur les embeddings en cache
                    model = head
                    tr_l, te_l = make_loader(Ztr, ytr, args.batch, True), make_loader(Zte, yte, 256, False)
                    enc_lr = None
                training_loop(model, tr_l, te_l, y_mean, y_std, epochs=args.epochs, lr=args.lr,
                              weight_decay=args.wd, encoder_lr=enc_lr, verbose=args.verbose)
                pred, _ = evaluate(model, te_l, y_mean, y_std)
                record(name, seed, pred, n_params(model), time.time() - t0)

    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows)


def summarize(folds: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """MAE / RMSE globales (toutes les prédictions de test regroupées, moyennées sur les graines)
    + variabilité entre graines et entre plis."""
    rows = []
    for name, g in preds.groupby("tete", sort=False):
        per_seed = [regression_metrics(s.y_vrai.to_numpy(), s.y_pred.to_numpy()) for _, s in g.groupby("graine")]
        f = folds[folds.tete == name]
        rows.append({"tete": name,
                     "MAE": np.mean([m["MAE"] for m in per_seed]),
                     "MAE_std_graines": np.std([m["MAE"] for m in per_seed]),
                     "RMSE": np.mean([m["RMSE"] for m in per_seed]),
                     "RMSE_std_graines": np.std([m["RMSE"] for m in per_seed]),
                     "MAE_pire_pli": f.groupby("pli_test").MAE.mean().max(),
                     "n_params": int(f.n_params.iloc[0])})
    tab = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    base = tab.loc[tab.tete == "moyenne", "MAE"].item()
    tab["gain_vs_moyenne_%"] = 100 * (1 - tab.MAE / base)
    return tab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle-dir"); ap.add_argument("--npz", help=".npz avec X (N,300), y (N,), groups (N,)")
    ap.add_argument("--encoder-ckpt"); ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--heads", nargs="+", default=["mlp", "lstm", "transformer"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--finetune", action="store_true", help="dégèle l'encodeur (lr encodeur = lr/10)")
    ap.add_argument("--verbose", action="store_true"); ap.add_argument("--out", default="results/validation")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"Device : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    if args.npz:
        X, y, groups = load_npz(args.npz)
    elif args.kaggle_dir:
        X, y, groups = load_kaggle_lactate(args.kaggle_dir)
    else:
        print("ATTENTION : données SIMULÉES (test du pipeline uniquement).")
        X, y, groups = simulate_kaggle_lactate(np.random.default_rng(0))
    print(f"{len(X)} fenêtres, séances : {dict(zip(*np.unique(groups, return_counts=True)))}, "
          f"lactate {y.min():.2f}–{y.max():.2f} mmol/L")

    folds, preds = run_comparison(X, y, groups, args)
    tab = summarize(folds, preds)
    mode = "fine-tuning" if args.finetune else "encodeur gelé"
    folds.to_csv(out / "etape2_par_pli.csv", index=False)
    preds.to_csv(out / "etape2_predictions.csv", index=False)
    tab.round(3).to_csv(out / "etape2_resume.csv", index=False)

    sep = "=" * 100
    best = tab[~tab.tete.isin(["moyenne", "ridge"])].iloc[0]
    ridge = tab[tab.tete == "ridge"].iloc[0]
    text = "\n".join([
        sep, f"ÉTAPE 2 — Têtes de régression du lactate ({mode}, leave-one-session-out, graines {args.seeds})", sep,
        tab.round(3).to_string(index=False), "",
        f"Meilleure tête neuronale : {best.tete} (MAE {best.MAE:.3f} ± {best.MAE_std_graines:.3f} mmol/L).",
        ("  Elle bat la ridge sur embeddings." if best.MAE < ridge.MAE else
         "  Elle NE bat PAS la ridge sur embeddings : une tête complexe n'apporte rien ici."),
        "  Un écart entre têtes inférieur à ~2 écarts-types entre graines n'est pas concluant.",
        f"Fichiers : {out / 'etape2_resume.csv'}, etape2_par_pli.csv, etape2_predictions.csv", sep])
    (out / f"etape2_rapport{'_finetune' if args.finetune else ''}.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
