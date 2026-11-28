"""
Étape 1 — Les données source (GoldenCheetah) et cible (Kaggle Cycling [La]) sont-elles compatibles ?
=====================================================================================================

Script autonome (PyTorch + scikit-learn). Il :
  1. charge les fenêtres de 300 s de puissance (1 Hz) des deux jeux, OU les simule si aucun chemin n'est donné ;
  2. aplatit chaque fenêtre en un vecteur de 300 valeurs ;
  3. calcule la similarité cosinus (sur GPU si disponible) :
        - intra-dataset : GoldenCheetah vs GoldenCheetah, Kaggle vs Kaggle
        - inter-dataset : GoldenCheetah vs Kaggle
        - RÉFÉRENCE     : un athlète GC vs les AUTRES athlètes GC (ce qu'on considère déjà « transférable »)
  4. complète par un classifieur de domaine (AUC) et produit un rapport texte + figure + CSV.

Deux pièges que le script évite volontairement
----------------------------------------------
* En watts bruts, toutes les valeurs sont >= 0 : le cosinus entre deux fenêtres quelconques est donc
  mécaniquement élevé (souvent > 0,7). On rapporte aussi la version « forme » (chaque fenêtre centrée-réduite),
  qui ne compare que la dynamique du signal.
* Des fenêtres qui se chevauchent (même sortie décalée de 60 s) sont presque identiques. Pour le plus proche
  voisin intra-GC, on interdit donc un voisin issu de la même sortie.

Critère de décision (honnête : le verdict peut être négatif)
------------------------------------------------------------
Kaggle est « aussi transférable qu'un nouvel athlète GC » si la similarité au plus proche voisin
Kaggle -> GC est au moins égale à celle d'un athlète GC -> autres athlètes GC (marge de tolérance `--tol`).
C'est exactement la situation de la Phase 1 (leave-one-athlete-out) : si l'encodeur généralise à un athlète
jamais vu, il devrait généraliser à des fenêtres Kaggle qui ne sont pas plus éloignées.

Utilisation
-----------
    python validation/etape1_compatibilite.py                       # données simulées (test du pipeline)
    python validation/etape1_compatibilite.py \
        --gc-dir data/raw/goldencheetah --kaggle-dir data/raw/kaggle   # vraies données

    ATTENTION : sur données simulées, le verdict ne prouve RIEN sur vos vrais jeux ; il valide seulement le code.

Formats acceptés
----------------
* --gc-dir     : fichiers .parquet avec colonnes athlete_id, source_file, secs, power  (HF ajto/GoldenCheetah)
* --kaggle-dir : fichiers CSV avec une colonne de temps (time/sec), une colonne power et une colonne lactate
* ou bien --gc-npz / --kaggle-npz : fichiers .npz contenant X (N, 300) et, pour GC, athlete (N,) et ride (N,)
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WIN = 300  # longueur d'une fenêtre (s)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================================
# 1. Données
# =============================================================================================
@dataclass
class Windows:
    X: np.ndarray        # (N, 300) puissance en watts
    athlete: np.ndarray  # (N,) identifiant d'athlète (ou de séance pour Kaggle)
    ride: np.ndarray     # (N,) identifiant de sortie (pour exclure les voisins de la même sortie)


def sliding_windows(p: np.ndarray, length: int = WIN, stride: int = 60) -> np.ndarray:
    """Découpe un signal 1 Hz en fenêtres de `length` s avec un pas de `stride` s."""
    if len(p) < length:
        return np.empty((0, length))
    idx = np.arange(0, len(p) - length + 1, stride)[:, None] + np.arange(length)[None, :]
    return p[idx]


# ---------- Simulation (sert à tester le pipeline sans télécharger les données) ----------
def _simulate_ride(rng, n_sec: int, ftp: float, zero_frac: float) -> np.ndarray:
    """Sortie vélo plausible : succession de blocs d'intensité (% de FTP) + bruit AR(1) + roue libre."""
    zones = np.array([0.50, 0.65, 0.75, 0.88, 1.00, 1.15, 1.40])
    probs = np.array([0.15, 0.30, 0.20, 0.15, 0.10, 0.07, 0.03])
    out, t = [], 0
    while t < n_sec:
        d = int(rng.integers(30, 600))
        out.append(np.full(d, ftp * rng.choice(zones, p=probs)))
        t += d
    p = np.concatenate(out)[:n_sec]
    noise = np.zeros(n_sec)
    for i in range(1, n_sec):  # bruit autocorrélé (variations de pédalage)
        noise[i] = 0.9 * noise[i - 1] + rng.normal(0, 0.06 * ftp)
    p = np.clip(p + noise, 0, None)
    p[rng.random(n_sec) < zero_frac] = 0.0  # roue libre
    return p


def simulate_goldencheetah(rng, n_athletes: int = 9, rides_per_athlete: int = 12) -> Windows:
    X, ath, ride = [], [], []
    for a in range(n_athletes):
        ftp = rng.normal(250, 40)
        for r in range(rides_per_athlete):
            w = sliding_windows(_simulate_ride(rng, int(rng.integers(3600, 3 * 3600)), ftp, 0.05))
            X.append(w); ath += [f"gc{a}"] * len(w); ride += [f"gc{a}/r{r}"] * len(w)
    return Windows(np.vstack(X), np.array(ath), np.array(ride))


def simulate_kaggle(rng, n_sessions: int = 3) -> Windows:
    """Un seul sujet, test incrémental (paliers de 3 min, +25 W) entrecoupé de récupérations à 0 W."""
    X, ses = [], []
    for s in range(n_sessions):
        parts = [np.full(600, 100.0)]  # échauffement
        for k in range(int(rng.integers(8, 12))):
            parts.append(np.full(180, 120 + 25 * k))
            if k % 3 == 2:
                parts.append(np.zeros(60))  # pause (prélèvement)
        parts.append(np.full(600, 60.0))  # retour au calme
        p = np.concatenate(parts)
        p = np.clip(p + rng.normal(0, 12, len(p)), 0, None) * (p > 0)
        w = sliding_windows(p)  # une fenêtre par minute (= un prélèvement de lactate)
        X.append(w); ses += [f"kg{s}"] * len(w)
    ses = np.array(ses)
    return Windows(np.vstack(X), ses, ses)


# ---------- Chargement des vraies données ----------
def load_goldencheetah(gc_dir: str, stride: int = 60, max_zero_frac: float = 0.5) -> Windows:
    import pyarrow.parquet as pq
    X, ath, ride = [], [], []
    for f in sorted(Path(gc_dir).rglob("*.parquet")):
        names = set(pq.read_schema(f).names)
        if not {"athlete_id", "source_file", "secs", "power"} <= names:
            continue
        df = pq.read_table(f, columns=["athlete_id", "source_file", "secs", "power"]).to_pandas()
        for (a, src), g in df.groupby(["athlete_id", "source_file"], sort=False):
            g = g.sort_values("secs")
            secs = g["secs"].to_numpy().astype(int)
            grid = np.arange(secs.min(), secs.max() + 1)                    # grille 1 Hz régulière
            p = pd.Series(g["power"].to_numpy(float), index=secs).groupby(level=0).mean()
            p = p.reindex(grid).interpolate(limit=5).fillna(0).clip(0, 2000).to_numpy()
            w = sliding_windows(p, WIN, stride)
            w = w[(w == 0).mean(1) <= max_zero_frac]                       # retire les arrêts prolongés
            if len(w):
                X.append(w); ath += [str(a)] * len(w); ride += [f"{a}/{src}"] * len(w)
    if not X:
        raise FileNotFoundError(f"Aucun parquet GoldenCheetah exploitable dans {gc_dir}")
    return Windows(np.vstack(X), np.array(ath), np.array(ride))


def _find_col(cols, pattern):
    for c in cols:
        if re.search(pattern, str(c), re.I):
            return c
    raise KeyError(f"Colonne /{pattern}/ introuvable parmi {list(cols)}")


def load_kaggle(kaggle_dir: str) -> Windows:
    """Une fenêtre de 300 s se terminant à chaque vraie mesure de lactate (une par minute : t = 60, 120, ...)."""
    X, ses = [], []
    for f in sorted(Path(kaggle_dir).glob("*.csv")):
        df = pd.read_csv(f)
        t = df[_find_col(df.columns, r"time|sec")].to_numpy(float)
        p = df[_find_col(df.columns, r"power|watt")].to_numpy(float)
        p = np.interp(np.arange(t.min(), t.max() + 1), t, p)
        t0 = int(t.min())
        ends = [e for e in range(60, len(p) + 1, 60) if e - t0 >= WIN]
        w = np.stack([p[e - t0 - WIN:e - t0] for e in ends]) if ends else np.empty((0, WIN))
        X.append(w); ses += [f.stem] * len(w)
    if not X:
        raise FileNotFoundError(f"Aucun CSV dans {kaggle_dir}")
    ses = np.array(ses)
    return Windows(np.vstack(X), ses, ses)


def load_npz(path: str) -> Windows:
    d = np.load(path, allow_pickle=True)
    n = len(d["X"])
    ath = d["athlete"] if "athlete" in d else np.zeros(n, dtype=str)
    ride = d["ride"] if "ride" in d else np.arange(n).astype(str)
    return Windows(d["X"].astype(float), np.asarray(ath).astype(str), np.asarray(ride).astype(str))


def subsample(w: Windows, n_max: int, rng) -> Windows:
    if len(w.X) <= n_max:
        return w
    i = rng.choice(len(w.X), n_max, replace=False)
    return Windows(w.X[i], w.athlete[i], w.ride[i])


def filter_zero_frac(w: Windows, max_zero_frac: float) -> Windows:
    """Ne conserve que les fenêtres ayant au plus `max_zero_frac` de valeurs nulles (repos)."""
    keep = (w.X == 0).mean(1) <= max_zero_frac
    return Windows(w.X[keep], w.athlete[keep], w.ride[keep])


def normalize_p90(w: Windows, single_subject: bool = False) -> Windows:
    """Divise la puissance par le 90e centile de la puissance moyenne des fenêtres (≈ FTP de l'athlète).

    Aligne les niveaux de puissance entre cyclistes (identique à la normalisation de Phase 1).
    Pour Kaggle (3 séances d'un seul sujet), `single_subject=True` calcule un seul P90 commun.
    """
    X = w.X.astype(float).copy()
    if single_subject:
        active = (X == 0).mean(1) <= 0.5
        ref = float(np.percentile(X[active].mean(1), 90)) if active.any() else float(np.percentile(X.mean(1), 90))
        X /= ref if ref > 0 else 1.0
    else:
        for a in np.unique(w.athlete):
            m = w.athlete == a
            active = m & ((X == 0).mean(1) <= 0.5)
            ref = float(np.percentile(X[active].mean(1), 90)) if active.any() else float(np.percentile(X[m].mean(1), 90))
            X[m] /= ref if ref > 0 else 1.0
    return Windows(X, w.athlete, w.ride)


# =============================================================================================
# 2. Similarité cosinus (PyTorch, GPU si disponible)
# =============================================================================================
def to_unit(X: np.ndarray, shape_only: bool) -> torch.Tensor:
    """Aplatit les fenêtres en vecteurs (N, 300) puis les ramène à norme 1.

    shape_only=True : centrage-réduction par fenêtre AVANT la normalisation -> on compare la forme du
    signal, indépendamment du niveau de puissance (et sans le biais « toutes les valeurs sont positives »).
    """
    t = torch.as_tensor(X.reshape(len(X), -1), dtype=torch.float32, device=DEVICE)
    if shape_only:
        t = (t - t.mean(1, keepdim=True)) / t.std(1, keepdim=True).clamp_min(1e-6)
    return F.normalize(t, dim=1)


def _groups_to_codes(*arrays):
    """Encode des étiquettes texte en entiers communs à plusieurs tableaux (pour les masques sur GPU)."""
    _, codes = np.unique(np.concatenate(arrays), return_inverse=True)
    out, k = [], 0
    for a in arrays:
        out.append(torch.as_tensor(codes[k:k + len(a)], device=DEVICE)); k += len(a)
    return out


def mean_pairwise(A: torch.Tensor, B: torch.Tensor | None = None) -> np.ndarray:
    """Cosinus de toutes les paires A×B (ou A×A sans la diagonale)."""
    S = A @ (A if B is None else B).T
    if B is None:
        S = S[~torch.eye(len(A), dtype=torch.bool, device=DEVICE)]
    return S.flatten().cpu().numpy()


def nearest_neighbour(Q: torch.Tensor, R: torch.Tensor, forbid: torch.Tensor | None = None,
                      chunk: int = 2048) -> np.ndarray:
    """Pour chaque requête, cosinus avec sa fenêtre de référence la plus proche.

    forbid : masque booléen (len(Q), len(R)) des voisins interdits (même sortie / même athlète).
    Calcul par blocs pour limiter la mémoire GPU.
    """
    best = []
    for i in range(0, len(Q), chunk):
        S = Q[i:i + chunk] @ R.T
        if forbid is not None:
            S = S.masked_fill(forbid[i:i + chunk], -2.0)
        best.append(S.max(1).values)
    return torch.cat(best).cpu().numpy()


def cosine_report(gc: Windows, kg: Windows) -> pd.DataFrame:
    ride_gc, ride_kg = _groups_to_codes(gc.ride, kg.ride)
    ath_gc, = _groups_to_codes(gc.athlete)
    same_ride = ride_gc[:, None] == ride_gc[None, :]
    same_ath = ath_gc[:, None] == ath_gc[None, :]
    same_ride_kg = ride_kg[:, None] == ride_kg[None, :]

    rows = []
    for rep, shape_only in [("watts bruts", False), ("forme (z-norm.)", True)]:
        A, B = to_unit(gc.X, shape_only), to_unit(kg.X, shape_only)
        tests = {
            ("moyenne paires", "intra GC"): mean_pairwise(A),
            ("moyenne paires", "intra Kaggle"): mean_pairwise(B),
            ("moyenne paires", "inter GC vs Kaggle"): mean_pairwise(A, B),
            ("plus proche voisin", "GC -> GC (autre sortie)"): nearest_neighbour(A, A, same_ride),
            ("plus proche voisin", "GC -> GC (autre athlète) [RÉFÉRENCE]"): nearest_neighbour(A, A, same_ath),
            ("plus proche voisin", "Kaggle -> Kaggle (autre séance)"): nearest_neighbour(B, B, same_ride_kg),
            ("plus proche voisin", "Kaggle -> GC [INTER]"): nearest_neighbour(B, A),
        }
        for (stat, comp), v in tests.items():
            rows.append({"representation": rep, "statistique": stat, "comparaison": comp,
                         "moyenne": v.mean(), "ecart_type": v.std(), "mediane": np.median(v),
                         "p10": np.percentile(v, 10)})
    return pd.DataFrame(rows)


# =============================================================================================
# 3. Indicateurs complémentaires
# =============================================================================================
def window_features(X: np.ndarray) -> np.ndarray:
    """Résumé physiologique d'une fenêtre : niveau, variabilité, fin de fenêtre, pente, repos."""
    t = np.arange(X.shape[1]) - X.shape[1] / 2
    return np.column_stack([
        X.mean(1), X.std(1), X.max(1), np.percentile(X, 90, axis=1),
        X[:, -60:].mean(1), (X * t).sum(1) / (t ** 2).sum(), (X == 0).mean(1),
    ])


def domain_auc(gc: Windows, kg: Windows, seed: int = 0) -> float:
    """AUC d'un classifieur qui devine le jeu d'origine. 0,5 = indiscernables ; 1 = séparés parfaitement."""
    Fx = np.vstack([window_features(gc.X), window_features(kg.X)])
    y = np.r_[np.zeros(len(gc.X)), np.ones(len(kg.X))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    proba = cross_val_predict(clf, Fx, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def coverage(gc: Windows, kg: Windows) -> float:
    """Part des fenêtres Kaggle dont (puissance moyenne, écart-type) tombe dans l'enveloppe P1–P99 de GC."""
    fg, fk = window_features(gc.X)[:, :2], window_features(kg.X)[:, :2]
    lo, hi = np.percentile(fg, 1, axis=0), np.percentile(fg, 99, axis=0)
    return float(((fk >= lo) & (fk <= hi)).all(1).mean())


# =============================================================================================
# 4. Rapport
# =============================================================================================
def extract_summary(tab: pd.DataFrame, auc: float, cov: float, tol: float) -> dict:
    def get(rep, comp, col="moyenne"):
        return float(tab[(tab.representation == rep) & (tab.comparaison == comp)][col].item())

    raw_ref = get("watts bruts", "GC -> GC (autre athlète) [RÉFÉRENCE]")
    raw_inter = get("watts bruts", "Kaggle -> GC [INTER]")
    raw_med = get("watts bruts", "Kaggle -> GC [INTER]", "mediane")
    shp_ref = get("forme (z-norm.)", "GC -> GC (autre athlète) [RÉFÉRENCE]")
    shp_inter = get("forme (z-norm.)", "Kaggle -> GC [INTER]")
    shp_med = get("forme (z-norm.)", "Kaggle -> GC [INTER]", "mediane")
    ok = int(raw_inter >= raw_ref - tol) + int(shp_inter >= shp_ref - tol) + int(auc < 0.8) + int(cov >= 0.9)
    return {
        "raw_inter": raw_inter, "raw_med": raw_med, "raw_ref": raw_ref,
        "shp_inter": shp_inter, "shp_med": shp_med, "shp_ref": shp_ref,
        "auc": auc, "cov": cov, "criteres_ok": ok,
    }


def verdict(tab: pd.DataFrame, auc: float, cov: float, tol: float, unit: str = "watts bruts") -> list[str]:
    s = extract_summary(tab, auc, cov, tol)
    ok = s["criteres_ok"]
    lines = [
        f"  [{'OK ' if s['raw_inter'] >= s['raw_ref'] - tol else 'NON'}] {unit:16s}: "
        f"Kaggle->GC = {s['raw_inter']:.3f} (méd. {s['raw_med']:.3f})  vs  GC->autre athlète GC = {s['raw_ref']:.3f}  (tolérance {tol})",
        f"  [{'OK ' if s['shp_inter'] >= s['shp_ref'] - tol else 'NON'}] {'forme (z-norm.)':16s}: "
        f"Kaggle->GC = {s['shp_inter']:.3f} (méd. {s['shp_med']:.3f})  vs  GC->autre athlète GC = {s['shp_ref']:.3f}  (tolérance {tol})",
        f"  [{'OK ' if auc < 0.8 else 'NON'}] AUC classifieur de domaine = {auc:.3f} (< 0,8 souhaité ; 0,5 = indiscernables)",
        f"  [{'OK ' if cov >= 0.9 else 'NON'}] Couverture : {cov:.0%} des fenêtres Kaggle dans "
        "l'enveloppe (moyenne, écart-type) de GC (>= 90 % souhaité)",
    ]
    concl = {4: "COMPATIBLES : le transfert est justifié par les données.",
             3: "PLUTÔT COMPATIBLES : transfert justifiable, en signalant le critère non rempli.",
             2: "PARTIELLEMENT COMPATIBLES : transfert possible mais à justifier (normalisation, filtrage).",
             }.get(ok, "PEU COMPATIBLES : le transfert risque d'échouer sans adaptation de domaine.")
    return lines + ["", f"  => {ok}/4 critères remplis — {concl}"]


def _plot_row(ax, gc: Windows, kg: Windows, tab: pd.DataFrame, unit_label: str, row_title: str = ""):
    bins = np.linspace(0, np.percentile(np.r_[gc.X.ravel(), kg.X.ravel()], 99.5), 60)
    ax[0].hist(gc.X.ravel(), bins, density=True, alpha=.6, label="GoldenCheetah")
    ax[0].hist(kg.X.ravel(), bins, density=True, alpha=.6, label="Kaggle [La]")
    ax[0].set(title=f"{row_title}Puissance seconde par seconde", xlabel=unit_label, ylabel="densité")
    ax[0].legend(fontsize=8)

    fg, fk = window_features(gc.X), window_features(kg.X)
    ax[1].scatter(fg[:, 0], fg[:, 1], s=3, alpha=.25, label="GoldenCheetah")
    ax[1].scatter(fk[:, 0], fk[:, 1], s=12, alpha=.8, label="Kaggle [La]")
    ax[1].set(title="Fenêtres de 300 s", xlabel=f"puissance moyenne ({unit_label})", ylabel=f"écart-type ({unit_label})")
    ax[1].legend(fontsize=8)

    nn = tab[tab.statistique == "plus proche voisin"]
    labels = [f"{c} — {r}" for r, c in zip(nn.representation, nn.comparaison)]
    colors = ["C3" if "INTER" in c else "C2" if "RÉFÉRENCE" in c else "C7" for c in nn.comparaison]
    ax[2].barh(labels, nn.moyenne, xerr=nn.ecart_type, color=colors)
    ax[2].set(title="Cosinus au plus proche voisin", xlim=(0, 1.05))
    ax[2].tick_params(axis="y", labelsize=7)
    ax[2].invert_yaxis()


def plot(gc: Windows, kg: Windows, tab: pd.DataFrame, out: Path, unit_label: str = "W"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    _plot_row(ax, gc, kg, tab, unit_label)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_before_after(gc_b: Windows, kg_b: Windows, tab_b: pd.DataFrame,
                      gc_a: Windows, kg_a: Windows, tab_a: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    _plot_row(axes[0], gc_b, kg_b, tab_b, "W", row_title="[AVANT] ")
    _plot_row(axes[1], gc_a, kg_a, tab_a, "P / P90", row_title="[APRÈS] ")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def latex_comparison_table(sb: dict, sa: dict) -> str:
    return "\n".join([
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Compatibilité GoldenCheetah / Kaggle [La] avant et après corrections (assouplissement \texttt{max\_zero\_frac} $0{,}5 \to 0{,}9$ et normalisation par athlète $P/P_{90}$).}",
        r"\label{tab:compat-avant-apres}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Indicateur} & \textbf{Avant (brut, $\le 50\%$ zéros)} & \textbf{Après ($P/P_{90}$, $\le 90\%$ zéros)} \\",
        r"\midrule",
        f"Cosinus PPV niveau (Kaggle $\\to$ GC) & {sb['raw_inter']:.3f} (méd. {sb['raw_med']:.3f}) & {sa['raw_inter']:.3f} (méd. {sa['raw_med']:.3f}) \\\\",
        f"Référence niveau (GC $\\to$ autre athlète) & {sb['raw_ref']:.3f} & {sa['raw_ref']:.3f} \\\\",
        f"Cosinus PPV forme z-norm. (Kaggle $\\to$ GC) & {sb['shp_inter']:.3f} (méd. {sb['shp_med']:.3f}) & {sa['shp_inter']:.3f} (méd. {sa['shp_med']:.3f}) \\\\",
        f"Référence forme (GC $\\to$ autre athlète) & {sb['shp_ref']:.3f} & {sa['shp_ref']:.3f} \\\\",
        f"AUC classifieur de domaine ($0{{,}}5 =$ idéal) & {sb['auc']:.3f} & {sa['auc']:.3f} \\\\",
        f"Couverture enveloppe P1--P99 de GC & {sb['cov']*100:.0f}\\,\\% & {sa['cov']*100:.0f}\\,\\% \\\\",
        r"\midrule",
        f"\\textbf{{Critères validés}} & \\textbf{{{sb['criteres_ok']}/4}} & \\textbf{{{sa['criteres_ok']}/4}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gc-dir"); ap.add_argument("--kaggle-dir")
    ap.add_argument("--gc-npz"); ap.add_argument("--kaggle-npz")
    ap.add_argument("--n-gc", type=int, default=3000, help="nb max de fenêtres GC (le calcul est en O(N²))")
    ap.add_argument("--max-zero-frac", type=float, default=0.5, help="part max de 0 W autorisée dans une fenêtre GC")
    ap.add_argument("--norm-p90", action="store_true", help="normalise la puissance par athlète (P / P90)")
    ap.add_argument("--compare", action="store_true",
                    help="compare AVANT (max_zero_frac=0.5, brut) vs APRÈS (max_zero_frac=0.9, P/P90)")
    ap.add_argument("--tol", type=float, default=0.05, help="tolérance sur le cosinus pour le verdict")
    ap.add_argument("--out", default="results/validation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    simulated = []
    load_zf = 1.0 if args.compare else args.max_zero_frac
    gc_all = (load_npz(args.gc_npz) if args.gc_npz else load_goldencheetah(args.gc_dir, max_zero_frac=load_zf)
              if args.gc_dir else simulated.append("GoldenCheetah") or simulate_goldencheetah(rng))
    kg_all = (load_npz(args.kaggle_npz) if args.kaggle_npz else load_kaggle(args.kaggle_dir) if args.kaggle_dir
              else simulated.append("Kaggle") or simulate_kaggle(rng))

    if args.compare:
        gc_b = subsample(filter_zero_frac(gc_all, 0.5), args.n_gc, np.random.default_rng(args.seed))
        kg_b = kg_all
        tab_b = cosine_report(gc_b, kg_b)
        auc_b, cov_b = domain_auc(gc_b, kg_b, args.seed), coverage(gc_b, kg_b)
        sb = extract_summary(tab_b, auc_b, cov_b, args.tol)

        gc_a = normalize_p90(subsample(filter_zero_frac(gc_all, 0.9), args.n_gc, np.random.default_rng(args.seed)))
        kg_a = normalize_p90(kg_all, single_subject=True)
        tab_a = cosine_report(gc_a, kg_a)
        auc_a, cov_a = domain_auc(gc_a, kg_a, args.seed), coverage(gc_a, kg_a)
        sa = extract_summary(tab_a, auc_a, cov_a, args.tol)

        plot_before_after(gc_b, kg_b, tab_b, gc_a, kg_a, tab_a, out / "etape1_avant_apres.png")
        comp_df = pd.DataFrame([{"configuration": "avant_brut_zf50", **sb},
                                {"configuration": "apres_p90_zf90", **sa}])
        comp_df.round(4).to_csv(out / "etape1_avant_apres.csv", index=False)
        tex = latex_comparison_table(sb, sa)
        (out / "etape1_avant_apres_latex.tex").write_text(tex + "\n", encoding="utf-8")

        sep = "=" * 100
        lines = [sep, "COMPARAISON AVANT / APRÈS — COMPATIBILITÉ GoldenCheetah / Kaggle [La]", sep,
                 f"Device : {DEVICE}"]
        if simulated:
            lines.append(f"!!! DONNÉES SIMULÉES ({', '.join(simulated)}) — relancez avec --gc-dir et --kaggle-dir !!!")
        lines += ["", "--- AVANT (watts bruts, max_zero_frac = 0.5) ---"] + verdict(tab_b, auc_b, cov_b, args.tol, "watts bruts")
        lines += ["", "--- APRÈS (normalisation P/P90, max_zero_frac = 0.9) ---"] + verdict(tab_a, auc_a, cov_a, args.tol, "puissance P/P90")
        lines += ["", "Tableau LaTeX prêt à coller (sauvegardé dans etape1_avant_apres_latex.tex) :", "", tex, sep]
        text = "\n".join(lines)
        (out / "etape1_avant_apres_rapport.txt").write_text(text + "\n", encoding="utf-8")
        print(text)
        return

    gc = subsample(filter_zero_frac(gc_all, args.max_zero_frac), args.n_gc, rng)
    kg = kg_all
    unit_label, unit_name = ("P / P90", "puissance P/P90") if args.norm_p90 else ("W", "watts bruts")
    if args.norm_p90:
        gc = normalize_p90(gc)
        kg = normalize_p90(kg, single_subject=True)

    tab = cosine_report(gc, kg)
    auc, cov = domain_auc(gc, kg, args.seed), coverage(gc, kg)
    tab.round(3).to_csv(out / "etape1_cosinus.csv", index=False)
    plot(gc, kg, tab, out / "etape1_compatibilite.png", unit_label=unit_label)

    def desc(w: Windows, name):
        return (f"  {name:14s}: {len(w.X):5d} fenêtres, {len(np.unique(w.athlete))} athlète(s)/séance(s) | "
                f"moyenne {w.X.mean():.2f} {unit_label}, médiane {np.median(w.X):.2f} {unit_label}, "
                f"P90 {np.percentile(w.X, 90):.2f} {unit_label}, {(w.X == 0).mean():.0%} de zéros")

    sep = "=" * 100
    report = [sep, "ÉTAPE 1 — COMPATIBILITÉ GoldenCheetah (source) / Kaggle Cycling [La] (cible)", sep,
              f"Device : {DEVICE} | max_zero_frac = {args.max_zero_frac} | norm_p90 = {args.norm_p90}"]
    if simulated:
        report.append(f"!!! DONNÉES SIMULÉES pour : {', '.join(simulated)} — ce rapport valide le CODE, "
                      "pas la compatibilité réelle des jeux !!!")
    report += ["", "Données :", desc(gc, "GoldenCheetah"), desc(kg, "Kaggle [La]"), "",
               "Similarité cosinus (fenêtres de 300 s aplaties en vecteurs) :",
               tab.round(3).to_string(index=False), "",
               "Note : en forme z-normalisée, le cosinus MOYEN est ~0 par construction (fenêtres non alignées) ;",
               "       seule la version « plus proche voisin » y est informative.", "",
               "Verdict :"] + verdict(tab, auc, cov, args.tol, unit_name) + [
               "", f"Fichiers : {out / 'etape1_cosinus.csv'}, {out / 'etape1_compatibilite.png'}", sep]
    text = "\n".join(report)
    (out / "etape1_rapport.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
