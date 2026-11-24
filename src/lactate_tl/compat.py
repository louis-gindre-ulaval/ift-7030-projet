"""Compatibilité entre jeux de données (demande du correcteur).

Trois mesures complémentaires :
1. Similarité cosinus moyenne intra-jeu vs inter-jeux, sur les fenêtres de puissance
   (a) brutes en watts : sensible au niveau de puissance ;
   (b) z-normalisées par fenêtre : ne compare que la FORME du signal.
   En watts bruts, toutes les fenêtres sont positives, donc le cosinus est mécaniquement élevé ;
   c'est pourquoi on rapporte les deux versions.
2. Écart entre distributions d'indicateurs (moyenne, max, variabilité de la puissance par fenêtre).
3. AUC d'un classifieur de domaine : peut-on deviner de quel jeu vient une fenêtre ?
   AUC ≈ 0,5 -> indiscernables ; AUC ≈ 1 -> domaines très différents (transfert plus risqué).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import window_features


def _rownorm(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def _znorm(X):
    s = X.std(1, keepdims=True)
    return (X - X.mean(1, keepdims=True)) / np.where(s == 0, 1, s)


def mean_cosine(A: np.ndarray, B: np.ndarray | None = None) -> tuple[float, float]:
    """Cosinus moyen (± écart-type) entre toutes les paires A×B (ou A×A hors diagonale)."""
    An = _rownorm(np.asarray(A, float))
    if B is None:
        S = An @ An.T
        vals = S[~np.eye(len(An), dtype=bool)]
    else:
        vals = (An @ _rownorm(np.asarray(B, float)).T).ravel()
    return float(vals.mean()), float(vals.std())


def nn_cosine(query: np.ndarray, ref: np.ndarray, exclude_self: bool = False,
              query_groups: np.ndarray | None = None, ref_groups: np.ndarray | None = None
              ) -> tuple[float, float]:
    """Pour chaque fenêtre de `query`, cosinus avec sa fenêtre la plus proche dans `ref` (moyenne ± écart-type).

    Plus parlant que le cosinus moyen pour la question « les fenêtres Kaggle sont-elles couvertes par GC ? » :
    si Kaggle→GC ≈ GC→GC, chaque fenêtre Kaggle a un « sosie » dans les données de préentraînement.
    Si `query_groups` et `ref_groups` sont donnés, un voisin du même groupe (même sortie) est interdit :
    sinon, avec des fenêtres chevauchantes, le plus proche voisin GC→GC est souvent la même sortie
    décalée de 60 s, ce qui gonfle artificiellement la similarité intra-GC.
    """
    S = _rownorm(np.asarray(query, float)) @ _rownorm(np.asarray(ref, float)).T
    if exclude_self:
        np.fill_diagonal(S, -np.inf)
    if query_groups is not None and ref_groups is not None:
        S[np.asarray(query_groups)[:, None] == np.asarray(ref_groups)[None, :]] = -np.inf
    best = S.max(1)
    return float(best.mean()), float(best.std())


def cosine_table(X_gc: np.ndarray, X_kg: np.ndarray, rng: np.random.Generator, n_max: int = 2000,
                 gc_rides: np.ndarray | None = None) -> list[dict]:
    """Intra-GC / intra-Kaggle / inter, en watts bruts et en forme (z-normalisée par fenêtre).

    Deux statistiques : cosinus moyen sur toutes les paires (demandé par le correcteur) et cosinus
    au plus proche voisin (couverture). En forme z-normalisée, le cosinus moyen est ≈ 0 par construction
    pour des fenêtres non alignées : seule la version « plus proche voisin » est informative.
    `gc_rides` : identifiant de sortie de chaque fenêtre GC, pour interdire un voisin GC→GC de la même sortie.
    """
    if len(X_gc) > n_max:
        sel = rng.choice(len(X_gc), n_max, replace=False)
        X_gc = X_gc[sel]
        gc_rides = None if gc_rides is None else np.asarray(gc_rides)[sel]
    rows = []
    for label, f in [("watts_bruts", lambda x: x), ("forme_z_normalisee", _znorm)]:
        A, B = f(np.asarray(X_gc, float)), f(np.asarray(X_kg, float))
        stats = {
            ("moyenne_paires", "intra_GoldenCheetah"): mean_cosine(A),
            ("moyenne_paires", "intra_Kaggle"): mean_cosine(B),
            ("moyenne_paires", "inter_GC_vs_Kaggle"): mean_cosine(A, B),
            ("plus_proche_voisin", "GC_vers_GC_autre_sortie"): nn_cosine(A, A, exclude_self=True,
                                                                        query_groups=gc_rides, ref_groups=gc_rides),
            ("plus_proche_voisin", "Kaggle_vers_GC"): nn_cosine(B, A),
        }
        for (stat, comp), (m, s) in stats.items():
            rows.append({"representation": label, "statistique": stat, "comparaison": comp,
                         "cosinus": round(m, 3), "ecart_type": round(s, 3)})
    return rows


def domain_classifier_auc(X_gc: np.ndarray, X_kg: np.ndarray, seed: int = 0) -> float:
    F_gc, _ = window_features(X_gc)
    F_kg, _ = window_features(X_kg)
    F = np.vstack([F_gc, F_kg]); d = np.r_[np.zeros(len(F_gc)), np.ones(len(F_kg))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    k = int(min(5, d.sum(), (1 - d).sum()))
    proba = cross_val_predict(clf, F, d, cv=StratifiedKFold(k, shuffle=True, random_state=seed),
                              method="predict_proba")[:, 1]
    return float(roc_auc_score(d, proba))


def plot_compatibility(X_gc, X_kg, cos_rows, auc, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    F_gc, names = window_features(X_gc); F_kg, _ = window_features(X_kg)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    bins = np.linspace(0, max(np.percentile(X_gc, 99.5), np.percentile(X_kg, 99.5)), 50)
    axes[0].hist(np.ravel(X_gc), bins=bins, density=True, alpha=.6, label="Golden Cheetah")
    axes[0].hist(np.ravel(X_kg), bins=bins, density=True, alpha=.6, label="Kaggle [La]")
    axes[0].set(title="Puissance seconde par seconde", xlabel="W", ylabel="densité"); axes[0].legend()
    i_mean, i_std = names.index("p_mean"), names.index("p_std")
    axes[1].scatter(F_gc[:, i_mean], F_gc[:, i_std], s=3, alpha=.3, label="Golden Cheetah")
    axes[1].scatter(F_kg[:, i_mean], F_kg[:, i_std], s=10, alpha=.8, label="Kaggle [La]")
    axes[1].set(title="Fenêtres de 300 s", xlabel="puissance moyenne (W)", ylabel="écart-type (W)")
    axes[1].legend()
    keep = [r for r in cos_rows if not (r["representation"] == "forme_z_normalisee"
                                         and r["statistique"] == "moyenne_paires")]
    labels = [f"{r['comparaison'].replace('_', ' ')} ({'W' if r['representation'] == 'watts_bruts' else 'forme'}"
              f"{', PPV' if r['statistique'] == 'plus_proche_voisin' else ''})" for r in keep]
    colors = ["C0" if r["statistique"] == "moyenne_paires" else "C2" for r in keep]
    axes[2].barh(labels, [r["cosinus"] for r in keep], xerr=[r["ecart_type"] for r in keep], color=colors)
    axes[2].set(title=f"Similarité cosinus (AUC domaine = {auc:.2f})", xlim=(0, 1.05))
    axes[2].tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
