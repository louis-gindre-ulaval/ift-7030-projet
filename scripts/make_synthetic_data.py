"""Génère de FAUSSES données au format exact des deux jeux, pour tester le pipeline sans téléchargement.

Les chiffres obtenus sur ces données ne veulent rien dire : ils servent uniquement à vérifier que le code tourne.
Sortie : data/synthetic/kaggle/*.csv et data/synthetic/goldencheetah/default.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lactate_tl import REPO_ROOT  # noqa: E402


def interval_profile(rng, duration, base=(80, 140), hard=(250, 450), rest_start=180):
    p = np.zeros(duration)
    t = rest_start
    while t < duration:
        seg = int(rng.integers(30, 240))
        level = rng.uniform(*hard) if rng.random() < 0.35 else rng.uniform(*base)
        p[t:t + seg] = level
        t += seg
    return np.clip(p + rng.normal(0, 8, duration) * (p > 0), 0, None)


def lactate_model(p, threshold=200, k_up=5e-5, k_clear=1 / 900, la_rest=0.8):
    la = np.empty_like(p); x = la_rest
    for i, w in enumerate(p):
        x += k_up * max(0.0, w - threshold) - k_clear * (x - la_rest)
        la[i] = x
    return la


def hr_model(p, rng, rest=55, gain=0.45, tau=40, drift=0.002):
    h = np.empty_like(p); x = rest
    for i, w in enumerate(p):
        x += (rest + gain * w + drift * i - x) / tau
        h[i] = x
    return h + rng.normal(0, 1.5, p.size)


def make_kaggle(out_dir: Path, rng):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Comme les vrais fichiers : 180 s de repos, prélèvement à t = 60, 120, … s (indice 59, 119, …),
    # interpolation linéaire à 1 Hz.
    for day, dur, phase in [("day1", 3238, 59), ("day2", 3180, 59), ("day3", 2400, 59)]:
        p = interval_profile(rng, dur)
        la_true = lactate_model(p)
        sample_t = np.arange(phase, dur, 60)
        la_meas = la_true[sample_t] + rng.normal(0, 0.15, sample_t.size)
        la_1hz = np.interp(np.arange(dur), sample_t, la_meas)
        la_1hz = np.round(np.clip(la_1hz, 0.3, None), 5)
        hr = hr_model(p, rng)
        df = pd.DataFrame({"time": np.arange(1, dur + 1), "power": np.round(p, 1),
                           "VO2": 500 + 12 * p, "cadence": np.where(p > 0, 95, 0),
                           "lactate": la_1hz, "rf": 15 + p / 20, "heart_rate": np.round(hr, 1),
                           "saturation": 97})
        df.to_csv(out_dir / f"{day}_lactate_challenge.csv", index=False)


def make_gc(out_dir: Path, rng, n_athletes=6):
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for a in range(n_athletes):
        ath = f"{{{a:08x}-synth}}"
        rest, gain = rng.uniform(45, 65), rng.uniform(0.3, 0.6)
        # 4 « gros » athlètes (testables) et 2 petits (doivent rester en entraînement)
        n_rides = int(rng.integers(16, 24)) if a < 4 else int(rng.integers(3, 6))
        for r in range(n_rides):
            dur = int(rng.integers(1800, 5400))
            p = interval_profile(rng, dur, rest_start=0)
            p[rng.random(dur) < 0.05] = 0.0                    # roue libre
            hr = hr_model(p, rng, rest=rest, gain=gain)
            secs = np.arange(dur, dtype=float)
            keep = rng.random(dur) > 0.002                     # quelques secondes manquantes
            hr[rng.random(dur) < 0.003] = np.nan                # décrochages capteur
            frames.append(pd.DataFrame({"athlete_id": ath, "source_file": f"2020_01_{r:02d}_00_00_00.csv",
                                        "secs": secs[keep], "km": 0.0, "power": p[keep], "hr": hr[keep],
                                        "cad": 90.0, "alt": 0.0}))
    pd.concat(frames, ignore_index=True).to_parquet(out_dir / "default.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    base = REPO_ROOT / "data" / "synthetic"
    make_kaggle(base / "kaggle", rng)
    make_gc(base / "goldencheetah", rng)
    print(f"Données synthétiques écrites dans {base}")
