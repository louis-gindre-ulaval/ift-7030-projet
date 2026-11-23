# Non-invasive blood-lactate estimation from cycling power via transfer learning

IFT-7030 (Machine Learning for Signal Processing), Université Laval, Fall 2026 — Team 11.

**Question.** Can an encoder pre-trained to predict heart rate from 300 s of cycling power
(cheap, abundant labels) transfer to blood lactate (invasive, scarce labels)?

| Phase | Data | Input | Target | Validation |
|---|---|---|---|---|
| 1 — pre-training | Golden Cheetah (HF `ajto/GoldenCheetah`): 9 usable athletes, ~6.1 M s with power + HR, ~19.8 k disjoint 300 s windows | 300 s power @ 1 Hz | HR (normalised per athlete, reported in bpm) | leave-one-athlete-out |
| 2 — transfer | Kaggle `andreazignoli/cycling-la`: 3 sessions, lactate sampled **once per minute** → ~130 true targets | 300 s power @ 1 Hz | blood lactate (mmol/L) | leave-one-session-out |

Data inventory with all counts: [`docs/inventaire_donnees.md`](docs/inventaire_donnees.md) (French).

## Reproduce

```bash
git clone <this repo> && cd lactate-tl
pip install -r requirements.txt
bash run_week1.sh               # downloads data, runs tests, inventory, compatibility, baselines
bash run_week1.sh --synthetic   # same pipeline on generated data, no download (sanity check)
```

On Google Colab: open [`notebooks/semaine1_colab.ipynb`](notebooks/semaine1_colab.ipynb).
All settings live in [`configs/default.yaml`](configs/default.yaml). Results go to `results/real/`.

| Script | Output |
|---|---|
| `scripts/00_download_data.py` | `data/raw/kaggle/*.csv`, `data/raw/goldencheetah/**.parquet` |
| `scripts/01_inventory.py` | true lactate targets per session, GC windows per athlete, go/no-go decision |
| `scripts/02_compatibility.py` | cosine similarity intra- vs inter-dataset, domain-classifier AUC, figure |
| `scripts/03_baselines.py` | mean and ridge baselines for HR (GC), zero-shot HR on Kaggle, lactate (Kaggle) |

## Methodological choices (and why)

1. **Only true lactate samples are targets.** The Kaggle file is spline-interpolated to 1 Hz from
   one blood sample per minute. `detect_sample_times` recovers the sampling instants (a cubic spline is
   an exact cubic between knots, so piecewise-cubic fit error is minimal at the true phase; tested on
   cubic / PCHIP / linear interpolation with 3–5 decimal rounding). Training on interpolated seconds
   inflates N by ~60× with near-duplicate targets; experiment D in `03_baselines.py` shows the
   optimistic scores this produces under a random split.
2. **No subject or session ever appears in both train and test** (`splits.py`, enforced by an assertion).
   Overlapping windows share 240 of 300 s of signal.
3. **Per-athlete HR normalisation** (%HRmax by default): absolute HR depends on each person's resting
   and maximal HR, which power alone cannot reveal.
4. **Baselines before deep models**: training-mean predictor and ridge regression on 13 window features
   (means, EWMAs with τ = 30–300 s, slope, zero fraction…). The deep models must beat these.
5. **Compatibility check** requested in the proposal feedback: mean pairwise cosine similarity and
   nearest-neighbour cosine (raw watts and per-window z-normalised shape), plus a GC-vs-Kaggle
   domain-classifier AUC.

## Layout

```
configs/default.yaml        all hyper-parameters
src/lactate_tl/
  data/kaggle_lactate.py    loading, true-sample detection, lactate windows
  data/goldencheetah.py     loading, 1 Hz regridding, gap filling, windowing, HR normalisation
  splits.py                 leave-one-athlete / session-out folds + leakage check
  features.py               window features for the non-deep baselines
  baselines.py, metrics.py  cross-validation loop, MAE / RMSE / Pearson r
  compat.py                 dataset compatibility analysis
scripts/                    numbered entry points (00 → 03)
tests/                      unit tests (pytest), incl. sample-time detection and leakage
docs/                       data inventory and weekly notes (French)
```

## Status

- [x] Week 1 — data inventory, leakage-free splits, compatibility analysis, baselines
- [ ] Week 2 — phase 1: LSTM vs Transformer (PatchTST-style), shared MLP head
- [ ] Week 3 — phase 2: from scratch vs frozen encoder vs fine-tuning, 3 seeds
- [ ] Week 4 — report (ICASSP template)
