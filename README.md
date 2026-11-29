# Non-invasive blood-lactate estimation from cycling power via transfer learning

IFT-7030 (Machine Learning for Signal Processing), Université Laval, Fall 2026 — Team 11.

**Question.** Can an encoder pre-trained to predict heart rate from 300 s of cycling power
(cheap, abundant labels) transfer to blood lactate (invasive, scarce labels)?

| Phase | Data | Input | Target | Validation |
|---|---|---|---|---|
| 1 — pre-training | Golden Cheetah (HF `ajto/GoldenCheetah`, cycling only): 9 athletes with power + HR, 6.1 M s, 20.4 k disjoint / 95.7 k overlapping (60 s stride) 300 s windows | 300 s power @ 1 Hz, normalised per athlete | HR (z-scored per athlete, reported in bpm) | leave-one-athlete-out, 7 testable athletes |
| 2 — transfer | Kaggle `andreazignoli/cycling-la`: 3 sessions, very likely a single subject, lactate sampled **once per minute** (linearly interpolated to 1 Hz) → 134 true targets | 300 s power @ 1 Hz | blood lactate (mmol/L) | leave-one-session-out |

Data inventory with all counts: [`docs/inventaire_donnees.md`](docs/inventaire_donnees.md) (French).
Week-1 decision note and results: [`docs/semaine1_note.md`](docs/semaine1_note.md) (French).

**Data licences.** The Kaggle files are "© Original Authors" (no open licence) and are therefore **not**
included in this repository: `scripts/00_download_data.py` fetches them. Golden Cheetah is downloaded from
Hugging Face. Nothing under `data/` is versioned.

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
| `scripts/03_baselines.py` | mean and ridge baselines for HR (GC) + normalisation ablation, zero-shot HR on Kaggle, lactate (Kaggle), leakage demo |
| `scripts/04_train_phase1.py --model lstm\|transformer` | phase 1 with a network, same folds as baseline A: `phase1_<model>_par_athlete.csv` (baseline columns + seed, epochs, time, parameters, GPU memory), predictions, loss history, summary with a per-athlete comparison to the ridge |

## Methodological choices (and why)

1. **Only true lactate samples are targets.** The Kaggle file is interpolated to 1 Hz from one blood sample
   per minute (the data card says "spline"; the files are in fact piecewise linear, with knots at t = 60, 120, … s).
   `detect_sample_times` recovers the sampling instants (any linear / PCHIP / cubic-spline interpolant is an exact
   cubic between knots, so the piecewise-cubic fit error is minimal at the true phase; tested on all three with
   3–5 decimal rounding). Using every interpolated second inflates N from 134 to 7 921 near-duplicate targets.
   Experiment D separates the two effects: interpolated labels with a session split (D1) score like the honest
   setting, whereas a random split (D2) is what produces optimistic scores.
2. **No subject or session ever appears in both train and test** (`splits.py`, enforced by an assertion).
   Overlapping windows share 240 of 300 s of signal. An athlete is used as a test fold only if it has ≥ 100
   **disjoint** windows outside its calibration rides (`splits.testable_athletes`, same rule in the inventory
   and in the experiments).
3. **Per-athlete normalisation of both HR and power, from calibration data only** (`normalization.py`).
   HR is z-scored; power is divided by the athlete's reference power (90th percentile of 300 s mean power).
   Statistics come from each athlete's first 20 % rides (chronological), which are never evaluated; for the
   single Kaggle subject they come from the two other sessions. Ablation (`baselines_A_ablation_normalisation.csv`):
   ridge MAE 15.2 bpm with %HRmax + raw watts (mean predictor: 16.4) vs 10.7 bpm with z-score + power
   normalisation (mean predictor: 15.2), over 7 held-out athletes.
4. **Baselines before deep models**: training-mean predictor and ridge regression on 13 window features
   (means, EWMAs with τ = 30–300 s, slope, zero fraction…). The deep models must beat these.
5. **Same protocol for every network** (`train.py`). A network only differs by its encoder
   (`models.py`: input `(B, 300)` → vector, registered with `@register_encoder`); the 2-layer head, the
   folds, the optimiser and early stopping are shared. Early stopping uses 15 % of the *rides* of each
   training athlete (whole rides, so no overlapping window is split between train and validation); the test
   athlete is never seen. Settings: `models` and `train` sections of the config.
6. **Compatibility check** requested in the proposal feedback: mean pairwise cosine similarity and
   nearest-neighbour cosine (raw watts and per-window z-normalised shape; GC→GC neighbours taken from another
   ride), plus a GC-vs-Kaggle domain-classifier AUC.

## Layout

```
configs/default.yaml        all hyper-parameters
src/lactate_tl/
  data/kaggle_lactate.py    loading, true-sample detection, lactate windows
  data/goldencheetah.py     loading, 1 Hz regridding, gap filling, windowing
  normalization.py          per-athlete HR / power normalisation, calibration rides
  splits.py                 leave-one-athlete / session-out folds, disjoint-window counts, leakage check
  features.py               window features for the non-deep baselines
  models.py                 encoder registry (LSTM, patch Transformer) + shared 2-layer MLP head
  train.py                  generic training loop (AdamW, early stopping on whole held-out rides), deep CV
  baselines.py, metrics.py  cross-validation loop, MAE / RMSE / Pearson r
  compat.py                 dataset compatibility analysis
scripts/                    numbered entry points (00 → 04)
tests/                      unit tests (pytest), incl. sample-time detection and leakage
docs/                       data inventory and weekly notes (French)
```

## Status

- [x] Week 1 — data inventory, leakage-free splits, compatibility analysis, baselines
- [ ] Week 2 — phase 1: LSTM vs Transformer (PatchTST-style), shared MLP head
- [ ] Week 3 — phase 2: from scratch vs frozen encoder vs fine-tuning, 3 seeds
- [ ] Week 4 — report (ICASSP template)
