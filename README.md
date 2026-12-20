# Non-invasive blood-lactate estimation from cycling power via transfer learning

IFT-7030 (Machine Learning for Signal Processing), Université Laval, Fall 2026 — Team 11

**Question.** Can an encoder pre-trained to predict heart rate from 300 s of cycling power
(cheap, abundant labels) transfer to blood lactate (invasive, scarce labels)?

| Phase | Data | Input | Target | Validation |
|---|---|---|---|---|
| 1 — pre-training | Golden Cheetah (HF `ajto/GoldenCheetah`, cycling only): 9 athletes with power + HR, 95 712 overlapping 300 s windows (60 s stride), 77 019 evaluated | 300 s power @ 1 Hz, normalised per athlete (P / P90) | HR (z-scored per athlete, reported in bpm) | leave-one-athlete-out, 7 testable athletes |
| 2 — transfer | Kaggle `andreazignoli/cycling-la`: 3 sessions, very likely a single subject, lactate sampled **once per minute** (interpolated to 1 Hz) → 134 true targets | 300 s power @ 1 Hz → Phase 1 encoder, + real HR (% HRmax), HR zones Z1–Z5, causal long-fatigue features | blood lactate (mmol/L) | leave-one-session-out, 3 seeds |

Data inventory with all counts: [`docs/inventaire_donnees.md`](docs/inventaire_donnees.md) (French).

**Data licences.** The Kaggle files are "© Original Authors" (no open licence) and are therefore **not**
included in this repository: `scripts/00_download_data.py` fetches them. Golden Cheetah is downloaded from
Hugging Face. Nothing under `data/` is versioned.

## Reproduce

```bash
pip install -r requirements.txt
bash run_week1.sh
python scripts/04_phase1_lstm.py --arch all --max-zero-frac 0.9 --augment
python scripts/05_phase2_lactate_hr.py
```

1. `run_week1.sh` downloads the data, runs the tests, the inventory, the compatibility analysis and the baselines.
2. `04_phase1_lstm.py` pre-trains the LSTM, PatchTST and CNN 1D encoders on Golden Cheetah (leave-one-athlete-out),
   then retrains each encoder on all athletes and saves it to `results/real/checkpoints/<arch>_encoder_phase1.pt`.
3. `05_phase2_lactate_hr.py` loads those checkpoints and runs the lactate transfer on Kaggle.

All settings live in [`configs/default.yaml`](configs/default.yaml);
results go to `results/real/`.

`<arch>` options: lstm, patchtst, cnn1d, all.

| Script | Output |
|---|---|
| `scripts/00_download_data.py` | `data/raw/kaggle/*.csv`, `data/raw/goldencheetah/**.parquet` |
| `scripts/01_inventory.py` | true lactate targets per session, GC windows per athlete, go/no-go decision |
| `scripts/02_compatibility.py` | cosine similarity intra- vs inter-dataset, domain-classifier AUC, figure |
| `scripts/03_baselines.py` | mean and ridge baselines for HR (GC) + normalisation ablation, zero-shot HR on Kaggle, lactate (Kaggle), leakage demo |
| `scripts/04_phase1_lstm.py` | `phase1_<arch>_par_athlete.csv`, `phase1_<arch>_courbes.png`, `checkpoints/<arch>_encoder_phase1.pt` |
| `scripts/05_phase2_lactate_hr.py` | `phase2_lactate_par_seance.csv`, `phase2_lactate_resume.csv`, `phase2_comparatif_barres.png`, `phase2_train_autres_test_<day>.png` |
| `validation/etape1_compatibilite.py` | standalone compatibility check (P / P90, rest windows kept) → `results/validation/` |
| `validation/etape2_tetes_lactate.py` | standalone comparison of lactate heads (MLP / LSTM / Transformer) on a frozen encoder → `results/validation/` |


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
   Statistics come from each athlete's first 20 % rides (chronological), which are never evaluated; in Phase 2
   they come from the two training sessions. Ablation (`baselines_A_ablation_normalisation.csv`):
   ridge MAE 15.2 bpm with %HRmax + raw watts (mean predictor: 16.4) vs 10.7 bpm with z-score + power
   normalisation (mean predictor: 15.2), over 7 held-out athletes.
4. **Domain alignment for Phase 1.** Rest windows are kept in Golden Cheetah (`--max-zero-frac 0.9`) to cover the
   0 W recovery and blood-sampling phases of the Kaggle protocol, and `--augment` injects power scaling
   (× 0.85–1.15) and short 0 W pauses (20–60 s) during pre-training to prepare the encoder for step protocols.
5. **Baselines before deep models**: training-mean predictor and ridge regression on 13 window features
   (means, EWMAs with τ = 30–300 s, slope, zero fraction…). The deep models must beat these.
6. **Compatibility check** requested in the proposal feedback: nearest-neighbour cosine similarity (P / P90 level
   and per-window z-normalised shape) against a GC → other-athlete reference, a GC-vs-Kaggle domain-classifier
   AUC, and coverage of the GC (mean, std) envelope.
7. **Phase 2 without test leakage**: fixed training setup, no epoch selection on the test session; power
   normalisation, lactate z-score and HR max are computed on the two training sessions only, and the fatigue
   features are causal (computed from 0 to the end of each window).

## Layout

```
configs/default.yaml        all hyper-parameters
src/lactate_tl/
  data/kaggle_lactate.py    loading, true-sample detection, lactate windows
  data/goldencheetah.py     loading, 1 Hz regridding, gap filling, windowing
  normalization.py          per-athlete HR / power normalisation, calibration rides
  splits.py                 leave-one-athlete / session-out folds, disjoint-window counts, leakage check
  features.py               window features for the non-deep baselines
  baselines.py, metrics.py  cross-validation loop, MAE / RMSE / Pearson r
  compat.py                 dataset compatibility analysis
  models/                   LSTM, PatchTST and CNN 1D encoders, MLP head, Phase 2 transfer model
scripts/                    numbered entry points (00 → 05)
validation/                 standalone compatibility and lactate-head experiments
tests/                      unit tests (pytest), incl. sample-time detection and leakage
docs/                       data inventory and weekly notes (French)
rapport_tex/                final report (LaTeX source, figures, PDF)
```
