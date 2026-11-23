# Inventaire des données — semaine 1 (relevé le 23 novembre 2026)

Ces chiffres ont été relevés directement sur les pages des jeux de données (data card Kaggle,
console SQL DuckDB de Hugging Face). `scripts/01_inventory.py` les recalcule à partir des fichiers.

## 1. Kaggle « Cycling [La] » — `andreazignoli/cycling-la`

Source : https://www.kaggle.com/datasets/andreazignoli/cycling-la

| Fichier | Durée | Description (data card) | Lactate (min–max) | Puissance max |
|---|---|---|---|---|
| day1_lactate_challenge.csv | 3 238 s (54 min) | test incrémental jusqu'à épuisement | 0,63 – 9,79 mmol/L | 350 W |
| day2_lactate_challenge.csv | 3 180 s (53 min) | haute intensité, intervalles | 0,58 – 7,63 mmol/L | 596 W |
| day3_lactate_challenge.csv | 2 400 s (40 min) | haute intensité, intervalles | 0,61 – 11,16 mmol/L | 778 W |

* Colonnes : temps, puissance, VO2, cadence, lactate, fréquence respiratoire, **FC**, saturation.
* **Lactate mesuré une fois par minute**, puis toutes les variables interpolées par spline à 1 Hz.
  → au plus ~147 vraies mesures, et **~130 cibles** une fois qu'on exige 300 s d'historique.
  Les ~8 800 lignes ne sont **pas** 8 800 étiquettes.
* **Un seul sujet** très probablement : la data card remercie une seule personne (« A.F. »)
  et ne parle jamais de plusieurs participants. *À confirmer auprès de l'auteur.*
* Les ~8 premières minutes de chaque séance sont à 0 W (repos) : ces fenêtres n'existent pas
  dans le préentraînement Golden Cheetah (filtre `max_zero_frac`).
* Bonne nouvelle : la FC est présente, ce qui permet de tester **la tâche de la phase 1 directement
  sur le domaine cible** (expérience B de `03_baselines.py`).

## 2. Golden Cheetah — `ajto/GoldenCheetah` (Hugging Face, sous-ensemble `default`)

Source : https://huggingface.co/datasets/ajto/GoldenCheetah — 13 171 824 lignes, 165 Mo de parquet.
Colonnes : `athlete_id, source_file, secs, km, power, hr, cad, alt`.

Requête SQL utilisée (console DuckDB de la page) : secondes avec puissance > 0 **et** FC > 40 ;
fenêtres de 300 s disjointes comptées par sortie.

| Athlète (8 premiers car.) | Sorties | Sorties utiles | Secondes P+FC | Fenêtres 300 s disjointes | P médiane | P90 | FC médiane | FC max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 000c6417 | 399 | 246 | 2 091 396 | 6 861 | 216 W | 315 W | 148 | 205 |
| 000db8a2 | 56 | 14 | 64 329 | 209 | 142 W | 239 W | 134 | 220 |
| 000e7bee | 2 | 1 | 6 403 | 21 | 94 W | 141 W | 126 | 175 |
| 0027fd73 | 1 | 0 | 0 | 0 | – | – | – | – |
| 0030231e | 338 | 167 | 817 385 | 2 668 | 156 W | 243 W | 147 | 194 |
| 0031326c | 746 | 285 | 860 213 | 2 763 | 139 W | 192 W | 130 | 181 |
| 00395b55 | 4 | 1 | 19 143 | 63 | 173 W | 276 W | 169 | 200 |
| 004008a3 | 38 | 38 | 146 180 | 470 | 145 W | 201 W | 140 | 172 |
| 004d4e6e | 1 533 | 519 | 1 969 342 | 6 370 | 191 W | 300 W | 132 | 194 |
| 01370bf7 | 106 | 25 | 108 802 | 347 | 237 W | 332 W | 156 | 194 |
| **Total** | 3 223 | 1 296 | **6 083 193** | **19 772** | | | | |

Constats :
* Les ~6 M de secondes et ~20 000 fenêtres annoncées dans la proposition sont **confirmées**.
* **9 athlètes utilisables, très déséquilibrés** : 2 athlètes portent 67 % des fenêtres ; 3 en ont < 250.
  → validation leave-one-athlete-out, les athlètes à < 100 fenêtres restent toujours en entraînement.
* La FC médiane varie de 126 à 169 bpm selon l'athlète : sans normalisation par athlète, une partie
  de l'erreur vient du niveau de base inconnu de chaque personne. Normalisation par défaut : %FCmax.
* Avec un pas de 60 s (fenêtres chevauchantes), on obtient ~5 fois plus de fenêtres d'entraînement.

## 3. Autres sources examinées

* **Zenodo 10841412 — « Graded Incremental Test Data »** (Trinity College Dublin, CC BY 4.0) :
  835 tests dont **285 en vélo**, plusieurs sujets hommes et femmes ; FC en continu, VO2 souffle
  par souffle, **lactate une fois par palier de 3 min**, charge en watts. Archive `data_v2.zip` (6,7 Mo).
  **C'est le seul candidat multi-sujets avec du lactate trouvé.** Les tests sont incrémentaux
  (puissance en escalier) : une fenêtre de 300 s de puissance se reconstruit à partir des paliers.
  Reste à vérifier dans l'archive : durée exacte des paliers, présence des séries de FC brutes.
  → action prioritaire de la semaine 2 si on veut sauver le plan A.
* OSF `6hfpz` : la page ne se lit pas sans navigateur ; probablement les données ouvertes
  Golden Cheetah (non vérifié).
