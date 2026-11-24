# Inventaire des données — semaine 1 (vérifié sur les fichiers le 23 novembre 2026)

`scripts/01_inventory.py` recalcule tous ces chiffres à partir des fichiers (`results/real/`).

## 1. Kaggle « Cycling [La] » — `andreazignoli/cycling-la`

Source : https://www.kaggle.com/datasets/andreazignoli/cycling-la (auteur : Andrea Zignoli).
**Licence : « Data files © Original Authors »** (pas de licence ouverte) : les CSV ne sont pas versionnés
dans le repo (`data/raw/` est ignoré par git), chacun les télécharge avec `scripts/00_download_data.py`.

| Fichier | Durée | Protocole (lu dans les données) | Lactate (min–max) | Puissance max |
|---|---|---|---|---|
| day1_lactate_challenge.csv | 3 238 s (54 min) | paliers de 4 min 100 → 260 W, repos, rampe 100 → ~326 W, repos, 100 W | 0,63 – 9,79 mmol/L | 350 W |
| day2_lactate_challenge.csv | 3 180 s (53 min) | intervalles (paliers ~100–300 W, bloc de 12 min à ~220 W) | 0,58 – 7,63 mmol/L | 596 W |
| day3_lactate_challenge.csv | 2 400 s (40 min) | intervalles courts et intenses (pics à 778 W) | 0,61 – 11,16 mmol/L | 778 W |

* La data card ne décrit pas chaque séance ; son sous-titre est « high intensity interval training ».
  Day1 **n'est pas** un simple test incrémental jusqu'à épuisement.
* Colonnes : `time, power, VO2, cadence, lactate, rf, heart_rate, saturation`.
* **Lactate mesuré une fois par minute** (data card). La data card parle d'interpolation « spline »,
  mais les fichiers montrent une **interpolation linéaire** : la dérivée seconde est nulle entre les
  nœuds (aux arrondis près), et les nœuds tombent à **t = 60, 120, 180 … s** (indice 59, 119, … en base 0).
  La détection automatique (`detect_sample_times`) retrouve cette phase sur les 3 séances (contraste > 2 000).
* **146 prélèvements, 134 cibles** une fois qu'on exige 300 s d'historique (49 + 49 + 36).
  Les 8 818 lignes ne sont **pas** 8 818 étiquettes.
* **Un seul sujet** très probablement : la data card remercie une seule personne (« A.F. ») et ne parle
  jamais de plusieurs participants. *À confirmer auprès de l'auteur.*
* **Repos : les 180 premières secondes** (3 min, et non 8) de chaque séance sont à 0 W ; day1 a aussi deux
  repos de 4–5 min. **20 des 134 fenêtres** ont plus de 50 % de zéros : ce type de fenêtre est exclu du
  préentraînement Golden Cheetah (filtre `max_zero_frac`).
* La FC est présente : on peut tester **la tâche de la phase 1 directement sur le domaine cible**
  (expérience B de `03_baselines.py`).

## 2. Golden Cheetah — `ajto/GoldenCheetah` (Hugging Face)

Source : https://huggingface.co/datasets/ajto/GoldenCheetah — 3 fichiers parquet (158 Mo) :
`measurements.parquet` (13 171 824 lignes : `athlete_id, source_file, secs, km, power, hr, cad, alt`),
`activities.parquet` (sport de chaque sortie), `athletes.parquet` (sexe, année de naissance).

**Que du vélo** : les sorties avec puissance et FC sont `Bike` ou `VirtualRide`. Les dates d'`activities`
sont en UTC alors que `source_file` est en heure locale ; pour l'athlète 0030231e (UTC+10 h 30), non apparié
automatiquement, la vitesse (13–36 km/h) et la cadence (81–94 rpm) confirment du vélo.

| Athlète | Sorties utiles | Secondes P+FC | Fenêtres disjointes (borne SQL) | **Fenêtres disjointes contiguës** | **dont hors calibration** | Testable |
|---|---:|---:|---:|---:|---:|:-:|
| 000c6417 | 246 | 2 091 396 | 6 861 | 7 025 | 5 573 | ✅ |
| 000db8a2 | 14 | 64 329 | 209 | 234 | 192 | ✅ |
| 000e7bee | 1 | 6 403 | 21 | 27 | 0 | ❌ |
| 0027fd73 | 0 | 0 | 0 | 0 | 0 | ❌ |
| 0030231e | 167 | 817 385 | 2 668 | 2 756 | 2 299 | ✅ |
| 0031326c | 285 | 860 213 | 2 763 | 2 835 | 2 244 | ✅ |
| 00395b55 | 1 | 19 143 | 63 | 59 | 0 | ❌ |
| 004008a3 | 38 | 146 180 | 470 | 497 | 322 | ✅ |
| 004d4e6e | 519 | 1 969 342 | 6 370 | 6 642 | 5 507 | ✅ |
| 01370bf7 | 25 | 108 802 | 347 | 338 | 299 | ✅ |
| **Total** | 1 296 | **6 083 193** | 19 772 | **20 413** | | **7** |

* « Borne SQL » = secondes valides ÷ 300 par sortie (définition de la requête de la page HF).
  « Contiguës » = fenêtres réellement construites par le pipeline (trous ≤ 5 s comblés, > 50 % de zéros rejetés).
  Avec un pas de 60 s : **95 712 fenêtres** (chevauchantes).
* **Athlète testable** : ≥ 100 fenêtres disjointes en dehors des sorties de calibration. Ce critère est le même
  dans l'inventaire et dans les expériences (`splits.testable_athletes`). Compter des fenêtres chevauchantes
  (≈ 5× plus) ferait entrer à tort 000e7bee (une seule sortie) et 00395b55 dans le test.
* **Calibration** : les 20 % premières sorties chronologiques de chaque athlète servent à calculer ses
  statistiques de normalisation (FC moyenne/écart-type, puissance de référence) et ne sont jamais évaluées.
* **Très déséquilibré** : 2 athlètes portent 67 % des fenêtres → rapporter la moyenne ± écart-type entre athlètes.

## 3. Zenodo 10841412 — « Graded Incremental Test Data » (vérifié dans l'archive)

Trinity College Dublin, **CC BY 4.0**, archive `data_v2.zip` (6,7 Mo) : un fichier Excel par test + `Data_Summary.xlsx`.

* **285 tests de vélo**, **~170 sujets** distincts (identifiés par sexe + date de naissance ; 60 ont fait
  plusieurs tests, jusqu'à 6) ; 231 tests d'hommes, 54 de femmes.
* Protocole : échauffement 15 min à 120 W, 10 min de repos, 3 min de repos sur le vélo, puis paliers de
  **3 min** à partir de 100 W (femmes) ou 120 W (hommes), **+20 à 40 W** par palier, jusqu'à épuisement,
  sur ergomètre à frein électromagnétique (Lode Excalibur Sport).
* **Lactate prélevé à la fin de la 2e minute de chaque palier** → **2 110 mesures** (7,4 par test en moyenne,
  0,4 – 14 mmol/L).
* **Limite majeure** : une seule ligne par palier (puissance, FC, VO2, lactate). **Pas de série à 1 Hz,
  pas de FC brute.** Une fenêtre de 300 s se reconstruit exactement (la puissance est imposée par l'ergomètre),
  mais c'est un escalier entièrement décrit par 2 nombres : 120 s du palier courant + 180 s du précédent.
  Un encodeur séquentiel n'y a rien d'autre à apprendre.
* Baselines rapides (GroupKFold 5 plis par sujet, MAE en mmol/L) : moyenne 1,88 ; gradient boosting sur
  (P palier, P précédent) 0,86. Utiliser P / Pmax du test ferait mieux, mais Pmax n'est connu qu'à la fin
  du test : c'est une fuite.
* Usage possible : évaluation **multi-sujets** de la phase 2 (encodeur gelé vs baselines), Kaggle restant
  l'étude réaliste intra-sujet. **Décision d'équipe.**

## 4. Autres sources

* OSF `6hfpz` : non examiné (la page ne se lit pas sans navigateur).
