# Semaine 1 — note de décision (23 novembre 2026, résultats sur les vraies données)

## Décision : plan B

| Critère (fixé avant de regarder) | Seuil | Observé | |
|---|---|---|---|
| Vraies cibles lactate avec 300 s d'historique | ≥ 50 | 134 | ✅ |
| Sujets distincts dans le jeu lactate | ≥ 4 | 1 (probable) | ❌ |

Avec un seul sujet, aucun résultat de phase 2 sur Kaggle ne peut prétendre généraliser à d'autres cyclistes.
La validation possible est **leave-one-session-out sur 3 séances** d'une même personne.

**Conséquences pour le papier**
1. Le cœur devient la **phase 1** : puissance → FC, LSTM vs Transformer, 95 712 fenêtres (pas de 60 s),
   7 athlètes testables, leave-one-athlete-out.
2. La **phase 2** sur Kaggle est une étude de faisabilité intra-sujet : pré-entraîné vs de zéro vs ridge,
   3 plis × 3 seeds. Formulation suggérée : *« an intra-subject feasibility study (n = 134 blood samples, 3 sessions) »*.
3. **Zenodo 10841412** (vérifié dans l'archive, voir `inventaire_donnees.md` §3) : 2 110 lactates, ~170 sujets,
   mais une ligne par palier de 3 min (pas de série à 1 Hz). Utilisable comme évaluation multi-sujets de la
   phase 2, avec la limite que la fenêtre d'entrée est un escalier à 2 valeurs. **À décider en équipe.**

## Résultats des baselines (`results/real/baselines_resume.txt`)

**A. Phase 1, puissance → FC, Golden Cheetah, leave-one-athlete-out (7 athlètes, MAE en bpm)**

| Normalisation FC | Normalisation puissance | Moyenne | Ridge |
|---|---|---:|---:|
| aucune | aucune | 15,2 | 12,0 ± 3,3 |
| %FCmax | aucune (ancienne config par défaut) | 16,4 | 15,2 ± 5,3 |
| **z-score** | **puissance / référence de l'athlète** (nouvelle config) | 15,2 | **10,7 ± 3,3** (r = 0,75) |

* **Il faut normaliser la puissance par athlète**, pas seulement la FC : 200 W ne représentent pas le même
  effort pour tout le monde. Avec la FC normalisée seule, la ridge ne bat pas ou à peine la moyenne.
* Les statistiques de normalisation d'un athlète sont calculées sur ses **20 % premières sorties**
  (calibration), qui ne sont **jamais évaluées**. Si on les calcule sur les données de test, l'erreur tombe
  à ~7,8 bpm : c'est optimiste, ne pas rapporter.
* Le choix z-score + référence a été fait sur ces mêmes plis : le dire dans le rapport (c'est une baseline).

**B. Transfert zéro-coup de la tâche FC vers Kaggle** (calibration du sujet sur les 2 autres séances) :
MAE 7,4 à 12,0 bpm, r = 0,91 à 0,94. Encourageant pour le transfert.

**C. Phase 2, lactate, Kaggle, leave-one-session-out** : ridge 2,21 ± 1,01 mmol/L vs moyenne 2,98.
Day3 est difficile (r = 0,29).

**D. Fuite (à ne pas rapporter)** : avec les étiquettes interpolées mais un découpage par séance (D1), la MAE
est quasi identique à C (2,12). C'est le **découpage aléatoire** (D2 : 1,49) qui gonfle le score. Les étiquettes
interpolées, elles, gonflent surtout N (7 921 au lieu de 134) et donc la confiance apparente.

**Compatibilité** : AUC du classifieur de domaine 0,78 ; cosinus au plus proche voisin (watts) Kaggle→GC 0,886
vs GC→GC 0,963 (voisin pris dans une autre sortie).

## Décisions d'équipe en attente

- **Fenêtres au repos** : 20 des 134 cibles Kaggle ont des fenêtres à plus de 50 % de zéros (les 3 min de repos
  initiales, et les repos de day1). Ce type de fenêtre est exclu du préentraînement GC. Deux options :
  exclure aussi ces cibles du test Kaggle, ou retirer le filtre côté GC. À documenter dans le rapport.
- **Rôle de Zenodo** (voir ci-dessus).
- **Déséquilibre GC** : 2 athlètes = 67 % des fenêtres. Toujours rapporter la moyenne ± écart-type entre athlètes.

## Pour reproduire

`bash run_week1.sh` (ou le notebook Colab), puis commiter `results/real/`.
