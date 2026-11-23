# Semaine 1 — note de décision (23 novembre 2026)

## Décision : plan B

| Critère (fixé avant de regarder) | Seuil | Observé | |
|---|---|---|---|
| Vraies cibles lactate avec 300 s d'historique | ≥ 50 | ~130 | ✅ |
| Sujets distincts dans le jeu lactate | ≥ 4 | 1 (probable) | ❌ |

Avec un seul sujet, aucun résultat de phase 2 ne peut prétendre généraliser à d'autres cyclistes.
La validation possible est **leave-one-session-out sur 3 séances** d'une même personne.

**Conséquences pour le papier**
1. Le cœur devient la **phase 1** : puissance → FC, LSTM vs Transformer, ~20 k fenêtres disjointes
   (~100 k avec un pas de 60 s), 9 athlètes, leave-one-athlete-out. Résultat solide et publiable dans le rapport.
2. La **phase 2** reste, présentée comme une étude de faisabilité intra-sujet : pré-entraîné vs de zéro vs
   ridge, 3 plis × 3 seeds, avec l'honnêteté sur N. Formulation suggérée pour le rapport :
   *« an intra-subject feasibility study (n ≈ 130 blood samples, 3 sessions) »*.
3. **Piste pour sauver le plan A** : le jeu Zenodo 10841412 (285 tests incrémentaux en vélo, plusieurs
   sujets, lactate par palier de 3 min, CC BY 4.0). À ouvrir en semaine 2 : si les paliers et la FC sont
   exploitables, il devient le jeu de phase 2 multi-sujets, Kaggle restant l'étude intra-sujet.

## Ce qui est fait

- Inventaire réel des deux jeux : `docs/inventaire_donnees.md`.
- Pipeline complet et testé (32 tests) : chargement, détection des vrais instants de prélèvement,
  nettoyage GC, fenêtres, découpages sans fuite, compatibilité, baselines.
- Vérifié de bout en bout sur données synthétiques (`bash run_week1.sh --synthetic`).

## Ce qui reste à faire pour clore la semaine 1 (≈ 15 min)

1. `bash run_week1.sh` (ou le notebook Colab) sur les vraies données.
2. Vérifier dans `results/real/detection_prelevements.png` que les points rouges tombent sur les
   « nœuds » de la courbe de lactate et que la détection est marquée *fiable* pour les 3 séances.
3. Lire `results/real/compatibilite.txt` et `baselines_resume.txt`, commiter `results/real/`.

## Points d'attention relevés

- **Fenêtres au repos** : les ~8 premières minutes de chaque séance Kaggle sont à 0 W. Elles sont
  exclues du préentraînement GC (filtre > 50 % de zéros). Deux options pour la semaine 3 :
  exclure aussi ces cibles du test Kaggle, ou retirer le filtre côté GC. À décider en équipe, à
  documenter dans le rapport.
- **Déséquilibre GC** : 2 athlètes = 67 % des fenêtres. Rapporter les métriques par athlète
  (moyenne ± écart-type entre athlètes), pas seulement la moyenne poolée.
- **Normalisation FC** : %FCmax de l'athlète (calibration connue en pratique). Une ablation « FC brute »
  coûte une ligne de config (`hr_norm: none`).
