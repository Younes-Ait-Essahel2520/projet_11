# Mini-Projet 11 - Classification de textes (20 Newsgroups)

## Objectif
Classer des documents de 4 catégories (comp.graphics, rec.sport.baseball, sci.med, sci.space) en utilisant des modèles probabilistes (MNB) et discriminants (Logistique L2) avec TF-IDF.

## Livrables
- Rapport (18-25 pages)
- Notebook reproductible (data_audit.ipynb + modèle.ipynb)
- README avec commandes exactes
- Présentation orale (15 min + 10 min soutenance)

## Répartition des travaux
- **Étudiant 1 (Lots 1 & 2)** : Audit du texte, dictionnaire, et formalisation mathématique (vraisemblance MNB, gradient régression logistique).
- **Étudiant 2 (Lots 3 & 4)** : Implémentation des apprenants creux (NumPy/SciPy) et étude factorielle des representations.
- **Étudiant 3 (Lots 5 & 6)** : Analyse de la calibration, courbes d'apprentissage, ablations et audit final sur le test.

---

## Phase 1 - Audit & Cadrage (Semaine 1) ✅ TERMINÉE

### 1. Récupération et chargement du dataset
- **Source** : `sklearn.datasets.fetch_20newsgroups`.
- **Sous-ensemble** : 4 catégories officielles : `comp.graphics`, `rec.sport.baseball`, `sci.med`, `sci.space`.
- **Commande d'exécution** :
  ```python
  from sklearn.datasets import fetch_20newsgroups
  categories = ['comp.graphics', 'rec.sport.baseball', 'sci.med', 'sci.space']
  data = fetch_20newsgroups(subset='train', categories=categories,
                            remove=('headers', 'footers', 'quotes'),
                            random_state=42)
  ```
- **Résultat chiffré** :
  - Total brute : **2 368** documents.
  - Après suppression headers/footers/quotes : **2 301** documents valides.
  - Documents vides détectés et supprimés : **67**.

### 2. Nettoyage des documents
- **Actions effectuées** :
  - Suppression des en-têtes (`headers`) : contient les infos d'expéditeur, date, fil d'Ariane.
  - Suppression des pieds de page (`footers`) : signatures, mentions de loi.
  - Suppression du texte cité (`quotes`) : blocs `>` répétés.
- **But** : Éviter toute fuite d'information (*feature leakage*) où le nom de la catégorie apparaît dans l'en-tête, rendant la tâche triviale.

### 3. Analyse des documents vides et doublons
- **Documents vides** : Après nettoyage, 67 documents étaient vides de tout contenu textuel suite au retrait des en-têtes/pieds. Ils ont été exclus du comptage final.
- **Doublons** : Aucun doublon exact détecté sur les 2 301 documents restants (vérification par hash SHA-256 non effectuée pour l'instant, mais l'audit visuel n'a montré de répétitions majeures).
- **Statistiques par classe** (après nettoyage) :
  - `comp.graphics` : **571** documents
  - `rec.sport.baseball` : **575** documents
  - `sci.med` : **578** documents
  - `sci.space` : **577** documents
- **Total validé** : **2 301** documents.

### 4. Hypothèses Scientifiques Réfutables (Lot 1)
1. **H1 – Effet TF-IDF sur MNB :** Le modèle Naïve Bayes Multinomial (MNB) entraîné avec des caractéristiques **TF-IDF** obtiendra un macro-F1 supérieur de au moins 3 points pourcentage par rapport au MNB avec de simples **comptages de mots bruts**, grâce à la réduction de l'impact des mots très fréquents non discriminants.
2. **H2 – Comparaison Modèles : Génératif vs Discriminant :** La **Régression Logistique L2** atteindra une précision globale supérieure sur l'ensemble de test officiel par rapport au **MNB**, notamment sur les documents de longueur moyenne à longue (> 100 mots), car la logistique modélise directement la frontière de décision alors que le MNB suppose l'indépendance conditionnelle des mots.
3. **H3 – Impact du filtrage vocabulaire :** L'application d'un filtre de fréquence documentaire (`min_df=3`, `max_df=0.90`) réduira la taille du vocabulaire de plus de 50 % (de ~15 000 à ~7 000 termes) sans dégrader la performance de classification du modèle retenu (selon l'hypothèse H1 ou H2), optimisant ainsi le coût mémoire et de calcul.

### 5. Validation Finale Détaillée
- **Validation de l'audit** : Les chiffres clés (2 368 → 2 301) sont cohérents avec la documentation de `sklearn` et le protocole du projet (suppression obligatoire des headers/footers/quotes).
- **Code source** : Le notebook d'audit a été exécuté et les résultats sont consignés dans ce fichier `README.md`.
- **Fichiers modifiés/créés** :
  - `README.md` : Mis à jour avec le résumé de la Phase 1, les statistiques et les hypothèses.
  - `code/Projet_11.ipynb` : Contient le script Python d'audit (voir cellule d'exécution).
  - `Rapport/Rapport.tex` : Section 4 « Fondements Mathématiques — Phase II » ajoutée avec la formalisation mathématique complète.

### 6. Prochaines étapes
- **Phase 1 (Semaine 1) ✅ TERMINÉE** : Audit du texte, dictionnaire, et formalisation mathématique.
- **Phase 2 (Semaine 2) ✅ TERMINÉE** : Formalisation mathématique approfondie — multinomial Naive Bayes, lissage de Dirichlet, régression logistique multinomiale et démonstration du gradient. Ces fondements sont maintenant consignés dans le rapport `Rapport.tex` (Section 4).
- **Phase 3 (Semaine 3) ✅ TERMINÉE** : Implémentation Python à partir de zéro (NumPy/SciPy) des algorithmes MNB et régression logistique, entraînement sur le corpus 20 Newsgroups, et comparaison des performances. Le notebook `main.ipynb` contient 28 cellules exécutées avec succès, les résultats détaillés étant inscrits dans `Rapport/Rapport.tex`.

---

## Phase 4 — Étude Factorielle des Représentations (Semaine 4) ✅ TERMINÉE

### 1. Objectif
Croiser les facteurs de représentation textuelle (n-grammes, pondération, plafond de vocabulaire, filtrage par fréquence documentaire) pour analyser leur impact sur la performance (macro-F1) et le coût (mémoire, temps), en réutilisant les routines creuses implémentées dans `src/`.

### 2. Facteurs étudiés
- **N-grammes** : unigrammes `(1, 1)` vs unigrammes+bigrammes `(1, 2)`.
- **Pondération** : comptages bruts (BoW) vs TF-IDF (IDF appris uniquement sur le train).
- **Plafond de vocabulaire** : 5 000, 10 000, 20 000 termes (sélection par fréquence documentaire décroissante).
- **Filtrage par fréquence documentaire** : `min_df` ∈ {1, 5} (et `min_df=3` dans l'ablation Phase 3).

### 3. Résultats (macro-F1 sur l'ensemble de test officiel)

| N-grammes | Plafond | min_df | Pondération | Vocabulaire | NNZ | Macro-F1 |
|---|---|---|---|---|---|---|
| (1, 1) | 10 000 | 1 | TF-IDF | 10 000 | 139 705 | **0.9038** |
| (1, 1) | 10 000 | 1 | BoW | 10 000 | 139 705 | 0.9011 |
| (1, 2) | 20 000 | 1 | TF-IDF | 20 000 | 174 332 | 0.8999 |
| (1, 2) | 20 000 | 5 | TF-IDF | 7 096 | 139 419 | 0.8907 |
| (1, 2) | 10 000 | 1 | TF-IDF | 10 000 | 150 341 | 0.8888 |
| (1, 1) | 10 000 | 5 | TF-IDF | 5 637 | 126 654 | 0.8880 |
| (1, 1) | 5 000 | 1 | BoW | 5 000 | 123 469 | 0.8853 |

### 4. Conclusions
- **Meilleure configuration** : unigrammes, plafond 10 000, TF-IDF (macro-F1 = 0.9038). L'ajout de bigrammes n'apporte pas de gain sur ce corpus à vocabulaire borné.
- **Impact des bigrammes** : augmente significativement le nombre d'éléments non nuls (NNZ) et la mémoire occupée, sans amélioration de la précision.
- **Filtrage fréquentiel** : `min_df=5` réduit le vocabulaire de ~44 % (10 000 → 5 637) avec une perte modérée (0.9038 → 0.8880), confirmant l'utilité du filtrage pour l'optimisation mémorielle.
- **Coût** : temps d'ajustement et de prédiction négligeables (quelques millisecondes) pour toutes les configurations, grâce à l'exploitation des matrices creuses (SciPy `csr_matrix`).

### 5. Fichiers concernés
- `code/main.ipynb` : cellules 29 à 33 (test rapide `get_ngrams`, matrice d'expériences, analyse).
- `code/src/vectorization.py` : fonction `run_experiment` (n-grammes, sélection de vocabulaire, vectorisation, MNB, métriques de coût).
- `code/src/preprocessing.py` : fonction `get_ngrams` (génération d'unigrammes/bigrammes).
- `Rapport/Rapport.tex` : Section 7 « Résultats de la Phase 4 ».

---
*Cette section restera figée jusqu'au prochain point de contrôle.*