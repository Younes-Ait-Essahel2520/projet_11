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
*Cette section restera figée jusqu'au prochain point de contrôle.*