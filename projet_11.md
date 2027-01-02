# Master en Intelligence Artificielle : Apprentissage automatique classique

*Analyse mathématique et comparaisons de jeux de données*

## Ce que chaque équipe doit expliquer

Énoncer le problème d'apprentissage, les hypothèses, l'objectif ou le modèle probabiliste, l'algorithme d'optimisation, la règle d'arrêt et la règle de prédiction. Démontrer les principales formules de chaque méthode comparée. Expliquer l'effet des hyperparamètres, le coût de calcul et au moins un cas d'échec. Un appel de bibliothèque sans interprétation mathématique est insuffisant.

## Protocole expérimental commun

### Préparation des données et sélection de modèle

1. Consigner la version exacte du jeu de données, la date de téléchargement, la cible, la taille de l'échantillon après nettoyage, les types de prédicteurs et les valeurs manquantes. Supprimer les identifiants et expliquer chaque transformation. Utiliser des caractéristiques tabulaires, des comptages ou le TF–IDF ; les caractéristiques neuronales sont hors périmètre.
2. Pour les jeux de données supervisés ordinaires, réserver 20 % comme ensemble de test intact. Utiliser une validation croisée imbriquée sur les 80 % restants pour comparer les méthodes : trois plis externes et trois plis internes pour le réglage. Sélectionner ensuite la configuration finale par validation croisée à trois plis sur l'ensemble de développement complet. Utiliser la stratification pour la classification et des plis identiques pour toutes les méthodes. Lorsque le groupement, un découpage officiel, la rareté des étiquettes ou la chronologie importent, suivre plutôt le protocole propre au projet ; utiliser des fenêtres d'entraînement antérieures pour le réglage chronologique.
3. Ajuster l'imputation, la standardisation, la sélection de caractéristiques, l'expansion polynomiale suivie de la mise à l'échelle, le vocabulaire textuel et la réduction de dimension à l'intérieur de chaque pli d'entraînement. Appliquer la transformation apprise à son pli de validation. Ne jamais ajuster ces opérations sur l'ensemble de test.
4. Déclarer à l'avance de petites grilles de recherche et des budgets de recherche à peu près comparables. Inclure une référence de régression par la moyenne d'entraînement ou une référence de classification majoritaire/a priori. Régler les seuils uniquement sur les données de validation. Rapporter à la fois le coût de recherche et le coût final d'ajustement/prédiction.
5. Présenter la moyenne et l'écart-type sur les plis externes comme variabilité descriptive ; les plis sont dépendants. Choisir la métrique principale à l'avance, réajuster la configuration retenue sur l'ensemble de développement et évaluer une seule fois sur l'ensemble de test. Les intervalles bootstrap appariés facultatifs sur les exemples de test exigent une hypothèse appropriée d'échantillonnage indépendant ; utiliser des blocs ou des groupes si nécessaire.

### Protocoles spéciaux

**Partitionnement (13–15).** Les étiquettes sont masquées pendant le prétraitement, la sélection des paramètres et l'élaboration de l'interprétation. Utiliser des critères internes et la stabilité entre graines ou sous-échantillons. Calculer l'ARI/NMI par rapport aux étiquettes de référence uniquement après avoir figé les choix. Les classes de référence ne coïncident pas nécessairement avec les groupes naturels. Indiquer que l'analyse est descriptive lorsque toutes les observations entrent dans le partitionnement.

**Réduction de dimension (16–18).** Ajuster chaque représentation uniquement sur les observations d'entraînement pour la prédiction en aval. Garder le classifieur en aval et son budget de réglage fixes d'une représentation à l'autre. Un nuage de points bidimensionnel à lui seul ne prouve pas l'utilité de la représentation apprise.

**Apprentissage semi-supervisé (19–20).** Isoler d'abord un ensemble de test. Dans les données de développement, révéler un petit sous-ensemble étiqueté stratifié et masquer les étiquettes restantes. Les étiquettes masquées ne peuvent guider ni le prétraitement ni la sélection de modèle. Répéter la sélection des étiquettes avec 10 graines et utiliser les mêmes masques pour toutes les méthodes. Comptabiliser toutes les étiquettes utilisées pour le réglage ou la calibration, et rapporter les courbes d'apprentissage en fonction du nombre réel d'étiquettes révélées. Le projet 19 utilise un graphe transductif déclaré ; le projet 20 utilise un ensemble de test inductif.

## Implémentation et remise

Implémenter les deux routines ou composants principaux nommés dans chaque programme de travail détaillé, en utilisant NumPy/SciPy avec uniquement les sous-routines explicitement autorisées. Les valider sur de petits cas contrôlés par rapport à des références, y compris des vérifications de l'objectif, des contraintes ou des invariants le cas échéant. Les autres modèles comparés peuvent utiliser une bibliothèque non neuronale de confiance.

Remettre les livrables des huit semaines précisés ci-dessous. Inclure les démonstrations complètes, les preuves de vérification, les résultats de comparaison, les ablations, les cas d'échec et une discussion des raisons pour lesquelles les méthodes diffèrent. Ne rapporter que les résultats réellement obtenus ; aucune valeur de performance attendue n'est fournie ici.

## Contrat de projet de huit semaines

**Unité de travail.** Chaque équipe d'exactement trois étudiants réalise l'un des 20 projets. Le sujet initial, le jeu de données et les méthodes principales restent fixes. Le programme de travail détaillé et l'étude avancée qui suivent chaque énoncé initial sont des composantes obligatoires du même travail.

**Charge de travail.** Prévoir huit semaines, à raison de 8 à 10 heures par étudiant et par semaine, en équipes d'exactement trois. Chaque étudiant contribue environ 64 à 80 heures, soit 192 à 240 heures-étudiant par équipe. Utiliser le tableau des responsabilités propre au projet, partager les tâches mathématiques et d'implémentation, et tenir un journal des contributions. Chaque étudiant doit être capable d'expliquer l'intégralité du modèle et du protocole d'évaluation.

| Semaine | Travail principal | Éléments à remettre |
|:---:|---|---|
| 1 | Audit du jeu de données, définition de la tâche, lecture de la littérature et conception des expériences | Dictionnaire des données, audit des fuites, trois hypothèses et plan de travail |
| 2 | Formulation mathématique et démonstrations choisies | Notes de démonstration, hypothèses et spécification des données synthétiques |
| 3 | Première implémentation principale et vérification sur petits cas | Algorithme, règles d'arrêt et contrôles de concordance avec la référence |
| 4 | Seconde implémentation principale et références complètes | Tableau de référence reproductible et démonstration de mi-parcours |
| 5 | Sélection équitable des hyperparamètres et comparaisons principales | Journal de recherche, plis d'évaluation appariés et résultats provisoires |
| 6 | Tests de résistance contrôlés, ablations et étude computationnelle | Matrice d'expériences, cas d'échec et protocole final figé |
| 7 | Évaluation finale verrouillée et interprétation des résultats | Tableaux finaux, résumés d'incertitude appropriés et audit des erreurs |
| 8 | Rédaction, conditionnement pour la reproductibilité et soutenance orale | Rapport, code/notebooks, diapositives et relevé des contributions individuelles |

## Norme obligatoire pour chaque projet

1. Formuler trois hypothèses réfutables. Identifier la comparaison, le résultat mesuré et la condition d'échec anticipée avant de lancer les expériences finales. Une hypothèse peut être rejetée ; l'exactitude et l'interprétation comptent davantage qu'un classement favorable.
2. Développer les mathématiques de chaque méthode principale et réaliser au moins deux argumentations substantielles issues de l'étude avancée propre au projet. Les théorèmes standard peuvent être cités avec leurs hypothèses, mais les démonstrations et applications de l'équipe doivent être explicites.
3. Implémenter les deux routines ou composants principaux nommés. L'algèbre linéaire vectorisée, les opérations creuses, l'optimisation générique et les sous-routines explicitement autorisées sont permises. Une surcouche autour d'un estimateur de bibliothèque ne satisfait pas l'exigence d'implémentation à partir de zéro.
4. Réaliser la matrice d'expériences propre au projet. Utiliser un criblage par étapes sur les données de développement pour éviter un produit cartésien complet inutilement coûteux. Conserver toutes les comparaisons clés, répéter les configurations retenues désignées et consigner les budgets réels de recherche et de calcul.
5. Fournir au moins une étude synthétique contrôlée, une comparaison sur données réelles, une ablation, une analyse d'échec et une analyse du temps d'exécution et de la mémoire. Les exemples synthétiques expliquent des mécanismes ; ils ne remplacent pas le jeu de données attribué.

## Remise finale

Remettre un rapport d'environ 18 à 25 pages hors annexes mathématiques et de code, un notebook reproductible accompagné de fichiers sources organisés, un README avec les commandes exactes et les versions des paquets, les configurations et résultats d'expériences enregistrés, et une présentation de 15 minutes avec environ cinq minutes par étudiant, suivie d'une soutenance de 10 minutes impliquant les trois étudiants. Inclure au moins six figures informatives et quatre tableaux de résultats, adaptés aux questions scientifiques plutôt que remplis de variantes redondantes.

**Exigences de calcul.** Un ordinateur portable avec CPU devrait suffire. Utiliser des matrices creuses, des sous-ensembles bornés, une recherche par étapes et la mise en cache lorsque c'est justifié. Déclarer toute réduction de budget avant l'évaluation finale et conserver toutes les familles d'études obligatoires. Des algorithmes supplémentaires, de grandes grilles ou de longs rapports ne compensent pas un raisonnement faible ou une évaluation invalide.

## Organisation pour exactement trois étudiants

**Une équipe, un projet, huit semaines.** La charge de travail et la difficulté sont définies pour trois étudiants travaillant ensemble pendant les deux mois. Les 20 projets conservent tous leur analyse mathématique, leurs deux implémentations principales, leur comparaison sur données réelles, leurs expériences contrôlées et leur analyse d'échec.

### Responsabilité principale et compétences partagées

Chaque projet comporte six lots de travail numérotés. Le tableau des responsabilités de son programme détaillé attribue deux lots à chaque étudiant, en reprenant les intitulés réels des tâches de ce projet. Un responsable organise le travail, prépare la première version et répond à la relecture ; les trois étudiants contribuent au résultat complet.

| Étudiant | Lots principaux | Preuves individuelles exigées |
|:---:|---|---|
| 1 | Lots 1 et 2 : définition de la tâche et des données, et fondements mathématiques | Audit des données et des hypothèses ; notes de démonstration ; une vérification numérique ou analytique validée |
| 2 | Lots 3 et 4 : implémentation principale et son étude contrôlée | Algorithmes principaux fonctionnels ; preuves de vérification ; diagnostics de convergence ou numériques |
| 3 | Lots 5 et 6 : comparaison, interprétation et analyse d'échec | Résultats d'expériences reproductibles ; analyse d'incertitude et de coût ; conclusions défendables |

Les descriptions des lots priment sur ces résumés généraux des rôles : leur contenu varie selon le projet. Les deux implémentations à partir de zéro doivent être comprises et relues conjointement. Chaque étudiant doit contribuer aux mathématiques, au code et à l'interprétation, même lorsqu'un autre membre dirige cette partie.

### Cycle de relecture croisée

L'étudiant 2 relit les hypothèses et les démonstrations de l'étudiant 1 ; l'étudiant 3 relit les implémentations et la vérification de l'étudiant 2 ; l'étudiant 1 relit la conception de l'évaluation et l'interprétation de l'étudiant 3. Résoudre ensemble les commentaires de relecture. Avant de figer l'expérience finale, échanger une tâche pratique afin que chaque membre puisse reproduire de manière indépendante le résultat d'un autre membre.

### Travail commun à chaque point de contrôle

Aux semaines 2, 4, 6 et 8, remettre une version intégrée accompagnée d'un court tableau des contributions indiquant ce que chaque étudiant a produit, relu et corrigé. Ne pas remettre trois rapports déconnectés. Approuver conjointement le découpage des données, le budget de sélection des paramètres, les configurations finales et l'interprétation avant d'accéder aux étiquettes de l'évaluation finale.

## Présentation et soutenance individuelle

Utiliser environ cinq minutes par étudiant dans la présentation de 15 minutes. Les trois étudiants répondent aux questions pendant la soutenance de 10 minutes qui suit. Chacun doit être capable de démontrer une formule centrale, d'expliquer un algorithme principal, de justifier le protocole d'évaluation et d'interpréter un cas d'échec. L'évaluateur peut demander à tout membre de reproduire un petit résultat numérique ou d'expliquer du code dirigé par un autre membre.

## Effort équilibré

Utiliser le budget individuel de 64 à 80 heures pour équilibrer les tâches selon leur difficulté, y compris l'implémentation, l'étude mathématique, la vérification, les expériences et la rédaction. Maintenir les mêmes exigences scientifiques pour l'équipe. Ajuster la répartition des sous-tâches lorsqu'un lot prend plus de temps que prévu, et consigner l'ajustement dans le journal des contributions.

---

# Mini-projet 11 / Classification

## Classification de textes avec comptages et TF–IDF

**Jeu de données et question.** Utiliser un sous-ensemble fixe de quatre catégories de 20 Newsgroups. Les catégories sont `comp.graphics`, `rec.sport.baseball`, `sci.med` et `sci.space`. Des modèles probabilistes et linéaires simples peuvent-ils distinguer les thèmes ?

**Méthodes.** Bayes naïf multinomial (MNB) et régression logistique multinomiale régularisée L2, chacun testé avec des caractéristiques de comptage et TF–IDF.

## Développement mathématique

Pour un vecteur de comptage de mots $x \in \mathbb{N}^V$, démontrer le score MNB

$$
\delta_c(x) = \log \pi_c + \sum_{j=1}^{V} x_j \log \theta_{cj},
\qquad
\hat{\theta}_{cj} = \frac{N_{cj} + \alpha}{\sum_{v=1}^{V} N_{cv} + \alpha V},
\qquad \alpha > 0.
$$

Expliquer le lissage additif comme une estimation par la moyenne a posteriori sous un a priori de Dirichlet symétrique, son lien avec les pseudo-comptes et la manière dont il évite les probabilités nulles. Expliquer que l'application de MNB au TF–IDF est une extension pratique qui dépasse son modèle génératif à comptages entiers.

Définir la fréquence documentaire $\mathrm{df}_j$ et une convention TF–IDF précise, par exemple

$$
\mathrm{idf}_j = \log\!\left(\frac{1+n}{1+\mathrm{df}_j}\right) + 1,
$$

avec normalisation optionnelle des lignes. Pour la régression logistique, démontrer

$$
p(c \mid x) = \frac{\exp(b_c + w_c^{\top} x)}{\sum_d \exp(b_d + w_d^{\top} x)},
\qquad
J = -\frac{1}{n} \sum_i \log p(y_i \mid x_i) + \frac{\lambda}{2} \sum_c \lVert w_c \rVert^2 .
$$

Obtenir son gradient et expliquer l'identifiabilité des paramètres au moyen d'une classe de référence ou d'une contrainte équivalente.

## Expériences et comparaison

1. Utiliser le découpage officiel entraînement/test. Charger les messages bruts après suppression des en-têtes, des pieds de message et du texte cité ; apprendre le vocabulaire et l'IDF uniquement à partir des plis d'entraînement.
2. Comparer MNB/comptages, MNB/TF–IDF, logistique/comptages et logistique/TF–IDF avec un plafond de vocabulaire fixe, par exemple 10 000 termes.
3. Régler le lissage ou la régularisation à l'intérieur de l'ensemble d'entraînement officiel. Rapporter le macro-F1, le rappel par classe, les matrices de confusion, le temps d'exécution et la taille de la matrice creuse.
4. Interpréter les termes discriminants et examiner les erreurs de classification sans réviser le modèle retenu après avoir vu les erreurs de test.

**Exigence d'implémentation.** Réaliser les deux routines ou composants principaux figurant dans le programme de travail détaillé ci-dessous ; l'énoncé initial indique le point de départ.

**Résultats attendus.** Comparaison à quatre configurations, ablation sur la taille du vocabulaire, démonstrations et exemples d'erreurs interprétables.

---

# Projet 11 / Programme de travail détaillé

## Ce que l'équipe doit faire

Développer un classifieur de documents interprétable et analyser la relation entre représentation, lissage, régularisation, parcimonie et calcul. Conserver les quatre catégories initiales de 20 Newsgroups et le découpage officiel. Le travail doit expliquer pourquoi un modèle génératif de mots simple peut rivaliser avec un modèle discriminant malgré des hypothèses d'indépendance irréalistes.

## Lots de travail obligatoires

1. **Auditer le texte et les métadonnées.** Supprimer de manière cohérente les en-têtes, les pieds de message et le texte cité. Examiner les documents vides, les messages en double, les fréquences des classes et la croissance du vocabulaire sur les données d'entraînement. Documenter la tokenisation, les mots vides, la fréquence documentaire minimale et le traitement des mots de test inconnus.
2. **Développer les deux modèles statistiques.** Démontrer la vraisemblance MNB, les statistiques suffisantes, les probabilités de mots lissées et la prédiction par log-probabilité a posteriori. Développer l'entropie croisée logistique multinomiale, le gradient, la régularisation et les contraintes sur les paramètres. Expliquer pourquoi le TF–IDF n'est pas un modèle générateur de comptages entiers.
3. **Implémenter deux apprenants creux.** Implémenter MNB et un solveur logistique multinomial à base de gradient utilisant des produits de matrices creuses. Utiliser un log-sum-exp stable et des critères d'arrêt. Comparer les valeurs de l'objectif, les probabilités et les prédictions avec des modèles de référence après avoir aligné les conventions de normalisation et de constante.
4. **Mener une étude factorielle des représentations.** Croiser comptages et TF–IDF avec des caractéristiques unigrammes et unigrammes/bigrammes, des plafonds de vocabulaire et un filtrage par fréquence documentaire. Restreindre la sélection aux plis d'entraînement. Consigner la taille du vocabulaire, le nombre d'éléments non nuls, les estimations du stockage matriciel maximal et les coûts d'ajustement et d'interrogation.
5. **Étudier les preuves et la calibration.** Comparer les erreurs par classe, la qualité des probabilités, les effets des mots rares et les documents très courts. Expliquer les principaux termes discriminants à partir de la contribution réelle au score de chaque modèle. Inclure une ablation supprimant les termes thématiques dominants pour tester si les conclusions dépendent d'un petit fragment du vocabulaire.
6. **Étudier l'efficacité d'apprentissage.** Construire des courbes d'apprentissage stratifiées et des strates de longueur de document à partir de choix faits uniquement sur l'entraînement. Comparer le lissage et la régularisation sur des échantillons d'entraînement plus petits. Figer toutes les configurations avant d'examiner les erreurs sur le test officiel, et rapporter ces erreurs sous forme d'audit.

## Périmètre et responsabilités

Les six lots sont tous obligatoires. Utiliser les méthodes de référence de l'énoncé initial et les extensions propres au projet ci-dessus. Répartir les tâches entre les membres de l'équipe, mais vérifier mutuellement les démonstrations et l'implémentation de chacun. Consigner les exécutions échouées, les hypothèses modifiées et les protections numériques justifiées.

### Responsabilités des trois étudiants

| Étudiant | Lots dirigés | Responsabilité propre au projet |
|:---:|:---:|---|
| 1 | 1 et 2 | Auditer le texte et les métadonnées ; développer les deux modèles statistiques |
| 2 | 3 et 4 | Implémenter deux apprenants creux ; mener une étude factorielle des représentations |
| 3 | 5 et 6 | Étudier les preuves et la calibration ; étudier l'efficacité d'apprentissage |

Les trois étudiants relisent mutuellement les autres lots et préparent ensemble l'analyse avancée, le rapport final et la soutenance. Chaque étudiant doit contribuer aux mathématiques, au code et à l'interprétation.

---

# Projet 11 / Analyse avancée et achèvement

## Mathématiques, expériences et jalons

### Étude mathématique avancée

Démontrer la loi a posteriori de Dirichlet pour la distribution des mots de chaque classe et distinguer sa moyenne a posteriori de son estimation du maximum a posteriori. Démontrer le gradient de la régression logistique multinomiale sous forme matricielle et montrer la convexité de la log-vraisemblance négative ; discuter l'invariance par ajout d'un vecteur de score commun à toutes les classes. Pour le MNB binaire, démontrer l'expression linéaire des log-cotes

$$
\log \frac{p(1 \mid x)}{p(0 \mid x)} = \log \frac{\pi_1}{\pi_0} + \sum_j x_j \log \frac{\theta_{1j}}{\theta_{0j}} .
$$

Expliquer comment cette forme commune de score linéaire peut découler de principes d'estimation différents. Analyser le calcul en termes de nombre d'éléments non nuls au lieu de traiter la matrice de documents comme dense.

### Matrice d'expériences minimale

| Facteur | Étude exigée |
|---|---|
| Pondération | Comptages contre TF–IDF avec une convention de normalisation fixe |
| Vocabulaire | Au moins trois plafonds et deux seuils de fréquence |
| Contexte | Unigrammes contre unigrammes plus bigrammes |
| Apprentissage | Au moins quatre tailles d'entraînement étiqueté |
| Modèle | Recherche du lissage MNB et de la pénalité logistique à budgets appariés |
| Ablation | Suppression des mots dominants et strates de documents courts |

Mener un plan par étapes justifié plutôt que toutes les combinaisons possibles de facteurs. Pour les comparaisons bruitées ou aléatoires, réutiliser les mêmes réalisations de données, masques ou perturbations pour toutes les méthodes concurrentes. Garder figés tous les choix de l'évaluation finale.

### Points de contrôle propres au projet

| Fin de semaine | Éléments exigés au point de contrôle |
|:---:|---|
| 2 | Audit du corpus, démonstrations des vraisemblances et protocole textuel figé |
| 4 | Implémentations creuses de MNB et de la logistique vérifiées par rapport à la référence |
| 6 | Étude des représentations, de l'apprentissage et des ablations avec mesures de coût |
| 8 | Audit du test officiel et comparaison finale interprétable des modèles |

## Preuves d'achèvement et soutenance orale

Fournir un tableau représentation par classifieur, des courbes d'apprentissage, une analyse de calibration et d'erreur par classe et des exemples de contribution des mots. Indiquer explicitement les changements de vocabulaire et de représentation afin que les gains ne soient pas attribués à tort au seul classifieur. Chaque membre de l'équipe doit être capable de reconstituer une démonstration centrale, de justifier le découpage et le protocole de sélection, d'interpréter un cas d'échec et de reproduire un tableau principal à partir des configurations enregistrées.
