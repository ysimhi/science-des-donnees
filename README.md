# Science des données : analyse, régression, clustering et optimisation en Python

Travaux pratiques réalisés en binôme (Haoran PU et Yael SIMHI) dans le cadre d'un cours de science des données à Sorbonne Université (Faculté des Sciences, campus Pierre et Marie Curie).

Les six notebooks vont de l'exploration de données réelles jusqu'aux méthodes numériques qui servent de base à l'apprentissage automatique : régression par moindres carrés, k-moyennes et descente de gradient, chacun écrit à la main avec NumPy plutôt qu'appelé depuis une bibliothèque.

## Contenu

| # | Notebook | Thèmes | Données |
|---|----------|--------|---------|
| 1 | [Variables qualitatives](notebooks/01_variables_qualitatives_pandas.ipynb) | Pandas, NumPy, sélection et agrégation, tableaux de contingence, visualisation | Lieux d'intérêt de Paris (API Google Maps) |
| 2 | [Variables quantitatives et histogrammes](notebooks/02_variables_quantitatives_histogrammes.ipynb) | Statistiques descriptives, histogrammes, boîtes à moustaches, histogrammes 2D, analyse spatiale | Notes des lieux parisiens, données simulées |
| 3 | [Corrélation et régression linéaire](notebooks/03_correlation_regression_lineaire.ipynb) | Covariance, corrélation, moindres carrés (forme scalaire puis matricielle), régression multiple | Budget publicitaire et ventes |
| 4 | [Clustering](notebooks/04_clustering_kmeans.ipynb) | Algorithme des k-moyennes implémenté pas à pas, pureté des clusters, clustering géographique de Paris | Fruits, lieux d'intérêt, arrondissements |
| 5 | [Optimisation numérique](notebooks/05_optimisation_numerique.ipynb) | Dichotomie, point fixe, méthode de Newton, Newton alterné, descente de gradient appliquée à la régression | Fonctions tests, budget publicitaire |
| 6 | [Variables et lois discrètes](notebooks/06_variables_lois_discretes.ipynb) | Lois jointes et marginales, probabilités conditionnelles, espérance et variance, Bernoulli et binomiale | Données simulées |

## Ce que ces travaux montrent

- Passer d'une formule mathématique à une implémentation vectorisée (moindres carrés matriciels, gradient).
- Comparer des méthodes numériques sur leur vitesse de convergence.
- Évaluer un algorithme non supervisé quand on dispose d'une vérité terrain.
- Explorer et visualiser des données géolocalisées.

## Lancer les notebooks

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Les six notebooks sont complets et ont été ré-exécutés de bout en bout, sans erreur : toutes les figures et tous les résultats affichés sont ceux du code tel qu'il est écrit ici. L'exécution a été faite avec Python 3.13, pandas 3.0 et matplotlib 3.10.

Les fichiers de données fournis par l'équipe pédagogique (`poi-paris.csv`, `advertising.csv`, `fruits.csv`, `arrondissements.csv`) ne sont pas redistribués dans ce dépôt. Pour ré-exécuter les notebooks, placez-les dans le dossier `notebooks/`. Les résultats restent lisibles sur GitHub sans les relancer.

## Outils

Python 3, NumPy, Pandas, Matplotlib, Jupyter.
