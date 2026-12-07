# Apprendre l'allocation de Markowitz avec un réseau de neurones

**Projet de groupe, M2 ISF (Statistical and Financial Engineering), Université Paris Dauphine – PSL, cours de gestion des risques**

Auteurs : Félix Bouvier, Nathan Bounhoure, Ilan Mellul, Omar Guenoun

> **Question :** à partir de l'information disponible à la date *t*, peut-on prédire le portefeuille qui **sera** optimal (Sharpe maximal) sur les 63 jours de bourse suivants ?

---

## Résumé

- **Univers** : 15 actions du CAC 40 (tous secteurs) et un actif **CASH** rémunéré à l'Euribor 3M. Données quotidiennes de 2005 à 2025 (Yahoo Finance, FRED, BCE).
- **Cible** : l'« oracle » de Markowitz, c'est-à-dire le portefeuille long-only de Sharpe maximal sur les 63 jours futurs, avec une covariance de Ledoit-Wolf.
- **Features** : 160 variables calculées uniquement sur le passé. On y trouve le momentum, la volatilité, le drawdown et la corrélation au CAC de chaque action, la structure de corrélation du marché et des variables macro (VIX, pente des taux, spread de crédit, Euribor).
- **Modèles comparés** : k-NN (référence), MLP, U-Net 1D, LSTM et Transformer à encodeur partagé entre les actions.
- **Protocole** : validation croisée *walk-forward* purgée sur 4 plis (2006–2019), puis un test unique sur 2020–2025. Le backtest rééquilibre tous les 63 jours, compte 0,1 % de frais et fait la moyenne des 63 calendriers de rééquilibrage possibles.
- **Interprétabilité** : analyse SHAP du Transformer.

## Résultats sur le test (2020–2025)

| Stratégie | Sharpe | Rdt annuel | Perte max | Turnover / an | Actifs effectifs |
|---|---|---|---|---|---|
| **Transformer V1T** | **0,58** | 10,8 % | **−35 %** | 1,0 | 12,8 |
| Équipondéré | 0,57 | 11,5 % | −38 % | 0,3 | 15,0 |
| k-NN | 0,58 | 12,3 % | −42 % | 4,4 | 5,8 |
| U-Net | 0,53 | 10,3 % | −37 % | 1,0 | 12,0 |
| LSTM global V0 | 0,53 | 10,0 % | −36 % | 0,3 | 14,6 |
| MLP | 0,53 | 10,0 % | −36 % | 0,5 | 14,2 |
| Markowitz glissant 252 j | 0,37 | 7,1 % | −38 % | 3,7 | 3,3 |
| Markowitz glissant 63 j | 0,28 | 5,1 % | −43 % | 6,4 | 3,3 |
| *Oracle (plafond, connaît le futur)* | *3,29* | *75,7 %* | *−17 %* | *6,3* | *3,4* |

**Principaux enseignements**

1. **L'oracle est très difficile à imiter.** Il est concentré et change presque entièrement d'un trimestre à l'autre. Les réseaux apprennent donc la prudence et produisent des portefeuilles diversifiés.
2. **L'architecture compte plus que la quantité d'information.** Un encodeur partagé entre les actions, qui résume toute l'année, imite le mieux l'oracle. Le MLP final ne lit que 10 variables de régime de marché.
3. **Le Transformer est le seul réseau au niveau de l'équipondéré**, avec la plus faible perte maximale. Les écarts de Sharpe restent toutefois inférieurs à l'incertitude de mesure, comme dans DeMiguel, Garlappi et Uppal (2009).
4. **Les réseaux font nettement mieux que le Markowitz glissant « naïf »** : peu de transactions et pas de concentration extrême.
5. **Le modèle est interprétable** : le SHAP montre qu'il note chaque action sur son profil de risque passé et sur son lien au CAC.
6. **Les pertes MSE et Sharpe ne font pas mieux que l'entropie croisée**, qui sert de perte d'entraînement pour tous les réseaux.

## Structure du dépôt

```
.
├── BOUVIER_BOUNHOURE_MELLUL_GUENOUN.ipynb   # notebook principal (tout le projet)
├── data/
│   ├── raw/                  # prix (15 actions + CAC 40) et données macro
│   └── processed/N63_wmax1/  # features X, cibles Y, rendements, métadonnées
└── synthesis/
    ├── compare_models.ipynb  # comparaison des modèles
    ├── figures/
    └── resultats_final/      # résultats de validation croisée (.csv), SHAP, checkpoints des modèles (.pt)
```

Le notebook est construit sur un principe commun : un seul chargement des données, une seule normalisation (statistiques du train uniquement), une seule boucle d'entraînement, une seule validation croisée et un seul juge pour tous les modèles. Seule l'architecture change.

## Répartition du travail

| Partie | Auteur(s) |
|---|---|
| Données, features et cible | Omar Guenoun |
| Protocole commun (validation croisée, métriques) et k-NN | Ilan Mellul |
| MLP | Nathan Bounhoure |
| U-Net 1D | Omar Guenoun |
| Réseaux récurrents et Transformer | Félix Bouvier |
| Backtest | Nathan Bounhoure |
| Analyse SHAP | Félix Bouvier |

## Lancer le projet

```bash
git clone https://github.com/nathanbounhoure-tech/Allocation-de-portefeuille-par-r-seau-de-neurones.git
cd Allocation-de-portefeuille-par-r-seau-de-neurones
pip install -r requirements.txt
jupyter notebook BOUVIER_BOUNHOURE_MELLUL_GUENOUN.ipynb
```

Les modèles entraînés sont enregistrés dans `synthesis/resultats_final/checkpoints/` et sont rechargés automatiquement : le notebook s'exécute sans tout réentraîner.

## Technologies

Python · PyTorch · scikit-learn · SciPy · pandas · NumPy · SHAP · Matplotlib
