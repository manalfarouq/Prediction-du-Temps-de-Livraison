# Prédiction du temps de livraison

Estimer la durée d'une livraison en minutes à partir de la distance, de la météo, du trafic, du véhicule, du temps de préparation et de l'expérience du livreur.

## Résultats

| Modèle | Erreur moyenne, test | R², test | Erreur moyenne, validation croisée |
|---|---|---|---|
| **SVR (retenu)** | **5,84 min** | **0,821** | **6,53 min** |
| Random Forest | 6,98 min | 0,768 | 8,05 min |

Le SVR est retenu : son erreur est la plus basse sur le test et en validation croisée. L'erreur à attendre est plutôt de 6 à 7 minutes.

## Méthode

Jeu de données de 1 000 livraisons. Les variables numériques sont normalisées (`StandardScaler`), les catégories encodées (`OneHotEncoder`), les variables les plus utiles gardées avec `SelectKBest`, et les paramètres choisis par `GridSearchCV`.

## Démarrage

```bash
git clone https://github.com/manalfarouq/Prediction-du-Temps-de-Livraison.git
cd Prediction-du-Temps-de-Livraison
pip install -r requirements.txt jupyter
cd src && jupyter notebook main.ipynb
```

| Fichier | Contenu |
|---|---|
| `src/main.ipynb` | exploration, entraînement et comparaison |
| `src/pipeline.py` | fonctions utilisées par le notebook |
| `data/dataset.csv` | données des livraisons |
| `tests/test_pipeline.py` | test de la chaîne SVR |

## Tests

`pytest -v` s'exécute à chaque push sur `main` avec GitHub Actions. Le test vérifie que la chaîne d'entraînement fonctionne sur des données aléatoires ; il ne contrôle pas le score du vrai modèle.

## Limites

- Petit jeu de données, et un seul découpage pour les scores de test.
- Le modèle entraîné n'est ni enregistré ni exposé par une API.
