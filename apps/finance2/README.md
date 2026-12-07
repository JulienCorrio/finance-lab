# QuantBacktest Pro

Application éducative de backtesting multi-actifs avec une API FastAPI et une interface web. Les indicateurs techniques sont calculés avec la bibliothèque `ta` et pandas. Les cours viennent de yfinance, avec Stooq en solution de repli.

## Fonctionnalités

- Portefeuilles à pondérations fixes ou règles techniques dynamiques.
- Optimisation de grilles avec sélection sur une période d'entraînement chronologique et évaluation séparée sur la période de test.
- Stratégies Turtle, Dual Thrust et multi-facteurs.
- Frais, slippage, métriques de performance et rapports HTML.

Le score du solveur est celui de l'objectif choisi dans la requête : Sharpe, rendement total, Calmar ou taux de réussite. Les paramètres sont retenus sur le train uniquement. Une combinaison doit compter au moins deux trades clôturés pour être admissible. La taille d'une grille est limitée à 5 000 combinaisons. Le partage par défaut est 70 % train et 30 % test.

## Structure et API

- `backend/` : accès aux données, stratégies, backtesting, métriques et solveur.
- `static/` : interface web.
- `tests/` : tests unitaires, contrats API et test réseau opt-in.

Endpoints principaux : `GET /api/health`, `GET /api/universes`, `GET /api/indicators`, `GET /api/tickers/search`, `POST /api/backtest/run`, `POST /api/solver/run`, `POST /api/qbot/screener`, `POST /api/qbot/multifactor/run`, `POST /api/qbot/strategy/run` et `GET /api/report/{report_id}`. La documentation interactive est sur `/docs`.

## Accès à Finance 2

Finance 2 est le module de simulation du dépôt Finance Lab. Lancez le [projet principal](../../README.md), puis ouvrez « Simulation ». L’interface de backtesting utilise le même serveur que la recherche.

Pour régénérer le CSS depuis ce dossier après modification de l’interface, utilisez `npx --yes tailwindcss@3.4.17 -i static/ui.input.css -o static/ui.css --minify`.

## Dates et données

`start_date` est inclusif et `end_date` est exclusif pour yfinance comme pour Stooq. Les cours fournis par yfinance utilisent `auto_adjust=True` (splits et dividendes). Les cours Stooq de repli ne garantissent pas le même ajustement des dividendes ; l'API signale cette différence.

Les signaux calculés à la clôture de J sont exécutés à la clôture de la barre journalière suivante (J+1), approximation d'un ordre décidé après la clôture. Les calendriers sont alignés en reportant le dernier cours connu vers l'avant; aucun prix futur n'est reporté vers le passé. Les devises ne sont pas converties.

## Biais et avertissements

Les univers prédéfinis reflètent leurs compositions actuelles. Les résultats historiques peuvent donc être optimistes à cause du biais du survivant ; ce projet ne reconstitue pas les compositions historiques. La validation train/test réduit la sélection sur l'échantillon de test, sans éliminer tout risque d'overfitting.

Les données gratuites peuvent être retardées, incomplètes ou soumises à des limites de requêtes. L'exécution au prochain cours disponible est une approximation ; les coûts et la liquidité réels peuvent différer.

**Outil éducatif, pas un conseil en investissement.**

## Tests

Depuis la racine du dépôt intégré, exécutez `python -m pytest apps/finance2/tests`. Le test Yahoo Finance reste optionnel et se lance avec `python -m pytest apps/finance2/tests -m network -o addopts=""`.

## Limites connues

- Biais du survivant des univers actuels ; pas de compositions d'indices historiques.
- Le train/test chronologique ne garantit pas une performance future et ne remplace pas un walk-forward.
- Pas de conversion FX entre devises.
- Les données gratuites peuvent différer des prix exécutables et leur ajustement peut dépendre de la source.
- Les calendriers de marchés différents et les exécutions intrajournalières sont simulés à partir de barres journalières.
