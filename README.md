# Finance Lab

Finance Lab est un atelier local de recherche financière et de simulation de portefeuilles. Il réunit **Zen Europe**, consacré à l’analyse de titres, et **QuantBacktest**, consacré au test de stratégies sur des cours historiques.

Recherchez une société par nom, ticker ou ISIN, puis sélectionnez la cotation qui vous intéresse. Depuis la liste de suivi, vous pouvez ouvrir sa fiche, lancer une analyse ou préremplir une simulation. Les trois espaces fonctionnent dans le même onglet et la liste s’exporte en CSV.

![Accueil de Finance Lab avec une recherche de titres et une liste de suivi](docs/finance-lab.png)

## Démarrer

Prévoir Python 3.11 ou 3.12. Le premier démarrage installe les dépendances verrouillées. Une connexion permet ensuite de récupérer les cours publics.

- **macOS** — ouvrir `demarrer.command` ou lancer `bash demarrer.command` depuis ce dossier.
- **Linux** — lancer `bash demarrer.command`.
- **Windows** — ouvrir `demarrer.bat` après avoir installé Python et le lanceur `py`.

Le navigateur ouvre `http://127.0.0.1:8000`. La commande `bash demarrer.command --port 8005 --no-browser` permet de changer de port et de choisir quand ouvrir le navigateur. `Ctrl+C` arrête le serveur.

### Installation manuelle

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
python lancer.py
```

Sous Windows, activer l’environnement avec `.venv\Scripts\activate`.

## Espaces et données

| Espace | Fonctions |
|---|---|
| Accueil `/` | Recherche commune, liste de suivi locale au navigateur, export CSV et accès à chaque espace |
| Marchés `/index.html` | Fiches européennes, suivi des clôtures, études de cas, portefeuille papier, simulations éducatives et connecteurs |
| Analyse `/analyse/` | Fondamentaux, scénarios DCF, indicateurs, QuantStats, optimisation de portefeuille, archive Zen et export |
| Simulation `/simulations/` | Portefeuilles fixes ou à règles, optimiseur entraînement/test, screener et stratégies Qbot, graphiques et rapports |

Yahoo Finance et Stooq fournissent les cours publics. Finance 1 peut utiliser d’autres fournisseurs via des clés enregistrées dans le trousseau du système. La BCE et FRED alimentent les taux lorsqu’ils sont disponibles. Les simulations d’exemple et solutions de repli synthétiques sont signalées dans leur source. Les modules de backtesting utilisent le capital et les hypothèses saisis et peuvent présenter un biais du survivant.

Les connexions facultatives à Kronos, Finance Toolkit, FinRL, Wealthfolio et à l’archive Zen sont détaillées dans [Finance 1](apps/finance1/README.md). [Finance 2](apps/finance2/README.md) décrit les règles de simulation, les jours d’exécution, les frais et les périodes d’entraînement et de test.

## Architecture

Le projet part de deux applications Python. J’ai conservé leurs moteurs d’analyse et de simulation, puis j’ai regroupé le démarrage, la recherche de titres et la navigation. La cotation sélectionnée circule entre les espaces avec son ticker et sa place de cotation.

- `lancer.py` lance Uvicorn. `workspace_server.py` monte les deux applications FastAPI et Streamlit dans un seul processus. Le portail conserve ses routes, Streamlit répond sous `/analyse/` et le simulateur sous `/simulations/`. [Documentation de st.App](https://docs.streamlit.io/1.65.0/develop/api-reference/server/st.app)
- `apps/finance1/` contient Zen Europe, les analyses Streamlit et la recherche d’actifs partagée. `apps/finance2/` contient le moteur de backtesting et son interface JavaScript.
- Les fichiers d’interface sont servis localement. Le lanceur installe les versions et empreintes de dépendances depuis `requirements.lock` pour reproduire l’environnement.

## Vérification

```bash
python -m pip install 'pytest>=8,<10' 'httpx>=0.28,<1'
python -m pytest -q
python -m pytest -q -m network -o addopts=''
```

Sur macOS, 172 tests locaux et un test sur données de marché ont réussi. Les parcours principaux ont aussi été testés dans Chromium en affichage ordinateur et mobile. Le workflow GitHub Actions exécute la suite locale sur Python 3.11 et 3.12. [Relevé de validation par fonctionnalité](docs/validation.md)

Le serveur écoute sur `127.0.0.1` par défaut. Les environnements, rapports, bases locales et secrets restent sur la machine. Finance Lab sert à la recherche et à l’apprentissage.

## Crédits

Projet de Julien Corrio, développé et documenté avec l’aide de GPTAI. [Licence du projet](LICENSE)
