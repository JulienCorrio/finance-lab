# Finance Lab

Finance Lab réunit la recherche de titres et le backtesting de portefeuilles dans un espace local. Les deux moteurs utilisent le même serveur, le même navigateur et une recherche commune par nom, ticker ou ISIN. Une liste de suivi permet d’envoyer une cotation vers sa fiche, son analyse ou une simulation.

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

`lancer.py` démarre un serveur Uvicorn local. FastAPI expose les deux moteurs, et Streamlit est monté sous `/analyse/` dans le même processus. Le portail conserve ses routes historiques. Les routes de Finance 2 et ses fichiers statiques vivent sous `/simulations/`. L’interface, les graphiques et les polices utilitaires sont servis par l’application. Les dépendances proviennent de `requirements.lock`. [Documentation de st.App](https://docs.streamlit.io/1.65.0/develop/api-reference/server/st.app).

## Vérifier et publier

```bash
python -m pip install 'pytest>=8,<10' 'httpx>=0.28,<1'
python -m pytest -q
python -m pytest -q -m network -o addopts=''
```

Le test `network` contacte un fournisseur public. Le workflow GitHub Actions lance la suite locale à chaque push ou pull request. Voir [le relevé de validation](docs/validation.md) pour les parcours et les limites de vérification.

Le déploiement GitHub concerne les sources et les tests. Une instance utilisable tourne sur un hôte Python. L’accès par défaut est local, car le tableau de bord utilise les services et le trousseau de l’ordinateur qui l’exécute.

Les environnements, données, rapports et secrets restent hors du dépôt. Finance Lab sert à la recherche et à l’apprentissage.
