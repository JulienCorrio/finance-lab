# Local Quant Research

Application locale d'analyse d'actions en français, construite avec Streamlit. Elle regroupe les cours et états financiers séparés, des modèles de valorisation DCF, des indicateurs techniques, des rapports QuantStats, l'optimisation de portefeuilles avec skfolio ou Riskfolio-Lib, une prévision Kronos facultative et l’export des données quantitatives, fondamentales, techniques et de portefeuille. Aucun serveur applicatif distant n'est nécessaire : les appels aux fournisseurs de marché partent directement de l'ordinateur qui exécute l'application.

> Outil éducatif. Les calculs sont des estimations sensibles aux hypothèses et à la qualité des données. Ils ne constituent pas un conseil en investissement.

## Accès à Finance 1

Finance 1 est le module de recherche du dépôt Finance Lab. Le portail « Marchés » et « Analyse avancée » démarrent ensemble avec le [lanceur principal](../../README.md).

## Sources de données

Le pipeline essaie les fournisseurs dans cet ordre et passe au suivant en cas d'erreur :

1. Yahoo Finance — sans clé API ;
2. Alpha Vantage ;
3. Financial Modeling Prep ;
4. Twelve Data ;
5. Finnhub ;
6. Polygon.io ;
7. Marketstack ;
8. Tiingo ;
9. EODHD ;
10. Stooq — sans clé API.

Les clés des fournisseurs sont facultatives. Saisissez-les dans l'onglet « Réglages & données » : elles sont conservées dans le trousseau sécurisé macOS, Windows ou Linux et rechargées au démarrage suivant. L'application ne les écrit jamais dans les fichiers du projet. Sous Linux, une session Secret Service déverrouillée est nécessaire ; sinon les clés restent en mémoire pour la session et un message indique comment activer le trousseau. Chaque clé nouvellement saisie est vérifiée par une requête minimale ; « Réponse reçue » signifie que seul ce point de contrôle a répondu, sans garantir l'accès aux autres produits, symboles ou quotas. Les refus explicites et les limites de forfait sont distingués. FMP, Twelve Data et Tiingo utilisent un en-tête lorsque leur API le permet ; certains fournisseurs exigent une clé dans l'URL, qui peut se retrouver dans des journaux réseau ou proxy.

Le taux sans risque est recherché dans la devise des flux valorisés : FRED DGS10 pour USD et courbe souveraine AAA à 10 ans de la BCE pour EUR. Pour QuantStats d'une action, le taux suit la devise de cotation, car un taux de change actuel ne convertit pas les rendements historiques ; l'indice de référence est contrôlé pour éviter une comparaison silencieuse entre devises. Pour le portefeuille, la devise du taux se choisit séparément. Les rendements d'un portefeuille multi-devises restent en devises de cotation locales et ne comprennent pas les variations historiques de change. Pour les autres devises, saisissez le taux annuel. QuantStats reçoit le taux en valeur annuelle et le convertit pour les 252 périodes quotidiennes.

La période choisie s'applique à chaque source de prix ; une source ne remplace la précédente que si elle fournit au moins le nombre minimal de lignes valides configuré dans « Réglages & données ». Pour EODHD, un suffixe de ticker déjà fourni est conservé ; le suffixe de bourse réglé dans l'interface ne sert que pour les tickers non suffixés. Le pipeline aligne l'OHLC sur la clôture ajustée si cette donnée existe et affiche la base d'ajustement reçue pour que les conventions propres au fournisseur restent visibles. Les volumes absents restent inconnus et ne sont pas remplacés par zéro ; les clôtures nulles ne sont pas reportées artificiellement. Les données de profil et les états financiers annuels ou trimestriels proviennent en priorité de Yahoo Finance ; si une clé FMP est saisie, les périodes disponibles sont complétées par FMP, en conservant les valeurs Yahoo lorsque les dates se recoupent. Les montants des états sont affichés et utilisés dans le DCF en devise d'analyse lorsqu'un taux BCE ou manuel est disponible ; la devise d'origine, le facteur, la date et la source sont montrés dans le journal des données. Les ratios comptables utilisent les valeurs d'origine, les conversions de montants ne sont appliquées qu'une fois. Les cotations en GBp/GBX, ZAc et ILA sont converties depuis la sous-unité vers la devise principale avant affichage et valorisation. Les postes FMP par action et le total passif plus capitaux propres restent distincts du résultat net et des passifs. La plage réellement renvoyée est indiquée séparément dans le compte de résultat, le bilan et les flux de trésorerie. La profondeur dépend du fournisseur et de l'abonnement : aucune période historique précise n'est garantie. Les tableaux manquants ne sont pas fabriqués. Si la source ne précise pas la devise des états, aucune conversion n'est supposée et les montants ne sont pas injectés dans le DCF. Le journal signale les cours datés de plus de cinq jours ouvrés, les trous supérieurs à cinq jours calendaires et les variations quotidiennes supérieures à 40 % à vérifier.

## Projets GitHub réunis dans le portail

La page « Connecteurs » regroupe Finance Toolkit, FinRL et Wealthfolio. Les résultats des simulations sont conservés dans le navigateur.

- **Finance Toolkit** : le portail appelle le simulateur Monte Carlo GBM du clone `shashankvemuri/Finance`, avec une série de cours, un horizon de 1 à 5 ans et une graine reproductible. Ce dépôt exige Python 3.12 ; le worker garde donc son environnement séparé de l'application principale. Sur macOS, placez le clone sous `~/Finance` puis lancez `bash apps/finance1/setup-finance-toolkit.command` depuis la racine du dépôt. Pour un autre emplacement, définissez `FINANCE_TOOLKIT_PATH`. Hors ligne, le fournisseur peut renvoyer une série synthétique : la réponse affiche explicitement cette provenance.
- **FinRL** : la page entraîne l'agent PPO fourni par le clone `AI4Finance-Foundation/FinRL` sur la première partie des cours puis mesure ses résultats sur un test chronologique séparé ; aucune donnée synthétique n'est acceptée et aucun ordre n'est exécuté. Pour préparer son environnement isolé, lancez `bash apps/finance1/setup-finrl.command` depuis la racine du dépôt. Le résultat hors-échantillon, l'allocation et sa provenance sont conservés dans le navigateur.
- **Wealthfolio** : le connecteur vérifie uniquement l'endpoint de santé local de l'instance Web (`http://127.0.0.1:8088`). Il n'ouvre pas la base de données personnelle et n'effectue aucune écriture. Un export CSV peut être importé pour consultation. L'interface Wealthfolio reste son propre service ; le lien l'affiche depuis la plateforme locale.

Les trois clones restent à leur emplacement d'origine ; leur code source n'est pas copié dans ce dépôt. La page indique lorsqu'un clone ou service est indisponible et conserve les états d'échec explicitement.

## Modules inclus

- `app.py` — interface locale en français, graphiques interactifs, tableaux d'états financiers, valorisation et rapports ;
- `data_pipeline.py` — historique OHLCV, nettoyage, récupération en cascade, profil et états financiers annuels/trimestriels ;
- `secure_credentials.py` et `provider_key_check.py` — trousseau sécurisé du système et contrôle des clés API ;
- `valuation_models.py` — CAPM, WACC, DCF FCFF/FCFE, Reverse DCF, DuPont à cinq facteurs, Altman Z, Piotroski F et Beneish M ;
- `technical_signals.py` — RSI, MACD, bandes de Bollinger, ATR, VWAP glissant sur 20 séances quotidiennes, Ichimoku, moyennes pondérées et confluence sur trois familles, avec backtest hors-échantillon sans chevauchement, entrée à la clôture suivant le signal, frais de transaction et d’emprunt short réglables, comparaison buy-and-hold et intervalles nominaux non corrigés pour tests multiples ;
- `quant_risk_engine.py` — préparation des rendements quotidiens et production des rapports HTML natifs de QuantStats, pour une action, un portefeuille pondéré ou un portefeuille optimisé ;
- `portfolio_optimization.py` — stratégies de construction SKfolio et Riskfolio-Lib, contraintes de poids, mesures de risque, estimations de rendement/covariance, frontière efficiente et validation chronologique ;
- `kronos_forecast.py` et `install_kronos.py` — prévisions facultatives de chandeliers avec Kronos-mini, chargées localement à la demande.

L'onglet QuantStats intègre son rapport HTML complet, ses métriques et ses graphiques pour les actions et les portefeuilles. Le portefeuille de l'onglet QuantStats est calculé en buy-and-hold : les poids initiaux dérivent avec les cours, sans rééquilibrage quotidien ni frais ; la part d'un titre pas encore coté reste en trésorerie jusqu'à son premier cours disponible. Le laboratoire de portefeuille donne accès aux principales méthodes de construction des deux bibliothèques : SKfolio (moyenne-risque avec quatre objectifs, budgétisation du risque, HRP, HERC, diversification maximale, CVaR robuste de Wasserstein, décomposition de Schur, équipondération et volatilité inverse) et Riskfolio-Lib (moyenne-risque classique, HRP/HERC/HERC2/NCO, parité de risque, variantes relâchées, mesures OWA, optimisation MVSK sur les quatre premiers moments et optimisation en pire cas). Il expose les plafonds de poids, la vente à découvert là où elle est prise en charge, les frais SKfolio, les estimateurs de rendement et de covariance Riskfolio-Lib, les mesures de risque compatibles, les paramètres de robustesse, les frontières efficientes et les tableaux et graphiques natifs des bibliothèques. Toutes les actions sélectionnées sont conservées si elles ont des rendements variables ; les rendements sont alignés sur les dates communes. Le solveur demande au moins 60 séances communes et affiche la couverture reçue quand cette condition n'est pas remplie. Pour les historiques courts, l'interface permet de conserver toutes les séries alignées sur les dates communes ou d'exclure les titres sous un minimum absolu d'observations choisi par l'utilisateur ; aucune proportion fixe de couverture n'est imposée. Les réglages hiérarchiques incluent les mesures de dépendance, méthodes de liaison, choix manuel ou automatique du nombre de clusters, seuils Gerber et dépendance de queue. Les vues Riskfolio-Lib incluent allocation, contribution au risque, distribution, pertes, statistiques et structure de dépendance des actifs. Une validation chronologique ajuste les poids sur les dates anciennes puis les mesure sur les dates récentes. Les rapports historiques complets restent descriptifs et ne sont pas présentés comme des preuves prédictives.

Le périmètre de l'interface vise les analyses de portefeuille pertinentes avec les seules séries de prix des actions. Les fonctions des bibliothèques qui demandent des entrées supplémentaires — données de facteurs, classification sectorielle, portefeuille de référence, vues de marché, scénarios personnalisés ou solveurs spécialisés — ne sont pas simulées. Dans Riskfolio-Lib 7.4.0, la mesure VaR est présente dans le vocabulaire de la bibliothèque mais son optimiseur classique ne construit pas la fonction objectif correspondante ; elle n'est donc pas proposée comme objectif d'optimisation. La VaR historique reste consultable dans les diagnostics de performance. Pour une mesure de perte extrême optimisable, sélectionnez CVaR/Expected Shortfall.

Le DCF sépare FCFF et FCFE, expose les hypothèses de taux, de croissance et de flux, ancre l'âge du dernier flux à la date d'évaluation puis applique la convention mid-year aux projections, affiche la part de valeur terminale, les projections, le pont de valorisation, la valeur par action et un Reverse DCF. Le flux Yahoo/FMP est proche du FCFE ; il n'est pas repris comme FCFF. Pour le FCFF, saisissez un flux avant financement puis confirmez-le, et vérifiez les montants de dette et de trésorerie. Les taux d'impôt effectif, le coût de dette et la croissance de départ sont estimés à partir des états quand les lignes comparatives sont disponibles ; le bêta peut être estimé par régression avec un indice choisi et la prime de risque marché reste une hypothèse explicite sans valeur par défaut. Une grille de sensibilité croise le taux d'actualisation et la croissance terminale, avec une alerte quand la valeur terminale devient dominante. Une conversion de devise BCE peut être appliquée aux cours et montants d'analyse ; un taux manuel est associé à une paire source-cible explicite, et les états publiés restent affichés dans leur devise source. Les écarts de classe d'action sont détectés à partir des libellés et de la cohérence entre capitalisation, cours et actions. Le DCF permet d'appliquer un ratio vérifié d'actions sous-jacentes par titre coté (par exemple un ADR) ; ce ratio n'est jamais deviné automatiquement, et les classes aux droits économiques différents exigent le nombre d'actions propre à la classe. Altman utilise le cours et le nombre d'actions à la date du bilan ; il reste indisponible si ces données historiques manquent. Piotroski est calculé automatiquement à partir des états comparatifs disponibles et propose la saisie manuelle seulement pour les postes manquants.

### Prévision Kronos facultative

Kronos utilise un modèle open source distinct, PyTorch et des poids téléchargés depuis Hugging Face. L’installateur facultatif ajoute ces dépendances à l’environnement verrouillé, puis exécute `pip check`. Le dépôt de code, le modèle et le tokenizer sont épinglés à des révisions précises. Chaque prévision agrège 20 tirages par défaut avec une graine réglable. Certains accélérateurs peuvent produire de petites différences. Depuis la racine du dépôt, activez l’environnement virtuel puis lancez la commande suivante.

```bash
python apps/finance1/install_kronos.py
```

Sur macOS/Linux, activez d'abord l'environnement avec `source .venv/bin/activate`. Sur Windows, utilisez `.venv\Scripts\activate`. Le script télécharge la source officielle dans `vendor/Kronos` et conserve Pandas 2.x, compatible avec la ligne de dépendances des moteurs de portefeuille et avec Python 3.10+. Ce dossier est ignoré par Git. Le premier calcul de prévision récupère les poids du modèle et nécessite une connexion Internet ; le modèle chargé est gardé en cache pour les calculs suivants. La fenêtre d’entrée est limitée à 2 048 séances, capacité maximale du modèle. Les horizons affichés sont 20, 60 ou 120 séances. Les dates futures utilisent le calendrier de la place reconnu par l'application, avec un repli sur les jours ouvrés génériques si le calendrier est invalide ou indisponible. Le résultat est expérimental et ne constitue pas une recommandation.

Les moteurs d'optimisation et le modèle sont des dépendances tierces. Chaque projet conserve sa propre licence ; consultez les dépôts d'origine avant toute redistribution.

Les rapports QuantStats reposent sur `quantstats.reports.html`, qui génère le rapport de performance HTML complet documenté par le projet QuantStats. L'application affiche le rapport dans une iframe locale afin de conserver ses graphiques interactifs.

### Archive indienne Zen

L’onglet « Actions indiennes (Zen) » se connecte en lecture seule à l’archive du dépôt [mnshah3/zen](https://github.com/mnshah3/zen). Il permet de consulter les fondamentaux, résultats trimestriels, bilans, flux de trésorerie, cours quotidiens, dépôts NSE, actionnariat, opérations sur capital, historique P/E et données de marché, avec une date d’arrêté pour les requêtes point-in-time. Les résultats peuvent être exportés en JSON ou CSV. Les cours de cette archive sont tels que négociés et ne sont pas ajustés des divisions ou attributions d’actions.

Pour l’utiliser, clonez le dépôt Zen séparément, créez-y un environnement Python propre, installez ses dépendances et exécutez `python -m jobs.rebuild_db` depuis sa racine. Dans Finance, indiquez cette racine dans l’onglet Zen, ou définissez `ZEN_REPOSITORY_PATH`. Le connecteur lit `data/zen.duckdb` et appelle l’API de recherche du dépôt sans modifier son archive. Il ne copie pas le code ni les données Zen dans ce projet. Le dépôt source ne publie pas de fichier de licence à sa racine ; vérifiez les droits applicables avant toute redistribution.

```bash
git clone https://github.com/mnshah3/zen.git zen
cd zen
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
python -m pip install -r requirements.txt
python -m jobs.rebuild_db
```

### Export des résultats

L’onglet « Télécharger les données » crée une archive ZIP en un clic. Elle rassemble les séries de cours et indicateurs, les rendements et statistiques quantitatives, les états financiers annuels et trimestriels, les hypothèses et scores fondamentaux, ainsi que les résultats de portefeuille déjà calculés. Les catégories peuvent être téléchargées séparément. Les tableaux sont en CSV et les synthèses en JSON ; les montants publiés et ceux convertis dans la devise d’analyse sont distingués lorsque la conversion est disponible. Les clés API ne sont pas incluses dans l’archive.

## Configuration et confidentialité

- Aucun compte n'est requis ; Streamlit est configuré et lancé explicitement sur `127.0.0.1` par défaut.
- Aucune clé n'est nécessaire pour commencer avec les sources sans clé, sous réserve de leur disponibilité.
- Les clés et réglages de session se trouvent dans l'onglet « Réglages & données ». Les clés sont conservées dans le trousseau sécurisé du système ; aucun fichier `.env`, fichier de configuration ou dépôt Git ne les contient.
- L’onglet « Télécharger les données » regroupe les données et résultats disponibles dans une archive ZIP ; les clés API en sont exclues.
- Les résultats de marché sont mis en cache localement en mémoire pendant 15 minutes par Streamlit ; l'onglet de réglages permet de forcer leur actualisation et d'inspecter les lignes reçues.
- Ne placez pas de clés dans le code, dans les captures d'écran ou dans un dépôt public.
