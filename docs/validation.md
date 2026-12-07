# Relevé de validation

L’application a été installée depuis le verrou dans un environnement Python 3.11 neuf sur macOS. Le lanceur a servi les trois espaces depuis la même adresse. Une partie des essais repose sur des séries déterministes pour comparer des résultats reproductibles. Les essais de marché ont utilisé des cours et des recherches publics.

La suite locale a passé 172 tests et le test réseau explicitement lancé a réussi. Le contrôle final dans Chromium a aussi exécuté une optimisation OWA, une simulation Finance 2 et l’ouverture de son rapport QuantStats depuis le serveur commun.

| Parcours | Vérifications |
|---|---|
| Accueil | Recherche par nom, ticker et ISIN, accents et fautes courantes, choix entre plusieurs cotations, rejet des doublons, persistance de la liste de suivi, retrait et export CSV |
| Liaison des espaces | Une adresse et un onglet. La cotation sélectionnée arrive dans la fiche, le formulaire Streamlit ou le simulateur |
| Pages Marchés | Accueil du portail, recherche, suivi des cours, portefeuille papier, transactions, fiche stratégie, brief, méthodologie et les trois études de cas |
| Recherche de marché | Cours observés, états sans cotation, affichage de la provenance, screener et recherche avec réponses simultanées |
| Analyse fondamentale | Formules DCF et Reverse DCF, scénarios, sensibilité, ratios comptables couverts par la suite et refus d’un scénario sans données de départ |
| Analyse technique | Indicateurs du catalogue Finance 2 vérifiés un par un, signaux Finance 1, frais et découpage chronologique |
| QuantStats | Rapport d’action, rapport de portefeuille, rapports du simulateur et de Qbot, ouverture du rapport sélectionné et validations des exports HTML ou CSV |
| Optimisation Finance 1 | Chaque méthode SKfolio et Riskfolio-Lib avec une mesure compatible, dont HRP, HERC, HERC2 et NCO. Poids, plafonds, périodes de validation et refus des réglages incompatibles |
| Simulation Finance 2 | Portefeuille fixe et dynamique, règles d’entrée et de sortie, transactions, frais, capital, graphiques et rapports |
| Solveur Finance 2 | Grilles RSI, croisement de moyennes, MACD, Bollinger, ROC et classement d’actifs. Séparation entraînement/test et objectif choisi |
| Qbot | Screener, allocations multifactorielle égale et par risque, Turtle, Dual Thrust et parité de risque |
| Archive Zen | Routage de chaque requête proposée, connexion à une archive de test, formats et erreur d’archive manquante |
| Intégrations | Statuts, validation des paramètres, cas d’échec et produits de sortie. Kronos, FinRL et Finance Toolkit ont aussi été exécutés sur des cours réels lors de la validation des modules |
| Interface | Parcours Chromium en 1 440 px et 390 px, clavier, sélection, téléchargement, mises en page principales et navigation |

GitHub Actions a exécuté la suite locale et les contrôles JavaScript sous Linux avec Python 3.11 et 3.12. [Résultats GitHub Actions](https://github.com/JulienCorrio/finance-lab/actions/workflows/test.yml)

Wealthfolio ne répondait pas sur son port local. La vérification réelle reste à faire avec l’instance Wealthfolio démarrée. Les fournisseurs utilisant des clés privées sont couverts par les tests des contrôles et des contrats. Ils restent à valider avec un compte réel. Le lanceur Windows reste à tester sur Windows.

Le niveau de test porte sur les parcours et méthodes ci-dessus. Les combinaisons exhaustives de dates, marchés, solveurs et réglages ne sont pas couvertes.
