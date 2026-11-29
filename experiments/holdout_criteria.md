# Lecture unique du holdout : ce qui comptera comme un succès ou un échec

Écrit le 2026-11-29, avant les résultats de robustesse (phase 5A) et avant toute lecture du
holdout. L'empreinte de ce fichier est inscrite au journal avant la lecture ; la commande de
lecture refuse de tourner si le fichier a changé depuis, et refuse de tourner une seconde fois.
Après la lecture, rien ne sera modifié : ni la stratégie, ni ces critères, ni les résultats.

## Ce qui est lu

Période : du 2025-11-01 au 2026-10-31 (premier jour de détention : 2025-11-01 ; dernier :
2026-10-30). Chaque stratégie part d'un compte neuf de 1 000 USD, règles de l'exchange
comprises, coûts × 1 et × 2.

| Stratégie | Définition, inchangée |
|---|---|
| `funding` | phase 4, ligne A6 : long/short sur le niveau de funding, plafond 10 %, contrôle 15 %, sept tranches hebdomadaires en une cible nette, zone de non-trading 0,5 % |
| `lgbm_base_2022` | meilleur modèle de la phase 4 : LightGBM, 11 features, entraîné depuis 2022, réentraîné chaque mois avec les mêmes réglages, la même grille et le même portefeuille |
| BTC acheté et conservé | référence |
| Univers équipondéré | référence : tous les contrats de l'univers à parts égales, même compte et mêmes règles |

## Critères pour `funding`

* **Échec** si l'une de ces conditions est vraie : Sharpe après coûts × 1 inférieur ou égal à 0 ;
  pire chute plus grave que −40 % (la pire chute de la recherche était de −33 %).
* **Succès** si toutes sont vraies : Sharpe après coûts × 1 supérieur à 0,5 ; Sharpe après
  coûts × 2 supérieur à 0 ; rendement composé positif ; pire chute moins grave que −40 %.
* **Non concluant** entre les deux.

Un an de données ne permet pas mieux : un Sharpe annuel est connu à environ ± 1 près. Un succès
ne prouverait donc pas un edge ; un échec serait en revanche un signal fort contre lui.

## Critères pour `lgbm_base_2022`

À titre d'information : il a été écarté en phase 4. **Échec** si son Sharpe après coûts × 1 est
inférieur ou égal à 0 ; sinon on note son Sharpe et son IC hors échantillon sur le holdout.

## Les références

BTC et l'univers équipondéré ne sont pas jugés : ils disent dans quel marché le holdout s'est
déroulé (haussier, baissier), pour lire les résultats du funding.

## Paper trading de `funding` : la règle, fixée d'avance

Le paper trading (simulation en temps réel, sans argent) est recommandé si **toutes** ces
conditions sont remplies :

1. phase 5A : Sharpe après coûts × 2 positif pour les trois capitaux (1 000, 10 000, 100 000 USD) ;
2. phase 5A : Sharpe positif sans les 10 contrats qui ont le plus rapporté ;
3. phase 5A : Sharpe positif au moins 4 années sur 5 ;
4. holdout : pas d'échec au sens ci-dessus.

Sinon, il n'est pas recommandé. Dans tous les cas, aucun argent réel avant au moins six mois de
paper trading conformes à la recherche.

## Limite connue

Les connaissances de l'assistant qui mène ce projet couvrent une partie du holdout (environ
jusqu'à mi-2026). Elles n'ont servi à aucun choix : la stratégie funding a été retenue en phase 3
et figée en phase 4 sur les seules données de recherche. Mais ce holdout n'est pas parfaitement
« inconnu » ; la seule période vraiment neuve sera celle du paper trading.
