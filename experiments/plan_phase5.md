# Plan de la phase 5A : robustesse de la stratégie funding

Écrit le 2026-11-29, avant tout lancement de la phase 5. Son empreinte est inscrite au journal
avant le premier backtest.

**On teste, on n'optimise plus.** La stratégie funding est figée telle qu'en phase 4 (A6) :
long/short, dixième des funding les plus bas à l'achat, dixième des plus élevés à la vente,
poids en inverse de la volatilité plafonnés à 10 %, contrôle quotidien à 15 %, sept tranches
hebdomadaires additionnées en une cible nette, zone de non-trading de 0,5 %, compte de
1 000 USD, règles de l'exchange. Aucun des résultats ci-dessous ne servira à modifier un
paramètre. Les variantes sont notées « robustness » dans le journal : ce ne sont pas des essais
de nouvelles stratégies, et aucune ne sera retenue à la place de l'originale.

Période : 2020-12-02 → 2025-10-30 (recherche). Le holdout reste fermé pendant la phase 5A.

## Variantes

| Thème | Variantes | Ce qui change |
|---|---|---|
| Capital | 1 000, 10 000, 100 000 USD | le capital de départ (impact de marché, montant minimum) |
| Coûts | × 1, × 2, × 3 | frais, slippage et pénalité de radiation, pour chaque capital |
| Plafond par contrat | 5 %, 10 %, 15 % | le plafond ; le seuil du contrôle quotidien reste à 1,5 fois le plafond (7,5 %, 15 %, 22,5 %) |
| Contrats exclus | sans MYXUSDT ; sans les 10 contrats qui ont le plus rapporté | ces contrats ne reçoivent jamais de score : ils ne sont ni achetés ni vendus |

Les 10 contrats exclus sont ceux qui ont le plus rapporté (prix et funding, en points de capital)
dans la stratégie de référence de la phase 4, à 1 000 USD et coûts × 1.

## Découpages d'un même backtest (pas de nouvelle simulation)

* **Années** : 2021, 2022, 2023, 2024, et 2025 jusqu'au 30 octobre (décembre 2020 est trop court).
* **Régimes de marché** : chaque mois civil est classé d'après le rendement de BTC sur ce mois :
  haussier au-dessus de +10 %, baissier en dessous de −10 %, latéral entre les deux. La
  classification regarde le mois entier, donc le futur : elle décrit, elle ne sert pas à trader.
* **Décomposition du gain** (en points de capital par an) : variation des prix et paiements de
  funding, chacun séparé entre le côté acheteur et le côté vendeur ; puis frais, slippage et
  radiations.

## Ce qui serait inquiétant

Pas un critère de sélection, juste ce qu'on regardera : un Sharpe qui devient négatif à coûts × 2,
qui dépend d'une seule année, d'un seul régime, ou des 10 meilleurs contrats ; un gain qui
viendrait entièrement d'un seul côté du portefeuille.
