# Plan de la phase 4, fixé avant tout lancement

Écrit le 2026-11-28, avant d'avoir lancé le moindre backtest avec les nouvelles règles et le
moindre modèle. L'empreinte de ce fichier est inscrite au journal des expériences avant le
premier lancement : on peut vérifier qu'il n'a pas été réécrit après coup.

Pourquoi un plan écrit d'avance ? Si l'on choisit ses expériences après avoir vu les résultats,
on finit toujours par trouver quelque chose qui « marche », par pur hasard. Ici, la liste est
fermée : ce qui n'y figure pas ne sera pas lancé, et tout écart sera noté à la fin de ce fichier.

Le holdout (à partir du 2025-11-01) reste fermé. Tout se passe entre le 2020-12-01 et le
2025-10-31.

## A. Nouvelles règles d'exécution

Ces règles ont été décidées par l'utilisateur, pas choisies d'après un résultat.

| Règle | Valeur |
|---|---|
| Capital | 1 000 USD (principal) ; 100 000 USD en test de sensibilité |
| Horizon | hebdomadaire : sept tranches, additionnées en un seul portefeuille cible net |
| Cible du jour | moyenne des sept derniers portefeuilles quotidiens (un par tranche) |
| Plafond par contrat | 10 % du capital dans chaque portefeuille quotidien, donc dans la cible nette |
| Contrôle quotidien | une position qui dépasse 15 % du capital est ramenée à 10 %, coûts compris |
| Zone de non-trading | pas d'ordre si l'écart à la cible est inférieur au minimum de l'exchange ou à 0,5 % du capital |
| Contraintes de l'exchange | montant minimum par ordre et pas de quantité de chaque contrat (instantané officiel du 2026-11-27) |
| Coûts | inchangés : frais 0,05 %, demi-écart 0,02 %, impact de marché, funding réel, radiation −5 % |

Le seuil de 0,5 % du capital est fixé ici une fois pour toutes ; il ne sera pas optimisé.

Deux portefeuilles sont comparés à chaque fois :

* le portefeuille **théorique** : il rejoint exactement la cible chaque jour, avec des quantités
  aussi petites qu'on veut ;
* le portefeuille **exécutable** : il respecte le montant minimum, le pas de quantité et la zone
  de non-trading. C'est lui le résultat principal.

### Vérification de l'effet des règles

Pour `funding` et `momentum_30`, en long/short hebdomadaire, sur toute la période
(2020-12-02 au 2025-10-30), à coûts × 1 et × 2 :

| Nom | Moteur | Capital | Règles | Compte comme essai |
|---|---|---|---|---|
| A0 | phase 3 (tranches séparées) | 100 000 | aucune (déjà au journal : 0,94 et 0,78) | déjà compté |
| A1 | phase 3 | 100 000 | plafond 10 % | non (sensibilité) |
| A2 | phase 3 | 100 000 | plafond 10 % + contrôle 15 % | non (sensibilité) |
| A3 | compte unique | 100 000 | toutes, portefeuille théorique | non (sensibilité) |
| A4 | compte unique | 100 000 | toutes, portefeuille exécutable | non (sensibilité) |
| A5 | compte unique | 1 000 | toutes, portefeuille théorique | non (sensibilité) |
| A6 | compte unique | 1 000 | toutes, portefeuille exécutable | **oui** (2 stratégies) |

S'y ajoute BTC acheté et conservé avec le compte de 1 000 USD (référence, pas un essai).

## B. Modèles

**Cible.** Pour chaque contrat de l'univers et chaque jour J : le rendement d'une position
prise à l'exécution qui suit le signal (J + 1 à 01:00 UTC) et tenue 7 jours, pénalité de
radiation comprise. Ce rendement est remplacé par son rang parmi les contrats du jour, entre
−0,5 et +0,5. On prévoit donc un classement, pas un rendement.

**Walk-forward.** Le modèle est réentraîné le premier jour de chaque mois, sur toutes les
données antérieures (fenêtre qui s'allonge), et sert pendant ce mois seulement.

* *Purge* : la cible d'un jour J n'est connue que 8 jours plus tard. On retire donc de
  l'entraînement tous les jours dont la cible n'est pas entièrement connue avant le début du
  mois testé : le dernier jour d'entraînement est au plus tard 9 jours avant.
* *Embargo* : 7 jours de marge supplémentaire. Au total, 16 jours séparent le dernier jour
  d'entraînement du premier jour testé.
* Il faut au moins 365 jours d'entraînement. Le premier mois testé est donc janvier 2022 pour
  les modèles entraînés depuis le 2020-12-01, et février 2023 pour ceux entraînés depuis le
  2022-01-01.

**Réglages (hyperparamètres).** Ils sont choisis à chaque réentraînement, à l'intérieur de la
période d'entraînement seulement : les 180 derniers jours servent de validation, séparés du
reste par les mêmes 16 jours. Le réglage retenu est celui qui donne le meilleur IC moyen sur
cette validation (à égalité : le plus régularisé) ; puis le modèle est réentraîné sur toute la
période d'entraînement. La période testée ne sert jamais à choisir un réglage.

**Périodes de test.** P1 : signaux du 2022-01-01 à la fin (46 mois). P2 : signaux du
2023-02-01 à la fin (33 mois).

| Nom | Modèle | Features | Entraîné depuis | Test | Grille de réglages |
|---|---|---|---|---|---|
| `combo` | aucun apprentissage : (rang de `mom_30` − rang de `funding_level`) / 2 | 2 | sans objet | P1 | aucune |
| `ridge_base` | régression ridge | jeu `base` (11) | 2020-12-01 | P1 | pénalité λ ∈ {0,001 ; 0,01 ; 0,1 ; 1} |
| `lgbm_base` | LightGBM | jeu `base` (11) | 2020-12-01 | P1 | arbres ∈ {50 ; 150} × feuille minimale ∈ {200 ; 1000} |
| `lgbm_base_2022` | LightGBM | jeu `base` (11) | 2022-01-01 | P2 | idem |
| `lgbm_oi_2022` | LightGBM | jeu `with_oi` (12) | 2022-01-01 | P2 | idem |

`combo` est la baseline à battre. Les deux derniers modèles ne diffèrent que par l'open
interest : même période d'entraînement, même période de test.

Réglages fixes de LightGBM (peu profond, fortement régularisé) : objectif = erreur quadratique
sur le rang, profondeur maximale 3, 8 feuilles au plus, pas d'apprentissage 0,05, 80 % des
features et 80 % des lignes tirées à chaque arbre, pénalité L2 de 10, graine 42, mode
déterministe.

**Portefeuille.** Le même pour tous : long/short, dixième le mieux noté contre dixième le moins
bien noté, poids en inverse de la volatilité, règles de la section A. Résultat principal :
compte de 1 000 USD exécutable, à coûts × 1 et × 2. En sensibilité (coûts × 1) : portefeuille
théorique à 1 000 USD, et portefeuille exécutable à 100 000 USD.

**Références sur les mêmes périodes.** Pour comparer à armes égales, `funding`, `momentum_30`,
`combo` et BTC acheté et conservé sont relancés avec les mêmes règles en partant de 1 000 USD
au début de P1 et de P2. Relancer une même stratégie sur une sous-période ne compte pas comme
un nouvel essai.

**Essais comptés.** Le journal contient 42 stratégies. S'y ajoutent 7 : `funding` et
`momentum_30` avec les nouvelles règles, `combo`, et les quatre modèles. Total attendu : 49.

## C. Mesures, pour chaque modèle

* IC hors échantillon (corrélation de rang entre la prévision et le rendement relatif à 7 jours),
  en moyenne et année par année, avec sa significativité corrigée du recouvrement des cibles.
* Sharpe avant coûts, après coûts × 1 et × 2 ; rendement composé ; pire chute.
* Rotation du portefeuille ; bêta par rapport à BTC.
* Stabilité de l'importance des features d'un réentraînement à l'autre : coefficients de la
  ridge, part du gain de chaque feature pour LightGBM ; moyenne, dispersion, et ressemblance du
  classement d'un mois au suivant.
* Écart entre portefeuille théorique et portefeuille exécutable.

## D. Risque de queue

Pour `funding`, `combo` et chaque modèle : pire jour, pire semaine (7 jours glissants), pire
mois (30 jours glissants), asymétrie des rendements journaliers, Sharpe sans les 5 meilleures
journées, Sharpe sans les 5 pires, part du gain venant des 10 contrats qui ont le plus rapporté.

## E. Deflated Sharpe Ratio

Calculé sur l'ensemble du journal (formule de Bailey et López de Prado) : nombre d'essais = le
nombre de stratégies distinctes du journal ; dispersion = la variance de leurs Sharpe après
coûts. Deux variantes sont montrées pour vérifier que la conclusion n'en dépend pas : avec la
dispersion théorique d'un Sharpe sans edge, et en comptant comme essais tous les backtests du
journal, sensibilités comprises.

## F. Critères de décision, fixés d'avance

Un modèle n'est **retenu** que s'il remplit toutes ces conditions, avec le compte de 1 000 USD
exécutable et après coûts :

1. son Sharpe dépasse d'au moins 0,3 celui de `combo`, celui de `funding` et celui de BTC
   acheté et conservé, mesurés sur la même période avec les mêmes règles ;
2. son Sharpe dépasse 0,94 (le funding de la phase 3), donc aussi 0,69 (BTC) ;
3. la condition 1 tient encore, sans la marge de 0,3, quand on double les coûts ;
4. la probabilité que son Sharpe dépasse celui de chaque référence, estimée par rééchantillonnage
   par blocs de 20 jours, est d'au moins 95 % ;
5. son Sharpe est positif au moins 3 années sur 4 (2 sur 3 pour P2), et reste positif sans ses
   5 meilleures journées ;
6. son Deflated Sharpe Ratio est d'au moins 0,95.

Si un modèle dépasse un Sharpe de 2 après coûts, il n'est pas retenu : on cherche d'abord la
fuite (cibles mélangées au hasard, qui doivent ramener le résultat à zéro ; vérification des
dates d'entraînement ; données du futur réécrites, qui ne doivent rien changer).

La conclusion répondra par oui ou par non à la question : y a-t-il un edge statistiquement
crédible ?

## G. Ce qui ne sera pas fait

Pour garder la liste courte : pas de variante long only des modèles (elle suit le marché, avec
un bêta de 1,2, et n'apprend rien sur le classement des contrats) ; pas d'autre horizon que
7 jours ; pas de variables de régime ; pas de sélection de features ; pas de mélange de
modèles ; pas d'autre réglage que ceux des grilles ci-dessus ; pas d'ajustement du plafond, du
seuil de non-trading ni de la taille des groupes.

## Écarts au plan

Ajoutés après le premier lancement (2026-11-29), sans aucune nouvelle expérience ni nouveau réglage :

1. **Deflated Sharpe du funding.** Le plan le calculait pour les modèles ; il est aussi montré pour le
   funding avec les règles retenues (A6), la meilleure stratégie du journal, pour que la conclusion
   « edge crédible ou non » porte sur tout le journal. Simple relecture d'un backtest déjà consigné.
2. **Écart médiane / moyenne des groupes extrêmes** pour chaque modèle (même calcul qu'en phase 3),
   pour expliquer l'écart entre un IC élevé et un Sharpe faible. Aucun backtest.
3. **La baseline sur P1** n'est pas relancée comme référence : c'est le même backtest que sa ligne
   de résultats. Sur P2, elle est rejouée comme référence (non comptée comme essai), comme prévu.

Le premier lancement a eu lieu sans plantage ; aucun résultat n'a été relancé avec d'autres réglages.
