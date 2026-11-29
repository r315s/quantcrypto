# quantcrypto

Projet de recherche : existe-t-il un avantage statistique (un « edge ») à classer chaque jour
les altcoins les uns par rapport aux autres, sur les contrats perpétuels USDT de Binance ?

Le but est d'apprendre et de répondre honnêtement, pas d'obtenir une belle courbe.
**Le projet ne passe aucun ordre** et n'utilise aucune clé d'API : il télécharge des données
publiques, construit des signaux et les teste sur le passé.

## Où en est le projet

| Phase | Contenu | État |
|---|---|---|
| 1 | Structure, téléchargement, contrôle qualité des données | faite |
| 2 | Univers, features et tests anti look-ahead | faite |
| 3 | Baselines et moteur de backtest avec coûts | faite |
| 4 | Modèles ML et validation walk-forward | faite : aucun edge crédible |
| 5 | Rapport, robustesse, puis évaluation unique sur le holdout | faite : échec sur le holdout, pas de paper trading |

## Installation et commandes

Il faut Python 3.11 ou plus récent et [uv](https://docs.astral.sh/uv/) (`pip install uv`).

```powershell
uv sync                          # crée l'environnement et installe les dépendances (versions figées par uv.lock)
uv run quantcrypto download      # télécharge ce qui manque, puis reconstruit les tables
uv run quantcrypto qc            # contrôle qualité ; écrit reports/qc/binance/qc_report.html
uv run quantcrypto features      # univers et features ; écrit reports/features/binance/features_report.html
uv run quantcrypto backtest      # moteur, IC, stratégies de référence ; écrit reports/backtest/binance/backtest_report.html
uv run quantcrypto models        # phase 4 ; écrit reports/models/binance/phase4_report.html
uv run pytest                    # tests automatiques (aucun n'a besoin d'Internet)
```

Autres commandes :

```powershell
uv run quantcrypto build                               # reconstruit les tables sans réseau (après un changement de règle de nettoyage)
uv run quantcrypto download --datasets klines funding  # seulement certains jeux de données
uv run quantcrypto --config config/bybit.yaml download # un autre exchange (voir plus bas)
uv run quantcrypto --config config/bybit.yaml compare config/default.yaml
```

Le téléchargement est **incrémental** : relancer la commande ne récupère que les fichiers
nouveaux ou corrigés par Binance. Une coupure n'abîme rien, on relance et ça reprend.

Durées constatées pour la toute première charge : environ 6 minutes pour les bougies et le
funding (45 000 petits fichiers, 60 Mo). Les bougies horaires pèsent 700 Mo (23 000 fichiers).
L'open interest est plus lourd : 590 000 fichiers,
environ 6 Go à télécharger, dont on ne garde qu'un résumé journalier de 28 Mo. Pour aller
plus vite, on peut le répartir sur plusieurs processus, puis assembler :

```powershell
0..4 | ForEach-Object { Start-Process -NoNewWindow uv -ArgumentList "run", "quantcrypto", "download", "--datasets", "open_interest", "--shard", "$_/5", "--workers", "48" }
# quand les cinq ont fini :
uv run quantcrypto download --datasets open_interest
```

## Organisation

```
config/default.yaml        tous les paramètres (aucune valeur cachée dans le code)
config/bybit.yaml          exemple de variante : hérite de default.yaml par « extends »
config/reference/          petits fichiers de référence versionnés (voir « Provenance »)
src/quantcrypto/
  config.py                lecture stricte de la config : une clé inconnue arrête tout
  cli.py                   la ligne de commande
  data/
    sources/               une source par origine de données
      binance_vision.py      archives publiques de Binance (source de référence)
      ccxt_source.py         API d'un exchange par ccxt (Bybit, OKX, Binance)
    schema.py              format unique des tables, quel que soit l'exchange
    store.py               stockage Parquet et verrou du holdout
    clean.py               règles de nettoyage, toutes comptées
    hourly.py              bougies horaires : nettoyage, résumé par jour, prix d'exécution
    listings.py            épisodes de cotation (cotation, radiation, recotation)
    quality.py             contrôle qualité
    compare.py             comparaison de deux jeux de données
    reference.py           liste officielle des contrats
  features/
    universe.py            quels contrats a-t-on le droit de regarder, chaque jour
    library.py             formules des features
    panel.py               assemblage : univers + features + normalisation
    lookahead.py           contrôle anti look-ahead
    diagnostics.py         tableaux du rapport (aucun rendement futur)
  backtest/
    market.py              ce que le moteur voit : prix d'exécution, rendements, radiations, funding
    funding.py             coût de funding d'une position, avec le délai d'exécution
    labels.py              rendements futurs à 1, 3, 7 jours (les cibles), coupés avant le holdout
    portfolio.py           du score aux poids : groupes extrêmes, inverse de la volatilité
    engine.py              le moteur : coûts, radiations, tranches, jour après jour
    metrics.py             Sharpe, Sortino, pire chute, bêta, détail par année
    ic.py                  Information Coefficient des features
    journal.py             journal de tous les backtests lancés
    experiments.py         lancer un backtest ET le consigner (seul point d'entrée)
    study.py               l'étude de la phase 3 : contrôles, IC, stratégies de référence
  models/                  phase 4
  reports/                 figures et rapports HTML
tests/                     tests automatiques
experiments/journal.jsonl  journal des expériences (une ligne par backtest)
data/                      données locales (hors git)
reports/                   rapports générés (hors git)
```

Les données locales : `data/raw/` garde les fichiers d'origine, `data/staging/` un fichier par
contrat (la mémoire du téléchargement incrémental), `data/parquet/<exchange>/` les tables
finales que tout le reste du projet lit.

## Les tables

Tout est en UTC. Dans une table journalière, la ligne du jour J décrit la journée de 00:00 à
24:00 : **ses valeurs ne sont connues qu'à la fin du jour J**. Un signal calculé avec elle ne
peut donc être exécuté qu'à l'ouverture de J + 1.

| Table | Une ligne = | Colonnes principales |
|---|---|---|
| `klines_1d` | un contrat, un jour où il a coté | `open`, `high`, `low`, `close`, `quote_volume` (volume en USDT) |
| `funding` | un paiement de funding | `funding_time`, `funding_rate`, `funding_interval_hours` |
| `open_interest_1d` | un contrat, un jour | `oi_close` (dernier relevé du jour), `oi_value_close` (en USDT) |
| `klines_1d_raw` | bougies avant nettoyage | sert uniquement au contrôle qualité |
| `klines_1h` | un contrat, une heure | `open`, `high`, `low`, `close`, `quote_volume` (15 millions de lignes) |
| `open_by_hour` | un contrat, un jour | `h00` à `h23` : prix d'ouverture de chaque heure, pour le prix d'exécution |
| `hourly_by_day` | un contrat, un jour | nombre de bougies horaires, et leur résumé, comparé à la bougie journalière |

Pour mesurer la liquidité, utiliser `quote_volume`. La colonne `volume` (en unités de l'actif)
est fausse dans les archives de Binance certains jours de 2023.

## Le holdout est verrouillé

Les dates sont figées dans la config : données jusqu'au 2026-10-31, recherche du 2020-12-01 au
2025-10-31, et les douze derniers mois (à partir du 2025-11-01) forment le holdout, la période
de test final.

* `Store.read(table)` retire les lignes du holdout par défaut. Le code de recherche ne peut pas
  les voir, même par accident. Seuls le contrôle d'intégrité et l'évaluation finale de la
  phase 5 passent `include_holdout=True`.
* Le rapport de contrôle qualité compte les anomalies du holdout mais n'en montre pas le
  détail : on ne veut pas savoir quel contrat s'est effondré pendant la période de test.
* La date de fin ne suit pas « aujourd'hui ». Si elle glissait, la frontière du holdout
  glisserait avec elle et des données de test entreraient dans la recherche. Les mois
  postérieurs au 2026-10-31 serviront plus tard de seconde période de test, encore plus propre.

## Contrats radiés : comment le biais du survivant est évité

Un contrat qui a mal fini est souvent radié. Si l'on ne téléchargeait que les contrats cotés
aujourd'hui, ces échecs disparaîtraient du passé et toute stratégie paraîtrait meilleure
qu'elle ne l'est. Au 1er janvier 2022, 136 contrats étaient cotés ; 48 d'entre eux (35 %)
n'existent plus à la fin des données.

Ce qui est fait :

1. **La liste des contrats vient du dépôt d'archives lui-même** (`data.binance.vision`), qui
   conserve les dossiers des contrats radiés, et non de l'API, qui ne liste que les vivants.
2. **Les dossiers « SETTLED » sont inclus.** Quand Binance réutilise un nom, l'ancien contrat
   est rangé dans `BNXUSDTSETTLED`, `ICPUSDT_SETTLED`, etc. Un filtre naïf « finit par USDT »
   les ferait disparaître. Il y en a 18.
3. **Vérification indépendante.** Les prix de LUNAUSDT (radié en mai 2022) sont identiques,
   bougie par bougie, à ceux que renvoie encore l'API officielle, jusqu'à son effondrement
   de 99,9 %.

Résultat : 941 dossiers, 923 noms de contrats, 936 épisodes de cotation dont 179 terminés
avant la fin des données. Treize noms ont eu plusieurs vies (radiés puis recotés, parfois pour
une autre monnaie à un prix sans rapport).

Limite qui reste : rien ne prouve que le dépôt contient tous les contrats ayant existé. Les
quinze radiations connues que j'ai cherchées y sont toutes, et le dépôt contient plus de
contrats que la liste officielle actuelle.

## Trois pièges des archives de Binance

| Piège | Ce qu'on a constaté | Ce qu'on fait |
|---|---|---|
| Jours manquants dans les fichiers mensuels | 409 jours absents, souvent les derniers jours d'un contrat avant sa radiation | on comble avec les fichiers journaliers, qui sont complets |
| Bougies fantômes | 61 100 bougies à volume nul, dont 56 877 après une radiation (le prix reste figé pendant des mois) | écartées : sans transaction, ce n'est pas une journée de cotation |
| Dossiers en double | 459 jours présents à la fois dans le dossier d'origine et dans un dossier SETTLED | une seule ligne par contrat et par jour, le dossier d'origine fait foi |

Ces règles sont dans `data/clean.py`. Chacune est comptée dans le rapport. **Aucun prix n'est
jamais retiré parce qu'il serait « trop extrême »** : en crypto, une chute de 99 % peut être
vraie.

## Contrôle qualité

`uv run quantcrypto qc` vérifie les tables et écrit un rapport HTML avec ses fichiers CSV.

* **Erreurs** (la commande échoue) : doublon, valeur manquante, prix négatif ou nul, plus haut
  inférieur à la clôture, journée sans transaction restée dans la table.
* **À examiner** (inhabituel, peut être vrai) : rendement journalier extrême, mèche énorme,
  ouverture éloignée de la clôture de la veille, trou dans un historique, taux de funding
  extrême, paiements de funding manquants, open interest nul ou relevé trop tôt.
* **Couverture** : part des journées cotées pour lesquelles on a le funding et l'open interest.
* **Dates** : cotation et radiation déduites des bougies, comparées à la liste officielle.

État au 2026-11-28 : 630 034 bougies, 0 erreur. Le funding couvre 100 % des journées cotées.
L'open interest en couvre 91,8 % : les fichiers de Binance ne commencent vraiment qu'en
décembre 2021 pour la plupart des contrats.

Les anomalies « à examiner » de la période de recherche correspondent à des événements connus :
LUNA et FTX en 2022, le krach du 10 octobre 2025 (107 mèches extrêmes ce jour-là), et des
envolées de plusieurs centaines de pour cent juste avant certaines radiations.

## Vérifications faites contre l'API officielle

Les archives ont été comparées à l'API de Binance (`fapi.binance.com`) sur des dates
antérieures au holdout :

* 5 486 bougies de 12 contrats : prix d'ouverture, plus haut, plus bas et clôture identiques.
* Volume en USDT : identique, sauf 24 journées où l'écart reste inférieur à 3 %.
* 636 paiements de funding : identiques.
* Par la source ccxt (voir plus bas) : 4 916 bougies et 14 822 paiements identiques.
* Premières bougies de 4 contrats dont la date officielle de cotation était antérieure :
  l'API donne la même première bougie que les archives. La date officielle est donc parfois
  en avance sur le vrai début des échanges.

## Provenance des fichiers de `config/reference/`

Ces petits fichiers sont versionnés parce qu'ils influencent les résultats.

* `binance_contracts.csv` : liste officielle des contrats, tirée de
  `GET https://fapi.binance.com/fapi/v1/exchangeInfo` le 2026-11-27. Elle donne le type de
  chaque contrat. Depuis décembre 2025, Binance cote 248 perpétuels sur des actions, des
  indices et des matières premières (`TRADIFI_PERPETUAL`) : ce ne sont pas des altcoins, et
  cette liste permettra de les écarter par un critère objectif. Pour la mettre à jour :
  `uv run quantcrypto reference --from-json <fichier>`.
* `binance_funding_patch.csv` : 3 255 paiements de funding absents des archives, tirés de
  `GET /fapi/v1/fundingRate` le 2026-11-27 pour ICPUSDT (2021-05-11 au 2022-06-11), TLMUSDT
  (2021-07-16 au 2022-06-10), BNXUSDT (2022-03-31 au 2023-02-12) et QTUMUSDT (2020-02-19 au
  2020-03-01). Les 39 paiements que les archives avaient déjà sont identiques ; les 3 216
  autres sont ajoutés à la table. Un correctif ne fait qu'ajouter des lignes manquantes.

## L'univers d'investissement

L'univers est recalculé chaque jour, avec les seules données connues ce jour-là. Un contrat y
entre s'il passe tous ces filtres, dans l'ordre :

1. **Type admis** : une crypto, d'après la liste officielle de Binance. Les perpétuels sur
   actions, indices et matières premières sont écartés, ainsi que BTC, ETH, les stablecoins et
   les jetons adossés à l'or. Un nom peut changer de nature (MDTUSDT, altcoin radié en 2024,
   est devenu une action en 2026) : le type officiel ne s'applique qu'à partir de la date de
   cotation officielle.
2. **Historique** : 62 jours de cotation sans interruption, la durée qu'il faut pour que toutes
   ses features existent.
3. **Liquidité** : au moins 5 millions d'USDT échangés par jour en moyenne sur 30 jours.
4. **Volatilité** : au moins 20 % par an. Ce plancher écarte, sans regarder le futur, les actifs
   au prix quasi fixe : stablecoins, et jetons au cours artificiellement figé.
5. On garde les **100 plus échangés**.

Un contrat qui sera radié demain fait encore partie de l'univers aujourd'hui : on ne peut pas
le savoir. C'est voulu.

L'univers compte au moins 50 contrats sans interruption depuis le 2020-11-22. La recherche
commence donc le **2020-12-01** (`validation.research_start`) ; les données antérieures ne
servent que d'historique aux fenêtres de calcul. Avec 30 contrats au lieu de 50, on ne
gagnerait que six semaines, pour des groupes extrêmes de 3 contrats au lieu de 5.

## Les features

Chaque feature est calculée contrat par contrat, puis remplacée par son **rang parmi les
contrats de l'univers du même jour**, entre −0,5 et +0,5 (colonnes suffixées `_cs`).

| Feature | Définition | Idée économique |
|---|---|---|
| `mom_7`, `mom_14`, `mom_30`, `mom_60` | rendement cumulé sur 7 à 60 jours, sans le dernier jour | les tendances se prolongent |
| `ret_1`, `ret_3` | rendement du dernier jour, des 3 derniers jours | un mouvement brutal se corrige en partie |
| `vol_30` | volatilité annualisée sur 30 jours | les actifs très volatils sont souvent surpayés |
| `volume_shock` | volume du jour rapporté aux 30 jours précédents | une attention soudaine |
| `volume_trend` | volume moyen sur 7 jours rapporté à 30 jours | un intérêt qui monte ou s'éteint |
| `funding_level` | funding payé par jour, en moyenne sur 7 jours | des acheteurs à levier nombreux, position encombrée |
| `funding_change` | ce niveau, moins celui des 7 jours d'avant | le positionnement se tend ou se relâche |
| `oi_change` | variation de l'open interest sur 7 jours | des positions à levier s'ouvrent ou se ferment |
| `regime_ret_30`, `regime_vol_30` | rendement et volatilité de BTC sur 30 jours | état du marché, identique pour tous les contrats |

Règles communes :

* **Volume en USDT partout**, y compris pour le filtre de liquidité.
* **Calcul par épisode** : une fenêtre ne franchit jamais un jour sans cotation. Un contrat
  radié puis recoté repart de zéro, comme un contrat neuf.
* **Funding** : on additionne les paiements réels du jour. La cadence a beaucoup changé (tous
  les paiements espacés de 8 heures en 2020-2021 ; 73 % espacés de 4 heures et 4 % d'une heure
  en 2025 ; 135 contrats sur 611 en ont changé). Supposer « trois paiements par jour » serait faux.
* **Deux jeux de features** : `base` (11 features) et `with_oi` (12). L'open interest n'existe
  dans les archives qu'à partir de décembre 2021 : avant le 2022-01-01, la feature n'a aucune
  valeur et le jeu `with_oi` ne contient aucune ligne. Un modèle ne peut donc pas se servir de
  son absence pour deviner l'époque. Pour comparer les deux jeux, on les évalue sur les mêmes
  dates : `panel.dataset("base", start=panel.feature_sets["with_oi"].start)`.
* Le panel ne contient **aucun rendement futur**. Les cibles sont construites à part.

```python
from quantcrypto.config import load_config
from quantcrypto.features.panel import build_panel

panel = build_panel(load_config())          # période de recherche uniquement
X = panel.dataset("base")                   # index (date, symbol), colonnes normalisées
```

## Horaires : quand sait-on quoi, et à quel prix exécute-t-on ?

Tout est en UTC.

| Donnée du jour J | Arrêtée à | Sert à |
|---|---|---|
| Clôture et volume en USDT de la bougie journalière | J 23:59:59.999 | momentum, retournement, volatilité, volume, univers, régime |
| Paiements de funding | le dernier à 16:00, 20:00 ou 23:00 selon la cadence | funding |
| Open interest | relevé de 23:55 | open interest |
| **Calcul du signal** | **J + 1 à 00:00** | toutes les features du jour J sont connues |
| **Exécution** | **J + 1 à 00:00 + `execution.delay_hours`** (1 heure par défaut) | backtest |

Le paiement de funding de J + 1 à 00:00 tombe à l'instant du calcul : il est rangé dans le jour
J + 1 et le signal du jour J ne l'utilise pas.

Le marché ne ferme jamais, donc l'ouverture de J + 1 **est** la clôture de J. Exécuter « à
l'ouverture suivante » reviendrait à traiter au prix qui a servi à calculer le signal. D'où un
délai réglable entre le calcul et l'exécution. Le coût de funding en tient déjà compte
(`backtest/funding.py`) : une position règle les paiements tombés entre son entrée et sa sortie,
celui de l'instant exact de la sortie compris.

Le prix d'exécution est le **prix d'ouverture de la bougie horaire** qui commence
`delay_hours` après minuit : 01:00 UTC avec le réglage par défaut. Si cette bougie manque pour
un contrat, l'ordre n'est pas exécuté ce jour-là : on ne lui substitue jamais le prix d'une
heure voisine (cela arrive pour 0,02 % des ordres).

## Contrôle anti look-ahead

Une feature du passé ne doit pas dépendre du futur. La preuve est une expérience
(`features/lookahead.py`) : on calcule le panel avec toutes les données, puis avec les données
coupées à une date T, comme si le futur n'existait pas encore. Tout ce qui concerne les jours
jusqu'à T doit être strictement identique : mêmes contrats dans l'univers, mêmes valeurs.

Les tests automatiques font cette expérience sur un faux marché qui contient tous les cas
tordus (contrat radié, recoté à une autre échelle de prix, nom réutilisé pour une action,
stablecoin non déclaré), de trois façons :

* en **coupant** les données à 17 dates différentes ;
* en **réécrivant** tout ce qui suit la date T : prix, volumes, funding, open interest,
  radiations, nouveaux contrats ;
* en **injectant de vraies fuites** (rendement du lendemain, moyenne centrée, normalisation sur
  toute la période, comblement par la valeur suivante, biais du survivant) pour vérifier que le
  contrôle les attrape. Un test qui ne peut pas échouer ne prouve rien.

`uv run quantcrypto features` refait l'expérience sur les vraies données de recherche et
l'inscrit dans le rapport.

## Le moteur de backtest

Le moteur (`backtest/engine.py`) fait vivre un portefeuille jour après jour. Tout est exprimé
en fraction du capital. Pour un signal calculé avec les données du jour J :

1. **J + 1 à 01:00** : on traite pour rejoindre les poids visés, au prix d'ouverture de la bougie
   horaire. Jamais au prix qui a servi à calculer le signal.
2. **Jusqu'à J + 2 à 01:00** : les positions gagnent ou perdent avec les prix et règlent les
   paiements de funding réellement tombés dans l'intervalle, à leurs horaires réels (toutes les
   8 heures, 4 heures ou 1 heure selon le contrat et l'époque).
3. Les poids dérivent avec les prix jusqu'au rebalancement suivant.

Chaque résultat est donné **avant et après coûts**, et la différence est décomposée. Les postes
s'additionnent exactement : avant coûts + frais + slippage + funding + radiations = après coûts.

| Poste | Hypothèse (`config/default.yaml`, section `backtest`) |
|---|---|
| Frais | 0,05 % du montant traité (tarif « taker ») |
| Slippage | 0,02 % de demi-écart, plus un impact de marché qui grandit comme la racine du montant traité rapporté au volume moyen du contrat en USDT ; capital supposé : 100 000 USD |
| Funding | les paiements réels ; une position acheteuse paie quand le taux est positif |
| Radiation | sortie au dernier prix connu, moins 5 % de pénalité |
| Test de résistance | tout est relancé en doublant frais, slippage et pénalité |

Trois choix à connaître :

* **Radiations.** Un contrat qui cesse de coter pendant qu'on le détient sort au dernier prix
  connu, avec la pénalité. La fin des données, elle, n'est pas une radiation.
* **Rebalancement hebdomadaire par tranches.** Rebalancer tout le portefeuille une fois par
  semaine oblige à choisir un jour, et le résultat en dépend beaucoup : pour la stratégie de
  funding, le Sharpe va de 0,09 à 1,16 selon le jour de la semaine, à cause d'un seul contrat qui
  s'envole en septembre 2025. Le capital est donc réparti en sept tranches égales, chacune
  rebalancée une fois par semaine, chacune son jour (`simulate_tranches`). Chaque position est
  tenue une semaine, un septième du portefeuille est renouvelé chaque jour, et aucun jour n'est
  choisi. Le rapport garde le résultat de chaque tranche, pour montrer la dispersion.
* **Ruine.** Si la perte d'un jour dépasse le capital (possible avec des ventes à découvert), la
  simulation s'arrête et le signale, au lieu de continuer avec un capital négatif.

Le moteur a ses propres tests, écrits avant toute stratégie (`tests/test_backtest.py`) :

* un portefeuille équipondéré redonne un **calcul fait à la main**, avec et sans rebalancement,
  frais compris ;
* un **signal aléatoire** ne gagne rien avant coûts et perd les coûts après ;
* un **signal qui triche** (le rendement du lendemain) gagne une fortune, et la même information
  décalée d'un jour ne vaut plus rien : le moteur n'a donc pas de décalage de dates ;
* funding, radiation, fin des données, contrat qui part et revient, tranches, ruine.

Pour tester une stratégie, on passe toujours par `experiments.run`, qui simule **et** consigne.

### La frontière du holdout dans le backtest

Aucun rendement de backtest et aucune cible n'utilise un prix postérieur au 2025-10-31. Le
dernier jour de détention est le 30 octobre (sortie à l'exécution du 31). Les cibles à 1, 3 et
7 jours s'arrêtent d'autant plus tôt que l'horizon est long : un rendement futur qui déborderait
sur le holdout est laissé vide, pas tronqué. Deux tests le garantissent, dont une preuve par
l'absurde : on rend le holdout délirant (prix multipliés par mille), et aucun résultat de
recherche ne bouge d'un chiffre.

### Le journal des expériences

Si l'on essaie cent stratégies sans valeur, la meilleure affichera quand même un beau Sharpe,
par pur hasard. Pour juger un résultat, il faut savoir combien d'essais l'ont précédé : c'est ce
que corrigera le Deflated Sharpe Ratio en phase 5. Chaque backtest lancé ajoute donc une ligne
à `experiments/journal.jsonl` (réglages, période, niveau de coûts, métriques). On n'y fait
qu'ajouter. Relancer deux fois le même backtest ne compte pas pour deux essais, et les contrôles
du moteur ne comptent pas comme des tentatives de gagner de l'argent.

À la fin de la phase 3, le journal compte **42 stratégies distinctes** : les 28 du rapport, plus
les 14 variantes hebdomadaires « un seul jour par semaine », abandonnées pour les tranches mais
essayées quand même.

## Résultats de la phase 3

Période : du 2020-12-02 au 2025-10-30, soit 1 794 jours. Sharpe **après coûts** des
portefeuilles long/short (le dixième le mieux noté à l'achat, le dixième le moins bien noté à
la vente, poids en inverse de la volatilité) :

| Signal | Quotidien | Hebdomadaire | Hebdomadaire, coûts × 2 |
|---|---|---|---|
| Momentum 7 jours | −0,30 | +0,32 | +0,01 |
| Momentum 14 jours | +0,38 | +0,63 | +0,43 |
| Momentum 30 jours | +0,36 | +0,78 | +0,63 |
| Momentum 60 jours | +0,26 | +0,50 | +0,38 |
| Retournement 1 jour | −1,72 | −1,03 | −1,58 |
| Retournement 3 jours | −1,51 | −1,16 | −1,54 |
| Funding (acheter les bas, vendre les élevés) | +0,88 | +0,94 | +0,73 |

Références : BTC acheté et conservé, +0,69 ; univers équipondéré, +0,39.

Comment lire ces chiffres :

* **Aucun n'atteint le seuil d'alerte de 2**, au-delà duquel un résultat est traité comme un bug
  probable.
* **Les coûts décident de tout à un jour.** Le retournement gagne avant coûts et perd 67 % par an
  après : il fait tourner 172 % du capital par jour.
* **Le funding est un portage, pas une prévision.** En hebdomadaire, il gagne par an 23,1 % en
  paiements de funding encaissés et 12,1 % sur les prix ; il en reste 28,8 % après coûts.
* **Le momentum tient à une poignée de journées.** Sans ses 5 meilleures journées sur 1 794, le
  Sharpe du momentum à 30 jours rebalancé chaque jour passe de 0,36 à 0,08. Et l'IC de toutes
  les features de prix est *négatif* : le contrat typique du groupe acheté fait moins bien que
  les autres, ce sont de rares envolées qui rendent le groupe gagnant en moyenne.
* **L'incertitude est grande.** Sur cinq ans, un Sharpe n'est connu qu'à environ ± 0,5 près (une
  erreur type). Aucune de ces stratégies ne se distingue nettement de BTC acheté et conservé.
* **Les positions dérivent.** Entre deux rebalancements, une position vendue qui s'envole grossit
  toute seule : l'une a atteint 47 % du capital. Rien ne plafonne encore le poids d'un contrat.

Le détail est dans `reports/backtest/binance/backtest_report.html`.

## Changer d'exchange

Tout le projet lit les mêmes tables, quel que soit l'exchange. Pour en changer, on écrit une
petite config qui hérite de la principale, comme `config/bybit.yaml` :

```yaml
extends: default.yaml
data:
  exchange: bybit        # les tables vont dans data/parquet/bybit/
  source: ccxt
  ccxt_exchange: bybit   # ou okx, binanceusdm
```

La source `ccxt` a été essayée sur Bybit, OKX et Binance. Ses limites :

* **Elle ne voit que les contrats encore cotés.** Un historique construit ainsi souffre du
  biais du survivant et ne doit pas servir seul à un backtest. Elle est utile pour comparer,
  et plus tard pour suivre les jours récents.
* Le volume en USDT est estimé, et le nombre de transactions est absent.
* OKX ne garde qu'environ trois mois de funding. Seul Bybit donne l'historique d'open interest.

Avant de se fier à un nouvel exchange, lancer `quantcrypto compare` contre Binance. Un même
actif doit avoir des rendements quasi identiques partout : sur les contrats essayés (BTC, SOL,
DOGE, PEPE), la corrélation est supérieure à 0,997 entre Binance, Bybit et OKX. Un rapport de
volumes de 0,01 ou de 1000 trahit une erreur d'unité.

**Si votre réseau bloque un exchange**, la variable d'environnement `QUANTCRYPTO_PROXY` fait
passer la source ccxt par un relais que vous contrôlez, par exemple un tunnel SSH vers un
serveur à vous :

```powershell
ssh -N -D 127.0.0.1:1080 utilisateur@mon-serveur      # dans un premier terminal
$env:QUANTCRYPTO_PROXY = "socks5h://127.0.0.1:1080"    # dans un second
uv run quantcrypto --config config/bybit.yaml download
```

Les archives de Binance (`data.binance.vision`) n'en ont pas besoin.

## Reproductibilité

* Les versions des bibliothèques sont figées par `uv.lock`.
* Chaque rapport affiche l'empreinte de la config qui l'a produit. Deux résultats ne sont
  comparables que s'ils portent la même empreinte.
* Les dates de début, de fin et de holdout sont écrites dans la config, jamais calculées à
  partir de la date du jour.
* Chaque fichier téléchargé est vérifié contre l'empreinte MD5 publiée par le dépôt.

## Phase 4 : modèles et validation walk-forward

Le plan complet (expériences, grilles de réglages, critères de décision) est dans
`experiments/plan_phase4.md`. Il a été écrit, et son empreinte inscrite au journal
(`uv run quantcrypto plan experiments/plan_phase4.md`), **avant** le premier lancement.

### Règles d'exécution d'un petit compte

Le moteur `backtest/account.py` simule un vrai compte de 1 000 USD :

* les sept tranches hebdomadaires sont additionnées en **une seule cible nette** ; on ne
  traite chaque jour que la différence avec les positions détenues ;
* **plafond** de 10 % du capital par contrat dans la cible, et **contrôle quotidien** : une
  position qui dépasse 15 % est ramenée à 10 %, coûts compris ;
* **zone de non-trading** : pas d'ordre si l'écart est inférieur à 0,5 % du capital ou au
  montant minimum de l'exchange ;
* **montant minimum et pas de quantité** de chaque contrat, tirés de la réponse officielle
  `GET /fapi/v1/exchangeInfo` de Binance (instantané du 2026-11-27), convertie par
  `uv run quantcrypto trading-rules --from-json <fichier> --snapshot <date>` en
  `config/reference/binance_trading_rules.csv`. Pour les 29 contrats disparus de la liste
  officielle, le pas est déduit des volumes horaires (un volume est un multiple du pas ; la
  méthode retrouve le pas officiel dans 96 % des cas) et le minimum vaut 5 USD. Limite : les
  règles du jour de l'instantané sont appliquées à tout l'historique.

Le même code simule aussi le portefeuille **théorique** (quantités libres, aucune contrainte),
pour mesurer ce que coûtent les contraintes réelles.

### Modèles

Cible : rang du rendement à 7 jours parmi les contrats du jour. Réentraînement mensuel, 16 jours
d'écart (purge + embargo) entre l'entraînement et le test, réglages choisis sur la fin de la
seule période d'entraînement. Un garde-fou arrête tout si une cible d'entraînement n'était pas
encore connue le jour du réentraînement, et un test réécrit le futur pour vérifier qu'aucune
prévision passée ne bouge.

### Résultats (compte de 1 000 USD exécutable, après coûts)

| Stratégie | Période | IC à 7 j | Sharpe | Coûts × 2 |
|---|---|---|---|---|
| Funding (nouvelles règles) | 2020-12 → 2025-10 | – | +1,27 | +1,06 |
| Momentum 30 j (nouvelles règles) | 2020-12 → 2025-10 | – | +0,70 | +0,55 |
| Baseline (mom_30 + funding) | P1 : 2022 → 2025-10 | −0,01 | +0,59 | +0,43 |
| Ridge | P1 | +0,10 | −0,34 | −0,49 |
| LightGBM | P1 | +0,12 | −0,02 | −0,22 |
| LightGBM, entraîné depuis 2022 | P2 : 2023-02 → 2025-10 | +0,14 | +0,26 | +0,14 |
| LightGBM + open interest, depuis 2022 | P2 | +0,14 | 0,00 | −0,10 |

Références sur les mêmes périodes : funding +0,75 (P1) et +0,65 (P2) ; BTC acheté et conservé
+0,56 (P1) et +1,23 (P2).

**Conclusion : pas d'edge statistiquement crédible.** Aucun modèle ne remplit les critères
fixés d'avance. Les modèles classent bien les contrats (ils évitent surtout les plus volatils),
mais les rares envolées des contrats vendus et les coûts effacent le gain. Le funding, meilleure
stratégie du projet, a un Deflated Sharpe de 32 % après 49 essais, loin des 95 % requis.


## Phase 5 : robustesse du funding et lecture unique du holdout

```powershell
uv run quantcrypto robustness              # 5A, période de recherche seulement
uv run quantcrypto plan experiments/holdout_criteria.md
uv run quantcrypto holdout                 # 5B : refuse de tourner une seconde fois
uv run quantcrypto holdout --report-only   # refait le rapport à partir des résultats enregistrés
```

Rapport : `reports/phase5/binance/phase5_report.html`. Les définitions de la robustesse
(`experiments/plan_phase5.md`) et les critères du holdout (`experiments/holdout_criteria.md`) ont
été écrits et inscrits au journal **avant** les lancements. Les critères du holdout ont même été
écrits avant les résultats de robustesse.

**Robustesse (recherche, compte de 1 000 USD).** Sharpe de 1,27 après coûts ; positif à coûts × 2
et × 3 pour 1 000, 10 000 et 100 000 USD ; positif 4 années sur 5 (2025 : −0,11) ; 0,64 sans les
10 contrats qui ont le plus rapporté, mais −0,17 avant coûts : sans eux, il ne vivait que du
funding encaissé.

**Holdout (2025-11-01 → 2026-10-30), compte neuf de 1 000 USD.**

| Stratégie | Sharpe après coûts | Rendement | Pire chute | Verdict |
|---|---|---|---|---|
| Funding | −1,65 | −57,5 % | −64,5 % | échec |
| LightGBM depuis 2022 | −1,21 | −51,8 % | −60,3 % | échec |
| BTC acheté et conservé | −0,66 | −31,5 % | −47,3 % | référence |
| Univers équipondéré | +0,23 | +0,9 % | −32,3 % | référence |

Le funding a encaissé +127 % par an de funding et perdu −197 % par an sur les prix ; LightGBM a
fait l'inverse (+28 % sur les prix, −84 % de funding). Le contrôle de cohérence est passé : le
funding rejoué sur la recherche avec le holdout chargé redonne exactement le Sharpe de la phase 4.

**Paper trading : non recommandé**, selon la règle fixée avant la lecture (les trois conditions
de robustesse sont remplies, mais la stratégie a échoué sur le holdout).

Deux remarques sur le déroulement : le fichier `holdout_summary.json` (IC du modèle, couverture
des règles) a été reconstitué à partir du journal et du premier rapport, car la première version
du code ne l'enregistrait pas ; aucune donnée du holdout n'a été relue après la lecture unique.
Limite : les connaissances de l'assistant qui a mené le projet couvrent une partie du holdout
(environ jusqu'à mi-2026) ; elles n'ont servi à aucun choix.
