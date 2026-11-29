"""Moteur de backtest : fait vivre un portefeuille jour après jour, coûts compris.

Chaque jour de détention D se déroule ainsi :

  1. À l'instant d'exécution T(D), si c'est un jour de rebalancement, on traite pour
     rejoindre les poids visés. Chaque transaction paie :
       * les frais « taker » : un pourcentage du montant traité ;
       * le slippage : le demi-écart acheteur/vendeur, plus l'impact de marché, qui grandit
         avec la taille de l'ordre rapportée au volume du contrat en USDT.
  2. De T(D) à T(D + 1), les positions gagnent ou perdent avec les prix, et règlent les
     paiements de funding réellement tombés dans l'intervalle (une position acheteuse paie
     quand le taux est positif, une position vendeuse encaisse).
  3. Un contrat qui cesse de coter pendant la détention sort au dernier prix connu, avec une
     pénalité.
  4. Les poids dérivent avec les prix jusqu'au prochain rebalancement.

Le résultat distingue toujours le rendement AVANT coûts (les prix seuls) du rendement APRÈS
coûts, avec le détail : frais, slippage, funding, pénalités de radiation.

Tout est exprimé en fraction du capital du jour. Le capital en dollars n'intervient que
dans l'impact de marché.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from quantcrypto.backtest.market import Market
from quantcrypto.config import BacktestConfig

DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class CostModel:
    fee_rate: float  # frais par unité de montant traité
    half_spread: float  # demi-écart acheteur/vendeur, par unité de montant traité
    impact_coefficient: float
    capital_usd: float
    delisting_penalty: float
    fallback_adv_usd: float  # volume supposé quand celui du contrat est inconnu
    multiplier: float = 1.0  # test de résistance : multiplie frais, slippage et pénalité

    @classmethod
    def from_config(cls, bcfg: BacktestConfig, fallback_adv_usd: float, multiplier: float = 1.0) -> "CostModel":
        return cls(
            fee_rate=bcfg.fee_bps / 1e4,
            half_spread=bcfg.half_spread_bps / 1e4,
            impact_coefficient=bcfg.impact_coefficient,
            capital_usd=bcfg.capital_usd,
            delisting_penalty=bcfg.delisting_penalty,
            fallback_adv_usd=fallback_adv_usd,
            multiplier=multiplier,
        )

    @classmethod
    def free(cls) -> "CostModel":
        """Aucun coût : sert aux tests et aux comparaisons."""
        return cls(0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0)

    def slippage_rate(self, traded: np.ndarray, adv: np.ndarray, volatility: np.ndarray) -> np.ndarray:
        """Slippage par unité de montant traité, pour des ordres de taille `traded` (fraction du capital)."""
        return self.slippage_rate_usd(traded * self.capital_usd, adv, volatility)

    def slippage_rate_usd(self, traded_usd: np.ndarray, adv: np.ndarray, volatility: np.ndarray) -> np.ndarray:
        """Slippage par unité de montant traité, pour des ordres de `traded_usd` dollars.

        Loi en racine carrée, usuelle pour l'impact de marché : traiter quatre fois plus gros
        coûte deux fois plus cher par dollar. La volatilité journalière donne l'échelle.
        """
        adv = np.where(np.isfinite(adv) & (adv > 0), adv, self.fallback_adv_usd)
        typical = np.nanmedian(volatility) if np.isfinite(volatility).any() else 1.0
        daily_vol = np.where(np.isfinite(volatility), volatility, typical) / np.sqrt(DAYS_PER_YEAR)
        participation = traded_usd / adv
        return self.multiplier * (self.half_spread + self.impact_coefficient * daily_vol * np.sqrt(participation))


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame  # une ligne par jour de détention (voir `COLUMNS`)
    weights: pd.DataFrame  # poids détenus pendant chaque jour de détention, après les transactions du jour
    n_untradable_targets: int  # poids visés non exécutés faute de prix d'exécution ce jour-là
    n_delisting_exits: int  # positions fermées de force par une radiation
    n_stale_positions: int  # positions sans rendement connu (ne devrait jamais arriver)
    ruined_on: pd.Timestamp | None = None  # jour où le capital a été entièrement perdu, s'il y en a un
    n_control_trades: int = 0  # positions ramenées de force sous le plafond par le contrôle quotidien
    equity: pd.Series | None = None  # capital en dollars au début de chaque jour (moteur « compte » seulement)
    trading: pd.DataFrame | None = None  # ordres passés, bloqués ou évités, jour par jour (moteur « compte » seulement)


COLUMNS = ["gross", "fees", "slippage", "funding", "delisting", "net", "turnover", "long", "short", "n_long", "n_short"]


def simulate(
    market: Market,
    target_weights: pd.DataFrame,
    costs: CostModel,
    rebalance_every: int = 1,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    control: tuple[float, float] | None = None,
) -> BacktestResult:
    """Simule un portefeuille. Ne tient aucun journal : pour une stratégie, passer par `experiments.run`.

    `target_weights` : poids visés par jour de détention (déjà décalés d'un jour par rapport au signal).
    `rebalance_every` : 1 = tous les jours, 7 = une fois par semaine à partir du premier jour simulé
    (un jour de la semaine arbitraire : pour une stratégie, préférer `simulate_tranches`).
    `start`, `end` : premier et dernier jour de détention (par défaut, tout ce que les données permettent).
    `control` : (seuil, plafond). Contrôle quotidien : une position qui dépasse `seuil` en valeur
    absolue est ramenée à `plafond`, en payant les coûts de la transaction. Entre deux
    rebalancements, une position vendue qui s'envole grossit toute seule : ce contrôle l'arrête.
    """
    dates, symbols = market.dates, market.symbols
    last = market.last_holding_day if end is None else min(pd.Timestamp(end), market.last_holding_day)
    targets = target_weights.reindex(index=dates, columns=symbols).astype(float).fillna(0.0).to_numpy()
    has_target = np.abs(targets).sum(axis=1) > 0
    if not has_target.any():
        raise ValueError("aucun poids visé : le portefeuille est vide sur toute la période")
    first = dates[np.argmax(has_target)] if start is None else max(pd.Timestamp(start), dates[np.argmax(has_target)])
    first_index, last_index = dates.get_loc(first), dates.get_loc(last)
    if first_index > last_index:
        raise ValueError("la période de simulation est vide")

    returns = market.holding_return.to_numpy()
    delisted = market.delisted.to_numpy()
    funding = market.funding.to_numpy()
    tradable = market.price.notna().to_numpy()
    adv, volatility = market.adv.to_numpy(), market.volatility.to_numpy()

    n_days, n_symbols = last_index - first_index + 1, len(symbols)
    rows = np.zeros((n_days, len(COLUMNS)))
    held = np.zeros((n_days, n_symbols))
    weights = np.zeros(n_symbols)
    n_untradable = n_exits = n_stale = n_control = 0
    ruined_on = None

    for step, day in enumerate(range(first_index, last_index + 1)):
        trade = np.zeros(n_symbols)
        if step % rebalance_every == 0:
            wanted = targets[day]
            can_trade = tradable[day]
            n_untradable += int(((wanted != 0) & ~can_trade).sum())
            trade = np.where(can_trade, wanted - weights, 0.0)
        if control is not None:
            threshold, ceiling = control
            after = weights + trade
            over = (np.abs(after) > threshold) & tradable[day]
            if over.any():
                n_control += int(over.sum())
                trade = np.where(over, np.sign(after) * ceiling - weights, trade)
        traded = np.abs(trade)
        turnover = traded.sum()
        fees = costs.multiplier * costs.fee_rate * turnover
        slippage = float((costs.slippage_rate(traded, adv[day], volatility[day]) * traded).sum()) if turnover > 0 else 0.0
        weights = weights + trade

        held[step] = weights
        open_positions = weights != 0
        day_return = returns[day]
        stale = open_positions & np.isnan(day_return)
        n_stale += int(stale.sum())
        day_return = np.where(np.isnan(day_return), 0.0, day_return)
        exits = open_positions & delisted[day]
        n_exits += int(exits.sum())

        gross = float((weights * day_return).sum())
        funding_pnl = -float((weights * funding[day]).sum())
        penalty = costs.multiplier * costs.delisting_penalty * float(np.abs(weights[exits]).sum())
        net = gross - fees - slippage + funding_pnl - penalty
        rows[step] = [
            gross, -fees, -slippage, funding_pnl, -penalty, net, turnover,
            weights[weights > 0].sum(), weights[weights < 0].sum(), (weights > 0).sum(), (weights < 0).sum(),
        ]  # fmt: skip

        if net <= -1.0:
            # Ruine : la perte du jour dépasse le capital (possible avec des ventes à découvert, quand
            # un contrat vendu s'envole). On s'arrête là : continuer avec un capital négatif n'aurait
            # aucun sens. Les jours suivants restent à zéro, sans position.
            ruined_on = dates[day]
            break

        # Les poids dérivent avec les prix ; une position radiée ou sans prix est soldée.
        weights = weights * (1.0 + day_return) / (1.0 + net)
        weights[exits | stale] = 0.0

    index = dates[first_index : last_index + 1]
    return BacktestResult(
        daily=pd.DataFrame(rows, index=index, columns=COLUMNS),
        weights=pd.DataFrame(held, index=index, columns=symbols),
        n_untradable_targets=n_untradable,
        n_delisting_exits=n_exits,
        n_stale_positions=n_stale,
        ruined_on=ruined_on,
        n_control_trades=n_control,
    )


def simulate_tranches(
    market: Market,
    target_weights: pd.DataFrame,
    costs: CostModel,
    rebalance_every: int,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    control: tuple[float, float] | None = None,
) -> tuple[BacktestResult, list[BacktestResult]]:
    """Rebalancement espacé, sans jour de départ arbitraire.

    Rebalancer « tous les 7 jours à partir du premier jour simulé », c'est choisir un jour de la
    semaine parmi sept, et le résultat en dépend, parfois beaucoup : il suffit qu'un contrat
    s'envole la veille ou le lendemain du rebalancement. La réponse classique est de répartir
    le capital en 7 tranches égales. Chacune suit la même stratégie et se rebalance tous les
    7 jours, mais chacune son jour. Chaque position est donc bien tenue une semaine, et un
    septième du portefeuille est renouvelé chaque jour.

    Les tranches partagent le même compte : rien n'est transféré de l'une à l'autre, et le
    capital total est la somme des tranches. Une tranche qui n'a pas encore commencé reste en
    liquidités. Chaque tranche traitant des ordres plus petits, l'impact de marché est calculé
    sur sa part du capital.

    Renvoie le portefeuille d'ensemble et le détail par tranche, qui montre la dispersion d'un
    jour de rebalancement à l'autre.
    """
    if rebalance_every < 2:
        raise ValueError("les tranches n'ont de sens que pour un rebalancement espacé (au moins 2 jours)")
    sliced = replace(costs, capital_usd=costs.capital_usd / rebalance_every)
    # Le contrôle quotidien s'applique à chaque tranche, par rapport à son propre capital : si
    # aucune tranche ne dépasse le seuil, le compte entier ne le dépasse pas non plus.
    tranches = [simulate(market, target_weights, sliced, rebalance_every, start, end, control)]
    index = tranches[0].daily.index
    for offset in range(1, min(rebalance_every, len(index))):
        tranches.append(simulate(market, target_weights, sliced, rebalance_every, index[offset], end, control))

    n_days, n_columns = len(index), len(COLUMNS)
    rows = np.zeros((rebalance_every, n_days, n_columns))
    held = np.zeros((rebalance_every, n_days, len(market.symbols)))
    for number, tranche in enumerate(tranches):
        late = n_days - len(tranche.daily)  # jours passés en liquidités avant le départ de la tranche
        rows[number, late:] = tranche.daily.to_numpy()
        held[number, late:] = tranche.weights.to_numpy()

    # Capital de chaque tranche au début de chaque journée (1 au départ), puis sa part du capital total.
    net = rows[:, :, COLUMNS.index("net")]
    at_close = np.cumprod(1.0 + net, axis=1)
    at_open = np.hstack([np.ones((rebalance_every, 1)), at_close[:, :-1]])
    total = at_open.sum(axis=0)
    alive = np.logical_and.accumulate(total > 0)  # le compte entier est-il encore debout ?
    share = np.where(alive, at_open / np.where(alive, total, 1.0), 0.0)

    combined = (share[:, :, None] * rows).sum(axis=0)
    weights = (share[:, :, None] * held).sum(axis=0)
    combined[:, COLUMNS.index("n_long")] = (weights > 0).sum(axis=1)
    combined[:, COLUMNS.index("n_short")] = (weights < 0).sum(axis=1)

    ruined_on = None
    wiped = np.flatnonzero(combined[:, COLUMNS.index("net")] <= -1.0)
    if len(wiped):  # la perte du jour dépasse le capital de tout le compte : on s'arrête là
        ruined_on = index[wiped[0]]
        combined[wiped[0] + 1 :] = 0.0
        weights[wiped[0] + 1 :] = 0.0

    forced = (weights != 0) & market.delisted.loc[index].to_numpy()
    whole = BacktestResult(
        daily=pd.DataFrame(combined, index=index, columns=COLUMNS),
        weights=pd.DataFrame(weights, index=index, columns=market.symbols),
        n_untradable_targets=sum(t.n_untradable_targets for t in tranches),
        n_delisting_exits=int(forced.sum()),  # une radiation compte une fois, même si plusieurs tranches détenaient le contrat
        n_stale_positions=sum(t.n_stale_positions for t in tranches),
        ruined_on=ruined_on,
        n_control_trades=sum(t.n_control_trades for t in tranches),
    )
    return whole, tranches
