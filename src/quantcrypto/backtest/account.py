"""Le moteur « compte unique » : un vrai petit compte, en dollars et en quantités.

Le moteur de la phase 3 raisonne en fractions du capital et suppose qu'on peut traiter
n'importe quelle quantité. C'est vrai pour un gros compte, pas pour 1 000 USD. Ce moteur-ci
simule un seul compte :

  1. **Une cible nette.** Chaque position est tenue `holding_days` jours : le capital est
     partagé en autant de tranches, une par jour. Plutôt que de gérer sept sous-comptes, on
     additionne les tranches : la cible du jour est la moyenne des sept derniers portefeuilles
     quotidiens. Un contrat voulu à l'achat par une tranche et à la vente par une autre ne
     donne lieu à aucun ordre : seul le solde compte.
  2. **On ne traite que la différence** entre la cible et les positions détenues.
  3. **Zone de non-trading.** Si cette différence est inférieure au montant minimum de
     l'exchange ou à un seuil (en fraction du capital), on ne fait rien : l'ordre serait refusé,
     ou coûterait plus qu'il n'apporte.
  4. **Pas de quantité.** La quantité d'un ordre est arrondie au multiple inférieur du pas du
     contrat. Une sortie complète est toujours possible (ordre de clôture, non soumis au
     montant minimum).
  5. **Contrôle quotidien.** Une position qui dépasse `control_weight` du capital est ramenée
     à `max_weight`, quoi qu'en dise la zone de non-trading.

Deux portefeuilles se comparent avec le même code : l'**exécutable** (toutes les règles
ci-dessus) et le **théorique** (`executable=False`), qui rejoint exactement la cible chaque
jour avec des quantités aussi petites qu'on veut. L'écart entre les deux est le prix des
contraintes réelles.

Le capital est un vrai solde : il grossit et fond avec les résultats, et les ordres avec lui.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcrypto.backtest.engine import COLUMNS, BacktestResult, CostModel
from quantcrypto.backtest.market import Market
from quantcrypto.backtest.portfolio import tranche_average
from quantcrypto.config import BacktestConfig
from quantcrypto.data.trading_rules import TradingRules

TRADING_COLUMNS = ["orders", "skipped", "blocked", "control", "gap"]


@dataclass(frozen=True)
class AccountRules:
    capital_usd: float  # solde de départ
    holding_days: int = 1  # nombre de tranches additionnées (1 = rebalancement quotidien)
    max_weight: float | None = None  # plafond par contrat, pour le contrôle quotidien
    control_weight: float | None = None  # seuil du contrôle quotidien (None = pas de contrôle)
    min_trade_weight: float = 0.0  # zone de non-trading, en fraction du capital
    executable: bool = True  # False = portefeuille théorique : ni minimum, ni pas, ni zone

    def __post_init__(self) -> None:
        if self.capital_usd <= 0 or self.holding_days < 1:
            raise ValueError("il faut un capital positif et au moins un jour de détention")
        if (self.control_weight is None) != (self.max_weight is None):
            raise ValueError("le contrôle quotidien demande à la fois un seuil et un plafond")

    @classmethod
    def from_config(
        cls, bcfg: BacktestConfig, capital_usd: float | None = None, executable: bool = True, holding_days: int | None = None
    ) -> "AccountRules":
        return cls(
            capital_usd=bcfg.capital_usd if capital_usd is None else capital_usd,
            holding_days=bcfg.holding_days if holding_days is None else holding_days,
            max_weight=bcfg.max_weight,
            control_weight=bcfg.control_weight,
            min_trade_weight=bcfg.min_trade_weight,
            executable=executable,
        )

    def describe(self) -> dict:
        """Ce qui entre dans le journal : tout ce qui définit la façon de tenir le portefeuille."""
        return {
            "engine": "account",
            "capital_usd": self.capital_usd,
            "holding_days": self.holding_days,
            "max_weight": self.max_weight,
            "control_weight": self.control_weight,
            "min_trade_weight": self.min_trade_weight if self.executable else 0.0,
            "portfolio": "executable" if self.executable else "theoretical",
        }


def _round_down(quantity: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Quantité arrondie au multiple inférieur du pas (un pas nul = aucune contrainte)."""
    safe = np.where(step > 0, step, 1.0)
    return np.where(step > 0, np.floor(quantity / safe + 1e-9) * safe, quantity)


def simulate_account(
    market: Market,
    daily_targets: pd.DataFrame,
    costs: CostModel,
    rules: AccountRules,
    trading_rules: TradingRules,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> BacktestResult:
    """Simule un compte. Ne tient aucun journal : pour une stratégie, passer par `experiments.run_account`.

    `daily_targets` : le portefeuille quotidien visé, par jour de détention (déjà décalé d'un
    jour par rapport au signal, et déjà plafonné). Le moteur en tire la cible nette.
    `costs.capital_usd` n'est pas utilisé ici : les ordres sont en dollars, d'après le solde.
    """
    dates, symbols = market.dates, market.symbols
    last = market.last_holding_day if end is None else min(pd.Timestamp(end), market.last_holding_day)
    targets = daily_targets.reindex(index=dates, columns=symbols).astype(float).fillna(0.0)
    has_target = (targets.abs().sum(axis=1) > 0).to_numpy()
    if not has_target.any():
        raise ValueError("aucun poids visé : le portefeuille est vide sur toute la période")
    first = dates[np.argmax(has_target)] if start is None else max(pd.Timestamp(start), dates[np.argmax(has_target)])
    first_index, last_index = dates.get_loc(first), dates.get_loc(last)
    if first_index > last_index:
        raise ValueError("la période de simulation est vide")
    # Les tranches partent du premier jour simulé : avant, le compte est en liquidités.
    net = tranche_average(targets.iloc[first_index : last_index + 1], rules.holding_days).to_numpy()

    prices = market.price.to_numpy()
    returns = market.holding_return.to_numpy()
    delisted = market.delisted.to_numpy()
    funding = market.funding.to_numpy()
    adv, volatility = market.adv.to_numpy(), market.volatility.to_numpy()
    aligned = trading_rules.aligned(symbols, 0.0)
    min_notional = aligned.min_notional.to_numpy(dtype=float)
    step_size = aligned.step_size.to_numpy(dtype=float)
    min_qty = aligned.min_qty.to_numpy(dtype=float)

    n_days, n_symbols = last_index - first_index + 1, len(symbols)
    rows = np.zeros((n_days, len(COLUMNS)))
    held = np.zeros((n_days, n_symbols))
    trading = np.zeros((n_days, len(TRADING_COLUMNS)))
    balance = np.full(n_days, np.nan)
    equity = float(rules.capital_usd)
    value = np.zeros(n_symbols)  # positions en dollars, avec leur signe
    n_untradable = n_exits = n_stale = n_control = 0
    ruined_on = None

    for step, day in enumerate(range(first_index, last_index + 1)):
        price = prices[day]
        can_trade = np.isfinite(price) & (price > 0)
        safe_price = np.where(can_trade, price, 1.0)
        wanted = net[step] * equity
        n_untradable += int(((net[step] != 0) & ~can_trade).sum())
        gap = wanted - value
        n_skipped = n_blocked = n_forced = 0

        if rules.executable:
            closing = can_trade & (net[step] == 0) & (value != 0)  # sortie complète : toujours possible
            candidate = can_trade & ~closing & (gap != 0)
            threshold = np.maximum(min_notional, rules.min_trade_weight * equity)
            large = candidate & (np.abs(gap) >= threshold)
            quantity = _round_down(np.abs(gap) / safe_price, step_size)
            notional = quantity * safe_price
            valid = large & (quantity > 0) & (quantity >= min_qty) & (notional >= min_notional)
            order = np.where(valid, np.sign(gap) * notional, 0.0)
            order[closing] = -value[closing]
            n_skipped, n_blocked = int((candidate & ~large).sum()), int((large & ~valid).sum())
        else:
            order = np.where(can_trade, gap, 0.0)

        if rules.control_weight is not None:
            after = value + order
            over = can_trade & (np.abs(after) > rules.control_weight * equity)
            if over.any():
                ceiling = rules.max_weight * equity
                if rules.executable:  # la plus grande quantité, multiple du pas, qui tient sous le plafond
                    ceiling = _round_down(ceiling / safe_price, step_size) * safe_price
                order = np.where(over, np.sign(after) * ceiling - value, order)
                n_forced = int(over.sum())
                n_control += n_forced

        traded = np.abs(order)
        turnover_usd = float(traded.sum())
        fees = costs.multiplier * costs.fee_rate * turnover_usd
        slippage = float((costs.slippage_rate_usd(traded, adv[day], volatility[day]) * traded).sum()) if turnover_usd > 0 else 0.0
        value = value + order

        open_positions = value != 0
        day_return = returns[day]
        stale = open_positions & np.isnan(day_return)
        n_stale += int(stale.sum())
        day_return = np.where(np.isnan(day_return), 0.0, day_return)
        exits = open_positions & delisted[day]
        n_exits += int(exits.sum())

        gross = float((value * day_return).sum())
        funding_pnl = -float((value * np.where(np.isnan(funding[day]), 0.0, funding[day])).sum())
        penalty = costs.multiplier * costs.delisting_penalty * float(np.abs(value[exits]).sum())
        net_usd = gross - fees - slippage + funding_pnl - penalty

        balance[step] = equity
        held[step] = value / equity
        rows[step] = [
            gross / equity, -fees / equity, -slippage / equity, funding_pnl / equity, -penalty / equity, net_usd / equity,
            turnover_usd / equity, value[value > 0].sum() / equity, value[value < 0].sum() / equity,
            (value > 0).sum(), (value < 0).sum(),
        ]  # fmt: skip
        trading[step] = [int((order != 0).sum()), n_skipped, n_blocked, n_forced, float(np.abs(wanted - value).sum()) / equity]

        if net_usd <= -equity:
            # Ruine : la perte du jour dépasse le solde. On s'arrête là ; les jours suivants restent à zéro.
            ruined_on = dates[day]
            break

        # Les positions suivent les prix ; une position radiée ou sans prix est soldée.
        value = value * (1.0 + day_return)
        value[exits | stale] = 0.0
        equity += net_usd

    index = dates[first_index : last_index + 1]
    return BacktestResult(
        daily=pd.DataFrame(rows, index=index, columns=COLUMNS),
        weights=pd.DataFrame(held, index=index, columns=symbols),
        n_untradable_targets=n_untradable,
        n_delisting_exits=n_exits,
        n_stale_positions=n_stale,
        ruined_on=ruined_on,
        n_control_trades=n_control,
        equity=pd.Series(balance, index=index, name="equity"),
        trading=pd.DataFrame(trading, index=index, columns=TRADING_COLUMNS),
    )
