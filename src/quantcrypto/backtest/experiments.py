"""Lancer un backtest ET le consigner : le seul point d'entrée pour tester une stratégie.

`run` simule le portefeuille à chaque niveau de coûts demandé, calcule les métriques avant
et après coûts, et ajoute une ligne par niveau au journal des expériences. Le moteur nu
(`engine.simulate`, `engine.simulate_tranches`) ne tient pas de journal : il est réservé aux
tests du moteur lui-même.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from quantcrypto.backtest import journal
from quantcrypto.backtest.account import AccountRules, simulate_account
from quantcrypto.backtest.engine import BacktestResult, CostModel, simulate, simulate_tranches
from quantcrypto.backtest.market import Market
from quantcrypto.backtest.metrics import DAYS_PER_YEAR, beta_to, contributions, performance, turnover
from quantcrypto.config import Config
from quantcrypto.data.trading_rules import TradingRules


@dataclass(frozen=True)
class Experiment:
    name: str
    kind: str
    params: dict
    results: dict[float, BacktestResult]  # un résultat par multiplicateur de coûts
    entries: dict[float, dict]  # la ligne de journal correspondante
    tranches: dict[float, list[BacktestResult]] = field(default_factory=dict)  # rebalancement espacé : le détail par tranche


def tranche_summary(tranches: list[BacktestResult]) -> list[dict]:
    """Une ligne par tranche : son jour de départ et son résultat propre, pour voir la dispersion entre tranches."""
    rows = []
    for tranche in tranches:
        net = performance(tranche.daily["net"])
        rows.append(
            {
                "start": tranche.daily.index[0].date().isoformat(),
                "net_sharpe": net.get("sharpe", float("nan")),
                "net_annual_mean": float(tranche.daily["net"].mean() * DAYS_PER_YEAR),
                "max_drawdown": net.get("max_drawdown", float("nan")),
            }
        )
    return rows


def summarize(result: BacktestResult, benchmark: pd.Series | None = None) -> dict:
    """Métriques d'un backtest : avant coûts, après coûts, décomposition, rotation, exposition, bêta."""
    daily = result.daily
    summary = {
        "gross": performance(daily["gross"]),
        "net": performance(daily["net"]),
        "contributions": contributions(daily),
        **turnover(daily),
        "exposure": {
            "long": float(daily["long"].mean()),
            "short": float(daily["short"].mean()),
            "n_long": float(daily["n_long"].mean()),
            "n_short": float(daily["n_short"].mean()),
        },
        "diagnostics": {
            "untradable_targets": result.n_untradable_targets,
            "delisting_exits": result.n_delisting_exits,
            "stale_positions": result.n_stale_positions,
            "ruined_on": None if result.ruined_on is None else result.ruined_on.date().isoformat(),
            "control_trades": result.n_control_trades,
            "max_gross_leverage": float(result.weights.abs().sum(axis=1).max()),
            "max_position": float(result.weights.abs().to_numpy().max()),
        },
    }
    if benchmark is not None:
        summary["beta"] = beta_to(daily["net"], benchmark)
    return summary


def run(
    cfg: Config,
    market: Market,
    name: str,
    kind: str,
    params: dict,
    target_weights: pd.DataFrame,
    rebalance_every: int = 1,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    multipliers: tuple[float, ...] | None = None,
    capital_usd: float | None = None,
    control: tuple[float, float] | None = None,
) -> Experiment:
    """Simule une stratégie à chaque niveau de coûts et consigne chaque simulation dans le journal.

    C'est le moteur de la phase 3, en fractions du capital. Pour un compte en dollars soumis aux
    règles de l'exchange, voir `run_account`.

    `kind` : « baseline » ou « model » pour une stratégie ; « engine_check » pour un contrôle du moteur.
    `params` : tout ce qui définit la stratégie (signal, sens, groupes...), pour pouvoir la refaire.
    `rebalance_every` : 1 = tous les jours. Au-delà, le capital est réparti en autant de tranches
    décalées d'un jour (voir `engine.simulate_tranches`) : le résultat ne dépend pas d'un jour de
    départ choisi au hasard.
    `capital_usd` : capital supposé pour l'impact de marché (par défaut, celui de la config).
    `control` : (seuil, plafond) du contrôle quotidien des positions, s'il y en a un.
    """
    multipliers = cfg.backtest.cost_multipliers if multipliers is None else multipliers
    capital = cfg.backtest.capital_usd if capital_usd is None else capital_usd
    benchmark_symbol = cfg.features.regime_symbol
    benchmark = market.holding_return[benchmark_symbol] if benchmark_symbol in market.symbols else None

    results: dict[float, BacktestResult] = {}
    entries: dict[float, dict] = {}
    detail: dict[float, list[BacktestResult]] = {}
    for multiplier in multipliers:
        costs = replace(CostModel.from_config(cfg.backtest, cfg.universe.min_adv_usd, multiplier), capital_usd=capital)
        strategy = {**params, "rebalance_every": rebalance_every, "delay_hours": market.delay_hours}
        if control is not None:
            strategy["control"] = list(control)
        if rebalance_every > 1:
            result, tranches = simulate_tranches(market, target_weights, costs, rebalance_every, start, end, control)
            strategy["tranches"] = rebalance_every
        else:
            result, tranches = simulate(market, target_weights, costs, rebalance_every, start, end, control), []
        period = {"start": result.daily.index[0].date().isoformat(), "end": result.daily.index[-1].date().isoformat()}
        metrics = summarize(result, benchmark)
        if tranches:
            metrics["tranches"] = tranche_summary(tranches)
        entry = {
            "kind": kind,
            "name": name,
            "strategy_key": journal.strategy_key(kind, name, strategy, cfg, period),
            "params": strategy,
            "costs": _costs_entry(cfg, multiplier, capital),
            "period": {**period, "n_days": len(result.daily)},
            "metrics": metrics,
        }
        results[multiplier] = result
        detail[multiplier] = tranches
        entries[multiplier] = journal.record(cfg, entry)
    return Experiment(name=name, kind=kind, params=params, results=results, entries=entries, tranches=detail)


def _costs_entry(cfg: Config, multiplier: float, capital_usd: float) -> dict:
    return {
        "multiplier": multiplier,
        "fee_bps": cfg.backtest.fee_bps,
        "half_spread_bps": cfg.backtest.half_spread_bps,
        "impact_coefficient": cfg.backtest.impact_coefficient,
        "capital_usd": capital_usd,
        "delisting_penalty": cfg.backtest.delisting_penalty,
    }


def trading_summary(result: BacktestResult) -> dict:
    """Ce que les règles de l'exchange ont changé : ordres passés, évités, refusés, et écart à la cible."""
    trading = result.trading
    considered = float(trading[["orders", "skipped", "blocked"]].to_numpy().sum())
    share = lambda column: float(trading[column].sum() / considered) if considered > 0 else float("nan")  # noqa: E731
    return {
        "orders_per_day": float(trading["orders"].mean()),
        "skipped_share": share("skipped"),  # écart trop petit : zone de non-trading
        "blocked_share": share("blocked"),  # écart suffisant, mais ordre refusé par le pas ou le montant minimum
        "control_trades": int(trading["control"].sum()),
        "mean_gap": float(trading["gap"].mean()),  # somme des écarts à la cible après les ordres, en fraction du capital
        "final_equity_usd": float(result.equity.dropna().iloc[-1] * (1.0 + result.daily["net"].loc[result.equity.dropna().index[-1]])),
    }


def run_account(
    cfg: Config,
    market: Market,
    name: str,
    kind: str,
    params: dict,
    daily_targets: pd.DataFrame,
    rules: AccountRules,
    trading_rules: TradingRules,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    multipliers: tuple[float, ...] | None = None,
) -> Experiment:
    """Simule une stratégie sur un compte en dollars (voir `account.simulate_account`) et consigne chaque simulation.

    `daily_targets` : le portefeuille quotidien visé, par jour de détention, déjà plafonné.
    `rules` : capital, nombre de tranches, garde-fous, portefeuille théorique ou exécutable.
    Tout ce qui définit la stratégie entre dans le journal : `params`, les règles du compte, et
    l'empreinte de ce qui fixe les données, l'univers et les features.
    """
    multipliers = cfg.backtest.cost_multipliers if multipliers is None else multipliers
    benchmark_symbol = cfg.features.regime_symbol
    benchmark = market.holding_return[benchmark_symbol] if benchmark_symbol in market.symbols else None
    strategy = {**params, **rules.describe(), "delay_hours": market.delay_hours, "research": cfg.research_fingerprint}

    results: dict[float, BacktestResult] = {}
    entries: dict[float, dict] = {}
    for multiplier in multipliers:
        costs = CostModel.from_config(cfg.backtest, cfg.universe.min_adv_usd, multiplier)
        result = simulate_account(market, daily_targets, costs, rules, trading_rules, start, end)
        period = {"start": result.daily.index[0].date().isoformat(), "end": result.daily.index[-1].date().isoformat()}
        metrics = summarize(result, benchmark)
        metrics["trading"] = trading_summary(result)
        entry = {
            "kind": kind,
            "name": name,
            "strategy_key": journal.strategy_key(kind, name, strategy, cfg, period),
            "params": strategy,
            "costs": _costs_entry(cfg, multiplier, rules.capital_usd),
            "period": {**period, "n_days": len(result.daily)},
            "metrics": metrics,
        }
        results[multiplier] = result
        entries[multiplier] = journal.record(cfg, entry)
    return Experiment(name=name, kind=kind, params=strategy, results=results, entries=entries)
