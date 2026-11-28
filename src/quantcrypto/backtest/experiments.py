"""Lancer un backtest ET le consigner : le seul point d'entrée pour tester une stratégie.

`run` simule le portefeuille à chaque niveau de coûts demandé, calcule les métriques avant
et après coûts, et ajoute une ligne par niveau au journal des expériences. Le moteur nu
(`engine.simulate`, `engine.simulate_tranches`) ne tient pas de journal : il est réservé aux
tests du moteur lui-même.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quantcrypto.backtest import journal
from quantcrypto.backtest.engine import BacktestResult, CostModel, simulate, simulate_tranches
from quantcrypto.backtest.market import Market
from quantcrypto.backtest.metrics import DAYS_PER_YEAR, beta_to, contributions, performance, turnover
from quantcrypto.config import Config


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
) -> Experiment:
    """Simule une stratégie à chaque niveau de coûts et consigne chaque simulation dans le journal.

    `kind` : « baseline » ou « model » pour une stratégie ; « engine_check » pour un contrôle du moteur.
    `params` : tout ce qui définit la stratégie (signal, sens, groupes...), pour pouvoir la refaire.
    `rebalance_every` : 1 = tous les jours. Au-delà, le capital est réparti en autant de tranches
    décalées d'un jour (voir `engine.simulate_tranches`) : le résultat ne dépend pas d'un jour de
    départ choisi au hasard.
    """
    multipliers = cfg.backtest.cost_multipliers if multipliers is None else multipliers
    benchmark_symbol = cfg.features.regime_symbol
    benchmark = market.holding_return[benchmark_symbol] if benchmark_symbol in market.symbols else None

    results: dict[float, BacktestResult] = {}
    entries: dict[float, dict] = {}
    detail: dict[float, list[BacktestResult]] = {}
    for multiplier in multipliers:
        costs = CostModel.from_config(cfg.backtest, cfg.universe.min_adv_usd, multiplier)
        strategy = {**params, "rebalance_every": rebalance_every, "delay_hours": market.delay_hours}
        if rebalance_every > 1:
            result, tranches = simulate_tranches(market, target_weights, costs, rebalance_every, start, end)
            strategy["tranches"] = rebalance_every
        else:
            result, tranches = simulate(market, target_weights, costs, rebalance_every, start, end), []
        period = {"start": result.daily.index[0].date().isoformat(), "end": result.daily.index[-1].date().isoformat()}
        metrics = summarize(result, benchmark)
        if tranches:
            metrics["tranches"] = tranche_summary(tranches)
        entry = {
            "kind": kind,
            "name": name,
            "strategy_key": journal.strategy_key(kind, name, strategy, cfg, period),
            "params": strategy,
            "costs": {
                "multiplier": multiplier,
                "fee_bps": cfg.backtest.fee_bps,
                "half_spread_bps": cfg.backtest.half_spread_bps,
                "impact_coefficient": cfg.backtest.impact_coefficient,
                "capital_usd": cfg.backtest.capital_usd,
                "delisting_penalty": cfg.backtest.delisting_penalty,
            },
            "period": {**period, "n_days": len(result.daily)},
            "metrics": metrics,
        }
        results[multiplier] = result
        detail[multiplier] = tranches
        entries[multiplier] = journal.record(cfg, entry)
    return Experiment(name=name, kind=kind, params=params, results=results, entries=entries, tranches=detail)
