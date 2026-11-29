"""Phase 5A : robustesse de la stratégie funding, figée telle qu'en phase 4 (voir experiments/plan_phase5.md).

On ne cherche plus à l'améliorer : on regarde si elle tient quand on change ce qui ne devrait
pas compter (capital, coûts, plafond, quelques contrats, l'année, l'état du marché), et d'où
vient son gain.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from quantcrypto.backtest.account import AccountRules
from quantcrypto.backtest.engine import BacktestResult
from quantcrypto.backtest.experiments import Experiment, run_account
from quantcrypto.backtest.market import Market, load_market
from quantcrypto.backtest.metrics import DAYS_PER_YEAR, by_year, performance
from quantcrypto.backtest.study import score_matrix
from quantcrypto.config import Config
from quantcrypto.data.trading_rules import TradingRules, load_trading_rules
from quantcrypto.features.panel import Panel, build_panel
from quantcrypto.models.analysis import MIN_YEAR_DAYS, contract_attribution
from quantcrypto.models.study import daily_targets, strategy_params

CAPITALS = (1_000.0, 10_000.0, 100_000.0)
MULTIPLIERS = (1.0, 2.0, 3.0)
CAPS = (0.05, 0.10, 0.15)
CONTROL_RATIO = 1.5  # seuil du contrôle quotidien = 1,5 x le plafond (15 % pour un plafond de 10 %)
REGIME_THRESHOLD = 0.10  # un mois est haussier si BTC y gagne plus de 10 %, baissier s'il y perd plus de 10 %
EXCLUDED_ALONE = "MYXUSDT"
N_TOP = 10


@dataclass(frozen=True)
class Robustness:
    capitals: dict[float, Experiment]  # coûts x1, x2, x3 pour chaque capital
    caps: dict[float, Experiment]
    exclusions: dict[str, Experiment]
    top_contracts: list[str]
    summary: pd.DataFrame  # une ligne par variante
    years: pd.DataFrame
    regimes: pd.DataFrame
    decomposition: pd.DataFrame  # une ligne pour toute la période, puis une par année


def funding_score(panel: Panel, market: Market, exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """Le score de la stratégie : funding bas = bien noté. Les contrats exclus ne reçoivent aucun score."""
    score = score_matrix(panel, market, "funding_level", -1)
    dropped = [symbol for symbol in exclude if symbol in score.columns]
    if dropped:
        score = score.copy()
        score.loc[:, dropped] = np.nan
    return score


def funding_params(cfg: Config, **extra) -> dict:
    return strategy_params(cfg, "funding_level", {"sign": -1, **extra})


def decompose(result: BacktestResult, market: Market) -> pd.DataFrame:
    """Gain de chaque jour, séparé en prix et funding, côté achats et côté ventes (fractions du capital)."""
    weights = result.weights
    returns = market.holding_return.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    funding = market.funding.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    long, short = weights.clip(lower=0.0), weights.clip(upper=0.0)
    daily = result.daily
    return pd.DataFrame(
        {
            "price_long": (long * returns).sum(axis=1),
            "price_short": (short * returns).sum(axis=1),
            "funding_long": -(long * funding).sum(axis=1),
            "funding_short": -(short * funding).sum(axis=1),
            "fees": daily["fees"],
            "slippage": daily["slippage"],
            "delisting": daily["delisting"],
            "net": daily["net"],
        }
    )


def decomposition_table(parts: pd.DataFrame) -> pd.DataFrame:
    """Moyenne annuelle de chaque poste (points de capital par an), sur toute la période puis année par année."""
    rows = [{"period": "toute la période", "n_days": len(parts), **(parts.mean() * DAYS_PER_YEAR).to_dict()}]
    for year, part in parts.groupby(parts.index.year):
        if len(part) >= MIN_YEAR_DAYS:
            rows.append({"period": str(year), "n_days": len(part), **(part.mean() * DAYS_PER_YEAR).to_dict()})
    return pd.DataFrame(rows)


def monthly_regimes(btc_returns: pd.Series, threshold: float = REGIME_THRESHOLD) -> pd.Series:
    """Régime de chaque jour d'après le rendement de BTC sur son mois civil : haussier, baissier ou latéral."""
    monthly = (1.0 + btc_returns.fillna(0.0)).groupby(btc_returns.index.to_period("M")).prod() - 1.0
    label = pd.Series(np.where(monthly > threshold, "haussier", np.where(monthly < -threshold, "baissier", "latéral")), index=monthly.index)
    return pd.Series(label.reindex(btc_returns.index.to_period("M")).to_numpy(), index=btc_returns.index, name="regime")


def regime_table(net: pd.Series, btc: pd.Series, regimes: pd.Series) -> pd.DataFrame:
    rows = []
    for regime in ("haussier", "latéral", "baissier"):
        days = regimes[regimes == regime].index.intersection(net.index)
        if len(days) < 2:
            continue
        stats, btc_stats = performance(net.loc[days]), performance(btc.reindex(days).fillna(0.0))
        rows.append(
            {
                "regime": regime, "n_days": len(days), "n_months": int(regimes.loc[days].index.to_period("M").nunique()),
                "annual_mean": net.loc[days].mean() * DAYS_PER_YEAR, "sharpe": stats["sharpe"],
                "hit_rate": stats["hit_rate"], "btc_annual_mean": btc.reindex(days).mean() * DAYS_PER_YEAR,
                "btc_sharpe": btc_stats["sharpe"],
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def summary_row(label: str, theme: str, experiment: Experiment, multiplier: float = 1.0) -> dict:
    m = experiment.entries[multiplier]["metrics"]
    return {
        "theme": theme, "variant": label, "multiplier": multiplier,
        "gross_sharpe": m["gross"]["sharpe"], "net_sharpe": m["net"]["sharpe"], "annual_return": m["net"]["annual_return"],
        "max_drawdown": m["net"]["max_drawdown"], "turnover": m["daily_turnover"], "beta": m["beta"]["beta"],
        "funding": m["contributions"]["funding"], "fees_and_slippage": m["contributions"]["fees"] + m["contributions"]["slippage"],
        "skipped_share": m["trading"]["skipped_share"], "blocked_share": m["trading"]["blocked_share"],
    }  # fmt: skip


def run_robustness_on(cfg: Config, panel: Panel, market: Market, rules: TradingRules) -> Robustness:
    bcfg = cfg.backtest
    score = funding_score(panel, market)
    targets = daily_targets(cfg, panel, market, score, bcfg.max_weight)

    capitals = {
        capital: run_account(
            cfg, market, "funding", "robustness", funding_params(cfg), targets,
            AccountRules.from_config(bcfg, capital_usd=capital), rules, multipliers=MULTIPLIERS,
        )
        for capital in CAPITALS
    }  # fmt: skip
    base = capitals[bcfg.capital_usd]

    caps = {}
    for cap in CAPS:
        if np.isclose(cap, bcfg.max_weight):
            caps[cap] = base
            continue
        account = replace(AccountRules.from_config(bcfg), max_weight=cap, control_weight=CONTROL_RATIO * cap)
        caps[cap] = run_account(
            cfg, market, "funding", "robustness", funding_params(cfg, max_weight=cap),
            daily_targets(cfg, panel, market, score, cap), account, rules, multipliers=(1.0,),
        )  # fmt: skip

    top = list(contract_attribution(base.results[1.0], market).head(N_TOP).index)
    exclusions = {}
    for label, excluded in ((f"sans {EXCLUDED_ALONE}", (EXCLUDED_ALONE,)), (f"sans les {N_TOP} meilleurs contrats", tuple(top))):
        exclusions[label] = run_account(
            cfg, market, "funding", "robustness", funding_params(cfg, excluded=sorted(excluded)),
            daily_targets(cfg, panel, market, funding_score(panel, market, excluded), bcfg.max_weight),
            AccountRules.from_config(bcfg), rules, multipliers=(1.0,),
        )  # fmt: skip

    rows = []
    for capital, experiment in capitals.items():
        for multiplier in MULTIPLIERS:
            rows.append(summary_row(f"{capital:,.0f} USD".replace(",", " "), "capital et coûts", experiment, multiplier))
    for cap, experiment in caps.items():
        rows.append(summary_row(f"plafond {cap:.0%}", "plafond", experiment))
    for label, experiment in exclusions.items():
        rows.append(summary_row(label, "contrats exclus", experiment))

    result = base.results[1.0]
    years = by_year(result.daily)
    years = years[years["n_days"] >= MIN_YEAR_DAYS].reset_index(drop=True)
    btc = market.holding_return[cfg.features.regime_symbol].reindex(result.daily.index)
    regimes = regime_table(result.daily["net"], btc, monthly_regimes(btc))
    return Robustness(
        capitals=capitals, caps=caps, exclusions=exclusions, top_contracts=top, summary=pd.DataFrame(rows),
        years=years, regimes=regimes, decomposition=decomposition_table(decompose(result, market)),
    )  # fmt: skip


def run_robustness(cfg: Config) -> Robustness:
    """Phase 5A sur la période de recherche (le holdout n'est pas lu)."""
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    return run_robustness_on(cfg, panel, market, load_trading_rules(cfg, market.symbols))


def save_tables(robustness: Robustness, directory) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    robustness.summary.to_csv(directory / "robustness_summary.csv", index=False, encoding="utf-8-sig")
    robustness.years.to_csv(directory / "robustness_years.csv", index=False, encoding="utf-8-sig")
    robustness.regimes.to_csv(directory / "robustness_regimes.csv", index=False, encoding="utf-8-sig")
    robustness.decomposition.to_csv(directory / "robustness_decomposition.csv", index=False, encoding="utf-8-sig")
    pd.Series(robustness.top_contracts, name="symbol").to_csv(directory / "robustness_top_contracts.csv", index=False, encoding="utf-8-sig")


def load_tables(directory) -> dict[str, pd.DataFrame] | None:
    names = ("summary", "years", "regimes", "decomposition", "top_contracts")
    paths = {name: directory / f"robustness_{name}.csv" for name in names}
    if not all(path.exists() for path in paths.values()):
        return None
    return {name: pd.read_csv(path, encoding="utf-8-sig") for name, path in paths.items()}
