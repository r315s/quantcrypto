"""L'étude de la phase 3 : contrôles du moteur, IC des features, stratégies de référence.

Ordre voulu :
  1. on vérifie le moteur sur les vraies données (signal aléatoire, signal qui triche) ;
  2. on mesure l'IC de chaque feature ;
  3. on lance les stratégies de référence, sans apprentissage automatique.
Chaque backtest passe par `experiments.run`, donc par le journal. Le rebalancement hebdomadaire
y est fait par tranches décalées : le détail par tranche montre ce que le résultat devrait au
seul choix du jour de la semaine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcrypto.backtest import journal
from quantcrypto.backtest.experiments import Experiment, run
from quantcrypto.backtest.ic import IcScan, scan
from quantcrypto.backtest.market import Market, load_market
from quantcrypto.backtest.portfolio import equal_weights, quantile_weights, single_asset, to_holding_days
from quantcrypto.config import Config
from quantcrypto.features.panel import NORMALIZED_SUFFIX, Panel, build_panel


@dataclass(frozen=True)
class Baseline:
    name: str
    feature: str  # feature dont on tire le score
    sign: int  # +1 : on achète les valeurs hautes ; -1 : on achète les valeurs basses
    idea: str


def baseline_definitions(cfg: Config) -> list[Baseline]:
    """Stratégies de référence : une feature, un sens, rien d'autre."""
    fcfg = cfg.features
    momentum = [
        Baseline(f"momentum_{w}", f"mom_{w}", +1, f"acheter ce qui a monté sur {w} jours, vendre ce qui a baissé")
        for w in fcfg.momentum_windows
    ]
    reversal = [
        Baseline(f"reversal_{w}", f"ret_{w}", -1, f"acheter ce qui a baissé sur {w} jour{'s' if w > 1 else ''}, vendre ce qui a monté")
        for w in fcfg.reversal_windows
    ]
    funding = [Baseline("funding", "funding_level", -1, "acheter les funding bas, vendre les funding élevés")]
    return momentum + reversal + funding


def member_matrix(panel: Panel, market: Market) -> pd.DataFrame:
    """Appartenance à l'univers, par jour de signal, sur la période de recherche."""
    member = panel.universe.member.reindex(index=market.dates, columns=market.symbols, fill_value=False).copy()
    member.loc[member.index < panel.research_start] = False
    return member


def score_matrix(panel: Panel, market: Market, feature: str, sign: int) -> pd.DataFrame:
    """Score par jour de signal : la feature classée dans la journée, dans le sens voulu. Vide hors de l'univers."""
    column = feature + NORMALIZED_SUFFIX
    data = panel.data.loc[panel.data.index.get_level_values("date") >= panel.research_start, column]
    return sign * data.unstack("symbol").reindex(index=market.dates, columns=market.symbols)


def portfolio_weights(cfg: Config, panel: Panel, market: Market, score: pd.DataFrame, long_short: bool) -> pd.DataFrame:
    """Poids par jour de détention pour un score donné (groupes extrêmes, inverse de la volatilité)."""
    weights = quantile_weights(score, panel.volatility, cfg.backtest.quantile, long_short)
    return to_holding_days(weights, market.dates, market.symbols)


SIDES = {"long_short": True, "long_only": False}


def run_baselines(cfg: Config, panel: Panel, market: Market) -> list[Experiment]:
    """Chaque stratégie de référence, en long/short et en long only, à chaque fréquence de rebalancement."""
    experiments = []
    for baseline in baseline_definitions(cfg):
        score = score_matrix(panel, market, baseline.feature, baseline.sign)
        for side, long_short in SIDES.items():
            weights = portfolio_weights(cfg, panel, market, score, long_short)
            for every in cfg.backtest.rebalance_days:
                params = {
                    "signal": baseline.feature, "sign": baseline.sign, "side": side, "quantile": cfg.backtest.quantile,
                    "weighting": "inverse_volatility", "idea": baseline.idea,
                }  # fmt: skip
                experiments.append(run(cfg, market, baseline.name, "baseline", params, weights, every))
    return experiments


def run_benchmarks(cfg: Config, panel: Panel, market: Market) -> list[Experiment]:
    """Références : acheter BTC et ne plus y toucher ; détenir tout l'univers à parts égales."""
    member = member_matrix(panel, market)
    symbol = cfg.features.regime_symbol
    btc = single_asset(symbol, member.astype(float))
    btc.loc[btc.index < panel.research_start] = 0.0
    experiments = [
        run(
            cfg, market, "btc_buy_and_hold", "benchmark",
            {"signal": None, "side": "long_only", "asset": symbol},
            to_holding_days(btc, market.dates, market.symbols), 1,
        )  # fmt: skip
    ]
    equal = to_holding_days(equal_weights(member), market.dates, market.symbols)
    for every in cfg.backtest.rebalance_days:
        params = {"signal": None, "side": "long_only", "weighting": "equal"}
        experiments.append(run(cfg, market, "universe_equal_weight", "benchmark", params, equal, every))
    return experiments


def run_engine_checks(cfg: Config, panel: Panel, market: Market, n_random: int = 10) -> dict[str, list[Experiment]]:
    """Deux contrôles du moteur sur les vraies données.

    * Signal aléatoire : sans information, le rendement avant coûts doit être proche de zéro,
      et le rendement après coûts négatif d'à peu près les coûts.
    * Signal qui triche : en lui donnant le rendement du lendemain, le moteur doit afficher
      un résultat énorme. S'il ne le faisait pas, c'est qu'un décalage de dates lui ferait
      rater un vrai signal.
    """
    member = member_matrix(panel, market)
    rng = np.random.default_rng(cfg.project.seed)
    random_runs = []
    for index in range(n_random):
        noise = pd.DataFrame(rng.random(member.shape), index=member.index, columns=member.columns).where(member)
        weights = portfolio_weights(cfg, panel, market, noise, long_short=True)
        params = {"signal": "random", "seed_index": index, "side": "long_short", "quantile": cfg.backtest.quantile}
        random_runs.append(run(cfg, market, f"random_signal_{index}", "engine_check", params, weights, 1))

    # Le rendement du jour de détention J + 1, rangé à la date du signal J : une information du futur.
    cheat = market.holding_return.shift(-1).where(member)
    weights = portfolio_weights(cfg, panel, market, cheat, long_short=True)
    params = {"signal": "next_day_return (triche volontaire)", "side": "long_short", "quantile": cfg.backtest.quantile}
    cheating = [run(cfg, market, "cheating_signal", "engine_check", params, weights, 1)]
    return {"random": random_runs, "cheating": cheating}


@dataclass(frozen=True)
class Study:
    cfg: Config
    panel: Panel
    market: Market
    ic: IcScan
    checks: dict[str, list[Experiment]]
    baselines: list[Experiment]
    benchmarks: list[Experiment]

    def suspicious(self) -> list[Experiment]:
        """Backtests dont le Sharpe après coûts dépasse le seuil d'alerte : à traiter comme des bugs probables.

        Les contrôles du moteur n'en font pas partie : le signal qui triche est fait pour dépasser le seuil.
        """
        threshold = self.cfg.backtest.suspicious_sharpe
        flagged = []
        for experiment in self.baselines + self.benchmarks:
            sharpe = experiment.entries[min(experiment.entries)]["metrics"]["net"].get("sharpe", float("nan"))
            if sharpe > threshold:
                flagged.append(experiment)
        return flagged


def run_study(cfg: Config) -> Study:
    """Lance toute l'étude sur la période de recherche (le holdout n'est pas lu)."""
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    checks = run_engine_checks(cfg, panel, market)
    ic = scan(panel, market, cfg.backtest.label_horizons, cfg.backtest.delisting_penalty)
    journal.record(
        cfg,
        {
            "kind": "ic_scan",
            "name": "information_coefficient",
            "strategy_key": journal.strategy_key("ic_scan", "information_coefficient", {"horizons": list(cfg.backtest.label_horizons)}, cfg, {}),
            "params": {"features": list(panel.raw_features), "horizons": list(cfg.backtest.label_horizons)},
            "n_tests": int(len(ic.summary)),
            "metrics": {"summary": ic.summary.round(6).to_dict("records")},
        },
    )
    baselines = run_baselines(cfg, panel, market)
    benchmarks = run_benchmarks(cfg, panel, market)
    return Study(cfg=cfg, panel=panel, market=market, ic=ic, checks=checks, baselines=baselines, benchmarks=benchmarks)
