"""L'étude de la phase 4, telle que fixée dans experiments/plan_phase4.md.

Ordre :
  A. effet des nouvelles règles d'exécution sur `funding` et `momentum_30` ;
  B. la baseline sans apprentissage et les quatre modèles, en walk-forward ;
  C. les références, rejouées sur les mêmes périodes et avec les mêmes règles ;
  D. les critères de décision, écrits avant les résultats.
Tout backtest passe par le journal. Rien ne lit le holdout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcrypto.backtest import journal
from quantcrypto.backtest.account import AccountRules
from quantcrypto.backtest.experiments import Experiment, run, run_account
from quantcrypto.backtest.market import Market, load_market
from quantcrypto.backtest.metrics import (
    DAYS_PER_YEAR, by_year, deflated_sharpe, performance, sharpe_difference_bootstrap, tail_risk,
)  # fmt: skip
from quantcrypto.backtest.portfolio import quantile_weights, single_asset, to_holding_days
from quantcrypto.backtest.study import baseline_definitions, member_matrix, score_matrix
from quantcrypto.config import Config
from quantcrypto.data.trading_rules import TradingRules, load_trading_rules
from quantcrypto.features.panel import NORMALIZED_SUFFIX, Panel, build_panel
from quantcrypto.models.analysis import MIN_YEAR_DAYS, concentration, importance_stability, out_of_sample_ic
from quantcrypto.models.estimators import LightGBM, Ridge
from quantcrypto.models.targets import known_at, rank_target
from quantcrypto.models.walkforward import WalkForward, gap_days, monthly_folds, walk_forward

RULE_CHECK_SIGNALS = ("funding", "momentum_30")  # les deux stratégies dont on vérifie la sensibilité aux règles
COMBO = "combo"
BTC = "btc_buy_and_hold"
REFERENCES = ("combo", "funding", BTC)  # ce qu'un modèle doit battre
PHASE3_BARS = {"funding": 0.94, BTC: 0.69}  # Sharpe de la phase 3, seuils fixés par l'utilisateur


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # « combo » (sans apprentissage), « ridge » ou « lgbm »
    feature_set: str | None
    train_start: pd.Timestamp | None
    description: str


@dataclass(frozen=True)
class RuleCheck:
    """Une stratégie de la phase 3 rejouée sous chaque jeu de règles (lignes A0 à A6 du plan)."""

    name: str
    published: dict[float, dict]  # A0 : ce que le journal contient déjà (phase 3), par niveau de coûts
    variants: dict[str, Experiment]  # A1 à A6


@dataclass(frozen=True)
class ModelRun:
    spec: ModelSpec
    period: str  # « P1 » ou « P2 »
    first_signal_day: pd.Timestamp
    score: pd.DataFrame  # jour x contrat : les prévisions hors échantillon
    walk: WalkForward | None
    ic: dict
    main: Experiment  # compte de 1 000 USD, portefeuille exécutable (coûts x 1 et x 2)
    theoretical: Experiment  # même compte, portefeuille théorique
    large: Experiment  # compte du test de sensibilité, portefeuille exécutable


@dataclass(frozen=True)
class Phase4:
    cfg: Config
    panel: Panel
    market: Market
    trading_rules: TradingRules
    rule_checks: list[RuleCheck]
    btc_full: Experiment
    models: list[ModelRun]
    references: dict[str, dict[str, Experiment]]  # période -> nom -> référence rejouée sur cette période
    period_starts: dict[str, pd.Timestamp]  # premier jour de détention de P1 et de P2
    decisions: pd.DataFrame
    comparisons: pd.DataFrame
    deflated: pd.DataFrame
    tails: pd.DataFrame
    trials: pd.DataFrame

    def suspicious(self) -> list[str]:
        """Noms des stratégies dont le Sharpe après coûts dépasse le seuil d'alerte."""
        threshold = self.cfg.backtest.suspicious_sharpe
        names = [m.spec.name for m in self.models if _sharpe(m.main) > threshold]
        names += [f"{check.name} ({label})" for check in self.rule_checks for label, e in check.variants.items() if _sharpe(e) > threshold]
        return names

    def retained(self) -> list[str]:
        return self.decisions.loc[self.decisions["retained"], "name"].tolist()


def _sharpe(experiment: Experiment, multiplier: float | None = None, which: str = "net") -> float:
    key = min(experiment.entries) if multiplier is None else multiplier
    return experiment.entries[key]["metrics"][which].get("sharpe", float("nan"))


def _net(experiment: Experiment, multiplier: float | None = None) -> pd.Series:
    return experiment.results[min(experiment.results) if multiplier is None else multiplier].daily["net"]


# --------------------------------------------------------------------------------------
# Portefeuilles
# --------------------------------------------------------------------------------------


def daily_targets(cfg: Config, panel: Panel, market: Market, score: pd.DataFrame, max_weight: float | None) -> pd.DataFrame:
    """Portefeuille quotidien visé (long/short, groupes extrêmes, inverse de la volatilité), par jour de détention."""
    weights = quantile_weights(score, panel.volatility, cfg.backtest.quantile, True, max_weight)
    return to_holding_days(weights, market.dates, market.symbols)


def combo_score(panel: Panel, market: Market) -> pd.DataFrame:
    """La baseline sans apprentissage : moyenne du rang de `mom_30` et du rang inversé de `funding_level`.

    On achète ce qui a monté sur 30 jours et dont le funding est bas ; on vend l'inverse.
    """
    return (score_matrix(panel, market, "mom_30", +1) + score_matrix(panel, market, "funding_level", -1)) / 2.0


def strategy_params(cfg: Config, signal: str, extra: dict | None = None) -> dict:
    return {
        "signal": signal, "side": "long_short", "quantile": cfg.backtest.quantile, "weighting": "inverse_volatility",
        "max_weight": cfg.backtest.max_weight, **(extra or {}),
    }  # fmt: skip


# --------------------------------------------------------------------------------------
# A. Effet des règles d'exécution
# --------------------------------------------------------------------------------------


def published_phase3(cfg: Config, name: str) -> dict[float, dict]:
    """Ligne A0 : le résultat de la phase 3 déjà au journal (long/short, tranches, sans plafond)."""
    found: dict[float, dict] = {}
    for entry in journal.entries(cfg):
        params = entry.get("params") or {}
        if entry.get("kind") != "baseline" or entry.get("name") != name or params.get("engine") is not None:
            continue
        if params.get("side") == "long_short" and params.get("tranches") == cfg.backtest.holding_days and "max_weight" not in params:
            found[entry["costs"]["multiplier"]] = entry  # le plus récent l'emporte
    return found


def run_rule_checks(cfg: Config, panel: Panel, market: Market, rules: TradingRules) -> list[RuleCheck]:
    bcfg = cfg.backtest
    large = bcfg.sensitivity_capital_usd
    control = (bcfg.control_weight, bcfg.max_weight)
    definitions = {b.name: b for b in baseline_definitions(cfg)}
    checks = []
    for name in RULE_CHECK_SIGNALS:
        baseline = definitions[name]
        score = score_matrix(panel, market, baseline.feature, baseline.sign)
        capped = daily_targets(cfg, panel, market, score, bcfg.max_weight)
        old = {"signal": baseline.feature, "sign": baseline.sign, "side": "long_short", "quantile": bcfg.quantile,
               "weighting": "inverse_volatility", "max_weight": bcfg.max_weight}  # fmt: skip
        new = strategy_params(cfg, baseline.feature, {"sign": baseline.sign})
        account = lambda capital, executable: AccountRules.from_config(bcfg, capital_usd=capital, executable=executable)  # noqa: E731
        variants = {
            "A1": run(cfg, market, name, "sensitivity", old, capped, bcfg.holding_days, capital_usd=large),
            "A2": run(cfg, market, name, "sensitivity", old, capped, bcfg.holding_days, capital_usd=large, control=control),
            "A3": run_account(cfg, market, name, "sensitivity", new, capped, account(large, False), rules),
            "A4": run_account(cfg, market, name, "sensitivity", new, capped, account(large, True), rules),
            "A5": run_account(cfg, market, name, "sensitivity", new, capped, account(bcfg.capital_usd, False), rules),
            "A6": run_account(cfg, market, name, "baseline", new, capped, account(bcfg.capital_usd, True), rules),
        }
        checks.append(RuleCheck(name=name, published=published_phase3(cfg, name), variants=variants))
    return checks


def btc_targets(cfg: Config, panel: Panel, market: Market) -> pd.DataFrame:
    member = member_matrix(panel, market)
    weights = single_asset(cfg.features.regime_symbol, member.astype(float))
    weights.loc[weights.index < panel.research_start] = 0.0
    return to_holding_days(weights, market.dates, market.symbols)


def btc_rules(cfg: Config) -> AccountRules:
    """Acheter BTC et ne plus y toucher : un seul contrat à 100 % du capital, donc ni plafond ni contrôle."""
    return AccountRules(capital_usd=cfg.backtest.capital_usd, holding_days=1, min_trade_weight=cfg.backtest.min_trade_weight)


# --------------------------------------------------------------------------------------
# B. Modèles
# --------------------------------------------------------------------------------------


def model_specs(cfg: Config, panel: Panel) -> list[ModelSpec]:
    """Les cinq lignes du tableau des modèles du plan."""
    start = panel.research_start
    oi_start = panel.feature_sets["with_oi"].start
    return [
        ModelSpec(COMBO, "combo", None, None, "sans apprentissage : rang de mom_30 moins rang de funding_level"),
        ModelSpec("ridge_base", "ridge", "base", start, "régression ridge, 11 features"),
        ModelSpec("lgbm_base", "lgbm", "base", start, "LightGBM, 11 features"),
        ModelSpec("lgbm_base_2022", "lgbm", "base", oi_start, "LightGBM, 11 features, entraîné depuis 2022"),
        ModelSpec("lgbm_oi_2022", "lgbm", "with_oi", oi_start, "LightGBM, 12 features (avec open interest), entraîné depuis 2022"),
    ]


def model_params(cfg: Config, spec: ModelSpec) -> dict:
    """Tout ce qui définit un modèle, pour le journal."""
    mcfg = cfg.model
    params = strategy_params(cfg, f"model:{spec.name}", {"model": spec.family})
    if spec.family == "combo":
        return {**params, "signal": "combo(mom_30, -funding_level)"}
    params.update(
        feature_set=spec.feature_set, train_start=spec.train_start.date().isoformat(), target_horizon=mcfg.target_horizon,
        embargo_days=mcfg.embargo_days, min_train_days=mcfg.min_train_days, validation_days=mcfg.validation_days,
        retrain="monthly", seed=cfg.project.seed,
    )  # fmt: skip
    if spec.family == "ridge":
        params["grid"] = {"penalty": list(mcfg.ridge_lambdas)}
    else:
        params["grid"] = {"n_estimators": list(mcfg.lgbm_n_estimators), "min_data_in_leaf": list(mcfg.lgbm_min_data_in_leaf)}
        params["fixed"] = {
            "max_depth": mcfg.lgbm_max_depth, "num_leaves": mcfg.lgbm_num_leaves, "learning_rate": mcfg.lgbm_learning_rate,
            "feature_fraction": mcfg.lgbm_feature_fraction, "bagging_fraction": mcfg.lgbm_bagging_fraction,
            "lambda_l2": mcfg.lgbm_lambda_l2,
        }  # fmt: skip
    return params


def to_long(wide: pd.DataFrame, index: pd.MultiIndex) -> pd.Series:
    """Valeurs d'un tableau jour x contrat pour chaque ligne (jour, contrat) d'un index ; vide si le jour ou le contrat manque."""
    rows = wide.index.get_indexer(index.get_level_values("date"))
    columns = wide.columns.get_indexer(index.get_level_values("symbol"))
    found = (rows >= 0) & (columns >= 0)
    values = np.full(len(index), np.nan)
    values[found] = wide.to_numpy(dtype=float)[rows[found], columns[found]]
    return pd.Series(values, index=index)


def fit_model(cfg: Config, panel: Panel, market: Market, spec: ModelSpec, target: pd.Series) -> tuple[pd.DataFrame, WalkForward]:
    """Walk-forward d'un modèle : renvoie ses prévisions hors échantillon (jour x contrat) et le détail des réentraînements."""
    mcfg = cfg.model
    features = panel.dataset(spec.feature_set, start=spec.train_start)
    last_day = features.index.get_level_values("date").max()
    folds = monthly_folds(spec.train_start, last_day, mcfg.target_horizon, mcfg.embargo_days, mcfg.min_train_days)
    estimator = Ridge(mcfg) if spec.family == "ridge" else LightGBM(mcfg, cfg.project.seed)
    walk = walk_forward(
        features,
        target.reindex(features.index),
        known_at(market.dates, mcfg.target_horizon, market.delay_hours),
        folds,
        estimator,
        mcfg.validation_days,
        gap_days(mcfg.target_horizon, mcfg.embargo_days),
        mcfg.embargo_days,
    )
    score = walk.predictions.unstack("symbol").reindex(index=market.dates, columns=market.symbols)
    return score, walk


def run_models(
    cfg: Config, panel: Panel, market: Market, rules: TradingRules
) -> tuple[list[ModelRun], dict[str, dict[str, Experiment]], dict[str, pd.Timestamp]]:
    bcfg, mcfg = cfg.backtest, cfg.model
    member = member_matrix(panel, market)
    target_wide, future_return = rank_target(market, member, mcfg.target_horizon, bcfg.delisting_penalty)
    target = to_long(target_wide, panel.data.index).rename("target")

    main_rules = AccountRules.from_config(bcfg)
    ideal_rules = AccountRules.from_config(bcfg, executable=False)
    large_rules = AccountRules.from_config(bcfg, capital_usd=bcfg.sensitivity_capital_usd)

    runs: list[ModelRun] = []
    first_signal: dict[str, pd.Timestamp] = {}
    combo = combo_score(panel, market)
    for spec in model_specs(cfg, panel):
        if spec.family == "combo":
            continue
        score, walk = fit_model(cfg, panel, market, spec, target)
        day = pd.Timestamp(walk.folds["test_start"].min())
        period = "P1" if not first_signal else ("P1" if day == first_signal.get("P1") else "P2")
        first_signal.setdefault(period, day)
        runs.append(_backtest_model(cfg, panel, market, rules, spec, period, day, score, walk, future_return, member, main_rules, ideal_rules, large_rules))

    # La baseline sans apprentissage, sur la première période de test.
    p1 = first_signal["P1"]
    spec = model_specs(cfg, panel)[0]
    combo_p1 = combo.copy()
    combo_p1.loc[combo_p1.index < p1] = np.nan  # même période de test que les modèles
    runs.insert(
        0,
        _backtest_model(
            cfg, panel, market, rules, spec, "P1", p1, combo_p1, None, future_return, member, main_rules, ideal_rules, large_rules,
        ),
    )  # fmt: skip

    # Les références, rejouées sur chaque période avec les règles principales, en partant du même capital.
    starts = {period: day + pd.Timedelta(days=1) for period, day in first_signal.items()}  # premier jour de détention
    definitions = {b.name: b for b in baseline_definitions(cfg)}
    references: dict[str, dict[str, Experiment]] = {}
    for period, start in starts.items():
        references[period] = {}
        for name in RULE_CHECK_SIGNALS:
            baseline = definitions[name]
            targets = daily_targets(cfg, panel, market, score_matrix(panel, market, baseline.feature, baseline.sign), bcfg.max_weight)
            params = strategy_params(cfg, baseline.feature, {"sign": baseline.sign})
            references[period][name] = run_account(cfg, market, name, "reference_window", params, targets, main_rules, rules, start=start)
        if period == "P1":
            references[period][COMBO] = runs[0].main
        else:
            targets = daily_targets(cfg, panel, market, combo, bcfg.max_weight)
            references[period][COMBO] = run_account(
                cfg, market, COMBO, "reference_window", model_params(cfg, spec), targets, main_rules, rules, start=start
            )
        references[period][BTC] = run_account(
            cfg, market, BTC, "reference_window", {"signal": None, "side": "long_only", "asset": cfg.features.regime_symbol},
            btc_targets(cfg, panel, market), btc_rules(cfg), rules, start=start,
        )  # fmt: skip
    return runs, references, starts


def _backtest_model(
    cfg, panel, market, rules, spec, period, first_signal_day, score, walk, future_return, member, main_rules, ideal_rules, large_rules
) -> ModelRun:
    targets = daily_targets(cfg, panel, market, score, cfg.backtest.max_weight)
    params = model_params(cfg, spec)
    kind = "baseline" if spec.family == "combo" else "model"
    start = first_signal_day + pd.Timedelta(days=1)
    return ModelRun(
        spec=spec,
        period=period,
        first_signal_day=first_signal_day,
        score=score,
        walk=walk,
        ic=out_of_sample_ic(score, future_return, member, cfg.model.target_horizon),
        main=run_account(cfg, market, spec.name, kind, params, targets, main_rules, rules, start=start),
        theoretical=run_account(cfg, market, spec.name, "sensitivity", params, targets, ideal_rules, rules, start=start, multipliers=(1.0,)),
        large=run_account(cfg, market, spec.name, "sensitivity", params, targets, large_rules, rules, start=start, multipliers=(1.0,)),
    )


# --------------------------------------------------------------------------------------
# D. Critères de décision
# --------------------------------------------------------------------------------------


def yearly_sharpes(net: pd.Series) -> pd.Series:
    """Sharpe après coûts de chaque année civile assez longue pour compter."""
    table = by_year(pd.DataFrame({"gross": net, "net": net, "turnover": 0.0}))
    table = table[table["n_days"] >= MIN_YEAR_DAYS]
    return table.set_index("year")["net_sharpe"]


def compare_to_references(cfg: Config, models: list[ModelRun], references: dict[str, dict[str, Experiment]]) -> pd.DataFrame:
    """Chaque modèle contre chaque référence, sur la même période : écart de Sharpe et probabilité de faire mieux."""
    mcfg = cfg.model
    rows = []
    for model in models:
        for name in REFERENCES:
            if name == model.spec.name:
                continue
            reference = references[model.period][name]
            test = sharpe_difference_bootstrap(
                _net(model.main, 1.0), _net(reference, 1.0), mcfg.bootstrap_block_days, mcfg.bootstrap_draws, cfg.project.seed
            )
            rows.append(
                {
                    "name": model.spec.name, "period": model.period, "reference": name,
                    "sharpe": _sharpe(model.main, 1.0), "reference_sharpe": _sharpe(reference, 1.0),
                    "sharpe_x2": _sharpe(model.main, 2.0), "reference_sharpe_x2": _sharpe(reference, 2.0),
                    "probability": test["probability"], "low": test["low"], "high": test["high"],
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def trial_table(cfg: Config, kinds: tuple[str, ...] = journal.TRIAL_KINDS) -> pd.DataFrame:
    """Une ligne par stratégie distincte du journal, avec son Sharpe après coûts en unités journalières."""
    rows = []
    for identity, entry in journal.trials(cfg, kinds).items():
        net = entry.get("metrics", {}).get("net", {})
        mean, std = net.get("daily_mean"), net.get("daily_std")
        if mean is None or not std:
            continue
        rows.append(
            {"identity": identity, "kind": entry["kind"], "name": entry["name"], "daily_sharpe": mean / std,
             "sharpe": net.get("sharpe"), "n_days": net.get("n_days")}
        )  # fmt: skip
    return pd.DataFrame(rows)


def deflated_table(cfg: Config, models: list[ModelRun]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deflated Sharpe Ratio de chaque modèle, avec les variantes annoncées dans le plan."""
    trials = trial_table(cfg)
    everything = trial_table(cfg, ("baseline", "model", "sensitivity", "reference_window", "diagnostic", "benchmark"))
    rows = []
    for model in models:
        net = model.main.entries[1.0]["metrics"]["net"]
        sharpe, n_days = net["daily_mean"] / net["daily_std"], int(net["n_days"])
        main = deflated_sharpe(sharpe, n_days, net["skew"], net["kurtosis"], len(trials), float(trials["daily_sharpe"].var()))
        noise = deflated_sharpe(sharpe, n_days, net["skew"], net["kurtosis"], len(trials), 1.0 / n_days)
        wide = deflated_sharpe(sharpe, n_days, net["skew"], net["kurtosis"], len(everything), float(everything["daily_sharpe"].var()))
        annual = np.sqrt(DAYS_PER_YEAR)
        rows.append(
            {
                "name": model.spec.name, "sharpe": net["sharpe"], "n_days": n_days, "skew": net["skew"], "kurtosis": net["kurtosis"],
                "n_trials": len(trials), "threshold": main["threshold"] * annual, "deflated_sharpe": main["deflated_sharpe"],
                "probabilistic_sharpe": main["probabilistic_sharpe"],
                "threshold_noise": noise["threshold"] * annual, "deflated_sharpe_noise": noise["deflated_sharpe"],
                "n_trials_all": len(everything), "threshold_all": wide["threshold"] * annual, "deflated_sharpe_all": wide["deflated_sharpe"],
            }
        )  # fmt: skip
    return pd.DataFrame(rows), trials


def decide(cfg: Config, models: list[ModelRun], comparisons: pd.DataFrame, deflated: pd.DataFrame, tails: pd.DataFrame) -> pd.DataFrame:
    """Applique les six critères de la section F du plan. Un modèle n'est retenu que s'il les remplit tous."""
    mcfg, threshold = cfg.model, cfg.backtest.suspicious_sharpe
    rows = []
    for model in models:
        name = model.spec.name
        if name == COMBO:
            continue  # la baseline n'est pas candidate : c'est elle qu'il faut battre
        versus = comparisons[comparisons["name"] == name]
        sharpe = _sharpe(model.main, 1.0)
        yearly = yearly_sharpes(_net(model.main, 1.0))
        needed = len(yearly) - 1 if len(yearly) > 1 else len(yearly)
        tail = tails[(tails["name"] == name) & (tails["period"] == model.period)].iloc[0]
        dsr = float(deflated.loc[deflated["name"] == name, "deflated_sharpe"].iloc[0])
        criteria = {
            "beats_references": bool((versus["sharpe"] - versus["reference_sharpe"] >= mcfg.win_margin).all()),
            "beats_phase3_bars": bool(sharpe > max(PHASE3_BARS.values())),
            "beats_at_double_costs": bool((versus["sharpe_x2"] > versus["reference_sharpe_x2"]).all()),
            "bootstrap": bool((versus["probability"] >= mcfg.win_probability).all()),
            "robust": bool((yearly > 0).sum() >= needed and tail["sharpe_without_best"] > 0),
            "deflated": bool(dsr >= mcfg.min_deflated_sharpe),
        }
        suspicious = bool(sharpe > threshold)
        rows.append(
            {
                "name": name, "period": model.period, "sharpe": sharpe, **criteria,
                "positive_years": int((yearly > 0).sum()), "n_years": int(len(yearly)), "suspicious": suspicious,
                "retained": bool(all(criteria.values()) and not suspicious),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def tail_table(
    market: Market, models: list[ModelRun], rule_checks: list[RuleCheck], references: dict[str, dict[str, Experiment]]
) -> pd.DataFrame:
    """Risque de queue du funding (toute la période, puis chaque période de test), de la baseline et de chaque modèle."""
    subjects = [(check.name, "toute la période", check.variants["A6"]) for check in rule_checks if check.name == "funding"]
    subjects += [("funding", period, group["funding"]) for period, group in references.items()]
    subjects += [(model.spec.name, model.period, model.main) for model in models]
    rows = []
    for name, period, experiment in subjects:
        result = experiment.results[1.0]
        rows.append({"name": name, "period": period, **tail_risk(result.daily["net"]), **concentration(result, market)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# L'étude entière
# --------------------------------------------------------------------------------------


def run_phase4(cfg: Config) -> Phase4:
    """Lance tout le plan sur la période de recherche (le holdout n'est pas lu)."""
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    rules = load_trading_rules(cfg, market.symbols)

    rule_checks = run_rule_checks(cfg, panel, market, rules)
    btc_full = run_account(
        cfg, market, BTC, "benchmark", {"signal": None, "side": "long_only", "asset": cfg.features.regime_symbol},
        btc_targets(cfg, panel, market), btc_rules(cfg), rules,
    )  # fmt: skip
    models, references, starts = run_models(cfg, panel, market, rules)

    comparisons = compare_to_references(cfg, models, references)
    deflated, trials = deflated_table(cfg, models)
    tails = tail_table(market, models, rule_checks, references)
    decisions = decide(cfg, models, comparisons, deflated, tails)
    return Phase4(
        cfg=cfg, panel=panel, market=market, trading_rules=rules, rule_checks=rule_checks, btc_full=btc_full, models=models,
        references=references, period_starts=starts, decisions=decisions, comparisons=comparisons, deflated=deflated,
        tails=tails, trials=trials,
    )  # fmt: skip


def feature_columns(panel: Panel, name: str) -> list[str]:
    """Noms des features d'un jeu, sans le suffixe de normalisation (pour l'affichage)."""
    return [column.removesuffix(NORMALIZED_SUFFIX) for column in panel.feature_sets[name].columns]


__all__ = [
    "BTC", "COMBO", "PHASE3_BARS", "REFERENCES", "ModelRun", "ModelSpec", "Phase4", "RuleCheck", "combo_score", "daily_targets",
    "decide", "feature_columns", "fit_model", "model_params", "model_specs", "performance", "run_models", "run_phase4",
    "run_rule_checks", "tail_table", "trial_table", "yearly_sharpes",
]  # fmt: skip
