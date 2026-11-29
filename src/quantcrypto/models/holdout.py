"""Phase 5B : la lecture UNIQUE du holdout (2025-11-01 → 2026-10-31).

Garde-fous :
  * les critères de succès et d'échec (experiments/holdout_criteria.md) doivent être inscrits au
    journal, et le fichier ne doit pas avoir changé depuis ;
  * la lecture refuse de tourner si le journal contient déjà une lecture du holdout ;
  * les stratégies sont exactement celles de la phase 4 : aucun paramètre n'est passé ici.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantcrypto.backtest import journal
from quantcrypto.backtest.account import AccountRules, simulate_account
from quantcrypto.backtest.engine import CostModel
from quantcrypto.backtest.experiments import Experiment, run_account
from quantcrypto.backtest.market import Market, load_market
from quantcrypto.backtest.portfolio import equal_weights, to_holding_days
from quantcrypto.backtest.study import member_matrix
from quantcrypto.config import Config
from quantcrypto.data.trading_rules import DEFAULT, load_trading_rules
from quantcrypto.features.panel import build_panel
from quantcrypto.models.analysis import out_of_sample_ic
from quantcrypto.models.robustness import funding_params, funding_score
from quantcrypto.models.study import BTC, btc_rules, btc_targets, daily_targets, fit_model, model_params, model_specs, to_long
from quantcrypto.models.targets import rank_target

CRITERIA = "experiments/holdout_criteria.md"
ML_MODEL = "lgbm_base_2022"
EQUAL = "universe_equal_weight"
READ_KIND = "holdout_read"
FAILURE_DRAWDOWN = -0.40


@dataclass(frozen=True)
class HoldoutRead:
    start: pd.Timestamp
    end: pd.Timestamp
    experiments: dict[str, Experiment]
    results: pd.DataFrame  # une ligne par (stratégie, niveau de coûts)
    monthly: pd.DataFrame  # rendement de chaque mois, après coûts x1
    ml_ic: dict
    consistency: dict
    coverage: dict
    verdict: dict


def criteria_digest(cfg: Config) -> str:
    return hashlib.sha256((cfg.root / CRITERIA).read_bytes()).hexdigest()


def check_preconditions(cfg: Config) -> None:
    """Refuse la lecture si elle a déjà eu lieu, ou si les critères ne sont pas inscrits tels quels."""
    entries = journal.entries(cfg)
    if any(entry.get("kind") == READ_KIND for entry in entries):
        raise RuntimeError("le holdout a déjà été lu : la lecture est unique, et aucune modification n'est permise ensuite")
    registered = [e for e in entries if e.get("kind") == "plan" and e.get("path") == CRITERIA]
    if not registered:
        raise RuntimeError(f"critères non inscrits au journal : lancer d'abord « quantcrypto plan {CRITERIA} »")
    if registered[-1]["sha256"] != criteria_digest(cfg):
        raise RuntimeError(f"{CRITERIA} a changé depuis son inscription au journal")


def result_rows(name: str, experiment: Experiment) -> list[dict]:
    rows = []
    for multiplier, entry in experiment.entries.items():
        m = entry["metrics"]
        rows.append(
            {
                "name": name, "multiplier": multiplier, "gross_sharpe": m["gross"]["sharpe"], "net_sharpe": m["net"]["sharpe"],
                "total_return": m["net"]["total_return"], "max_drawdown": m["net"]["max_drawdown"],
                "volatility": m["net"]["annual_volatility"], "beta": m["beta"]["beta"], "turnover": m["daily_turnover"],
                "gross": m["contributions"]["gross"], "funding": m["contributions"]["funding"],
                "costs": m["contributions"]["fees"] + m["contributions"]["slippage"] + m["contributions"]["delisting"],
                "final_equity_usd": m["trading"]["final_equity_usd"], "n_days": int(m["net"]["n_days"]),
            }
        )  # fmt: skip
    return rows


def evaluate(results: pd.DataFrame, ml_ic: dict) -> dict:
    """Applique les critères écrits dans experiments/holdout_criteria.md, à la lettre."""
    row = lambda name, multiplier: results[(results["name"] == name) & (results["multiplier"] == multiplier)].iloc[0]  # noqa: E731
    f1, f2 = row("funding", 1.0), row("funding", 2.0)
    failure = bool(f1["net_sharpe"] <= 0 or f1["max_drawdown"] < FAILURE_DRAWDOWN)
    success = bool(f1["net_sharpe"] > 0.5 and f2["net_sharpe"] > 0 and f1["total_return"] > 0 and f1["max_drawdown"] > FAILURE_DRAWDOWN)
    ml = row(ML_MODEL, 1.0)
    return {
        "funding": "échec" if failure else ("succès" if success else "non concluant"),
        "funding_failure": failure,
        "ml": "échec" if ml["net_sharpe"] <= 0 else "pas d'échec",
        "ml_ic": ml_ic["mean_ic"],
    }


def paper_trading(robustness: dict[str, pd.DataFrame], verdict: dict) -> dict:
    """La règle du paper trading, fixée d'avance dans experiments/holdout_criteria.md."""
    summary, years = robustness["summary"], robustness["years"]
    capital = summary[(summary["theme"] == "capital et coûts") & (summary["multiplier"] == 2.0)]
    top = summary[summary["variant"].str.startswith("sans les")]
    conditions = {
        "coûts × 2 positifs pour les trois capitaux": bool(len(capital) == 3 and (capital["net_sharpe"] > 0).all()),
        "positif sans les 10 meilleurs contrats": bool(len(top) == 1 and top["net_sharpe"].iloc[0] > 0),
        "positif au moins 4 années sur 5": bool((years["net_sharpe"] > 0).sum() >= 4),
        "pas d'échec sur le holdout": not verdict["funding_failure"],
    }
    return {"conditions": conditions, "recommended": all(conditions.values())}


def research_consistency(cfg: Config, market: Market, targets: pd.DataFrame, rules) -> dict:
    """Le funding rejoué sur la recherche avec les données du holdout chargées : on doit retrouver la phase 4 au chiffre près.

    Si ce n'était pas le cas, ajouter le holdout aurait changé le passé (features, univers) : une fuite.
    """
    end = pd.Timestamp(cfg.validation.holdout_start) - pd.Timedelta(days=2)
    costs = CostModel.from_config(cfg.backtest, cfg.universe.min_adv_usd, 1.0)
    replay = simulate_account(market, targets, costs, AccountRules.from_config(cfg.backtest), rules, end=end)
    from quantcrypto.backtest.metrics import performance

    sharpe = performance(replay.daily["net"])["sharpe"]
    published = [
        e for e in journal.entries(cfg)
        if e.get("kind") == "baseline" and e.get("name") == "funding" and (e.get("params") or {}).get("engine") == "account"
        and (e.get("params") or {}).get("capital_usd") == cfg.backtest.capital_usd and e["costs"]["multiplier"] == 1.0
    ]  # fmt: skip
    reference = published[-1]["metrics"]["net"]["sharpe"] if published else float("nan")
    return {"replayed_sharpe": float(sharpe), "phase4_sharpe": float(reference), "identical": bool(np.isclose(sharpe, reference, atol=1e-9))}


def run_holdout(cfg: Config) -> HoldoutRead:
    check_preconditions(cfg)
    bcfg, mcfg = cfg.backtest, cfg.model
    panel = build_panel(cfg, include_holdout=True)
    market = load_market(cfg, panel, include_holdout=True)
    rules = load_trading_rules(cfg, market.symbols)
    start = pd.Timestamp(cfg.validation.holdout_start)
    main = AccountRules.from_config(bcfg)
    member = member_matrix(panel, market)

    funding_targets = daily_targets(cfg, panel, market, funding_score(panel, market), bcfg.max_weight)
    consistency = research_consistency(cfg, market, funding_targets, rules)

    experiments = {"funding": run_account(cfg, market, "funding", "holdout", funding_params(cfg), funding_targets, main, rules, start=start)}

    spec = next(s for s in model_specs(cfg, panel) if s.name == ML_MODEL)
    target_wide, future = rank_target(market, member, mcfg.target_horizon, bcfg.delisting_penalty)
    score, _ = fit_model(cfg, panel, market, spec, to_long(target_wide, panel.data.index))
    experiments[ML_MODEL] = run_account(
        cfg, market, ML_MODEL, "holdout", model_params(cfg, spec), daily_targets(cfg, panel, market, score, bcfg.max_weight), main, rules, start=start
    )
    holdout_score = score.copy()
    holdout_score.loc[holdout_score.index < start - pd.Timedelta(days=1)] = np.nan
    ml_ic = out_of_sample_ic(holdout_score, future, member, mcfg.target_horizon)

    experiments[BTC] = run_account(
        cfg, market, BTC, "holdout", {"signal": None, "side": "long_only", "asset": cfg.features.regime_symbol},
        btc_targets(cfg, panel, market), btc_rules(cfg), rules, start=start,
    )  # fmt: skip
    experiments[EQUAL] = run_account(
        cfg, market, EQUAL, "holdout", {"signal": None, "side": "long_only", "weighting": "equal"},
        to_holding_days(equal_weights(member), market.dates, market.symbols), main, rules, start=start,
    )  # fmt: skip

    results = pd.DataFrame([row for name, e in experiments.items() for row in result_rows(name, e)])
    monthly = pd.DataFrame(
        {name: (1 + e.results[1.0].daily["net"]).groupby(e.results[1.0].daily.index.to_period("M")).prod() - 1 for name, e in experiments.items()}
    )
    traded = experiments["funding"].results[1.0].weights.abs().sum() > 0
    sources = rules.source.reindex(traded[traded].index)
    coverage = {"traded": int(traded.sum()), "default_rules": int((sources == DEFAULT).sum())}
    verdict = evaluate(results, ml_ic)
    end = experiments["funding"].results[1.0].daily.index.max()
    journal.record(
        cfg,
        {
            "kind": READ_KIND, "name": "holdout", "strategy_key": criteria_digest(cfg)[:16], "criteria_sha256": criteria_digest(cfg),
            "period": {"start": start.date().isoformat(), "end": end.date().isoformat()},
            "results": results.round(6).to_dict("records"), "verdict": verdict, "consistency": consistency,
        },
    )  # fmt: skip
    return HoldoutRead(start, end, experiments, results, monthly, ml_ic, consistency, coverage, verdict)


def save_tables(read: HoldoutRead, directory: Path) -> None:
    """Tout ce que le rapport final utilise : il se régénère à partir de ces fichiers, sans relire le holdout."""
    import json

    directory.mkdir(parents=True, exist_ok=True)
    read.results.to_csv(directory / "holdout_results.csv", index=False, encoding="utf-8-sig")
    read.monthly.to_csv(directory / "holdout_monthly.csv", encoding="utf-8-sig")
    pd.DataFrame({name: (1 + e.results[1.0].daily["net"]).cumprod() for name, e in read.experiments.items()}).to_csv(
        directory / "holdout_equity.csv", encoding="utf-8-sig"
    )
    summary = {
        "start": read.start.date().isoformat(), "end": read.end.date().isoformat(),
        "ml_ic": {"mean_ic": read.ml_ic["mean_ic"], "t_stat": read.ml_ic["t_stat"], "n_days": read.ml_ic["n_days"]},
        "consistency": read.consistency, "coverage": read.coverage, "verdict": read.verdict,
    }  # fmt: skip
    (directory / "holdout_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def load_saved(directory: Path) -> dict | None:
    """Les résultats enregistrés par la lecture unique (aucune donnée du holdout n'est relue)."""
    import json

    names = ("holdout_results.csv", "holdout_monthly.csv", "holdout_equity.csv", "holdout_summary.json")
    if not all((directory / name).exists() for name in names):
        return None
    return {
        "results": pd.read_csv(directory / "holdout_results.csv", encoding="utf-8-sig"),
        "monthly": pd.read_csv(directory / "holdout_monthly.csv", encoding="utf-8-sig", index_col=0),
        "equity": pd.read_csv(directory / "holdout_equity.csv", encoding="utf-8-sig", index_col=0, parse_dates=True),
        **json.loads((directory / "holdout_summary.json").read_text(encoding="utf-8")),
    }
