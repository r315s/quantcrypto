"""Phase 5 sur un faux marché qui déborde sur le holdout : robustesse, lecture unique, garde-fous."""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

from quantcrypto.backtest import journal
from quantcrypto.backtest.account import AccountRules
from quantcrypto.backtest.experiments import run_account
from quantcrypto.backtest.market import load_market
from quantcrypto.config import PROJECT_ROOT
from quantcrypto.data import trading_rules as tr
from quantcrypto.data.store import Store
from quantcrypto.features.panel import build_panel
from quantcrypto.models import holdout as ho
from quantcrypto.models import robustness as rb
from quantcrypto.models.study import daily_targets
from quantcrypto.reports.phase5_report import render

from conftest import make_cfg, synthetic_market, synthetic_open_by_hour


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("phase5")
    cfg = make_cfg(
        tmp_path, universe__top_n=20, universe__min_size=5, universe__allowed_contract_types=[],
        universe__allowed_underlying_types=[], validation__research_start="2024-04-01",
        features__open_interest_start="2024-06-01", model__min_train_days=120, model__validation_days=30,
        model__lgbm_n_estimators=[10, 30], model__lgbm_min_data_in_leaf=[50, 200], model__bootstrap_draws=200,
    )  # fmt: skip
    market = synthetic_market(n_days=900, start="2024-01-01")  # jusqu'en juin 2026 : bien au-delà du 2025-11-01
    store = Store(cfg)
    store.write("klines_1d", market["klines"])
    store.write("funding", market["funding"])
    store.write("open_interest_1d", market["open_interest"])
    store.write("open_by_hour", synthetic_open_by_hour(market["klines"]))
    symbols = sorted(market["klines"]["symbol"].unique())
    rules = pd.DataFrame({"symbol": symbols, "min_notional": 5.0, "step_size": 0.001, "min_qty": 0.001, "source": tr.OFFICIAL, "snapshot": "test"})
    tr.write_rules(rules, tr.rules_path(cfg))
    (cfg.root / "experiments").mkdir(exist_ok=True)
    shutil.copy(PROJECT_ROOT / ho.CRITERIA, cfg.root / ho.CRITERIA)

    # La stratégie funding de la phase 4 (ligne A6), consignée comme dans la vraie vie.
    panel = build_panel(cfg)
    research = load_market(cfg, panel)
    targets = daily_targets(cfg, panel, research, rb.funding_score(panel, research), cfg.backtest.max_weight)
    run_account(cfg, research, "funding", "baseline", rb.funding_params(cfg), targets, AccountRules.from_config(cfg.backtest),
                tr.load_trading_rules(cfg, research.symbols))  # fmt: skip
    robustness = rb.run_robustness(cfg)
    return cfg, robustness


def test_robustness_tables(setup):
    cfg, result = setup
    summary = result.summary
    assert len(summary) == 3 * 3 + 3 + 2
    assert set(summary["variant"]) >= {"1 000 USD", "10 000 USD", "100 000 USD", "plafond 5%", "plafond 15%", "sans MYXUSDT", "sans les 10 meilleurs contrats"}
    # Les variantes ne comptent pas comme des essais : seule la stratégie de référence en est un.
    assert journal.count_trials(cfg) == 1
    for cap, experiment in result.caps.items():
        assert experiment.results[1.0].weights.abs().to_numpy().max() <= rb.CONTROL_RATIO * cap + 1e-9
    excluded = result.exclusions["sans les 10 meilleurs contrats"].results[1.0].weights
    assert len(result.top_contracts) == 10 and (excluded[result.top_contracts].abs().to_numpy() == 0).all()
    # La décomposition retrouve le résultat après coûts.
    whole = result.decomposition.iloc[0]
    parts = ["price_long", "price_short", "funding_long", "funding_short", "fees", "slippage", "delisting"]
    assert whole[parts].sum() == pytest.approx(whole["net"], abs=1e-9)
    assert set(result.regimes["regime"]) <= {"haussier", "latéral", "baissier"}
    assert result.regimes["n_days"].sum() == len(result.capitals[1000.0].results[1.0].daily)


def test_holdout_is_read_once_and_only_after_the_criteria_are_registered(setup, tmp_path):
    cfg, result = setup
    with pytest.raises(RuntimeError, match="non inscrits"):
        ho.run_holdout(cfg)
    journal.register_plan(cfg, cfg.root / ho.CRITERIA)
    criteria = cfg.root / ho.CRITERIA
    original = criteria.read_bytes()
    criteria.write_bytes(original + "\nmodifié après coup\n".encode("utf-8"))
    with pytest.raises(RuntimeError, match="a changé"):
        ho.run_holdout(cfg)
    criteria.write_bytes(original)

    read = ho.run_holdout(cfg)
    assert read.start == pd.Timestamp("2025-11-01")
    for experiment in read.experiments.values():
        daily = experiment.results[1.0].daily
        assert daily.index.min() >= pd.Timestamp("2025-11-01") and experiment.entries[1.0]["kind"] == "holdout"
        assert experiment.entries[1.0]["params"]["capital_usd"] == 1000 or experiment.name == "btc_buy_and_hold"
    assert set(read.results["name"]) == {"funding", ho.ML_MODEL, "btc_buy_and_hold", ho.EQUAL}
    # Ajouter le holdout ne change rien au passé : la stratégie rejouée sur la recherche donne le même Sharpe.
    assert read.consistency["identical"]
    assert read.verdict["funding"] in {"succès", "échec", "non concluant"}
    assert journal.count_trials(cfg) == 1  # la lecture n'ajoute aucun essai

    with pytest.raises(RuntimeError, match="déjà été lu"):
        ho.run_holdout(cfg)

    rb.save_tables(result, tmp_path)
    ho.save_tables(read, tmp_path)
    saved = ho.load_saved(tmp_path)  # le rapport se refait à partir des fichiers, sans relire le holdout
    assert saved["verdict"] == read.verdict and saved["consistency"]["identical"]
    page = render(cfg, rb.load_tables(tmp_path), saved)
    assert "Conclusions" in page and "paper trading" in page
    assert "Lecture unique du holdout" in page and "Paper trading" in page and "Limite du holdout" in page
    assert ho.paper_trading(rb.load_tables(tmp_path), read.verdict)["conditions"]
