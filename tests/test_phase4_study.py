"""L'étude de la phase 4 de bout en bout, sur un faux marché sans aucune structure.

Ce marché est une marche au hasard : aucun modèle ne doit y être retenu, et tout doit être
consigné au journal comme le plan l'annonce.
"""

from __future__ import annotations

import pandas as pd
import pytest

from quantcrypto.backtest import journal
from quantcrypto.data import trading_rules as tr
from quantcrypto.data.store import Store
from quantcrypto.models.study import BTC, COMBO, run_phase4

from conftest import make_cfg, synthetic_market, synthetic_open_by_hour


@pytest.fixture(scope="module")
def phase4(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("phase4")
    cfg = make_cfg(
        tmp_path, universe__top_n=20, universe__min_size=5, universe__allowed_contract_types=[],
        universe__allowed_underlying_types=[], validation__research_start="2024-04-01",
        features__open_interest_start="2024-06-01", model__min_train_days=120, model__validation_days=30,
        model__lgbm_n_estimators=[10, 30], model__lgbm_min_data_in_leaf=[50, 200], model__bootstrap_draws=200,
    )  # fmt: skip
    market = synthetic_market(n_days=700, start="2024-01-01")
    store = Store(cfg)
    store.write("klines_1d", market["klines"])
    store.write("funding", market["funding"])
    store.write("open_interest_1d", market["open_interest"])
    store.write("open_by_hour", synthetic_open_by_hour(market["klines"]))
    symbols = sorted(market["klines"]["symbol"].unique())
    rules = pd.DataFrame({"symbol": symbols, "min_notional": 5.0, "step_size": 0.001, "min_qty": 0.001, "source": tr.OFFICIAL, "snapshot": "test"})
    tr.write_rules(rules, tr.rules_path(cfg))
    return run_phase4(cfg)


def test_phase4_runs_the_plan_and_journals_everything(phase4):
    cfg = phase4.cfg
    names = [m.spec.name for m in phase4.models]
    assert names == [COMBO, "ridge_base", "lgbm_base", "lgbm_base_2022", "lgbm_oi_2022"]
    assert [m.period for m in phase4.models] == ["P1", "P1", "P1", "P2", "P2"]
    # Les modèles entraînés depuis la date de l'open interest commencent plus tard ; la baseline suit P1.
    assert phase4.models[3].first_signal_day == phase4.models[4].first_signal_day > phase4.models[1].first_signal_day
    assert phase4.models[0].first_signal_day == phase4.models[1].first_signal_day
    # Essais comptés : 2 stratégies avec les nouvelles règles + la baseline + 4 modèles (le journal était vide).
    assert journal.count_trials(cfg) == 7
    for model in phase4.models:
        assert set(model.main.entries) == {1.0, 2.0} and model.main.entries[1.0]["params"]["capital_usd"] == 1000
        assert model.large.entries[1.0]["params"]["capital_usd"] == cfg.backtest.sensitivity_capital_usd
        assert model.theoretical.entries[1.0]["params"]["portfolio"] == "theoretical"
        assert model.main.results[1.0].daily.index.max() <= pd.Timestamp("2025-10-30")  # rien dans le holdout
        if model.walk is not None:
            assert ((model.walk.folds["test_start"] - model.walk.folds["train_end"]).dt.days == 16).all()
    for check in phase4.rule_checks:
        assert set(check.variants) == {"A1", "A2", "A3", "A4", "A5", "A6"}
        assert check.variants["A2"].results[1.0].weights.abs().to_numpy().max() <= cfg.backtest.control_weight + 1e-9
    assert set(phase4.references) == {"P1", "P2"} and set(phase4.references["P2"]) == {"funding", "momentum_30", COMBO, BTC}


def test_phase4_retains_nothing_on_a_random_market(phase4):
    decisions = phase4.decisions
    assert decisions["name"].tolist() == ["ridge_base", "lgbm_base", "lgbm_base_2022", "lgbm_oi_2022"]
    assert not decisions["retained"].any()
    assert {"beats_references", "beats_phase3_bars", "beats_at_double_costs", "bootstrap", "robust", "deflated"} <= set(decisions.columns)
    assert len(phase4.deflated) == 5 and (phase4.deflated["n_trials"] == 7).all()
    assert phase4.deflated["deflated_sharpe"].between(0, 1).all()
    assert {"worst_day", "worst_week", "worst_month", "skew", "sharpe_without_best", "sharpe_without_worst", "top_share"} <= set(phase4.tails.columns)
