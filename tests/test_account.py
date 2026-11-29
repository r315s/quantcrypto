"""Le moteur « compte unique » : cible nette des tranches, règles de l'exchange, zone de non-trading, contrôle quotidien.

Le premier test compare ce moteur à celui de la phase 3 dans le cas où ils doivent donner
exactement la même chose. Les suivants vérifient chaque règle sur un calcul fait à la main.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantcrypto.backtest import journal
from quantcrypto.backtest.account import AccountRules, simulate_account
from quantcrypto.backtest.engine import CostModel, simulate, simulate_tranches
from quantcrypto.backtest.experiments import run_account
from quantcrypto.data import trading_rules as tr
from quantcrypto.data.trading_rules import TradingRules

from conftest import FREE, PRICES, always, decile_portfolio, make_cfg, make_market, random_market

NO_IMPACT = CostModel(fee_rate=5e-4, half_spread=2e-4, impact_coefficient=0.0, capital_usd=1e5, delisting_penalty=0.05, fallback_adv_usd=5e6)


def no_rules(market) -> TradingRules:
    return TradingRules.uniform(market.symbols)


def theoretical(capital: float = 1000.0, holding_days: int = 1) -> AccountRules:
    return AccountRules(capital_usd=capital, holding_days=holding_days, executable=False)


# --------------------------------------------------------------------------------------
# Accord avec le moteur de la phase 3
# --------------------------------------------------------------------------------------


def test_account_engine_matches_the_weight_engine_when_nothing_constrains_it():
    market = random_market(n_days=200, n_assets=40, seed=3)
    rng = np.random.default_rng(11)
    noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
    targets = decile_portfolio(market, noise)
    reference = simulate(market, targets, NO_IMPACT, rebalance_every=1)
    account = simulate_account(market, targets, NO_IMPACT, theoretical(capital=1e5), no_rules(market))
    # Rebalancement quotidien, aucune contrainte, pas d'impact de marché : les deux moteurs doivent coïncider.
    pd.testing.assert_frame_equal(account.daily, reference.daily, check_exact=False, rtol=1e-9, atol=1e-12)
    pd.testing.assert_frame_equal(account.weights, reference.weights, check_exact=False, rtol=1e-9, atol=1e-12)
    # Et le solde en dollars suit le rendement après coûts.
    growth = (1 + account.daily["net"]).cumprod()
    assert account.equity.iloc[0] == 1e5
    assert account.equity.iloc[-1] == pytest.approx(1e5 * growth.iloc[-2])


def test_market_impact_follows_the_dollar_size_of_the_orders():
    market = random_market(n_days=60, n_assets=30, seed=4)
    rng = np.random.default_rng(5)
    noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
    targets = decile_portfolio(market, noise)
    impact = replace(NO_IMPACT, impact_coefficient=1.0)
    small = simulate_account(market, targets, impact, theoretical(capital=1e3), no_rules(market)).daily
    large = simulate_account(market, targets, impact, theoretical(capital=1e5), no_rules(market)).daily
    # Cent fois plus de capital : des ordres cent fois plus gros, donc un impact par dollar dix fois plus fort.
    spread_cost = -2e-4 * small["turnover"].iloc[0]
    assert (small["slippage"].iloc[0] - spread_cost) * 10 == pytest.approx(large["slippage"].iloc[0] - spread_cost, rel=1e-6)
    assert small["fees"].iloc[0] == pytest.approx(large["fees"].iloc[0])


# --------------------------------------------------------------------------------------
# Tranches additionnées en une cible nette
# --------------------------------------------------------------------------------------


def test_two_tranches_on_one_contract_by_hand():
    # Toujours 100 % sur A, positions tenues 2 jours : la moitié du capital le jour 0, tout le capital ensuite.
    market = make_market(PRICES)
    result = simulate_account(market, always(market, {"A": 1.0}), FREE, theoretical(1000.0, holding_days=2), no_rules(market))
    assert result.daily["net"].tolist() == pytest.approx([0.05, 0.10, 0.0])  # A : +10 %, +10 %, 0 %
    assert result.daily["long"].tolist() == pytest.approx([0.5, 1.0, 1.0])
    assert result.equity.tolist() == pytest.approx([1000.0, 1050.0, 1155.0])
    # Jour 0 : achat de 500. Jour 1 : la position vaut 550, la cible 1050 : achat de 500 de plus.
    assert (result.daily["turnover"] * result.equity).tolist() == pytest.approx([500.0, 500.0, 0.0])
    # Sur un seul contrat, tranches séparées et cible nette reviennent au même.
    separate, _ = simulate_tranches(market, always(market, {"A": 1.0}), FREE, rebalance_every=2)
    assert result.daily["net"].tolist() == pytest.approx(separate.daily["net"].tolist())


def test_opposite_tranches_cancel_out_instead_of_being_held_both_ways():
    market = make_market({"A": [100.0] * 5, "B": [10.0] * 5})
    targets = pd.DataFrame({"A": [1.0, -1.0, 1.0, -1.0, 1.0], "B": 0.0}, index=market.dates)
    net = simulate_account(market, targets, FREE, theoretical(1000.0, holding_days=2), no_rules(market))
    # Jour 0 : une seule tranche, acheteuse : +50 %. Ensuite une tranche acheteuse et une vendeuse : rien à détenir.
    assert net.weights["A"].tolist() == pytest.approx([0.5, 0.0, 0.0, 0.0], abs=1e-9)
    assert net.daily[["long", "short"]].iloc[1:].abs().to_numpy().max() < 1e-9
    assert net.daily["turnover"].tolist() == pytest.approx([0.5, 0.5, 0.0, 0.0])  # un achat, puis une vente, et plus rien
    # Tenues séparément, les deux tranches porteraient chacune sa position, l'une contre l'autre, pour rien.
    separate, _ = simulate_tranches(market, targets, FREE, rebalance_every=2)
    assert separate.daily["long"].iloc[1:].tolist() == pytest.approx([0.5] * 3)
    assert separate.daily["short"].iloc[1:].tolist() == pytest.approx([-0.5] * 3)


# --------------------------------------------------------------------------------------
# Règles de l'exchange et zone de non-trading
# --------------------------------------------------------------------------------------


def exchange(market, min_notional: float = 5.0, step: float = 0.0) -> TradingRules:
    return TradingRules.uniform(market.symbols, min_notional=min_notional, step_size=step)


def executable(capital: float = 1000.0, band: float = 0.0, holding_days: int = 1, control: bool = False) -> AccountRules:
    return AccountRules(
        capital_usd=capital, holding_days=holding_days, min_trade_weight=band, executable=True,
        max_weight=0.10 if control else None, control_weight=0.15 if control else None,
    )  # fmt: skip


def test_an_order_below_the_exchange_minimum_is_not_sent():
    market = make_market({"A": [100.0] * 4, "B": [10.0] * 4})
    # 0,4 % de 1 000 USD = 4 USD sur A : sous le minimum de 5 USD. 2 % = 20 USD sur B : possible.
    result = simulate_account(market, always(market, {"A": 0.004, "B": 0.02}), FREE, executable(), exchange(market))
    assert result.weights["A"].abs().sum() == 0 and result.weights["B"].iloc[0] == pytest.approx(0.02)
    assert result.trading["skipped"].tolist() == [1, 1, 1] and result.trading["orders"].tolist() == [1, 0, 0]
    # Le portefeuille théorique, lui, prend les deux positions.
    ideal = simulate_account(market, always(market, {"A": 0.004, "B": 0.02}), FREE, theoretical(), exchange(market))
    assert ideal.weights["A"].iloc[0] == pytest.approx(0.004)


def test_quantities_are_rounded_down_to_the_step_of_the_contract():
    market = make_market({"A": [30.0] * 4, "B": [7.0] * 4})
    rules = exchange(market, step=1.0)
    # 100 USD visés sur A à 30 USD pièce : 3 contrats, soit 90 USD. 20 USD sur B à 7 USD : 2 contrats, 14 USD.
    result = simulate_account(market, always(market, {"A": 0.10, "B": 0.02}), FREE, executable(), rules)
    assert (result.weights.iloc[0] * 1000).tolist() == pytest.approx([90.0, 14.0])
    # L'écart restant (10 USD sur A, 6 USD sur B) dépasse le minimum de 5 USD, mais ne fait pas un contrat entier :
    # les deux ordres sont refusés par le pas, jour après jour.
    assert result.trading["orders"].tolist() == [2, 0, 0]
    assert result.trading["blocked"].tolist() == [0, 2, 2] and result.trading["skipped"].tolist() == [0, 0, 0]
    assert result.trading["gap"].iloc[0] == pytest.approx(0.016)  # 16 USD d'écart à la cible, sur 1 000


def test_a_full_exit_is_always_possible_and_the_no_trade_zone_holds_small_gaps():
    market = make_market({"A": [30.0] * 6, "B": [10.0] * 6})
    targets = pd.DataFrame({"A": [0.09, 0.09, 0.0, 0.0, 0.0, 0.0], "B": [0.10, 0.12, 0.12, 0.20, 0.20, 0.20]}, index=market.dates)
    # Zone de non-trading de 5 % du capital (50 USD) ; pas d'un contrat.
    result = simulate_account(market, targets, FREE, executable(band=0.05), exchange(market, step=1.0))
    dollars = result.weights * 1000
    # A : 3 contrats (90 USD) achetés, puis vendus d'un coup quand la cible passe à zéro, malgré la zone de 50 USD.
    assert dollars["A"].tolist() == pytest.approx([90.0, 90.0, 0.0, 0.0, 0.0])
    # B : 100 USD ; la cible monte à 120 (écart de 20 : rien), puis à 200 (écart de 100 : on achète).
    assert dollars["B"].tolist() == pytest.approx([100.0, 100.0, 100.0, 200.0, 200.0])
    assert result.trading["skipped"].tolist() == [0, 1, 1, 0, 0]


def test_daily_control_overrides_the_no_trade_zone():
    # Vendu pour 14 % du capital (140 USD), A monte de 10 % : la position vaut 154 USD pour un solde de 986,
    # soit 15,6 %. La cible, elle, n'a bougé que de 16 USD : bien moins que la zone de non-trading (13 % du capital).
    market = make_market({"A": [100.0, 110.0, 110.0, 110.0, 110.0], "B": [10.0] * 5})
    targets = always(market, {"A": -0.14})
    stuck = simulate_account(market, targets, FREE, executable(band=0.13), exchange(market, 0.0))
    assert stuck.n_control_trades == 0 and stuck.trading["skipped"].tolist() == [0, 1, 1, 1]
    assert stuck.weights["A"].tolist() == pytest.approx([-0.14] + [-154.0 / 986.0] * 3)  # sans contrôle : la position reste trop grosse

    guarded = simulate_account(market, targets, FREE, executable(band=0.13, control=True), exchange(market, 0.0))
    # Avec le contrôle : au-delà de 15 %, elle est ramenée à 10 % du capital (98,60 USD), malgré la zone.
    assert guarded.n_control_trades == 1 and guarded.trading["control"].tolist() == [0, 1, 0, 0]
    assert guarded.weights["A"].tolist() == pytest.approx([-0.14, -0.10, -0.10, -0.10])
    assert guarded.daily["turnover"].iloc[1] == pytest.approx(55.4 / 986.0)
    assert guarded.daily["turnover"].iloc[2:].sum() == 0  # et la zone de non-trading empêche d'y revenir aussitôt

    # Le portefeuille théorique rejoint sa cible chaque jour ; si la cible dépasse le seuil, le contrôle la plafonne.
    capped = simulate_account(market, always(market, {"A": -0.30}), FREE, replace(theoretical(), max_weight=0.10, control_weight=0.15), no_rules(market))
    assert capped.weights["A"].tolist() == pytest.approx([-0.10] * 4)


def test_control_respects_the_step_of_the_contract():
    market = make_market({"A": [100.0, 110.0, 110.0, 110.0], "B": [10.0] * 4})
    rules = executable(band=0.13, control=True)
    # Pas de 0,1 contrat. Plafond : 98,60 USD, soit 0,896 contrat à 110 USD ; arrondi vers le bas : 0,8 contrat, 88 USD.
    result = simulate_account(market, always(market, {"A": -0.14}), FREE, rules, exchange(market, 0.0, step=0.1))
    assert result.weights["A"].iloc[1] * 986 == pytest.approx(-88.0)

    # Pas d'un contrat entier, et le contrat triple : un seul contrat (300 USD) pèse 37,5 % d'un solde de 800 USD.
    # On ne peut pas en vendre une fraction : le contrôle ferme toute la position.
    jump = make_market({"A": [100.0, 300.0, 300.0, 300.0], "B": [10.0] * 4})
    whole = simulate_account(jump, always(jump, {"A": -0.10}), FREE, executable(control=True), exchange(jump, 0.0, step=1.0))
    assert whole.weights["A"].tolist() == pytest.approx([-0.10, 0.0, 0.0])
    assert whole.trading["control"].tolist() == [0, 1, 0] and whole.daily["turnover"].iloc[1] == pytest.approx(300.0 / 800.0)
    assert whole.trading["blocked"].tolist() == [0, 1, 1]  # racheter 220 USD, puis revendre 80 USD : moins d'un contrat


def test_delisting_and_ruin_in_the_account_engine():
    market = make_market(
        prices={"A": [100, 100, np.nan, np.nan, np.nan], "B": [10, 10, 10, 10, 10]},
        close={"A": [100, 90, np.nan, np.nan, np.nan], "B": [10, 10, 10, 10, 10]},
    )
    costs = CostModel(0.0, 0.0, 0.0, 1.0, delisting_penalty=0.05, fallback_adv_usd=1.0)
    result = simulate_account(market, always(market, {"A": 0.5, "B": 0.5}), costs, theoretical(), no_rules(market))
    assert result.daily["gross"].tolist() == pytest.approx([0.0, -0.05, 0.0, 0.0])
    assert result.daily["delisting"].tolist() == pytest.approx([0.0, -0.025, 0.0, 0.0])
    assert result.n_delisting_exits == 1 and (result.weights["A"].iloc[2:] == 0).all()
    assert result.equity.tolist() == pytest.approx([1000.0, 1000.0, 925.0, 925.0])

    wipeout = make_market({"A": [100, 300, 300, 300, 300]})
    ruined = simulate_account(wipeout, always(wipeout, {"A": -1.0}), FREE, theoretical(), no_rules(wipeout))
    assert ruined.ruined_on == wipeout.dates[0] and ruined.daily["net"].iloc[0] == pytest.approx(-2.0)
    assert (ruined.daily.iloc[1:] == 0).all().all()

    with pytest.raises(ValueError, match="vide"):
        simulate_account(market, always(market, {"A": 0.0}), FREE, theoretical(), no_rules(market))
    with pytest.raises(ValueError, match="plafond"):
        AccountRules(capital_usd=1000.0, control_weight=0.15)


def test_a_small_account_trades_less_and_strays_from_its_target():
    market = random_market(n_days=150, n_assets=60, seed=6)
    rng = np.random.default_rng(7)
    noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
    targets = decile_portfolio(market, noise, max_weight=0.10)
    rules = exchange(market, min_notional=5.0, step=0.1)
    ideal = simulate_account(market, targets, NO_IMPACT, theoretical(1000.0, holding_days=7), rules)
    small = simulate_account(market, targets, NO_IMPACT, executable(1000.0, band=0.005, holding_days=7), rules)
    large = simulate_account(market, targets, NO_IMPACT, executable(1e6, band=0.005, holding_days=7), rules)
    assert ideal.trading["gap"].max() < 1e-9  # le théorique est toujours exactement sur sa cible
    assert small.trading["gap"].mean() > 5 * large.trading["gap"].mean() > 0  # plus le compte est petit, plus il s'en écarte
    assert small.daily["turnover"].mean() < ideal.daily["turnover"].mean()
    assert small.trading["skipped"].sum() > 0 and small.trading["blocked"].sum() > 0
    # Les positions tenues sont bien des multiples du pas : valeur / prix, en dixièmes de contrat.
    day = small.weights.index[50]
    quantity = small.weights.loc[day] * small.equity.loc[day] / market.price.loc[day]
    assert np.abs(quantity * 10 - np.round(quantity * 10)).max() < 1e-6
    # Un signal sans information : avant coûts, ni l'un ni l'autre ne gagne ; la décomposition reste exacte.
    for result in (ideal, small):
        parts = result.daily[["gross", "fees", "slippage", "funding", "delisting"]].sum(axis=1)
        assert parts.to_numpy() == pytest.approx(result.daily["net"].to_numpy(), abs=1e-12)


# --------------------------------------------------------------------------------------
# Journal
# --------------------------------------------------------------------------------------


def test_account_runs_are_journaled_with_their_rules(tmp_path):
    cfg = make_cfg(tmp_path)
    market = random_market(n_days=80, n_assets=30, seed=8)
    rng = np.random.default_rng(9)
    noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
    targets = decile_portfolio(market, noise, max_weight=cfg.backtest.max_weight)
    rules = exchange(market, min_notional=5.0, step=0.01)
    main = AccountRules.from_config(cfg.backtest)
    assert (main.capital_usd, main.holding_days, main.max_weight, main.control_weight, main.executable) == (1000, 7, 0.10, 0.15, True)

    first = run_account(cfg, market, "noise", "baseline", {"signal": "noise"}, targets, main, rules)
    run_account(cfg, market, "noise", "baseline", {"signal": "noise"}, targets, main, rules)  # relancé à l'identique
    run_account(cfg, market, "noise", "sensitivity", {"signal": "noise"}, targets, replace(main, executable=False), rules, multipliers=(1.0,))
    run_account(cfg, market, "noise", "reference_window", {"signal": "noise"}, targets, main, rules, start=market.dates[30], multipliers=(1.0,))
    run_account(cfg, market, "noise", "baseline", {"signal": "noise"}, targets, replace(main, capital_usd=1e5), rules, multipliers=(1.0,))

    lines = [json.loads(line) for line in journal.journal_path(cfg).read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 + 2 + 1 + 1 + 1
    entry = lines[0]
    assert entry["params"]["engine"] == "account" and entry["params"]["portfolio"] == "executable"
    assert entry["params"]["capital_usd"] == 1000 and entry["params"]["research"] == cfg.research_fingerprint
    assert entry["costs"]["capital_usd"] == 1000 and entry["costs"]["multiplier"] == 1.0
    for key in ("orders_per_day", "skipped_share", "blocked_share", "control_trades", "mean_gap", "final_equity_usd"):
        assert key in entry["metrics"]["trading"]
    assert entry["metrics"]["trading"]["final_equity_usd"] == pytest.approx(1000 * (1 + first.results[1.0].daily["net"]).prod())
    # Deux stratégies distinctes : le compte de 1 000 USD et celui de 100 000. La relance à l'identique, la
    # sensibilité « théorique » et la même stratégie rejouée sur une sous-période ne sont pas de nouveaux essais.
    assert journal.count_trials(cfg) == 2
    assert first.entries[1.0]["metrics"]["net"]["sharpe"] > first.entries[2.0]["metrics"]["net"]["sharpe"]


# --------------------------------------------------------------------------------------
# Règles de passage d'ordres
# --------------------------------------------------------------------------------------

EXCHANGE_INFO = {
    "symbols": [
        {
            "symbol": "AAAUSDT", "quoteAsset": "USDT",
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "1000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.1", "minQty": "0.1", "maxQty": "100"},
                {"filterType": "MIN_NOTIONAL", "notional": "20"},
            ],
        },
        {
            "symbol": "BBBUSDT", "quoteAsset": "USDT",
            "filters": [
                {"filterType": "LOT_SIZE", "stepSize": "1", "minQty": "1", "maxQty": "1000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": "1", "minQty": "1", "maxQty": "100"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"},
            ],
        },
        {"symbol": "AAAUSDC", "quoteAsset": "USDC", "filters": []},
    ]
}  # fmt: skip


def test_trading_rules_from_the_official_snapshot_and_from_volumes(tmp_path):
    official = tr.rules_from_exchange_info(EXCHANGE_INFO, "USDT")
    assert official["symbol"].tolist() == ["AAAUSDT", "BBBUSDT"]  # l'autre devise est écartée
    # Ordres au marché : on retient le plus grand des deux pas.
    assert official.set_index("symbol").loc["AAAUSDT"].tolist() == [20.0, 0.1, 0.1]

    rng = np.random.default_rng(0)
    tenths = np.round(rng.integers(1, 5000, 3000) / 10, 1)
    assert tr.infer_step(tenths) == pytest.approx(0.1)
    assert tr.infer_step(rng.integers(1, 5000, 3000).astype(float)) == 1.0
    assert tr.infer_step(np.round(rng.integers(1, 500000, 3000) / 1000, 3)) == pytest.approx(0.001)
    dirty = tenths.copy()
    dirty[:5] = 0.123456  # quelques valeurs aberrantes ne changent pas la conclusion
    assert tr.infer_step(dirty) == pytest.approx(0.1)
    assert np.isnan(tr.infer_step(np.array([0.0, np.nan])))

    hourly = pd.DataFrame({"symbol": ["AAAUSDT"] * 3000 + ["GONEUSDT"] * 3000, "volume": np.concatenate([tenths, tenths * 10])})
    inferred = tr.infer_steps(hourly)
    assert inferred.to_dict() == pytest.approx({"AAAUSDT": 0.1, "GONEUSDT": 1.0})
    assert tr.agreement(official, inferred) == {"n": 1, "same": 1.0, "finer": 0.0, "coarser": 0.0}

    frame = tr.build_trading_rules(official, inferred, ["GONEUSDT", "AAAUSDT", "LOSTUSDT"], 5.0, "2026-11-27")
    table = frame.set_index("symbol")
    assert table.loc["AAAUSDT", ["min_notional", "step_size", "source"]].tolist() == [20.0, 0.1, tr.OFFICIAL]
    assert table.loc["GONEUSDT", ["min_notional", "step_size", "source"]].tolist() == [5.0, 1.0, tr.INFERRED]  # contrat disparu
    assert table.loc["LOSTUSDT", ["min_notional", "step_size", "source"]].tolist() == [5.0, 0.0, tr.DEFAULT]  # aucune donnée

    cfg = make_cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match="trading-rules"):
        tr.load_trading_rules(cfg, pd.Index(["AAAUSDT"]))
    tr.write_rules(frame, tr.rules_path(cfg))
    rules = tr.load_trading_rules(cfg, pd.Index(["AAAUSDT", "NEWUSDT"]))
    assert rules.min_notional.tolist() == [20.0, 5.0] and rules.step_size.tolist() == [0.1, 0.0]
    assert rules.source.tolist() == [tr.OFFICIAL, tr.DEFAULT]
