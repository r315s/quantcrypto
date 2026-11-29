"""Le moteur de backtest est testé AVANT toute stratégie : s'il se trompe, tout ce qui suit est faux.

Trois épreuves demandées :
  1. un signal aléatoire ne gagne rien avant coûts, et perd les coûts après ;
  2. un signal qui triche (il connaît le rendement du lendemain) gagne énormément ;
  3. un portefeuille équipondéré redonne un calcul fait à la main.
Le reste vérifie chaque rouage : horaires, funding, radiation, dérive des poids, coûts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantcrypto.backtest.engine import CostModel, simulate, simulate_tranches
from quantcrypto.backtest.labels import forward_returns, last_label_day, relative
from quantcrypto.backtest.market import Market
from quantcrypto.backtest.metrics import beta_to, by_year, contributions, newey_west_tstat, performance
from quantcrypto.backtest.portfolio import equal_weights, quantile_weights, single_asset, to_holding_days, tranche_average

from conftest import COSTS, FREE, PRICES, always, decile_portfolio, make_market, random_market

# --------------------------------------------------------------------------------------
# 1. Portefeuille équipondéré contre un calcul à la main
# --------------------------------------------------------------------------------------
# PRICES (dans conftest) : A 100, 110, 121, 121 ; B 50, 50, 45, 54 ; C 10, 9, 9, 9,9.
# Rendements de détention :  jour 0 : A +10 %, B 0 %, C -10 %
#                            jour 1 : A +10 %, B -10 %, C 0 %
#                            jour 2 : A 0 %, B +20 %, C +10 %      (le jour 3 n'a pas de lendemain)


def test_equal_weight_portfolio_matches_a_hand_calculation():
    market = make_market(PRICES)
    result = simulate(market, always(market, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}), FREE)
    # Rebalancé chaque jour à un tiers chacun : le rendement est la moyenne simple des trois.
    assert result.daily["gross"].tolist() == pytest.approx([0.0, 0.0, 0.10])
    assert result.daily["net"].tolist() == pytest.approx([0.0, 0.0, 0.10])
    assert list(result.daily.index) == list(market.dates[:3])  # trois jours de détention pour quatre prix


def test_without_rebalancing_the_weights_drift_with_prices():
    market = make_market(PRICES)
    result = simulate(market, always(market, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}), FREE, rebalance_every=7)
    # Jour 0 : (0,10 + 0 - 0,10) / 3 = 0. Les positions valent alors A 0,3667 ; B 0,3333 ; C 0,3000.
    # Jour 1 : 0,3667 x 0,10 - 0,3333 x 0,10 = 0,003333. Positions : A 0,4033 ; B 0,3000 ; C 0,3000 ; total 1,003333.
    # Jour 2 : (0,3000 x 0,20 + 0,3000 x 0,10) / 1,003333 = 0,089701.
    assert result.daily["gross"].tolist() == pytest.approx([0.0, 1 / 300, 0.09 / (1 + 1 / 300)])
    assert result.daily["turnover"].tolist() == pytest.approx([1.0, 0.0, 0.0])  # une seule série d'achats
    assert result.weights.iloc[2].tolist() == pytest.approx([0.121 / 0.301, 0.09 / 0.301, 0.09 / 0.301])


def test_fees_are_the_fee_rate_times_the_amount_traded():
    market = make_market(PRICES)
    costs = CostModel(fee_rate=0.001, half_spread=0.0, impact_coefficient=0.0, capital_usd=1.0, delisting_penalty=0.0, fallback_adv_usd=1.0)
    result = simulate(market, always(market, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}), costs)
    # Jour 0 : on achète pour 100 % du capital : frais = 0,1 %.
    assert result.daily["turnover"].iloc[0] == pytest.approx(1.0)
    assert result.daily["fees"].iloc[0] == pytest.approx(-0.001)
    # Jour 1 : après le jour 0 (net = -0,001), les poids valent 0,36667 / 0,999 ; 0,33333 / 0,999 ; 0,3 / 0,999.
    drifted = np.array([1.1 / 3, 1 / 3, 0.9 / 3]) / 0.999
    expected_turnover = np.abs(1 / 3 - drifted).sum()
    assert result.daily["turnover"].iloc[1] == pytest.approx(expected_turnover)
    assert result.daily["fees"].iloc[1] == pytest.approx(-0.001 * expected_turnover)
    assert (result.daily["net"] == result.daily[["gross", "fees", "slippage", "funding", "delisting"]].sum(axis=1)).all()


# --------------------------------------------------------------------------------------
# 2. Signal aléatoire : rien avant coûts, les coûts après
# --------------------------------------------------------------------------------------


def test_a_random_signal_earns_nothing_before_costs_and_loses_the_costs_after():
    market = random_market()
    rng = np.random.default_rng(1)
    means, t_stats = [], []
    for _ in range(8):
        noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
        daily = simulate(market, decile_portfolio(market, noise), COSTS).daily
        gross = daily["gross"]
        means.append(gross.mean())
        t_stats.append(gross.mean() / (gross.std() / np.sqrt(len(gross))))
        # Après coûts : exactement le brut moins les coûts, et la perte vient bien des frais et du slippage.
        cost_per_day = -(daily["fees"] + daily["slippage"]).mean()
        assert daily["net"].mean() == pytest.approx(gross.mean() - cost_per_day)
        assert daily["fees"].mean() == pytest.approx(-COSTS.fee_rate * daily["turnover"].mean())
        assert cost_per_day > 5e-4  # près de deux fois le capital traité chaque jour : cela coûte cher
        assert daily["net"].mean() < 0
    # Avant coûts : aucun des huit tirages ne s'écarte significativement de zéro, et leur moyenne non plus.
    assert max(abs(t) for t in t_stats) < 3.0
    assert abs(np.mean(means)) < 2e-4


# --------------------------------------------------------------------------------------
# 3. Signal qui triche : le moteur sait exploiter un vrai signal, et seulement au bon jour
# --------------------------------------------------------------------------------------


def test_a_cheating_signal_earns_a_fortune():
    market = random_market()
    cheat = market.holding_return.shift(-1)  # à la date du signal J : le rendement du jour de détention J + 1
    daily = simulate(market, decile_portfolio(market, cheat), FREE).daily
    assert performance(daily["gross"])["sharpe"] > 20
    assert (daily["gross"].iloc[1:-1] > 0).mean() > 0.99  # il gagne presque tous les jours


@pytest.mark.parametrize("shift", [0, -2, -3])
def test_the_same_information_one_day_off_is_worthless(shift):
    """Le signal du jour J ne sert que le jour de détention J + 1 : un jour trop tôt ou trop tard, plus rien."""
    market = random_market()
    daily = simulate(market, decile_portfolio(market, market.holding_return.shift(shift)), FREE).daily
    assert abs(performance(daily["gross"])["sharpe"]) < 3.0


def test_weights_decided_on_day_j_are_held_on_day_j_plus_one():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    by_signal_day = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0]}, index=dates)
    held = to_holding_days(by_signal_day, dates, pd.Index(["A", "B"]))
    assert held["A"].tolist() == [0.0, 1.0, 0.0, 0.0] and (held["B"] == 0).all()


# --------------------------------------------------------------------------------------
# Rouages : funding, radiation, fin des données, coûts
# --------------------------------------------------------------------------------------


def test_longs_pay_positive_funding_and_shorts_receive_it():
    flat = {"A": [100.0] * 4}
    market = make_market(flat, funding={"A": [0.001, 0.001, -0.002, 0.0]})
    long = simulate(market, always(market, {"A": 1.0}), FREE).daily
    short = simulate(market, always(market, {"A": -1.0}), FREE).daily
    assert long["funding"].tolist() == pytest.approx([-0.001, -0.001, 0.002])
    assert short["funding"].tolist() == pytest.approx([0.001, 0.001, -0.002], rel=1e-2)
    assert (long["gross"] == 0).all() and long["net"].tolist() == pytest.approx([-0.001, -0.001, 0.002])


def test_delisting_exits_at_the_last_known_price_with_a_penalty():
    # A cesse de coter pendant le jour 1 : dernier prix connu 90 (clôture du jour 1). B continue.
    market = make_market(
        prices={"A": [100, 100, np.nan, np.nan, np.nan], "B": [10, 10, 10, 10, 10]},
        close={"A": [100, 90, np.nan, np.nan, np.nan], "B": [10, 10, 10, 10, 10]},
    )
    assert market.delisted["A"].tolist() == [False, True, False, False, False]
    assert market.holding_return["A"].iloc[1] == pytest.approx(-0.10)

    costs = CostModel(0.0, 0.0, 0.0, 1.0, delisting_penalty=0.05, fallback_adv_usd=1.0)
    result = simulate(market, always(market, {"A": 0.5, "B": 0.5}), costs)
    daily = result.daily
    assert daily["gross"].tolist() == pytest.approx([0.0, -0.05, 0.0, 0.0])
    assert daily["delisting"].tolist() == pytest.approx([0.0, -0.025, 0.0, 0.0])  # 5 % de la moitié du capital
    assert result.n_delisting_exits == 1
    assert (result.weights["A"].iloc[2:] == 0).all()  # la position est soldée, et ne peut plus être reprise
    assert result.n_untradable_targets == 2  # le poids visé sur A ne peut plus être exécuté les jours 2 et 3


def test_the_end_of_the_data_is_not_a_delisting():
    market = make_market({"A": [100, 110, 121], "B": [10, 10, 10]})
    assert not market.delisted.to_numpy().any()
    assert market.holding_return.iloc[-1].isna().all()  # pas de rendement sans lendemain
    result = simulate(market, always(market, {"A": 0.5, "B": 0.5}), COSTS)
    assert len(result.daily) == 2 and result.n_delisting_exits == 0 and result.daily["delisting"].sum() == 0


def test_a_contract_that_leaves_and_comes_back_is_not_carried_over():
    market = make_market(
        prices={"A": [100, 100, np.nan, np.nan, 5, 5, 5], "B": [10] * 7},
        close={"A": [100, 100, np.nan, np.nan, 5, 5, 5], "B": [10] * 7},
    )
    result = simulate(market, always(market, {"A": 0.5, "B": 0.5}), FREE)
    # La chute apparente de 100 à 5 est un changement de contrat : elle ne doit apparaître nulle part.
    assert result.daily["gross"].abs().max() == pytest.approx(0.0)
    assert result.weights["A"].tolist() == pytest.approx([0.5, 0.5, 0.0, 0.0, 0.5, 0.5])


def test_weekly_rebalancing_trades_once_a_week():
    market = random_market(n_days=40, n_assets=20)
    rng = np.random.default_rng(3)
    noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
    weekly = simulate(market, decile_portfolio(market, noise), COSTS, rebalance_every=7).daily
    traded = weekly["turnover"] > 0
    assert traded[::7].all() and not traded.drop(traded.index[::7]).any()
    daily = simulate(market, decile_portfolio(market, noise), COSTS, rebalance_every=1).daily
    assert daily["turnover"].sum() > 3 * weekly["turnover"].sum()


def test_tranches_match_a_hand_calculation():
    # Deux tranches, toujours 100 % sur A. La première part le jour 0, la seconde le jour 1.
    market = make_market(PRICES)
    whole, tranches = simulate_tranches(market, always(market, {"A": 1.0}), FREE, rebalance_every=2)
    assert len(tranches) == 2
    assert [t.daily.index[0] for t in tranches] == list(market.dates[:2])
    # Jour 0 : la moitié du capital gagne 10 %, l'autre attend en liquidités : +5 %. Tranches : 1,10 et 1,00.
    # Jour 1 : les deux tranches gagnent 10 % : +10 %. Jour 2 : A ne bouge pas.
    assert whole.daily["net"].tolist() == pytest.approx([0.05, 0.10, 0.0])
    assert whole.daily["long"].tolist() == pytest.approx([0.5, 1.0, 1.0])
    # Achats : la moitié du capital le jour 0 ; le jour 1, la seconde tranche, qui pèse 1,00 / 2,10 du total.
    assert whole.daily["turnover"].tolist() == pytest.approx([0.5, 1.0 / 2.1, 0.0])
    assert whole.weights["A"].tolist() == pytest.approx([0.5, 1.0, 1.0])


def test_tranches_add_up_to_the_whole_account():
    market = random_market(n_days=120, n_assets=30, seed=5)
    rng = np.random.default_rng(8)
    noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
    whole, tranches = simulate_tranches(market, decile_portfolio(market, noise), COSTS, rebalance_every=7)
    assert len(tranches) == 7

    # Le capital total est la somme des tranches, chacune partie de 1 / 7 et restée en liquidités avant son départ.
    index = whole.daily.index
    equity = sum((1 + t.daily["net"]).cumprod().reindex(index).fillna(1.0) for t in tranches) / 7
    assert (1 + whole.daily["net"]).cumprod().to_numpy() == pytest.approx(equity.to_numpy())
    # La décomposition reste exacte, et un septième du portefeuille environ est renouvelé chaque jour.
    parts = whole.daily[["gross", "fees", "slippage", "funding", "delisting"]].sum(axis=1)
    assert parts.to_numpy() == pytest.approx(whole.daily["net"].to_numpy(), abs=1e-12)
    assert (whole.daily["turnover"] > 0).all()
    alone = simulate(market, decile_portfolio(market, noise), COSTS, rebalance_every=7)
    assert whole.daily["turnover"].iloc[7:].mean() == pytest.approx(alone.daily["turnover"].iloc[7:].mean(), rel=0.25)
    assert whole.daily["long"].iloc[7:].mean() == pytest.approx(0.5, abs=0.05)
    # Chaque tranche ne traite qu'un septième du capital : l'impact de marché par dollar est plus faible.
    assert abs(tranches[0].daily["slippage"].iloc[0]) < abs(alone.daily["slippage"].iloc[0])
    assert tranches[0].daily["fees"].iloc[0] == pytest.approx(alone.daily["fees"].iloc[0])  # les frais, eux, sont proportionnels


def test_tranches_shorter_than_the_cycle_and_refused_for_daily_rebalancing():
    market = make_market(PRICES)  # trois jours de détention pour un cycle de sept : quatre tranches ne partent jamais
    whole, tranches = simulate_tranches(market, always(market, {"A": 1.0}), FREE, rebalance_every=7)
    assert len(tranches) == 3
    assert whole.daily["long"].tolist() == pytest.approx([1 / 7, 2.1 / 7.1, (1.21 + 1.1 + 1) / (1.21 + 1.1 + 5)])
    with pytest.raises(ValueError, match="tranches"):
        simulate_tranches(market, always(market, {"A": 1.0}), FREE, rebalance_every=1)


def test_cost_multiplier_doubles_fees_slippage_and_penalty():
    market = make_market(
        prices={"A": [100, 100, np.nan, np.nan], "B": [10, 10, 10, 10]},
        close={"A": [100, 90, np.nan, np.nan], "B": [10, 10, 10, 10]},
        adv=1e6,
    )
    targets = always(market, {"A": 0.5, "B": 0.5})
    once = simulate(market, targets, COSTS, rebalance_every=7).daily
    twice = simulate(market, targets, CostModel(**{**COSTS.__dict__, "multiplier": 2.0}), rebalance_every=7).daily
    for column in ("fees", "slippage"):  # payés le premier jour, sur les mêmes ordres : exactement le double
        assert twice[column].sum() == pytest.approx(2 * once[column].sum())
        assert once[column].sum() < 0
    # La pénalité tombe le lendemain, sur une position qui a un peu dérivé (les coûts de la veille
    # ont réduit le capital, donc grossi le poids relatif de la position) : le double à 2 % près.
    assert twice["delisting"].sum() == pytest.approx(2 * once["delisting"].sum(), rel=0.02)
    assert once["delisting"].sum() < 0
    assert twice["gross"].tolist() == pytest.approx(once["gross"].tolist(), rel=0.02)


def test_slippage_grows_with_order_size_relative_to_volume():
    traded = np.array([0.01, 0.04])
    rate = COSTS.slippage_rate(traded, np.array([1e7, 1e7]), np.array([0.8, 0.8]))
    impact = rate - COSTS.half_spread
    assert impact[1] == pytest.approx(2 * impact[0])  # quatre fois plus gros : deux fois plus cher par dollar
    thin = COSTS.slippage_rate(np.array([0.01]), np.array([1e5]), np.array([0.8]))
    assert thin[0] > 5 * rate[0]  # même ordre sur un contrat cent fois moins échangé
    unknown = COSTS.slippage_rate(np.array([0.01]), np.array([np.nan]), np.array([np.nan]))
    assert np.isfinite(unknown[0])  # volume inconnu : on suppose le volume minimal de l'univers


def test_a_target_without_an_execution_price_is_not_traded():
    market = make_market({"A": [100, np.nan, 100, 100], "B": [10, 10, 10, 10]})
    targets = pd.DataFrame({"A": [0.0, 0.5, 0.5, 0.5], "B": [1.0, 0.5, 0.5, 0.5]}, index=market.dates)
    result = simulate(market, targets, FREE)
    assert result.weights["A"].tolist() == [0.0, 0.0, 0.5]  # impossible le jour 1, exécuté le jour 2
    assert result.n_untradable_targets == 1


def test_an_empty_portfolio_is_refused():
    market = make_market(PRICES)
    with pytest.raises(ValueError, match="vide"):
        simulate(market, always(market, {"A": 0.0}), FREE)


def test_a_wiped_out_portfolio_stops_trading():
    # Vendu à découvert pour 100 % du capital, le contrat triple : la perte (200 %) dépasse le capital.
    market = make_market({"A": [100, 300, 300, 300, 300]})
    result = simulate(market, always(market, {"A": -1.0}), FREE)
    assert result.ruined_on == market.dates[0]
    assert result.daily["net"].iloc[0] == pytest.approx(-2.0)
    assert (result.daily.iloc[1:] == 0).all().all() and (result.weights.iloc[1:] == 0).all().all()
    stats = performance(result.daily["net"])
    assert stats["annual_return"] == -1.0 and stats["max_drawdown"] == -1.0
    # Un portefeuille qui survit n'est pas marqué.
    assert simulate(market, always(market, {"A": 1.0}), FREE).ruined_on is None


def test_daily_control_cuts_a_position_that_has_grown_too_large():
    # Vendu pour 10 % du capital, le contrat triple pendant le jour 0 : la position dérive à -37,5 %.
    market = make_market({"A": [100, 300, 300, 300, 300], "B": [10, 10, 10, 10, 10]})
    targets = always(market, {"A": -0.10, "B": 0.10})
    drifting = simulate(market, targets, FREE, rebalance_every=7)
    assert drifting.daily["net"].iloc[0] == pytest.approx(-0.20)
    assert drifting.weights["A"].tolist() == pytest.approx([-0.10, -0.375, -0.375, -0.375])
    assert drifting.n_control_trades == 0

    # Avec le contrôle quotidien (seuil 15 %, plafond 10 %), elle est ramenée à -10 % dès le lendemain.
    fee = CostModel(fee_rate=0.001, half_spread=0.0, impact_coefficient=0.0, capital_usd=1.0, delisting_penalty=0.0, fallback_adv_usd=1.0)
    controlled = simulate(market, targets, fee, rebalance_every=7, control=(0.15, 0.10))
    assert controlled.n_control_trades == 1
    assert controlled.weights["A"].iloc[1] == pytest.approx(-0.10)
    # Le rachat est payé : 27,5 % du capital traités, plus un ajustement infime dû aux frais du premier jour.
    assert controlled.daily["turnover"].iloc[1] == pytest.approx(0.275, abs=1e-3)
    assert controlled.daily["fees"].iloc[1] == pytest.approx(-0.001 * controlled.daily["turnover"].iloc[1])
    assert controlled.daily["turnover"].iloc[2:].sum() == 0  # plus rien à corriger ensuite

    # Sous le seuil, le contrôle ne touche à rien.
    calm = simulate(market, always(market, {"B": 0.12}), FREE, rebalance_every=7, control=(0.15, 0.10))
    assert calm.n_control_trades == 0 and calm.weights["B"].tolist() == pytest.approx([0.12] * 4)

    # Par tranches : chaque tranche est contrôlée par rapport à son propre capital.
    whole, tranches = simulate_tranches(market, targets, FREE, rebalance_every=2, control=(0.15, 0.10))
    assert whole.n_control_trades == sum(t.n_control_trades for t in tranches) == 1
    assert whole.weights["A"].abs().iloc[1:].max() <= 0.15


def test_a_loss_on_the_first_day_is_already_a_drawdown():
    returns = pd.Series([-0.10, 0.0, 0.05], index=pd.date_range("2024-01-01", periods=3, freq="D"))
    assert performance(returns)["max_drawdown"] == pytest.approx(-0.10)  # mesurée depuis le capital de départ


# --------------------------------------------------------------------------------------
# Construction des portefeuilles
# --------------------------------------------------------------------------------------


def test_extreme_groups_weighted_by_inverse_volatility():
    dates = pd.date_range("2024-01-01", periods=1, freq="D")
    names = [f"S{i:02d}" for i in range(20)]
    score = pd.DataFrame([np.arange(20.0)], index=dates, columns=names)
    volatility = pd.DataFrame([[0.5] * 18 + [0.5, 1.0]], index=dates, columns=names)

    long_short = quantile_weights(score, volatility, 0.10, long_short=True).iloc[0]
    assert long_short[long_short > 0].index.tolist() == ["S18", "S19"]  # les deux scores les plus hauts
    assert long_short[long_short < 0].index.tolist() == ["S00", "S01"]
    assert long_short[long_short > 0].sum() == pytest.approx(0.5) and long_short[long_short < 0].sum() == pytest.approx(-0.5)
    assert long_short["S18"] == pytest.approx(2 * long_short["S19"])  # deux fois moins volatil : deux fois plus de poids
    assert long_short.sum() == pytest.approx(0.0)  # autant d'achats que de ventes

    long_only = quantile_weights(score, volatility, 0.10, long_short=False).iloc[0]
    assert long_only.sum() == pytest.approx(1.0) and (long_only >= 0).all()


def test_groups_follow_the_number_of_scored_contracts():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    names = [f"S{i:02d}" for i in range(60)]
    score = pd.DataFrame(np.tile(np.arange(60.0), (3, 1)), index=dates, columns=names)
    score.iloc[1, 55:] = np.nan  # 55 contrats notés : groupes de 5
    score.iloc[2, 1:] = np.nan  # un seul contrat noté : pas de long/short possible
    volatility = pd.DataFrame(0.8, index=dates, columns=names)
    weights = quantile_weights(score, volatility, 0.10, long_short=True)
    assert ((weights > 0).sum(axis=1).tolist(), (weights < 0).sum(axis=1).tolist()) == ([6, 5, 0], [6, 5, 0])
    assert weights.iloc[1][weights.iloc[1] > 0].index.tolist() == ["S50", "S51", "S52", "S53", "S54"]


def test_the_cap_spreads_the_excess_over_the_rest_of_the_group():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    names = [f"S{i}" for i in range(12)]
    score = pd.DataFrame(np.tile(np.arange(12.0), (3, 1)), index=dates, columns=names)
    volatility = pd.DataFrame(1.0, index=dates, columns=names)
    # Jour 0 : un contrat cinq fois plus calme que les cinq autres du groupe acheté.
    volatility.loc[dates[0], "S11"] = 0.2
    # Jour 1 : deux contrats très calmes ; le plafond doit s'appliquer en cascade.
    volatility.loc[dates[1], ["S11", "S10"]] = [0.1, 0.2]
    # Jour 2 : deux contrats non notés. Restent dix contrats : groupes de cinq, tout juste au plafond.
    score.loc[dates[2], ["S6", "S7"]] = np.nan

    free = quantile_weights(score, volatility, 0.5, long_short=False)  # sans plafond, pour comparer
    assert free.loc[dates[0], "S11"] == pytest.approx(0.5)  # 5 / (5 + 5 x 1) du groupe : la moitié du portefeuille

    weights = quantile_weights(score, volatility, 0.5, long_short=True, max_weight=0.10)
    long = weights.where(weights > 0, 0.0)
    assert weights.abs().to_numpy().max() <= 0.10 + 1e-12
    # Jour 0 : sans plafond S11 pèserait 25 % ; plafonné à 10 %, les 40 % restants vont aux cinq autres.
    assert long.loc[dates[0], "S11"] == pytest.approx(0.10)
    assert long.loc[dates[0], ["S6", "S7", "S8", "S9", "S10"]].tolist() == pytest.approx([0.08] * 5)
    # Jour 1 : S11 et S10 plafonnés, les 30 % restants partagés entre les quatre autres.
    assert long.loc[dates[1], ["S10", "S11"]].tolist() == pytest.approx([0.10, 0.10])
    assert long.loc[dates[1], ["S6", "S7", "S8", "S9"]].tolist() == pytest.approx([0.075] * 4)
    assert long.loc[dates[:2]].sum(axis=1).tolist() == pytest.approx([0.5, 0.5])
    # Jour 2 : dix contrats notés, groupes de cinq ; mais S6 et S7 manquent : S5 entre dans le groupe acheté.
    assert long.loc[dates[2]].sum() == pytest.approx(0.5) and (long.loc[dates[2]] > 0).sum() == 5
    # Les ventes sont plafonnées de la même façon.
    assert weights.where(weights < 0, 0.0).sum(axis=1).tolist() == pytest.approx([-0.5, -0.5, -0.5])

    # Un groupe trop petit reste sous-investi plutôt que de dépasser le plafond.
    small = quantile_weights(score.iloc[:1, :8], volatility.iloc[:1, :8], 0.5, long_short=False, max_weight=0.10).iloc[0]
    assert small.sum() == pytest.approx(0.40) and small[small > 0].tolist() == pytest.approx([0.10] * 4)


def test_tranches_add_up_to_the_average_of_the_last_daily_portfolios():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    daily = pd.DataFrame({"A": [1.0, 0.0, -1.0, 0.0], "B": [0.0, 1.0, 1.0, 1.0]}, index=dates)
    net = tranche_average(daily, 2)
    # Jour 0 : une seule tranche a commencé, l'autre est en liquidités. Ensuite : moyenne de deux jours.
    assert net["A"].tolist() == pytest.approx([0.5, 0.5, -0.5, -0.5])
    assert net["B"].tolist() == pytest.approx([0.0, 0.5, 1.0, 1.0])
    pd.testing.assert_frame_equal(tranche_average(daily, 1), daily)
    with pytest.raises(ValueError, match="holding_days"):
        tranche_average(daily, 0)


def test_equal_weights_and_single_asset():
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    member = pd.DataFrame({"A": [True, True], "B": [True, False], "C": [False, False]}, index=dates)
    assert equal_weights(member).to_numpy().tolist() == [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]
    assert single_asset("B", member.astype(float)).to_numpy().tolist() == [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]


# --------------------------------------------------------------------------------------
# Cibles : rendement futur, frontière des données
# --------------------------------------------------------------------------------------


def test_forward_return_is_what_a_position_taken_after_the_signal_earns():
    market = make_market({"A": [100, 110, 121, 121, 133.1, 133.1], "B": [10] * 6})
    one, three = forward_returns(market, 1, 0.05), forward_returns(market, 3, 0.05)
    # Signal du jour 0 -> entrée au jour 1 (110) -> sortie au jour 2 (121) : +10 %.
    assert one["A"].tolist()[:4] == pytest.approx([0.10, 0.0, 0.10, 0.0])
    assert three["A"].iloc[0] == pytest.approx(133.1 / 110 - 1)  # du jour 1 au jour 4
    assert three["A"].iloc[1] == pytest.approx(133.1 / 121 - 1)


def test_labels_that_run_past_the_end_of_the_data_are_cut():
    """La frontière du holdout : pendant la recherche, les données s'arrêtent la veille du holdout."""
    market = random_market(n_days=30, n_assets=5)
    for horizon in (1, 3, 7):
        labels = forward_returns(market, horizon, 0.05)
        last = last_label_day(market, horizon)
        assert labels.loc[:last].notna().all().all()
        assert labels.loc[last + pd.Timedelta(days=1) :].isna().all().all()
        assert len(labels.loc[last + pd.Timedelta(days=1) :]) == horizon + 1
    assert last_label_day(market, 7) == market.dates[-1] - pd.Timedelta(days=8)


def test_no_label_depends_on_what_comes_after_its_horizon():
    market = random_market(n_days=40, n_assets=5)
    labels = forward_returns(market, 3, 0.05)
    changed = {name: market.price[name].tolist() for name in market.symbols}
    for name in changed:
        changed[name][25:] = [value * 7 for value in changed[name][25:]]  # tout change à partir du jour 25
    other = forward_returns(make_market(changed, adv=5e7), 3, 0.05)
    # Signal du jour J : dernier prix utilisé au jour J + 4. Intact tant que J + 4 <= 24, donc J <= 20.
    pd.testing.assert_frame_equal(labels.iloc[:21], other.iloc[:21])
    assert not labels.iloc[21:25].equals(other.iloc[21:25])


def test_a_delisting_inside_the_horizon_gives_a_bad_label_not_a_missing_one():
    market = make_market(
        prices={"A": [100, 100, 100, np.nan, np.nan, np.nan, np.nan], "B": [10] * 7},
        close={"A": [100, 100, 80, np.nan, np.nan, np.nan, np.nan], "B": [10] * 7},
    )
    three = forward_returns(market, 3, delisting_penalty=0.05)
    # Signal du jour 0 : entrée au jour 1 à 100, radiation pendant le jour 2 (dernier prix 80) : -20 % - 5 %.
    assert three["A"].iloc[0] == pytest.approx(-0.25)
    assert np.isnan(three["A"].iloc[2])  # signal du jour 2 : plus de prix d'entrée au jour 3
    member = pd.DataFrame(True, index=market.dates, columns=market.symbols)
    assert relative(three, member).iloc[0].tolist() == pytest.approx([-0.125, 0.125])


# --------------------------------------------------------------------------------------
# Métriques
# --------------------------------------------------------------------------------------


def test_performance_metrics_on_a_known_series():
    returns = pd.Series([0.10, -0.50, 0.20, 0.00], index=pd.date_range("2024-01-01", periods=4, freq="D"))
    stats = performance(returns)
    assert stats["total_return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert stats["max_drawdown"] == pytest.approx(-0.5)  # de 1,10 à 0,55
    assert stats["sharpe"] == pytest.approx(returns.mean() / returns.std() * np.sqrt(365))
    assert stats["sortino"] == pytest.approx(returns.mean() / np.sqrt((0.5**2) / 4) * np.sqrt(365))
    assert stats["hit_rate"] == 0.5


def test_beta_and_contributions():
    rng = np.random.default_rng(0)
    benchmark = pd.Series(rng.normal(0, 0.03, 300))
    assert beta_to(2 * benchmark + 0.001, benchmark)["beta"] == pytest.approx(2.0)
    assert abs(beta_to(pd.Series(rng.normal(0, 0.03, 300)), benchmark)["beta"]) < 0.3

    market = random_market(n_days=60, n_assets=20)
    noise = pd.DataFrame(rng.random(market.price.shape), index=market.dates, columns=market.symbols)
    daily = simulate(market, decile_portfolio(market, noise), COSTS).daily
    parts = contributions(daily)
    assert parts["net"] == pytest.approx(parts["gross"] + parts["fees"] + parts["slippage"] + parts["funding"] + parts["delisting"])
    yearly = by_year(daily)
    assert yearly["n_days"].sum() == len(daily) and {"gross_sharpe", "net_sharpe", "net_return"} <= set(yearly.columns)


def test_newey_west_widens_the_error_of_overlapping_observations():
    rng = np.random.default_rng(0)
    independent = pd.Series(rng.normal(0.01, 0.1, 2000))
    overlapping = independent.rolling(7).mean().dropna()  # comme des rendements à 7 jours qui se recouvrent
    naive = newey_west_tstat(overlapping, lags=0)["t_stat"]
    corrected = newey_west_tstat(overlapping, lags=6)["t_stat"]
    assert corrected < 0.6 * naive
    assert newey_west_tstat(independent, lags=0)["t_stat"] == pytest.approx(
        independent.mean() / (independent.std(ddof=0) / np.sqrt(2000))
    )
