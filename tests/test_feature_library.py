"""Formules des features, vérifiées à la main sur de tout petits exemples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantcrypto.features import library as lib


def _frame(values: dict[str, list[float]], start: str = "2024-01-01") -> pd.DataFrame:
    length = len(next(iter(values.values())))
    return pd.DataFrame(values, index=pd.date_range(start, periods=length, freq="D"))


def test_log_returns_never_jump_over_a_missing_day():
    close = _frame({"A": [100.0, 110.0, np.nan, 121.0, 133.1]})
    returns = lib.log_returns(close)["A"]
    assert np.isnan(returns.iloc[0])
    assert returns.iloc[1] == pytest.approx(np.log(1.1))
    assert np.isnan(returns.iloc[2]) and np.isnan(returns.iloc[3])  # ni pendant le trou, ni juste après
    assert returns.iloc[4] == pytest.approx(np.log(1.1))


def test_a_calendar_with_a_skipped_day_is_refused():
    close = _frame({"A": [1.0, 2.0, 3.0]}).drop(index=pd.Timestamp("2024-01-02"))
    with pytest.raises(ValueError, match="calendrier"):
        lib.log_returns(close)


def test_trailing_return_window_and_skip():
    returns = _frame({"A": [0.01, 0.02, 0.03, 0.04, 0.05]})
    plain = lib.trailing_return(returns, 3)["A"]
    assert np.isnan(plain.iloc[1])  # fenêtre incomplète : pas de valeur
    assert plain.iloc[2] == pytest.approx(0.06) and plain.iloc[4] == pytest.approx(0.12)

    skipped = lib.trailing_return(returns, 3, skip=1)["A"]
    assert np.isnan(skipped.iloc[2])
    assert skipped.iloc[3] == pytest.approx(0.06)  # jours 0 à 2 : le rendement du jour 3 est laissé de côté
    assert skipped.iloc[4] == pytest.approx(0.09)


def test_a_window_containing_a_missing_value_gives_no_value():
    returns = _frame({"A": [0.01, np.nan, 0.03, 0.04, 0.05, 0.06]})
    out = lib.trailing_return(returns, 3)["A"]
    assert out.iloc[:4].isna().all()
    assert out.iloc[4] == pytest.approx(0.12)


def test_realized_volatility_matches_the_textbook_formula():
    values = [0.01, -0.02, 0.03, 0.00, 0.015]
    out = lib.realized_volatility(_frame({"A": values}), 5)["A"]
    assert out.iloc[:4].isna().all()
    assert out.iloc[4] == pytest.approx(np.std(values, ddof=1) * np.sqrt(365))


def test_volume_shock_compares_today_with_the_previous_days_only():
    volume = _frame({"A": [100.0, 100.0, 100.0, 400.0, 100.0]})
    out = lib.volume_shock(volume, 3)["A"]
    assert out.iloc[:3].isna().all()
    assert out.iloc[3] == pytest.approx(np.log(4.0))  # 400 contre la moyenne (100) des trois jours d'avant
    assert out.iloc[4] == pytest.approx(np.log(100 / 200))  # la moyenne précédente contient maintenant le pic


def test_volume_trend():
    volume = _frame({"A": [100.0, 100.0, 100.0, 100.0, 300.0, 300.0]})
    out = lib.volume_trend(volume, 2, 4)["A"]
    assert out.iloc[5] == pytest.approx(np.log(300 / 200))


def test_funding_change_is_the_level_minus_the_level_one_window_earlier():
    funding = _frame({"A": [1.0, 1.0, 3.0, 3.0, 5.0, 7.0]})
    out = lib.funding_change(funding, 2)["A"]
    assert out.iloc[:3].isna().all()
    assert out.iloc[3] == pytest.approx(3.0 - 1.0)
    assert out.iloc[5] == pytest.approx(6.0 - 3.0)


def test_open_interest_change_needs_uninterrupted_trading_and_positive_values():
    interest = _frame({"A": [100.0, 110.0, 121.0, 0.0, 150.0, 165.0], "B": [100.0, 100.0, 100.0, 200.0, 200.0, 200.0]})
    traded = _frame({"A": [True] * 6, "B": [True, True, False, True, True, True]})
    out = lib.open_interest_change(interest, traded, 2)
    assert out["A"].iloc[2] == pytest.approx(np.log(1.21))
    assert np.isnan(out["A"].iloc[3]) and np.isnan(out["A"].iloc[5])  # un open interest nul ne donne pas de variation
    assert out["B"].iloc[:5].isna().all()  # interruption au jour 2 : rien tant que la fenêtre la contient
    assert out["B"].iloc[5] == pytest.approx(0.0)


def test_cross_sectional_rank_is_computed_inside_the_universe_of_the_day():
    values = _frame({"A": [1.0, 5.0], "B": [2.0, np.nan], "C": [3.0, 1.0], "D": [99.0, 99.0]})
    member = _frame({"A": [True, True], "B": [True, True], "C": [True, True], "D": [False, False]})
    out = lib.cross_sectional_rank(values, member)
    assert out.iloc[0].tolist()[:3] == [-0.5, 0.0, 0.5]
    assert np.isnan(out.iloc[0]["D"])  # hors univers : pas de valeur, et D ne décale pas le rang des autres
    assert out.iloc[1]["B"] == 0.0  # membre sans valeur : milieu du classement
    assert (out.iloc[1]["A"], out.iloc[1]["C"]) == (0.5, -0.5)


def test_cross_sectional_rank_ties_and_single_member():
    values = _frame({"A": [1.0, 7.0], "B": [1.0, 7.0], "C": [5.0, 7.0]})
    member = _frame({"A": [True, True], "B": [True, False], "C": [True, False]})
    out = lib.cross_sectional_rank(values, member)
    assert out.iloc[0].tolist() == [-0.25, -0.25, 0.5]  # ex aequo : rang moyen
    assert out.iloc[1]["A"] == 0.0  # seul dans l'univers : ni haut ni bas


def test_cross_sectional_zscore_is_centered_and_clipped():
    values = _frame({name: [float(i)] for i, name in enumerate("ABCDEFGHIJKLMNOPQRST")} | {"Z": [1000.0]})
    member = values.notna()
    out = lib.cross_sectional_zscore(values, member).iloc[0]
    assert out["Z"] == 3.0  # la valeur extrême est bornée
    assert out.drop("Z").mean() < 0
