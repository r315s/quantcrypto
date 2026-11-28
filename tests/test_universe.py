"""L'univers du jour J ne dépend que de ce qui est connu le jour J."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantcrypto.features.universe import build_universe, type_eligibility

from conftest import make_cfg


def _ucfg(tmp_path, **overrides):
    settings = {"universe__top_n": 3, "universe__min_size": 1, "universe__min_history_days": 62, "universe__min_adv_usd": 1000.0}
    return make_cfg(tmp_path, **{**settings, **overrides}).universe


def _market(n_days: int, symbols: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Contrats au prix constant, au volume journalier donné, à la volatilité de 80 %."""
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    close = pd.DataFrame(10.0, index=dates, columns=list(symbols))
    volume = pd.DataFrame({symbol: level for symbol, level in symbols.items()}, index=dates)
    volatility = pd.DataFrame(0.8, index=dates, columns=list(symbols))
    return close, volume, volatility


def test_top_n_most_traded_contracts_are_kept(tmp_path):
    close, volume, volatility = _market(80, {"AUSDT": 5e6, "BUSDT": 9e6, "CUSDT": 1e6, "DUSDT": 7e6, "EUSDT": 3e6})
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    universe = build_universe(close, volume, volatility, eligible, _ucfg(tmp_path))
    last = universe.member.iloc[-1]
    assert last[last].index.tolist() == ["AUSDT", "BUSDT", "DUSDT"]
    assert universe.liquidity_rank.iloc[-1]["BUSDT"] == 1.0
    assert universe.funnel.iloc[-1]["retenus"] == 3


def test_nobody_enters_before_enough_consecutive_trading_days(tmp_path):
    close, volume, volatility = _market(100, {"AUSDT": 5e6, "BUSDT": 9e6})
    close.loc[close.index[:20], "BUSDT"] = np.nan  # B n'est coté qu'à partir du jour 20
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    member = build_universe(close, volume, volatility, eligible, _ucfg(tmp_path)).member
    assert not member.iloc[60]["AUSDT"] and member.iloc[61]["AUSDT"]  # 62 jours de cotation : jours 0 à 61
    assert not member.iloc[80]["BUSDT"] and member.iloc[81]["BUSDT"]


def test_history_restarts_after_a_delisting(tmp_path):
    close, volume, volatility = _market(200, {"AUSDT": 5e6})
    close.loc[close.index[90:110], "AUSDT"] = np.nan  # radié 20 jours, puis recoté
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    member = build_universe(close, volume, volatility, eligible, _ucfg(tmp_path)).member["AUSDT"]
    assert member.iloc[89] and not member.iloc[90:171].any()
    assert member.iloc[171]  # 62 jours après la reprise (jours 110 à 171)


def test_a_contract_about_to_be_delisted_is_still_a_member_today(tmp_path):
    """Pas de biais du survivant : on ne sait pas qu'il disparaît demain."""
    close, volume, volatility = _market(100, {"AUSDT": 5e6, "BUSDT": 9e6})
    close.loc[close.index[90:], "BUSDT"] = np.nan
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    member = build_universe(close, volume, volatility, eligible, _ucfg(tmp_path)).member["BUSDT"]
    assert member.iloc[89] and not member.iloc[90]


def test_liquidity_and_volatility_floors(tmp_path):
    close, volume, volatility = _market(80, {"AUSDT": 5e6, "BUSDT": 500.0, "CUSDT": 5e6})
    volatility["CUSDT"] = 0.01  # prix quasi fixe : un stablecoin, quel que soit son nom
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    universe = build_universe(close, volume, volatility, eligible, _ucfg(tmp_path))
    assert universe.member.iloc[-1].to_dict() == {"AUSDT": True, "BUSDT": False, "CUSDT": False}
    funnel = universe.funnel.iloc[-1]
    assert (funnel["historique suffisant"], funnel["volume suffisant"], funnel["volatilité suffisante"]) == (3, 2, 1)


def test_average_volume_uses_the_past_window_only(tmp_path):
    close, volume, volatility = _market(100, {"AUSDT": 5e6, "BUSDT": 4e6, "CUSDT": 3e6, "DUSDT": 2e6})
    volume.loc[volume.index[90:], "DUSDT"] = 1e9  # D devient très échangé à partir du jour 90
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    rank = build_universe(close, volume, volatility, eligible, _ucfg(tmp_path)).liquidity_rank["DUSDT"]
    assert rank.iloc[89] == 4.0  # la veille, rien ne l'annonce
    assert rank.iloc[90] == 1.0


def test_alphabetical_order_breaks_ties(tmp_path):
    close, volume, volatility = _market(80, {"DUSDT": 5e6, "BUSDT": 5e6, "AUSDT": 5e6, "CUSDT": 5e6})
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    cfg = _ucfg(tmp_path, universe__top_n=2)
    sorted_columns = sorted(close.columns)
    member = build_universe(close[sorted_columns], volume[sorted_columns], volatility[sorted_columns], eligible[sorted_columns], cfg).member
    assert member.iloc[-1][member.iloc[-1]].index.tolist() == ["AUSDT", "BUSDT"]


def _reference(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "contract_type", "underlying_type", "onboard_date"])
    frame["onboard_date"] = [pd.Timestamp(value) for value in frame["onboard_date"]]
    return frame


def test_type_filter_applies_from_the_official_listing_date_only(tmp_path):
    """Un nom réutilisé : crypto d'abord, action ensuite. Seule la seconde vie est écartée."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    symbols = pd.Index(["AUSDT", "BTCUSDT", "MDTUSDT", "OLDUSDT", "XAUUSDT"])
    reference = _reference(
        [
            ("AUSDT", "PERPETUAL", "COIN", "2023-06-01"),
            ("MDTUSDT", "TRADIFI_PERPETUAL", "EQUITY", "2024-01-06 07:00"),
            ("XAUUSDT", "TRADIFI_PERPETUAL", "COMMODITY", "2023-12-11"),
        ]
    )
    eligible = type_eligibility(dates, symbols, _ucfg(tmp_path), reference)
    assert eligible["AUSDT"].all()
    assert eligible["OLDUSDT"].all()  # absent de la liste officielle : crypto par défaut
    assert not eligible["BTCUSDT"].any()  # dans la liste d'exclusions de la config
    assert not eligible["XAUUSDT"].any()
    assert eligible["MDTUSDT"].tolist() == [True] * 5 + [False] * 5


def test_type_filter_requires_the_official_list(tmp_path):
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    with pytest.raises(ValueError, match="liste officielle"):
        type_eligibility(dates, pd.Index(["AUSDT"]), _ucfg(tmp_path), None)
    relaxed = _ucfg(tmp_path, universe__allowed_contract_types=[], universe__allowed_underlying_types=[])
    assert type_eligibility(dates, pd.Index(["AUSDT", "ETHUSDT"]), relaxed, None).iloc[0].tolist() == [True, False]
