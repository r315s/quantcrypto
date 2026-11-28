"""La comparaison entre deux jeux de données repère les erreurs de lecture classiques."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcrypto.data.compare import compare_klines, format_comparison

from conftest import klines_frame


def _walk(symbol: str, seed: int, n: int = 120) -> pd.DataFrame:
    """Un contrat au prix aléatoire mais reproductible."""
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    days = pd.date_range("2024-01-01", periods=n, freq="D")
    return klines_frame([(symbol, day, close) for day, close in zip(days, closes)])


def test_same_asset_on_two_exchanges_agrees():
    a = pd.concat([_walk("AUSDT", 1), _walk("BUSDT", 2)], ignore_index=True)
    b = a.copy()
    b["close"] *= 1.0002  # petit écart de prix entre exchanges
    b["quote_volume"] *= 0.4  # et un exchange moins actif
    table = compare_klines(a, b).set_index("symbol")
    assert not table["suspect"].any()
    assert table.loc["AUSDT", "common_days"] == 120
    assert table.loc["AUSDT", "return_correlation"] > 0.9999
    assert np.isclose(table.loc["AUSDT", "median_volume_ratio"], 2.5)


def test_wrong_volume_unit_and_one_day_shift_are_flagged():
    a = pd.concat([_walk("AUSDT", 1), _walk("BUSDT", 2), _walk("CUSDT", 3)], ignore_index=True)
    b = a.copy()
    b.loc[b["symbol"] == "AUSDT", "quote_volume"] *= 1000  # volume compté en contrats et non en unités
    shifted = b["symbol"] == "BUSDT"
    b.loc[shifted, "date"] = b.loc[shifted, "date"] + pd.Timedelta(days=1)  # bougies décalées d'un jour
    table = compare_klines(a, b).set_index("symbol")
    assert table["suspect"].to_dict() == {"AUSDT": True, "BUSDT": True, "CUSDT": False}
    assert "à vérifier" in format_comparison(table.reset_index(), "a", "b")


def test_no_common_contract():
    table = compare_klines(_walk("AUSDT", 1), _walk("ZUSDT", 2))
    assert table.empty
    assert "Aucun contrat commun" in format_comparison(table, "a", "b")
