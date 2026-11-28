"""Coût de funding d'une position tenue un jour : paiements réels, comptés une fois et une seule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantcrypto.backtest.funding import funding_by_holding_day

DATES = pd.date_range("2024-01-01", periods=4, freq="D")
SYMBOLS = pd.Index(["AUSDT"])


def _payments(times_and_rates: list[tuple[str, float]], symbol: str = "AUSDT") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": symbol,
            "funding_time": [pd.Timestamp(t) + pd.Timedelta(milliseconds=5) for t, _ in times_and_rates],
            "funding_interval_hours": 8.0,
            "funding_rate": [rate for _, rate in times_and_rates],
        }
    )


EIGHT_HOURLY = _payments(
    [
        ("2024-01-01 00:00", 1.0), ("2024-01-01 08:00", 2.0), ("2024-01-01 16:00", 4.0),
        ("2024-01-02 00:00", 8.0), ("2024-01-02 08:00", 16.0), ("2024-01-02 16:00", 32.0),
        ("2024-01-03 00:00", 64.0),
    ]
)  # fmt: skip


def test_position_entered_one_hour_after_midnight():
    """Entrée le 1er à 01:00, sortie le 2 à 01:00 : elle règle 08:00, 16:00 et le minuit du 2."""
    paid = funding_by_holding_day(EIGHT_HOURLY, DATES, SYMBOLS, delay_hours=1)["AUSDT"]
    assert paid.loc["2024-01-01"] == 2.0 + 4.0 + 8.0
    assert paid.loc["2024-01-02"] == 16.0 + 32.0 + 64.0
    assert paid.loc["2024-01-03"] == 0.0  # aucun paiement connu : coût nul


def test_payment_at_the_exact_execution_instant_is_paid_by_the_position_that_leaves():
    """Sans délai : entrée et sortie à minuit pile. Le paiement de minuit revient à celui qui sort."""
    paid = funding_by_holding_day(EIGHT_HOURLY, DATES, SYMBOLS, delay_hours=0)["AUSDT"]
    assert paid.loc["2024-01-01"] == 2.0 + 4.0 + 8.0  # le minuit du 1er n'est pas dû par celui qui entre
    assert paid.loc["2024-01-02"] == 16.0 + 32.0 + 64.0


def test_hourly_payments_and_a_boundary_inside_the_day():
    hourly = _payments([(f"2024-01-02 {hour:02d}:00", 1.0) for hour in range(24)] + [("2024-01-03 00:00", 100.0)])
    paid = funding_by_holding_day(hourly, DATES, SYMBOLS, delay_hours=9)["AUSDT"]
    # Entrée le 1er à 09:00, sortie le 2 à 09:00 : paiements du 2 de 00:00 à 09:00 inclus, soit dix.
    assert paid.loc["2024-01-01"] == 10.0
    # Entrée le 2 à 09:00 : paiements de 10:00 à 23:00 (quatorze), puis le minuit du 3.
    assert paid.loc["2024-01-02"] == 14.0 + 100.0


@pytest.mark.parametrize("delay", [0, 1, 5, 23])
def test_every_payment_is_counted_exactly_once(delay):
    rng = np.random.default_rng(delay)
    frames = []
    for symbol, hours in (("AUSDT", 8), ("BUSDT", 4), ("CUSDT", 1)):
        times = pd.date_range("2024-01-02", "2024-01-10", freq=f"{hours}h")
        frames.append(
            pd.DataFrame(
                {"symbol": symbol, "funding_time": times + pd.Timedelta(milliseconds=3),
                 "funding_interval_hours": float(hours), "funding_rate": rng.normal(0, 1e-3, len(times))}
            )  # fmt: skip
        )
    funding = pd.concat(frames, ignore_index=True)
    dates = pd.date_range("2023-12-30", "2024-01-12", freq="D")
    symbols = pd.Index(["AUSDT", "BUSDT", "CUSDT"])
    paid = funding_by_holding_day(funding, dates, symbols, delay_hours=delay)
    assert np.allclose(paid.sum(), funding.groupby("symbol")["funding_rate"].sum())


def test_same_daily_cost_whatever_the_cadence():
    """Deux contrats au même coût journalier, l'un payé toutes les 8 h, l'autre toutes les 4 h."""
    slow = _payments([(f"2024-01-0{d} {h:02d}:00", 0.0003) for d in (1, 2, 3) for h in (0, 8, 16)], "SLOWUSDT")
    fast = _payments([(f"2024-01-0{d} {h:02d}:00", 0.00015) for d in (1, 2, 3) for h in (0, 4, 8, 12, 16, 20)], "FASTUSDT")
    paid = funding_by_holding_day(pd.concat([slow, fast]), DATES, pd.Index(["FASTUSDT", "SLOWUSDT"]), delay_hours=0)
    assert paid.loc["2024-01-01", "SLOWUSDT"] == pytest.approx(paid.loc["2024-01-01", "FASTUSDT"])
    assert paid.loc["2024-01-01", "SLOWUSDT"] == pytest.approx(0.0009)


def test_delay_must_be_within_a_day():
    with pytest.raises(ValueError):
        funding_by_holding_day(EIGHT_HOURLY, DATES, SYMBOLS, delay_hours=24)
