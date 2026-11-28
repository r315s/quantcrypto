"""Le stockage impose le schéma et verrouille le holdout."""

from __future__ import annotations

import pandas as pd
import pytest

from quantcrypto.data.store import Store

from conftest import daily_run, klines_frame, make_cfg


def test_holdout_rows_are_hidden_unless_explicitly_requested(tmp_path):
    cfg = make_cfg(tmp_path)  # holdout à partir du 2025-11-01
    store = Store(cfg)
    store.write("klines_1d", klines_frame(daily_run("AUSDT", "2025-10-25", 14)))

    research = store.read("klines_1d")
    assert research["date"].max() == pd.Timestamp("2025-10-31")
    assert len(research) == 7

    everything = store.read("klines_1d", include_holdout=True)
    assert len(everything) == 14 and everything["date"].max() == pd.Timestamp("2025-11-07")


def test_holdout_lock_also_applies_to_intraday_timestamps(tmp_path):
    cfg = make_cfg(tmp_path)
    funding = pd.DataFrame(
        {
            "symbol": "AUSDT",
            "funding_time": pd.to_datetime(["2025-10-31 16:00:00.003", "2025-11-01 00:00:00.004"]),
            "funding_interval_hours": 8.0,
            "funding_rate": [0.0001, 0.0002],
        }
    )
    store = Store(cfg)
    store.write("funding", funding)
    # Le paiement de minuit pile au début du holdout n'est pas visible pendant la recherche.
    assert store.read("funding")["funding_rate"].tolist() == [0.0001]


def test_write_sorts_types_and_rejects_duplicates(tmp_path):
    cfg = make_cfg(tmp_path)
    store = Store(cfg)
    frame = klines_frame(daily_run("BUSDT", "2024-01-01", 3) + daily_run("AUSDT", "2024-01-01", 3))
    store.write("klines_1d", frame.sample(frac=1.0, random_state=1))
    stored = store.read("klines_1d")
    assert stored["symbol"].tolist() == ["AUSDT"] * 3 + ["BUSDT"] * 3
    assert str(stored["date"].dtype) == "datetime64[ns]"

    with pytest.raises(ValueError, match="doublon"):
        store.write("klines_1d", pd.concat([frame, frame.head(1)]))


def test_missing_column_is_an_error(tmp_path):
    store = Store(make_cfg(tmp_path))
    with pytest.raises(ValueError, match="manquante"):
        store.write("klines_1d", klines_frame(daily_run("AUSDT", "2024-01-01", 2)).drop(columns=["quote_volume"]))
