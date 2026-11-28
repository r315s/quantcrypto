"""Source ccxt, vérifiée contre un faux exchange (aucun accès réseau).

Le faux exchange imite les deux comportements rencontrés dans les vraies API :
  * « depuis » : renvoie les premières lignes à partir de la date demandée (bougies de
    Binance et de Bybit) ;
  * « fenêtre » : ne regarde que la fenêtre demandée et renvoie les lignes les plus
    RÉCENTES si elle déborde (funding et open interest de Bybit, vérifié sur la vraie API
    le 2026-11-28). C'est le cas piège pour la pagination.
"""

from __future__ import annotations

import pandas as pd
import pytest

from quantcrypto.data.sources.base import guard_source
from quantcrypto.data.sources.ccxt_source import DAY_MS, HOUR_MS, CcxtSource
from quantcrypto.data.store import Store

from conftest import epoch_ms, make_cfg

NOW = epoch_ms("2024-06-15") + 10 * HOUR_MS  # « maintenant » : le 15 juin 2024 à 10 h UTC


def _market(base: str, quote: str = "USDT", settle: str = "USDT", swap: bool = True) -> dict:
    return {
        "symbol": f"{base}/{quote}:{settle}", "baseId": base, "base": base, "quote": quote,
        "settle": settle, "swap": swap, "linear": settle == "USDT",
    }  # fmt: skip


class FakeExchange:
    def __init__(self, mode: str = "fenêtre", ohlcv_page: int = 100, funding_page: int = 200) -> None:
        self.mode = mode
        self.features = {"swap": {"linear": {"fetchOHLCV": {"limit": ohlcv_page}}}}
        self.funding_page = funding_page
        self.listed: dict[str, int] = {}  # symbole ccxt -> premier jour coté (ms)
        self.funding_hours: dict[str, int] = {}
        self.market_list = [_market("AAA"), _market("BBB")]
        self.calls: list[tuple] = []

    def load_markets(self) -> dict:
        return {m["symbol"]: m for m in self.market_list}

    def _pick(self, stamps: list[int], since: int, limit: int, until: int | None) -> list[int]:
        if self.mode == "depuis":
            return [s for s in stamps if s >= since and (until is None or s <= until)][:limit]
        return [s for s in stamps if since <= s <= until][-limit:]

    def fetch_ohlcv(self, symbol, timeframe, since, limit):
        self.calls.append(("ohlcv", symbol, since))
        first = self.listed[symbol]
        days = list(range(first, NOW + 1, DAY_MS))  # la dernière bougie est celle du jour en cours
        # En mode « fenêtre », la fenêtre contient exactement `limit` bougies (comportement d'OKX via ccxt).
        chosen = self._pick(days, since, limit, since + limit * DAY_MS - 1)
        return [[s, 10.0, 11.0, 9.0, 10.0 + (s // DAY_MS) % 7, 5.0] for s in chosen]

    def fetch_funding_rate_history(self, symbol, since, limit, params):
        self.calls.append(("funding", symbol, since))
        step = self.funding_hours[symbol] * HOUR_MS
        first = self.listed[symbol]
        stamps = [s + 3 for s in range(first - first % step + step, NOW, step)]
        chosen = self._pick(stamps, since, min(limit, self.funding_page), params["until"])
        return [{"timestamp": s, "fundingRate": 0.0001} for s in chosen]

    def fetch_open_interest_history(self, symbol, timeframe, since, limit, params):
        self.calls.append(("oi", symbol, since))
        first = self.listed[symbol]
        stamps = list(range(first + DAY_MS, NOW + 1, DAY_MS))  # un relevé à minuit
        chosen = self._pick(stamps, since, limit, params["until"])
        # La valeur encode la date du relevé, pour vérifier à quel jour il est rattaché.
        return [{"timestamp": s, "openInterestAmount": float(s // DAY_MS), "openInterestValue": None} for s in chosen]


def _source(tmp_path, exchange: FakeExchange, exchange_id: str = "bybit", **overrides) -> CcxtSource:
    settings = {"data__exchange": exchange_id, "data__source": "ccxt", "data__ccxt_exchange": exchange_id}
    cfg = make_cfg(tmp_path, **{**settings, **overrides})
    return CcxtSource(cfg, exchange=exchange, now_ms=NOW)


def test_markets_keeps_only_usdt_linear_perpetuals(tmp_path):
    ex = FakeExchange()
    ex.market_list = [
        _market("AAA"),
        _market("BBB", settle="USDC"),  # réglé en USDC
        _market("CCC", quote="USDC", settle="USDC"),
        _market("DDD", swap=False),  # contrat à échéance
        _market("1000PEPE"),
    ]
    assert _source(tmp_path, ex).list_symbols() == ["1000PEPEUSDT", "AAAUSDT"]


@pytest.mark.parametrize("mode", ["depuis", "fenêtre"])
def test_klines_are_paginated_without_loss_and_exclude_the_running_day(tmp_path, mode):
    ex = FakeExchange(mode=mode, ohlcv_page=100)
    ex.listed = {"AAA/USDT:USDT": epoch_ms("2023-01-10")}  # coté trois ans après le début de la période
    source = _source(tmp_path, ex)
    (market,) = [m for m in source.markets() if m.symbol == "AAAUSDT"]

    records = source.fetch_klines(market, epoch_ms("2020-01-01"), epoch_ms("2026-10-31"))
    dates = pd.to_datetime([r["date"] for r in records])

    expected = pd.date_range("2023-01-10", "2024-06-14", freq="D")  # le 15 juin, en cours, est exclu
    assert list(dates) == list(expected)
    assert records[0]["quote_volume"] == pytest.approx(5.0 * (10 + 11 + 9 + records[0]["close"]) / 4)


@pytest.mark.parametrize("hours", [8, 4, 1])
def test_no_funding_payment_is_lost_whatever_the_interval(tmp_path, hours):
    ex = FakeExchange(mode="fenêtre", funding_page=200)
    ex.listed = {"AAA/USDT:USDT": epoch_ms("2024-01-01")}
    ex.funding_hours = {"AAA/USDT:USDT": hours}
    source = _source(tmp_path, ex)
    market = source.markets()[0]

    records = source.fetch_funding(market, epoch_ms("2020-01-01"), epoch_ms("2026-10-31") + DAY_MS - 1)

    span_hours = (NOW - epoch_ms("2024-01-01")) // HOUR_MS
    assert len(records) == (span_hours - 1) // hours  # un paiement par intervalle, aucun manquant
    gaps = pd.Series(pd.to_datetime([r["funding_time"] for r in records])).diff().dropna().dt.total_seconds() / 3600
    assert (gaps == hours).all()
    assert {r["funding_interval_hours"] for r in records} == {float(hours)}


def test_open_interest_snapshot_at_midnight_belongs_to_the_day_that_just_ended(tmp_path):
    ex = FakeExchange(mode="fenêtre")
    ex.listed = {"AAA/USDT:USDT": epoch_ms("2023-06-01")}
    source = _source(tmp_path, ex)
    records = source.fetch_open_interest(source.markets()[0], epoch_ms("2020-01-01"), epoch_ms("2026-10-31"))

    dates = pd.to_datetime([r["date"] for r in records])
    assert list(dates) == list(pd.date_range("2023-06-01", "2024-06-14", freq="D"))
    for record in records:
        day = pd.Timestamp(record["date"])
        # Le relevé rattaché au jour J est celui de J + 1 à minuit : connu à la clôture, jamais avant.
        assert record["oi_close"] == (day + pd.Timedelta(days=1)).value // 1_000_000 // DAY_MS
        assert pd.Timestamp(record["last_snapshot"]) == day + pd.Timedelta(days=1)


def test_open_interest_is_skipped_when_the_api_has_no_history(tmp_path):
    ex = FakeExchange()
    ex.listed = {"AAA/USDT:USDT": epoch_ms("2023-06-01")}
    source = _source(tmp_path, ex, exchange_id="binanceusdm")
    assert source.fetch_open_interest(source.markets()[0], epoch_ms("2020-01-01"), epoch_ms("2026-10-31")) == []
    assert not any(call[0] == "oi" for call in ex.calls)


def test_sync_is_incremental_and_publishes_canonical_tables(tmp_path):
    ex = FakeExchange(mode="fenêtre")
    ex.listed = {"AAA/USDT:USDT": epoch_ms("2024-01-01"), "BBB/USDT:USDT": epoch_ms("2024-05-01")}
    ex.funding_hours = {"AAA/USDT:USDT": 8, "BBB/USDT:USDT": 4}
    source = _source(tmp_path, ex)

    for dataset in ("klines", "funding", "open_interest"):
        assert source.sync(dataset).errors == []
    store = Store(source.cfg)
    klines = store.read("klines_1d")
    assert klines.groupby("symbol")["date"].min().to_dict() == {
        "AAAUSDT": pd.Timestamp("2024-01-01"), "BBBUSDT": pd.Timestamp("2024-05-01"),
    }  # fmt: skip
    assert klines["date"].max() == pd.Timestamp("2024-06-14")
    assert store.read("funding")["symbol"].nunique() == 2
    assert len(store.read("open_interest_1d")) == len(klines)
    assert store.read_json("_sync_klines.json")["source"] == "ccxt:bybit"

    # Deuxième lancement, une semaine plus tard : seule la fin est redemandée.
    ex.calls.clear()
    later = CcxtSource(source.cfg, exchange=ex, now_ms=NOW)
    later.sync("klines")
    assert all(since >= epoch_ms("2024-06-12") for kind, _, since in ex.calls if kind == "ohlcv")
    assert len(Store(source.cfg).read("klines_1d")) == len(klines)  # ni perte ni doublon


def test_two_sources_cannot_write_into_the_same_tables(tmp_path):
    ex = FakeExchange()
    ex.listed = {"AAA/USDT:USDT": epoch_ms("2024-01-01"), "BBB/USDT:USDT": epoch_ms("2024-05-01")}
    source = _source(tmp_path, ex)
    source.sync("klines")
    with pytest.raises(RuntimeError, match="autre nom"):
        guard_source(source.cfg, "klines", "binance_vision")
    guard_source(source.cfg, "klines", "ccxt:bybit")  # la même source peut continuer


def test_an_error_on_one_contract_does_not_stop_the_others(tmp_path):
    ex = FakeExchange()
    ex.listed = {"BBB/USDT:USDT": epoch_ms("2024-05-01")}  # AAA manque : l'appel lèvera une erreur
    report = _source(tmp_path, ex).sync("klines")
    assert len(report.errors) == 1 and report.errors[0].startswith("AAAUSDT")
    assert Store(make_cfg(tmp_path, data__exchange="bybit")).read("klines_1d")["symbol"].unique().tolist() == ["BBBUSDT"]
