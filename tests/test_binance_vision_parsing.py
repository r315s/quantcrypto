"""Lecture des fichiers de Binance : noms de contrats, formats, cas tordus."""

from __future__ import annotations

import hashlib
from datetime import date

import numpy as np
import pytest

from quantcrypto.data.sources.binance_vision import (
    RemoteFile,
    _is_intact,
    file_period,
    is_perpetual,
    parse_funding,
    parse_klines,
    parse_metrics,
    shard_of,
    ticker_of,
)

from conftest import KLINE_HEADER, epoch_ms, kline_line, kline_zip, make_zip


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("BTCUSDT", True),
        ("1000PEPEUSDT", True),
        ("币安人生USDT", True),  # Binance cote des contrats au nom en caractères chinois
        ("BNXUSDTSETTLED", True),  # ancien contrat radié : à garder, sinon biais du survivant
        ("ICPUSDT_SETTLED", True),
        ("AERGOUSDTSETTLEDSETTLED", True),
        ("BTCUSDT_210326", False),  # contrat à échéance
        ("BTCUSDC", False),
        ("BTCBUSD", False),
        ("ETHBTC", False),
        ("USDT", False),
    ],
)
def test_is_perpetual(symbol, expected):
    assert is_perpetual(symbol, "USDT") is expected


def test_ticker_of_strips_settled_suffixes():
    assert ticker_of("BNXUSDTSETTLED") == "BNXUSDT"
    assert ticker_of("ICPUSDT_SETTLED") == "ICPUSDT"
    assert ticker_of("AERGOUSDTSETTLEDSETTLED") == "AERGOUSDT"
    assert ticker_of("BTCUSDT") == "BTCUSDT"


def test_file_period():
    assert file_period("x/BTCUSDT-1d-2024-02.zip") == (date(2024, 2, 1), date(2024, 2, 29))
    assert file_period("x/BTCUSDT-metrics-2023-12-31.zip") == (date(2023, 12, 31), date(2023, 12, 31))
    with pytest.raises(ValueError):
        file_period("x/BTCUSDT-1d.zip")


def test_shard_is_stable_and_in_range():
    assert shard_of("BTCUSDT", 5) == shard_of("BTCUSDT", 5)
    assert {shard_of(f"S{i}USDT", 5) for i in range(200)} == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("header", [True, False])
def test_parse_klines_with_and_without_header(header):
    records = parse_klines(kline_zip({"2024-01-01": 10.0, "2024-01-02": 11.0}, header=header), "ABCUSDT")
    assert [r["date"] for r in records] == [np.datetime64("2024-01-01"), np.datetime64("2024-01-02")]
    assert records[1]["close"] == 11.0
    assert records[1]["quote_volume"] == pytest.approx(11_000.0)
    assert records[0]["symbol"] == "ABCUSDT"


def test_parse_klines_accepts_microsecond_timestamps():
    line = kline_line("2025-03-01", 5.0).split(",")
    line[0] = str(epoch_ms("2025-03-01") * 1000)
    records = parse_klines(make_zip(",".join(line) + "\n"), "ABCUSDT")
    assert records[0]["date"] == np.datetime64("2025-03-01")


def test_parse_klines_rejects_a_bar_not_aligned_on_midnight():
    line = kline_line("2025-03-01", 5.0).split(",")
    line[0] = str(epoch_ms("2025-03-01") + 3_600_000)
    with pytest.raises(ValueError, match="minuit"):
        parse_klines(make_zip(",".join(line) + "\n"), "ABCUSDT")


def test_parse_klines_rejects_an_unknown_layout():
    text = KLINE_HEADER.replace("quote_volume", "something_else") + "\n" + kline_line("2025-03-01", 5.0) + "\n"
    with pytest.raises(ValueError, match="quote_volume"):
        parse_klines(make_zip(text), "ABCUSDT")


def test_parse_funding():
    text = "calc_time,funding_interval_hours,last_funding_rate\n1704067200004,8,0.0001\n1704096000001,8,-0.0002\n"
    records = parse_funding(make_zip(text), "ABCUSDT")
    assert len(records) == 2
    assert records[0]["funding_time"] == np.datetime64("2024-01-01T00:00:00.004")
    assert records[1]["funding_rate"] == -0.0002
    assert records[0]["funding_interval_hours"] == 8.0


METRICS_HEADER = (
    "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
    "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio"
)


def test_parse_metrics_keeps_the_last_snapshot_of_the_day():
    text = "\n".join(
        [
            METRICS_HEADER,
            '2022-05-11 23:55:00,ABCUSDT,300,3000,"",1.5,2.5,0.9',
            '2022-05-11 00:00:00,ABCUSDT,100,1000,"","",2.0,""',
            '2022-05-11 00:05:00,ABCUSDT,200,2000,"","",2.1,""',
            '2022-05-12 00:00:00,ABCUSDT,999,9999,"","",9.9,""',  # relevé du lendemain : à ignorer
        ]
    )
    (record,) = parse_metrics(make_zip(text), "ABCUSDT", date(2022, 5, 11))
    assert record["oi_close"] == 300.0
    assert record["oi_value_close"] == 3000.0
    assert record["oi_value_mean"] == pytest.approx(2000.0)
    assert record["n_snapshots"] == 3.0
    assert record["last_snapshot"] == np.datetime64("2022-05-11T23:55:00")
    assert record["top_ls_ratio_close"] == 1.5
    assert record["taker_ls_ratio_close"] == 0.9


def test_parse_metrics_skips_snapshots_without_value_and_empty_days():
    text = METRICS_HEADER + '\n2022-05-11 00:00:00,ABCUSDT,"","","","","",""\n'
    assert parse_metrics(make_zip(text), "ABCUSDT", date(2022, 5, 11)) == []


def test_integrity_check_uses_size_and_md5():
    content = b"hello"
    good = RemoteFile("k", len(content), hashlib.md5(content).hexdigest(), "")
    assert _is_intact(content, good)
    assert not _is_intact(b"hellO", good)
    assert not _is_intact(b"hello!", good)
    multipart = RemoteFile("k", len(content), "abc-2", "")  # empreinte non MD5 : la taille seule compte
    assert _is_intact(content, multipart)
