"""Bougies horaires : nettoyage par contrat, tables dérivées, contrôle face aux bougies journalières."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantcrypto.data.hourly import clean_hourly, execution_prices, open_by_hour, summarize_by_day
from quantcrypto.data.quality import check_hourly
from quantcrypto.data.sources.binance_vision import parse_hourly_klines
from quantcrypto.data.store import Store

from conftest import DAILY, KLINE_HEADER, MONTHLY, klines_frame, make_cfg, make_source, make_zip


def hourly_frame(symbol: str, start: str, n_hours: int, price: float = 10.0, volume: float = 100.0) -> pd.DataFrame:
    """`n_hours` bougies horaires consécutives, au prix constant."""
    times = pd.date_range(start, periods=n_hours, freq="h")
    return pd.DataFrame(
        {
            "symbol": symbol, "time": times, "open": price, "high": price * 1.01, "low": price * 0.99, "close": price,
            "volume": volume, "quote_volume": volume * price, "trades": 5.0,
        }
    )  # fmt: skip


def test_hours_of_days_without_trading_are_dropped():
    raw = hourly_frame("AUSDT", "2024-01-01", 72)  # trois jours d'heures
    traded = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])  # le 3 n'est pas une journée cotée
    clean, counts = clean_hourly(raw, "AUSDT", traded)
    assert len(clean) == 48 and counts["ghost"] == 24
    assert clean["time"].max() == pd.Timestamp("2024-01-02 23:00")


def test_ghost_hours_at_both_ends_of_an_episode_are_dropped():
    """Jour de recotation : les premières heures sont des restes de l'ancien contrat, à un autre prix."""
    old = hourly_frame("AUSDT", "2024-03-01 00:00", 9, price=500.0, volume=0.0)  # fantômes de l'ancien contrat
    new = hourly_frame("AUSDT", "2024-03-01 09:00", 39, price=2.0)  # le nouveau cote de 09:00 jusqu'au lendemain 23:00
    tail = hourly_frame("AUSDT", "2024-03-03 00:00", 24, price=2.0)
    tail.loc[tail["time"] >= "2024-03-03 14:00", "volume"] = 0.0  # radié à 14:00 : la suite est figée
    clean, counts = clean_hourly(pd.concat([old, new, tail], ignore_index=True), "AUSDT", pd.DatetimeIndex(["2024-03-01", "2024-03-02", "2024-03-03"]))
    assert clean["time"].min() == pd.Timestamp("2024-03-01 09:00")
    assert clean["time"].max() == pd.Timestamp("2024-03-03 13:00")
    assert (clean["open"] == 2.0).all()  # plus aucune trace de l'ancien prix
    assert counts["ghost"] == 9 + 10


def test_an_idle_hour_inside_a_trading_day_is_kept():
    raw = hourly_frame("AUSDT", "2024-01-01", 72)
    raw.loc[30, "volume"] = 0.0  # une heure creuse au milieu du deuxième jour
    clean, _ = clean_hourly(raw, "AUSDT", pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"]))
    assert len(clean) == 72
    summary = summarize_by_day(clean)
    assert summary["n_idle_bars"].tolist() == [0.0, 1.0, 0.0]


def test_folders_of_one_contract_are_merged_real_bar_first():
    base = hourly_frame("XUSDT", "2024-01-01", 24, price=1.4)
    base.loc[5, "volume"] = 0.0  # heure fantôme dans le dossier d'origine
    settled = hourly_frame("XUSDTSETTLED", "2024-01-01", 24, price=1.4)
    settled.loc[5, ["open", "close"]] = 1.5  # ... mais négociée dans le dossier SETTLED
    settled.loc[7, "volume"] = 0.0
    settled.loc[7, ["open", "close"]] = 120.0  # fantôme de l'ancien contrat : le dossier d'origine l'emporte
    clean, counts = clean_hourly(pd.concat([base, settled], ignore_index=True), "XUSDT", pd.DatetimeIndex(["2024-01-01"]))
    assert len(clean) == 24 and counts["duplicates"] == 24
    assert clean.loc[5, "open"] == 1.5 and clean.loc[7, "open"] == 1.4
    assert set(clean["symbol"]) == {"XUSDT"}


def test_summary_and_open_by_hour():
    raw = hourly_frame("AUSDT", "2024-01-01", 48)
    raw["open"] = np.arange(48, dtype=float) + 100
    raw["close"] = raw["open"] + 0.5
    raw["high"], raw["low"] = raw["close"] + 1, raw["open"] - 1
    raw = raw.drop(index=[3]).reset_index(drop=True)  # il manque 03:00 le premier jour
    clean, _ = clean_hourly(raw, "AUSDT", pd.DatetimeIndex(["2024-01-01", "2024-01-02"]))

    summary = summarize_by_day(clean).set_index("date")
    first = summary.loc["2024-01-01"]
    assert (first["n_bars"], first["first_hour"], first["last_hour"]) == (23, 0, 23)
    assert (first["open"], first["close"], first["high"], first["low"]) == (100.0, 123.5, 124.5, 99.0)
    assert summary.loc["2024-01-02", "quote_volume"] == pytest.approx(clean.loc[clean["time"] >= "2024-01-02", "quote_volume"].sum())

    opens = open_by_hour(clean).set_index("date")
    assert opens.loc["2024-01-01", "h01"] == 101.0 and opens.loc["2024-01-02", "h01"] == 125.0
    assert np.isnan(opens.loc["2024-01-01", "h03"])  # l'heure manquante reste manquante

    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = execution_prices(open_by_hour(clean), 1, dates, pd.Index(["AUSDT", "BUSDT"]))
    assert prices["AUSDT"].tolist()[:2] == [101.0, 125.0]
    assert np.isnan(prices.loc["2024-01-03", "AUSDT"]) and prices["BUSDT"].isna().all()
    assert np.isnan(execution_prices(open_by_hour(clean), 3, dates, pd.Index(["AUSDT"])).iloc[0, 0])  # jamais d'heure voisine
    with pytest.raises(ValueError):
        execution_prices(open_by_hour(clean), 24, dates, pd.Index(["AUSDT"]))


def test_hourly_checks_against_daily_bars():
    days = pd.date_range("2024-01-01", periods=5, freq="D")
    daily = klines_frame([("AUSDT", day, 10.0, 2400.0) for day in days])
    daily[["high", "low"]] = [10.1, 9.9]
    hourly = hourly_frame("AUSDT", "2024-01-01", 120)
    hourly = hourly[~hourly["time"].isin(pd.to_datetime(["2024-01-01 00:00", "2024-01-03 05:00", "2024-01-05 23:00"]))]
    hourly.loc[hourly["time"] == "2024-01-04 23:00", "close"] = 10.05  # le 4, la clôture horaire diffère de la journalière
    issues, stats = check_hourly(summarize_by_day(hourly.reset_index(drop=True)), daily)
    found = {(row.check, row.date.strftime("%m-%d")) for row in issues.itertuples()}
    # Le 1er (premier jour de l'épisode) et le 5 (dernier jour) ont le droit d'être incomplets ; pas le 3.
    assert found == {("h_jour_incomplet", "01-03"), ("h_ecart_journalier", "01-04")}
    assert (stats["hourly_partial_first_days"], stats["hourly_partial_last_days"]) == (1.0, 1.0)
    assert stats["hourly_complete_share"] == pytest.approx(2 / 5)


def test_a_trading_day_without_any_hourly_bar_is_reported():
    days = pd.date_range("2024-01-01", periods=4, freq="D")
    daily = klines_frame([("AUSDT", day, 10.0, 2400.0) for day in days])
    hourly = hourly_frame("AUSDT", "2024-01-01", 96)
    hourly = hourly[hourly["time"].dt.floor("D") != "2024-01-02"].reset_index(drop=True)
    issues, _ = check_hourly(summarize_by_day(hourly), daily)
    assert issues.loc[issues["check"] == "h_jour_absent", "date"].tolist() == [pd.Timestamp("2024-01-02")]


def _hourly_zip(day: str, n_hours: int, price: float, header: bool = True, volume: float = 100.0) -> bytes:
    lines = []
    for hour in range(n_hours):
        start = int((pd.Timestamp(day) + pd.Timedelta(hours=hour)).value // 1_000_000)
        lines.append(f"{start},{price},{price * 1.01},{price * 0.99},{price},{volume},{start + 3_599_999},{volume * price},7,1,1,0")
    return make_zip("\n".join(([KLINE_HEADER] if header else []) + lines) + "\n")


@pytest.mark.parametrize("header", [True, False])
def test_parse_hourly_klines(header):
    frame = parse_hourly_klines(_hourly_zip("2024-01-01", 24, 10.0, header=header), "AUSDT")
    assert len(frame) == 24 and frame["time"].iloc[5] == pd.Timestamp("2024-01-01 05:00")
    assert frame["quote_volume"].iloc[0] == 1000.0 and frame["trades"].iloc[0] == 7.0


def test_hourly_tables_are_built_from_the_archives(tmp_path, bucket):
    """De bout en bout : fichiers mensuels incomplets comblés par les journaliers, alignement sur les journées cotées."""
    cfg = make_cfg(tmp_path)
    hourly_monthly = MONTHLY.replace("/1d/", "/1h/").replace("-1d-", "-1h-")
    hourly_daily = DAILY.replace("/1d/", "/1h/").replace("-1d-", "-1h-")
    days = ["2024-01-01", "2024-01-02", "2024-01-03"]
    daily_lines = "\n".join(
        f"{int(pd.Timestamp(d).value // 1_000_000)},10,10.1,9.9,10,2400,{int(pd.Timestamp(d).value // 1_000_000) + 86_399_999},24000,168,1,1,0"
        for d in days[:2]  # le 3 janvier n'a pas de bougie journalière : ce n'est pas une journée cotée
    )
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-01"), make_zip(KLINE_HEADER + "\n" + daily_lines + "\n"))
    # Le fichier mensuel horaire ne contient que le 1er ; le 2 et le 3 viennent des fichiers journaliers.
    bucket.put(hourly_monthly.format(symbol="ABCUSDT", month="2024-01"), _hourly_zip("2024-01-01", 24, 10.0))
    bucket.put(hourly_daily.format(symbol="ABCUSDT", day="2024-01-02"), _hourly_zip("2024-01-02", 24, 10.0))
    bucket.put(hourly_daily.format(symbol="ABCUSDT", day="2024-01-03"), _hourly_zip("2024-01-03", 24, 10.0, volume=0.0))

    source = make_source(cfg, bucket)
    assert source.sync("klines").errors == []
    report = source.sync("klines_1h")
    assert report.errors == []
    assert (report.n_rows, report.n_rows_filled) == (48, 48)
    assert report.cleaning["n_ghost_rows"] == 24  # les heures du 3 janvier, journée sans cotation

    store = Store(cfg)
    opens = store.read("open_by_hour")
    assert opens["date"].dt.strftime("%Y-%m-%d").tolist() == days[:2] and (opens["h13"] == 10.0).all()
    assert store.read("hourly_by_day")["n_bars"].tolist() == [24.0, 24.0]
    assert len(store.read("klines_1h")) == 48
