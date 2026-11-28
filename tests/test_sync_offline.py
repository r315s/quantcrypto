"""Téléchargement incrémental, vérifié contre un faux dépôt en mémoire (aucun accès réseau)."""

from __future__ import annotations

import pandas as pd

from quantcrypto.data.store import Store

from conftest import DAILY, FUNDING, METRICS, MONTHLY, kline_zip, make_cfg, make_source, make_zip


def _days(start: str, n: int, close: float = 10.0) -> dict[str, float]:
    return {day.strftime("%Y-%m-%d"): close for day in pd.date_range(start, periods=n, freq="D")}


def test_first_sync_then_nothing_to_download(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-01"), kline_zip(_days("2024-01-01", 31)))
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-02"), kline_zip(_days("2024-02-01", 29)))
    source = make_source(cfg, bucket)

    first = source.sync("klines")
    assert (first.n_files_fetched, first.n_rows, first.errors) == (2, 60, [])
    assert (cfg.raw_dir / "binance_vision" / MONTHLY.format(symbol="ABCUSDT", month="2024-01")).exists()

    bucket.downloads.clear()
    second = make_source(cfg, bucket).sync("klines")
    assert second.n_files_fetched == 0
    assert bucket.downloads == []  # rien n'a été re-téléchargé
    assert second.n_rows == 60


def test_only_new_and_changed_files_are_fetched(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    january = MONTHLY.format(symbol="ABCUSDT", month="2024-01")
    bucket.put(january, kline_zip(_days("2024-01-01", 31, close=10.0)))
    make_source(cfg, bucket).sync("klines")

    # Binance corrige janvier (nouvelle empreinte) et publie février.
    bucket.put(january, kline_zip(_days("2024-01-01", 31, close=12.0)))
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-02"), kline_zip(_days("2024-02-01", 29, close=13.0)))
    bucket.downloads.clear()
    report = make_source(cfg, bucket).sync("klines")

    assert report.n_files_fetched == 2
    klines = Store(cfg).read("klines_1d")
    assert len(klines) == 60  # les anciennes lignes de janvier ont été remplacées, pas ajoutées
    assert set(klines.loc[klines["date"] < "2024-02-01", "close"]) == {12.0}


def test_daily_files_fill_the_days_missing_from_monthly_files(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    month = _days("2024-01-01", 31)
    for missing in ("2024-01-30", "2024-01-31"):  # le fichier mensuel s'arrête trop tôt
        del month[missing]
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-01"), kline_zip(month))
    for day in ("2024-01-29", "2024-01-30", "2024-01-31"):
        bucket.put(DAILY.format(symbol="ABCUSDT", day=day), kline_zip({day: 99.0}))

    report = make_source(cfg, bucket).sync("klines")
    klines = Store(cfg).read("klines_1d").set_index("date")

    assert len(klines) == 31 and report.n_rows_filled == 2
    assert klines.loc["2024-01-31", "close"] == 99.0  # jour comblé par le fichier journalier
    assert klines.loc["2024-01-29", "close"] == 10.0  # jour déjà couvert : le mensuel fait foi
    assert DAILY.format(symbol="ABCUSDT", day="2024-01-29") not in bucket.downloads


def test_contract_listed_too_recently_for_a_monthly_file(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    for day in ("2026-10-30", "2026-10-31"):
        bucket.put(DAILY.format(symbol="NEWUSDT", day=day), kline_zip({day: 1.0}))
    make_source(cfg, bucket).sync("klines")
    assert len(Store(cfg).read("klines_1d", include_holdout=True)) == 2


def test_settled_folders_are_merged_and_ghost_bars_dropped(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    # Ancien contrat : cinq jours négociés, puis des bougies fantômes ; le dossier SETTLED en répète une partie.
    bucket.put(MONTHLY.format(symbol="OLDUSDT", month="2022-03"), kline_zip(_days("2022-03-01", 5, close=80.0)))
    bucket.put(MONTHLY.format(symbol="OLDUSDT", month="2022-04"), kline_zip(_days("2022-04-01", 10, close=80.0), volume=0.0))
    bucket.put(MONTHLY.format(symbol="OLDUSDTSETTLED", month="2022-03"), kline_zip(_days("2022-03-04", 3, close=80.0)))
    report = make_source(cfg, bucket).sync("klines")

    store = Store(cfg)
    clean = store.read("klines_1d")
    assert sorted(clean["symbol"].unique()) == ["OLDUSDT"]  # un seul contrat, sous son nom d'origine
    assert list(clean["date"].dt.strftime("%Y-%m-%d")) == ["2022-03-01", "2022-03-02", "2022-03-03", "2022-03-04", "2022-03-05", "2022-03-06"]
    assert report.cleaning["n_ghost_rows"] == 10 and report.cleaning["n_ghost_trailing"] == 10
    assert report.cleaning["n_folder_duplicates"] == 2  # les 4 et 5 mars existent dans les deux dossiers
    assert len(store.read("klines_1d_raw")) == 18  # la table brute garde tout, pour le contrôle


def test_other_contract_types_are_ignored(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    for symbol in ("ABCUSDT", "ABCUSDC", "ABCUSDT_240329", "ABCBUSD"):
        bucket.put(MONTHLY.format(symbol=symbol, month="2024-01"), kline_zip(_days("2024-01-01", 3)))
    source = make_source(cfg, bucket)
    assert source.list_symbols() == ["ABCUSDT"]


def test_a_corrupted_download_is_reported_and_does_not_stop_the_rest(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    bad = MONTHLY.format(symbol="BADUSDT", month="2024-01")
    bucket.put(bad, kline_zip(_days("2024-01-01", 31)))
    bucket.put(MONTHLY.format(symbol="GOODUSDT", month="2024-01"), kline_zip(_days("2024-01-01", 31)))
    bucket.corrupt.add(bad)

    report = make_source(cfg, bucket).sync("klines")
    assert len(report.errors) == 1 and "BADUSDT" in report.errors[0]
    assert sorted(Store(cfg).read("klines_1d")["symbol"].unique()) == ["GOODUSDT"]

    bucket.corrupt.clear()  # au lancement suivant, le fichier est redemandé
    retry = make_source(cfg, bucket).sync("klines")
    assert retry.errors == [] and retry.n_files_fetched == 1
    assert Store(cfg).read("klines_1d")["symbol"].nunique() == 2


def test_a_stray_file_in_the_repository_does_not_block_the_contract(tmp_path, bucket):
    """Cas réel : Binance a laissé traîner des fichiers comme « TRBUSDT-metrics-1993.zip »."""
    cfg = make_cfg(tmp_path)
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-01"), kline_zip(_days("2024-01-01", 31)))
    stray = "data/futures/um/monthly/klines/ABCUSDT/1d/ABCUSDT-1d-1993.zip"
    bucket.put(stray, b"n'importe quoi")
    report = make_source(cfg, bucket).sync("klines")
    assert report.errors == [] and report.n_rows == 31
    assert report.ignored_files == [stray]
    assert stray not in bucket.downloads


def test_dates_outside_the_configured_period_are_left_out(tmp_path, bucket):
    cfg = make_cfg(
        tmp_path, data__start_date="2024-01-10", data__end_date="2024-12-31",
        validation__research_start="2024-02-01", validation__holdout_start="2024-06-01",
    )  # fmt: skip
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2023-12"), kline_zip(_days("2023-12-01", 31)))
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-01"), kline_zip(_days("2024-01-01", 31)))
    report = make_source(cfg, bucket).sync("klines")
    klines = Store(cfg).read("klines_1d")
    assert report.n_files_fetched == 1  # décembre 2023 n'est même pas téléchargé
    assert klines["date"].min() == pd.Timestamp("2024-01-10")


def test_shard_mode_downloads_without_publishing(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    for symbol in ("AUSDT", "BUSDT_X", "CCUSDT", "DDDUSDT", "EEEEUSDT"):
        bucket.put(MONTHLY.format(symbol=symbol, month="2024-01"), kline_zip(_days("2024-01-01", 31)))
    fetched = sum(make_source(cfg, bucket).sync("klines", shard=(i, 3)).n_files_fetched for i in range(3))
    assert fetched == 4  # BUSDT_X n'est pas un perpétuel
    assert not Store(cfg).exists("klines_1d")
    report = make_source(cfg, bucket).build("klines")
    assert report.n_rows == 4 * 31


def test_funding_and_open_interest_tables(tmp_path, bucket):
    cfg = make_cfg(tmp_path)
    funding = "calc_time,funding_interval_hours,last_funding_rate\n1704067200004,8,0.0001\n1704096000001,8,-0.0002\n"
    bucket.put(MONTHLY.format(symbol="ABCUSDT", month="2024-01"), kline_zip(_days("2024-01-01", 2)))
    bucket.put(FUNDING.format(symbol="ABCUSDT", month="2024-01"), make_zip(funding))
    metrics = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
        "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2024-01-01 23:50:00,ABCUSDT,10,100,1,1,1,1\n2024-01-01 23:55:00,ABCUSDT,20,200,1,1,1,1\n"
    )
    bucket.put(METRICS.format(symbol="ABCUSDT", day="2024-01-01"), make_zip(metrics))
    source = make_source(cfg, bucket)
    for dataset in ("klines", "funding", "open_interest"):
        assert source.sync(dataset).errors == []

    store = Store(cfg)
    assert len(store.read("funding")) == 2
    oi = store.read("open_interest_1d")
    assert oi.loc[0, "oi_value_close"] == 200.0 and oi.loc[0, "n_snapshots"] == 2.0
    # Par défaut, les fichiers d'open interest ne sont pas conservés sur le disque.
    assert not (cfg.raw_dir / "binance_vision" / METRICS.format(symbol="ABCUSDT", day="2024-01-01")).exists()
