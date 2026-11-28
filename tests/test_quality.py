"""Chaque contrôle qualité se déclenche sur le défaut qu'il vise, et seulement sur lui."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantcrypto.data.quality import (
    check_funding,
    check_klines,
    check_open_interest,
    coverage,
    funding_days,
    run_checks,
    run_quality_control,
)
from quantcrypto.data.reference import write_reference
from quantcrypto.data.store import Store

from conftest import daily_run, klines_frame, make_cfg, scale_prices


@pytest.fixture
def q(tmp_path):
    return make_cfg(tmp_path).quality


def _base() -> pd.DataFrame:
    return klines_frame(daily_run("AUSDT", "2024-01-01", 30) + daily_run("BUSDT", "2024-01-01", 30))


def _counts(issues: pd.DataFrame) -> dict[str, int]:
    return issues.groupby("check").size().to_dict()


def test_clean_data_raises_nothing(q):
    issues, holes = check_klines(_base(), q)
    assert issues.empty and holes.empty


def test_integrity_errors_are_detected(q):
    k = _base()
    k.loc[3, "close"] = np.nan
    k.loc[5, "low"] = -1.0
    k.loc[7, "high"] = k.loc[7, "close"] * 0.5
    k.loc[9, "volume"] = 0.0
    k = pd.concat([k, k.iloc[[11]]], ignore_index=True)
    counts = _counts(check_klines(k, q)[0])
    assert counts["valeur_manquante"] == 1
    assert counts["prix_non_positif"] == 1
    assert counts["ohlc_incoherent"] == 1
    assert counts["volume_nul"] == 1
    assert counts["doublon"] == 2  # les deux lignes du doublon sont montrées


def test_extreme_return_wick_and_open_gap(q):
    k = _base()
    crash = (k["symbol"] == "AUSDT") & (k["date"] >= "2024-01-15")
    scale_prices(k, crash, 0.1)  # -90 % du jour au lendemain, puis stable
    k.loc[20, "high"] = k.loc[20, "close"] * 5  # mèche vers le haut
    issues, _ = check_klines(k, q)
    counts = _counts(issues)
    assert counts == {"rendement_extreme": 1, "ecart_ouverture": 1, "meche_extreme": 1}
    extreme = issues[issues["check"] == "rendement_extreme"].iloc[0]
    assert extreme["symbol"] == "AUSDT" and extreme["date"] == pd.Timestamp("2024-01-15")
    assert extreme["value"] == pytest.approx(-0.9)


def test_no_return_is_computed_across_a_hole(q):
    k = _base()
    k = k[~((k["symbol"] == "AUSDT") & k["date"].between("2024-01-10", "2024-01-12"))].reset_index(drop=True)
    after = (k["symbol"] == "AUSDT") & (k["date"] > "2024-01-12")
    scale_prices(k, after, 10)  # prix x10 à la reprise
    issues, holes = check_klines(k, q)
    assert _counts(issues) == {"trou": 1}  # ni « rendement extrême » ni « écart d'ouverture »
    hole = holes.iloc[0]
    assert (hole["n_days"], hole["kind"]) == (3, "interruption")
    assert hole["price_jump"] == pytest.approx(9.0)


def test_long_gap_is_read_as_delisting_then_relisting(q):
    k = klines_frame(daily_run("AUSDT", "2024-01-01", 10) + daily_run("AUSDT", "2024-03-01", 10))
    _, holes = check_klines(k, q)
    assert holes.iloc[0]["kind"] == "radiation puis recotation"


def test_inconsistent_volume_units_are_flagged(q):
    k = _base()
    k.loc[4, "quote_volume"] *= 3
    assert _counts(check_klines(k, q)[0]) == {"prix_moyen_hors_bougie": 1}


def _funding(symbol: str, start: str, n: int, hours: int = 8) -> pd.DataFrame:
    times = pd.date_range(start, periods=n, freq=f"{hours}h") + pd.Timedelta(milliseconds=3)
    return pd.DataFrame(
        {"symbol": symbol, "funding_time": times, "funding_interval_hours": float(hours), "funding_rate": 0.0001}
    )


def test_funding_checks(q):
    f = _funding("AUSDT", "2024-01-01", 30)
    assert check_funding(f, q).empty

    f.loc[10, "funding_rate"] = -0.05  # extrême
    f = f.drop(index=[20, 21, 22]).reset_index(drop=True)  # trois paiements manquants
    duplicate = f.iloc[[5]].assign(funding_time=lambda d: d["funding_time"] + pd.Timedelta(seconds=1))
    issues = check_funding(pd.concat([f, duplicate], ignore_index=True), q)
    assert _counts(issues) == {"funding_extreme": 1, "funding_espace": 1, "funding_rapproche": 1}
    assert issues.loc[issues["check"] == "funding_espace", "value"].iloc[0] == pytest.approx(32.0)


def test_funding_interval_change_is_not_a_false_alarm(q):
    f = pd.concat([_funding("AUSDT", "2024-01-01", 9, hours=8), _funding("AUSDT", "2024-01-04", 12, hours=4)])
    assert check_funding(f.reset_index(drop=True), q).empty


def test_open_interest_checks():
    days = pd.date_range("2024-01-01", periods=5, freq="D")
    oi = pd.DataFrame(
        {
            "symbol": "AUSDT", "date": days, "oi_close": [10.0, 0.0, 10.0, 10.0, 0.0],
            "oi_value_close": [100.0, 0.0, 100.0, 100.0, 0.0], "oi_value_mean": 100.0,
            "n_snapshots": [288.0, 288.0, 120.0, 288.0, 288.0],
            "last_snapshot": [days[0] + pd.Timedelta("23:55:00"), days[1] + pd.Timedelta("23:55:00"),
                              days[2] + pd.Timedelta("23:55:00"), days[3] + pd.Timedelta("14:00:00"),
                              days[4] + pd.Timedelta("23:55:00")],
            "top_ls_ratio_close": 1.0, "ls_ratio_close": 1.0, "taker_ls_ratio_close": 1.0,
        }
    )  # fmt: skip
    klines = klines_frame(daily_run("AUSDT", "2024-01-01", 4))  # le 5e jour, le contrat est déjà radié
    issues = check_open_interest(oi, klines)
    # Jour 2 : open interest nul. Jour 4 : dernier relevé à 14 h. Jour 3 : peu de relevés mais une vraie
    # valeur de clôture, donc rien. Jour 5 : open interest nul après la radiation, donc rien non plus.
    assert _counts(issues) == {"oi_non_positif": 1, "oi_releve_ancien": 1}
    assert issues.loc[issues["check"] == "oi_releve_ancien", "date"].iloc[0] == days[3]


def test_open_interest_from_an_api_without_value_or_snapshot_count_is_not_flagged():
    """Cas de Bybit : un seul relevé, à minuit du lendemain, et pas de valeur en USDT."""
    days = pd.date_range("2024-01-01", periods=3, freq="D")
    oi = pd.DataFrame(
        {
            "symbol": "AUSDT", "date": days, "oi_close": 10.0, "oi_value_close": np.nan, "oi_value_mean": np.nan,
            "n_snapshots": np.nan, "last_snapshot": days + pd.Timedelta(days=1),
            "top_ls_ratio_close": np.nan, "ls_ratio_close": np.nan, "taker_ls_ratio_close": np.nan,
        }
    )  # fmt: skip
    assert check_open_interest(oi, klines_frame(daily_run("AUSDT", "2024-01-01", 3))).empty


def test_coverage_counts_listed_days_without_data():
    klines = klines_frame(daily_run("AUSDT", "2024-01-01", 10) + daily_run("BUSDT", "2024-01-01", 10))
    funding = pd.concat([_funding("AUSDT", "2024-01-03", 3 * 8), _funding("BUSDT", "2024-01-01", 3 * 10)])
    by_symbol, by_month = coverage(klines, funding_days(funding))
    row = by_symbol.set_index("symbol").loc["AUSDT"]
    assert (row["n_days"], row["n_covered"]) == (10, 8)
    assert row["first_missing"] == pd.Timestamp("2024-01-01") and row["last_missing"] == pd.Timestamp("2024-01-02")
    assert by_symbol.set_index("symbol").loc["BUSDT", "share"] == 1.0
    assert by_month["share"].iloc[0] == pytest.approx(18 / 20)


def _store_with_holdout_events(tmp_path):
    """Données à cheval sur le holdout (2025-11-01), avec un krach avant et un krach après."""
    cfg = make_cfg(tmp_path, data__end_date="2025-12-29")
    k = klines_frame(
        daily_run("AUSDT", "2025-09-01", 120)
        + daily_run("BUSDT", "2025-09-01", 120)
        + daily_run("DIESUSDT", "2025-09-01", 90)  # disparaît pendant le holdout (dernier jour : 2025-11-29)
    )
    for symbol, day in (("AUSDT", "2025-10-10"), ("BUSDT", "2025-12-05")):
        scale_prices(k, (k["symbol"] == symbol) & (k["date"] >= day), 0.1)
    store = Store(cfg)
    store.write("klines_1d", k)
    store.write("klines_1d_raw", k)
    return cfg, store


def test_holdout_details_are_masked_but_counted(tmp_path):
    cfg, _ = _store_with_holdout_events(tmp_path)
    result = run_checks(cfg)

    counts = result.counts.set_index("check")
    assert (counts.loc["rendement_extreme", "n_research"], counts.loc["rendement_extreme", "n_holdout"]) == (1, 1)
    detail = result.issues[result.issues["check"] == "rendement_extreme"]
    assert detail["symbol"].tolist() == ["AUSDT"]  # le krach du holdout n'est pas nommé
    assert (result.issues["date"] < pd.Timestamp(cfg.validation.holdout_start)).all()
    assert "BUSDT" not in result.issues["symbol"].tolist()
    assert result.n_errors == 0


def test_a_relisting_inside_the_holdout_is_not_detailed(tmp_path):
    """Un contrat radié pendant la recherche et recoté pendant le holdout : le prix de reprise reste caché."""
    cfg = make_cfg(tmp_path, data__end_date="2025-12-29")
    k = klines_frame(
        daily_run("AUSDT", "2025-09-01", 120)
        + daily_run("BACKUSDT", "2025-09-01", 30)  # dernier jour : 2025-09-30
        + daily_run("BACKUSDT", "2025-12-01", 29, close=77.0)  # recoté le 2025-12-01, à une autre échelle
    )
    store = Store(cfg)
    store.write("klines_1d", k)
    store.write("klines_1d_raw", k)
    result = run_checks(cfg)

    counts = result.counts.set_index("check")
    assert (counts.loc["trou", "n_research"], counts.loc["trou", "n_holdout"]) == (0, 1)
    assert result.issues[result.issues["check"] == "trou"].empty
    assert result.tables["holes"].empty


def test_research_listings_do_not_reveal_holdout_delistings(tmp_path):
    cfg, _ = _store_with_holdout_events(tmp_path)
    result = run_checks(cfg)
    listings = result.tables["listings"].set_index("symbol")
    assert listings.loc["DIESUSDT", "status"] == "active"  # vu depuis la fin de la recherche
    assert listings["last_date"].max() == pd.Timestamp("2025-10-31")
    assert result.summary["n_delisted"] == 1  # le total, lui, compte bien la radiation


def test_report_is_written_and_errors_set_the_exit_status(tmp_path):
    cfg, store = _store_with_holdout_events(tmp_path)
    result = run_quality_control(cfg)
    page = result.report_path.read_text(encoding="utf-8")
    assert result.n_errors == 0
    assert "Contrôle qualité des données" in page and "data:image/png;base64," in page
    # Rien ne doit dater la mort du contrat DIESUSDT (2025-11-29) ni le krach de BUSDT (2025-12-05).
    folder = result.report_path.parent
    written = page + "".join(path.read_text(encoding="utf-8-sig") for path in folder.glob("*.csv"))
    assert "2025-11-29" not in written and "2025-12-05" not in written
    assert (folder / "issues.csv").exists()

    broken = store.read("klines_1d", include_holdout=True)
    broken.loc[0, "high"] = broken.loc[0, "close"] * 0.5
    store.write("klines_1d", broken)
    assert run_checks(cfg).n_errors == 1


def test_reference_comparison(tmp_path):
    cfg, _ = _store_with_holdout_events(tmp_path)

    def contract(symbol, status, onboard, delivery="2100-12-25"):
        return {
            "symbol": symbol, "contractType": "PERPETUAL", "underlyingType": "COIN", "underlyingSubType": ["Meme"],
            "status": status, "quoteAsset": "USDT",
            "onboardDate": int(pd.Timestamp(onboard).value // 1_000_000),
            "deliveryDate": int(pd.Timestamp(delivery).value // 1_000_000),
        }  # fmt: skip

    payload = {
        "symbols": [
            contract("AUSDT", "TRADING", "2025-09-01 07:00"),
            contract("BUSDT", "TRADING", "2025-08-20 07:00"),  # cotation officielle 12 jours avant la première bougie
            contract("GHOSTUSDT", "TRADING", "2025-09-15 07:00"),  # absent des données
            contract("LATERUSDT", "TRADING", "2027-01-01 07:00"),  # coté après la fin des données : ignoré
        ]
    }
    source = tmp_path / "exchange_info.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    reference = write_reference(source, cfg.root / "config" / "reference" / "binance_contracts.csv")
    assert reference["underlying_subtype"].tolist()[0] == "Meme"

    result = run_checks(cfg)
    issues = result.issues[result.issues["check"].str.startswith("reference")]
    found = {(row.check, row.symbol) for row in issues.itertuples()}
    assert ("reference_date_cotation", "BUSDT") in found
    assert ("reference_absent", "GHOSTUSDT") in found
    assert not any(symbol == "LATERUSDT" for _, symbol in found)
    assert not any(symbol == "AUSDT" for _, symbol in found)
