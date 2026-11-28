"""Règles de nettoyage et découpage en épisodes de cotation."""

from __future__ import annotations

import pandas as pd

from quantcrypto.data.clean import apply_patch, clean_klines, load_patch
from quantcrypto.data.listings import assign_episodes, compute_listings, find_holes
from quantcrypto.data.schema import FUNDING, enforce
from quantcrypto.data.sources.binance_vision import ticker_of

from conftest import daily_run, klines_frame, make_cfg


def test_ghost_bars_are_dropped_and_counted():
    raw = klines_frame(
        daily_run("AUSDT", "2024-01-01", 5)
        + daily_run("AUSDT", "2024-01-06", 4, volume=0.0)  # après la radiation
        + daily_run("BUSDT", "2024-01-01", 3)
    )
    clean, report = clean_klines(raw)
    assert len(clean) == 8 and (clean["volume"] > 0).all()
    assert (report.n_raw_rows, report.n_ghost_rows, report.n_ghost_trailing) == (12, 4, 4)


def test_ghost_bars_between_two_lives_of_a_name_are_not_counted_as_trailing():
    raw = klines_frame(
        daily_run("AUSDT", "2024-01-01", 5)
        + daily_run("AUSDT", "2024-01-06", 20, volume=0.0)
        + daily_run("AUSDT", "2024-01-26", 5, close=0.5)  # recoté à une autre échelle de prix
    )
    clean, report = clean_klines(raw)
    assert len(clean) == 10
    assert (report.n_ghost_rows, report.n_ghost_trailing) == (20, 0)


def test_extreme_prices_are_never_removed():
    raw = klines_frame([("AUSDT", "2022-05-11", 17.5), ("AUSDT", "2022-05-12", 0.008)])  # une chute de 99,95 %
    clean, _ = clean_klines(raw)
    assert list(clean["close"]) == [17.5, 0.008]


def test_base_folder_wins_over_settled_folder():
    raw = klines_frame(
        [
            ("XUSDT", "2023-02-21", 100.0),
            ("XUSDT", "2023-02-22", 1.4),  # premier jour du NOUVEAU contrat
            ("XUSDTSETTLED", "2023-02-21", 100.0),  # copie du même jour : doublon
            ("XUSDTSETTLED", "2023-02-22", 120.0),  # désaccord : le dossier d'origine l'emporte
            ("XUSDTSETTLED", "2023-02-20", 99.0),  # jour présent seulement dans le dossier SETTLED
        ]
    )
    clean, report = clean_klines(raw, ticker_of)
    assert list(clean["symbol"].unique()) == ["XUSDT"]
    assert dict(zip(clean["date"].dt.strftime("%m-%d"), clean["close"])) == {"02-20": 99.0, "02-21": 100.0, "02-22": 1.4}
    assert (report.n_folder_duplicates, report.n_folder_conflicts) == (2, 1)
    assert report.conflicts[0]["symbol"] == "XUSDT"


def test_a_ghost_bar_in_the_settled_folder_never_hides_a_real_one():
    raw = klines_frame([("XUSDT", "2023-02-22", 1.4, 500.0), ("XUSDTSETTLED", "2023-02-22", 120.0, 0.0)])
    clean, report = clean_klines(raw, ticker_of)
    assert list(clean["close"]) == [1.4]
    assert (report.n_ghost_rows, report.n_folder_conflicts) == (1, 0)


def _funding_frame(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["symbol", "funding_time", "funding_rate"])
    frame["funding_time"] = pd.to_datetime(frame["funding_time"])
    frame["funding_interval_hours"] = 8.0
    return enforce(frame, FUNDING)


def test_patch_only_adds_what_is_missing():
    table = _funding_frame([("AUSDT", "2022-06-01 00:00:00.004", 0.0001), ("AUSDT", "2022-06-01 08:00:00.000", 0.0002)])
    patch = _funding_frame(
        [
            ("AUSDT", "2022-06-01 00:00:00.011", 0.9999),  # déjà là, à quelques millisecondes près : ignoré
            ("AUSDT", "2022-05-31 16:00:00.000", 0.0003),  # manquant : ajouté
            ("BUSDT", "2022-06-01 00:00:00.000", 0.0004),  # autre contrat, manquant : ajouté
        ]
    )
    out, added = apply_patch(table, patch, FUNDING)
    assert added == 2 and len(out) == 4
    assert 0.9999 not in out["funding_rate"].tolist()  # une ligne existante n'est jamais remplacée
    assert out["symbol"].tolist() == ["AUSDT", "AUSDT", "AUSDT", "BUSDT"]
    assert out["funding_time"].is_monotonic_increasing or out["symbol"].nunique() > 1


def test_patch_file_is_read_from_the_versioned_folder(tmp_path):
    cfg = make_cfg(tmp_path)
    assert load_patch(cfg, FUNDING) is None
    folder = cfg.root / "config" / "reference"
    folder.mkdir(parents=True)
    (folder / "binance_funding_patch.csv").write_text(
        "symbol,funding_time,funding_interval_hours,funding_rate\n"
        "AUSDT,2022-06-01 00:00:00.004,8.0,0.0001\n"
        "AUSDT,2019-06-01 00:00:00.000,8.0,0.0002\n",  # avant le début de la période : écarté
        encoding="utf-8",
    )
    patch = load_patch(cfg, FUNDING)
    assert len(patch) == 1 and patch.loc[0, "funding_time"] == pd.Timestamp("2022-06-01 00:00:00.004")


def test_episodes_split_on_long_gaps_only():
    klines = klines_frame(
        daily_run("AUSDT", "2024-01-01", 10)
        + daily_run("AUSDT", "2024-01-14", 5)  # 3 jours d'absence : même épisode
        + daily_run("AUSDT", "2024-03-01", 5)  # 42 jours d'absence : nouvel épisode
        + daily_run("BUSDT", "2024-01-01", 4)
    )
    episodes = assign_episodes(klines, gap_days=7)
    by_symbol = klines.assign(episode=episodes).groupby("symbol")["episode"]
    assert by_symbol.max().to_dict() == {"AUSDT": 1, "BUSDT": 0}
    assert (klines.assign(episode=episodes).query("symbol == 'AUSDT' and date < '2024-02-01'")["episode"] == 0).all()


def test_episode_numbers_do_not_depend_on_the_future():
    """Anti-fuite : ajouter des bougies futures ne change pas l'épisode des bougies passées."""
    past = klines_frame(daily_run("AUSDT", "2024-01-01", 10) + daily_run("AUSDT", "2024-03-01", 5))
    future = klines_frame(daily_run("AUSDT", "2024-06-01", 5) + daily_run("ZUSDT", "2023-01-01", 3))
    full = pd.concat([past, future], ignore_index=True)
    before = assign_episodes(past, gap_days=7)
    after = assign_episodes(full, gap_days=7).iloc[: len(past)]
    assert before.tolist() == after.tolist()


def test_episode_assignment_ignores_row_order():
    klines = klines_frame(daily_run("AUSDT", "2024-01-01", 5) + daily_run("AUSDT", "2024-03-01", 5))
    shuffled = klines.sample(frac=1.0, random_state=0)
    episodes = assign_episodes(shuffled, gap_days=7)
    assert (episodes[shuffled["date"] >= "2024-03-01"] == 1).all()
    assert (episodes[shuffled["date"] < "2024-03-01"] == 0).all()


def test_listings_status_and_holes():
    klines = klines_frame(
        daily_run("DEADUSDT", "2024-01-01", 10)
        + daily_run("LIVEUSDT", "2024-01-01", 60)
        + daily_run("BACKUSDT", "2024-01-01", 5)
        + daily_run("BACKUSDT", "2024-02-01", 29)
    )
    listings = compute_listings(klines, as_of=pd.Timestamp("2024-02-29"), gap_days=7).set_index(["symbol", "episode"])
    assert listings.loc[("DEADUSDT", 0), "status"] == "radié"
    assert listings.loc[("LIVEUSDT", 0), "status"] == "active"
    assert listings.loc[("BACKUSDT", 0), "status"] == "radié" and listings.loc[("BACKUSDT", 1), "status"] == "active"
    assert listings["n_missing_days"].sum() == 0

    holes = find_holes(klines)
    assert holes.to_dict("records") == [
        {
            "symbol": "BACKUSDT", "first_missing": pd.Timestamp("2024-01-06"),
            "last_missing": pd.Timestamp("2024-01-31"), "n_days": 26,
        }
    ]  # fmt: skip
