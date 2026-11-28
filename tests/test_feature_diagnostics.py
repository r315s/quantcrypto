"""Diagnostic et rapport des features, sur le faux marché."""

from __future__ import annotations

import pandas as pd

from quantcrypto.data.store import Store
from quantcrypto.features.diagnostics import funding_cadence, run_diagnostics, size_thresholds
from quantcrypto.reports.features_report import console_summary, strongest_pairs, write_report

from conftest import make_cfg, synthetic_market


def _prepared(tmp_path):
    cfg = make_cfg(
        tmp_path, universe__top_n=12, universe__min_size=5, universe__allowed_contract_types=[],
        universe__allowed_underlying_types=[], validation__research_start="2023-04-01",
        features__open_interest_start="2023-05-01",
    )  # fmt: skip
    market = synthetic_market()
    store = Store(cfg)
    store.write("klines_1d", market["klines"])
    store.write("funding", market["funding"])
    store.write("open_interest_1d", market["open_interest"])
    return cfg


def test_diagnostics_and_report(tmp_path):
    cfg = _prepared(tmp_path)
    diag = run_diagnostics(cfg, n_cutoffs=3)
    s = diag.summary
    assert s["lookahead_ok"] and s["lookahead_cutoffs"] == 3
    assert (s["n_base_features"], s["n_oi_features"], s["n_regime_features"]) == (11, 1, 2)
    assert s["n_contracts"] <= 30  # le nombre de contrats du panel, pas celui de la table de funding
    assert s["universe_min"] >= cfg.universe.min_size

    features = diag.tables["features"].set_index("feature")
    assert len(features) == 14
    assert features.loc["mom_60", "missing_share"] == 0.0
    assert features.loc["oi_change", "feature_set"] == "with_oi"
    assert features.loc["oi_change", "start"] == pd.Timestamp("2023-05-01")
    assert features.loc["mom_60", "persistence"] > features.loc["ret_1", "persistence"]  # un signal lent bouge moins
    assert (features["available_at"] == "J + 1 à 00:00 UTC").all()

    correlations = diag.tables["correlations"]
    assert list(correlations.index) == list(correlations.columns) and len(correlations) == 12
    assert correlations.loc["mom_30", "mom_60"] > 0.3  # deux fenêtres qui se recouvrent se ressemblent
    assert abs(correlations.loc["mom_7", "mom_7"] - 1.0) < 1e-9

    path = write_report(diag)
    page = path.read_text(encoding="utf-8")
    assert "Univers et features" in page and "data:image/png;base64," in page
    assert "aucun écart" in console_summary(diag)
    by_day = pd.read_csv(path.parent / "universe_size.csv", encoding="utf-8-sig")
    assert len(by_day) == 300 and "retenus" in by_day.columns  # une ligne par jour
    assert (cfg.data_dir / "features" / cfg.data.exchange / "panel.parquet").exists()


def test_size_thresholds():
    days = pd.date_range("2024-01-01", periods=6, freq="D")
    eligible = pd.Series([10, 30, 25, 30, 40, 55], index=days)
    table = size_thresholds(eligible).set_index("min_size")
    assert table.loc[30, "first_reached"] == days[1]
    assert table.loc[30, "never_below_since"] == days[3]  # retombé à 25 le troisième jour
    assert table.loc[20, "never_below_since"] == days[1]
    assert pd.isna(table.loc[100, "first_reached"])


def test_funding_cadence_measures_the_real_gap():
    def run(symbol, start, n, hours, declared):
        times = pd.date_range(start, periods=n, freq=f"{hours}h")
        return pd.DataFrame({"symbol": symbol, "funding_time": times, "funding_interval_hours": declared, "funding_rate": 1e-4})

    funding = pd.concat(
        [run("AUSDT", "2023-01-01", 30, 8, 8.0), run("BUSDT", "2024-01-01", 60, 4, 4.0), run("CUSDT", "2024-01-01", 30, 4, 8.0)],
        ignore_index=True,
    )
    table, stats = funding_cadence(funding)
    by_year = table.set_index("year")
    assert by_year.loc[2023, "every_8h"] == 1.0
    assert by_year.loc[2024, "every_4h"] == 1.0  # CUSDT annonce 8 h mais paie toutes les 4 h : c'est le réel qui compte
    assert 0.6 < stats["funding_declared_matches_real"] < 0.8
    assert stats["funding_n_contracts"] == 3


def test_strongest_pairs_lists_each_pair_once():
    matrix = pd.DataFrame([[1.0, 0.8, 0.1], [0.8, 1.0, -0.6], [0.1, -0.6, 1.0]], index=list("abc"), columns=list("abc"))
    pairs = strongest_pairs(matrix)
    assert pairs[["left", "right"]].values.tolist() == [["a", "b"], ["b", "c"]]
