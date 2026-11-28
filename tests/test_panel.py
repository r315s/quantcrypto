"""Le panel de features : aucune information future, calcul par épisode, jeux avec et sans open interest."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantcrypto.config import DEFAULT_CONFIG_PATH, load_config
from quantcrypto.data.store import Store
from quantcrypto.features.lookahead import check_no_lookahead, compare_past, spread_cutoffs, truncate
from quantcrypto.features.panel import build_panel, build_panel_from_tables, daily_funding, load_tables, raw_features

from conftest import make_cfg, synthetic_market

DAY0 = pd.Timestamp("2023-01-01")
TABLES = ("klines", "funding", "open_interest")


def day(n: int) -> pd.Timestamp:
    return DAY0 + pd.Timedelta(days=n)


def _cfg(tmp_path, **overrides):
    """Config adaptée au faux marché : il commence en 2023 et compte une trentaine de contrats."""
    settings = {
        "universe__top_n": 12,
        "universe__min_size": 5,
        "validation__research_start": "2023-04-01",
        "features__open_interest_start": "2023-05-01",
    }
    return make_cfg(tmp_path, **{**settings, **overrides})


def _builder(cfg, reference):
    def build(tables):
        return build_panel_from_tables(tables["klines"], tables["funding"], tables["open_interest"], reference, cfg).data

    return build


@pytest.fixture(scope="module")
def market():
    return synthetic_market()


@pytest.fixture
def tables(market):
    return {name: market[name] for name in TABLES}


# --------------------------------------------------------------------------------------
# Contenu du panel
# --------------------------------------------------------------------------------------


def test_two_feature_sets_with_and_without_open_interest(tmp_path, market):
    cfg = _cfg(tmp_path)
    panel = build_panel_from_tables(market["klines"], market["funding"], market["open_interest"], market["reference"], cfg)
    base, with_oi = panel.feature_sets["base"], panel.feature_sets["with_oi"]

    assert not any("oi" in column for column in base.columns)
    assert set(with_oi.columns) - set(base.columns) == {"oi_change_cs"}
    assert base.start == pd.Timestamp("2023-04-01") and with_oi.start == pd.Timestamp("2023-05-01")

    # Avant sa date de départ, la feature d'open interest n'existe pas : ni valeur, ni zéro neutre.
    dates = panel.data.index.get_level_values("date")
    assert panel.data.loc[dates < with_oi.start, ["oi_change", "oi_change_cs"]].isna().all().all()
    # À partir de cette date, le jeu « with_oi » est complet : l'absence ne peut pas marquer une période.
    full = panel.dataset("with_oi")
    assert full.index.get_level_values("date").min() == with_oi.start
    assert not full.isna().any().any()
    assert not panel.dataset("base").isna().any().any()
    # Comparaison à périmètre égal : mêmes lignes pour les deux jeux.
    assert panel.dataset("base", start=with_oi.start).index.equals(full.index)


def test_members_always_have_every_base_feature(tmp_path, market):
    panel = build_panel_from_tables(market["klines"], market["funding"], market["open_interest"], market["reference"], _cfg(tmp_path))
    raw_base = [name for name in panel.raw_features if name != "oi_change"]
    assert not panel.data[raw_base].isna().any().any()
    normalized = panel.data[list(panel.feature_sets["base"].columns)]
    assert normalized.min().min() >= -0.5 and normalized.max().max() <= 0.5


def test_contracts_that_must_stay_out_never_enter(tmp_path, market):
    cfg = _cfg(tmp_path, universe__top_n=100)
    panel = build_panel_from_tables(market["klines"], market["funding"], market["open_interest"], market["reference"], cfg)
    members = panel.data.index.to_frame(index=False)
    present = set(members["symbol"])
    assert {"A00USDT", "DEADUSDT", "LATEUSDT", "BACKUSDT"} <= present
    # Liste d'exclusions, type non admis, volume trop faible, prix quasi fixe.
    assert not {"BTCUSDT", "ETHUSDT", "USDCUSDT", "STOCKUSDT", "THINUSDT", "PEGUSDT"} & present
    # Nom réutilisé : crypto pendant sa première vie, action ensuite.
    reuse = members.loc[members["symbol"] == "REUSEUSDT", "date"]
    assert len(reuse) and reuse.max() == day(120)
    # Un contrat radié reste membre jusqu'à son dernier jour : on ne sait pas qu'il va disparaître.
    assert members.loc[members["symbol"] == "DEADUSDT", "date"].max() == day(199)


def test_universe_too_small_is_refused(tmp_path, market):
    cfg = _cfg(tmp_path, universe__top_n=600, universe__min_size=500)
    with pytest.raises(ValueError, match="min_size"):
        build_panel_from_tables(market["klines"], market["funding"], market["open_interest"], market["reference"], cfg)


# --------------------------------------------------------------------------------------
# Anti look-ahead : le passé ne dépend pas du futur
# --------------------------------------------------------------------------------------


def test_truncating_the_future_never_changes_the_past(tmp_path, market, tables):
    """On recalcule le panel comme si l'on s'était arrêté à T : tout ce qui précède T doit être identique."""
    cfg = _cfg(tmp_path)
    cutoffs = spread_cutoffs(day(70), day(295), count=12, seed=1) + [day(99), day(120), day(140), day(199), day(200)]
    report = check_no_lookahead(_builder(cfg, market["reference"]), tables, cutoffs)
    assert report["ok"].all(), report[~report["ok"]].to_string()
    assert report["n_rows"].min() > 0


def _rewrite_future(tables: dict, cutoff: pd.Timestamp, seed: int) -> dict:
    """Réécrit tout ce qui suit `cutoff` : prix, volumes, funding, open interest, radiations, nouveaux venus."""
    rng = np.random.default_rng(seed)
    end = cutoff + pd.Timedelta(days=1)

    klines = tables["klines"].copy()
    future = (klines["date"] >= end).to_numpy()
    scale = rng.uniform(0.2, 5.0, int(future.sum()))
    for column in ("open", "high", "low", "close"):
        klines.loc[future, column] = klines.loc[future, column] * scale
    klines.loc[future, "quote_volume"] = klines.loc[future, "quote_volume"] * rng.uniform(0.01, 100.0, int(future.sum()))
    names = np.sort(klines["symbol"].unique())
    doomed = set(rng.choice(names, size=len(names) // 4, replace=False)) - {"BTCUSDT", "A00USDT"}
    klines = klines[~(future & klines["symbol"].isin(doomed).to_numpy())]  # un quart des contrats est radié à cette date
    newcomer = klines[(klines["symbol"] == "A00USDT") & (klines["date"] >= end)].assign(symbol="AAANEWUSDT")
    newcomer["quote_volume"] = 1e12  # un nouveau contrat, premier de la classe, apparaît dans le futur
    klines = pd.concat([klines, newcomer], ignore_index=True)

    funding = tables["funding"].copy()
    late = (funding["funding_time"].dt.round("min") >= end).to_numpy()
    funding.loc[late, "funding_rate"] = rng.normal(0, 0.01, int(late.sum()))

    interest = tables["open_interest"].copy()
    after = (interest["date"] >= end).to_numpy()
    interest.loc[after, "oi_close"] = interest.loc[after, "oi_close"] * rng.uniform(0.1, 10.0, int(after.sum()))
    return {"klines": klines, "funding": funding, "open_interest": interest}


@pytest.mark.parametrize("cutoff_day", [75, 130, 180, 250])
def test_rewriting_the_future_never_changes_the_past(tmp_path, market, tables, cutoff_day):
    """La formulation de la demande : modifier les données après la date t ne change pas les features à t."""
    cfg = _cfg(tmp_path)
    build = _builder(cfg, market["reference"])
    cutoff = day(cutoff_day)
    original = build(tables)
    rewritten = build(_rewrite_future(tables, cutoff, seed=cutoff_day))
    past = rewritten[rewritten.index.get_level_values("date") <= cutoff]
    result = compare_past(original, past, cutoff)
    assert result["n_rows"] > 0
    assert (result["membership_differences"], result["value_differences"]) == (0, 0), result
    # Et le test a bien modifié quelque chose : après t, les deux panels diffèrent.
    assert not original.equals(rewritten)


LEAKS = ["rendement du lendemain", "moyenne centrée", "normalisation sur toute la période", "comblement par la valeur suivante"]


@pytest.mark.parametrize("leak", LEAKS)
def test_the_checker_catches_deliberate_leaks(tmp_path, market, tables, leak):
    """Un test qui ne peut pas échouer ne prouve rien : on injecte de vraies fuites et on vérifie l'alarme."""
    cfg = _cfg(tmp_path)
    clean = _builder(cfg, market["reference"])

    def leaky(current: dict) -> pd.DataFrame:
        panel = clean(current).copy()
        close = current["klines"].pivot(index="date", columns="symbol", values="close").asfreq("D")
        returns = np.log(close).diff()
        if leak == "rendement du lendemain":
            wide = returns.shift(-1)
        elif leak == "moyenne centrée":
            wide = returns.rolling(5, center=True, min_periods=5).mean()
        elif leak == "normalisation sur toute la période":
            wide = (returns - returns.mean()) / returns.std()
        else:
            wide = returns.where(returns > 0).bfill()
        rows = wide.index.get_indexer(panel.index.get_level_values("date"))
        columns = wide.columns.get_indexer(panel.index.get_level_values("symbol"))
        panel["fuite"] = wide.to_numpy()[rows, columns]
        return panel

    report = check_no_lookahead(leaky, tables, [day(100), day(180), day(260)])
    assert not report["ok"].any()
    assert (report["columns"] == "fuite").all()


def test_the_checker_catches_survivorship_bias(tmp_path, market, tables):
    """La fuite la plus classique : ne garder que les contrats encore cotés à la fin des données."""
    cfg = _cfg(tmp_path, universe__top_n=100)
    clean = _builder(cfg, market["reference"])

    def survivors_only(current: dict) -> pd.DataFrame:
        panel = clean(current)
        last_seen = current["klines"].groupby("symbol")["date"].max()
        alive = set(last_seen[last_seen == last_seen.max()].index)
        return panel[panel.index.get_level_values("symbol").isin(alive)]

    report = check_no_lookahead(survivors_only, tables, [day(150), day(190)])
    assert (report["membership_differences"] > 0).all()  # DEADUSDT, radié au jour 199, a disparu du passé


# --------------------------------------------------------------------------------------
# Épisodes de cotation : rien à cheval sur une radiation suivie d'une recotation
# --------------------------------------------------------------------------------------


def test_a_relisted_contract_starts_again_from_scratch(tmp_path, market, tables):
    """BACKUSDT est radié au jour 99 puis recoté au jour 140, à un prix mille fois plus élevé."""
    cfg = _cfg(tmp_path, universe__top_n=100)
    build = _builder(cfg, market["reference"])
    panel = build(tables)
    back = panel.xs("BACKUSDT", level="symbol")

    history = cfg.universe.min_history_days
    assert back.index.max() >= day(250)
    # Absent tant que sa nouvelle vie ne compte pas assez de jours de cotation.
    assert not ((back.index > day(99)) & (back.index < day(140 + history - 1))).any()
    assert back.index[back.index > day(99)].min() == day(140 + history - 1)
    # Le saut de prix entre les deux vies (x 1000, soit +690 % en logarithme) n'apparaît dans aucune feature.
    second_life = back[back.index >= day(140)]
    assert second_life[["mom_60", "mom_30", "ret_3"]].abs().max().max() < 3.0

    # Preuve directe : réécrire entièrement la première vie ne change RIEN à partir de la recotation.
    rewritten = {name: table.copy() for name, table in tables.items()}
    klines = rewritten["klines"]
    first_life = (klines["symbol"] == "BACKUSDT") & (klines["date"] <= day(99))
    rng = np.random.default_rng(7)
    for column in ("open", "high", "low", "close", "quote_volume"):
        klines.loc[first_life, column] = klines.loc[first_life, column] * rng.uniform(0.1, 10.0, int(first_life.sum()))
    funding = rewritten["funding"]
    early = (funding["symbol"] == "BACKUSDT") & (funding["funding_time"] < day(100))
    funding.loc[early, "funding_rate"] = 0.05
    interest = rewritten["open_interest"]
    interest.loc[(interest["symbol"] == "BACKUSDT") & (interest["date"] <= day(99)), "oi_close"] *= 50.0

    other = build(rewritten)
    after = lambda frame: frame[frame.index.get_level_values("date") >= day(140)]  # noqa: E731
    pd.testing.assert_frame_equal(after(panel), after(other))
    assert not panel.equals(other)  # la première vie, elle, a bien changé


def test_every_rolling_feature_stops_at_a_day_without_trading(tmp_path):
    """Pour chaque feature : après une interruption, aucune valeur tant que la fenêtre n'est pas entièrement neuve.

    Le funding et l'open interest continuent ici d'être publiés PENDANT l'interruption, comme
    Binance le fait après une radiation : ces relevés fantômes ne doivent pas servir.
    """
    fcfg = _cfg(tmp_path).features
    dates = pd.date_range("2023-01-01", periods=220, freq="D")
    rng = np.random.default_rng(3)
    close = pd.DataFrame({"AUSDT": 10.0 * np.exp(np.cumsum(rng.normal(0, 0.03, 220)))}, index=dates)
    close.iloc[100:110] = np.nan  # dix jours sans cotation
    close.iloc[110:] *= 1000.0  # reprise à une autre échelle de prix
    volume = pd.DataFrame({"AUSDT": rng.uniform(1e7, 2e7, 220)}, index=dates).where(close.notna())
    funding = pd.DataFrame({"AUSDT": rng.normal(1e-4, 1e-4, 220)}, index=dates)  # jamais interrompu
    interest = pd.DataFrame({"AUSDT": 1e6 * np.exp(np.cumsum(rng.normal(0, 0.02, 220)))}, index=dates)
    raw = raw_features(close, volume, funding, interest, replace(fcfg, open_interest_start=dates[0].date()))

    resume = 110  # premier jour de la nouvelle vie
    needed = {  # nombre de jours de cotation consécutifs avant la première valeur
        **{f"mom_{w}": w + fcfg.momentum_skip + 1 for w in fcfg.momentum_windows},
        **{f"ret_{w}": w + 1 for w in fcfg.reversal_windows},
        f"vol_{fcfg.volatility_window}": fcfg.volatility_window + 1,
        "volume_shock": fcfg.volume_long_window + 1,
        "volume_trend": fcfg.volume_long_window,
        "funding_level": fcfg.funding_window,
        "funding_change": 2 * fcfg.funding_window,
        "oi_change": fcfg.open_interest_window + 1,
    }
    assert set(needed) == set(raw)
    for name, days_needed in needed.items():
        series = raw[name]["AUSDT"]
        assert series.iloc[100 : resume + days_needed - 1].isna().all(), name
        assert np.isfinite(series.iloc[resume + days_needed - 1]), name
        assert series.iloc[resume + days_needed - 1 :].abs().max() < 5.0, name  # jamais la trace du saut x 1000
    assert max(needed.values()) == fcfg.required_history  # la config annonce bien la plus longue fenêtre


# --------------------------------------------------------------------------------------
# Horaires
# --------------------------------------------------------------------------------------


def test_momentum_leaves_the_last_day_to_the_reversal_feature(tmp_path):
    fcfg = _cfg(tmp_path).features
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    rng = np.random.default_rng(5)
    close = pd.DataFrame({"AUSDT": 10.0 * np.exp(np.cumsum(rng.normal(0, 0.03, 120)))}, index=dates)
    empty = pd.DataFrame(np.nan, index=dates, columns=["AUSDT"])
    volume = pd.DataFrame(1e7, index=dates, columns=["AUSDT"])
    before = raw_features(close, volume, empty, empty, fcfg)

    bumped = close.copy()
    bumped.iloc[100] *= 1.5  # seule la clôture du jour 100 change
    after = raw_features(bumped, volume, empty, empty, fcfg)

    for window in fcfg.momentum_windows:
        name = f"mom_{window}"
        assert after[name].iloc[100, 0] == before[name].iloc[100, 0]  # le jour même : le momentum l'ignore
        assert after[name].iloc[101, 0] != before[name].iloc[101, 0]  # le lendemain : il le voit
    assert after["ret_1"].iloc[100, 0] != before["ret_1"].iloc[100, 0]
    for name in before:
        pd.testing.assert_series_equal(after[name].iloc[:100, 0], before[name].iloc[:100, 0])  # rien avant


def _payments(symbol: str, start: str, n_days: int, hours: int, daily_total: float) -> pd.DataFrame:
    times = pd.date_range(start, periods=n_days * 24 // hours, freq=f"{hours}h") + pd.Timedelta(milliseconds=4)
    return pd.DataFrame(
        {"symbol": symbol, "funding_time": times, "funding_interval_hours": float(hours), "funding_rate": daily_total * hours / 24}
    )


def test_the_midnight_payment_belongs_to_the_day_that_starts():
    funding = _payments("AUSDT", "2024-01-01", 2, 8, daily_total=0.0)
    funding["funding_rate"] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]  # 1er : 00:00, 08:00, 16:00 ; 2 : 00:00, 08:00, 16:00
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    out = daily_funding(funding, dates, pd.Index(["AUSDT"]))["AUSDT"]
    assert out.tolist() == [7.0, 56.0]  # le paiement de minuit du 2 (8.0) n'est pas dans le jour 1


def test_funding_per_day_does_not_depend_on_the_payment_cadence():
    """Trois contrats qui paient autant par jour, toutes les 8 h, 4 h ou 1 h : même funding journalier."""
    frames = [_payments(name, "2024-01-01", 5, hours, daily_total=0.0006) for name, hours in (("H8USDT", 8), ("H4USDT", 4), ("H1USDT", 1))]
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    out = daily_funding(pd.concat(frames, ignore_index=True), dates, pd.Index(["H1USDT", "H4USDT", "H8USDT"]))
    assert np.allclose(out.to_numpy(), 0.0006)


def test_a_contract_whose_cadence_changes_is_handled(tmp_path):
    first = _payments("AUSDT", "2024-01-01", 3, 8, daily_total=0.0003)
    second = _payments("AUSDT", "2024-01-04", 3, 4, daily_total=0.0009)
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    out = daily_funding(pd.concat([first, second], ignore_index=True), dates, pd.Index(["AUSDT"]))["AUSDT"]
    assert np.allclose(out.to_numpy(), [0.0003] * 3 + [0.0009] * 3)


# --------------------------------------------------------------------------------------
# Entrées du panel
# --------------------------------------------------------------------------------------


def test_only_closing_prices_and_usdt_volume_are_read(tmp_path, market, tables):
    """Le volume en unités de l'actif est parfois faux dans les archives : il ne doit servir nulle part."""
    cfg = _cfg(tmp_path)
    build = _builder(cfg, market["reference"])
    damaged = dict(tables)
    klines = tables["klines"].copy()
    rng = np.random.default_rng(11)
    for column in ("volume", "taker_buy_volume", "taker_buy_quote_volume", "trades", "open", "high", "low"):
        klines[column] = klines[column] * rng.uniform(0.001, 1000.0, len(klines))
    damaged["klines"] = klines
    pd.testing.assert_frame_equal(build(tables), build(damaged))


def test_same_tables_same_panel_whatever_the_row_order(tmp_path, market, tables):
    cfg = _cfg(tmp_path)
    build = _builder(cfg, market["reference"])
    shuffled = {name: table.sample(frac=1.0, random_state=3).reset_index(drop=True) for name, table in tables.items()}
    pd.testing.assert_frame_equal(build(tables), build(shuffled))


def test_missing_funding_and_open_interest_tables_are_tolerated(tmp_path, market):
    cfg = _cfg(tmp_path)
    panel = build_panel_from_tables(market["klines"], None, None, market["reference"], cfg)
    assert (panel.dataset("with_oi")[["funding_level_cs", "oi_change_cs"]] == 0.0).all().all()  # valeur neutre


def test_the_research_panel_never_reads_the_holdout(tmp_path):
    cfg = make_cfg(
        tmp_path, universe__top_n=12, universe__min_size=5, universe__allowed_contract_types=[],
        universe__allowed_underlying_types=[], validation__research_start="2025-08-01",
        features__open_interest_start="2025-08-15",
    )  # fmt: skip
    market = synthetic_market(n_days=300, start="2025-05-01")  # déborde largement sur le holdout (2025-11-01)
    store = Store(cfg)
    store.write("klines_1d", market["klines"])
    store.write("funding", market["funding"])
    store.write("open_interest_1d", market["open_interest"])

    holdout = pd.Timestamp(cfg.validation.holdout_start)
    assert all(table["date" if name != "funding" else "funding_time"].max() < holdout for name, table in load_tables(cfg).items())
    research = build_panel(cfg).data
    assert research.index.get_level_values("date").max() == holdout - pd.Timedelta(days=1)

    everything = build_panel(cfg, include_holdout=True).data
    assert everything.index.get_level_values("date").max() > holdout
    # Les jours de recherche sont identiques, que le holdout ait été lu ou non.
    pd.testing.assert_frame_equal(research, everything[everything.index.get_level_values("date") < holdout])


def test_real_research_data_has_no_lookahead():
    """Même expérience sur les vraies données de recherche, si elles sont présentes sur cette machine."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    if not Store(cfg).exists("klines_1d"):
        pytest.skip("données réelles absentes : lancer `quantcrypto download`")
    tables = load_tables(cfg)  # holdout exclu
    from quantcrypto.data.reference import load_reference

    reference = load_reference(cfg)
    cutoffs = [pd.Timestamp("2022-06-14"), pd.Timestamp("2024-03-05")]
    report = check_no_lookahead(_builder(cfg, reference), tables, cutoffs)
    assert report["ok"].all(), report.to_string()
    assert truncate(tables, cutoffs[0])["klines"]["date"].max() == cutoffs[0]
