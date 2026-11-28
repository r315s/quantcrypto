"""Frontière du holdout, Information Coefficient, journal des expériences, étude complète sur le faux marché."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantcrypto.backtest import journal
from quantcrypto.backtest.experiments import run
from quantcrypto.backtest.ic import daily_rank_ic, scan
from quantcrypto.backtest.labels import forward_returns, last_label_day
from quantcrypto.backtest.market import load_market
from quantcrypto.backtest.portfolio import to_holding_days
from quantcrypto.backtest.study import baseline_definitions, member_matrix, portfolio_weights, run_study, score_matrix
from quantcrypto.data.store import Store
from quantcrypto.features.panel import build_panel

from conftest import make_cfg, synthetic_market, synthetic_open_by_hour

HOLDOUT = pd.Timestamp("2025-11-01")


def _cfg(tmp_path):
    """Faux marché de mai 2025 à février 2026 : il déborde largement sur le holdout (2025-11-01)."""
    return make_cfg(
        tmp_path, universe__top_n=20, universe__min_size=5, universe__allowed_contract_types=[],
        universe__allowed_underlying_types=[], validation__research_start="2025-08-01",
        features__open_interest_start="2025-08-15",
    )  # fmt: skip


def _write(cfg, market: dict) -> None:
    store = Store(cfg)
    store.write("klines_1d", market["klines"])
    store.write("funding", market["funding"])
    store.write("open_interest_1d", market["open_interest"])
    store.write("open_by_hour", synthetic_open_by_hour(market["klines"]))


@pytest.fixture
def prepared(tmp_path):
    cfg = _cfg(tmp_path)
    market = synthetic_market(n_days=300, start="2025-05-01")
    _write(cfg, market)
    return cfg, market


# --------------------------------------------------------------------------------------
# Frontière du holdout
# --------------------------------------------------------------------------------------


def test_no_backtest_return_and_no_label_uses_a_holdout_price(prepared):
    cfg, _ = prepared
    panel = build_panel(cfg)
    market = load_market(cfg, panel)

    # Le calendrier de recherche s'arrête la veille du holdout, et le dernier jour n'a pas de rendement.
    assert market.dates.max() == HOLDOUT - pd.Timedelta(days=1)
    assert market.holding_return.iloc[-1].isna().all()
    assert market.last_holding_day == pd.Timestamp("2025-10-30")  # sortie à l'exécution du 31 octobre
    assert not market.delisted.iloc[-1].any()  # la fin des données n'est pas une radiation

    # Les cibles s'arrêtent d'autant plus tôt que l'horizon est long.
    for horizon in cfg.backtest.label_horizons:
        labels = forward_returns(market, horizon, cfg.backtest.delisting_penalty)
        last = labels.dropna(how="all").index.max()
        assert last == last_label_day(market, horizon) == pd.Timestamp("2025-10-31") - pd.Timedelta(days=horizon + 1)


def test_poisoning_the_holdout_changes_nothing(prepared):
    """Preuve par l'absurde : on rend le holdout délirant, et aucun résultat de recherche ne bouge."""
    cfg, market = prepared

    def research_results():
        panel = build_panel(cfg)
        loaded = load_market(cfg, panel)
        labels = {h: forward_returns(loaded, h, cfg.backtest.delisting_penalty) for h in cfg.backtest.label_horizons}
        score = score_matrix(panel, loaded, "mom_30", +1)
        weights = portfolio_weights(cfg, panel, loaded, score, long_short=True)
        experiment = run(cfg, loaded, "mom_30", "baseline", {"signal": "mom_30"}, weights, 1, multipliers=(1.0,))
        return loaded, labels, experiment.results[1.0].daily

    before_market, before_labels, before_daily = research_results()

    poisoned = {name: table.copy() for name, table in market.items()}
    klines = poisoned["klines"]
    late = klines["date"] >= HOLDOUT
    klines.loc[late, ["open", "high", "low", "close", "quote_volume"]] *= 1000.0
    funding = poisoned["funding"]
    funding.loc[funding["funding_time"] >= HOLDOUT, "funding_rate"] = 0.5
    poisoned["open_interest"].loc[poisoned["open_interest"]["date"] >= HOLDOUT, "oi_close"] *= 1000.0
    _write(cfg, poisoned)

    after_market, after_labels, after_daily = research_results()
    pd.testing.assert_frame_equal(before_market.holding_return, after_market.holding_return)
    pd.testing.assert_frame_equal(before_market.funding, after_market.funding)
    for horizon in before_labels:
        pd.testing.assert_frame_equal(before_labels[horizon], after_labels[horizon])
    pd.testing.assert_frame_equal(before_daily, after_daily)
    assert before_daily.index.max() == pd.Timestamp("2025-10-30")


def test_the_final_evaluation_can_read_the_holdout_explicitly(prepared):
    cfg, _ = prepared
    panel = build_panel(cfg, include_holdout=True)
    market = load_market(cfg, panel, include_holdout=True)
    assert market.dates.max() > HOLDOUT
    # Et sur la période commune, les rendements sont les mêmes que ceux vus pendant la recherche.
    research = load_market(cfg, build_panel(cfg))
    common = research.holding_return.index[:-1]
    pd.testing.assert_frame_equal(market.holding_return.loc[common, research.symbols], research.holding_return.loc[common])


def test_execution_follows_the_signal_by_the_configured_delay(prepared):
    cfg, raw = prepared
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    opens = synthetic_open_by_hour(raw["klines"]).set_index(["symbol", "date"])
    day = pd.Timestamp("2025-09-10")
    assert cfg.execution.delay_hours == 1
    assert market.price.loc[day, "A00USDT"] == opens.loc[("A00USDT", day), "h01"]  # le prix de 01:00, pas celui de minuit
    assert market.price.loc[day, "A00USDT"] != opens.loc[("A00USDT", day), "h00"]
    # Volume et volatilité utilisés le jour D : ceux mesurés à la clôture de D - 1.
    assert market.adv.loc[day, "A00USDT"] == panel.universe.adv.loc[day - pd.Timedelta(days=1), "A00USDT"]
    assert market.volatility.loc[day, "A00USDT"] == panel.volatility.loc[day - pd.Timedelta(days=1), "A00USDT"]


# --------------------------------------------------------------------------------------
# Information Coefficient
# --------------------------------------------------------------------------------------


def test_rank_ic_is_one_for_a_perfect_feature_and_zero_for_noise():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=300, freq="D")
    names = [f"S{i:02d}" for i in range(40)]
    label = pd.DataFrame(rng.normal(0, 0.05, (300, 40)), index=dates, columns=names)
    member = pd.DataFrame(True, index=dates, columns=names)

    assert daily_rank_ic(label * 3 + 1, label, member).tolist() == pytest.approx([1.0] * 300)
    assert daily_rank_ic(-label, label, member).tolist() == pytest.approx([-1.0] * 300)
    noise = pd.DataFrame(rng.normal(0, 1, (300, 40)), index=dates, columns=names)
    assert abs(daily_rank_ic(noise, label, member).mean()) < 0.03

    member.iloc[0, 5:] = False  # cinq contrats seulement : pas de classement digne de ce nom
    assert np.isnan(daily_rank_ic(label, label, member).iloc[0])


def test_ic_scan_finds_a_planted_signal_and_nothing_else(prepared):
    cfg, _ = prepared
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    result = scan(panel, market, cfg.backtest.label_horizons, cfg.backtest.delisting_penalty)
    summary = result.summary
    assert len(summary) == 12 * 3 and set(summary["horizon"]) == {1, 3, 7}
    # Le faux marché est une marche au hasard : aucune feature ne doit paraître prédictive.
    assert summary["mean_ic"].abs().max() < 0.08
    assert not summary["bonferroni"].any()
    assert {"feature", "horizon", "year", "mean_ic", "t_stat"} <= set(result.by_year.columns)
    # L'IC de l'open interest ne commence qu'à sa date de départ.
    assert result.daily[("oi_change", 1)].index.min() >= pd.Timestamp("2025-08-15")


# --------------------------------------------------------------------------------------
# Journal des expériences
# --------------------------------------------------------------------------------------


def test_every_backtest_is_written_to_the_journal(prepared):
    cfg, _ = prepared
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    weights = portfolio_weights(cfg, panel, market, score_matrix(panel, market, "mom_7", +1), long_short=True)

    assert journal.count_trials(cfg) == 0
    first = run(cfg, market, "momentum_7", "baseline", {"signal": "mom_7", "side": "long_short"}, weights, 1)
    run(cfg, market, "momentum_7", "baseline", {"signal": "mom_7", "side": "long_short"}, weights, 1)  # relancé à l'identique
    run(cfg, market, "momentum_7", "baseline", {"signal": "mom_7", "side": "long_short"}, weights, 7)  # hebdomadaire
    run(cfg, market, "random", "engine_check", {"signal": "random"}, weights, 1)

    lines = journal.journal_path(cfg).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8  # quatre lancements x deux niveaux de coûts : rien n'est oublié
    entry = json.loads(lines[0])
    assert entry["kind"] == "baseline" and entry["config"] == cfg.fingerprint
    assert entry["costs"]["multiplier"] == 1.0 and json.loads(lines[1])["costs"]["multiplier"] == 2.0
    assert entry["period"]["end"] == "2025-10-30"
    for key in ("sharpe", "sortino", "max_drawdown", "skew", "kurtosis", "daily_mean", "daily_std"):
        assert key in entry["metrics"]["net"]  # ce qu'il faudra pour le Deflated Sharpe Ratio
    assert "beta" in entry["metrics"] and "contributions" in entry["metrics"]
    assert first.entries[1.0]["strategy_key"] == first.entries[2.0]["strategy_key"]
    # Deux stratégies distinctes ont été essayées : le quotidien et l'hebdomadaire. Le contrôle du moteur ne compte pas.
    assert journal.count_trials(cfg) == 2
    table = journal.load(cfg)
    assert len(table) == 8 and "metrics.net.sharpe" in table.columns


def test_costs_only_ever_reduce_the_result(prepared):
    cfg, _ = prepared
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    weights = portfolio_weights(cfg, panel, market, score_matrix(panel, market, "ret_1", -1), long_short=True)
    experiment = run(cfg, market, "reversal_1", "baseline", {"signal": "ret_1"}, weights, 1)
    once, twice = experiment.results[1.0].daily, experiment.results[2.0].daily
    assert twice["net"].mean() < once["net"].mean() < once["gross"].mean() - once["funding"].mean() + 1e-12
    assert (once["fees"] <= 0).all() and (once["slippage"] <= 0).all()
    metrics = experiment.entries[1.0]["metrics"]
    parts = metrics["contributions"]
    assert parts["net"] == pytest.approx(sum(parts[name] for name in ("gross", "fees", "slippage", "funding", "delisting")))
    assert metrics["exposure"]["long"] == pytest.approx(0.5, abs=0.05) and metrics["exposure"]["short"] == pytest.approx(-0.5, abs=0.05)


# --------------------------------------------------------------------------------------
# Étude complète
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """L'étude complète sur le faux marché, lancée une seule fois pour les tests qui la lisent."""
    cfg = _cfg(tmp_path_factory.mktemp("study"))
    _write(cfg, synthetic_market(n_days=300, start="2025-05-01"))
    return run_study(cfg)


def test_full_study_on_the_synthetic_market(study):
    cfg = study.cfg

    names = {experiment.name for experiment in study.baselines}
    assert names == {"momentum_7", "momentum_14", "momentum_30", "momentum_60", "reversal_1", "reversal_3", "funding"}
    assert len(study.baselines) == 7 * 2 * 2  # sept signaux x (long/short, long only) x (quotidien, hebdomadaire)
    assert {experiment.name for experiment in study.benchmarks} == {"btc_buy_and_hold", "universe_equal_weight"}

    # Contrôles du moteur sur ce marché sans structure.
    cheat = study.checks["cheating"][0].entries[1.0]["metrics"]
    assert cheat["gross"]["sharpe"] > 15
    random_sharpes = [e.entries[1.0]["metrics"]["gross"]["sharpe"] for e in study.checks["random"]]
    assert max(abs(s) for s in random_sharpes) < 6  # trois mois de données : bruité, mais sans rapport avec la triche
    assert all(e.entries[1.0]["metrics"]["net"]["daily_mean"] < e.entries[1.0]["metrics"]["gross"]["daily_mean"] for e in study.checks["random"])

    # L'alerte « Sharpe trop beau » désigne exactement les stratégies au-dessus du seuil. Sur trois mois
    # d'un marché au hasard, le Sharpe est si bruité (erreur type proche de 2) que quelques-unes
    # peuvent y figurer : c'est justement ce que l'alerte doit faire remonter.
    threshold = cfg.backtest.suspicious_sharpe
    flagged = {(e.name, e.params["side"], e.entries[1.0]["params"]["rebalance_every"]) for e in study.suspicious()}
    for experiment in study.baselines:
        key = (experiment.name, experiment.params["side"], experiment.entries[1.0]["params"]["rebalance_every"])
        assert (key in flagged) == (experiment.entries[1.0]["metrics"]["net"]["sharpe"] > threshold)
    assert journal.count_trials(cfg) == 28
    assert len(journal.load(cfg)) == (28 + 3 + 11) * 2 + 1  # stratégies, références, contrôles, plus le relevé d'IC
    assert len(study.ic.extremes) == 12 and {"median_spread", "mean_spread", "trimmed_mean_spread"} <= set(study.ic.extremes.columns)

    # Chaque stratégie couvre la même période et ne déborde pas sur le holdout.
    for experiment in study.baselines + study.benchmarks:
        daily = experiment.results[1.0].daily
        assert daily.index.max() == pd.Timestamp("2025-10-30")
        assert daily.index.min() == pd.Timestamp("2025-08-02")  # lendemain du premier signal

    # Rebalancement hebdomadaire : sept tranches, une par jour de la semaine, toutes arrêtées avant le holdout.
    for experiment in study.baselines + study.benchmarks:
        entry = experiment.entries[1.0]
        tranches = experiment.tranches[1.0]
        if entry["params"]["rebalance_every"] == 1:
            assert tranches == [] and "tranches" not in entry["params"] and "tranches" not in entry["metrics"]
            continue
        assert entry["params"]["tranches"] == 7 and len(tranches) == len(entry["metrics"]["tranches"]) == 7
        for number, tranche in enumerate(tranches):
            assert tranche.daily.index.min() == pd.Timestamp("2025-08-02") + pd.Timedelta(days=number)
            assert tranche.daily.index.max() == pd.Timestamp("2025-10-30")
            traded = tranche.daily["turnover"] > 0
            assert not traded.drop(traded.index[::7]).any()  # une tranche ne traite qu'un jour sur sept


def test_backtest_report_is_written_from_the_study(study):
    from quantcrypto.reports.backtest_report import ALL_TRANCHES, console_summary, results_table, tranches_table, write_report, yearly_long

    path = write_report(study)
    page = path.read_text(encoding="utf-8")
    for heading in ("Le moteur fait-il ce qu'il doit", "Information Coefficient", "Stratégies de référence", "pourquoi des tranches", "Hypothèses de coût", "Journal des expériences"):
        assert heading in page
    for name in ("strategies.csv", "yearly.csv", "tranches.csv", "fragility.csv", "ic.csv", "ic_by_year.csv", "ic_extremes.csv", "engine_checks.csv", "daily_returns.csv"):
        assert (path.parent / name).exists()

    # Relire un résultat sans ses meilleures journées ne peut que le dégrader ; le levier part de 1 et dérive.
    from quantcrypto.reports.backtest_report import fragility_table

    fragility = fragility_table([e for e in study.baselines if e.params["side"] == "long_short"])
    assert len(fragility) == 14 and (fragility["without_best"] < fragility["net_sharpe"]).all()
    daily_rebalanced = fragility[fragility["rebalance_every"] == 1]
    assert daily_rebalanced["max_gross_leverage"].to_numpy() == pytest.approx(1.0, abs=1e-9)  # remis à 1 chaque jour
    assert (fragility["largest_position"].abs() <= fragility["max_gross_leverage"]).all()

    table = results_table(study.baselines + study.benchmarks)
    assert len(table) == 28 + 3
    # La décomposition s'additionne, ligne par ligne : avant coûts + frais + slippage + funding + radiations = après coûts.
    parts = table[["gross", "fees", "slippage", "funding", "delisting"]].sum(axis=1)
    assert parts.to_numpy() == pytest.approx(table["net"].to_numpy(), abs=1e-12)
    assert (table["fees"] <= 0).all() and (table["slippage"] <= 0).all() and (table["delisting"] <= 0).all()
    assert (table["max_drawdown"] <= 0).all() and (table["max_drawdown"] >= -1).all()

    # Une ligne par signal ; sept tranches nommées par leur jour de rebalancement, puis le portefeuille entier.
    tranches = tranches_table(study)
    assert tranches.shape == (7, 8) and tranches.columns[0] == "samedi"  # le 2 août 2025 est un samedi
    assert list(tranches.columns[:7]) == ["samedi", "dimanche", "lundi", "mardi", "mercredi", "jeudi", "vendredi"]
    assert tranches.columns[-1] == ALL_TRANCHES and tranches.notna().all().all()
    weekly = table[(table["side"] == "long/short") & (table["rebalance_every"] == 7)].set_index("name")["net_sharpe"]
    assert tranches[ALL_TRANCHES].to_dict() == pytest.approx(weekly.to_dict())

    yearly = yearly_long(study.baselines)
    assert set(yearly["year"]) == {2025} and (yearly["n_days"] == 90).all()

    summary = console_summary(study)
    assert "holdout non lu" in summary and "momentum_30" in summary
    assert ("seuil d'alerte" in summary) or ("ALERTE" in summary)

    # Le rapport ne montre aucune date du holdout, à part sa frontière.
    assert "2025-11-01" in page and "2025-11-02" not in page and "2026-" not in page.replace("généré le 2026-", "")


def test_baseline_definitions_follow_the_config(tmp_path):
    cfg = _cfg(tmp_path)
    table = {b.name: (b.feature, b.sign) for b in baseline_definitions(cfg)}
    assert table["momentum_60"] == ("mom_60", 1)
    assert table["reversal_1"] == ("ret_1", -1)  # on achète ce qui a baissé
    assert table["funding"] == ("funding_level", -1)  # on achète les funding bas


def test_member_matrix_starts_with_the_research_period(prepared):
    cfg, _ = prepared
    panel = build_panel(cfg)
    market = load_market(cfg, panel)
    member = member_matrix(panel, market)
    assert not member.loc[: pd.Timestamp("2025-07-31")].to_numpy().any()
    assert member.loc[pd.Timestamp("2025-08-01")].sum() >= cfg.universe.min_size
    weights = to_holding_days(member.astype(float), market.dates, market.symbols)
    assert weights.loc[pd.Timestamp("2025-08-01")].sum() == 0 and weights.loc[pd.Timestamp("2025-08-02")].sum() > 0
