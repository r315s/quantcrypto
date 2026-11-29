"""Phase 4 : cible, découpage walk-forward, estimateurs, absence de fuite, statistiques de décision."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantcrypto.backtest.ic import daily_rank_ic as wide_rank_ic
from quantcrypto.backtest.labels import forward_returns
from quantcrypto.backtest.metrics import (
    deflated_sharpe, expected_max_sharpe, performance, probabilistic_sharpe, sharpe_difference_bootstrap, tail_risk,
)  # fmt: skip
from quantcrypto.backtest.engine import simulate
from quantcrypto.models.analysis import concentration, importance_stability, out_of_sample_ic
from quantcrypto.models.estimators import LightGBM, Ridge
from quantcrypto.models.targets import known_at, rank_target
from quantcrypto.models.walkforward import Fold, daily_rank_ic, gap_days, monthly_folds, walk_forward

from conftest import FREE, always, make_cfg, make_market, random_market

HORIZON, EMBARGO = 7, 7


# --------------------------------------------------------------------------------------
# Découpage dans le temps
# --------------------------------------------------------------------------------------


def test_monthly_folds_follow_the_plan():
    assert gap_days(HORIZON, EMBARGO) == 16
    folds = monthly_folds(pd.Timestamp("2020-12-01"), pd.Timestamp("2025-10-31"), HORIZON, EMBARGO, min_train_days=365)
    first, last = folds[0], folds[-1]
    # Un an d'entraînement plus 16 jours d'écart : le premier mois prévu est janvier 2022.
    assert first == Fold(
        pd.Timestamp("2022-01-01"), pd.Timestamp("2020-12-01"), pd.Timestamp("2021-12-16"), pd.Timestamp("2022-01-01"), pd.Timestamp("2022-01-31")
    )
    assert len(folds) == 46 and (last.test_start, last.test_end) == (pd.Timestamp("2025-10-01"), pd.Timestamp("2025-10-31"))
    # La fenêtre d'entraînement s'allonge ; les mois prévus se suivent sans trou ni recouvrement.
    assert all(f.train_start == pd.Timestamp("2020-12-01") for f in folds)
    assert all(b.test_start == a.test_end + pd.Timedelta(days=1) for a, b in zip(folds, folds[1:]))
    assert all((f.test_start - f.train_end).days == 16 for f in folds)

    late = monthly_folds(pd.Timestamp("2022-01-01"), pd.Timestamp("2025-10-31"), HORIZON, EMBARGO, min_train_days=365)
    assert late[0].fit_date == pd.Timestamp("2023-02-01") and len(late) == 33  # entraîné depuis 2022 : premier test en février 2023
    assert monthly_folds(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-10-31"), HORIZON, EMBARGO, 365) == []


def test_a_label_is_known_eight_days_and_one_hour_after_its_signal():
    days = pd.date_range("2024-03-01", periods=3, freq="D")
    assert known_at(days, HORIZON, delay_hours=1).tolist() == [day + pd.Timedelta(days=8, hours=1) for day in days]
    # Le dernier jour d'entraînement d'un modèle du 1er avril (16 jours avant) a une cible connue 7 jours avant : embargo respecté.
    fold = monthly_folds(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-04-30"), HORIZON, EMBARGO, 365)[-1]
    assert fold.fit_date == pd.Timestamp("2024-04-01")
    assert known_at(pd.DatetimeIndex([fold.train_end]), HORIZON, 1).iloc[0] <= fold.fit_date - pd.Timedelta(days=EMBARGO)
    assert known_at(pd.DatetimeIndex([fold.train_end + pd.Timedelta(days=1)]), HORIZON, 1).iloc[0] > fold.fit_date - pd.Timedelta(days=EMBARGO)


def test_rank_target_ranks_the_future_return_inside_the_universe():
    market = random_market(n_days=40, n_assets=12, seed=1)
    member = pd.DataFrame(True, index=market.dates, columns=market.symbols)
    member.iloc[:, -2:] = False  # deux contrats hors de l'univers
    target, future = rank_target(market, member, HORIZON, delisting_penalty=0.05)
    raw = forward_returns(market, HORIZON, 0.05)
    day = market.dates[10]
    inside = raw.loc[day, member.loc[day]]
    assert target.loc[day].min() == -0.5 and target.loc[day].max() == 0.5
    assert target.loc[day].idxmax() == inside.idxmax() and target.loc[day].idxmin() == inside.idxmin()
    assert target.loc[day].dropna().sort_values().index.tolist() == inside.sort_values().index.tolist()
    assert target.iloc[:, -2:].isna().all().all() and future.iloc[:, -2:].isna().all().all()  # rien hors de l'univers
    # Les derniers jours n'ont pas de cible : leur rendement à 7 jours déborde de la fin des données.
    assert target.iloc[-(HORIZON + 1) :].isna().all().all() and target.iloc[-(HORIZON + 2)].notna().any()


# --------------------------------------------------------------------------------------
# Estimateurs
# --------------------------------------------------------------------------------------


def _mcfg(tmp_path, **overrides):
    return make_cfg(tmp_path, **{f"model__{key}": value for key, value in overrides.items()}).model


def test_ridge_recovers_known_weights_and_shrinks_with_the_penalty(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, (5000, 4))
    y = 0.4 * x[:, 0] - 0.2 * x[:, 1] + 0.1 + rng.normal(0, 0.01, 5000)
    ridge = Ridge(_mcfg(tmp_path))
    assert [params["penalty"] for params in ridge.grid] == [1.0, 0.1, 0.01, 0.001]  # du plus prudent au moins prudent
    loose = ridge.fit(x, y, {"penalty": 1e-9})
    assert loose.coefficients.tolist() == pytest.approx([0.4, -0.2, 0.0, 0.0], abs=0.005) and loose.intercept == pytest.approx(0.1, abs=0.001)
    tight = ridge.fit(x, y, {"penalty": 1.0})
    assert np.abs(tight.coefficients).max() < 0.1 * np.abs(loose.coefficients).max()  # forte pénalité : poids écrasés
    assert ridge.predict(loose, x) == pytest.approx(x @ loose.coefficients + loose.intercept)
    predictions = ridge.validate(x[:4000], y[:4000], x[4000:], list("abcd"))
    assert len(predictions) == 4 and all(len(p) == 1000 for p in predictions)
    assert ridge.importance(loose, list("abcd")).round(2).to_dict() == pytest.approx({"a": 0.4, "b": -0.2, "c": 0.0, "d": 0.0}, abs=0.011)


def test_lightgbm_is_reproducible_and_its_shortcut_changes_nothing(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, (6000, 5))
    y = np.where(x[:, 0] > 0, 0.3, -0.3) * (x[:, 1] > 0) + rng.normal(0, 0.2, 6000)  # effet croisé : hors de portée d'une ridge
    model = LightGBM(_mcfg(tmp_path, lgbm_n_estimators=[20, 60], lgbm_min_data_in_leaf=[50, 300]), seed=42)
    assert model.grid == [
        {"min_data_in_leaf": 300, "n_estimators": 20}, {"min_data_in_leaf": 300, "n_estimators": 60},
        {"min_data_in_leaf": 50, "n_estimators": 20}, {"min_data_in_leaf": 50, "n_estimators": 60},
    ]  # fmt: skip
    columns = list("abcde")
    train, held_out = slice(0, 5000), slice(5000, 6000)
    shortcut = model.validate(x[train], y[train], x[held_out], columns)
    for params, predicted in zip(model.grid, shortcut):
        separate = model.predict(model.fit(x[train], y[train], params, columns), x[held_out])
        assert predicted == pytest.approx(separate, abs=1e-12)  # les 20 premiers arbres d'une forêt de 60 = une forêt de 20
    again = model.predict(model.fit(x[train], y[train], model.grid[-1], columns), x[held_out])
    assert again == pytest.approx(shortcut[-1], abs=0)  # même graine, mêmes données : même modèle, au bit près
    importance = model.importance(model.fit(x[train], y[train], model.grid[-1], columns), columns)
    assert importance.sum() == pytest.approx(1.0) and set(importance.nlargest(2).index) == {"a", "b"}
    assert np.corrcoef(shortcut[-1], y[held_out])[0, 1] > 0.3


# --------------------------------------------------------------------------------------
# Walk-forward : il apprend ce qu'il y a à apprendre, et ne voit jamais l'avenir
# --------------------------------------------------------------------------------------


def synthetic_panel(n_days: int = 540, n_names: int = 30, seed: int = 0, signal: float = 1.0) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Features au hasard ; la cible est le rang, dans la journée, de 0,5 x f0 - 0,3 x f1 + bruit."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2021-01-01", periods=n_days, freq="D", name="date")
    index = pd.MultiIndex.from_product([days, [f"S{i:02d}" for i in range(n_names)]], names=["date", "symbol"])
    features = pd.DataFrame(rng.uniform(-0.5, 0.5, (len(index), 5)), index=index, columns=[f"f{i}" for i in range(5)])
    latent = signal * (0.5 * features["f0"] - 0.3 * features["f1"]) + rng.normal(0, 0.3, len(index))
    target = latent.groupby(level="date").rank(pct=True) - 0.5
    last_known = days[-1] - pd.Timedelta(days=HORIZON + 1)
    target[target.index.get_level_values("date") > last_known] = np.nan  # les derniers jours n'ont pas encore de cible
    return features, target.rename("target"), known_at(days, HORIZON, 1)


def run(features, target, known, estimator, folds=None, min_train=200, validation=60):
    days = features.index.get_level_values("date")
    folds = folds or monthly_folds(days.min(), days.max(), HORIZON, EMBARGO, min_train)
    return walk_forward(features, target, known, folds, estimator, validation, gap_days(HORIZON, EMBARGO), EMBARGO)


@pytest.mark.parametrize("family", ["ridge", "lgbm"])
def test_walk_forward_finds_a_planted_signal_and_nothing_in_noise(tmp_path, family):
    mcfg = _mcfg(tmp_path, lgbm_n_estimators=[20, 60], lgbm_min_data_in_leaf=[50, 300])
    estimator = (lambda: Ridge(mcfg)) if family == "ridge" else (lambda: LightGBM(mcfg, seed=42))
    features, target, known = synthetic_panel(signal=1.0)
    result = run(features, target, known, estimator())

    # Les prévisions couvrent exactement les mois testés, une fois chacune.
    # 200 jours d'entraînement au moins, plus 16 jours d'écart : le premier mois prévu est septembre 2021.
    folds = result.folds
    assert folds["fit_date"].min() == pd.Timestamp("2021-09-01") and folds["test_end"].max() == pd.Timestamp("2022-06-24")
    predicted_days = result.predictions.index.get_level_values("date")
    assert predicted_days.min() == pd.Timestamp("2021-09-01") and not result.predictions.index.duplicated().any()
    assert len(result.predictions) == 30 * ((pd.Timestamp("2022-06-24") - pd.Timestamp("2021-09-01")).days + 1)
    assert ((folds["test_start"] - folds["train_end"]).dt.days == 16).all()
    assert (folds["n_train"].diff().dropna() > 0).all()  # la fenêtre d'entraînement s'allonge

    aligned = target.reindex(result.predictions.index)
    ic = daily_rank_ic(result.predictions.to_numpy(), aligned.to_numpy(), predicted_days.to_numpy())
    assert ic.mean() > 0.25  # le signal planté est retrouvé hors échantillon
    top = result.importance.abs().mean().nlargest(2).index
    assert set(top) == {"f0", "f1"}
    if family == "ridge":
        assert (result.importance["f0"] > 0).all() and (result.importance["f1"] < 0).all()  # et dans le bon sens

    # Sans signal, il ne trouve rien.
    features, noise, known = synthetic_panel(signal=0.0, seed=1)
    empty = run(features, noise, known, estimator())
    aligned = noise.reindex(empty.predictions.index)
    blank = daily_rank_ic(empty.predictions.to_numpy(), aligned.to_numpy(), empty.predictions.index.get_level_values("date").to_numpy())
    assert abs(blank.mean()) < 0.03


def test_walk_forward_refuses_a_label_from_the_future(tmp_path):
    features, target, known = synthetic_panel(n_days=400)
    ridge = Ridge(_mcfg(tmp_path))
    late = known + pd.Timedelta(days=1)  # des cibles connues un jour plus tard que prévu : l'écart de 16 jours ne suffit plus
    with pytest.raises(AssertionError, match="fuite"):
        run(features, target, late, ridge)
    with pytest.raises(ValueError, match="même index"):
        run(features, target.iloc[:-1], known, ridge)


@pytest.mark.parametrize("family", ["ridge", "lgbm"])
def test_rewriting_the_future_changes_no_past_prediction(tmp_path, family):
    """Preuve par l'absurde : on réécrit tout ce qui suit une date, et aucune prévision antérieure ne bouge."""
    mcfg = _mcfg(tmp_path, lgbm_n_estimators=[10, 30], lgbm_min_data_in_leaf=[50, 300])
    make = (lambda: Ridge(mcfg)) if family == "ridge" else (lambda: LightGBM(mcfg, seed=42))
    features, target, known = synthetic_panel(n_days=480)
    before = run(features, target, known, make())

    cutoff = pd.Timestamp("2022-01-31")  # fin d'un mois testé
    days = features.index.get_level_values("date")
    rng = np.random.default_rng(99)
    poisoned_features, poisoned_target = features.copy(), target.copy()
    poisoned_features.loc[days > cutoff] = rng.uniform(-0.5, 0.5, ((days > cutoff).sum(), 5))
    # Les cibles des 8 jours précédant la coupure dépendent de prix postérieurs : elles changent aussi.
    affected = days > cutoff - pd.Timedelta(days=HORIZON + 1)
    poisoned_target[affected & poisoned_target.notna().to_numpy()] = rng.uniform(-0.5, 0.5, int((affected & target.notna().to_numpy()).sum()))
    after = run(poisoned_features, poisoned_target, known, make())

    past = before.predictions.index.get_level_values("date") <= cutoff
    pd.testing.assert_series_equal(before.predictions[past], after.predictions[past])
    # Les réglages retenus jusque-là, choisis dans la seule période d'entraînement, n'ont pas bougé non plus.
    kept = before.folds["test_end"] <= cutoff
    chosen = [c for c in before.folds.columns if c.startswith("chosen_")] + ["validation_ic"]
    pd.testing.assert_frame_equal(before.folds.loc[kept, chosen], after.folds.loc[kept, chosen])
    # Mais ce qui suit la coupure a bien changé : l'expérience n'est pas vide de sens.
    assert not np.allclose(before.predictions[~past].to_numpy(), after.predictions[~past].to_numpy())


def test_long_and_wide_rank_ic_agree():
    rng = np.random.default_rng(3)
    days = pd.date_range("2024-01-01", periods=50, freq="D")
    names = [f"S{i:02d}" for i in range(25)]
    score = pd.DataFrame(rng.normal(size=(50, 25)), index=days, columns=names)
    label = pd.DataFrame(rng.normal(size=(50, 25)), index=days, columns=names)
    member = pd.DataFrame(True, index=days, columns=names)
    wide = wide_rank_ic(score, label, member)
    long = daily_rank_ic(score.to_numpy().ravel(), label.to_numpy().ravel(), np.repeat(days.to_numpy(), 25))
    assert long.to_numpy() == pytest.approx(wide.to_numpy())

    result = out_of_sample_ic(label * 2 + 1, label, member, horizon=HORIZON)  # un score parfait
    assert result["mean_ic"] == pytest.approx(1.0) and result["n_days"] == 50 and result["positive_share"] == 1.0
    assert result["by_year"].empty  # 50 jours : pas assez pour un chiffre annuel


# --------------------------------------------------------------------------------------
# Statistiques de décision
# --------------------------------------------------------------------------------------


def test_probabilistic_and_deflated_sharpe():
    # Sharpe journalier de 0,1 sur 1 001 jours, rendements normaux : z = 0,1 x racine(1000) / racine(1 + 0,1² / 2).
    expected = 0.5 * (1 + math.erf(0.1 * math.sqrt(1000) / math.sqrt(1.005) / math.sqrt(2)))
    assert probabilistic_sharpe(0.1, 0.0, 1001, 0.0, 0.0) == pytest.approx(expected)
    assert probabilistic_sharpe(0.1, 0.1, 1001, 0.0, 0.0) == pytest.approx(0.5)  # seuil = Sharpe observé : une chance sur deux
    # Asymétrie négative et queues épaisses rendent le même Sharpe moins sûr.
    assert probabilistic_sharpe(0.1, 0.0, 1001, -2.0, 20.0) < probabilistic_sharpe(0.1, 0.0, 1001, 0.0, 0.0)
    assert math.isnan(probabilistic_sharpe(0.1, 0.0, 1, 0.0, 0.0))

    # Meilleur de 10 essais sans valeur, dispersion 1 : environ 1,57 écart-type.
    assert expected_max_sharpe(10, 1.0) == pytest.approx(1.5746, abs=1e-3)
    assert expected_max_sharpe(1, 1.0) == 0.0 and expected_max_sharpe(100, 1.0) > expected_max_sharpe(10, 1.0)
    assert expected_max_sharpe(10, 4.0) == pytest.approx(2 * expected_max_sharpe(10, 1.0))

    alone = deflated_sharpe(0.06, 1400, -0.5, 8.0, n_trials=1, sharpe_variance=0.001)
    many = deflated_sharpe(0.06, 1400, -0.5, 8.0, n_trials=50, sharpe_variance=0.001)
    assert alone["deflated_sharpe"] == pytest.approx(alone["probabilistic_sharpe"])  # un seul essai : rien à corriger
    assert many["threshold"] > 0 and many["deflated_sharpe"] < alone["deflated_sharpe"]  # 50 essais : la barre monte
    assert many["probabilistic_sharpe"] == pytest.approx(alone["probabilistic_sharpe"])


def test_block_bootstrap_of_a_sharpe_difference():
    rng = np.random.default_rng(0)
    days = pd.date_range("2022-01-01", periods=1200, freq="D")
    base = pd.Series(rng.normal(0.0005, 0.02, 1200), index=days)
    better = base + 0.004  # même risque, nettement plus de rendement
    clear = sharpe_difference_bootstrap(better, base, block_days=20, draws=2000, seed=1)
    assert clear["probability"] == 1.0 and clear["low"] > 0 and clear["difference"] == pytest.approx(
        performance(better)["sharpe"] - performance(base)["sharpe"]
    )
    unrelated = pd.Series(rng.normal(0.0005, 0.02, 1200), index=days)
    unclear = sharpe_difference_bootstrap(unrelated, base, block_days=20, draws=2000, seed=1)
    assert 0.05 < unclear["probability"] < 0.95 and unclear["low"] < 0 < unclear["high"]
    assert sharpe_difference_bootstrap(unrelated, base, 20, 2000, seed=1) == unclear  # même graine, même réponse
    assert math.isnan(sharpe_difference_bootstrap(base.iloc[:30], base.iloc[:30], 20, 100, 1)["probability"])


def test_tail_risk_on_a_known_series():
    days = pd.date_range("2024-01-01", periods=100, freq="D")
    net = pd.Series(0.001, index=days)
    net.iloc[40:45] = -0.02  # cinq mauvais jours de suite
    net.iloc[70] = 0.30  # et une journée exceptionnelle
    tail = tail_risk(net)
    assert tail["worst_day"] == pytest.approx(-0.02) and tail["worst_day_date"] == "2024-02-10"
    assert tail["worst_week"] == pytest.approx(0.98**5 * 1.001**2 - 1)
    assert tail["worst_month"] == pytest.approx(0.98**5 * 1.001**25 - 1)
    assert tail["skew"] > 5  # une énorme journée gagnante : forte asymétrie positive
    # Sans les 5 meilleures journées (dont celle à +30 %), le Sharpe s'effondre ; sans les 5 pires, il s'améliore.
    assert tail["sharpe_without_best"] < 0 < tail["sharpe"] < tail["sharpe_without_worst"]
    assert tail_risk(net.iloc[:8]) == {}


def test_importance_stability_and_concentration():
    months = pd.date_range("2022-01-01", periods=6, freq="MS")
    steady = pd.DataFrame({"a": [0.5] * 6, "b": [-0.3] * 6, "c": [0.2] * 6, "d": [0.01] * 6}, index=months)
    result = importance_stability(steady)
    assert result["rank_correlation"] == pytest.approx(1.0) and result["n_fits"] == 6
    table = result["table"].set_index("feature")
    assert table.index.tolist() == ["a", "b", "c", "d"] and table["mean_share"].sum() == pytest.approx(1.0)
    assert table.loc["a", "mean_share"] == pytest.approx(0.5 / 1.01) and table["std_share"].max() == pytest.approx(0.0, abs=1e-12)
    assert table["top3_share"].tolist() == [1.0, 1.0, 1.0, 0.0] and table.loc["b", "positive_share"] == 0.0

    fickle = steady.copy()
    fickle.iloc[1::2] = fickle.iloc[1::2, ::-1].to_numpy()  # un mois sur deux, le classement s'inverse
    assert importance_stability(fickle)["rank_correlation"] < 0

    # Concentration : à poids égaux, A rapporte +20 points et B en perd 20 ; C n'est jamais détenu.
    market = make_market({"A": [100, 110, 121, 121], "B": [50, 45, 40.5, 40.5], "C": [10, 10, 10, 10]})
    held = simulate(market, always(market, {"A": 1.0, "B": 1.0}), FREE)
    summary = concentration(held, market, n_top=1)
    assert (summary["best_contract"], summary["worst_contract"], summary["n_contracts"]) == ("A", "B", 2)
    assert summary["total"] == pytest.approx(0.0, abs=1e-12) and math.isnan(summary["top_share"])  # gain nul : pas de part à calculer
    # Avec moitié moins de B : +20 et -10. Le gain total (10 points) est inférieur à ce que rapporte A seul : 200 %.
    winner = concentration(simulate(market, always(market, {"A": 1.0, "B": 0.5}), FREE), market, n_top=1)
    assert winner["best_contribution"] == pytest.approx(0.20) and winner["top_share"] == pytest.approx(0.20 / 0.10)
