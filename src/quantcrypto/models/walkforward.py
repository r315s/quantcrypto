"""Validation walk-forward : on avance dans le temps, et le modèle ne voit jamais ce qui vient après.

Le premier jour de chaque mois, le modèle est réentraîné avec tout ce qui est connu ce
jour-là, puis il sert pendant ce mois seulement. Les prévisions mises bout à bout sont « hors
échantillon » : chacune a été faite par un modèle qui ignorait la suite.

Deux précautions, parce que la cible est un rendement sur plusieurs jours :

  * **Purge.** La cible du jour J n'est connue que `horizon + 1` jours plus tard. On retire de
    l'entraînement tous les jours dont la cible n'était pas encore connue à la date de
    l'entraînement. Sinon le modèle apprendrait avec des rendements du mois qu'il doit prévoir.
  * **Embargo.** Une marge de quelques jours de plus, par prudence.

Les réglages du modèle sont choisis de la même façon, à l'intérieur de la seule période
d'entraînement : ses derniers jours servent de validation, séparés du reste par le même écart.

Une vérification est faite à chaque entraînement et arrête tout si elle échoue : aucune cible
utilisée n'était inconnue à la date de l'entraînement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """Un réentraînement : ce sur quoi le modèle apprend, et les jours qu'il prévoit."""

    fit_date: pd.Timestamp  # le modèle est entraîné ce jour-là à 00:00 UTC
    train_start: pd.Timestamp
    train_end: pd.Timestamp  # dernier jour de signal utilisé pour apprendre
    test_start: pd.Timestamp  # jours de signal prévus par ce modèle
    test_end: pd.Timestamp


@dataclass(frozen=True)
class WalkForward:
    predictions: pd.Series  # index (date, symbol) : les prévisions hors échantillon
    folds: pd.DataFrame  # une ligne par réentraînement : dates, tailles, réglage retenu, IC de validation
    importance: pd.DataFrame  # une ligne par réentraînement, une colonne par feature


def gap_days(horizon: int, embargo_days: int) -> int:
    """Jours entre le dernier jour d'entraînement et le premier jour prévu : purge (horizon + 2) plus embargo.

    Purge : la cible du jour J est connue à J + horizon + 1 jours, un peu après minuit. Pour
    qu'elle soit connue avant le début du jour du réentraînement, il faut J <= date - (horizon + 2).
    """
    return horizon + 2 + embargo_days


def monthly_folds(
    train_start: pd.Timestamp, last_day: pd.Timestamp, horizon: int, embargo_days: int, min_train_days: int
) -> list[Fold]:
    """Un réentraînement au premier jour de chaque mois, dès qu'il y a `min_train_days` jours pour apprendre."""
    train_start, last_day = pd.Timestamp(train_start), pd.Timestamp(last_day)
    gap = gap_days(horizon, embargo_days)
    folds = []
    month = (train_start + pd.offsets.MonthBegin(1)).normalize()
    while month <= last_day:
        train_end = month - pd.Timedelta(days=gap)
        following = month + pd.offsets.MonthBegin(1)
        if (train_end - train_start).days + 1 >= min_train_days:
            folds.append(Fold(month, train_start, train_end, month, min(following - pd.Timedelta(days=1), last_day)))
        month = following
    return folds


def daily_rank_ic(prediction: np.ndarray, target: np.ndarray, dates: np.ndarray) -> pd.Series:
    """IC de chaque jour, sur des données « en long » : corrélation de rang entre prévision et cible."""
    frame = pd.DataFrame({"date": dates, "p": prediction, "y": target}).dropna()
    if frame.empty:
        return pd.Series(dtype=float)
    ranks = frame.groupby("date")[["p", "y"]].rank()
    ranks = ranks - ranks.groupby(frame["date"]).transform("mean")
    sums = pd.DataFrame({"py": ranks["p"] * ranks["y"], "pp": ranks["p"] ** 2, "yy": ranks["y"] ** 2}).groupby(frame["date"]).sum()
    denominator = np.sqrt(sums["pp"] * sums["yy"])
    return sums["py"] / denominator.where(denominator > 0)


def walk_forward(
    features: pd.DataFrame,
    target: pd.Series,
    label_known_at: pd.Series,
    folds: list[Fold],
    estimator,
    validation_days: int,
    gap: int,
    embargo_days: int,
) -> WalkForward:
    """Entraîne et prévoit, mois après mois.

    `features` : index (date, symbol), trié par date ; `target` : même index, vide quand la
    cible est inconnue ; `label_known_at` : pour chaque jour de signal, l'instant où sa cible
    est connue (voir `targets.known_at`).
    """
    if not features.index.equals(target.index):
        raise ValueError("features et cible doivent porter le même index")
    days = features.index.get_level_values("date")
    if not days.is_monotonic_increasing:
        raise ValueError("les lignes doivent être triées par date")
    columns = list(features.columns)
    x = features.to_numpy(dtype=float)
    y = target.to_numpy(dtype=float)
    day_values = days.to_numpy()
    labelled = ~np.isnan(y)
    known = label_known_at.reindex(days).to_numpy()

    def rows(first: pd.Timestamp, last: pd.Timestamp, need_label: bool) -> np.ndarray:
        inside = (day_values >= np.datetime64(first)) & (day_values <= np.datetime64(last))
        return inside & labelled if need_label else inside

    predictions, summaries, importances = [], [], {}
    for fold in folds:
        train = rows(fold.train_start, fold.train_end, need_label=True)
        test = rows(fold.test_start, fold.test_end, need_label=False)
        if not train.any() or not test.any():
            continue
        # Garde-fou : aucune cible d'entraînement n'était inconnue le jour du réentraînement, embargo compris.
        latest = pd.Timestamp(known[train].max())
        if latest > fold.fit_date - pd.Timedelta(days=embargo_days):
            raise AssertionError(
                f"fuite : le modèle du {fold.fit_date.date()} utiliserait une cible connue seulement le {latest}"
            )

        validation_end = fold.train_end
        validation_start = validation_end - pd.Timedelta(days=validation_days - 1)
        inner_end = validation_start - pd.Timedelta(days=gap)
        inner = rows(fold.train_start, inner_end, need_label=True)
        validation = rows(validation_start, validation_end, need_label=True)
        if not inner.any() or not validation.any():
            raise ValueError(f"période d'entraînement trop courte pour choisir les réglages du modèle du {fold.fit_date.date()}")
        if pd.Timestamp(known[inner].max()) > validation_start - pd.Timedelta(days=embargo_days):
            raise AssertionError(f"fuite dans le choix des réglages du modèle du {fold.fit_date.date()}")

        # Choix du réglage : meilleur IC moyen sur la validation ; à égalité, le premier de la grille (le plus régularisé).
        scores = [
            float(daily_rank_ic(predicted, y[validation], day_values[validation]).mean())
            for predicted in estimator.validate(x[inner], y[inner], x[validation], columns)
        ]
        best = int(np.nanargmax(scores)) if not all(np.isnan(scores)) else 0
        chosen = estimator.grid[best]

        model = estimator.fit(x[train], y[train], chosen, columns)
        predictions.append(pd.Series(estimator.predict(model, x[test]), index=features.index[test]))
        importances[fold.fit_date] = estimator.importance(model, columns)
        summaries.append(
            {
                "fit_date": fold.fit_date, "train_start": fold.train_start, "train_end": fold.train_end,
                "test_start": fold.test_start, "test_end": fold.test_end,
                "n_train": int(train.sum()), "n_test": int(test.sum()),
                "n_inner": int(inner.sum()), "n_validation": int(validation.sum()),
                **{f"chosen_{key}": value for key, value in chosen.items()},
                "validation_ic": scores[best],
                "validation_ic_by_setting": [round(score, 6) for score in scores],
            }
        )  # fmt: skip

    if not predictions:
        raise ValueError("aucun réentraînement possible : pas assez de données")
    return WalkForward(
        predictions=pd.concat(predictions).rename("prediction"),
        folds=pd.DataFrame(summaries),
        importance=pd.DataFrame(importances).T.rename_axis("fit_date"),
    )
