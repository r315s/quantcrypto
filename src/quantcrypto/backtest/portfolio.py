"""Du signal aux poids du portefeuille.

Un « score » est un tableau jour x contrat : plus il est élevé, plus on veut détenir le
contrat. Il n'a de valeur que pour les membres de l'univers du jour. Les poids sont exprimés
en fraction du capital : +0,10 = position acheteuse de 10 % du capital, -0,10 = vendeuse.

Tous les tableaux de ce module sont indexés par le jour du SIGNAL. Le décalage vers le jour
de détention (le lendemain) est fait une seule fois, par `to_holding_days`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _inverse_volatility(
    selected: pd.DataFrame, volatility: pd.DataFrame, total: float, max_weight: float | None = None
) -> pd.DataFrame:
    """Poids proportionnels à 1 / volatilité parmi les contrats choisis ; leur somme vaut `total` chaque jour.

    Avec `max_weight`, aucun poids ne dépasse ce plafond : ce qui dépasse est redistribué aux
    autres contrats du groupe, toujours en proportion de 1 / volatilité, et ainsi de suite tant
    qu'un poids dépasse. Si le groupe est trop petit pour absorber `total` sous le plafond
    (4 contrats plafonnés à 10 % ne peuvent pas porter 50 %), le reste n'est pas investi.
    """
    inverse = (1.0 / volatility).where(selected & (volatility > 0))
    weights = inverse.div(inverse.sum(axis=1), axis=0).mul(total)
    if max_weight is None:
        return weights.fillna(0.0)
    capped = pd.DataFrame(False, index=weights.index, columns=weights.columns)
    for _ in range(weights.shape[1]):
        over = weights > max_weight * (1 + 1e-12)
        if not over.to_numpy().any():
            break
        capped |= over
        remaining = (total - max_weight * capped.sum(axis=1)).clip(lower=0.0)
        free = inverse.where(~capped)
        weights = free.div(free.sum(axis=1), axis=0).mul(remaining, axis=0).where(~capped, max_weight)
    return weights.fillna(0.0)


def quantile_weights(
    score: pd.DataFrame, volatility: pd.DataFrame, quantile: float, long_short: bool, max_weight: float | None = None
) -> pd.DataFrame:
    """Portefeuille des groupes extrêmes, pondéré par l'inverse de la volatilité.

    * `long_short=True` : on achète le groupe du haut pour 50 % du capital et on vend à
      découvert le groupe du bas pour 50 %. Achats et ventes se compensent : le portefeuille
      ne dépend pas, en première approximation, de la direction du marché.
    * `long_short=False` : on achète seulement le groupe du haut, pour 100 % du capital.

    Chaque groupe contient la part `quantile` des contrats notés du jour (au moins un).
    Pondérer par l'inverse de la volatilité donne à chaque position à peu près le même risque.
    Mais un contrat très calme recevrait alors un poids énorme : `max_weight` plafonne le poids
    d'un contrat, en fraction du capital (0,10 = 10 %).
    """
    volatility = volatility.reindex(index=score.index, columns=score.columns)
    count = score.notna().sum(axis=1)
    size = np.maximum(np.floor(count * quantile), 1.0)
    # method="first" : à score égal, l'ordre alphabétique départage, donc le résultat est reproductible.
    from_top = score.rank(axis=1, ascending=False, method="first")
    from_bottom = score.rank(axis=1, ascending=True, method="first")
    # Pas assez de contrats notés pour former les groupes sans qu'ils se recouvrent : pas de position ce jour-là.
    size = size.where(count >= (2 * size if long_short else size), 0.0)
    top = from_top.le(size, axis=0)
    if not long_short:
        return _inverse_volatility(top, volatility, 1.0, max_weight)
    bottom = from_bottom.le(size, axis=0)
    return _inverse_volatility(top, volatility, 0.5, max_weight) - _inverse_volatility(bottom, volatility, 0.5, max_weight)


def tranche_average(targets_by_holding_day: pd.DataFrame, holding_days: int) -> pd.DataFrame:
    """Portefeuille visé net quand chaque position est tenue `holding_days` jours.

    Le capital est partagé en `holding_days` tranches ; chaque jour, l'une d'elles adopte le
    portefeuille du jour et le garde `holding_days` jours. Additionnées, les tranches visent la
    moyenne des `holding_days` derniers portefeuilles quotidiens. Les premiers jours, les
    tranches qui n'ont pas encore commencé restent en liquidités.
    """
    if holding_days < 1:
        raise ValueError("holding_days doit valoir au moins 1")
    if holding_days == 1:
        return targets_by_holding_day
    return targets_by_holding_day.rolling(holding_days, min_periods=1).sum() / holding_days


def equal_weights(member: pd.DataFrame) -> pd.DataFrame:
    """Tous les membres de l'univers à parts égales, à l'achat (référence « équipondérée »)."""
    member = member.astype(float)
    return member.div(member.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)


def single_asset(symbol: str, like: pd.DataFrame) -> pd.DataFrame:
    """100 % du capital dans un seul contrat (référence « acheter BTC et ne plus y toucher »)."""
    if symbol not in like.columns:
        raise ValueError(f"contrat absent : {symbol}")
    weights = pd.DataFrame(0.0, index=like.index, columns=like.columns)
    weights[symbol] = 1.0
    return weights


def to_holding_days(weights_by_signal_day: pd.DataFrame, dates: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    """Poids visés pendant le jour de détention D = poids décidés avec le signal du jour D - 1."""
    aligned = weights_by_signal_day.reindex(index=dates, columns=symbols).fillna(0.0)
    return aligned.shift(1).fillna(0.0)
