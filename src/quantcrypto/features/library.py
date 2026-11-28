"""Formules élémentaires des features, sur des tableaux « larges » :
une ligne par jour, une colonne par contrat.

Conventions communes à toutes les fonctions :
  * l'index est un calendrier journalier COMPLET, sans jour sauté. Un jour où le contrat
    n'a pas coté contient une valeur manquante ;
  * la valeur de la ligne J n'utilise que les lignes J et antérieures (jamais le futur) ;
  * une fenêtre qui contient une valeur manquante donne une valeur manquante. On ne calcule
    donc jamais rien à cheval sur un trou : un contrat radié puis recoté à une autre échelle
    de prix repart de zéro.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365  # le marché crypto ne ferme jamais


def check_calendar(frame: pd.DataFrame | pd.Series) -> None:
    """Refuse un index qui n'est pas un calendrier journalier complet et croissant."""
    index = frame.index
    if len(index) > 1 and not (index[1:] - index[:-1] == pd.Timedelta(days=1)).all():
        raise ValueError("l'index doit être un calendrier journalier complet (un jour par ligne, sans trou)")


def log_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Rendement logarithmique du jour J : ln(clôture J / clôture J-1).

    Manquant si la veille manque. Comme le calendrier est complet, « la veille » est
    toujours le jour précédent du calendrier, jamais la dernière cotation connue.
    """
    check_calendar(close)
    return np.log(close).diff()


def trailing_mean(values: pd.DataFrame, window: int) -> pd.DataFrame:
    """Moyenne des `window` derniers jours, jour J compris."""
    return values.rolling(window, min_periods=window).mean()


def trailing_return(returns: pd.DataFrame, window: int, skip: int = 0) -> pd.DataFrame:
    """Rendement cumulé sur `window` jours, en laissant de côté les `skip` jours les plus récents."""
    return returns.shift(skip).rolling(window, min_periods=window).sum()


def realized_volatility(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    """Écart-type des rendements journaliers sur `window` jours, ramené à l'année."""
    return returns.rolling(window, min_periods=window).std() * np.sqrt(DAYS_PER_YEAR)


def volume_shock(quote_volume: pd.DataFrame, long_window: int) -> pd.DataFrame:
    """Volume du jour J rapporté à la moyenne des `long_window` jours PRÉCÉDENTS (logarithme)."""
    return np.log(quote_volume / trailing_mean(quote_volume.shift(1), long_window))


def volume_trend(quote_volume: pd.DataFrame, short_window: int, long_window: int) -> pd.DataFrame:
    """Volume moyen récent rapporté au volume moyen de plus long terme (logarithme)."""
    return np.log(trailing_mean(quote_volume, short_window) / trailing_mean(quote_volume, long_window))


def funding_change(daily_funding: pd.DataFrame, window: int) -> pd.DataFrame:
    """Niveau moyen du funding sur `window` jours, moins ce même niveau `window` jours plus tôt."""
    level = trailing_mean(daily_funding, window)
    return level - level.shift(window)


def open_interest_change(open_interest: pd.DataFrame, traded: pd.DataFrame, window: int) -> pd.DataFrame:
    """Variation de l'open interest sur `window` jours : ln(OI J / OI J-window).

    Calculée seulement si le contrat a coté sans interruption sur toute la fenêtre.
    L'open interest est compté en unités de l'actif, pour ne pas mesurer la hausse du prix.
    """
    positive = open_interest.where(open_interest > 0)
    span = window + 1
    continuous = traded.astype(float).rolling(span, min_periods=span).sum() == span
    return np.log(positive / positive.shift(window)).where(continuous)


def cross_sectional_rank(values: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """Rang de chaque contrat parmi les membres de l'univers DU MÊME JOUR, ramené à [-0,5 ; +0,5].

    Le plus petit vaut -0,5, le plus grand +0,5. Un membre sans valeur reçoit 0, le milieu :
    « pas d'information ». Hors de l'univers, le résultat est manquant.
    """
    inside = values.where(member)
    count = inside.notna().sum(axis=1)
    rank = inside.rank(axis=1, method="average")
    scaled = rank.sub(1).div((count - 1).where(count > 1), axis=0) - 0.5
    return scaled.fillna(0.0).where(member)


def cross_sectional_zscore(values: pd.DataFrame, member: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Écart à la moyenne des membres du même jour, en écarts-types, borné à ±`clip`."""
    inside = values.where(member)
    centered = inside.sub(inside.mean(axis=1), axis=0)
    scale = inside.std(axis=1)
    scored = centered.div(scale.where(scale > 0), axis=0).clip(-clip, clip)
    return scored.fillna(0.0).where(member)
