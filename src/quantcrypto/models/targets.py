"""La cible des modèles : le rang du rendement futur parmi les contrats du même jour.

On ne demande pas au modèle de prévoir un rendement (« ce contrat fera +3 % »), ce qui est
presque impossible, mais un classement (« ce contrat fera mieux que la plupart des autres »).
C'est exactement ce dont un portefeuille long/short a besoin, et c'est beaucoup moins sensible
aux rendements extrêmes : une envolée de +300 % ne pèse pas plus qu'un simple « premier de la
journée ».

Le rendement classé est celui que le backtest pourrait encaisser : position prise à
l'exécution qui suit le signal, tenue `horizon` jours, pénalité de radiation comprise.
"""

from __future__ import annotations

import pandas as pd

from quantcrypto.backtest.labels import forward_returns
from quantcrypto.backtest.market import Market


def rank_target(market: Market, member: pd.DataFrame, horizon: int, delisting_penalty: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (cible, rendement futur), en tableaux jour x contrat indexés par le jour du signal.

    La cible va de -0,5 (le pire rendement du jour parmi les membres de l'univers) à +0,5 (le
    meilleur). Elle est vide hors de l'univers, et quand le rendement n'est pas encore connu.
    """
    inside = forward_returns(market, horizon, delisting_penalty).where(member)
    count = inside.notna().sum(axis=1)
    rank = inside.rank(axis=1, method="average")
    target = rank.sub(1).div((count - 1).where(count > 1), axis=0) - 0.5
    return target, inside


def known_at(days: pd.DatetimeIndex, horizon: int, delay_hours: int) -> pd.Series:
    """Instant où la cible de chaque jour de signal est entièrement connue.

    La position est prise à J + 1 et rendue `horizon` jours plus tard, à l'heure d'exécution :
    la cible du jour J n'existe donc qu'à J + 1 + horizon jours + `delay_hours` heures. Avant
    cet instant, s'en servir pour entraîner un modèle serait lire l'avenir.
    """
    return pd.Series(days + pd.Timedelta(days=horizon + 1, hours=delay_hours), index=days)
