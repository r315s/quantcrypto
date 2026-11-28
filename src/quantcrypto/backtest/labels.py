"""Cibles : le rendement futur qu'un signal cherche à prévoir.

La cible du jour J à l'horizon h est le rendement d'une position prise à l'instant
d'exécution qui suit le signal, T(J + 1), et tenue h jours, jusqu'à T(J + 1 + h). C'est
exactement ce que le backtest pourrait encaisser : même prix d'entrée, même prix de sortie.

Frontière des données. Une cible dont l'horizon déborde de la dernière date disponible n'a
pas de valeur. Pendant la recherche, les données s'arrêtent la veille du holdout : les
cibles des derniers jours sont donc vides, d'autant plus tôt que l'horizon est long. Aucune
cible n'utilise un prix du holdout.

Radiation en cours de route : la position sort au dernier prix connu, pénalité déduite, et
ne rapporte plus rien ensuite. La cible existe donc, et elle est mauvaise. Écarter ces cas
reviendrait à effacer les contrats qui finissent mal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcrypto.backtest.market import Market


def forward_returns(market: Market, horizon: int, delisting_penalty: float) -> pd.DataFrame:
    """Rendement d'une position prise à T(J + 1) et tenue `horizon` jours, indexé par le jour du signal J."""
    if horizon < 1:
        raise ValueError("l'horizon doit valoir au moins un jour")
    daily = market.holding_return - delisting_penalty * market.delisted.astype(float)
    entry_possible = market.price.shift(-1).notna()  # il faut un prix d'exécution à T(J + 1)

    growth = pd.DataFrame(1.0, index=market.dates, columns=market.symbols)
    alive = entry_possible.copy()
    known = entry_possible.copy()  # devient faux dès qu'il manque un rendement à une position encore ouverte
    for step in range(1, horizon + 1):
        step_return = daily.shift(-step)
        step_delisted = market.delisted.shift(-step, fill_value=False).astype(bool)
        known &= ~alive | step_return.notna()
        growth *= 1.0 + step_return.where(alive, 0.0).fillna(0.0)
        alive &= ~step_delisted
    return (growth - 1.0).where(known)


def relative(labels: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    """Rendement futur moins la moyenne de l'univers du même jour (ce que cherche à prévoir un classement)."""
    inside = labels.where(member.reindex(index=labels.index, columns=labels.columns, fill_value=False))
    return inside.sub(inside.mean(axis=1), axis=0)


def last_label_day(market: Market, horizon: int) -> pd.Timestamp:
    """Dernier jour de signal dont la cible à cet horizon tient entièrement dans les données."""
    return market.dates[-1] - pd.Timedelta(days=horizon + 1)


def nan_share(labels: pd.DataFrame) -> float:
    return float(np.isnan(labels.to_numpy()).mean())
