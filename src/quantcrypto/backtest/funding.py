"""Coût de funding d'une position tenue un jour.

Rappel : sur un contrat perpétuel, les acheteurs (longs) versent périodiquement aux vendeurs
(shorts) le taux de funding multiplié par la valeur de la position, ou l'inverse si le taux
est négatif. La cadence dépend du contrat et de l'époque : toutes les 8 heures à l'origine,
souvent toutes les 4 heures depuis 2024, parfois toutes les heures. On ne suppose donc
jamais « trois paiements par jour » : on additionne les paiements RÉELS tombés pendant la
détention.

Horaires. Le signal du jour J est calculé à J + 1 00:00 UTC et exécuté `delay_hours` heures
plus tard. Une position prise le jour D est donc tenue de D 00:00 + délai à D + 1 00:00 + délai.
Elle règle tous les paiements tombés dans l'intervalle ]entrée, sortie] :
  * un paiement qui tombe exactement à l'instant de la sortie est dû par celui qui sort,
    puisqu'il détenait encore la position à cet instant ;
  * par symétrie, un paiement à l'instant exact de l'entrée n'est pas dû par celui qui entre.
Chaque paiement est ainsi compté une fois et une seule d'un jour de détention au suivant.
"""

from __future__ import annotations

import pandas as pd


def funding_by_holding_day(
    funding: pd.DataFrame, dates: pd.DatetimeIndex, symbols: pd.Index, delay_hours: int
) -> pd.DataFrame:
    """Somme des taux de funding réglés par une position tenue pendant le jour de détention D.

    Ligne D, colonne contrat : somme des taux des paiements tombés dans
    ]D 00:00 + délai, D + 1 00:00 + délai]. Zéro s'il n'y en a eu aucun.
    Un taux positif est un coût pour une position longue et un gain pour une position short.
    """
    if not 0 <= delay_hours <= 23:
        raise ValueError("delay_hours doit être compris entre 0 et 23")
    # Les paiements tombent à l'heure ronde, à quelques millisecondes près. On recule d'une minute
    # avant d'arrondir au jour : le paiement de l'instant exact de l'entrée bascule ainsi dans le
    # jour de détention précédent, celui de la position qui sort.
    shifted = funding["funding_time"].dt.round("min") - pd.Timedelta(hours=delay_hours, minutes=1)
    day = shifted.dt.floor("D").rename("date")
    paid = funding.groupby([day, funding["symbol"]])["funding_rate"].sum().unstack("symbol")
    return paid.reindex(index=dates, columns=symbols).fillna(0.0)
