"""Analyses de la phase 4 : IC hors échantillon, stabilité des modèles, concentration des gains."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcrypto.backtest.engine import BacktestResult
from quantcrypto.backtest.ic import daily_rank_ic
from quantcrypto.backtest.market import Market
from quantcrypto.backtest.metrics import newey_west_tstat

MIN_YEAR_DAYS = 60  # une « année » plus courte ne dit rien


def out_of_sample_ic(score: pd.DataFrame, future_return: pd.DataFrame, member: pd.DataFrame, horizon: int) -> dict:
    """IC hors échantillon d'un score : classe-t-il les contrats dans l'ordre de leur rendement futur ?

    `score` : jour x contrat, vide les jours où le modèle n'a rien prévu. La significativité
    tient compte du recouvrement : deux rendements à 7 jours pris à un jour d'écart partagent
    6 jours, ils ne sont pas indépendants.
    """
    ic = daily_rank_ic(score, future_return, member).dropna()
    stats = newey_west_tstat(ic, lags=horizon - 1)
    yearly = []
    for year, part in ic.groupby(ic.index.year):
        if len(part) < MIN_YEAR_DAYS:
            continue
        year_stats = newey_west_tstat(part, lags=horizon - 1)
        yearly.append({"year": int(year), "mean_ic": year_stats["mean"], "t_stat": year_stats["t_stat"], "n_days": int(year_stats["n"])})
    return {
        "mean_ic": stats["mean"],
        "t_stat": stats["t_stat"],
        "p_value": stats["p_value"],
        "n_days": int(stats["n"]),
        "positive_share": float((ic > 0).mean()) if len(ic) else float("nan"),
        "by_year": pd.DataFrame(yearly, columns=["year", "mean_ic", "t_stat", "n_days"]),
        "daily": ic,
    }


def importance_stability(importance: pd.DataFrame) -> dict:
    """Le modèle s'appuie-t-il sur les mêmes features d'un réentraînement à l'autre ?

    `importance` : une ligne par réentraînement, une colonne par feature (poids de la ridge,
    part du gain pour LightGBM). Un modèle qui change d'avis chaque mois sur ce qui compte
    a surtout appris du bruit.

    * `table` : par feature, la part moyenne d'importance (en valeur absolue, total 1), sa
      dispersion, la fréquence à laquelle elle figure dans les trois premières, et, pour une
      ridge, la part des réentraînements où son poids est positif ;
    * `rank_correlation` : ressemblance moyenne du classement des features entre deux
      réentraînements consécutifs (1 = même classement, 0 = aucun rapport).
    """
    magnitude = importance.abs()
    share = magnitude.div(magnitude.sum(axis=1).replace(0.0, np.nan), axis=0)
    ranks = share.rank(axis=1, ascending=False)
    table = pd.DataFrame(
        {
            "mean_share": share.mean(),
            "std_share": share.std(),
            "top3_share": (ranks <= 3).mean(),
            "positive_share": (importance > 0).mean(),
            "mean_value": importance.mean(),
        }
    ).sort_values("mean_share", ascending=False)
    consecutive = [
        float(share.iloc[i].rank().corr(share.iloc[i + 1].rank())) for i in range(len(share) - 1)
    ]  # corrélation de rang entre un réentraînement et le suivant
    first_last = float(share.iloc[0].rank().corr(share.iloc[-1].rank())) if len(share) > 1 else float("nan")
    return {
        "table": table.rename_axis("feature").reset_index(),
        "rank_correlation": float(np.nanmean(consecutive)) if consecutive else float("nan"),
        "first_last_correlation": first_last,
        "n_fits": int(len(share)),
        "by_year": share.groupby(share.index.year).mean().T,
    }


def contract_attribution(result: BacktestResult, market: Market) -> pd.Series:
    """Ce que chaque contrat a rapporté sur toute la période, prix et funding réunis, en points de capital.

    Somme, jour après jour, du poids détenu multiplié par (rendement du prix moins funding
    payé). Les frais et le slippage ne sont pas répartis par contrat.
    """
    weights = result.weights
    returns = market.holding_return.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    funding = market.funding.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    return (weights * (returns - funding)).sum().sort_values(ascending=False)


def concentration(result: BacktestResult, market: Market, n_top: int = 10) -> dict:
    """Part du gain venant des `n_top` contrats qui ont le plus rapporté.

    Au-dessus de 100 % : sans ces contrats, la stratégie aurait perdu de l'argent.
    """
    by_contract = contract_attribution(result, market)
    held = by_contract[result.weights.abs().sum() > 0]
    total = float(held.sum())
    top = held.head(n_top)
    return {
        "total": total,
        "top_sum": float(top.sum()),
        "top_share": float(top.sum() / total) if total > 1e-9 else float("nan"),  # sans gain, pas de part à calculer
        "best_contract": str(top.index[0]) if len(top) else "",
        "best_contribution": float(top.iloc[0]) if len(top) else float("nan"),
        "worst_contract": str(held.index[-1]) if len(held) else "",
        "worst_contribution": float(held.iloc[-1]) if len(held) else float("nan"),
        "n_contracts": int(len(held)),
    }
