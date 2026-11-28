"""Information Coefficient (IC) : une feature classe-t-elle les contrats dans le bon ordre ?

Chaque jour, on classe les contrats de l'univers selon la feature, puis selon le rendement
qu'ils ont réellement obtenu ensuite. L'IC du jour est la corrélation entre ces deux
classements : +1 si la feature a tout prévu, 0 si elle n'a rien vu, -1 si elle a tout prévu
à l'envers. En pratique, un IC moyen de 0,02 à 0,05 est déjà un signal sérieux.

Ce qui compte n'est pas l'IC d'un jour, très bruité, mais sa moyenne sur des années, et la
question : cette moyenne est-elle distinguable de zéro ? C'est la « significativité »,
donnée par une statistique t (au-delà de 2 en valeur absolue, le hasard seul devient peu
probable) corrigée du recouvrement des horizons.

Attention aux essais multiples : en regardant 12 features sur 3 horizons, on fait 36 tests.
Au seuil habituel de 5 %, deux d'entre eux paraîtraient « significatifs » par pur hasard.
La colonne `bonferroni` applique le seuil plus sévère qui en tient compte.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcrypto.backtest.labels import forward_returns
from quantcrypto.backtest.market import Market
from quantcrypto.backtest.metrics import newey_west_tstat
from quantcrypto.features.panel import Panel

MIN_NAMES = 10  # en dessous, un classement ne veut rien dire


def daily_rank_ic(feature: pd.DataFrame, label: pd.DataFrame, member: pd.DataFrame) -> pd.Series:
    """IC de chaque jour : corrélation de rang, parmi les membres de l'univers, entre feature et rendement futur."""
    valid = member & feature.notna() & label.notna()
    x = feature.where(valid).rank(axis=1)
    y = label.where(valid).rank(axis=1)
    x = x.sub(x.mean(axis=1), axis=0)
    y = y.sub(y.mean(axis=1), axis=0)
    denominator = np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))
    ic = (x * y).sum(axis=1) / denominator.where(denominator > 0)
    return ic.where(valid.sum(axis=1) >= MIN_NAMES)


@dataclass(frozen=True)
class IcScan:
    summary: pd.DataFrame  # une ligne par (feature, horizon)
    by_year: pd.DataFrame  # une ligne par (feature, horizon, année)
    daily: dict[tuple[str, int], pd.Series]
    extremes: pd.DataFrame  # une ligne par feature : dixième du haut contre dixième du bas, à l'horizon le plus court


def extremes_profile(values: pd.DataFrame, label: pd.DataFrame, member: pd.DataFrame, trim: float = 0.001) -> dict[str, float]:
    """Dixième du haut contre dixième du bas : rendement futur relatif, en médiane et en moyenne.

    L'IC regarde le classement de tous les contrats ; un portefeuille des groupes extrêmes
    encaisse la MOYENNE des rendements de ces groupes. Quand les rendements sont très
    asymétriques, les deux peuvent se contredire : le contrat typique d'un groupe perd, mais
    quelques envolées rendent le groupe gagnant en moyenne. `trim` retire la fraction la plus
    extrême des rendements, pour voir ce qui reste du résultat sans elle.
    """
    valid = member & values.notna() & label.notna()
    inside = label.where(valid)
    excess = inside.sub(inside.mean(axis=1), axis=0).to_numpy()
    raw = inside.to_numpy()
    low, high = np.nanquantile(raw, [trim, 1 - trim])
    trimmed = np.where((raw > low) & (raw < high), excess, np.nan)
    rank = values.where(valid).rank(axis=1, pct=True).to_numpy()
    top, bottom = rank > 0.9, rank <= 0.1
    return {
        "median_spread": float(np.nanmedian(excess[top]) - np.nanmedian(excess[bottom])),
        "mean_spread": float(np.nanmean(excess[top]) - np.nanmean(excess[bottom])),
        "trimmed_mean_spread": float(np.nanmean(trimmed[top]) - np.nanmean(trimmed[bottom])),
    }


def feature_matrix(panel: Panel, name: str, market: Market) -> pd.DataFrame:
    """Valeurs d'une feature (avant normalisation) en tableau jour x contrat, sur la période de recherche."""
    data = panel.data.loc[panel.data.index.get_level_values("date") >= panel.research_start, name]
    return data.unstack("symbol").reindex(index=market.dates, columns=market.symbols)


def scan(panel: Panel, market: Market, horizons: tuple[int, ...], delisting_penalty: float) -> IcScan:
    """IC de chaque feature à chaque horizon : moyenne, significativité, détail par année."""
    member = panel.universe.member.reindex(index=market.dates, columns=market.symbols, fill_value=False).copy()
    member.loc[member.index < panel.research_start] = False
    labels = {horizon: forward_returns(market, horizon, delisting_penalty) for horizon in horizons}
    features = [name for name in panel.raw_features]
    n_tests = len(features) * len(horizons)

    rows, yearly, daily, extremes = [], [], {}, []
    shortest = min(horizons)
    for name in features:
        values = feature_matrix(panel, name, market)
        extremes.append({"feature": name, "horizon": shortest, **extremes_profile(values, labels[shortest], member)})
        for horizon in horizons:
            ic = daily_rank_ic(values, labels[horizon], member).dropna()
            daily[(name, horizon)] = ic
            stats = newey_west_tstat(ic, lags=horizon - 1)
            rows.append(
                {
                    "feature": name, "horizon": horizon, "mean_ic": stats["mean"], "ic_std": float(ic.std()),
                    "t_stat": stats["t_stat"], "p_value": stats["p_value"], "n_days": int(stats["n"]),
                    "positive_share": float((ic > 0).mean()) if len(ic) else float("nan"),
                    "bonferroni": bool(stats["p_value"] < 0.05 / n_tests),
                }
            )  # fmt: skip
            for year, part in ic.groupby(ic.index.year):
                year_stats = newey_west_tstat(part, lags=horizon - 1)
                yearly.append(
                    {"feature": name, "horizon": horizon, "year": int(year), "mean_ic": year_stats["mean"],
                     "t_stat": year_stats["t_stat"], "n_days": int(year_stats["n"])}
                )  # fmt: skip
    return IcScan(summary=pd.DataFrame(rows), by_year=pd.DataFrame(yearly), daily=daily, extremes=pd.DataFrame(extremes))
