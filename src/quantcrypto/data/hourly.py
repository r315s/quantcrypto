"""Bougies horaires : nettoyage contrat par contrat, et tables compactes qui en découlent.

Les bougies horaires servent au prix d'exécution du backtest. Elles sont alignées sur les
bougies journalières déjà nettoyées, qui font foi pour savoir quels jours un contrat a coté :
  * on ne garde que les heures des journées où le contrat a coté (les heures « fantômes »
    publiées après une radiation disparaissent avec leurs journées) ;
  * les dossiers d'un même contrat (BNXUSDT et BNXUSDTSETTLED) sont regroupés, une seule
    bougie par heure, la bougie négociée et le dossier d'origine étant prioritaires ;
  * une heure sans transaction à l'intérieur d'une journée cotée est gardée : son prix est
    simplement le dernier prix connu. Elle est comptée, pour le contrôle qualité.

On en tire deux tables à une ligne par contrat et par jour :
  * `open_by_hour` : le prix d'ouverture de chacune des 24 heures (prix d'exécution) ;
  * `hourly_by_day` : le résumé de la journée vu par les bougies horaires, que le contrôle
    qualité compare aux bougies journalières.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcrypto.data.schema import HOURLY_BY_DAY, HOURS, KLINES_1H, OPEN_BY_HOUR, enforce

_PRICES = ["open", "high", "low", "close"]


def clean_hourly(raw: pd.DataFrame, ticker: str, traded_days: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict[str, int]]:
    """Bougies horaires propres d'UN contrat, à partir des lignes de tous ses dossiers.

    `raw` porte les colonnes de `klines_1h`, où `symbol` est encore le nom du dossier.
    Renvoie (bougies propres, décompte des lignes écartées).
    """
    counts = {"raw": len(raw), "ghost": 0, "duplicates": 0}
    if raw.empty:
        return enforce(raw.assign(symbol=ticker), KLINES_1H), counts
    frame = raw.assign(
        is_base=raw["symbol"] == ticker,
        traded=raw["volume"] > 0,
        day=raw["time"].dt.floor("D"),
    )
    # Heures de journées où le contrat n'a pas coté : bougies fantômes d'après radiation.
    on_traded_day = frame["day"].isin(traded_days)
    counts["ghost"] = int((~on_traded_day).sum())
    frame = frame[on_traded_day]
    # Aux deux bouts d'un épisode de cotation, la journée est souvent incomplète. Les heures
    # sans transaction qui précèdent la première transaction du premier jour (restes de
    # l'ancien contrat, à un tout autre prix) ou qui suivent la dernière du dernier jour sont
    # elles aussi des fantômes.
    day = pd.Timedelta(days=1)
    first_days = traded_days[~(traded_days - day).isin(traded_days)]
    last_days = traded_days[~(traded_days + day).isin(traded_days)]
    traded_times = frame.loc[frame["traded"]].groupby("day")["time"].agg(["min", "max"])
    first_trade = frame["day"].map(traded_times["min"])
    last_trade = frame["day"].map(traded_times["max"])
    edge_ghost = (frame["day"].isin(first_days) & (frame["time"] < first_trade)) | (
        frame["day"].isin(last_days) & (frame["time"] > last_trade)
    )
    counts["ghost"] += int(edge_ghost.sum())
    frame = frame[~edge_ghost]
    # Une seule bougie par heure : la bougie négociée d'abord, puis le dossier d'origine.
    frame = frame.sort_values(["time", "traded", "is_base"], kind="stable")
    keep = ~frame.duplicated("time", keep="last")
    counts["duplicates"] = int((~keep).sum())
    clean = enforce(frame[keep].assign(symbol=ticker), KLINES_1H).reset_index(drop=True)
    return clean, counts


def summarize_by_day(hourly: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par jour : ce que disent les bougies horaires de la journée."""
    if hourly.empty:
        return enforce(pd.DataFrame(columns=list(HOURLY_BY_DAY.dtypes)), HOURLY_BY_DAY)
    body_high = hourly[["open", "close"]].max(axis=1)
    body_low = hourly[["open", "close"]].min(axis=1)
    bad = (
        hourly[_PRICES].isna().any(axis=1)
        | (hourly[_PRICES] <= 0).any(axis=1)
        | (hourly["high"] < body_high)
        | (hourly["low"] > body_low)
    )
    frame = hourly.assign(
        date=hourly["time"].dt.floor("D"),
        hour=hourly["time"].dt.hour,
        idle=(~(hourly["volume"] > 0)).astype(float),
        bad=bad.astype(float),
    )
    grouped = frame.groupby(["symbol", "date"], sort=True)
    out = grouped.agg(
        n_bars=("hour", "size"),
        first_hour=("hour", "min"),
        last_hour=("hour", "max"),
        n_idle_bars=("idle", "sum"),
        n_bad_bars=("bad", "sum"),
        open=("open", "first"),  # les lignes sont triées par heure
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        quote_volume=("quote_volume", "sum"),
    ).reset_index()
    return enforce(out, HOURLY_BY_DAY)


def open_by_hour(hourly: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par jour, vingt-quatre colonnes : le prix d'ouverture de chaque heure (manquant si l'heure manque)."""
    if hourly.empty:
        return enforce(pd.DataFrame(columns=list(OPEN_BY_HOUR.dtypes)), OPEN_BY_HOUR)
    frame = hourly.assign(date=hourly["time"].dt.floor("D"), hour=hourly["time"].dt.hour)
    wide = frame.pivot(index=["symbol", "date"], columns="hour", values="open").reindex(columns=range(24))
    wide.columns = list(HOURS)
    return enforce(wide.reset_index(), OPEN_BY_HOUR)


def execution_prices(open_table: pd.DataFrame, delay_hours: int, dates: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    """Prix d'exécution de chaque jour : l'ouverture de l'heure située `delay_hours` après minuit UTC.

    Tableau jour x contrat. Manquant si le contrat n'a pas de bougie à cette heure-là : on ne
    remplace jamais par une heure voisine, ni par un prix plus ancien.
    """
    if not 0 <= delay_hours <= 23:
        raise ValueError("delay_hours doit être compris entre 0 et 23")
    column = HOURS[delay_hours]
    wide = open_table.pivot(index="date", columns="symbol", values=column)
    return wide.reindex(index=dates, columns=symbols)


def nan_frame(dates: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(np.nan, index=dates, columns=symbols)
