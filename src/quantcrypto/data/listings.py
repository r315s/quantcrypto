"""Épisodes de cotation : quand chaque contrat a-t-il été coté, et quand a-t-il disparu ?

Un même nom peut vivre plusieurs fois (radié, puis recoté des mois plus tard, parfois pour
une autre monnaie). On découpe donc l'historique de chaque nom en « épisodes » : des
périodes de cotation séparées par une longue absence.

ATTENTION, information du futur : la date de fin d'un épisode n'était pas connue pendant
qu'il durait. Cette table sert à décrire et à contrôler les données. Elle ne doit JAMAIS
servir de feature ni de filtre d'univers.
"""

from __future__ import annotations

import pandas as pd


def _sorted_gaps(klines: pd.DataFrame) -> pd.DataFrame:
    """Bougies triées, avec le nombre de jours MANQUANTS avant chacune (0 si la veille existe)."""
    df = klines[["symbol", "date"]].sort_values(["symbol", "date"]).reset_index(drop=True)
    step = df.groupby("symbol")["date"].diff().dt.days
    df["missing_before"] = (step - 1).fillna(0).astype(int)
    df["first_row"] = step.isna()
    return df


def assign_episodes(klines: pd.DataFrame, gap_days: int) -> pd.Series:
    """Numéro d'épisode (0, 1, 2...) de chaque bougie, aligné sur l'index de `klines`.

    Une absence de plus de `gap_days` jours ouvre un nouvel épisode. Le numéro d'une bougie
    ne dépend que des bougies antérieures : il ne regarde pas le futur.
    """
    order = klines[["symbol", "date"]].sort_values(["symbol", "date"]).index
    gaps = _sorted_gaps(klines)
    starts = (gaps["missing_before"] > gap_days).astype(int)
    episode = starts.groupby(gaps["symbol"]).cumsum()
    return pd.Series(episode.to_numpy(), index=order, name="episode").reindex(klines.index)


def compute_listings(klines: pd.DataFrame, as_of: pd.Timestamp, gap_days: int) -> pd.DataFrame:
    """Une ligne par (contrat, épisode) : début, fin, jours cotés, jours manquants, statut.

    `as_of` est la dernière date du jeu de données. Un épisode qui se termine avant cette
    date (à la tolérance `gap_days` près) est considéré comme radié.
    """
    df = klines[["symbol", "date"]].copy()
    df["episode"] = assign_episodes(klines, gap_days)
    out = (
        df.groupby(["symbol", "episode"])["date"]
        .agg(first_date="min", last_date="max", n_days="count")
        .reset_index()
    )
    span = (out["last_date"] - out["first_date"]).dt.days + 1
    out["n_missing_days"] = span - out["n_days"]
    alive = out["last_date"] >= pd.Timestamp(as_of) - pd.Timedelta(days=gap_days)
    out["status"] = alive.map({True: "active", False: "radié"})
    return out


def find_holes(klines: pd.DataFrame) -> pd.DataFrame:
    """Toutes les absences à l'intérieur de l'historique d'un nom : (symbol, début, fin, durée)."""
    gaps = _sorted_gaps(klines)
    holes = gaps[gaps["missing_before"] > 0]
    return pd.DataFrame(
        {
            "symbol": holes["symbol"].to_numpy(),
            "first_missing": (holes["date"] - pd.to_timedelta(holes["missing_before"], unit="D")).to_numpy(),
            "last_missing": (holes["date"] - pd.Timedelta(days=1)).to_numpy(),
            "n_days": holes["missing_before"].to_numpy(),
        }
    )
