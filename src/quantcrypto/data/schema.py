"""Schémas canoniques des tables.

Toutes les sources (archives Binance, API d'un autre exchange...) écrivent ces tables-là, et
le reste du projet ne lit qu'elles. C'est ce qui permet de changer d'exchange sans toucher
aux features ni au backtest.

Conventions de temps, à garder en tête partout :
  * tout est en UTC, sans fuseau attaché ;
  * dans les tables journalières, `date` est le jour de la bougie. Elle couvre l'intervalle
    [date 00:00, date + 1 jour 00:00). Ses valeurs (clôture, volume...) ne sont donc CONNUES
    qu'à date + 1 jour 00:00. Un signal calculé avec la ligne du jour J ne peut être exécuté
    qu'à l'ouverture de J + 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TableSpec:
    name: str
    time_col: str  # colonne qui date la ligne (sert au filtre du holdout)
    key: tuple[str, ...]  # clé primaire : une seule ligne par valeur de la clé
    dtypes: dict[str, str]


KLINES = TableSpec(
    name="klines_1d",
    time_col="date",
    key=("symbol", "date"),
    dtypes={
        "symbol": "str",  # identifiant unique du contrat (ex. BTCUSDT, BNXUSDTSETTLED)
        "date": "datetime64[ns]",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",  # en unités de l'actif (ex. nombre de BTC)
        "quote_volume": "float64",  # en USDT : c'est lui qui mesure la liquidité
        "trades": "float64",  # nombre de transactions (float pour tolérer l'absence)
        "taker_buy_volume": "float64",
        "taker_buy_quote_volume": "float64",
    },
)

# Bougies telles que livrées par la source, avant nettoyage : `symbol` y est le nom du
# dossier d'origine (BNXUSDTSETTLED...) et les journées sans transaction y figurent encore.
# Cette table ne sert qu'au contrôle qualité.
KLINES_RAW = TableSpec(
    name="klines_1d_raw", time_col=KLINES.time_col, key=KLINES.key, dtypes=dict(KLINES.dtypes)
)

FUNDING = TableSpec(
    name="funding",
    time_col="funding_time",
    key=("symbol", "funding_time"),
    dtypes={
        "symbol": "str",
        "funding_time": "datetime64[ns]",  # instant du paiement
        "funding_interval_hours": "float64",  # 8 h en général, parfois 4 h ou 1 h
        "funding_rate": "float64",  # positif : les acheteurs (longs) paient les vendeurs (shorts)
    },
)

OPEN_INTEREST = TableSpec(
    name="open_interest_1d",
    time_col="date",
    key=("symbol", "date"),
    dtypes={
        "symbol": "str",
        "date": "datetime64[ns]",
        "oi_close": "float64",  # positions ouvertes au dernier relevé du jour, en unités de l'actif
        "oi_value_close": "float64",  # idem en USDT
        "oi_value_mean": "float64",  # moyenne des relevés du jour, en USDT
        "n_snapshots": "float64",  # nombre de relevés valides ce jour-là (288 = journée complète)
        "last_snapshot": "datetime64[ns]",  # instant du dernier relevé (23:55 si tout va bien)
        "top_ls_ratio_close": "float64",  # ratio long/short des gros comptes (positions)
        "ls_ratio_close": "float64",  # ratio long/short de tous les comptes
        "taker_ls_ratio_close": "float64",  # ratio achats/ventes au marché
    },
)

# Bougies horaires. Table volumineuse (15 millions de lignes) : elle sert à contrôler les
# données et à en tirer les deux tables compactes ci-dessous, que le backtest utilise.
KLINES_1H = TableSpec(
    name="klines_1h",
    time_col="time",
    key=("symbol", "time"),
    dtypes={
        "symbol": "str",
        "time": "datetime64[ns]",  # début de l'heure
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
        "quote_volume": "float64",
        "trades": "float64",
    },
)

HOURS = tuple(f"h{hour:02d}" for hour in range(24))

# Prix d'ouverture de chacune des 24 heures d'une journée : h01 est le prix à 01:00 UTC.
# C'est la table des prix d'exécution du backtest.
OPEN_BY_HOUR = TableSpec(
    name="open_by_hour",
    time_col="date",
    key=("symbol", "date"),
    dtypes={"symbol": "str", "date": "datetime64[ns]", **{hour: "float64" for hour in HOURS}},
)

# Bougies horaires résumées par jour, pour les comparer aux bougies journalières.
HOURLY_BY_DAY = TableSpec(
    name="hourly_by_day",
    time_col="date",
    key=("symbol", "date"),
    dtypes={
        "symbol": "str",
        "date": "datetime64[ns]",
        "n_bars": "float64",  # nombre de bougies horaires ce jour-là (24 si la journée est complète)
        "first_hour": "float64",
        "last_hour": "float64",
        "n_idle_bars": "float64",  # heures sans aucune transaction
        "n_bad_bars": "float64",  # bougies incohérentes (prix nul, plus haut sous la clôture...)
        "open": "float64",  # ouverture de la première heure
        "high": "float64",
        "low": "float64",
        "close": "float64",  # clôture de la dernière heure
        "quote_volume": "float64",  # somme des volumes horaires en USDT
    },
)

TABLES: dict[str, TableSpec] = {
    t.name: t for t in (KLINES, KLINES_RAW, FUNDING, OPEN_INTEREST, KLINES_1H, OPEN_BY_HOUR, HOURLY_BY_DAY)
}

# Correspondance entre le nom d'un jeu de données dans la config et sa table.
DATASET_TABLE = {"klines": KLINES, "funding": FUNDING, "open_interest": OPEN_INTEREST, "klines_1h": KLINES_1H}


def empty_frame(spec: TableSpec) -> pd.DataFrame:
    """Table vide au bon schéma."""
    return enforce(pd.DataFrame({c: [] for c in spec.dtypes}), spec)


def enforce(df: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
    """Vérifie les colonnes, impose les types et l'ordre des colonnes du schéma."""
    missing = [c for c in spec.dtypes if c not in df.columns]
    if missing:
        raise ValueError(f"table {spec.name} : colonne(s) manquante(s) {missing}")
    out = pd.DataFrame(index=df.index)
    for col, dtype in spec.dtypes.items():
        if dtype.startswith("datetime64"):
            out[col] = pd.to_datetime(df[col]).astype(dtype)
        elif dtype == "str":
            out[col] = df[col].astype(str)
        else:
            out[col] = pd.to_numeric(df[col], errors="raise").astype(dtype)
    return out
