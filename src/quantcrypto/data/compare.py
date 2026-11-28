"""Comparer deux jeux de données : deux exchanges, ou deux sources d'un même exchange.

Un même actif vaut presque le même prix partout : ses rendements journaliers doivent donc
être quasi identiques d'un exchange à l'autre. C'est un moyen simple de repérer une erreur
de lecture (mauvaise unité de volume, décalage d'un jour, contrat confondu avec un autre)
avant de se fier à une nouvelle source.

La comparaison ne lit que la période de recherche : le holdout reste verrouillé.
"""

from __future__ import annotations

import pandas as pd

from quantcrypto.config import Config
from quantcrypto.data.schema import KLINES
from quantcrypto.data.store import Store

MIN_RETURN_CORRELATION = 0.98
VOLUME_RATIO_RANGE = (0.02, 50.0)


def compare_klines(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par contrat présent des deux côtés, sur leurs jours communs."""
    merged = a.merge(b, on=["symbol", "date"], suffixes=("_a", "_b")).sort_values(["symbol", "date"])
    groups = merged.groupby("symbol", sort=True)
    merged["gap"] = (merged["close_a"] / merged["close_b"] - 1).abs()
    merged["return_a"] = groups["close_a"].pct_change()
    merged["return_b"] = groups["close_b"].pct_change()
    merged["volume_ratio"] = merged["quote_volume_a"] / merged["quote_volume_b"]
    rows = []
    for symbol, group in merged.groupby("symbol", sort=True):
        correlation = group["return_a"].corr(group["return_b"]) if len(group) > 2 else float("nan")
        ratio = group["volume_ratio"].median()
        low, high = VOLUME_RATIO_RANGE
        suspect = bool(correlation < MIN_RETURN_CORRELATION or not low <= ratio <= high)
        rows.append(
            {
                "symbol": symbol, "common_days": len(group), "median_close_gap": group["gap"].median(),
                "max_close_gap": group["gap"].max(), "return_correlation": correlation,
                "median_volume_ratio": ratio, "suspect": suspect,
            }
        )  # fmt: skip
    columns = ["symbol", "common_days", "median_close_gap", "max_close_gap", "return_correlation", "median_volume_ratio", "suspect"]
    return pd.DataFrame(rows, columns=columns)


def compare_configs(cfg_a: Config, cfg_b: Config) -> pd.DataFrame:
    """Compare les bougies de deux configurations (période de recherche uniquement)."""
    return compare_klines(Store(cfg_a).read(KLINES.name), Store(cfg_b).read(KLINES.name))


def format_comparison(table: pd.DataFrame, name_a: str, name_b: str) -> str:
    if table.empty:
        return "Aucun contrat commun aux deux jeux de données."
    lines = [
        f"{name_a} comparé à {name_b} : {len(table)} contrats communs",
        f"  {'contrat':16s} {'jours':>6s} {'écart médian':>13s} {'écart max':>10s} {'corr. rendements':>17s} {'volume A/B':>11s}",
    ]
    for row in table.itertuples():
        flag = "  <- à vérifier" if row.suspect else ""
        lines.append(
            f"  {row.symbol:16s} {row.common_days:>6d} {row.median_close_gap:>13.4%} {row.max_close_gap:>10.2%} "
            f"{row.return_correlation:>17.5f} {row.median_volume_ratio:>11.3f}{flag}"
        )
    n_suspect = int(table["suspect"].sum())
    lines.append("")
    lines.append(
        f"  {n_suspect} contrat(s) à vérifier (corrélation des rendements < {MIN_RETURN_CORRELATION} "
        f"ou rapport de volumes hors de {VOLUME_RATIO_RANGE})."
    )
    return "\n".join(lines)
