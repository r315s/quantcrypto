"""Contrôle anti look-ahead : une feature du passé ne doit pas dépendre du futur.

Le principe est celui d'une expérience : on calcule le panel deux fois.
  1. Avec toutes les données.
  2. Avec les données coupées à une date T, comme si l'on était encore à la clôture du jour T.
Tout ce qui concerne les jours antérieurs ou égaux à T doit être STRICTEMENT identique dans
les deux cas : mêmes contrats dans l'univers, mêmes valeurs. La moindre différence prouve
qu'un calcul regarde le futur (moyenne centrée, normalisation sur toute la période,
comblement de valeurs manquantes par la valeur suivante, classement calculé une seule fois...).

On répète l'expérience pour plusieurs dates T.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

Tables = dict[str, pd.DataFrame | None]


def truncate(tables: Tables, cutoff: pd.Timestamp) -> Tables:
    """Ne garde que ce qui était connu à la clôture du jour `cutoff`."""
    end = pd.Timestamp(cutoff).floor("D") + pd.Timedelta(days=1)
    out: Tables = {}
    for name, table in tables.items():
        if table is None:
            out[name] = None
        elif name == "funding":
            # Même règle que dans le panel : le paiement de minuit pile appartient au jour suivant.
            out[name] = table[table["funding_time"].dt.round("min") < end]
        else:
            out[name] = table[table["date"] < end]
    return out


def compare_past(full: pd.DataFrame, partial: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """Compare les deux panels sur les jours <= `cutoff`. Tout écart est une fuite du futur."""
    past = full[full.index.get_level_values("date") <= cutoff]
    result = {
        "cutoff": pd.Timestamp(cutoff),
        "n_rows": len(past),
        "membership_differences": len(past.index.symmetric_difference(partial.index)),
        "value_differences": 0,
        "max_abs_difference": 0.0,
        "columns": "",
    }
    if result["membership_differences"]:
        return result
    left, right = past.to_numpy(dtype=float), partial.reindex(past.index)[past.columns].to_numpy(dtype=float)
    differs = ~((left == right) | (np.isnan(left) & np.isnan(right)))
    result["value_differences"] = int(differs.sum())
    if differs.any():
        gap = np.abs(left - right)[differs]
        result["max_abs_difference"] = float(np.nanmax(gap)) if np.isfinite(gap).any() else float("inf")
        result["columns"] = ", ".join(past.columns[differs.any(axis=0)])
    return result


def check_no_lookahead(
    build: Callable[[Tables], pd.DataFrame], tables: Tables, cutoffs: list[pd.Timestamp]
) -> pd.DataFrame:
    """Lance l'expérience pour chaque date de coupure. Une ligne de résultat par date."""
    full = build(tables)
    rows = [compare_past(full, build(truncate(tables, cutoff)), cutoff) for cutoff in cutoffs]
    report = pd.DataFrame(rows)
    report["ok"] = (report["membership_differences"] == 0) & (report["value_differences"] == 0)
    return report


def spread_cutoffs(first: pd.Timestamp, last: pd.Timestamp, count: int, seed: int) -> list[pd.Timestamp]:
    """`count` dates de coupure tirées au hasard (graine fixée) entre `first` et `last`."""
    days = pd.date_range(first, last, freq="D")
    picked = np.random.default_rng(seed).choice(len(days), size=min(count, len(days)), replace=False)
    return [days[i] for i in sorted(picked)]
