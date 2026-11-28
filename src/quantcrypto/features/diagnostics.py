"""Diagnostic des features : ce qu'elles contiennent, sans jamais regarder ce qu'elles prédisent.

Tout ce module est descriptif : valeurs manquantes, corrélations ENTRE features, taille de
l'univers, cadence du funding, contrôle anti look-ahead. Il ne calcule aucun lien avec un
rendement futur. Regarder dès maintenant si une feature « marche » serait déjà une
expérience, qui devrait être comptée dans le journal des essais (phase 3 et suivantes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcrypto.config import Config
from quantcrypto.data.reference import load_reference
from quantcrypto.features.lookahead import check_no_lookahead, spread_cutoffs
from quantcrypto.features.panel import (
    NORMALIZED_SUFFIX,
    OPEN_INTEREST_FAMILY,
    Panel,
    build_panel_from_tables,
    load_tables,
)

SIZE_THRESHOLDS = (20, 30, 40, 50, 75, 100)
ELIGIBLE = "volatilité suffisante"  # dernière étape de l'entonnoir : éligibles après tous les filtres


@dataclass
class FeatureDiagnostics:
    cfg: Config
    panel: Panel
    summary: dict[str, object]
    tables: dict[str, pd.DataFrame]


def _persistence(panel: Panel, column: str, start: pd.Timestamp) -> float:
    """Corrélation entre la valeur d'un contrat un jour et sa valeur de la veille (1 = signal très stable)."""
    wide = panel.data[column].unstack("symbol")
    wide = wide[wide.index >= start].asfreq("D")
    today, yesterday = wide.to_numpy()[1:].ravel(), wide.to_numpy()[:-1].ravel()
    both = np.isfinite(today) & np.isfinite(yesterday)
    return float(np.corrcoef(today[both], yesterday[both])[0, 1]) if both.sum() > 2 else float("nan")


def feature_table(panel: Panel) -> pd.DataFrame:
    """Une ligne par feature : définition, justification, disponibilité, valeurs manquantes, stabilité."""
    data = panel.data
    dates = data.index.get_level_values("date")
    rows = []
    for spec in panel.specs:
        is_regime = spec.name in panel.regime
        feature_set = "with_oi" if spec.family == OPEN_INTEREST_FAMILY else "base"
        start = panel.feature_sets[feature_set].start
        values = data.loc[dates >= start, spec.name]
        rows.append(
            {
                "feature": spec.name,
                "family": spec.family,
                "formula": spec.formula,
                "rationale": spec.rationale,
                "last_input": spec.last_input,
                "available_at": spec.available_at,
                "feature_set": "les deux (tel quel)" if is_regime else ("with_oi" if feature_set == "with_oi" else "base et with_oi"),
                "start": start,
                "missing_share": float(values.isna().mean()),
                "persistence": float("nan") if is_regime else _persistence(panel, spec.name + NORMALIZED_SUFFIX, start),
            }
        )
    return pd.DataFrame(rows)


def correlation_matrix(panel: Panel) -> pd.DataFrame:
    """Corrélations entre features normalisées, chacune mesurée sur sa période de validité.

    Les features étant des rangs calculés jour par jour, c'est une corrélation de rang :
    « les contrats bien classés sur l'une le sont-ils aussi sur l'autre ? »
    """
    base = panel.dataset("base")
    with_oi = panel.dataset("with_oi")
    matrix = with_oi.corr()
    matrix.loc[base.columns, base.columns] = base.corr()
    matrix.index = matrix.columns = [name.removesuffix(NORMALIZED_SUFFIX) for name in matrix.columns]
    return matrix


def size_thresholds(eligible: pd.Series) -> pd.DataFrame:
    """Pour chaque taille minimale : quand est-elle atteinte, et depuis quand n'est-elle plus jamais manquée ?"""
    rows = []
    for minimum in SIZE_THRESHOLDS:
        reached = eligible[eligible >= minimum]
        below = eligible[eligible < minimum]
        rows.append(
            {
                "min_size": minimum,
                "first_reached": reached.index.min() if len(reached) else pd.NaT,
                "never_below_since": (below.index.max() + pd.Timedelta(days=1)) if len(below) else eligible.index.min(),
            }
        )
    return pd.DataFrame(rows)


def funding_cadence(funding: pd.DataFrame | None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Cadence RÉELLE des paiements (écart au paiement précédent), par année, et accord avec la cadence annoncée."""
    if funding is None or funding.empty:
        return pd.DataFrame(), {}
    f = funding.sort_values(["symbol", "funding_time"])
    gap = (f.groupby("symbol")["funding_time"].diff().dt.total_seconds() / 3600).round()
    known = gap.notna()
    by_year = pd.crosstab(f.loc[known, "funding_time"].dt.year, gap[known])
    by_year = by_year.reindex(columns=[1.0, 2.0, 4.0, 8.0], fill_value=0)
    table = by_year.div(by_year.sum(axis=1), axis=0)
    table.columns = [f"every_{int(hours)}h" for hours in table.columns]
    table.insert(0, "payments", by_year.sum(axis=1))
    table = table.rename_axis("year").reset_index()
    per_day = f.assign(day=f["funding_time"].dt.round("min").dt.floor("D")).groupby(["symbol", "day"]).size()
    stats = {
        "funding_declared_matches_real": float((gap[known] == f.loc[known, "funding_interval_hours"]).mean()),
        "funding_contracts_with_cadence_change": int(
            (f.groupby("symbol")["funding_interval_hours"].nunique() > 1).sum()
        ),
        "funding_n_contracts": int(f["symbol"].nunique()),
        "funding_share_days_with_3_payments": float((per_day == 3).mean()),
        "funding_share_days_with_6_payments": float((per_day == 6).mean()),
        "funding_share_days_with_24_payments": float((per_day == 24).mean()),
    }
    return table, stats


def run_diagnostics(cfg: Config, n_cutoffs: int = 6) -> FeatureDiagnostics:
    """Construit le panel de recherche (holdout non lu) et calcule tous les tableaux du rapport."""
    tables_in = load_tables(cfg)  # holdout exclu
    reference = load_reference(cfg)

    def build(current: dict) -> Panel:
        return build_panel_from_tables(current["klines"], current["funding"], current["open_interest"], reference, cfg)

    panel = build(tables_in)
    data = panel.data
    dates = data.index.get_level_values("date")
    funnel = panel.universe.funnel
    eligible = funnel[ELIGIBLE]

    cutoffs = spread_cutoffs(panel.research_start, dates.max() - pd.Timedelta(days=30), n_cutoffs, cfg.project.seed)
    lookahead = check_no_lookahead(lambda current: build(current).data, tables_in, cutoffs)

    cadence, cadence_stats = funding_cadence(tables_in["funding"])
    research = dates >= panel.research_start
    sizes = funnel.loc[funnel.index >= panel.research_start, "retenus"]
    tables = {
        "features": feature_table(panel),
        "correlations": correlation_matrix(panel),
        "universe_by_day": funnel.rename_axis("date").reset_index(),
        "size_thresholds": size_thresholds(eligible),
        "funding_cadence": cadence,
        "lookahead": lookahead,
    }
    summary = {
        "exchange": cfg.data.exchange,
        "config": cfg.fingerprint,
        "research_start": panel.research_start.date().isoformat(),
        "last_date": dates.max().date().isoformat(),
        "holdout_start": cfg.validation.holdout_start.isoformat(),
        "open_interest_start": panel.feature_sets["with_oi"].start.date().isoformat(),
        "n_rows": int(research.sum()),
        "n_rows_with_oi": int((dates >= panel.feature_sets["with_oi"].start).sum()),
        "n_contracts": int(data.index.get_level_values("symbol")[research].nunique()),
        "n_base_features": len(panel.feature_sets["base"].columns),
        "n_oi_features": len(panel.feature_sets["with_oi"].columns) - len(panel.feature_sets["base"].columns),
        "n_regime_features": len(panel.regime),
        "min_size": cfg.universe.min_size,
        "top_n": cfg.universe.top_n,
        "universe_min": int(sizes.min()),
        "universe_max": int(sizes.max()),
        "delay_hours": cfg.execution.delay_hours,
        "lookahead_cutoffs": int(len(lookahead)),
        "lookahead_ok": bool(lookahead["ok"].all()),
        "lookahead_rows_compared": int(lookahead["n_rows"].sum()),
        "normalization": cfg.features.normalization,
        **cadence_stats,
    }
    return FeatureDiagnostics(cfg=cfg, panel=panel, summary=summary, tables=tables)
