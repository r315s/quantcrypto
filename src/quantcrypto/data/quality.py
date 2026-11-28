"""Contrôle qualité des données.

Le contrôle SIGNALE, il ne corrige pas. Trois niveaux :
  * « erreur »     : une règle que les tables propres doivent toujours respecter est violée
                     (doublon, prix négatif, plus haut inférieur à la clôture...). Il faut
                     corriger avant d'aller plus loin : la commande renvoie un code d'erreur.
  * « à examiner » : inhabituel mais possiblement vrai (chute de 90 %, mèche énorme, trou
                     dans l'historique). On regarde, on décide, on documente.
  * « info »       : simple description.

Règle du holdout. Les contrôles d'intégrité portent sur toutes les dates. En revanche, tout
ce qui révèle ce qui est ARRIVÉ à un contrat pendant le holdout (rendement extrême, taux de
funding extrême, radiation) n'est donné qu'en nombre, sans le détail. On ne veut pas
apprendre, même par accident, quel contrat s'est effondré pendant la période de test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from quantcrypto.config import Config, QualityConfig
from quantcrypto.data.listings import compute_listings, find_holes
from quantcrypto.data.reference import load_reference as _load_reference
from quantcrypto.data.schema import FUNDING, HOURLY_BY_DAY, KLINES, KLINES_RAW, OPEN_INTEREST
from quantcrypto.data.store import Store

ERROR = "erreur"
WARNING = "à examiner"
INFO = "info"

# Contrôle -> (niveau, table, explication). L'ordre est celui du rapport.
CHECKS: dict[str, tuple[str, str, str]] = {
    "doublon": (ERROR, "bougies", "Deux lignes pour le même contrat et le même jour."),
    "valeur_manquante": (ERROR, "bougies", "Prix ou volume absent."),
    "prix_non_positif": (ERROR, "bougies", "Prix nul ou négatif."),
    "ohlc_incoherent": (ERROR, "bougies", "Plus haut inférieur, ou plus bas supérieur, à l'ouverture ou à la clôture."),
    "volume_nul": (ERROR, "bougies", "Journée sans transaction restée dans la table propre."),
    "prix_moyen_hors_bougie": (
        WARNING, "bougies",
        "Le prix moyen du jour (volume en USDT / volume en unités) sort de l'intervalle [plus bas, plus haut] : "
        "unités de volume douteuses.",
    ),
    "rendement_extreme": (WARNING, "bougies", "Variation de clôture à clôture au-delà des seuils, entre deux jours consécutifs."),
    "meche_extreme": (WARNING, "bougies", "Plus haut ou plus bas très éloigné de l'ouverture et de la clôture."),
    "ecart_ouverture": (
        WARNING, "bougies",
        "L'ouverture s'écarte de la clôture de la veille alors que le marché ne ferme jamais : "
        "possible changement de contrat ou d'échelle de prix.",
    ),
    "trou": (WARNING, "bougies", "Un ou plusieurs jours sans cotation au milieu de l'historique d'un contrat."),
    "funding_doublon": (ERROR, "funding", "Deux paiements au même instant pour un contrat."),
    "funding_manquant": (ERROR, "funding", "Taux absent."),
    "funding_extreme": (WARNING, "funding", "Taux de funding très élevé en valeur absolue."),
    "funding_rapproche": (WARNING, "funding", "Deux paiements à moins de 30 minutes d'écart : possible doublon."),
    "funding_espace": (WARNING, "funding", "Écart entre deux paiements bien supérieur à l'intervalle annoncé : paiements manquants."),
    "oi_doublon": (ERROR, "open interest", "Deux lignes pour le même contrat et le même jour."),
    "oi_non_positif": (WARNING, "open interest", "Open interest nul, négatif ou absent un jour où le contrat a coté."),
    "oi_releve_ancien": (WARNING, "open interest", "Dernier relevé du jour antérieur à 23 h : la valeur dite de clôture est périmée."),
    "h_bougie_incoherente": (ERROR, "bougies horaires", "Bougie horaire au prix nul, négatif, absent, ou au plus haut sous la clôture."),
    "h_jour_absent": (WARNING, "bougies horaires", "Journée cotée d'après les bougies journalières, mais sans aucune bougie horaire."),
    "h_jour_incomplet": (
        WARNING, "bougies horaires",
        "Moins de 24 bougies horaires un jour qui n'est ni le premier ni le dernier d'un épisode de cotation.",
    ),
    "h_ecart_journalier": (
        WARNING, "bougies horaires",
        "Les 24 bougies horaires ne redonnent pas la bougie journalière (ouverture, plus haut, plus bas, clôture ou volume en USDT).",
    ),
    "reference_date_cotation": (WARNING, "référentiel", "Première bougie à plus d'un jour de la date de cotation officielle."),
    "reference_date_radiation": (WARNING, "référentiel", "Dernière bougie à plus d'un jour de la date de radiation officielle."),
    "reference_statut": (WARNING, "référentiel", "Statut déduit des données différent du statut officiel."),
    "reference_absent": (WARNING, "référentiel", "Contrat présent d'un seul côté (données ou référentiel officiel)."),
}  # fmt: skip

# Contrôles dont le détail est masqué pendant le holdout (voir le haut du fichier).
MASKED_IN_HOLDOUT = frozenset(
    {"prix_moyen_hors_bougie", "rendement_extreme", "meche_extreme", "ecart_ouverture", "trou",
     "funding_extreme", "reference_date_radiation", "reference_statut", "h_ecart_journalier"}
)  # fmt: skip

_ISSUE_COLUMNS = ["check", "symbol", "date", "value", "detail"]


def _rows(check: str, frame: pd.DataFrame, date_col: str = "date", value=None, detail=None) -> pd.DataFrame:
    """Met des lignes fautives au format commun des anomalies."""
    return pd.DataFrame(
        {
            "check": check,
            "symbol": frame["symbol"].to_numpy(),
            "date": pd.to_datetime(frame[date_col]).to_numpy(),
            "value": np.nan if value is None else np.asarray(value, dtype=float),
            "detail": "" if detail is None else np.asarray(detail, dtype=object),
        },
        columns=_ISSUE_COLUMNS,
    )


def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=_ISSUE_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def _text(series: pd.Series) -> pd.Series:
    """Nombres en texte court, pour les colonnes de détail."""
    # astype(str) : sans lui, une série vide resterait de type numérique et ne se concatène pas à du texte.
    return series.map(lambda x: f"{x:.6g}").astype(str)


# --------------------------------------------------------------------------------------
# Bougies
# --------------------------------------------------------------------------------------


def check_klines(klines: pd.DataFrame, q: QualityConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contrôles sur les bougies propres. Renvoie (anomalies, tableau des trous)."""
    k = klines.sort_values(["symbol", "date"]).reset_index(drop=True)
    prices = ["open", "high", "low", "close"]
    body_high = k[["open", "close"]].max(axis=1)
    body_low = k[["open", "close"]].min(axis=1)
    by_symbol = k.groupby("symbol", sort=False)
    prev_close = by_symbol["close"].shift(1)
    # Un rendement n'a de sens qu'entre deux jours CONSÉCUTIFS : au-delà d'un trou, on ne compare pas.
    adjacent = (k["date"] - by_symbol["date"].shift(1)).dt.days == 1
    ret = (k["close"] / prev_close - 1).where(adjacent)
    gap = (k["open"] / prev_close - 1).where(adjacent)
    mean_price = k["quote_volume"] / k["volume"]
    wick = pd.concat([k["high"] / body_high, body_low / k["low"]], axis=1).max(axis=1)

    extreme = (ret > q.return_up) | (ret < q.return_down)
    off_bar = (mean_price < k["low"] * 0.999) | (mean_price > k["high"] * 1.001)
    wicked = wick > q.wick_ratio
    gapped = gap.abs() > q.open_gap
    parts = [
        _rows("doublon", k[k.duplicated(["symbol", "date"], keep=False)]),
        _rows("valeur_manquante", k[k[prices + ["volume", "quote_volume"]].isna().any(axis=1)]),
        _rows("prix_non_positif", k[(k[prices] <= 0).any(axis=1)]),
        _rows("ohlc_incoherent", k[(k["high"] < body_high) | (k["low"] > body_low)]),
        _rows("volume_nul", k[~(k["volume"] > 0)]),
        _rows(
            "prix_moyen_hors_bougie", k[off_bar], value=mean_price[off_bar],
            detail="bas " + _text(k.loc[off_bar, "low"]) + ", haut " + _text(k.loc[off_bar, "high"]),
        ),
        _rows(
            "rendement_extreme", k[extreme], value=ret[extreme],
            detail=_text(prev_close[extreme]) + " -> " + _text(k.loc[extreme, "close"]),
        ),
        _rows(
            "meche_extreme", k[wicked], value=wick[wicked],
            detail="o " + _text(k.loc[wicked, "open"]) + " h " + _text(k.loc[wicked, "high"])
            + " b " + _text(k.loc[wicked, "low"]) + " c " + _text(k.loc[wicked, "close"]),
        ),
        _rows(
            "ecart_ouverture", k[gapped], value=gap[gapped],
            detail="clôture veille " + _text(prev_close[gapped]) + " -> ouverture " + _text(k.loc[gapped, "open"]),
        ),
    ]  # fmt: skip

    holes = find_holes(k)
    if len(holes):
        day = pd.Timedelta(days=1)
        before = k[["symbol", "date", "close"]].rename(columns={"date": "day_before", "close": "close_before"})
        after = k[["symbol", "date", "open"]].rename(columns={"date": "day_after", "open": "open_after"})
        holes["day_before"] = holes["first_missing"] - day
        holes["day_after"] = holes["last_missing"] + day
        holes = holes.merge(before, on=["symbol", "day_before"], how="left")
        holes = holes.merge(after, on=["symbol", "day_after"], how="left")
        holes["price_jump"] = holes["open_after"] / holes["close_before"] - 1
        long_gap = holes["n_days"] > q.episode_gap_days
        holes["kind"] = np.where(long_gap, "radiation puis recotation", "interruption")
        holes = holes.drop(columns=["day_before"])
        # L'anomalie est datée du jour de REPRISE : c'est lui qui révèle un prix. Une reprise
        # qui tombe dans le holdout est ainsi masquée comme le reste.
        parts.append(
            _rows(
                "trou", holes, date_col="day_after", value=holes["n_days"],
                detail=holes["kind"] + ", absent depuis le " + holes["first_missing"].dt.strftime("%Y-%m-%d")
                + ", reprise à " + holes["price_jump"].map(lambda x: f"{x:+.1%}") + " du dernier prix",
            )  # fmt: skip
        )
        holes = holes.drop(columns=["day_after"])
    else:
        holes = pd.DataFrame(
            columns=["symbol", "first_missing", "last_missing", "n_days", "close_before", "open_after", "price_jump", "kind"]
        )  # fmt: skip
    return _concat(parts), holes


# --------------------------------------------------------------------------------------
# Couverture d'une table par rapport aux bougies
# --------------------------------------------------------------------------------------


def coverage(
    klines: pd.DataFrame, days: pd.DataFrame, detail_before: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Part des journées cotées pour lesquelles `days` (symbol, date) a au moins une ligne.

    Renvoie (par contrat, par mois). Le tableau par contrat s'arrête à `detail_before` : on
    lui passe le début du holdout, pour ne pas révéler jusqu'à quand chaque contrat a vécu.
    """
    present = days[["symbol", "date"]].drop_duplicates().assign(covered=True)
    merged = klines[["symbol", "date"]].merge(present, on=["symbol", "date"], how="left")
    merged["covered"] = merged["covered"].notna()

    detail = merged if detail_before is None else merged[merged["date"] < detail_before]
    by_symbol = detail.groupby("symbol")["covered"].agg(n_days="size", n_covered="sum").reset_index()
    by_symbol["share"] = by_symbol["n_covered"] / by_symbol["n_days"]
    missing = detail[~detail["covered"]].groupby("symbol")["date"].agg(first_missing="min", last_missing="max")
    by_symbol = by_symbol.merge(missing.reset_index(), on="symbol", how="left")
    by_symbol = by_symbol.sort_values(["share", "n_days"], ascending=[True, False]).reset_index(drop=True)

    month = merged["date"].dt.to_period("M").dt.to_timestamp()
    by_month = merged.groupby(month)["covered"].agg(n_days="size", n_covered="sum")
    by_month["share"] = by_month["n_covered"] / by_month["n_days"]
    by_month = by_month.rename_axis("month").reset_index()
    return by_symbol, by_month


# --------------------------------------------------------------------------------------
# Funding et open interest
# --------------------------------------------------------------------------------------


def funding_days(funding: pd.DataFrame) -> pd.DataFrame:
    """(symbol, date) des jours où au moins un paiement de funding a eu lieu."""
    stamp = funding["funding_time"].dt.round("min")  # les horodatages ont quelques millisecondes de retard
    return pd.DataFrame({"symbol": funding["symbol"].to_numpy(), "date": stamp.dt.floor("D").to_numpy()})


def check_funding(funding: pd.DataFrame, q: QualityConfig) -> pd.DataFrame:
    f = funding.sort_values(["symbol", "funding_time"]).reset_index(drop=True)
    by_symbol = f.groupby("symbol", sort=False)
    hours = by_symbol["funding_time"].diff().dt.total_seconds() / 3600
    interval = f["funding_interval_hours"].fillna(8.0)
    # Quand l'intervalle change (8 h -> 4 h), le premier écart suit encore l'ancien : on tolère le plus grand des deux.
    interval = np.fmax(interval, by_symbol["funding_interval_hours"].shift(1).fillna(interval))
    close = hours < 0.5
    spaced = hours > 1.5 * interval
    extreme = f["funding_rate"].abs() > q.funding_abs
    return _concat(
        [
            _rows("funding_doublon", f[f.duplicated(["symbol", "funding_time"], keep=False)], "funding_time"),
            _rows("funding_manquant", f[f["funding_rate"].isna()], "funding_time"),
            _rows("funding_extreme", f[extreme], "funding_time", value=f.loc[extreme, "funding_rate"]),
            _rows("funding_rapproche", f[close], "funding_time", value=hours[close] * 60, detail="minutes d'écart"),
            _rows(
                "funding_espace", f[spaced], "funding_time", value=hours[spaced],
                detail="heures d'écart, pour un intervalle de " + _text(interval[spaced]) + " h",
            ),
        ]
    )  # fmt: skip


def check_open_interest(oi: pd.DataFrame, klines: pd.DataFrame) -> pd.DataFrame:
    """Contrôles de l'open interest, sur les seules journées où le contrat a coté.

    La source publie aussi des relevés après la radiation d'un contrat (open interest nul) :
    ils ne servent à rien et ne sont pas des anomalies.
    """
    duplicates = oi[oi.duplicated(["symbol", "date"], keep=False)]
    traded = oi.merge(klines[["symbol", "date"]].drop_duplicates(), on=["symbol", "date"], how="inner")
    # Une valeur absente n'est pas une faute en soi : certaines sources ne donnent pas la valeur
    # en USDT. On ne signale que ce qui est présent et anormal.
    bad_value = ~(traded["oi_close"] > 0) | (traded["oi_value_close"] <= 0)
    # Si le dernier relevé date d'avant 23 h, la valeur « de clôture » est en réalité plus ancienne.
    stale = traded["last_snapshot"] < traded["date"] + pd.Timedelta(hours=23)
    return _concat(
        [
            _rows("oi_doublon", duplicates),
            _rows("oi_non_positif", traded[bad_value], value=traded.loc[bad_value, "oi_close"]),
            _rows(
                "oi_releve_ancien", traded[stale], value=traded.loc[stale, "n_snapshots"],
                detail="relevés ce jour-là ; le dernier à " + traded.loc[stale, "last_snapshot"].dt.strftime("%H:%M"),
            ),
        ]
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# Bougies horaires
# --------------------------------------------------------------------------------------


def check_hourly(hourly_by_day: pd.DataFrame, klines: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Contrôles des bougies horaires, journée par journée, face aux bougies journalières.

    Les bougies journalières font foi pour les épisodes de cotation : une journée cotée doit
    avoir ses 24 heures, sauf le premier jour d'un épisode (cotation en cours de journée) et
    le dernier (radiation en cours de journée). Quand les 24 heures sont là, elles doivent
    redonner exactement la bougie journalière.

    Renvoie (anomalies, chiffres de synthèse).
    """
    daily = klines.sort_values(["symbol", "date"]).reset_index(drop=True)
    by_symbol = daily.groupby("symbol", sort=False)["date"]
    day = pd.Timedelta(days=1)
    first_of_episode = (daily["date"] - by_symbol.shift(1)) != day
    last_of_episode = (by_symbol.shift(-1) - daily["date"]) != day
    merged = daily.merge(hourly_by_day, on=["symbol", "date"], how="left", suffixes=("", "_h"))

    absent = merged["n_bars"].isna()
    partial = merged["n_bars"] < 24
    edge = (first_of_episode | last_of_episode).to_numpy()
    incomplete = partial & ~edge
    bad = merged["n_bad_bars"] > 0

    complete = merged["n_bars"] == 24
    price_gap = pd.concat(
        [(merged[f"{name}_h"] / merged[name] - 1).abs() for name in ("open", "high", "low", "close")], axis=1
    ).max(axis=1)
    volume_gap = (merged["quote_volume_h"] / merged["quote_volume"] - 1).abs()
    mismatch = complete & ((price_gap > 1e-9) | (volume_gap > 1e-6))

    issues = _concat(
        [
            _rows("h_bougie_incoherente", merged[bad], value=merged.loc[bad, "n_bad_bars"], detail="bougies incohérentes ce jour-là"),
            _rows("h_jour_absent", merged[absent]),
            _rows(
                "h_jour_incomplet", merged[incomplete], value=merged.loc[incomplete, "n_bars"],
                detail="bougies horaires sur 24, de " + _text(merged.loc[incomplete, "first_hour"]) + " h à "
                + _text(merged.loc[incomplete, "last_hour"]) + " h",
            ),
            _rows(
                "h_ecart_journalier", merged[mismatch], value=price_gap[mismatch],
                detail="écart relatif de prix ; écart de volume : " + _text(volume_gap[mismatch]),
            ),
        ]
    )  # fmt: skip
    n_days = len(merged)
    stats = {
        "hourly_n_bars": float(merged["n_bars"].sum()),
        "hourly_complete_share": float(complete.sum() / max(n_days, 1)),
        "hourly_partial_first_days": float((partial & first_of_episode.to_numpy()).sum()),
        "hourly_partial_last_days": float((partial & last_of_episode.to_numpy() & ~first_of_episode.to_numpy()).sum()),
        "hourly_idle_share": float(merged["n_idle_bars"].sum() / max(merged["n_bars"].sum(), 1.0)),
        "hourly_exact_match_share": float((complete & ~mismatch).sum() / max(int(complete.sum()), 1)),
    }
    return issues, stats


# --------------------------------------------------------------------------------------
# Référentiel officiel de l'exchange
# --------------------------------------------------------------------------------------


def check_reference(
    listings: pd.DataFrame, reference: pd.DataFrame, cfg: Config
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare les dates déduites des bougies aux dates officielles (instantané de l'API).

    Le référentiel ne connaît que le DERNIER contrat à avoir porté chaque nom : on le
    compare donc au dernier épisode de ce nom dans nos données.
    """
    end = pd.Timestamp(cfg.data.end_date)
    day = pd.Timedelta(days=1)
    ref = reference[(reference["quote_asset"] == cfg.data.quote) & reference["contract_type"].str.contains("PERPETUAL")]
    ref = ref[ref["onboard_date"] <= end + day]  # contrats cotés après la fin de nos données : hors sujet
    last = listings.sort_values(["symbol", "episode"]).groupby("symbol").tail(1)
    both = ref.merge(last, on="symbol", how="outer", indicator=True)

    matched = both[both["_merge"] == "both"].copy()
    matched["onboard_day"] = matched["onboard_date"].dt.floor("D")
    matched["delivery_day"] = matched["delivery_date"].dt.floor("D")
    matched["listing_diff"] = (matched["first_date"] - matched["onboard_day"]).dt.days
    settled = matched["status_official"].eq("SETTLING") & (matched["delivery_day"] <= end)
    matched["delisting_diff"] = (matched["last_date"] - matched["delivery_day"]).dt.days.where(settled)
    expected = np.where(settled, "radié", "active")
    wrong_status = matched["status"] != expected

    late = matched["listing_diff"].abs() > 1
    off = matched["delisting_diff"].abs() > 1
    only_ref = both[both["_merge"] == "left_only"]
    only_data = both[(both["_merge"] == "right_only") & (both["status"] == "active")]
    issues = _concat(
        [
            _rows(
                "reference_date_cotation", matched[late], "first_date", value=matched.loc[late, "listing_diff"],
                detail="jours d'écart ; officiel : " + matched.loc[late, "onboard_date"].dt.strftime("%Y-%m-%d %H:%M"),
            ),
            _rows(
                "reference_date_radiation", matched[off], "last_date", value=matched.loc[off, "delisting_diff"],
                detail="jours d'écart ; officiel : " + matched.loc[off, "delivery_date"].dt.strftime("%Y-%m-%d %H:%M"),
            ),
            _rows(
                "reference_statut", matched[wrong_status], "last_date",
                detail="données : " + matched.loc[wrong_status, "status"] + " ; officiel : "
                + matched.loc[wrong_status, "status_official"],
            ),
            _rows("reference_absent", only_ref, "onboard_date", detail="dans le référentiel, absent des données"),
            _rows("reference_absent", only_data, "last_date", detail="actif dans les données, absent du référentiel"),
        ]
    )  # fmt: skip
    table = matched[
        ["symbol", "underlying_type", "status_official", "status", "onboard_date", "first_date",
         "listing_diff", "delivery_date", "last_date", "delisting_diff"]
    ]  # fmt: skip
    return issues, table.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Vue d'ensemble : cotations, radiations, biais du survivant
# --------------------------------------------------------------------------------------


def alive_by_day(listings: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Par jour : contrats cotés ce jour-là, selon qu'ils existent encore à la fin ou non."""
    days = pd.date_range(start, end, freq="D")
    out = pd.DataFrame({"date": days})
    for status, column in (("active", "still_listed"), ("radié", "delisted_since")):
        episodes = listings[listings["status"] == status]
        delta = pd.Series(0, index=days.append(pd.DatetimeIndex([end + pd.Timedelta(days=1)])))
        delta = delta.add(episodes["first_date"].value_counts(), fill_value=0)
        delta = delta.sub((episodes["last_date"] + pd.Timedelta(days=1)).value_counts(), fill_value=0)
        out[column] = delta.sort_index().cumsum().reindex(days).to_numpy().astype(int)
    return out


def survivorship_table(alive: pd.DataFrame) -> pd.DataFrame:
    """Au 1er janvier de chaque année : combien de contrats cotés, et combien ont disparu depuis."""
    rows = alive[(alive["date"].dt.month == 1) & (alive["date"].dt.day == 1)].copy()
    rows["listed"] = rows["still_listed"] + rows["delisted_since"]
    rows["share_delisted"] = rows["delisted_since"] / rows["listed"]
    return rows[["date", "listed", "delisted_since", "share_delisted"]].reset_index(drop=True)


def events_by_year(listings: pd.DataFrame) -> pd.DataFrame:
    """Nombre de cotations et de radiations par année."""
    listed = listings["first_date"].dt.year.value_counts().rename("listings")
    delisted = listings.loc[listings["status"] == "radié", "last_date"].dt.year.value_counts().rename("delistings")
    out = pd.concat([listed, delisted], axis=1).fillna(0).astype(int).sort_index()
    return out.rename_axis("year").reset_index()


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------


def _share_text(share: float) -> str:
    if share != share:  # NaN : la table n'existe pas
        return "table absente"
    return f"couvre {share:.1%} des journées cotées"


@dataclass
class QcResult:
    cfg: Config
    summary: dict[str, object]
    issues: pd.DataFrame  # détail des anomalies, holdout masqué pour les contrôles sensibles
    counts: pd.DataFrame  # une ligne par contrôle : niveau, nombre en recherche, nombre en holdout
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    report_path: Path | None = None

    @property
    def n_errors(self) -> int:
        errors = self.counts[self.counts["severity"] == ERROR]
        return int(errors["n_research"].sum() + errors["n_holdout"].sum())

    def console_summary(self) -> str:
        s = self.summary
        lines = [
            f"Contrôle qualité ({s['exchange']}, config {s['config']})",
            f"  période        : {s['first_date']} -> {s['last_date']} (holdout à partir du {s['holdout_start']})",
            f"  contrats       : {s['n_contracts']} noms, {s['n_episodes']} épisodes de cotation,"
            f" dont {s['n_delisted']} terminés avant la fin",
            f"  bougies        : {s['n_rows']:,} lignes propres ; {s['n_ghost_rows']:,} bougies fantômes écartées".replace(",", " "),
            f"  funding        : {_share_text(s['funding_coverage'])}",
            f"  open interest  : {_share_text(s['oi_coverage'])}",
            "",
            f"  {'contrôle':28s} {'niveau':12s} {'recherche':>10s} {'holdout':>9s}",
        ]  # fmt: skip
        for row in self.counts.itertuples():
            if row.n_research or row.n_holdout:
                lines.append(f"  {row.check:28s} {row.severity:12s} {row.n_research:>10d} {row.n_holdout:>9d}")
        lines.append("")
        lines.append(f"  erreurs : {self.n_errors}")
        return "\n".join(lines)


def load_reference(cfg: Config) -> pd.DataFrame | None:
    """Référentiel officiel des contrats, s'il existe pour cet exchange (config/reference/)."""
    reference = _load_reference(cfg)
    if reference is None:
        return None
    return reference.rename(columns={"status": "status_official"})


def run_checks(cfg: Config) -> QcResult:
    """Lance tous les contrôles et renvoie le résultat, sans écrire de fichier."""
    store = Store(cfg)
    q = cfg.quality
    holdout = pd.Timestamp(cfg.validation.holdout_start)
    end = pd.Timestamp(cfg.data.end_date)

    # Lecture complète, holdout compris : c'est un contrôle d'intégrité (voir le haut du fichier).
    klines = store.read(KLINES.name, include_holdout=True)
    raw = store.read(KLINES_RAW.name, include_holdout=True) if store.exists(KLINES_RAW.name) else klines
    empty_days = pd.DataFrame(columns=["symbol", "date"])
    tables: dict[str, pd.DataFrame] = {}

    kline_issues, holes = check_klines(klines, q)
    parts = [kline_issues]

    funding_share = float("nan")
    if store.exists(FUNDING.name):
        funding = store.read(FUNDING.name, include_holdout=True)
        parts.append(check_funding(funding, q))
        tables["funding_by_symbol"], tables["funding_by_month"] = coverage(klines, funding_days(funding), holdout)
        funding_share = tables["funding_by_month"]["n_covered"].sum() / max(len(klines), 1)
    else:
        tables["funding_by_symbol"], tables["funding_by_month"] = coverage(klines, empty_days, holdout)

    oi_share = float("nan")
    if store.exists(OPEN_INTEREST.name):
        oi = store.read(OPEN_INTEREST.name, include_holdout=True)
        parts.append(check_open_interest(oi, klines))
        tables["oi_by_symbol"], tables["oi_by_month"] = coverage(klines, oi, holdout)
        oi_share = tables["oi_by_month"]["n_covered"].sum() / max(len(klines), 1)
    else:
        tables["oi_by_symbol"], tables["oi_by_month"] = coverage(klines, empty_days, holdout)

    hourly_stats: dict[str, float] = {}
    if store.exists(HOURLY_BY_DAY.name):
        hourly_issues, hourly_stats = check_hourly(store.read(HOURLY_BY_DAY.name, include_holdout=True), klines)
        parts.append(hourly_issues)

    # Cotations et radiations. Les totaux portent sur tout l'historique ; le détail par
    # contrat est calculé avec les seules données de recherche (pas de radiation du holdout).
    listings_full = compute_listings(klines, end, q.episode_gap_days)
    research = klines[klines["date"] < holdout]
    tables["listings"] = compute_listings(research, holdout - pd.Timedelta(days=1), q.episode_gap_days)
    tables["alive_by_day"] = alive_by_day(listings_full, klines["date"].min(), end)
    tables["survivorship"] = survivorship_table(tables["alive_by_day"])
    tables["events_by_year"] = events_by_year(listings_full)
    tables["holes"] = holes[holes["last_missing"] < holdout].reset_index(drop=True)

    reference = load_reference(cfg)
    if reference is not None:
        ref_issues, ref_table = check_reference(listings_full, reference, cfg)
        parts.append(ref_issues)
        visible = ref_table["last_date"] < holdout
        tables["reference"] = ref_table[visible | ref_table["status"].eq("active")].reset_index(drop=True)

    issues = _concat(parts)
    in_holdout = issues["date"] >= holdout
    counts = []
    for check, (severity, table, description) in CHECKS.items():
        mine = issues["check"] == check
        counts.append(
            {
                "check": check, "table": table, "severity": severity,
                "n_research": int((mine & ~in_holdout).sum()), "n_holdout": int((mine & in_holdout).sum()),
                "description": description,
            }
        )  # fmt: skip
    masked = issues["check"].isin(MASKED_IN_HOLDOUT) & in_holdout
    issues = issues[~masked].sort_values(["check", "symbol", "date"]).reset_index(drop=True)

    sync = store.read_json("_sync_klines.json") or {}
    cleaning = sync.get("cleaning") or {}
    other_syncs = [store.read_json(f"_sync_{name}.json") or {} for name in ("funding", "open_interest")]
    ignored_files = sorted({key for report in [sync, *other_syncs] for key in report.get("ignored_files", [])})
    folders = raw["symbol"].unique()
    summary = {
        "exchange": cfg.data.exchange,
        "source": cfg.data.source,
        "config": cfg.fingerprint,
        "first_date": klines["date"].min().date().isoformat(),
        "last_date": klines["date"].max().date().isoformat(),
        "holdout_start": cfg.validation.holdout_start.isoformat(),
        "n_contracts": int(klines["symbol"].nunique()),
        "n_rows": int(len(klines)),
        "n_episodes": int(len(listings_full)),
        "n_delisted": int((listings_full["status"] == "radié").sum()),
        "n_relisted_names": int((listings_full.groupby("symbol").size() > 1).sum()),
        "n_folders": int(len(folders)),
        "n_settled_folders": int(sum("SETTLED" in str(name) for name in folders)),
        "n_raw_rows": int(len(raw)),
        "n_ghost_rows": int(cleaning.get("n_ghost_rows", (raw["volume"] <= 0).sum())),
        "n_ghost_trailing": cleaning.get("n_ghost_trailing"),
        "n_folder_duplicates": cleaning.get("n_folder_duplicates"),
        "n_folder_conflicts": cleaning.get("n_folder_conflicts"),
        "n_rows_filled": sync.get("n_rows_filled"),
        "n_funding_patched": other_syncs[0].get("n_rows_patched"),
        "ignored_files": ignored_files,
        "funding_coverage": float(funding_share),
        "oi_coverage": float(oi_share),
        "has_reference": reference is not None,
        "has_hourly": bool(hourly_stats),
        **hourly_stats,
    }
    return QcResult(cfg=cfg, summary=summary, issues=issues, counts=pd.DataFrame(counts), tables=tables)


def run_quality_control(cfg: Config) -> QcResult:
    """Lance les contrôles, puis écrit le rapport HTML et les fichiers CSV de détail."""
    from quantcrypto.reports.qc_report import write_report

    result = run_checks(cfg)
    result.report_path = write_report(result)
    return result
