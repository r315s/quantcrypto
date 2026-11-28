"""Rapport HTML du contrôle qualité : un seul fichier, lisible hors ligne.

Chaque figure est suivie de son tableau de chiffres : la figure donne la forme, le tableau
donne les valeurs exactes.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

from quantcrypto.data.quality import ERROR, MASKED_IN_HOLDOUT, QcResult
from quantcrypto.reports import style
from quantcrypto.reports.html import CSS as _CSS
from quantcrypto.reports.html import figure as _figure
from quantcrypto.reports.html import fmt_day as _day
from quantcrypto.reports.html import fmt_int as _int
from quantcrypto.reports.html import fmt_num as _num
from quantcrypto.reports.html import fmt_pct as _pct
from quantcrypto.reports.html import fmt_signed_pct as _signed_pct
from quantcrypto.reports.html import table as _table
from quantcrypto.reports.html import tile as _tile

_ROUND_STEPS = [1, 2, 5, 10]  # graduations rondes : 0 / 100 / 200, jamais 0 / 80 / 160
_X_PAD = pd.Timedelta(days=25)  # marge à gauche : évite que la première date touche le zéro de l'axe vertical


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def _shade_holdout(ax, start: pd.Timestamp, end: pd.Timestamp, top: float) -> None:
    ax.axvspan(start, end, color=style.SHADE, zorder=0, linewidth=0)
    ax.text(
        start + (end - start) / 2, top, "holdout\n(verrouillé)",
        ha="center", va="top", fontsize=8, color=style.INK_SOFT, linespacing=1.3,
    )  # fmt: skip


def _year_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def figure_alive(alive: pd.DataFrame, holdout: pd.Timestamp) -> str:
    """Contrats cotés chaque jour, selon qu'ils existent encore à la fin des données ou non."""
    blue, orange = style.SERIES[0], style.SERIES[1]
    total = alive["still_listed"] + alive["delisted_since"]
    end = alive["date"].iloc[-1]
    fig, ax = style.new_figure()
    ax.fill_between(alive["date"], 0, alive["still_listed"], color=blue, alpha=0.12, linewidth=0)
    ax.fill_between(alive["date"], alive["still_listed"], total, color=orange, alpha=0.14, linewidth=0)
    ax.plot(alive["date"], alive["still_listed"], color=blue, linewidth=style.LINE_WIDTH, label="encore cotés à la fin des données")
    ax.plot(alive["date"], total, color=orange, linewidth=style.LINE_WIDTH, label="disparus depuis (bande du haut)")
    ax.set_ylim(0, float(total.max()) * 1.12)
    ax.set_xlim(alive["date"].iloc[0] - _X_PAD, end)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=_ROUND_STEPS, integer=True))
    _year_axis(ax)
    _shade_holdout(ax, holdout, end, ax.get_ylim()[1] * 0.98)
    style.legend(ax)
    style.title(
        ax,
        "Contrats cotés chaque jour",
        "La bande orange compte les contrats cotés ce jour-là qui n'existent plus à la fin des données.",
    )
    return style.to_base64(fig)


def figure_events(events: pd.DataFrame) -> str:
    """Cotations et radiations par année (barres groupées)."""
    blue, orange = style.SERIES[0], style.SERIES[1]
    fig, ax = style.new_figure()
    years = events["year"].to_numpy()
    top = float(max(events["listings"].max(), events["delistings"].max()))
    ax.set_xlim(years.min() - 0.6, years.max() + 0.6)
    ax.set_ylim(0, top * 1.15)
    ax.set_xticks(years)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=_ROUND_STEPS, integer=True))
    width, gap = 0.20, 0.025
    style.rounded_bars(ax, years - (width + gap) / 2, events["listings"], width, blue, "cotations")
    style.rounded_bars(ax, years + (width + gap) / 2, events["delistings"], width, orange, "radiations")
    for column, offset in (("listings", -1), ("delistings", 1)):  # on n'étiquette que le maximum de chaque série
        row = events.loc[events[column].idxmax()]
        ax.annotate(
            _int(row[column]), xy=(row["year"] + offset * (width + gap) / 2, row[column]),
            xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=style.INK,
        )  # fmt: skip
    style.legend(ax)
    style.title(
        ax,
        "Cotations et radiations par année",
        "Une radiation = la fin d'un épisode de cotation. La dernière année est incomplète.",
    )
    return style.to_base64(fig)


def figure_coverage(funding: pd.DataFrame, oi: pd.DataFrame, holdout: pd.Timestamp) -> str:
    """Part des journées cotées couvertes par le funding et par l'open interest, mois par mois."""
    fig, ax = style.new_figure()
    last = max(funding["month"].max(), oi["month"].max())
    series = (("funding", funding, style.SERIES[0]), ("open interest", oi, style.SERIES[1]))
    for label, table, color in series:
        ax.plot(table["month"], table["share"], color=color, linewidth=style.LINE_WIDTH, label=label)
        ax.plot(
            table["month"].iloc[-1:], table["share"].iloc[-1:], "o", color=color,
            markersize=8 * style.PX, markeredgecolor=style.SURFACE, markeredgewidth=2 * style.PX, clip_on=False,
        )  # fmt: skip
    ax.set_ylim(0, 1.08)
    ax.set_xlim(funding["month"].min() - _X_PAD, last + _X_PAD)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    _year_axis(ax)
    _shade_holdout(ax, holdout, last + _X_PAD, 0.30)
    # Les deux courbes finissent souvent au même niveau : on donne les valeurs finales dans la légende
    # plutôt que deux étiquettes superposées en bout de ligne.
    handles, labels = ax.get_legend_handles_labels()
    labels = [f"{label} ({_pct(table['share'].iloc[-1])} le dernier mois)" for label, (_, table, _) in zip(labels, series)]
    style.legend(ax, handles, labels)
    style.title(
        ax,
        "Couverture du funding et de l'open interest",
        "Part des journées cotées (contrat × jour) pour lesquelles la donnée existe, par mois.",
    )
    return style.to_base64(fig)


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------

def _counts_table(result: QcResult) -> str:
    rows = []
    for row in result.counts.itertuples():
        marker = "✕ erreur" if row.severity == ERROR else ("! à examiner" if row.severity != "info" else "info")
        badge_class = "badge error" if row.severity == ERROR and (row.n_research or row.n_holdout) else "badge"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(row.check)}</code></td>"
            f"<td>{html.escape(row.table)}</td>"
            f'<td><span class="{badge_class}">{marker}</span></td>'
            f'<td class="num">{_int(row.n_research)}</td>'
            f'<td class="num">{_int(row.n_holdout)}</td>'
            f"<td>{html.escape(row.description)}</td>"
            "</tr>"
        )
    head = "<th>Contrôle</th><th>Table</th><th>Niveau</th><th>Recherche</th><th>Holdout</th><th>Ce qui est vérifié</th>"
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _issue_sections(result: QcResult) -> str:
    """Un bloc dépliable par contrôle ayant au moins un cas visible."""
    blocks = []
    for row in result.counts.itertuples():
        cases = result.issues[result.issues["check"] == row.check]
        if cases.empty:
            continue
        ordered = cases.reindex(cases["value"].abs().sort_values(ascending=False, na_position="last").index)
        table = _table(
            ordered,
            {"symbol": ("Contrat", None), "date": ("Date", _day), "value": ("Valeur", _num), "detail": ("Détail", None)},
        )
        hidden = ""
        if row.check in MASKED_IN_HOLDOUT and row.n_holdout:
            hidden = f'<p class="more">{_int(row.n_holdout)} cas pendant le holdout : détail masqué.</p>'
        blocks.append(
            f"<details><summary><code>{html.escape(row.check)}</code> : {_int(len(cases))} cas visibles, "
            f"classés par valeur décroissante</summary>{table}{hidden}</details>"
        )
    return "".join(blocks) or '<p class="none">Aucune anomalie.</p>'


def _hourly_section(s: dict) -> str:
    """Résumé du contrôle des bougies horaires (prix d'exécution du backtest)."""
    if not s.get("has_hourly"):
        return '<p class="none">Bougies horaires non téléchargées (jeu de données <code>klines_1h</code>).</p>'
    rows = pd.DataFrame(
        [
            ("Bougies horaires sur les journées cotées", _int(s["hourly_n_bars"]), "les heures de journées sans cotation sont écartées, comme en journalier"),
            ("Journées cotées qui ont leurs 24 heures", _pct(s["hourly_complete_share"]), "le reste : premiers et derniers jours d'un épisode, et les anomalies listées plus haut"),
            ("Premiers jours d'épisode incomplets", _int(s["hourly_partial_first_days"]), "contrat coté en cours de journée : normal"),
            ("Derniers jours d'épisode incomplets", _int(s["hourly_partial_last_days"]), "contrat radié en cours de journée : normal"),
            ("Journées complètes identiques à la bougie journalière", _pct(s["hourly_exact_match_share"]), "ouverture, plus haut, plus bas, clôture et volume en USDT recalculés à partir des 24 heures"),
            ("Heures sans aucune transaction", _pct(s["hourly_idle_share"]), "le prix affiché est alors le dernier prix connu"),
        ],
        columns=["what", "value", "note"],
    )  # fmt: skip
    table = _table(rows, {"what": ("Contrôle", None), "value": ("Résultat", None), "note": ("Remarque", None)}, max_rows=None)
    return (
        "<p>Les bougies horaires donnent le prix d'exécution du backtest. Elles suivent les mêmes épisodes de "
        "cotation que les bougies journalières, qui font foi : mêmes contrats radiés, mêmes journées.</p>"
        f'<div class="card">{table}</div>'
    )


def render(result: QcResult) -> str:
    s, t = result.summary, result.tables
    holdout = pd.Timestamp(s["holdout_start"])
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    tiles = "".join(
        [
            _tile("Contrats (noms distincts)", _int(s["n_contracts"]), f"{_int(s['n_episodes'])} épisodes de cotation"),
            _tile("Épisodes terminés avant la fin", _int(s["n_delisted"]), "contrats radiés : ils restent dans les données"),
            _tile("Bougies journalières propres", _int(s["n_rows"]), f"du {s['first_date']} au {s['last_date']}"),
            _tile("Bougies fantômes écartées", _int(s["n_ghost_rows"]), "journées sans aucune transaction"),
            _tile("Couverture du funding", _pct(s["funding_coverage"]), "part des journées cotées"),
            _tile("Couverture de l'open interest", _pct(s["oi_coverage"]), "part des journées cotées"),
            _tile("Erreurs", _int(result.n_errors), "règles d'intégrité violées"),
        ]
    )  # fmt: skip

    cleaning = pd.DataFrame(
        [
            ("Dossiers de contrats dans la source", s["n_folders"], f"dont {_int(s['n_settled_folders'])} dossiers « SETTLED » (anciens contrats)"),
            ("Lignes brutes", s["n_raw_rows"], "une ligne = un contrat, un jour"),
            ("Jours comblés avec les fichiers journaliers", s["n_rows_filled"], "absents des fichiers mensuels de Binance"),
            ("Bougies fantômes écartées", s["n_ghost_rows"], f"volume nul ; dont {_int(s['n_ghost_trailing'])} après la dernière transaction du contrat"),
            ("Doublons entre dossiers d'un même contrat", s["n_folder_duplicates"], "même jour présent dans le dossier d'origine et dans un dossier SETTLED"),
            ("Conflits entre dossiers", s["n_folder_conflicts"], "même jour, valeurs différentes : le dossier d'origine l'emporte"),
            ("Bougies propres", s["n_rows"], f"{_int(s['n_contracts'])} contrats"),
            ("Paiements de funding ajoutés par correctif", s["n_funding_patched"], "absents de la source, repris de l'API officielle (voir le README)"),
            ("Fichiers de la source ignorés", len(s["ignored_files"]), "nom de fichier sans date valide : " + (", ".join(key.rsplit("/", 1)[-1] for key in s["ignored_files"]) or "aucun")),
        ],
        columns=["step", "n", "note"],
    )  # fmt: skip

    survivorship = _table(
        t["survivorship"],
        {
            "date": ("Au 1er janvier", _day),
            "listed": ("Contrats cotés", _int),
            "delisted_since": ("Disparus depuis", _int),
            "share_delisted": ("Part disparue", _pct),
        },
        max_rows=None,
    )
    events = _table(
        t["events_by_year"],
        {"year": ("Année", None), "listings": ("Cotations", _int), "delistings": ("Radiations", _int)},
        max_rows=None,
    )
    relisted = t["listings"][t["listings"].groupby("symbol")["episode"].transform("max") > 0]
    relisted_table = _table(
        relisted,
        {
            "symbol": ("Contrat", None), "episode": ("Épisode", _int), "first_date": ("Début", _day),
            "last_date": ("Fin", _day), "n_days": ("Jours cotés", _int), "n_missing_days": ("Jours manquants", _int),
            "status": ("Statut à la fin de la recherche", None),
        },
        max_rows=60,
    )  # fmt: skip
    holes = _table(
        t["holes"].sort_values("n_days", ascending=False),
        {
            "symbol": ("Contrat", None), "first_missing": ("Premier jour absent", _day),
            "last_missing": ("Dernier jour absent", _day), "n_days": ("Durée (jours)", _int),
            "price_jump": ("Reprise / dernier prix", _signed_pct), "kind": ("Lecture", None),
        },
        max_rows=40,
    )  # fmt: skip

    def coverage_table(table: pd.DataFrame) -> str:
        partial = table[table["share"] < 1]
        return _table(
            partial,
            {
                "symbol": ("Contrat", None), "n_days": ("Jours cotés", _int), "n_covered": ("Jours couverts", _int),
                "share": ("Couverture", _pct), "first_missing": ("Premier jour sans donnée", _day),
                "last_missing": ("Dernier jour sans donnée", _day),
            },
        )  # fmt: skip

    reference_html = '<p class="none">Pas de référentiel officiel pour cet exchange (config/reference/).</p>'
    if "reference" in t:
        ref = t["reference"]
        by_type = ref.groupby("underlying_type").size().rename("n").reset_index().sort_values("n", ascending=False)
        exact = int((ref["listing_diff"].abs() <= 1).sum())
        reference_html = (
            f"<p>{_int(len(ref))} contrats visibles comparés à la liste officielle de l'exchange. "
            f"Date de première bougie à un jour près de la date de cotation officielle : {_int(exact)} sur {_int(len(ref))}.</p>"
            + _table(by_type, {"underlying_type": ("Type de sous-jacent (officiel)", None), "n": ("Contrats", _int)}, max_rows=None)
        )

    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Contrôle qualité des données – {html.escape(str(s["exchange"]))}</title><style>{_CSS}</style></head>
<body><main>
<h1>Contrôle qualité des données</h1>
<p class="lead">Exchange : {html.escape(str(s["exchange"]))} · source : {html.escape(str(s["source"]))} ·
config <code>{html.escape(str(s["config"]))}</code> · généré le {generated}</p>

<div class="tiles">{tiles}</div>

<div class="note">Les contrôles d'intégrité portent sur toutes les dates. Tout ce qui révèle ce qui est arrivé
à un contrat à partir du {html.escape(str(s["holdout_start"]))} (holdout) n'apparaît qu'en nombre, sans détail.</div>

<h2>1. Ce que le nettoyage a fait</h2>
<p>Chaque règle est comptée. Aucun prix n'est modifié ni supprimé parce qu'il serait « trop extrême ».</p>
<div class="card">{_table(cleaning, {"step": ("Étape", None), "n": ("Nombre", _int), "note": ("Remarque", None)}, max_rows=None)}</div>

<h2>2. Contrats disparus et biais du survivant</h2>
<p>Si l'on ne gardait que les contrats encore cotés aujourd'hui, on effacerait du passé tous ceux qui ont
mal fini. Le tableau dit quelle part des contrats cotés à une date donnée a disparu depuis.</p>
<div class="card">{_figure(figure_alive(t["alive_by_day"], holdout), "Contrats cotés chaque jour")}
<details><summary>Chiffres</summary>{survivorship}</details></div>
<div class="card">{_figure(figure_events(t["events_by_year"]), "Cotations et radiations par année")}
<details><summary>Chiffres</summary>{events}</details></div>
<h3>Noms réutilisés (plusieurs épisodes de cotation)</h3>
<p>{_int(s["n_relisted_names"])} noms ont été cotés, radiés, puis recotés. Détail sur la période de recherche :</p>
<details><summary>Voir les épisodes</summary>{relisted_table}</details>

<h2>3. Résultat des contrôles</h2>
<div class="card">{_counts_table(result)}</div>
<h3>Détail par contrôle</h3>
{_issue_sections(result)}

<h2>4. Trous dans les historiques</h2>
<p>Jours sans cotation au milieu de l'historique d'un nom. Au-delà de {_int(result.cfg.quality.episode_gap_days)} jours,
on considère que le contrat a été radié puis recoté. La colonne « reprise » compare le prix de reprise au dernier
prix connu : un écart énorme signale un changement d'échelle (ce n'est plus le même contrat).</p>
<details open><summary>Trous sur la période de recherche</summary>{holes}</details>

<h2>5. Couverture du funding et de l'open interest</h2>
<div class="card">{_figure(figure_coverage(t["funding_by_month"], t["oi_by_month"], holdout), "Couverture du funding et de l'open interest")}</div>
<h3>Contrats dont le funding est incomplet</h3>
{coverage_table(t["funding_by_symbol"])}
<h3>Contrats dont l'open interest est incomplet</h3>
{coverage_table(t["oi_by_symbol"])}

<h2>6. Comparaison avec la liste officielle de l'exchange</h2>
{reference_html}

<h2>7. Bougies horaires</h2>
{_hourly_section(s)}

<p class="lead" style="margin-top:40px">Fichiers de détail dans le même dossier : <code>issues.csv</code>, <code>listings.csv</code>,
<code>holes.csv</code>, <code>funding_coverage.csv</code>, <code>oi_coverage.csv</code>, <code>reference_check.csv</code>.</p>
</main></body></html>
"""


def write_report(result: QcResult) -> Path:
    """Écrit le rapport HTML et les fichiers CSV de détail. Renvoie le chemin du rapport."""
    directory = result.cfg.reports_dir / "qc" / result.cfg.data.exchange
    directory.mkdir(parents=True, exist_ok=True)
    result.issues.to_csv(directory / "issues.csv", index=False, encoding="utf-8-sig")
    exports = {
        "listings": "listings.csv", "holes": "holes.csv", "funding_by_symbol": "funding_coverage.csv",
        "oi_by_symbol": "oi_coverage.csv", "reference": "reference_check.csv",
    }  # fmt: skip
    for name, filename in exports.items():
        if name in result.tables:
            result.tables[name].to_csv(directory / filename, index=False, encoding="utf-8-sig")
    path = directory / "qc_report.html"
    path.write_text(render(result), encoding="utf-8")
    return path
