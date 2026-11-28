"""Rapport HTML de la phase 2 : univers, features, horaires, contrôle anti look-ahead.

Ce rapport est purement descriptif. Il ne montre aucun lien entre une feature et un
rendement futur : ce premier regard-là sera déjà une expérience, à compter comme telle.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.ticker import MaxNLocator

from quantcrypto.features.diagnostics import ELIGIBLE, FeatureDiagnostics
from quantcrypto.reports import style
from quantcrypto.reports.html import CSS, figure, fmt_2, fmt_day, fmt_int, fmt_pct, fmt_pct2, table, tile

_BLUE, _GREY, _RED = (0x25, 0x7D, 0xE0), (0xEF, 0xEF, 0xEF), (0xEC, 0x46, 0x47)


def _floor_pct(value) -> str:
    """Pourcentage arrondi vers le bas : n'affiche « 100 % » que si c'est exactement vrai."""
    if value is None or pd.isna(value):
        return "–"
    return f"{int(value * 10000) / 100:.2f} %".replace(".", ",")


# --------------------------------------------------------------------------------------
# Figure : taille de l'univers
# --------------------------------------------------------------------------------------


def figure_universe(funnel: pd.DataFrame, research_start: pd.Timestamp, min_size: int, top_n: int) -> str:
    """Contrats éligibles et contrats retenus, jour par jour."""
    blue, orange = style.SERIES[0], style.SERIES[1]
    dates = funnel["date"]
    fig, ax = style.new_figure()
    ax.plot(dates, funnel[ELIGIBLE], color=blue, linewidth=style.LINE_WIDTH, label="éligibles après tous les filtres")
    ax.plot(dates, funnel["retenus"], color=orange, linewidth=style.LINE_WIDTH, label=f"retenus dans l'univers (au plus {top_n})")
    top = float(funnel[ELIGIBLE].max()) * 1.12
    ax.set_ylim(0, top)
    ax.set_xlim(dates.iloc[0] - pd.Timedelta(days=25), dates.iloc[-1] + pd.Timedelta(days=25))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Repères : la taille minimale exigée, et le premier jour utilisé par la recherche.
    ax.axhline(min_size, color=style.AXIS, linewidth=style.HAIRLINE, zorder=1)
    ax.text(dates.iloc[-1], min_size, f"minimum exigé : {min_size} ", ha="right", va="bottom", fontsize=8.5, color=style.INK_SOFT)
    ax.axvspan(dates.iloc[0] - pd.Timedelta(days=25), research_start, color=style.SHADE, zorder=0, linewidth=0)
    ax.text(
        research_start, top * 0.97, f" début de la recherche\n {research_start.date().isoformat()}",
        ha="left", va="top", fontsize=8.5, color=style.INK_SOFT, linespacing=1.3,
    )  # fmt: skip
    for column, offset in ((ELIGIBLE, 6), ("retenus", 6)):
        ax.annotate(
            fmt_int(funnel[column].iloc[-1]), xy=(dates.iloc[-1], funnel[column].iloc[-1]), xytext=(-4, offset),
            textcoords="offset points", ha="right", va="bottom", fontsize=9, color=style.INK,
        )  # fmt: skip
    style.legend(ax)
    style.title(
        ax,
        "Taille de l'univers, jour par jour",
        "Zone grisée : période trop pauvre en contrats, qui sert seulement d'historique aux fenêtres de calcul.",
    )
    return style.to_base64(fig)


# --------------------------------------------------------------------------------------
# Tableau coloré des corrélations
# --------------------------------------------------------------------------------------


def _mix(low: tuple[int, int, int], high: tuple[int, int, int], share: float) -> str:
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in zip(low, high))


def _heat_cell(value: float, diagonal: bool) -> str:
    if diagonal or pd.isna(value):
        return '<td style="color:#c2c2c2">–</td>'
    strength = min(abs(value), 1.0)
    background = _mix(_GREY, _RED if value > 0 else _BLUE, strength)
    ink = "#ffffff" if strength > 0.6 else "#191919"
    return f'<td style="background:{background};color:{ink}">{fmt_2(value)}</td>'


def heatmap(matrix: pd.DataFrame) -> str:
    """Tableau des corrélations : la couleur donne le signe et la force, le chiffre donne la valeur."""
    head = "<th></th>" + "".join(f'<th class="col">{html.escape(name)}</th>' for name in matrix.columns)
    rows = []
    for i, name in enumerate(matrix.index):
        cells = "".join(_heat_cell(matrix.iloc[i, j], i == j) for j in range(matrix.shape[1]))
        rows.append(f"<tr><th>{html.escape(name)}</th>{cells}</tr>")
    scale = '<p class="more">−1 <span class="legend-scale"></span> +1 &nbsp;·&nbsp; bleu : les deux features classent les contrats en sens inverse ; rouge : dans le même sens ; gris : sans rapport.</p>'
    return f'<div class="scroll"><table class="heat"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>{scale}'


def strongest_pairs(matrix: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    for i, left in enumerate(matrix.index):
        for j in range(i + 1, matrix.shape[1]):
            if abs(matrix.iloc[i, j]) >= threshold:
                rows.append({"left": left, "right": matrix.columns[j], "correlation": matrix.iloc[i, j]})
    pairs = pd.DataFrame(rows, columns=["left", "right", "correlation"])
    return pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------


def features_table(features: pd.DataFrame) -> str:
    """Tableau des features : définition et justification, disponibilité, valeurs manquantes, stabilité."""
    head = (
        "<th>Feature</th><th>Définition, et pourquoi elle pourrait compter</th>"
        "<th>Dernière donnée utilisée</th><th>Manquantes</th><th>Stabilité</th>"
    )
    rows = []
    for row in features.itertuples():
        formula = row.formula[:1].upper() + row.formula[1:]
        rows.append(
            "<tr>"
            f'<td><code>{html.escape(row.feature)}</code><div class="sub">{html.escape(row.family)}<br>'
            f"jeu : {html.escape(row.feature_set)}<br>depuis le {fmt_day(row.start)}</div></td>"
            f'<td>{html.escape(formula)}.<div class="sub">{html.escape(row.rationale)}</div></td>'
            f'<td>{html.escape(row.last_input[:1].upper() + row.last_input[1:])}.'
            f'<div class="sub">Signal disponible à {html.escape(row.available_at)}.</div></td>'
            f'<td class="num">{fmt_pct2(row.missing_share)}</td><td class="num">{fmt_2(row.persistence)}</td>'
            "</tr>"
        )
    columns = '<colgroup><col style="width:17%"><col style="width:41%"><col style="width:24%"><col style="width:9%"><col style="width:9%"></colgroup>'
    return f'<div class="scroll"><table>{columns}<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def console_summary(diag: FeatureDiagnostics) -> str:
    s = diag.summary
    features = diag.tables["features"]
    lines = [
        f"Features ({s['exchange']}, config {s['config']})",
        f"  période de recherche : {s['research_start']} -> {s['last_date']} (holdout non lu, à partir du {s['holdout_start']})",
        f"  panel                : {fmt_int(s['n_rows'])} lignes contrat x jour, {s['n_contracts']} contrats",
        f"  univers              : de {s['universe_min']} à {s['universe_max']} contrats par jour (minimum exigé : {s['min_size']})",
        f"  jeux de features     : base = {s['n_base_features']} ; with_oi = {s['n_base_features'] + s['n_oi_features']}, "
        f"à partir du {s['open_interest_start']} ; plus {s['n_regime_features']} variables de régime",
        f"  anti look-ahead      : {s['lookahead_cutoffs']} dates de coupure, {fmt_int(s['lookahead_rows_compared'])} lignes comparées, "
        + ("aucun écart" if s["lookahead_ok"] else "DES ÉCARTS : une feature regarde le futur"),
        "",
        f"  {'feature':16s} {'famille':18s} {'manquantes':>11s} {'stabilité':>10s}",
    ]
    for row in features.itertuples():
        lines.append(f"  {row.feature:16s} {row.family:18s} {fmt_pct2(row.missing_share):>11s} {fmt_2(row.persistence):>10s}")
    return "\n".join(lines)


def render(diag: FeatureDiagnostics) -> str:
    s, t = diag.summary, diag.tables
    research_start = pd.Timestamp(s["research_start"])
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_with_oi = s["n_base_features"] + s["n_oi_features"]

    tiles = "".join(
        [
            tile("Lignes du panel", fmt_int(s["n_rows"]), f"contrat x jour, du {s['research_start']} au {s['last_date']}"),
            tile("Contrats passés par l'univers", fmt_int(s["n_contracts"]), f"de {s['universe_min']} à {s['universe_max']} par jour"),
            tile("Jeu « base »", f"{s['n_base_features']} features", "sans open interest, dès le début"),
            tile("Jeu « with_oi »", f"{n_with_oi} features", f"à partir du {s['open_interest_start']}"),
            tile("Délai d'exécution", f"{s['delay_hours']} h", "après le calcul du signal, à minuit UTC"),
            tile(
                "Contrôle anti look-ahead", "aucun écart" if s["lookahead_ok"] else "ÉCARTS",
                f"{s['lookahead_cutoffs']} coupes, {fmt_int(s['lookahead_rows_compared'])} lignes comparées",
            ),
        ]
    )  # fmt: skip

    features = features_table(t["features"])
    pairs = table(
        strongest_pairs(t["correlations"]),
        {"left": ("Feature", None), "right": ("Feature", None), "correlation": ("Corrélation", fmt_2)},
        max_rows=None,
    )
    thresholds = table(
        t["size_thresholds"],
        {
            "min_size": ("Taille minimale", fmt_int), "first_reached": ("Atteinte pour la première fois", fmt_day),
            "never_below_since": ("Plus jamais manquée depuis", fmt_day),
        },
        max_rows=None,
    )  # fmt: skip
    by_day = t["universe_by_day"]
    monthly = by_day[by_day["date"].dt.day == 1]
    funnel_columns = {
        "date": ("Date", fmt_day), "cotés": ("Cotés", fmt_int), "type admis": ("Type admis", fmt_int),
        "historique suffisant": ("Historique suffisant", fmt_int), "volume suffisant": ("Volume suffisant", fmt_int),
        ELIGIBLE: ("Volatilité suffisante = éligibles", fmt_int), "retenus": ("Retenus", fmt_int),
    }  # fmt: skip
    cadence = table(
        t["funding_cadence"],
        {
            "year": ("Année", None), "payments": ("Paiements", fmt_int), "every_8h": ("Toutes les 8 h", fmt_pct),
            "every_4h": ("Toutes les 4 h", fmt_pct), "every_2h": ("Toutes les 2 h", fmt_pct), "every_1h": ("Toutes les heures", fmt_pct),
        },
        max_rows=None,
    )  # fmt: skip
    lookahead = table(
        t["lookahead"].assign(verdict=t["lookahead"]["ok"].map({True: "identique", False: "DIFFÉRENT"})),
        {
            "cutoff": ("Données coupées après le", fmt_day), "n_rows": ("Lignes comparées", fmt_int),
            "membership_differences": ("Écarts d'univers", fmt_int), "value_differences": ("Écarts de valeur", fmt_int),
            "verdict": ("Verdict", None),
        },
        max_rows=None,
    )  # fmt: skip

    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Univers et features – {html.escape(str(s["exchange"]))}</title><style>{CSS}</style></head>
<body><main>
<h1>Univers et features</h1>
<p class="lead">Exchange : {html.escape(str(s["exchange"]))} · config <code>{html.escape(str(s["config"]))}</code> ·
généré le {generated}</p>

<div class="tiles">{tiles}</div>

<div class="note">Ce rapport décrit les features. Il ne dit rien de ce qu'elles prédisent : aucun rendement futur n'y
figure. Le holdout (à partir du {html.escape(str(s["holdout_start"]))}) n'a pas été lu.</div>

<h2>1. Les features</h2>
<p>Chaque feature est d'abord calculée contrat par contrat, puis remplacée par son rang parmi les contrats de l'univers
du même jour, entre −0,5 et +0,5. « Manquantes » : part des lignes du panel où la valeur n'existe pas avant ce
classement ; une valeur manquante reçoit le rang neutre 0. « Stabilité » : corrélation entre le rang d'un contrat et
son rang de la veille ; proche de 1, le signal bouge peu et coûte peu en transactions ; proche de 0, il oblige à
tout retourner chaque jour.</p>
<div class="card">{features}</div>
<p>Deux jeux sont fournis pour la comparaison de la phase 4 : <code>base</code> ({s["n_base_features"]} features) et
<code>with_oi</code> ({n_with_oi} features). L'open interest n'existe dans les archives qu'à partir de décembre 2021 :
avant le {html.escape(str(s["open_interest_start"]))}, la feature n'a aucune valeur, pas même le rang neutre, et le
jeu <code>with_oi</code> ne contient aucune ligne. Un modèle ne peut donc pas se servir de son absence pour deviner
l'époque. Les variables de régime sont les mêmes pour tous les contrats d'un jour ; elles ne sont pas classées.</p>

<h2>2. Corrélations entre features</h2>
<p>Deux features très corrélées apportent presque la même information. Mesure faite sur les rangs, donc jour par jour.</p>
<div class="card">{heatmap(t["correlations"])}</div>
<h3>Paires dont la corrélation dépasse 0,5 en valeur absolue</h3>
{pairs}

<h2>3. Taille de l'univers</h2>
<p>Un contrat est éligible s'il est d'un type admis, cote sans interruption depuis {diag.cfg.universe.min_history_days} jours,
échange au moins {fmt_int(diag.cfg.universe.min_adv_usd)} USDT par jour en moyenne sur {diag.cfg.universe.liquidity_window} jours,
et dépasse le plancher de volatilité. On retient les {s["top_n"]} plus échangés.</p>
<div class="card">{figure(figure_universe(by_day, research_start, s["min_size"], s["top_n"]), "Taille de l'univers jour par jour")}
<details><summary>Entonnoir au premier jour de chaque mois (le détail jour par jour est dans universe_size.csv)</summary>
{table(monthly, funnel_columns, max_rows=None)}</details></div>
<h3>Quelle taille minimale, et donc quelle date de début ?</h3>
<p>Avec des groupes par déciles, un univers de 30 contrats ne met que 3 contrats dans chaque groupe extrême ; 50 en
met 5. Exiger 50 plutôt que 30 ne retire que six semaines de données.</p>
{thresholds}
<p>Réglage retenu : au moins {s["min_size"]} contrats, recherche à partir du {html.escape(str(s["research_start"]))}.</p>

<h2>4. Funding : la cadence réelle des paiements</h2>
<p>La cadence annoncée correspond à l'écart réel entre deux paiements dans {_floor_pct(s.get("funding_declared_matches_real"))}
des cas, et {fmt_int(s.get("funding_contracts_with_cadence_change"))} contrats sur {fmt_int(s.get("funding_n_contracts"))} en ont
changé au moins une fois. Supposer « trois paiements par jour » serait donc faux pour une grande partie des années
récentes. Les features comme les futurs coûts additionnent les paiements réellement tombés.</p>
<div class="card">{cadence}</div>

<h2>5. Horaires</h2>
<div class="card"><div class="scroll"><table><thead><tr><th>Donnée</th><th>Arrêtée à (UTC)</th><th>Sert à</th></tr></thead><tbody>
<tr><td>Bougie journalière du jour J : clôture et volume en USDT</td><td>J 23:59:59.999</td><td>momentum, retournement, volatilité, volume, univers, régime</td></tr>
<tr><td>Paiements de funding du jour J</td><td>dernier paiement à 16:00, 20:00 ou 23:00 selon la cadence</td><td>funding</td></tr>
<tr><td>Open interest du jour J</td><td>relevé de 23:55</td><td>open interest</td></tr>
<tr><td><b>Calcul du signal</b></td><td><b>J + 1 à 00:00</b></td><td>toutes les features du jour J sont alors connues</td></tr>
<tr><td><b>Exécution</b></td><td><b>J + 1 à 00:00 + {s["delay_hours"]} h</b></td><td>délai réglable : <code>execution.delay_hours</code></td></tr>
</tbody></table></div></div>
<p>Le paiement de funding de J + 1 à 00:00, qui tombe à l'instant même du calcul, est rangé dans le jour J + 1 :
le signal du jour J ne l'utilise pas. Le marché ne ferme jamais, donc l'ouverture de J + 1 est le prix de clôture
de J. Exécuter « à l'ouverture suivante » reviendrait à traiter au prix qui a servi au calcul : d'où le délai.</p>

<h2>6. Contrôle anti look-ahead sur les vraies données</h2>
<p>Pour chaque date, le panel est recalculé avec les données coupées à cette date, comme si le futur n'existait
pas encore, puis comparé au panel complet : mêmes contrats dans l'univers, mêmes valeurs, au bit près.</p>
<div class="card">{lookahead}</div>

<p class="lead" style="margin-top:40px">Fichiers de détail dans le même dossier : <code>features.csv</code>,
<code>correlations.csv</code>, <code>universe_size.csv</code>, <code>funding_cadence.csv</code>, <code>lookahead.csv</code>.</p>
</main></body></html>
"""


def write_report(diag: FeatureDiagnostics) -> Path:
    """Écrit le rapport HTML, les fichiers CSV de détail et une copie du panel pour consultation."""
    cfg = diag.cfg
    directory = cfg.reports_dir / "features" / cfg.data.exchange
    directory.mkdir(parents=True, exist_ok=True)
    exports = {
        "features": "features.csv", "universe_by_day": "universe_size.csv",
        "funding_cadence": "funding_cadence.csv", "lookahead": "lookahead.csv",
    }  # fmt: skip
    for name, filename in exports.items():
        diag.tables[name].to_csv(directory / filename, index=False, encoding="utf-8-sig")
    diag.tables["correlations"].to_csv(directory / "correlations.csv", encoding="utf-8-sig")

    # Copie du panel, pour l'ouvrir dans un notebook. Le code, lui, le recalcule toujours.
    panel_dir = cfg.data_dir / "features" / cfg.data.exchange
    panel_dir.mkdir(parents=True, exist_ok=True)
    diag.panel.data.reset_index().to_parquet(panel_dir / "panel.parquet", index=False)

    path = directory / "features_report.html"
    path.write_text(render(diag), encoding="utf-8")
    return path
