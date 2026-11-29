"""Rapport final (phase 5) : robustesse du funding, lecture unique du holdout, verdict et paper trading."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantcrypto.config import Config
from quantcrypto.models.holdout import EQUAL, ML_MODEL, paper_trading
from quantcrypto.models.study import BTC
from quantcrypto.reports import style
from quantcrypto.reports.backtest_report import _heat, _heat_table, _money_axis, _pct, _signed
from quantcrypto.reports.html import CSS, figure, fmt_2, fmt_int, tile
from quantcrypto.reports.phase4_report import _num, _row, _table, _yes

NAMES = {"funding": "funding", ML_MODEL: "LightGBM depuis 2022", BTC: "BTC acheté et conservé", EQUAL: "univers équipondéré"}
PARTS = {
    "price_long": "prix, achats", "price_short": "prix, ventes", "funding_long": "funding, achats", "funding_short": "funding, ventes",
    "fees": "frais", "slippage": "slippage", "delisting": "radiations", "net": "après coûts",
}  # fmt: skip


def report_dir(cfg: Config) -> Path:
    return cfg.reports_dir / "phase5" / cfg.data.exchange


def robustness_section(tables: dict[str, pd.DataFrame]) -> str:
    summary = tables["summary"]
    rows = []
    for item in summary.itertuples():
        rows.append(
            _row(
                [
                    f"<td>{html.escape(item.theme)}</td>", f"<td>{html.escape(item.variant)}</td>", _num(f"× {item.multiplier:g}"),
                    _num(_signed(item.gross_sharpe, 2)), _heat(item.net_sharpe, 2.0, _signed(item.net_sharpe, 2)),
                    _num(_pct(item.annual_return, signed=True)), _num(_pct(item.max_drawdown)), _num(_pct(item.funding, signed=True)),
                    _num(_pct(item.fees_and_slippage, signed=True)), _num(_pct(item.turnover)),
                ]
            )
        )  # fmt: skip
    head = ["Thème", "Variante", "Coûts", "Sharpe avant coûts", "Sharpe après coûts", "Rendement composé par an", "Pire chute",
            "Funding encaissé par an", "Frais et slippage par an", "Rotation par jour"]  # fmt: skip
    years = tables["years"]
    year_rows = [
        _row([f"<td>{int(y.year)}</td>", _num(fmt_int(y.n_days)), _heat(y.net_sharpe, 2.0, _signed(y.net_sharpe, 2)),
              _num(_pct(y.net_return, signed=True)), _num(_pct(y.max_drawdown))])
        for y in years.itertuples()
    ]  # fmt: skip
    regimes = tables["regimes"]
    regime_rows = [
        _row([f"<td>{html.escape(r.regime)}</td>", _num(fmt_int(r.n_months)), _num(fmt_int(r.n_days)),
              _heat(r.sharpe, 2.0, _signed(r.sharpe, 2)), _num(_pct(r.annual_mean, signed=True)), _num(_pct(r.hit_rate, digits=0)),
              _num(_pct(r.btc_annual_mean, signed=True))])
        for r in regimes.itertuples()
    ]  # fmt: skip
    decomposition = tables["decomposition"].set_index("period")[list(PARTS)].rename(columns=PARTS)
    top = ", ".join(f"<code>{html.escape(s)}</code>" for s in tables["top_contracts"]["symbol"])
    return f"""
<h3>Capital, coûts, plafond, contrats exclus</h3>
<div class="card">{_table(head, rows)}</div>
<p class="more">Les 10 contrats exclus ensemble (ceux qui ont le plus rapporté) : {top}.</p>
<h3>Année par année (1 000 USD, coûts × 1)</h3>
<div class="card">{_table(["Année", "Jours", "Sharpe après coûts", "Rendement de l'année", "Pire chute"], year_rows)}</div>
<h3>Selon l'état du marché</h3>
<p>Chaque mois est classé d'après BTC sur ce mois : haussier au-delà de +10 %, baissier en dessous de −10 %, latéral entre les
deux. Ce classement regarde le mois entier : il décrit, il ne permet pas de trader.</p>
<div class="card">{_table(["Régime", "Mois", "Jours", "Sharpe après coûts", "Rendement moyen par an", "Jours gagnants", "BTC, rendement moyen par an"], regime_rows)}</div>
<h3>D'où vient le gain ?</h3>
<p>En points de capital par an. Les colonnes s'additionnent : prix et funding, des deux côtés, moins les coûts, donnent
le résultat après coûts.</p>
<div class="card">{_heat_table(decomposition, 0.3, lambda v: _pct(v, signed=True), "Période")}</div>"""



def holdout_figure(saved: dict) -> str:
    import matplotlib.dates as mdates

    fig, ax = style.new_figure(height=4.2)
    fig.subplots_adjust(top=0.72)
    for (name, equity), color in zip(saved["equity"].items(), style.SERIES):
        equity = equity.dropna()
        ax.plot(equity, color=color, linewidth=style.LINE_WIDTH, label=f"{NAMES[name]} (× {fmt_2(equity.iloc[-1])})")
    ax.axhline(1.0, color=style.AXIS, linewidth=style.HAIRLINE, zorder=1)
    _money_axis(ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    style.legend(ax, ncol=2)
    style.title(ax, f"Holdout : {saved['start']} → {saved['end']}, après coûts", "Compte neuf de 1 000 USD pour chaque stratégie. Échelle logarithmique.")
    return style.to_base64(fig)


def _result(saved: dict, name: str, multiplier: float = 1.0) -> pd.Series:
    results = saved["results"]
    return results[(results["name"] == name) & (results["multiplier"] == multiplier)].iloc[0]


def holdout_section(saved: dict) -> str:
    rows = []
    for item in saved["results"].itertuples():
        rows.append(
            _row(
                [
                    f"<td>{html.escape(NAMES[item.name])}</td>", _num(f"× {item.multiplier:g}"), _num(_signed(item.gross_sharpe, 2)),
                    _heat(item.net_sharpe, 2.0, _signed(item.net_sharpe, 2)), _num(_pct(item.total_return, signed=True)),
                    _num(_pct(item.max_drawdown)), _num(_pct(item.gross, signed=True)), _num(_pct(item.funding, signed=True)),
                    _num(_signed(item.beta, 2)), _num(f"{item.final_equity_usd:,.0f} USD".replace(",", " ")),
                ]
            )
        )  # fmt: skip
    head = ["Stratégie", "Coûts", "Sharpe avant coûts", "Sharpe après coûts", "Rendement sur l'année", "Pire chute",
            "Prix (par an)", "Funding encaissé (par an)", "Bêta BTC", "Capital final"]  # fmt: skip
    monthly = saved["monthly"].rename(columns=NAMES)
    c, ic, cov = saved["consistency"], saved["ml_ic"], saved["coverage"]
    return f"""
<div class="card">{_table(head, rows)}</div>
<div class="card">{figure(holdout_figure(saved), "Capital sur le holdout")}</div>
<h3>Mois par mois (après coûts × 1)</h3>
<div class="card">{_heat_table(monthly.T, 0.2, lambda v: _pct(v, signed=True, digits=0), "Stratégie")}</div>
<h3>Contrôles</h3>
<ul>
<li>Le funding rejoué sur la période de recherche, avec les données du holdout chargées, donne un Sharpe de
{_signed(c["replayed_sharpe"], 4)}, contre {_signed(c["phase4_sharpe"], 4)} en phase 4 : {"identique" if c["identical"] else "DIFFÉRENT, à examiner"}.
Ni le moteur ni les données du passé n'ont bougé.</li>
<li>IC hors échantillon de LightGBM sur le holdout : {_signed(ic["mean_ic"], 3)} (t = {_signed(ic["t_stat"], 1)}, {fmt_int(ic["n_days"])} jours).</li>
<li>Contrats tradés par le funding sur le holdout : {fmt_int(cov["traded"])}, dont {fmt_int(cov["default_rules"])} sans règle officielle.</li>
</ul>"""


def conclusions(tables: dict[str, pd.DataFrame], saved: dict, paper: dict) -> str:
    summary, years, parts = tables["summary"], tables["years"], tables["decomposition"].set_index("period")
    base = summary[(summary["variant"] == "1 000 USD") & (summary["multiplier"] == 1.0)].iloc[0]
    top = summary[summary["variant"].str.startswith("sans les")].iloc[0]
    last = years.iloc[-1]
    f1, ml, btc, equal = (_result(saved, n) for n in ("funding", ML_MODEL, BTC, EQUAL))
    y25 = parts.loc[str(int(last["year"]))]
    return f"""
<h2>Conclusions</h2>
<p><b>1. Sur le passé, le funding avait l'air solide.</b> Sharpe de {_signed(base["net_sharpe"], 2)} après coûts sur cinq ans, et
il résistait à des coûts doublés ou triplés, à un capital cent fois plus gros, à un plafond différent. Mais deux signaux
d'alerte étaient déjà là : sans les 10 contrats qui ont le plus rapporté, il ne gagnait plus rien sur les prix (Sharpe
avant coûts {_signed(top["gross_sharpe"], 2)}) et ne vivait que du funding encaissé ; et {int(last["year"])} était déjà négative
(Sharpe {_signed(last["net_sharpe"], 2)}).</p>
<p><b>2. Sur le holdout, il a échoué nettement.</b> {_pct(f1["total_return"], signed=True)} sur l'année, Sharpe
{_signed(f1["net_sharpe"], 2)}, pire chute {_pct(f1["max_drawdown"])}. C'est un échec au sens des critères écrits avant la lecture.
Le portefeuille a bien encaissé beaucoup de funding ({_pct(f1["funding"], signed=True)} par an), mais il a perdu bien davantage
sur les prix ({_pct(f1["gross"], signed=True)} par an).</p>
<p><b>3. Explication la plus probable (une hypothèse, pas une preuve).</b> La stratégie achète les contrats dont le funding est
très bas, c'est-à-dire ceux que beaucoup de gens vendent à découvert. Elle est payée pour les détenir, mais si ces vendeurs
ont raison, le prix baisse plus vite que le funding ne rapporte. On le voyait déjà en {int(last["year"])}, sur les données de
recherche : côté achats, {_pct(y25["funding_long"], signed=True)} par an de funding, mais {_pct(y25["price_long"], signed=True)} sur les
prix. Le détail contrat par contrat du holdout n'a pas été examiné : une seconde lecture des données du holdout a été
refusée par les garde-fous de l'outil, et elle aurait de toute façon été hors protocole.</p>
<p><b>4. Le modèle d'apprentissage échoue aussi, de façon symétrique.</b> Son classement reste bon sur le holdout
(IC {_signed(saved["ml_ic"]["mean_ic"], 3)}) et il gagne même sur les prix ({_pct(ml["gross"], signed=True)} par an), mais il paie
{_pct(ml["funding"], signed=True)} par an de funding : il détient des contrats que tout le monde veut détenir, et le funding lui fait
payer ce gain. Le funding gagne le funding et perd sur les prix ; le modèle gagne sur les prix et perd le funding. Sur
cette année-là, le funding a payé presque exactement le risque de prix : il n'y avait rien de gratuit à prendre.</p>
<p><b>5. Le marché de l'année.</b> BTC a fait {_pct(btc["total_return"], signed=True)} et l'univers équipondéré {_pct(equal["total_return"], signed=True)}.
Un portefeuille long/short est censé ne pas dépendre de la direction du marché ; le funding a pourtant fait pire que les deux.</p>
<div class="note"><b>Le funding mérite-t-il une phase de paper trading ? {"Oui" if paper["recommended"] else "Non"}.</b>
{"Toutes les conditions fixées d'avance sont remplies." if paper["recommended"] else
"La règle écrite avant la lecture l'exclut : la stratégie a échoué sur le holdout. Elle passait les trois tests de robustesse, mais un échec hors échantillon de cette ampleur pèse plus lourd que cinq ans de passé favorable, d'autant que son Deflated Sharpe n'était que de 32 %. La relancer en paper trading reviendrait à espérer que l'année écoulée soit l'exception ; ce serait déplacer la ligne d'arrivée après la course."}</div>
<p><b>Ce que le projet a établi.</b> Avec des données propres (contrats radiés compris), des coûts réalistes et une validation
honnête, aucun des signaux simples ni aucun des modèles testés ne donne un avantage crédible sur les altcoins en perpétuels.
C'est une réponse : la plupart des « edges » visibles sur ce marché disparaissent une fois les coûts, les envolées et le
nombre d'essais pris en compte.</p>"""


def render(cfg: Config, tables: dict[str, pd.DataFrame], saved: dict | None) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if saved is None:
        verdict_html, holdout_html, paper_html, conclusion_html = "", "<p>Le holdout n'a pas encore été lu.</p>", "", ""
    else:
        paper = paper_trading(tables, saved["verdict"])
        f1, btc = _result(saved, "funding"), _result(saved, BTC)
        tiles = "".join(
            [
                tile("Funding sur le holdout", saved["verdict"]["funding"], f"Sharpe {_signed(f1['net_sharpe'], 2)}, {_pct(f1['total_return'], signed=True)}"),
                tile("LightGBM sur le holdout", saved["verdict"]["ml"], f"IC {_signed(saved['ml_ic']['mean_ic'], 3)}"),
                tile("BTC sur la même période", _pct(btc["total_return"], signed=True), f"Sharpe {_signed(btc['net_sharpe'], 2)}"),
                tile("Paper trading du funding", "recommandé" if paper["recommended"] else "non recommandé", "règle fixée avant la lecture"),
            ]
        )  # fmt: skip
        verdict_html = f'<div class="tiles">{tiles}</div>'
        holdout_html = holdout_section(saved)
        conditions = "".join(_row([f"<td>{html.escape(k)}</td>", _yes(v)]) for k, v in paper["conditions"].items())
        paper_html = f'<div class="card">{_table(["Condition (fixée avant la lecture)", "Remplie"], conditions)}</div>'
        conclusion_html = conclusions(tables, saved, paper)
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 5 : robustesse et holdout – {html.escape(cfg.data.exchange)}</title><style>{CSS}
table.dense {{ font-size: 12.5px; }} table.dense th {{ white-space: normal; vertical-align: bottom; }}
table.heat.wide td {{ width: auto; padding: 0 8px; white-space: nowrap; }} table.heat.wide th {{ text-align: left; padding-right: 12px; }}</style></head>
<body><main>
<h1>Phase 5 : robustesse du funding et lecture unique du holdout</h1>
<p class="lead">Exchange : {html.escape(cfg.data.exchange)} · config <code>{html.escape(cfg.fingerprint)}</code> · plans
<code>experiments/plan_phase5.md</code> et <code>experiments/holdout_criteria.md</code>, inscrits au journal avant les lancements ·
généré le {generated}</p>
{verdict_html}
{conclusion_html}
<h2>1. Robustesse du funding (période de recherche, 2020-12 → 2025-10)</h2>
<p>La stratégie est figée : ces variantes la testent, aucune ne la remplace.</p>
{robustness_section(tables)}
<h2>2. Lecture unique du holdout</h2>
{holdout_html}
<h2>3. Paper trading : la règle fixée d'avance</h2>
{paper_html}
<div class="note"><b>Limite du holdout.</b> Les connaissances de l'assistant qui a mené ce projet couvrent une partie de cette
période (environ jusqu'à mi-2026). Elles n'ont servi à aucun choix, mais ce holdout n'est pas parfaitement inconnu. Le seul
test vraiment neuf serait une période postérieure à aujourd'hui.</div>
</main></body></html>
"""


def write_report(cfg: Config, tables: dict[str, pd.DataFrame], saved: dict | None) -> Path:
    directory = report_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "phase5_report.html"
    path.write_text(render(cfg, tables, saved), encoding="utf-8")
    return path
