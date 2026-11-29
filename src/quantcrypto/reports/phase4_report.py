"""Rapport HTML de la phase 4 : règles d'exécution, modèles en walk-forward, risque de queue, Deflated Sharpe, verdict."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantcrypto.backtest import journal
from quantcrypto.backtest.ic import extremes_profile
from quantcrypto.backtest.labels import forward_returns
from quantcrypto.backtest.metrics import DAYS_PER_YEAR, deflated_sharpe
from quantcrypto.backtest.study import member_matrix
from quantcrypto.models.analysis import importance_stability
from quantcrypto.models.study import BTC, COMBO, PHASE3_BARS, REFERENCES, Phase4, feature_columns
from quantcrypto.reports import style
from quantcrypto.reports.backtest_report import _equity, _heat, _heat_table, _money_axis, _number, _pct, _signed
from quantcrypto.reports.html import CSS, figure, fmt_2, fmt_int, tile

RULES = {
    "A0": "phase 3 : tranches séparées, sans plafond, 100 000 USD",
    "A1": "plafond de 10 % par contrat",
    "A2": "plafond + contrôle quotidien à 15 %",
    "A3": "compte unique, cible nette, portefeuille théorique, 100 000 USD",
    "A4": "compte unique, portefeuille exécutable, 100 000 USD",
    "A5": "compte unique, portefeuille théorique, 1 000 USD",
    "A6": "compte unique, portefeuille exécutable, 1 000 USD (règles retenues)",
}
LABELS = {
    COMBO: "baseline (mom_30 + funding)", "funding": "funding", "momentum_30": "momentum 30 j", BTC: "BTC acheté et conservé",
    "ridge_base": "ridge", "lgbm_base": "LightGBM", "lgbm_base_2022": "LightGBM depuis 2022", "lgbm_oi_2022": "LightGBM + OI depuis 2022",
}  # fmt: skip
CRITERIA = {
    "beats_references": "bat chaque référence d'au moins 0,3",
    "beats_phase3_bars": "dépasse 0,94 (funding, phase 3)",
    "beats_at_double_costs": "bat chaque référence à coûts × 2",
    "bootstrap": "probabilité ≥ 95 % de faire mieux que chaque référence",
    "robust": "positif presque chaque année, et sans ses 5 meilleurs jours",
    "deflated": "Deflated Sharpe ≥ 0,95",
}


def _m(experiment, multiplier: float = 1.0) -> dict:
    return experiment.entries[multiplier]["metrics"]


def _row(cells: list[str]) -> str:
    return "<tr>" + "".join(cells) + "</tr>"


def _num(text: str) -> str:
    return f'<td class="num">{text}</td>'


def _table(head: list[str], rows: list[str], cls: str = "dense") -> str:
    header = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _yes(value: bool) -> str:
    return '<td class="num">oui</td>' if value else '<td class="num" style="color:#c2c2c2">non</td>'


# --------------------------------------------------------------------------------------
# Tableaux
# --------------------------------------------------------------------------------------


def rules_table(study: Phase4) -> str:
    rows = []
    for check in study.rule_checks:
        published = check.published
        a0 = (published[1.0]["metrics"], published.get(2.0, published[1.0])["metrics"]) if published else None
        variants = [("A0", a0)] + [(label, (_m(e), _m(e, max(e.entries)))) for label, e in check.variants.items()]
        for index, (label, pair) in enumerate(variants):
            name = f"<code>{html.escape(check.name)}</code>" if index == 0 else ""
            if pair is None:
                rows.append(_row([f"<td>{name}</td>", f"<td>{label}</td>", f"<td>{RULES[label]}</td>"] + ['<td class="num">–</td>'] * 7))
                continue
            m1, m2 = pair
            trading = m1.get("trading")
            stress = _signed(m2["net"]["sharpe"], 2) if m2 is not m1 else "–"
            rows.append(
                _row(
                    [
                        f"<td>{name}</td>", f"<td>{label}</td>", f"<td>{RULES[label]}</td>",
                        _num(_signed(m1["gross"]["sharpe"], 2)), _heat(m1["net"]["sharpe"], 2.0, _signed(m1["net"]["sharpe"], 2)),
                        _num(stress), _num(_pct(m1["net"]["max_drawdown"])),
                        _num(_pct(m1["diagnostics"].get("max_position", float("nan")), digits=0)),
                        _num(fmt_int(m1["diagnostics"].get("control_trades", 0))),
                        _num(_pct(trading["mean_gap"]) if trading else "–"),
                    ]
                )
            )  # fmt: skip
    head = ["Stratégie", "", "Règles", "Sharpe avant coûts", "Sharpe après coûts", "Coûts × 2", "Pire chute",
            "Plus grosse position", "Positions réduites par le contrôle", "Écart moyen à la cible"]  # fmt: skip
    return _table(head, rows)


def models_table(study: Phase4) -> str:
    rows = []
    for model in study.models:
        m1, m2 = _m(model.main), _m(model.main, 2.0)
        rows.append(
            _row(
                [
                    f"<td>{html.escape(LABELS[model.spec.name])}</td>", f"<td>{model.period}</td>",
                    _heat(model.ic["mean_ic"], 0.15, _signed(model.ic["mean_ic"], 3)), _num(_signed(model.ic["t_stat"], 1)),
                    _num(_signed(m1["gross"]["sharpe"], 2)), _heat(m1["net"]["sharpe"], 2.0, _signed(m1["net"]["sharpe"], 2)),
                    _num(_signed(m2["net"]["sharpe"], 2)), _num(_signed(_m(model.theoretical)["net"]["sharpe"], 2)),
                    _num(_signed(_m(model.large)["net"]["sharpe"], 2)), _num(_pct(m1["daily_turnover"])),
                    _num(_signed(m1["beta"]["beta"], 2)), _num(_pct(m1["net"]["max_drawdown"])),
                ]
            )
        )  # fmt: skip
    head = ["Modèle", "Test", "IC à 7 j", "t", "Sharpe avant coûts", "Sharpe après coûts", "Coûts × 2",
            "Théorique (1 000 USD)", "Exécutable (100 000 USD)", "Rotation par jour", "Bêta BTC", "Pire chute"]  # fmt: skip
    return _table(head, rows)


def references_table(study: Phase4) -> str:
    rows = []
    for period, group in study.references.items():
        start = study.period_starts[period].date().isoformat()
        for index, name in enumerate(["momentum_30", *REFERENCES]):
            e = group[name]
            rows.append(
                _row(
                    [f"<td>{period + ' (depuis le ' + start + ')' if index == 0 else ''}</td>", f"<td>{html.escape(LABELS[name])}</td>",
                     _num(_signed(_m(e)["gross"]["sharpe"], 2)), _heat(_m(e)["net"]["sharpe"], 2.0, _signed(_m(e)["net"]["sharpe"], 2)),
                     _num(_signed(_m(e, max(e.entries))["net"]["sharpe"], 2)), _num(_pct(_m(e)["net"]["max_drawdown"]))]
                )
            )  # fmt: skip
    return _table(["Période", "Référence", "Sharpe avant coûts", "Sharpe après coûts", "Coûts × 2", "Pire chute"], rows)


def comparisons_table(study: Phase4) -> str:
    rows = []
    for item in study.comparisons.itertuples():
        rows.append(
            _row(
                [
                    f"<td>{html.escape(LABELS[item.name])}</td>", f"<td>{html.escape(LABELS[item.reference])}</td>",
                    _num(_signed(item.sharpe, 2)), _num(_signed(item.reference_sharpe, 2)),
                    _heat(item.sharpe - item.reference_sharpe, 1.5, _signed(item.sharpe - item.reference_sharpe, 2)),
                    _num(f"{_signed(item.low, 2)} à {_signed(item.high, 2)}"), _num(_pct(item.probability, digits=0)),
                ]
            )
        )  # fmt: skip
    head = ["Stratégie", "Contre", "Sharpe", "Sharpe de la référence", "Écart", "Écart : fourchette à 90 %", "Probabilité de faire mieux"]
    return _table(head, rows)


def ic_years(study: Phase4) -> pd.DataFrame:
    frame = {LABELS[m.spec.name]: m.ic["by_year"].set_index("year")["mean_ic"] for m in study.models}
    return pd.DataFrame(frame).T


def extremes(study: Phase4) -> pd.DataFrame:
    """Pour chaque modèle : dixième le mieux noté contre dixième le moins bien noté, rendement à 7 jours, médiane et moyenne."""
    market = study.market
    member = member_matrix(study.panel, market)
    label = forward_returns(market, study.cfg.model.target_horizon, study.cfg.backtest.delisting_penalty)
    rows = []
    for model in study.models:
        rows.append({"name": LABELS[model.spec.name], **extremes_profile(model.score, label, member, trim=0.001)})
    return pd.DataFrame(rows)


def stability(study: Phase4) -> tuple[str, pd.DataFrame]:
    parts, summary = [], []
    for model in study.models:
        if model.walk is None:
            continue
        result = importance_stability(model.walk.importance)
        table = result["table"].head(5)
        summary.append({"name": LABELS[model.spec.name], "rank_correlation": result["rank_correlation"], "n_fits": result["n_fits"]})
        rows = [
            _row(
                [f"<td><code>{html.escape(r.feature.removesuffix('_cs'))}</code></td>", _num(_pct(r.mean_share, digits=0)),
                 _num(_pct(r.std_share, digits=0)), _num(_pct(r.top3_share, digits=0)),
                 _num(_pct(r.positive_share, digits=0) if model.spec.family == "ridge" else "–")]
            )
            for r in table.itertuples()
        ]  # fmt: skip
        parts.append(
            f"<h4>{html.escape(LABELS[model.spec.name])} — {result['n_fits']} réentraînements, ressemblance d'un mois au suivant : "
            f"{fmt_2(result['rank_correlation'])}</h4>"
            + _table(["Feature", "Part moyenne de l'importance", "Dispersion", "Parmi les 3 premières", "Poids positif"], rows)
        )
    return "".join(parts), pd.DataFrame(summary)


def tails_table(study: Phase4) -> str:
    rows = []
    for t in study.tails.itertuples():
        rows.append(
            _row(
                [
                    f"<td>{html.escape(LABELS.get(t.name, t.name))}</td>", f"<td>{html.escape(t.period)}</td>",
                    _num(f"{_pct(t.worst_day)} ({t.worst_day_date})"), _num(_pct(t.worst_week)), _num(_pct(t.worst_month)),
                    _num(_signed(t.skew, 2)), _num(_signed(t.sharpe, 2)), _num(_signed(t.sharpe_without_best, 2)),
                    _num(_signed(t.sharpe_without_worst, 2)),
                    _num(_pct(t.top_share, digits=0) if np.isfinite(t.top_share) else "gain négatif"),
                ]
            )
        )  # fmt: skip
    head = ["Stratégie", "Période", "Pire jour", "Pire semaine", "Pire mois", "Asymétrie", "Sharpe",
            "Sans les 5 meilleurs jours", "Sans les 5 pires jours", "Part du gain des 10 meilleurs contrats"]  # fmt: skip
    return _table(head, rows)


def deflated_rows(study: Phase4) -> pd.DataFrame:
    """Le Deflated Sharpe des modèles, plus celui du funding avec les règles retenues (la meilleure stratégie du journal)."""
    frame = study.deflated.copy()
    funding = next(check for check in study.rule_checks if check.name == "funding").variants["A6"]
    net = _m(funding)["net"]
    daily = net["daily_mean"] / net["daily_std"]
    trials = study.trials
    main = deflated_sharpe(daily, int(net["n_days"]), net["skew"], net["kurtosis"], len(trials), float(trials["daily_sharpe"].var()))
    noise = deflated_sharpe(daily, int(net["n_days"]), net["skew"], net["kurtosis"], len(trials), 1.0 / net["n_days"])
    extra = {
        "name": "funding (toute la période)", "sharpe": net["sharpe"], "n_days": int(net["n_days"]), "skew": net["skew"],
        "kurtosis": net["kurtosis"], "n_trials": len(trials), "threshold": main["threshold"] * np.sqrt(DAYS_PER_YEAR),
        "deflated_sharpe": main["deflated_sharpe"], "probabilistic_sharpe": main["probabilistic_sharpe"],
        "threshold_noise": noise["threshold"] * np.sqrt(DAYS_PER_YEAR), "deflated_sharpe_noise": noise["deflated_sharpe"],
    }  # fmt: skip
    return pd.concat([frame, pd.DataFrame([extra])], ignore_index=True)


def deflated_table(frame: pd.DataFrame) -> str:
    rows = []
    for d in frame.itertuples():
        rows.append(
            _row(
                [
                    f"<td>{html.escape(LABELS.get(d.name, d.name))}</td>", _num(_signed(d.sharpe, 2)), _num(fmt_int(d.n_days)),
                    _num(_pct(d.probabilistic_sharpe, digits=0)), _num(_signed(d.threshold, 2)),
                    _heat(d.deflated_sharpe - 0.5, 0.5, _pct(d.deflated_sharpe, digits=1)),
                    _num(_signed(d.threshold_noise, 2)), _num(_pct(d.deflated_sharpe_noise, digits=1)),
                ]
            )
        )  # fmt: skip
    head = ["Stratégie", "Sharpe après coûts", "Jours", "Probabilité d'un Sharpe > 0", "Barre du hasard (49 essais)",
            "Deflated Sharpe", "Barre, dispersion théorique", "Deflated Sharpe, dispersion théorique"]  # fmt: skip
    return _table(head, rows)


def decisions_table(study: Phase4) -> str:
    rows = []
    for d in study.decisions.itertuples():
        cells = [f"<td>{html.escape(LABELS[d.name])}</td>", _num(_signed(d.sharpe, 2))]
        cells += [_yes(getattr(d, key)) for key in CRITERIA]
        cells.append('<td class="num"><b>retenu</b></td>' if d.retained else '<td class="num">écarté</td>')
        rows.append(_row(cells))
    return _table(["Modèle", "Sharpe après coûts", *CRITERIA.values(), "Décision"], rows)


# --------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------


def figure_p1(study: Phase4) -> str:
    """Capital après coûts du compte de 1 000 USD sur P1 : modèles contre références."""
    fig, ax = style.new_figure(height=4.6)
    fig.subplots_adjust(top=0.70)
    group = study.references["P1"]
    series = [("BTC acheté et conservé", group[BTC]), ("funding", group["funding"]), ("baseline (mom_30 + funding)", group[COMBO])]
    series += [(LABELS[m.spec.name], m.main) for m in study.models if m.period == "P1" and m.spec.name != COMBO]
    for (label, experiment), color in zip(series, style.SERIES):
        equity = _equity(experiment)
        ax.plot(equity, color=color, linewidth=style.LINE_WIDTH, label=f"{label} (× {fmt_2(equity.iloc[-1])})")
    ax.axhline(1.0, color=style.AXIS, linewidth=style.HAIRLINE, zorder=1)
    _money_axis(ax)
    style.legend(ax, ncol=2)
    style.title(
        ax, "Période P1 (2022 → octobre 2025) : modèles et références, après coûts",
        "Compte de 1 000 USD, portefeuille exécutable. Capital pour 1 investi, échelle logarithmique.",
    )
    return style.to_base64(fig)


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------


def verdict(study: Phase4, deflated: pd.DataFrame) -> tuple[bool, str]:
    retained = study.retained()
    best = deflated.loc[deflated["deflated_sharpe"].idxmax()]
    if retained:
        return True, f"Oui : {', '.join(retained)} remplit tous les critères fixés d'avance."
    return False, (
        f"Non. Aucun modèle ne remplit les critères fixés d'avance, et aucune stratégie du journal n'a un Deflated Sharpe "
        f"proche de 0,95 : le meilleur est celui de {LABELS.get(best['name'], best['name'])}, {_pct(best['deflated_sharpe'], digits=0)}."
    )


def render(study: Phase4) -> str:
    cfg = study.cfg
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    deflated = deflated_rows(study)
    edge, verdict_text = verdict(study, deflated)
    funding = next(check for check in study.rule_checks if check.name == "funding")
    momentum = next(check for check in study.rule_checks if check.name == "momentum_30")
    best_model = study.decisions.sort_values("sharpe", ascending=False).iloc[0]
    stability_html, stability_summary = stability(study)
    ext = extremes(study)
    ext_rows = [
        _row([f"<td>{html.escape(r.name)}</td>", _num(_pct(r.median_spread, signed=True, digits=2)), _num(_pct(r.mean_spread, signed=True, digits=2)),
              _num(_pct(r.trimmed_mean_spread, signed=True, digits=2))])
        for r in ext.itertuples()
    ]  # fmt: skip
    a6 = _m(funding.variants["A6"])
    trading = a6["trading"]
    lgbm = next(m for m in study.models if m.spec.name == "lgbm_base")
    lgbm_ext = ext[ext["name"] == LABELS["lgbm_base"]].iloc[0]

    tiles = "".join(
        [
            tile("Edge statistiquement crédible ?", "oui" if edge else "non", "d'après les critères fixés avant les résultats"),
            tile("Meilleur modèle, Sharpe après coûts", _signed(best_model["sharpe"], 2), f"{LABELS[best_model['name']]}, période {best_model['period']}"),
            tile("Funding, nouvelles règles", _signed(a6["net"]["sharpe"], 2), "1 000 USD exécutable, 2020-12 → 2025-10"),
            tile("IC hors échantillon des modèles", f"{_signed(study.models[1].ic['mean_ic'], 2)} à {_signed(max(m.ic['mean_ic'] for m in study.models), 2)}", "classement bon, portefeuille non"),
            tile("Stratégies essayées", fmt_int(journal.count_trials(cfg)), "journal : 42 avant la phase 4"),
            tile("Alertes Sharpe > 2", fmt_int(len(study.suspicious())), "au-delà : bug probable"),
        ]
    )  # fmt: skip

    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 4 : modèles et validation walk-forward – {html.escape(cfg.data.exchange)}</title><style>{CSS}
table.dense {{ font-size: 12.5px; }} table.dense th {{ white-space: normal; vertical-align: bottom; }}
table.heat.wide td {{ width: auto; padding: 0 8px; white-space: nowrap; }} table.heat.wide th {{ text-align: left; padding-right: 12px; }}
h4 {{ font-size: 13.5px; margin: 18px 0 6px; font-weight: 600; }} .verdict {{ font-size: 17px; }}</style></head>
<body><main>
<h1>Phase 4 : modèles et validation walk-forward</h1>
<p class="lead">Exchange : {html.escape(cfg.data.exchange)} · config <code>{html.escape(cfg.fingerprint)}</code> · plan
<code>experiments/plan_phase4.md</code>, inscrit au journal avant tout lancement · généré le {generated}</p>
<div class="tiles">{tiles}</div>
<div class="note verdict"><b>Y a-t-il un edge statistiquement crédible ?</b> {html.escape(verdict_text)}</div>
<div class="note">Période de recherche uniquement (holdout fermé à partir du {cfg.validation.holdout_start.isoformat()}). Tous les
résultats sont après coûts, pour un compte de {fmt_int(cfg.backtest.capital_usd)} USD soumis au montant minimum et au pas de
quantité de chaque contrat, sauf mention contraire.</div>

<h2>1. Les nouvelles règles d'exécution</h2>
<p>Chaque ligne ajoute une règle à la précédente. A6 est le cadre retenu pour toute la suite : un seul compte de 1 000 USD,
les sept tranches additionnées en une cible nette, plafond de 10 % par contrat, contrôle quotidien à 15 %, zone de
non-trading de {_pct(cfg.backtest.min_trade_weight)} du capital, montant minimum et pas de quantité officiels.</p>
<div class="card">{rules_table(study)}</div>
<p><b>Ce que ça change.</b> Pour le funding, le plafond fait passer la plus grosse position de 47 % à 10 % du capital et la pire
chute de {_pct(funding.published[1.0]["metrics"]["net"]["max_drawdown"], digits=0)} à {_pct(a6["net"]["max_drawdown"], digits=0)} ; le Sharpe
monte de {_signed(funding.published[1.0]["metrics"]["net"]["sharpe"], 2)} à {_signed(a6["net"]["sharpe"], 2)}. Le pire jour, le 8 septembre
2025 (l'envolée de MYX, vendu à découvert), passe de −27,5 % à {_pct(study.tails.iloc[0]["worst_day"])}. Le momentum
30 jours, lui, perd un peu : de {_signed(momentum.published[1.0]["metrics"]["net"]["sharpe"], 2)} à {_signed(_m(momentum.variants["A6"])["net"]["sharpe"], 2)}.
Le contrôle quotidien n'intervient presque plus une fois le plafond en place (la cible nette moyenne de sept jours dérive peu).</p>
<p><b>Théorique contre exécutable.</b> Avec 1 000 USD, le compte passe {_number(trading["orders_per_day"], 1, False)} ordres par jour ;
{_pct(trading["skipped_share"], digits=0)} des écarts à la cible sont laissés de côté (zone de non-trading), {_pct(trading["blocked_share"], digits=0)}
sont refusés par le pas ou le montant minimum, et le portefeuille s'écarte en moyenne de {_pct(trading["mean_gap"])} du capital de sa cible.
L'écart de Sharpe entre exécutable et théorique est faible : {_signed(a6["net"]["sharpe"] - _m(funding.variants["A5"])["net"]["sharpe"], 2)}
pour le funding, {_signed(_m(momentum.variants["A6"])["net"]["sharpe"] - _m(momentum.variants["A5"])["net"]["sharpe"], 2)} pour le momentum
(moins d'ordres, donc moins de frais, compensent l'écart à la cible). Un petit compte paie aussi moins
d'impact de marché qu'un gros, d'où un Sharpe un peu meilleur à 1 000 USD qu'à 100 000 USD.</p>

<h2>2. Les modèles</h2>
<p>Cible : le rang, parmi les contrats du jour, du rendement des 7 jours suivant l'exécution. Réentraînement le premier de
chaque mois sur tout le passé connu, avec 16 jours d'écart (purge de 9 jours, embargo de 7) entre le dernier jour
d'entraînement et le premier jour prévu. Les réglages sont choisis sur les 180 derniers jours de l'entraînement, jamais sur
la période testée. P1 : signaux de janvier 2022 à octobre 2025 ; P2 : de février 2023 à octobre 2025.</p>
<div class="card">{models_table(study)}</div>
<h3>Les références sur les mêmes périodes, avec les mêmes règles</h3>
<div class="card">{references_table(study)}</div>
<div class="card">{figure(figure_p1(study), "Capital après coûts sur P1")}</div>

<h3>Un bon classement, un mauvais portefeuille : pourquoi ?</h3>
<p>Les modèles classent les contrats nettement mieux que le hasard : un IC hors échantillon de 0,10 à 0,14, positif chaque
année, avec des statistiques t supérieures à 9. Ce n'est pas suspect en soi : la feature <code>vol_30</code> seule avait un IC
de −0,10 à 7 jours en phase 3, et les modèles ont appris à s'en servir (voir la section suivante). Pourtant leur
portefeuille ne gagne presque rien. Le tableau compare, pour le rendement à 7 jours, le dixième le mieux noté au dixième
le moins bien noté :</p>
<div class="card">{_table(["Modèle", "Écart des médianes", "Écart des moyennes", "Écart des moyennes, sans les 0,1 % extrêmes"], ext_rows)}</div>
<p>Pour LightGBM, le contrat <i>typique</i> du groupe acheté fait {_pct(lgbm_ext["median_spread"], signed=True, digits=2)} de mieux
sur 7 jours que celui du groupe vendu : le classement est juste. Mais en <i>moyenne</i>, l'écart n'est que de
{_pct(lgbm_ext["mean_spread"], signed=True, digits=2)}. La différence, ce sont les envolées : les modèles vendent les contrats les
plus volatils, et parmi eux se trouvent ceux qui font +100 % en une semaine. Un portefeuille encaisse la moyenne, pas le
classement. Ajoutez les coûts, et il ne reste rien. C'est la même leçon qu'en phase 3, en plus net.</p>

<h3>IC hors échantillon, année par année</h3>
<div class="card">{_heat_table(ic_years(study), 0.15, lambda v: _signed(v, 3), "Modèle")}</div>

<h3>Le modèle s'appuie-t-il toujours sur les mêmes features ?</h3>
<p>Part de chaque feature dans le modèle (poids en valeur absolue pour la ridge, gain des arbres pour LightGBM), en moyenne
sur tous les réentraînements. « Ressemblance » : corrélation du classement des features entre deux mois consécutifs
(1 = identique).</p>
<div class="card">{stability_html}</div>

<h3>Chaque modèle contre chaque référence</h3>
<p>Probabilité, estimée en recomposant des milliers d'historiques par blocs de {cfg.model.bootstrap_block_days} jours, que le
modèle ait vraiment un meilleur Sharpe que la référence. Le plan exige au moins 95 %.</p>
<div class="card">{comparisons_table(study)}</div>

<h2>3. Risque de queue</h2>
<p>Pire semaine et pire mois sur 7 et 30 jours glissants. Asymétrie négative : les mauvaises surprises sont plus violentes
que les bonnes. Une part du gain supérieure à 100 % signifie que, sans ses dix meilleurs contrats, la stratégie perdrait de
l'argent.</p>
<div class="card">{tails_table(study)}</div>

<h2>4. Deflated Sharpe Ratio</h2>
<p>Le journal compte {fmt_int(len(study.trials))} stratégies distinctes. Si aucune ne valait rien, la meilleure afficherait quand même,
par hasard, un Sharpe d'environ {_signed(deflated["threshold"].iloc[0], 2)} (« barre du hasard », calculée avec la dispersion réelle
des Sharpe du journal). Le Deflated Sharpe est la probabilité que le vrai Sharpe d'une stratégie dépasse cette barre, compte tenu
de la longueur de l'historique, de l'asymétrie et des queues épaisses des rendements. Il faut 95 % pour conclure.</p>
<div class="card">{deflated_table(deflated)}</div>
<p>Même le funding, la meilleure stratégie du projet ({_signed(a6["net"]["sharpe"], 2)} sur cinq ans), reste sous la barre : avec
49 essais, un tel chiffre ne se distingue pas assez de ce que la chance seule produirait. La conclusion ne change pas
avec une dispersion théorique des Sharpe, ni en comptant comme essais tous les backtests du journal
({fmt_int(int(study.deflated["n_trials_all"].iloc[0]))}, barre à {_signed(study.deflated["threshold_all"].iloc[0], 2)}).</p>

<h2>5. Décision</h2>
<p>Les six critères ont été écrits dans le plan avant tout résultat. Un modèle doit les remplir tous.</p>
<div class="card">{decisions_table(study)}</div>
<div class="note verdict"><b>Conclusion.</b> {html.escape(verdict_text)} Les modèles apprennent un vrai classement (surtout : éviter
les contrats les plus volatils), mais ce classement ne se transforme pas en gain une fois les envolées et les coûts
pris en compte. Le seul résultat qui tient à peu près, le portage du funding, reste statistiquement indiscernable de la chance
après 49 essais, et ses gains viennent pour {_pct(study.tails.iloc[0]["top_share"], digits=0)} de dix contrats.</div>

<h2>6. Journal</h2>
<p>{fmt_int(len(journal.entries(cfg)))} lignes dans <code>experiments/journal.jsonl</code>, dont l'empreinte du plan inscrite avant le premier
lancement. Les sensibilités (théorique, 100 000 USD, règles A1 à A5) et les références rejouées sur P1 et P2 sont consignées
mais ne comptent pas comme des essais.</p>
</main></body></html>
"""


def write_report(study: Phase4) -> Path:
    cfg = study.cfg
    directory = cfg.reports_dir / "models" / cfg.data.exchange
    directory.mkdir(parents=True, exist_ok=True)
    study.decisions.to_csv(directory / "decisions.csv", index=False, encoding="utf-8-sig")
    study.comparisons.to_csv(directory / "comparisons.csv", index=False, encoding="utf-8-sig")
    deflated_rows(study).to_csv(directory / "deflated_sharpe.csv", index=False, encoding="utf-8-sig")
    study.tails.to_csv(directory / "tail_risk.csv", index=False, encoding="utf-8-sig")
    for model in study.models:
        if model.walk is not None:
            model.walk.folds.to_csv(directory / f"folds_{model.spec.name}.csv", index=False, encoding="utf-8-sig")
            model.walk.importance.to_csv(directory / f"importance_{model.spec.name}.csv", encoding="utf-8-sig")
    path = directory / "phase4_report.html"
    path.write_text(render(study), encoding="utf-8")
    return path


def console_summary(study: Phase4) -> str:
    deflated = deflated_rows(study)
    edge, text = verdict(study, deflated)
    lines = [f"Phase 4 ({study.cfg.data.exchange}, config {study.cfg.fingerprint}) — holdout non lu", ""]
    for model in study.models:
        m = _m(model.main)
        lines.append(f"  {LABELS[model.spec.name]:28s} {model.period}  IC {model.ic['mean_ic']:+.3f}  Sharpe net {m['net']['sharpe']:+.2f}")
    lines += ["", f"  Edge crédible : {'OUI' if edge else 'NON'} — {text}"]
    flagged = study.suspicious()
    if flagged:
        lines.append(f"  ALERTE Sharpe > {study.cfg.backtest.suspicious_sharpe} : {', '.join(flagged)}")
    return "\n".join(lines)


__all__ = ["console_summary", "feature_columns", "render", "write_report"]
