"""Rapport HTML de la phase 3 : contrôles du moteur, IC des features, stratégies de référence.

Tout résultat y figure AVANT et APRÈS coûts, avec le détail des coûts. Un Sharpe après coûts
supérieur au seuil d'alerte est signalé en tête de rapport comme un bug probable.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from quantcrypto.backtest import journal
from quantcrypto.backtest.experiments import Experiment
from quantcrypto.backtest.metrics import by_year, performance
from quantcrypto.backtest.study import Study
from quantcrypto.reports import style
from quantcrypto.reports.html import CSS, figure, fmt_2, fmt_int, table, tile

SIDE_LABEL = {"long_short": "long/short", "long_only": "long only"}
WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
ALL_TRANCHES = "toutes les tranches"
MIN_YEAR_DAYS = 60  # une « année » plus courte (décembre 2020 seul, par exemple) ne dit rien
_BLUE, _GREY, _RED = (0x25, 0x7D, 0xE0), (0xEF, 0xEF, 0xEF), (0xEC, 0x46, 0x47)
_NBSP = " "


def _number(value: float, digits: int, signed: bool) -> str:
    """Nombre à la française : virgule, vrai signe moins. Un zéro arrondi ne porte pas de signe."""
    rounded = round(float(value), digits)
    if rounded == 0:
        return f"{0:.{digits}f}".replace(".", ",")
    return (f"{rounded:+.{digits}f}" if signed else f"{rounded:.{digits}f}").replace(".", ",").replace("-", "−")


def _signed(value, digits: int = 1) -> str:
    return "–" if pd.isna(value) else _number(value, digits, signed=True)


def _pct(value, signed: bool = False, digits: int = 1) -> str:
    """Pourcentage à la française, avec une espace insécable avant le %."""
    return "–" if pd.isna(value) else _number(100 * value, digits, signed) + _NBSP + "%"


def _pct_year(value) -> str:
    """Contribution annuelle en points de pourcentage, signée."""
    return _pct(value, signed=True)


def _mix(low, high, share: float) -> str:
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in zip(low, high))


def _heat(value: float, scale: float, text: str) -> str:
    """Cellule colorée : bleu si négatif, rouge si positif, gris au milieu ; le chiffre reste lisible."""
    if pd.isna(value):
        return '<td style="color:#c2c2c2">–</td>'
    strength = min(abs(value) / scale, 1.0)
    background = _mix(_GREY, _RED if value > 0 else _BLUE, strength)
    ink = "#ffffff" if strength > 0.6 else "#191919"
    return f'<td class="num" style="background:{background};color:{ink}">{text}</td>'


def rebalance_label(every: int) -> str:
    return {1: "quotidien", 7: "hebdomadaire"}.get(every, f"tous les {every} jours")


def _rebalance_every(experiment: Experiment) -> int:
    return experiment.entries[min(experiment.entries)]["params"]["rebalance_every"]


# --------------------------------------------------------------------------------------
# Tableaux
# --------------------------------------------------------------------------------------


def experiment_row(experiment: Experiment) -> dict:
    """Un backtest sur une ligne : avant coûts, après coûts, détail des coûts."""
    base = min(experiment.entries)
    entry = experiment.entries[base]
    metrics, parts = entry["metrics"], entry["metrics"]["contributions"]
    stressed = experiment.entries[max(experiment.entries)]["metrics"]
    return {
        "name": experiment.name,
        "kind": experiment.kind,
        "side": SIDE_LABEL.get(experiment.params.get("side"), experiment.params.get("side")),
        "rebalance": rebalance_label(entry["params"]["rebalance_every"]),
        "rebalance_every": entry["params"]["rebalance_every"],
        "gross_sharpe": metrics["gross"]["sharpe"],
        "net_sharpe": metrics["net"]["sharpe"],
        "net_sharpe_stress": stressed["net"]["sharpe"],
        "gross": parts["gross"],
        "fees": parts["fees"],
        "slippage": parts["slippage"],
        "funding": parts["funding"],
        "delisting": parts["delisting"],
        "net": parts["net"],
        "net_annual_return": metrics["net"]["annual_return"],
        "net_total_return": metrics["net"]["total_return"],
        "volatility": metrics["net"]["annual_volatility"],
        "sortino": metrics["net"]["sortino"],
        "max_drawdown": metrics["net"]["max_drawdown"],
        "turnover": metrics["daily_turnover"],
        "beta": metrics.get("beta", {}).get("beta", float("nan")),
        "delisting_exits": metrics["diagnostics"]["delisting_exits"],
        "ruined_on": metrics["diagnostics"].get("ruined_on"),
    }


def results_table(experiments: list[Experiment]) -> pd.DataFrame:
    return pd.DataFrame([experiment_row(e) for e in experiments])


def yearly_long(experiments: list[Experiment], min_days: int = MIN_YEAR_DAYS) -> pd.DataFrame:
    """Performance année par année de chaque backtest (années de moins de `min_days` jours écartées)."""
    parts = []
    for experiment in experiments:
        yearly = by_year(experiment.results[min(experiment.results)].daily)
        yearly = yearly[yearly["n_days"] >= min_days].copy()
        yearly.insert(0, "rebalance_every", _rebalance_every(experiment))
        yearly.insert(0, "side", experiment.params.get("side"))
        yearly.insert(0, "name", experiment.name)
        parts.append(yearly)
    return pd.concat(parts, ignore_index=True)


def yearly_table(experiments: list[Experiment], column: str = "net_sharpe", min_days: int = MIN_YEAR_DAYS) -> pd.DataFrame:
    """Une ligne par backtest, une colonne par année. Les noms doivent être distincts."""
    long = yearly_long(experiments, min_days)
    return long.pivot(index="name", columns="year", values=column).reindex([e.name for e in experiments])


def _tranche_label(start: str, every: int) -> str:
    """Nom d'une tranche : son jour de rebalancement (jour de la semaine quand le rythme est hebdomadaire)."""
    day = pd.Timestamp(start)
    return WEEKDAYS[day.weekday()] if every == 7 else f"départ {day.date().isoformat()}"


def tranches_long(experiments: list[Experiment]) -> pd.DataFrame:
    """Résultat propre de chaque tranche des backtests à rebalancement espacé, au format long."""
    rows = []
    for experiment in experiments:
        base = min(experiment.entries)
        every = _rebalance_every(experiment)
        for tranche in experiment.entries[base]["metrics"].get("tranches", []):
            rows.append(
                {"name": experiment.name, "side": experiment.params.get("side"), "rebalance_every": every,
                 "rebalance_day": _tranche_label(tranche["start"], every), **tranche}
            )  # fmt: skip
    return pd.DataFrame(rows)


def tranches_table(study: Study) -> pd.DataFrame:
    """Sharpe après coûts des stratégies long/short : chaque tranche seule, puis toutes ensemble.

    Une tranche seule, c'est ce qu'aurait donné un portefeuille entièrement rebalancé ce jour-là
    de la semaine. La dernière colonne est le résultat retenu dans les tableaux principaux.
    """
    every = max(study.cfg.backtest.rebalance_days)
    long = tranches_long([e for e in study.baselines if e.params["side"] == "long_short" and _rebalance_every(e) == every])
    if long.empty:
        return pd.DataFrame()
    order = list(dict.fromkeys(long["rebalance_day"]))
    frame = long.pivot(index="name", columns="rebalance_day", values="net_sharpe").reindex(index=list(dict.fromkeys(long["name"])), columns=order)
    whole = {e.name: e.entries[min(e.entries)]["metrics"]["net"]["sharpe"] for e in study.baselines if e.params["side"] == "long_short" and _rebalance_every(e) == every}
    frame[ALL_TRANCHES] = pd.Series(whole)
    return frame


def fragility_table(experiments: list[Experiment], n_days: int = 5) -> pd.DataFrame:
    """Ce qu'un résultat doit à une poignée de journées, et jusqu'où ses positions ont dérivé.

    Rien n'est relancé ici : ce sont les rendements journaliers des backtests déjà consignés,
    relus sans leurs `n_days` meilleures journées, puis sans les meilleures ni les pires.
    """
    rows = []
    for experiment in experiments:
        base = min(experiment.results)
        result = experiment.results[base]
        ordered = result.daily["net"].sort_values()
        weights = result.weights
        day = weights.abs().max(axis=1).idxmax()
        symbol = weights.loc[day].abs().idxmax()
        rows.append(
            {
                "name": experiment.name,
                "side": SIDE_LABEL.get(experiment.params.get("side"), experiment.params.get("side")),
                "rebalance": rebalance_label(_rebalance_every(experiment)),
                "rebalance_every": _rebalance_every(experiment),
                "net_sharpe": performance(ordered).get("sharpe", float("nan")),
                "without_best": performance(ordered.iloc[:-n_days]).get("sharpe", float("nan")),
                "without_best_and_worst": performance(ordered.iloc[n_days:-n_days]).get("sharpe", float("nan")),
                "max_gross_leverage": float(weights.abs().sum(axis=1).max()),
                "largest_position": float(weights.loc[day, symbol]),
                "largest_position_symbol": symbol,
                "largest_position_day": day.date().isoformat(),
            }
        )
    return pd.DataFrame(rows)


def engine_checks(study: Study) -> dict[str, object]:
    """Chiffres des contrôles du moteur sur les vraies données."""
    random = results_table(study.checks["random"])
    cheat = experiment_row(study.checks["cheating"][0])
    n = len(random)
    symbol = study.cfg.features.regime_symbol
    btc = next(e for e in study.benchmarks if e.name == "btc_buy_and_hold").results[1.0].daily
    price = study.market.price[symbol]
    exit_day = btc.index[-1] + pd.Timedelta(days=1)
    return {
        "n_random": n,
        "random_gross_mean": float(random["gross"].mean()),
        "random_gross_se": float(random["gross"].std(ddof=1) / np.sqrt(n)),
        "random_gross_sharpe_mean": float(random["gross_sharpe"].mean()),
        "random_gross_sharpe_min": float(random["gross_sharpe"].min()),
        "random_gross_sharpe_max": float(random["gross_sharpe"].max()),
        "random_costs_mean": float((random["fees"] + random["slippage"]).mean()),
        "random_net_mean": float(random["net"].mean()),
        "random_turnover": float(random["turnover"].mean()),
        "cheat_gross_sharpe": cheat["gross_sharpe"],
        "cheat_net_sharpe": cheat["net_sharpe"],
        "cheat_gross": cheat["gross"],
        "btc_engine": float((1 + btc["gross"]).prod() - 1),
        "btc_prices": float(price.loc[exit_day] / price.loc[btc.index[0]] - 1),
        "random_table": random,
    }


def key_points(study: Study, baselines: pd.DataFrame, benchmarks: pd.DataFrame) -> list[str]:
    """Trois ou quatre constats tirés des chiffres, pour qui ne lit que le haut de la page."""
    threshold = study.cfg.backtest.suspicious_sharpe
    btc = benchmarks.iloc[0]
    best = baselines.sort_values("net_sharpe", ascending=False).iloc[0]
    positive = int((baselines["net_sharpe"] > 0).sum())
    stressed = int((baselines["net_sharpe_stress"] > 0).sum())
    beat = int((baselines["net_sharpe"] > btc["net_sharpe"]).sum())
    shortest = min(study.cfg.backtest.label_horizons)
    ic = study.ic.summary[study.ic.summary["horizon"] == shortest]
    significant = ic[ic["bonferroni"]]
    negative = int((significant["mean_ic"] < 0).sum())
    flagged = study.suspicious()
    points = [
        f"{positive} stratégies de référence sur {len(baselines)} ont un Sharpe après coûts positif ; {stressed} le gardent quand "
        f"on double les coûts ; {beat} font mieux que BTC acheté et conservé ({_signed(btc['net_sharpe'], 2)}).",
        f"La meilleure, <code>{html.escape(best['name'])}</code> en {best['side']}, rebalancement {best['rebalance']}, atteint "
        f"{_signed(best['net_sharpe'], 2)} : {_pct_year(best['net'])} par an après coûts, dont {_pct_year(best['gross'])} venant "
        f"des prix et {_pct_year(best['funding'])} du funding.",
        f"IC à {shortest} jour : {len(significant)} features sur {len(ic)} se distinguent de zéro après correction pour tests "
        f"multiples, dont {negative} dans le sens négatif (les contrats bien notés font ensuite moins bien que les autres).",
    ]
    tranches = tranches_table(study)
    if not tranches.empty:
        every = max(study.cfg.backtest.rebalance_days)
        name = best["name"] if best["name"] in tranches.index else tranches.index[0]
        alone = tranches.loc[name].drop(ALL_TRANCHES)
        points.append(
            f"Rebalancement {rebalance_label(every)} : rebalancé d'un bloc, un seul jour sur {every}, <code>{html.escape(name)}</code> en "
            f"long/short aurait eu un Sharpe après coûts de {_signed(alone.min(), 2)} à {_signed(alone.max(), 2)} selon le jour. Ce "
            f"choix étant arbitraire, le capital est réparti en {every} tranches décalées d'un jour."
        )
    if flagged:
        points.append(
            f"<b>Alerte</b> : {len(flagged)} backtest(s) dépassent un Sharpe après coûts de {fmt_2(threshold)}. À traiter comme un bug probable."
        )
    else:
        points.append(f"Aucun Sharpe après coûts ne dépasse le seuil d'alerte de {fmt_2(threshold)}.")
    return points


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def _equity(experiment: Experiment, column: str = "net") -> pd.Series:
    return (1 + experiment.results[min(experiment.results)].daily[column]).cumprod()


def _money_axis(ax) -> None:
    """Échelle logarithmique graduée en 1, 2, 5 : un même écart vertical vaut partout le même gain en pourcentage."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def figure_baselines(study: Study) -> str:
    """Une vignette par signal : capital après coûts du portefeuille long/short, quotidien et hebdomadaire."""
    blue, orange = style.SERIES[0], style.SERIES[1]
    long_short = [e for e in study.baselines if e.params["side"] == "long_short"]
    names = list(dict.fromkeys(e.name for e in long_short))
    height = 5.2
    fig, axes = style.plt.subplots(2, 4, figsize=(9.0, height), dpi=style.DPI, facecolor=style.SURFACE, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.785, bottom=0.065, wspace=0.10, hspace=0.36)
    handles = {}
    for ax, name in zip(axes.ravel(), names):
        for experiment in [e for e in long_short if e.name == name]:
            every = _rebalance_every(experiment)
            color = blue if every == 7 else orange
            (line,) = ax.plot(_equity(experiment), color=color, linewidth=style.LINE_WIDTH)
            handles[rebalance_label(every)] = line
        ax.axhline(1.0, color=style.AXIS, linewidth=style.HAIRLINE, zorder=1)
        ax.set_title(name.replace("_", " "), fontsize=9.5, color=style.INK, loc="left", pad=4)
    for ax in axes.ravel():
        ax.set_facecolor(style.SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(style.AXIS)
        ax.spines["bottom"].set_linewidth(style.HAIRLINE)
        ax.grid(axis="y", color=style.GRID, linewidth=style.HAIRLINE)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", which="both", length=0, labelsize=8)
        _money_axis(ax)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
    for index, ax in enumerate(axes.ravel()):
        if index >= len(names):
            ax.set_visible(False)
        elif index + axes.shape[1] >= len(names):
            ax.tick_params(axis="x", labelbottom=True)  # rien en dessous : cette vignette porte ses années
    # Titre, sous-titre et légende placés en pouces depuis le haut : la figure est plus haute que les autres.
    fig.text(0.012, 1 - 0.137 / height, "Stratégies de référence long/short, après coûts", fontsize=11.5, fontweight="bold", color=style.INK, va="top")
    fig.text(
        0.012, 1 - 0.39 / height,
        "Capital pour 1 investi au départ, échelle logarithmique. Chaque vignette : un signal, deux fréquences de rebalancement.",
        fontsize=9, color=style.INK_SOFT, va="top",
    )  # fmt: skip
    fig.legend(
        list(handles.values()), list(handles), loc="upper left", bbox_to_anchor=(0.055, 1 - 0.64 / height), ncol=2,
        frameon=False, fontsize=9, labelcolor=style.INK_SOFT, handlelength=1.4, columnspacing=2.0, borderaxespad=0.0, borderpad=0.0,
    )  # fmt: skip
    return style.to_base64(fig)


def figure_benchmarks(study: Study, highlighted: list[Experiment]) -> str:
    """Références (BTC, univers équipondéré) et quelques stratégies, après coûts."""
    fig, ax = style.new_figure(height=4.5)
    fig.subplots_adjust(top=0.72)  # la légende tient sur deux lignes
    btc = next(e for e in study.benchmarks if e.name == "btc_buy_and_hold")
    equal = next(e for e in study.benchmarks if e.name == "universe_equal_weight" and _rebalance_every(e) == max(study.cfg.backtest.rebalance_days))
    series = [("BTC acheté et conservé", btc), ("univers équipondéré", equal)]
    series += [(f"{e.name.replace('_', ' ')} long/short, {rebalance_label(_rebalance_every(e))}", e) for e in highlighted]
    last_day = None
    for (label, experiment), color in zip(series, style.SERIES):
        equity = _equity(experiment)
        last_day = equity.index[-1]
        ax.plot(equity, color=color, linewidth=style.LINE_WIDTH, label=f"{label} (× {fmt_2(equity.iloc[-1])})")
    ax.axhline(1.0, color=style.AXIS, linewidth=style.HAIRLINE, zorder=1)
    _money_axis(ax)
    ax.set_xlim(btc.results[1.0].daily.index[0] - pd.Timedelta(days=25), last_day + pd.Timedelta(days=25))
    style.legend(ax, ncol=2)
    style.title(
        ax,
        "Références et meilleures stratégies de référence, après coûts",
        "Capital pour 1 investi au départ, échelle logarithmique. La légende donne le multiple final.",
    )
    return style.to_base64(fig)


# --------------------------------------------------------------------------------------
# Morceaux de page
# --------------------------------------------------------------------------------------

Column = tuple[str, Callable[[object], str]]


def _num(text: str) -> str:
    return f'<td class="num">{text}</td>'


FRAGILITY_COLUMNS: list[Column] = [
    ("Sharpe après coûts", lambda r: _heat(r.net_sharpe, 2.0, _signed(r.net_sharpe, 2))),
    ("Sans les 5 meilleurs jours", lambda r: _heat(r.without_best, 2.0, _signed(r.without_best, 2))),
    ("Sans les 5 meilleurs ni les 5 pires", lambda r: _heat(r.without_best_and_worst, 2.0, _signed(r.without_best_and_worst, 2))),
    ("Levier brut maximal", lambda r: _num(fmt_2(r.max_gross_leverage))),
    (
        "Plus grosse position (part du capital)",
        lambda r: f'<td class="nw">{html.escape(r.largest_position_symbol)} {_pct(r.largest_position, signed=True, digits=0)}, le {r.largest_position_day}</td>',
    ),
]

RESULT_COLUMNS: list[Column] = [
    ("Sharpe avant coûts", lambda r: _num(_signed(r.gross_sharpe, 2))),
    ("Sharpe après coûts", lambda r: _heat(r.net_sharpe, 2.0, _signed(r.net_sharpe, 2))),
    ("Sharpe, coûts × 2", lambda r: _num(_signed(r.net_sharpe_stress, 2))),
    ("Sortino après coûts", lambda r: _num(_signed(r.sortino, 2))),
    ("Rendement composé par an", lambda r: _num(f"<b>{_pct(r.net_annual_return, signed=True)}</b>")),
    ("Volatilité par an", lambda r: _num(_pct(r.volatility))),
    ("Pire chute", lambda r: _num(_pct(r.max_drawdown))),
    ("Rotation par jour", lambda r: _num(_pct(r.turnover))),
    ("Bêta BTC", lambda r: _num(_signed(r.beta, 2))),
]

COST_COLUMNS: list[Column] = [
    ("Avant coûts", lambda r: _num(_pct_year(r.gross))),
    ("Frais", lambda r: _num(_pct_year(r.fees))),
    ("Slippage", lambda r: _num(_pct_year(r.slippage))),
    ("Funding", lambda r: _num(_pct_year(r.funding))),
    ("Radiations", lambda r: _num(_pct_year(r.delisting))),
    ("Après coûts", lambda r: _num(f"<b>{_pct_year(r.net)}</b>")),
    ("Sorties forcées par radiation", lambda r: _num(fmt_int(r.delisting_exits))),
]


def _strategy_table(frame: pd.DataFrame, columns: list[Column]) -> str:
    """Une ligne par backtest ; le nom de la stratégie n'est écrit qu'une fois par groupe de lignes."""
    head = "<th>Stratégie</th><th>Sens</th><th>Rebalancement</th>" + "".join(f"<th>{html.escape(label)}</th>" for label, _ in columns)
    rows, previous = [], None
    for row in frame.itertuples():
        first = row.name != previous
        previous = row.name
        name = f"<code>{html.escape(row.name)}</code>" if first else ""
        cells = [f"<td>{name}</td>", f'<td class="nw">{html.escape(str(row.side))}</td>', f'<td class="nw">{html.escape(row.rebalance)}</td>']
        cells += [cell(row) for _, cell in columns]
        rows.append(f'<tr class="{"group" if first else ""}">' + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table class="dense"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _ic_table(summary: pd.DataFrame, horizons: tuple[int, ...]) -> str:
    head = "<th>Feature</th>" + "".join(f"<th>IC à {h} j</th><th>t</th>" for h in horizons)
    rows = []
    for feature, part in summary.groupby("feature", sort=False):
        cells = [f"<td><code>{html.escape(feature)}</code></td>"]
        for horizon in horizons:
            item = part[part["horizon"] == horizon].iloc[0]
            star = " *" if item["bonferroni"] else ""
            cells.append(_heat(item["mean_ic"], 0.10, _signed(item["mean_ic"], 3)))
            cells.append(f'<td class="num">{_signed(item["t_stat"], 1)}{star}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table class="heat wide"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _heat_table(frame: pd.DataFrame, scale: float, cell: Callable[[float], str], label: str) -> str:
    """Tableau coloré : une ligne par élément de l'index, une colonne par colonne du tableau."""
    head = f"<th>{html.escape(label)}</th>" + "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    rows = []
    for name, values in frame.iterrows():
        cells = "".join(_heat(value, scale, cell(value)) for value in values)
        rows.append(f"<tr><th><code>{html.escape(str(name))}</code></th>{cells}</tr>")
    return f'<div class="scroll"><table class="heat wide"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def console_summary(study: Study) -> str:
    cfg = study.cfg
    checks = engine_checks(study)
    table_ = results_table(study.baselines + study.benchmarks)
    period = study.baselines[0].entries[1.0]["period"]
    lines = [
        f"Backtests ({cfg.data.exchange}, config {cfg.fingerprint})",
        f"  période : {period['start']} -> {period['end']} (holdout non lu)",
        f"  moteur  : signal aléatoire, {checks['n_random']} tirages : {100 * checks['random_gross_mean']:+.1f} % par an avant coûts "
        f"(± {100 * checks['random_gross_se']:.1f}), {100 * checks['random_net_mean']:+.1f} % après ; "
        f"signal qui triche : Sharpe {checks['cheat_gross_sharpe']:.0f}",
        f"  journal : {journal.count_trials(cfg)} stratégies distinctes essayées à ce jour",
        "",
        f"  {'stratégie':24s} {'sens':11s} {'rebal.':13s} {'Sharpe brut':>11s} {'Sharpe net':>10s} {'net x2':>7s} "
        f"{'net %/an':>9s} {'composé':>8s} {'pire chute':>10s} {'bêta':>6s}",
    ]
    for row in table_.itertuples():
        lines.append(
            f"  {row.name:24s} {str(row.side):11s} {row.rebalance:13s} {row.gross_sharpe:>11.2f} {row.net_sharpe:>10.2f} "
            f"{row.net_sharpe_stress:>7.2f} {100 * row.net:>9.1f} {100 * row.net_annual_return:>8.1f} {100 * row.max_drawdown:>10.1f} {row.beta:>6.2f}"
        )
    tranches = tranches_table(study)
    if not tranches.empty:
        lines += ["", "  Sharpe net du long/short, rebalancement espacé : une tranche seule (minimum / médiane / maximum), puis l'ensemble"]
        for name, values in tranches.iterrows():
            alone = values.drop(ALL_TRANCHES)
            lines.append(f"    {name:22s} {alone.min():>6.2f} / {alone.median():>5.2f} / {alone.max():>5.2f}   ensemble {values[ALL_TRANCHES]:>5.2f}")
    flagged = study.suspicious()
    lines.append("")
    lines.append(
        f"  ALERTE : {len(flagged)} backtest(s) au-dessus d'un Sharpe net de {cfg.backtest.suspicious_sharpe} : bug probable, à vérifier"
        if flagged
        else f"  aucun Sharpe après coûts au-dessus du seuil d'alerte ({cfg.backtest.suspicious_sharpe})"
    )
    return "\n".join(lines)


def render(study: Study) -> str:
    cfg = study.cfg
    bcfg = cfg.backtest
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    period = study.baselines[0].entries[1.0]["period"]
    checks = engine_checks(study)
    baselines = results_table(study.baselines)
    benchmarks = results_table(study.benchmarks)
    flagged = study.suspicious()
    horizons = bcfg.label_horizons
    spaced = max(bcfg.rebalance_days)

    best = baselines.sort_values("net_sharpe", ascending=False).iloc[0]
    spaced_ls = [e for e in study.baselines if e.params["side"] == "long_short" and _rebalance_every(e) == spaced]
    highlighted = sorted(spaced_ls, key=lambda e: e.entries[1.0]["metrics"]["net"]["sharpe"], reverse=True)[:2]
    references = [e for e in study.benchmarks if e.name == "btc_buy_and_hold" or _rebalance_every(e) == spaced]

    tiles = "".join(
        [
            tile("Période simulée", f"{fmt_int(period['n_days'])} jours", f"du {period['start']} au {period['end']}"),
            tile("Stratégies de référence", fmt_int(len(study.baselines)), "7 signaux × 2 sens × 2 fréquences"),
            tile("Meilleur Sharpe après coûts", _signed(best["net_sharpe"], 2), f"{best['name']}, {best['side']}, {best['rebalance']}"),
            tile("BTC acheté et conservé", _signed(benchmarks.iloc[0]["net_sharpe"], 2), "Sharpe après coûts (funding compris)"),
            tile("Alertes Sharpe > " + fmt_2(bcfg.suspicious_sharpe), fmt_int(len(flagged)), "au-delà : bug probable"),
            tile("Stratégies essayées à ce jour", fmt_int(journal.count_trials(cfg)), "d'après le journal des expériences"),
        ]
    )  # fmt: skip
    points = "".join(f"<li>{point}</li>" for point in key_points(study, baselines, benchmarks))

    alert = ""
    if flagged:
        names = ", ".join(f"{e.name} ({SIDE_LABEL.get(e.params.get('side'))}, {rebalance_label(_rebalance_every(e))})" for e in flagged)
        alert = (
            f'<div class="note" style="border-color:#dc3c3d"><b>Alerte.</b> Sharpe après coûts supérieur à {fmt_2(bcfg.suspicious_sharpe)} : '
            f"{html.escape(names)}. À traiter comme un bug probable : chercher une fuite d'information avant toute conclusion.</div>"
        )
    ruined = [e for e in study.baselines + study.benchmarks if e.entries[min(e.entries)]["metrics"]["diagnostics"].get("ruined_on")]
    if ruined:
        names = ", ".join(f"{e.name} ({SIDE_LABEL.get(e.params.get('side'))}, {rebalance_label(_rebalance_every(e))})" for e in ruined)
        alert += f'<div class="note" style="border-color:#dc3c3d"><b>Ruine.</b> Capital entièrement perdu en cours de route : {html.escape(names)}.</div>'

    random_table = table(
        checks["random_table"].assign(run=[f"tirage {i + 1}" for i in range(checks["n_random"])]),
        {
            "run": ("Signal aléatoire", None), "gross_sharpe": ("Sharpe avant coûts", lambda v: _signed(v, 2)),
            "gross": ("Avant coûts", _pct_year), "fees": ("Frais", _pct_year), "slippage": ("Slippage", _pct_year),
            "funding": ("Funding", _pct_year), "net": ("Après coûts", _pct_year), "turnover": ("Rotation par jour", _pct),
        },
        max_rows=None,
    )  # fmt: skip

    extremes_table = table(
        study.ic.extremes,
        {
            "feature": ("Feature", None),
            "median_spread": ("Écart des médianes", lambda v: _pct(v, signed=True, digits=3)),
            "mean_spread": ("Écart des moyennes", lambda v: _pct(v, signed=True, digits=3)),
            "trimmed_mean_spread": ("Écart des moyennes, sans les 0,1 % extrêmes", lambda v: _pct(v, signed=True, digits=3)),
        },
        max_rows=None,
    )
    ic_year = study.ic.by_year[(study.ic.by_year["horizon"] == min(horizons)) & (study.ic.by_year["n_days"] >= MIN_YEAR_DAYS)]
    ic_year = ic_year.pivot(index="feature", columns="year", values="mean_ic").reindex(study.ic.summary["feature"].drop_duplicates())
    yearly_sharpe = yearly_table(spaced_ls + references, "net_sharpe")
    yearly_return = yearly_table(spaced_ls + references, "net_return")

    # Exemple chiffré de l'écart entre moyenne et rendement composé : l'univers équipondéré.
    equal = benchmarks[benchmarks["name"] == "universe_equal_weight"].iloc[-1]
    compounding = (
        f"Exemple : l'univers équipondéré ({equal['rebalance']}) gagne {_pct_year(equal['net'])} par an en moyenne, mais son capital a "
        f"été multiplié par {fmt_2(1 + equal['net_total_return'])} sur la période, soit {_pct(equal['net_annual_return'], signed=True)} par an "
        f"en composé : sa volatilité de {_pct(equal['volatility'])} par an ronge le capital."
    )

    fragility = fragility_table([e for e in study.baselines if e.params["side"] == "long_short"])
    heaviest = fragility.loc[fragility["largest_position"].abs().idxmax()]

    tranches = tranches_table(study)
    tranches_note, tranches_section = "", ""
    if not tranches.empty:
        name = best["name"] if best["name"] in tranches.index else tranches.index[0]
        alone = tranches.loc[name].drop(ALL_TRANCHES)
        tranches_note = (
            f" Rebalancement {rebalance_label(spaced)} : le capital est réparti en {spaced} tranches égales, chacune rebalancée "
            f"tous les {spaced} jours, chacune son jour (la raison est donnée plus bas)."
        )
        tranches_section = f"""
<h3>Rebalancement {rebalance_label(spaced)} : pourquoi des tranches</h3>
<p>Rebalancer tout le portefeuille une fois tous les {spaced} jours oblige à choisir un jour, et ce choix pèse lourd. Le
tableau donne le Sharpe après coûts de chaque tranche prise seule, c'est-à-dire ce qu'aurait donné un portefeuille
entièrement rebalancé ce jour-là. Pour <code>{html.escape(name)}</code>, il va de {_signed(alone.min(), 2)} à
{_signed(alone.max(), 2)} selon le jour. Cet écart ne dit rien du signal : il tient à quelques journées extrêmes, selon que
le rebalancement tombait juste avant ou juste après. Retenir un seul jour, ce serait donc tirer au sort ; retenir le
meilleur, ce serait tricher. Les résultats de ce rapport prennent toutes les tranches ensemble (dernière colonne) :
chaque position est tenue {spaced} jours, une fraction du portefeuille est renouvelée chaque jour, et aucun jour n'est choisi.</p>
<div class="card">{_heat_table(tranches, 2.0, lambda v: _signed(v, 2), "Stratégie")}
<p class="more">Sharpe après coûts, long/short. Chaque tranche se rebalance à {cfg.execution.delay_hours:02d}:00 UTC le jour indiqué.</p></div>"""

    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Moteur de backtest et stratégies de référence – {html.escape(cfg.data.exchange)}</title><style>{CSS}
table.dense {{ font-size: 12.5px; }} table.dense th {{ white-space: normal; vertical-align: bottom; }}
table.dense td {{ border-bottom-color: #f0f0f0; }} table.dense tr.group td {{ border-top: 1px solid #c2c2c2; }}
table.dense tbody tr:first-child td {{ border-top: none; }} td.nw {{ white-space: nowrap; }}
table.heat.wide td {{ width: auto; padding: 0 8px; white-space: nowrap; }} table.heat.wide th {{ text-align: left; padding-right: 12px; }}
ul.points {{ margin: 12px 0; padding-left: 20px; }} ul.points li {{ margin: 4px 0; }}</style></head>
<body><main>
<h1>Moteur de backtest et stratégies de référence</h1>
<p class="lead">Exchange : {html.escape(cfg.data.exchange)} · config <code>{html.escape(cfg.fingerprint)}</code> ·
généré le {generated}</p>

<div class="tiles">{tiles}</div>
{alert}
<ul class="points">{points}</ul>
<div class="note">Période de recherche uniquement : le holdout (à partir du {cfg.validation.holdout_start.isoformat()}) n'a pas
été lu, et aucun rendement n'utilise un prix postérieur au {(pd.Timestamp(cfg.validation.holdout_start) - pd.Timedelta(days=1)).date().isoformat()}.
Chaque backtest de ce rapport est inscrit au journal des expériences.</div>

<h2>1. Le moteur fait-il ce qu'il doit ?</h2>
<p>Avant toute stratégie, trois épreuves. Elles sont dans les tests automatiques, sur un faux marché ; les deux
premières sont refaites ici sur les vraies données.</p>
<h3>Signal aléatoire : rien avant coûts, les coûts après</h3>
<p>{checks["n_random"]} tirages au hasard. Avant coûts, le rendement moyen est de {_pct_year(checks["random_gross_mean"])} par an
(erreur type : {_number(100 * checks["random_gross_se"], 1, signed=False)} points), avec un Sharpe compris entre {_signed(checks["random_gross_sharpe_min"], 2)} et
{_signed(checks["random_gross_sharpe_max"], 2)} : rien qui se distingue de zéro. Après coûts, {_pct_year(checks["random_net_mean"])} par an,
dont {_pct_year(checks["random_costs_mean"])} de frais et de slippage : un portefeuille qui se retourne presque
entièrement chaque jour ({_pct(checks["random_turnover"])} du capital traité par jour) est ruiné par les coûts.</p>
<details><summary>Détail des tirages</summary>{random_table}</details>
<h3>Signal qui triche : le moteur sait exploiter un vrai signal</h3>
<p>En lui donnant le rendement du lendemain, le portefeuille gagne {_pct_year(checks["cheat_gross"])} par an avant coûts,
pour un Sharpe de {fmt_2(checks["cheat_gross_sharpe"])}. C'est absurde, et c'est voulu : si le moteur décalait les
dates d'un jour, cette triche ne rapporterait rien (un test automatique le vérifie dans les deux sens).</p>
<h3>Calcul à la main</h3>
<p>Un portefeuille équipondéré de trois contrats sur trois jours redonne, au centime près, le calcul fait à la main,
avec et sans rebalancement, frais compris. Sur les vraies données, BTC acheté et conservé rapporte
{_pct(checks["btc_engine"])} avant coûts d'après le moteur, et {_pct(checks["btc_prices"])} d'après les seuls
prix de début et de fin.</p>

<h2>2. Information Coefficient des features</h2>
<p>L'IC mesure si une feature classe les contrats dans l'ordre de leur rendement futur : +1 si elle prévoit tout,
0 si elle ne voit rien, négatif si elle prévoit à l'envers. La statistique t dit si la moyenne se distingue de zéro
(au-delà de 2 en valeur absolue, le hasard devient peu probable) ; elle est corrigée du recouvrement des horizons.
L'astérisque marque ce qui reste significatif après correction pour les {len(study.ic.summary)} tests faits ici.</p>
<div class="card">{_ic_table(study.ic.summary, horizons)}
<p class="more">Rouge : la feature classe dans le même sens que le rendement futur ; bleu : en sens inverse.</p></div>
<h3>IC à {min(horizons)} jour, année par année</h3>
<div class="card">{_heat_table(ic_year, 0.10, lambda v: _signed(v, 3), "Feature")}</div>
<h3>Le classement et la moyenne ne racontent pas la même histoire</h3>
<p>Un portefeuille n'encaisse pas un classement : il encaisse la <b>moyenne</b> des rendements de ses positions. Or les
rendements sont très asymétriques : la plupart des contrats font un peu moins bien que la moyenne, et quelques-uns
font énormément mieux. Le tableau compare le dixième des contrats les mieux notés par chaque feature au dixième des
moins bien notés, sur le rendement relatif du lendemain. Quand l'écart des médianes et l'écart des moyennes n'ont pas
le même signe, le contrat typique du groupe perd, mais quelques envolées font gagner le groupe ; et quand l'écart des
moyennes change de signe dès qu'on retire les 0,1 % de rendements les plus extrêmes, le résultat tient à une poignée
de journées.</p>
<div class="card">{extremes_table}</div>

<h2>3. Stratégies de référence</h2>
<p>Sept signaux simples, sans apprentissage : momentum sur 7 à 60 jours (on achète ce qui a monté), retournement sur
1 et 3 jours (on achète ce qui a baissé), funding (on achète les funding bas, on vend les funding élevés).
Long/short : le dixième le mieux noté à l'achat pour 50 % du capital, le dixième le moins bien noté à la vente pour
50 %. Long only : le dixième le mieux noté pour 100 %. Poids proportionnels à l'inverse de la volatilité.{tranches_note}</p>
<h3>Résultats</h3>
<p>Le Sharpe rapporte le gain moyen au risque pris ; le Sortino fait de même en ne comptant comme risque que les jours
perdants. « Coûts × 2 » double les frais, le slippage et la pénalité de radiation. Le bêta mesure ce que le
portefeuille gagne ou perd quand BTC bouge de 1 % : un long/short vraiment neutre a un bêta proche de zéro.</p>
<div class="card">{_strategy_table(baselines, RESULT_COLUMNS)}</div>
<h3>D'où vient le résultat</h3>
<p>En points de pourcentage du capital par an (moyenne journalière × 365). Les colonnes s'additionnent : avant coûts
+ frais + slippage + funding + radiations = après coûts.</p>
<div class="card">{_strategy_table(baselines, COST_COLUMNS)}</div>
<div class="note"><b>Moyenne ou composé ?</b> Le tableau ci-dessus additionne des moyennes journalières : c'est ce qui permet de
décomposer le résultat poste par poste. Mais un capital ne s'additionne pas, il se compose : après −50 %, il faut +100 %
pour revenir au départ. Plus un portefeuille est volatil, plus son rendement composé (colonne en gras du premier
tableau) est inférieur à sa moyenne, d'environ la moitié du carré de sa volatilité. {compounding}</div>
<h3>Références</h3>
<div class="card">{_strategy_table(benchmarks, RESULT_COLUMNS)}</div>
<div class="card">{_strategy_table(benchmarks, COST_COLUMNS)}</div>
<div class="card">{figure(figure_baselines(study), "Stratégies de référence long/short après coûts")}</div>
<div class="card">{figure(figure_benchmarks(study, highlighted), "Références et meilleures stratégies de référence")}</div>
<h3>Année par année (long/short, rebalancement {rebalance_label(spaced)}, après coûts)</h3>
<div class="card"><p class="more" style="margin-top:0">Sharpe après coûts. Sur une seule année, un Sharpe est très bruité : son
erreur type est proche de 1.</p>
{_heat_table(yearly_sharpe, 2.0, lambda v: _signed(v, 2), "Stratégie")}</div>
<div class="card"><p class="more" style="margin-top:0">Rendement composé de l'année, après coûts ({period['end'][:4]} : année incomplète).</p>
{_heat_table(yearly_return, 1.0, lambda v: _pct(v, signed=True, digits=0), "Stratégie")}</div>
<h3>À quoi tient le résultat ?</h3>
<p>Sur {fmt_int(period["n_days"])} jours, cinq journées peuvent faire l'essentiel d'un résultat. Le tableau relit le Sharpe après
coûts de chaque stratégie long/short sans ses 5 meilleures journées, puis sans les 5 meilleures ni les 5 pires. Un
résultat qui s'effondre sans ses meilleurs jours repose sur quelques événements rares : il peut être réel (attraper de
rares envolées est le propre du momentum), mais il est très incertain, et rien ne dit que ces événements se répéteront.</p>
<p>Le levier brut est la somme des positions à l'achat et à la vente, rapportée au capital. Il vaut 1 juste après un
rebalancement, puis dérive avec les prix : une position vendue qui s'envole grossit toute seule, pendant que le capital
fond. C'est ainsi que {html.escape(heaviest["largest_position_symbol"])} a pu peser {_pct(abs(heaviest["largest_position"]), digits=0)} du
capital le {heaviest["largest_position_day"]} (<code>{html.escape(heaviest["name"])}</code>, rebalancement {heaviest["rebalance"]}),
sans que personne ne l'ait décidé.</p>
<div class="card">{_strategy_table(fragility, FRAGILITY_COLUMNS)}</div>
{tranches_section}

<h2>4. Hypothèses de coût</h2>
<div class="card"><div class="scroll"><table><thead><tr><th>Poste</th><th>Hypothèse</th><th>Remarque</th></tr></thead><tbody>
<tr><td>Exécution</td><td>prix d'ouverture de la bougie horaire, {cfg.execution.delay_hours} h après le calcul du signal</td><td>le signal est calculé à minuit UTC, sur la clôture journalière</td></tr>
<tr><td>Frais</td><td>{fmt_2(bcfg.fee_bps / 100)} % du montant traité</td><td>tarif « taker » : on prend la liquidité disponible</td></tr>
<tr><td>Slippage</td><td>{fmt_2(bcfg.half_spread_bps / 100)} % + impact de marché</td><td>l'impact grandit comme la racine du montant traité rapporté au volume moyen du contrat en USDT ; capital supposé : {fmt_int(bcfg.capital_usd)} USD</td></tr>
<tr><td>Funding</td><td>paiements réels, à leurs horaires réels</td><td>une position acheteuse paie quand le taux est positif</td></tr>
<tr><td>Radiation</td><td>sortie au dernier prix connu, moins {_pct(bcfg.delisting_penalty)}</td><td>le backtest ne connaît pas les annonces de radiation</td></tr>
</tbody></table></div></div>

<h2>5. Journal des expériences</h2>
<p>{fmt_int(len(journal.load(cfg)))} lignes dans <code>experiments/journal.jsonl</code> ; {fmt_int(journal.count_trials(cfg))} stratégies
distinctes essayées à ce jour (les contrôles du moteur, les références et les diagnostics n'en font pas partie). Ce compte
servira au Deflated Sharpe Ratio : plus on essaie de stratégies, plus le meilleur résultat doit être fort pour être crédible.</p>

<p class="lead" style="margin-top:40px">Fichiers de détail dans le même dossier : <code>strategies.csv</code>,
<code>yearly.csv</code>, <code>tranches.csv</code>, <code>fragility.csv</code>, <code>ic.csv</code>, <code>ic_by_year.csv</code>, <code>ic_extremes.csv</code>,
<code>engine_checks.csv</code>, <code>daily_returns.csv</code>.</p>
</main></body></html>
"""


def write_report(study: Study) -> Path:
    """Écrit le rapport HTML et les fichiers CSV de détail."""
    cfg = study.cfg
    directory = cfg.reports_dir / "backtest" / cfg.data.exchange
    directory.mkdir(parents=True, exist_ok=True)
    everything = study.baselines + study.benchmarks
    results_table(everything).to_csv(directory / "strategies.csv", index=False, encoding="utf-8-sig")
    yearly_long(everything).to_csv(directory / "yearly.csv", index=False, encoding="utf-8-sig")
    tranches_long(everything).to_csv(directory / "tranches.csv", index=False, encoding="utf-8-sig")
    fragility_table(everything).to_csv(directory / "fragility.csv", index=False, encoding="utf-8-sig")
    study.ic.summary.to_csv(directory / "ic.csv", index=False, encoding="utf-8-sig")
    study.ic.by_year.to_csv(directory / "ic_by_year.csv", index=False, encoding="utf-8-sig")
    study.ic.extremes.to_csv(directory / "ic_extremes.csv", index=False, encoding="utf-8-sig")
    results_table(study.checks["random"] + study.checks["cheating"]).to_csv(directory / "engine_checks.csv", index=False, encoding="utf-8-sig")
    daily = {
        f"{e.name}|{e.params.get('side')}|{_rebalance_every(e)}": e.results[min(e.results)].daily["net"] for e in everything
    }
    pd.DataFrame(daily).to_csv(directory / "daily_returns.csv", encoding="utf-8-sig")
    path = directory / "backtest_report.html"
    path.write_text(render(study), encoding="utf-8")
    return path
