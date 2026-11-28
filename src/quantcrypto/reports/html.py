"""Petits outils communs aux rapports HTML : mise en forme des nombres, tableaux, tuiles, style."""

from __future__ import annotations

import html
from typing import Callable

import pandas as pd

MAX_ROWS = 25  # lignes montrées par tableau de détail ; le reste est dans les fichiers CSV


def fmt_int(value) -> str:
    return "–" if pd.isna(value) else f"{int(value):,}".replace(",", " ")


def fmt_pct(value) -> str:
    return "–" if pd.isna(value) else f"{value:.1%}".replace(".", ",")


def fmt_pct2(value) -> str:
    return "–" if pd.isna(value) else f"{value:.2%}".replace(".", ",")


def fmt_signed_pct(value) -> str:
    return "–" if pd.isna(value) else f"{value:+.1%}".replace(".", ",")


def fmt_num(value) -> str:
    return "–" if pd.isna(value) else f"{value:.4g}".replace(".", ",")


def fmt_2(value) -> str:
    return "–" if pd.isna(value) else f"{value:.2f}".replace(".", ",")


def fmt_day(value) -> str:
    return "–" if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def table(
    df: pd.DataFrame,
    columns: dict[str, tuple[str, Callable | None]],
    max_rows: int | None = MAX_ROWS,
) -> str:
    """Tableau HTML. `columns` : nom de colonne -> (intitulé, fonction de mise en forme)."""
    if df.empty:
        return '<p class="none">Aucun cas.</p>'
    shown = df if max_rows is None else df.head(max_rows)
    head = "".join(f"<th>{html.escape(label)}</th>" for label, _ in columns.values())
    body = []
    for row in shown[list(columns)].itertuples(index=False):
        cells = []
        for value, (_, fmt) in zip(row, columns.values()):
            numeric = fmt is not None and fmt is not fmt_day
            text = fmt(value) if fmt is not None else ("–" if pd.isna(value) else str(value))
            cells.append(f'<td class="{"num" if numeric else ""}">{html.escape(text)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    more = ""
    if max_rows is not None and len(df) > max_rows:
        more = f'<p class="more">{fmt_int(max_rows)} premières lignes sur {fmt_int(len(df))}.</p>'
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>{more}'


def tile(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="tile-note">{html.escape(note)}</div>' if note else ""
    return (
        f'<div class="tile"><div class="tile-label">{html.escape(label)}</div>'
        f'<div class="tile-value">{html.escape(value)}</div>{note_html}</div>'
    )


def figure(image: str, alt: str) -> str:
    return f'<img class="figure" alt="{html.escape(alt)}" src="data:image/png;base64,{image}">'


CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f9f9f9; color: #191919;
       font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 960px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 44px 0 8px; }
h3 { font-size: 15px; margin: 26px 0 6px; }
p { margin: 8px 0; }
.lead { color: #666; margin-bottom: 20px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; margin: 16px 0; }
.tile { background: #fff; border: 1px solid rgba(11,11,11,.10); border-radius: 8px; padding: 12px 14px; }
.tile-label { color: #666; font-size: 13px; }
.tile-value { font-size: 24px; font-weight: 600; margin-top: 2px; }
.tile-note { color: #666; font-size: 12px; margin-top: 2px; }
.card { background: #fff; border: 1px solid rgba(11,11,11,.10); border-radius: 8px; padding: 14px 16px; margin: 12px 0; }
.figure { display: block; width: 100%; height: auto; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th { text-align: left; color: #666; font-weight: 600; border-bottom: 1px solid #c2c2c2; padding: 6px 10px 6px 0; white-space: nowrap; }
td { border-bottom: 1px solid #e7e7e7; padding: 5px 10px 5px 0; vertical-align: top; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.none, .more { color: #666; font-size: 13px; }
.badge { display: inline-block; border-radius: 4px; padding: 0 6px; font-size: 12px; border: 1px solid #c2c2c2; color: #191919; white-space: nowrap; }
.badge.error { border-color: #dc3c3d; }
details { margin: 8px 0; }
summary { cursor: pointer; color: #666; font-size: 13.5px; }
code { background: #efefef; border-radius: 3px; padding: 0 4px; font-size: 13px; }
.note { border-left: 3px solid #c2c2c2; padding: 2px 0 2px 12px; color: #444; margin: 14px 0; }
.sub { color: #666; font-size: 12.5px; margin-top: 3px; }
table.heat { width: auto; font-size: 12.5px; }
table.heat th { border-bottom: none; padding: 4px 6px; font-weight: 400; }
table.heat th.col { writing-mode: vertical-rl; transform: rotate(180deg); text-align: left; vertical-align: bottom; height: 108px; }
table.heat td { border: 2px solid #fff; padding: 0; width: 46px; height: 30px; text-align: center; font-variant-numeric: tabular-nums; }
.legend-scale { display: inline-block; width: 150px; height: 10px; border-radius: 5px; vertical-align: middle; margin: 0 8px;
                background: linear-gradient(to right, #257de0, #efefef, #ec4647); }
"""
