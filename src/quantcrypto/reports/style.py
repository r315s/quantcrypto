"""Style commun à tous les graphiques du projet.

Une seule palette et un seul jeu de règles, pour que les figures se lisent comme un
ensemble : traits fins, grille discrète, texte toujours en encre neutre (jamais dans la
couleur de la série), légende dès qu'il y a deux séries.

Les couleurs de série sont à utiliser DANS L'ORDRE : cet ordre a été vérifié pour rester
lisible par les personnes daltoniennes (écart suffisant entre couleurs voisines).
"""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")  # rendu sans fenêtre : on ne produit que des fichiers

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"  # texte principal
INK_SOFT = "#666666"  # axes, légendes, annotations
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SHADE = "#f3f3f3"  # zone mise en retrait (holdout)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

DPI = 192  # image deux fois plus dense que l'affichage : nette sur tous les écrans
PX = 72 / 96  # un pixel d'affichage, en points typographiques
LINE_WIDTH = 2 * PX
HAIRLINE = 1 * PX

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK_SOFT,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "axes.unicode_minus": True,
    }
)


def new_figure(width: float = 9.0, height: float = 3.9) -> tuple[Figure, Axes]:
    """Figure à un seul repère, avec le style du projet. Marges fixes : la géométrie est connue d'avance."""
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI, facecolor=SURFACE)
    # De haut en bas : titre, sous-titre, légende, puis le repère.
    fig.subplots_adjust(left=0.075, right=0.975, top=0.74, bottom=0.11)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(HAIRLINE)
    ax.grid(axis="y", color=GRID, linewidth=HAIRLINE)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelsize=9)
    return fig, ax


def title(ax: Axes, text: str, subtitle: str | None = None) -> None:
    """Titre aligné à gauche, sous-titre en encre douce."""
    ax.figure.text(0.012, 0.965, text, fontsize=11.5, fontweight="bold", color=INK, va="top")
    if subtitle:
        ax.figure.text(0.012, 0.9, subtitle, fontsize=9, color=INK_SOFT, va="top")


def legend(ax: Axes, handles=None, labels=None, ncol: int | None = None) -> None:
    """Légende sans cadre, entre le sous-titre et le repère. Sur une ligne, sauf si `ncol` en demande plusieurs.

    Avec plusieurs lignes, la légende monte : il faut alors descendre le haut du repère
    (`fig.subplots_adjust(top=...)`) pour qu'elle ne touche pas le sous-titre.
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(-0.005, 1.03),
        ncol=len(labels) if ncol is None else ncol,
        frameon=False,
        fontsize=9,
        labelcolor=INK_SOFT,
        handlelength=1.4,
        columnspacing=2.0,
        borderaxespad=0.0,
    )


def end_label(ax: Axes, x, y: float, text: str) -> None:
    """Étiquette posée à droite du dernier point d'une série (texte en encre neutre)."""
    ax.annotate(
        text, xy=(x, y), xytext=(8, 0), textcoords="offset points",
        va="center", ha="left", fontsize=9, color=INK, annotation_clip=False,
    )  # fmt: skip


def rounded_bars(ax: Axes, xs, heights, width: float, color: str, label: str | None = None) -> None:
    """Barres verticales fines : sommet arrondi (4 px), base carrée posée sur l'axe.

    À appeler APRÈS avoir fixé les limites des axes, avec une limite basse à 0 : la barre
    est dessinée un peu plus bas que l'axe et le repère rogne ce qui dépasse.
    """
    inverse = ax.transData.inverted()
    (x0, y0), (x1, y1) = inverse.transform([(0, 0), (1, 1)])
    unit_x, unit_y = abs(x1 - x0), abs(y1 - y0)  # taille d'un pixel de l'image, en unités des axes
    radius_px = 4 * DPI / 96
    for index, (x, height) in enumerate(zip(xs, heights)):
        if height <= 0:
            continue
        drop = 3 * radius_px * unit_y
        patch = FancyBboxPatch(
            (x - width / 2, -drop),
            width,
            height + drop,
            boxstyle=f"round,pad=0,rounding_size={radius_px * unit_x}",
            mutation_aspect=unit_y / unit_x,
            facecolor=color,
            edgecolor="none",
            label=label if index == 0 else None,
        )
        ax.add_patch(patch)


def to_base64(fig: Figure) -> str:
    """Encode la figure en PNG pour l'insérer directement dans une page HTML."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
