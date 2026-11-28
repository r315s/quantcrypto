"""Nettoyage : des lignes brutes d'une source aux tables finales.

Chaque règle est explicite et COMPTÉE : le rapport de qualité affiche combien de lignes
chacune a touchées. Rien n'est supprimé pour « faire plus joli ». En particulier, un prix
extrême n'est jamais retiré ici : en crypto, une chute de 99 % peut être vraie.

Règles pour les bougies :
  1. Bougies fantômes. Une journée sans aucune transaction (volume nul) n'est pas une
     journée de cotation : on ne pouvait ni acheter ni vendre. Binance en fabrique
     notamment après une radiation, parfois pendant des mois, avec un prix figé.
     On les écarte, sinon le contrat aurait l'air vivant avec un rendement de 0 %.
  2. Dossiers d'un même contrat. Binance range une partie de l'historique d'un contrat
     radié dans un dossier « ...SETTLED », qui recoupe le dossier d'origine. On regroupe
     ces dossiers sous le nom que portait le contrat, à raison d'une seule ligne par jour.
     En cas de désaccord, le dossier d'origine l'emporte et le conflit est noté.

Règle pour les autres tables :
  3. Correctifs. Quand la source principale n'a pas une donnée qui existe ailleurs (le
     funding de quelques vieux contrats), les lignes manquantes viennent d'un petit fichier
     versionné. On n'ajoute que ce qui manque ; rien n'est remplacé.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import pandas as pd

from quantcrypto.config import Config
from quantcrypto.data.schema import KLINES, TableSpec, enforce

_VALUE_COLS = ["open", "high", "low", "close", "volume"]
_MAX_CONFLICTS_LISTED = 200


@dataclass
class CleanReport:
    table: str
    n_raw_rows: int = 0
    n_ghost_rows: int = 0  # bougies à volume nul écartées
    n_ghost_trailing: int = 0  # dont : après la dernière journée négociée du contrat
    n_folder_duplicates: int = 0  # lignes en double entre dossiers d'un même contrat
    n_folder_conflicts: int = 0  # jours où deux dossiers donnent des lignes différentes
    conflicts: list[dict] = field(default_factory=list)
    n_clean_rows: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _identity(symbol: str) -> str:
    return symbol


def _rename_to_ticker(raw: pd.DataFrame, ticker_of: Callable[[str], str]) -> pd.DataFrame:
    """Ajoute `folder` (nom d'origine) et remplace `symbol` par le nom du contrat."""
    df = raw.copy()
    df["folder"] = df["symbol"]
    mapping = {folder: ticker_of(folder) for folder in df["folder"].unique()}
    df["symbol"] = df["folder"].map(mapping)
    df["is_base"] = df["folder"] == df["symbol"]
    return df


def merge_folders(
    raw: pd.DataFrame, spec: TableSpec, ticker_of: Callable[[str], str] = _identity
) -> tuple[pd.DataFrame, CleanReport]:
    """Une ligne par (contrat, instant), le dossier d'origine étant prioritaire."""
    report = CleanReport(table=spec.name, n_raw_rows=len(raw))
    df = _rename_to_ticker(raw, ticker_of)
    key = list(spec.key)
    values = [c for c in spec.dtypes if c not in key]

    duplicated = df.duplicated(key, keep=False)
    if duplicated.any():
        groups = df[duplicated].groupby(key, sort=False)[values]
        differs = groups.nunique(dropna=False).gt(1).any(axis=1)
        report.n_folder_conflicts = int(differs.sum())
        listed = differs[differs].index[:_MAX_CONFLICTS_LISTED]
        report.conflicts = [dict(zip(key, map(str, item))) for item in listed]

    df = df.sort_values([*key, "is_base"], kind="stable")
    keep = ~df.duplicated(key, keep="last")  # la dernière ligne est celle du dossier d'origine
    report.n_folder_duplicates = int((~keep).sum())
    out = enforce(df[keep], spec).reset_index(drop=True)
    report.n_clean_rows = len(out)
    return out, report


def load_patch(cfg: Config, spec: TableSpec) -> pd.DataFrame | None:
    """Correctif versionné d'une table, s'il existe : config/reference/<exchange>_<table>_patch.csv.

    Un correctif ne fait qu'AJOUTER des lignes absentes de la source principale, avec leur
    provenance documentée dans le README. Il ne modifie ni ne supprime jamais une ligne.
    """
    path = cfg.root / "config" / "reference" / f"{cfg.data.exchange}_{spec.name}_patch.csv"
    if not path.exists():
        return None
    patch = enforce(pd.read_csv(path), spec)
    start = pd.Timestamp(cfg.data.start_date)
    end = pd.Timestamp(cfg.data.end_date) + pd.Timedelta(days=1)
    return patch[(patch[spec.time_col] >= start) & (patch[spec.time_col] < end)].reset_index(drop=True)


def apply_patch(df: pd.DataFrame, patch: pd.DataFrame, spec: TableSpec) -> tuple[pd.DataFrame, int]:
    """Ajoute à `df` les lignes du correctif qui n'y sont pas déjà. Renvoie (table, lignes ajoutées).

    Deux lignes désignent le même événement si elles ont le même contrat et le même instant
    à la minute près : les horodatages de funding portent quelques millisecondes de bruit.
    """

    def event_key(frame: pd.DataFrame) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays([frame["symbol"], frame[spec.time_col].dt.round("min")])

    missing = ~event_key(patch).isin(event_key(df))
    added = patch[missing]
    if added.empty:
        return df, 0
    out = pd.concat([df, added], ignore_index=True).sort_values(list(spec.key)).reset_index(drop=True)
    return out, int(len(added))


def clean_klines(
    raw: pd.DataFrame, ticker_of: Callable[[str], str] = _identity
) -> tuple[pd.DataFrame, CleanReport]:
    """Applique les règles 1 et 2 aux bougies brutes."""
    traded = raw[raw["volume"] > 0]
    out, report = merge_folders(traded, KLINES, ticker_of)
    report.n_raw_rows = len(raw)
    report.n_ghost_rows = len(raw) - len(traded)

    # Combien de bougies fantômes tombent après la dernière journée négociée du contrat ?
    ghosts = _rename_to_ticker(raw[raw["volume"] <= 0], ticker_of)
    last_trade = out.groupby("symbol")["date"].max()
    after = ghosts["date"] > ghosts["symbol"].map(last_trade)
    never_traded = ~ghosts["symbol"].isin(last_trade.index)
    report.n_ghost_trailing = int((after | never_traded).sum())
    return out, report
