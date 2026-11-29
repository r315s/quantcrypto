"""Stockage local en Parquet.

Deux niveaux :
  * `Staging` : un fichier par symbole, plus la liste des fichiers d'origine déjà intégrés.
    C'est la mémoire du téléchargement incrémental.
  * `Store` : une table finale par jeu de données, lue par tout le reste du projet.
    C'est ici que vit le verrou du holdout.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from quantcrypto.config import Config
from quantcrypto.data.schema import TABLES, TableSpec, empty_frame, enforce

SRC_COL = "src_key"  # fichier d'origine de chaque ligne (présent en staging seulement)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Écrit à côté puis renomme : une coupure en plein milieu ne laisse pas de fichier à moitié écrit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class Staging:
    """Un Parquet par symbole et par table, avec son manifeste {fichier d'origine: empreinte}."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _frame_path(self, table: str, symbol: str) -> Path:
        return self.root / table / f"{symbol}.parquet"

    def _manifest_path(self, table: str, symbol: str) -> Path:
        return self.root / table / f"{symbol}.manifest.json"

    def manifest(self, table: str, symbol: str) -> dict[str, str]:
        """Fichiers d'origine déjà intégrés pour ce symbole : {chemin: empreinte}."""
        frame_path = self._frame_path(table, symbol)
        manifest_path = self._manifest_path(table, symbol)
        if not frame_path.exists() or not manifest_path.exists():
            return {}
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def read(self, table: str, symbol: str) -> tuple[pd.DataFrame | None, dict[str, str]]:
        """Retourne (lignes déjà intégrées, manifeste). (None, {}) si le symbole est nouveau."""
        manifest = self.manifest(table, symbol)
        if not manifest:
            return None, {}
        return pd.read_parquet(self._frame_path(table, symbol)), manifest

    def write(self, table: str, symbol: str, df: pd.DataFrame, manifest: dict[str, str]) -> None:
        # Le Parquet d'abord, le manifeste ensuite : si le programme s'arrête entre les deux,
        # les fichiers concernés seront simplement réintégrés au prochain lancement.
        _atomic_write_parquet(df, self._frame_path(table, symbol))
        _atomic_write_text(json.dumps(manifest, ensure_ascii=False), self._manifest_path(table, symbol))

    def symbols(self, table: str) -> list[str]:
        directory = self.root / table
        if not directory.exists():
            return []
        return sorted(p.stem for p in directory.glob("*.parquet"))

    def combine(self, spec: TableSpec, symbols: list[str] | None = None) -> pd.DataFrame:
        """Rassemble les fichiers par symbole en une seule table (sans la colonne d'origine)."""
        wanted = self.symbols(spec.name) if symbols is None else symbols
        frames = []
        for symbol in wanted:
            path = self._frame_path(spec.name, symbol)
            if path.exists():
                frame = pd.read_parquet(path)
                if len(frame):
                    frames.append(frame)
        if not frames:
            return empty_frame(spec)
        return pd.concat(frames, ignore_index=True)


class Store:
    """Tables finales : data/parquet/<exchange>/<table>.parquet."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.dir = cfg.parquet_dir

    def path(self, table: str) -> Path:
        return self.dir / f"{table}.parquet"

    def exists(self, table: str) -> bool:
        return self.path(table).exists()

    def write(self, table: str, df: pd.DataFrame) -> Path:
        spec = TABLES[table]
        out = enforce(df, spec).sort_values(list(spec.key)).reset_index(drop=True)
        duplicated = int(out.duplicated(list(spec.key)).sum())
        if duplicated:
            raise ValueError(f"table {table} : {duplicated} doublon(s) sur la clé {spec.key}")
        _atomic_write_parquet(out, self.path(table))
        return self.path(table)

    def read(self, table: str, *, include_holdout: bool = False, columns: list[str] | None = None) -> pd.DataFrame:
        """Lit une table.

        Par défaut, les lignes du holdout (à partir de `validation.holdout_start`) sont
        retirées : le code de recherche ne peut pas les voir, même par accident. Seuls deux
        usages ont le droit de passer `include_holdout=True` : le contrôle d'intégrité des
        données, et l'évaluation finale unique de la phase 5.

        `columns` : ne lire que ces colonnes (utile pour les grosses tables). La colonne de
        date est toujours lue : c'est elle qui sert à retirer le holdout.
        """
        spec = TABLES[table]
        wanted = None if columns is None else list(dict.fromkeys([*columns, spec.time_col]))
        df = pd.read_parquet(self.path(table), columns=wanted)
        if not include_holdout:
            cutoff = pd.Timestamp(self.cfg.validation.holdout_start)
            df = df[df[spec.time_col] < cutoff].reset_index(drop=True)
        return df

    def write_json(self, name: str, payload: dict) -> Path:
        path = self.dir / name
        _atomic_write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), path)
        return path

    def read_json(self, name: str) -> dict | None:
        path = self.dir / name
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
