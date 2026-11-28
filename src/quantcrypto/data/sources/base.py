"""Ce que toutes les sources de données ont en commun.

Une source sait faire deux choses :
  * `sync(dataset)` : télécharger ce qui manque puis reconstruire la table finale ;
  * `build(dataset)` : reconstruire la table finale à partir de ce qui est déjà sur le disque.
Les tables finales suivent le schéma canonique (schema.py). Changer d'exchange revient à
choisir une autre source dans la config.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Protocol

import pandas as pd

from quantcrypto.config import Config
from quantcrypto.data.schema import TableSpec, enforce
from quantcrypto.data.store import SRC_COL, Staging, Store


@dataclass
class SyncReport:
    """Bilan d'une synchronisation, enregistré à côté de la table."""

    dataset: str
    source: str
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    n_symbols: int = 0  # dossiers ou marchés interrogés
    n_files_remote: int = 0  # fichiers proposés par la source sur la période demandée
    n_files_fetched: int = 0  # fichiers réellement intégrés pendant ce lancement
    n_bytes_downloaded: int = 0
    n_rows: int = 0  # lignes de la table finale
    n_duplicates_dropped: int = 0  # même ligne livrée par deux fichiers d'origine
    n_rows_filled: int = 0  # lignes venues des fichiers de comblement (jours absents des fichiers principaux)
    n_rows_patched: int = 0  # lignes ajoutées par un correctif versionné (config/reference/)
    cleaning: dict | None = None  # décompte des règles de nettoyage (clean.py)
    seconds: float = 0.0
    ignored_files: list[str] = field(default_factory=list)  # fichiers de la source au nom inattendu
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class DataSource(Protocol):
    name: str

    def list_symbols(self) -> list[str]:
        """Identifiants des contrats perpétuels disponibles."""
        ...

    def sync(self, dataset: str, shard: tuple[int, int] | None = None) -> SyncReport:
        """Télécharge ce qui manque puis reconstruit la table finale."""
        ...

    def build(self, dataset: str) -> SyncReport:
        """Reconstruit la table finale sans accès réseau."""
        ...


def shard_of(symbol: str, n_shards: int) -> int:
    """Numéro de lot d'un symbole, stable d'un lancement à l'autre."""
    return zlib.crc32(symbol.encode("utf-8")) % n_shards


def guard_source(cfg: Config, dataset: str, source_id: str) -> None:
    """Refuse d'écrire dans un dossier de tables qui appartient à une autre source.

    Sans ce garde-fou, lancer la source ccxt de Bybit avec `data.exchange: binance`
    écraserait en silence les tables construites à partir des archives de Binance.
    """
    previous = Store(cfg).read_json(f"_sync_{dataset}.json")
    if previous and previous.get("source") != source_id:
        raise RuntimeError(
            f"{cfg.parquet_dir} contient déjà des tables de la source « {previous.get('source')} ». "
            f"Pour utiliser « {source_id} », donnez un autre nom à data.exchange dans la config."
        )


def collect(
    cfg: Config, staging: Staging, spec: TableSpec, symbols: list[str], report: SyncReport
) -> pd.DataFrame:
    """Rassemble les fichiers par symbole en une table brute, bornée aux dates de la config.

    La colonne `src_key` (fichier d'origine de chaque ligne) est conservée en dernière position.
    """
    df = staging.combine(spec, symbols)
    if SRC_COL not in df.columns:
        df[SRC_COL] = ""
    start = pd.Timestamp(cfg.data.start_date)
    end = pd.Timestamp(cfg.data.end_date) + pd.Timedelta(days=1)
    df = df[(df[spec.time_col] >= start) & (df[spec.time_col] < end)]
    # Si deux fichiers d'origine livrent la même ligne (un mensuel et un journalier), on garde
    # celle du mensuel : « monthly » vient après « daily » dans l'ordre alphabétique.
    df = df.sort_values([*spec.key, SRC_COL], kind="stable")
    duplicated = df.duplicated(list(spec.key), keep="last")
    report.n_duplicates_dropped = int(duplicated.sum())
    kept = df[~duplicated]
    out = enforce(kept, spec)
    out[SRC_COL] = kept[SRC_COL].astype(str).to_numpy()
    return out.reset_index(drop=True)
