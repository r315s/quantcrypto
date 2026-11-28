"""Référentiel officiel des contrats d'un exchange.

Pour Binance, il vient de l'instantané `GET /fapi/v1/exchangeInfo` : la liste officielle des
contrats avec leur type (crypto, action, matière première...), leur statut et leurs dates de
cotation et de radiation.

Ce référentiel sert à deux choses :
  * vérifier nos dates de cotation et de radiation, déduites des bougies ;
  * classer les contrats (crypto ou non) d'après un critère OBJECTIF fourni par l'exchange,
    et non d'après leurs performances.

Limites : c'est une photo prise à une date donnée, et elle ne connaît que le dernier contrat
à avoir porté chaque nom. Les contrats les plus anciens, déjà retirés de la liste, n'y sont pas.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from quantcrypto.config import Config

COLUMNS = [
    "symbol", "contract_type", "underlying_type", "underlying_subtype", "status",
    "quote_asset", "onboard_date", "delivery_date",
]  # fmt: skip


def exchange_info_to_frame(payload: dict) -> pd.DataFrame:
    """Convertit la réponse JSON de Binance en tableau."""
    rows = []
    for item in payload["symbols"]:
        rows.append(
            {
                "symbol": item["symbol"],
                "contract_type": item["contractType"],
                "underlying_type": item["underlyingType"],
                "underlying_subtype": "|".join(item.get("underlyingSubType") or []),
                "status": item["status"],
                "quote_asset": item["quoteAsset"],
                "onboard_date": pd.Timestamp(item["onboardDate"], unit="ms"),
                # Tant qu'aucune radiation n'est programmée, Binance met une date en l'an 2100.
                "delivery_date": pd.Timestamp(item["deliveryDate"], unit="ms"),
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("symbol").reset_index(drop=True)


def reference_path(cfg: Config) -> Path:
    return cfg.root / "config" / "reference" / f"{cfg.data.exchange}_contracts.csv"


def load_reference(cfg: Config) -> pd.DataFrame | None:
    """Liste officielle des contrats de l'exchange de la config, ou None s'il n'y en a pas."""
    path = reference_path(cfg)
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["onboard_date", "delivery_date"])


def write_reference(json_path: Path, csv_path: Path) -> pd.DataFrame:
    """Écrit le référentiel versionné (config/reference/<exchange>_contracts.csv)."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    frame = exchange_info_to_frame(payload)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False, encoding="utf-8", date_format="%Y-%m-%d %H:%M:%S", lineterminator="\n")
    return frame
