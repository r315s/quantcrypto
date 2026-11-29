"""Règles de passage d'ordres de l'exchange : montant minimum et pas de quantité de chaque contrat.

Sur un exchange, on ne peut pas acheter n'importe quelle quantité :

  * le **pas de quantité** : la quantité d'un ordre est un multiple d'un pas propre au contrat
    (0,001 BTC, 1 DOGE...) ;
  * le **montant minimum** : un ordre doit valoir au moins une certaine somme (5 USDT pour la
    plupart des contrats de Binance, 50 pour BTC).

Avec 100 000 USD, ces règles ne changent rien. Avec 1 000 USD répartis sur une quinzaine de
contrats, certains ordres deviennent impossibles : c'est ce que le backtest doit savoir.

Source. Un instantané de la réponse officielle de l'exchange (Binance : GET
/fapi/v1/exchangeInfo, filtres LOT_SIZE, MARKET_LOT_SIZE et MIN_NOTIONAL), converti en un petit
fichier versionné, config/reference/<exchange>_trading_rules.csv.

Deux limites, assumées :

  * l'instantané décrit les règles du jour où il a été pris. Elles sont appliquées à tout
    l'historique, faute d'archive officielle des règles passées ;
  * les contrats disparus de la liste officielle n'y figurent plus. Pour eux, le pas est déduit
    des volumes échangés (un volume horaire est une somme d'ordres, donc un multiple du pas) et
    le montant minimum est celui de la config (`backtest.default_min_notional_usd`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantcrypto.config import Config

OFFICIAL = "exchangeInfo"
INFERRED = "déduit des volumes"
DEFAULT = "défaut"
COLUMNS = ["symbol", "min_notional", "step_size", "min_qty", "source", "snapshot"]
_SMALLEST = 2000  # nombre de petits volumes examinés : c'est sur eux que le pas se voit le mieux


@dataclass(frozen=True)
class TradingRules:
    """Les règles, alignées sur une liste de contrats (une valeur par contrat, dans le même ordre)."""

    min_notional: pd.Series  # montant minimum d'un ordre, en USD
    step_size: pd.Series  # pas de quantité ; 0 = aucune contrainte connue
    min_qty: pd.Series  # quantité minimale d'un ordre
    source: pd.Series

    @classmethod
    def uniform(cls, symbols: pd.Index, min_notional: float = 0.0, step_size: float = 0.0) -> "TradingRules":
        """Les mêmes règles pour tous les contrats (par défaut : aucune contrainte)."""
        constant = lambda value: pd.Series(value, index=symbols, dtype=float)  # noqa: E731
        return cls(constant(min_notional), constant(step_size), constant(step_size), pd.Series(DEFAULT, index=symbols))

    def aligned(self, symbols: pd.Index, default_min_notional: float) -> "TradingRules":
        """Les règles pour ces contrats ; un contrat inconnu reçoit le montant minimum par défaut et aucun pas."""
        return TradingRules(
            self.min_notional.reindex(symbols).fillna(default_min_notional),
            self.step_size.reindex(symbols).fillna(0.0),
            self.min_qty.reindex(symbols).fillna(0.0),
            self.source.reindex(symbols).fillna(DEFAULT),
        )


def rules_from_exchange_info(payload: dict, quote: str) -> pd.DataFrame:
    """Règles officielles de chaque contrat coté dans la devise `quote`, d'après une réponse exchangeInfo de Binance.

    Les ordres du backtest sont des ordres au marché : on retient le plus grand des deux pas
    (LOT_SIZE et MARKET_LOT_SIZE) et la plus grande des deux quantités minimales.
    """
    rows = []
    for item in payload["symbols"]:
        if item.get("quoteAsset") != quote:
            continue
        filters = {f["filterType"]: f for f in item["filters"]}
        lot, market = filters.get("LOT_SIZE", {}), filters.get("MARKET_LOT_SIZE", {})
        step = max(float(lot.get("stepSize", 0.0)), float(market.get("stepSize", 0.0)))
        min_qty = max(float(lot.get("minQty", 0.0)), float(market.get("minQty", 0.0)))
        rows.append(
            {
                "symbol": item["symbol"],
                "min_notional": float(filters.get("MIN_NOTIONAL", {}).get("notional", 0.0)),
                "step_size": step,
                "min_qty": max(min_qty, step),
            }
        )
    return pd.DataFrame(rows, columns=["symbol", "min_notional", "step_size", "min_qty"])


def infer_step(volumes: np.ndarray, tolerance: float = 0.005) -> float:
    """Pas de quantité déduit de volumes échangés : la plus grande puissance de dix (au plus 1) dont presque tous sont multiples.

    Un volume est une somme d'ordres, et chaque ordre est un multiple du pas : le volume l'est
    donc aussi. `tolerance` : part de volumes aberrants tolérée (les archives en contiennent).
    Renvoie NaN s'il n'y a rien à examiner.
    """
    values = np.asarray(volumes, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) == 0:
        return float("nan")
    values = np.sort(values)[:_SMALLEST]
    for decimals in range(0, 9):
        scaled = values * 10.0**decimals
        multiples = np.abs(scaled - np.round(scaled)) < 1e-6 * np.maximum(scaled, 1.0)
        if multiples.mean() >= 1.0 - tolerance:
            return float(10.0**-decimals)
    return float(10.0**-8)


def infer_steps(hourly: pd.DataFrame) -> pd.Series:
    """Pas déduit pour chaque contrat, à partir de la colonne `volume` des bougies horaires."""
    return hourly.groupby("symbol", sort=True)["volume"].apply(lambda column: infer_step(column.to_numpy())).rename("step_size")


def build_trading_rules(
    official: pd.DataFrame, inferred: pd.Series, symbols: list[str], default_min_notional: float, snapshot: str
) -> pd.DataFrame:
    """Une ligne par contrat : la règle officielle si elle existe, sinon le pas déduit et le montant minimum par défaut."""
    known = official.set_index("symbol")
    rows = []
    for symbol in sorted(symbols):
        if symbol in known.index:
            rule = known.loc[symbol]
            rows.append((symbol, float(rule["min_notional"]), float(rule["step_size"]), float(rule["min_qty"]), OFFICIAL, snapshot))
        else:
            step = float(inferred.get(symbol, np.nan))
            step = 0.0 if np.isnan(step) else step
            rows.append((symbol, float(default_min_notional), step, step, INFERRED if step > 0 else DEFAULT, snapshot))
    return pd.DataFrame(rows, columns=COLUMNS)


def agreement(official: pd.DataFrame, inferred: pd.Series) -> dict[str, float]:
    """Sur les contrats qui ont les deux : le pas déduit des volumes retrouve-t-il le pas officiel ?"""
    both = official.set_index("symbol")["step_size"].to_frame("official").join(inferred.rename("inferred"), how="inner").dropna()
    if both.empty:
        return {"n": 0, "same": float("nan"), "finer": float("nan"), "coarser": float("nan")}
    ratio = both["inferred"] / both["official"]
    return {
        "n": int(len(both)),
        "same": float(np.isclose(ratio, 1.0).mean()),
        "finer": float((ratio < 1.0 - 1e-9).mean()),  # pas déduit plus fin que l'officiel : contrainte sous-estimée
        "coarser": float((ratio > 1.0 + 1e-9).mean()),
    }


def rules_path(cfg: Config) -> Path:
    return cfg.root / "config" / "reference" / f"{cfg.data.exchange}_trading_rules.csv"


def write_rules(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[COLUMNS].to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def load_trading_rules(cfg: Config, symbols: pd.Index) -> TradingRules:
    """Les règles versionnées, alignées sur `symbols`. Une erreur si le fichier manque : sans lui, le
    backtest « exécutable » ne serait soumis à aucune contrainte, sans que rien ne le signale."""
    path = rules_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"règles de passage d'ordres absentes : {path}. Les créer avec « quantcrypto trading-rules --from-json <fichier> »."
        )
    frame = pd.read_csv(path, encoding="utf-8").set_index("symbol")
    rules = TradingRules(frame["min_notional"], frame["step_size"], frame["min_qty"], frame["source"])
    return rules.aligned(symbols, cfg.backtest.default_min_notional_usd)
