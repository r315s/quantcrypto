"""Sources de données. `get_source` choisit celle que désigne la config."""

from __future__ import annotations

from quantcrypto.config import Config
from quantcrypto.data.sources.base import DataSource, SyncReport

__all__ = ["DataSource", "SyncReport", "get_source"]


def get_source(cfg: Config) -> DataSource:
    if cfg.data.source == "binance_vision":
        from quantcrypto.data.sources.binance_vision import BinanceVisionSource

        return BinanceVisionSource(cfg)
    if cfg.data.source == "ccxt":
        from quantcrypto.data.sources.ccxt_source import CcxtSource

        return CcxtSource(cfg)
    raise ValueError(f"source inconnue : {cfg.data.source!r}")
