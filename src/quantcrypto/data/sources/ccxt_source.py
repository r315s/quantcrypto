"""Source « ccxt » : l'API publique d'un exchange, par la bibliothèque ccxt.

À quoi elle sert :
  * changer d'exchange (Bybit, OKX...) sans toucher au reste du projet ;
  * plus tard, récupérer les jours récents pour du paper trading.

Sa limite, à ne jamais oublier : une API ne liste que les contrats ENCORE COTÉS. Un
historique construit avec cette seule source ignore tous les contrats radiés : c'est le
biais du survivant. Pour la recherche sur Binance, la source de référence reste
`binance_vision`.

Ce qui est approximatif ici, faute de mieux dans l'interface commune de ccxt :
  * `quote_volume` (volume en USDT) est estimé par volume x moyenne (ouverture, plus haut,
    plus bas, clôture) ;
  * `trades` et les volumes « taker » sont absents ;
  * l'intervalle de funding est déduit de l'écart entre deux paiements.

Exchanges vérifiés (2026-11-28) : Bybit, Binance (binanceusdm) et OKX. Sur ces trois-là, ccxt
donne le volume en unités de l'actif. Ce n'est pas garanti ailleurs : certains exchanges
comptent en nombre de contrats. Avant d'utiliser un nouvel exchange, lancer
`quantcrypto compare` contre un exchange connu (un rapport de volumes de 0,01 ou de 1000
trahit une erreur d'unité), puis le contrôle qualité, qui signale les trous de bougies et
les paiements de funding manquants.

Limites connues des API : OKX ne garde qu'environ trois mois de funding, et seul Bybit donne
l'historique journalier d'open interest contrat par contrat.

Réseau filtré : si l'exchange est inaccessible depuis votre réseau, la variable
d'environnement QUANTCRYPTO_PROXY permet de passer par un relais que vous contrôlez
(par exemple un tunnel SSH vers votre propre serveur : socks5h://127.0.0.1:1080).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from quantcrypto.config import Config
from quantcrypto.data.clean import apply_patch, clean_klines, load_patch, merge_folders
from quantcrypto.data.schema import DATASET_TABLE, KLINES_RAW, TableSpec, empty_frame, enforce
from quantcrypto.data.sources.base import SyncReport, collect, guard_source, shard_of
from quantcrypto.data.store import SRC_COL, Staging, Store

log = logging.getLogger(__name__)

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
PROXY_ENV = "QUANTCRYPTO_PROXY"

# Nombre maximal de paiements de funding renvoyés par requête.
FUNDING_PAGE = {"binanceusdm": 1000, "binance": 1000, "bybit": 200, "okx": 100}
# Exchanges dont l'API donne l'historique journalier complet d'open interest, contrat par contrat.
OPEN_INTEREST_HISTORY = frozenset({"bybit"})
OPEN_INTEREST_PAGE = 200


class Market(NamedTuple):
    symbol: str  # nom canonique, par exemple BTCUSDT
    ccxt_symbol: str  # nom chez ccxt, par exemple BTC/USDT:USDT


def connect(exchange_id: str, timeout_s: int) -> Any:
    """Ouvre un client ccxt public (aucune clé d'API n'est utilisée ni nécessaire)."""
    import ccxt

    if exchange_id not in ccxt.exchanges:
        raise ValueError(f"exchange inconnu de ccxt : {exchange_id!r}")
    exchange = getattr(ccxt, exchange_id)(
        {"enableRateLimit": True, "timeout": timeout_s * 1000, "options": {"defaultType": "swap"}}
    )
    proxy = os.environ.get(PROXY_ENV)
    if proxy:
        if proxy.startswith("socks"):
            exchange.socksProxy = proxy
        else:
            exchange.httpsProxy = proxy
        log.info("connexion à %s par le relais défini dans %s", exchange_id, PROXY_ENV)
    return exchange


def _ms(day) -> int:
    return int(pd.Timestamp(day).value // 1_000_000)


class CcxtSource:
    name = "ccxt"

    def __init__(self, cfg: Config, exchange: Any | None = None, now_ms: int | None = None) -> None:
        self.cfg = cfg
        self.exchange_id = cfg.data.ccxt_exchange
        self.source_id = f"{self.name}:{self.exchange_id}"
        self.ex = exchange if exchange is not None else connect(self.exchange_id, cfg.download.timeout_s)
        self.staging = Staging(cfg.staging_dir / f"ccxt_{self.exchange_id}")
        self._now_ms = now_ms  # réglable pour les tests

    def _now(self) -> int:
        return self._now_ms if self._now_ms is not None else int(time.time() * 1000)

    # -- Contrats ---------------------------------------------------------------------

    def markets(self) -> list[Market]:
        """Perpétuels « linéaires » (gains en stablecoin) cotés et réglés dans la devise de la config."""
        quote = self.cfg.data.quote
        found: dict[str, Market] = {}
        for market in self.ex.load_markets().values():
            if not (market.get("swap") and market.get("linear")):
                continue
            if market.get("quote") != quote or market.get("settle") != quote:
                continue
            base = str(market.get("baseId") or market["base"]).upper()
            symbol = f"{base}{quote}"
            found.setdefault(symbol, Market(symbol, market["symbol"]))
        markets = sorted(found.values())
        if self.cfg.data.symbols is not None:
            wanted = set(self.cfg.data.symbols)
            unknown = sorted(wanted - set(found))
            if unknown:
                raise ValueError(f"contrat(s) absent(s) de {self.exchange_id} : {unknown}")
            markets = [m for m in markets if m.symbol in wanted]
        return markets

    def list_symbols(self) -> list[str]:
        return [market.symbol for market in self.markets()]

    # -- Lecture de l'API -------------------------------------------------------------

    def _ohlcv_page(self) -> int:
        try:
            return int(self.ex.features["swap"]["linear"]["fetchOHLCV"]["limit"])
        except (AttributeError, KeyError, TypeError, ValueError):
            return 100

    def fetch_klines(self, market: Market, since_ms: int, until_ms: int) -> list[dict]:
        """Bougies journalières TERMINÉES dont l'ouverture tombe dans [since_ms, until_ms]."""
        # La bougie du jour en cours bouge encore : la garder reviendrait à utiliser une valeur
        # qui n'était pas définitive au moment où on la lit.
        last_complete = (self._now() // DAY_MS - 1) * DAY_MS
        until_ms = min(until_ms, last_complete)
        page = self._ohlcv_page()
        bars: dict[int, list[float]] = {}
        cursor = since_ms
        while cursor <= until_ms:
            batch = self.ex.fetch_ohlcv(market.ccxt_symbol, "1d", since=cursor, limit=page)
            fresh = [bar for bar in batch if bar[0] >= cursor]
            if not fresh:
                # Rien dans cette fenêtre (contrat pas encore coté) : on passe à la suivante.
                cursor += page * DAY_MS
                continue
            for bar in fresh:
                if bar[0] <= until_ms and bar[0] % DAY_MS == 0:
                    bars[bar[0]] = bar[1:6]
            cursor = max(bar[0] for bar in fresh) + DAY_MS
        records = []
        for stamp in sorted(bars):
            open_, high, low, close, volume = (float(x) for x in bars[stamp])
            records.append(
                {
                    "symbol": market.symbol, "date": np.datetime64(stamp, "ms"),
                    "open": open_, "high": high, "low": low, "close": close, "volume": volume,
                    "quote_volume": volume * (open_ + high + low + close) / 4,  # estimation, voir l'en-tête
                    "trades": np.nan, "taker_buy_volume": np.nan, "taker_buy_quote_volume": np.nan,
                }
            )  # fmt: skip
        return records

    def fetch_funding(self, market: Market, since_ms: int, until_ms: int) -> list[dict]:
        """Paiements de funding dans [since_ms, until_ms].

        On avance par fenêtres de temps. Si une fenêtre revient pleine, des paiements ont pu
        être coupés : on la redemande deux fois plus courte. Ainsi aucun paiement n'est perdu,
        que l'intervalle soit de 8 h, 4 h ou 1 h.
        """
        page = FUNDING_PAGE.get(self.exchange_id, 100)
        widest = int(page * 8 * HOUR_MS * 0.9)
        window = widest
        rates: dict[int, float] = {}
        cursor = since_ms
        until_ms = min(until_ms, self._now())
        while cursor <= until_ms:
            end = min(cursor + window, until_ms)
            batch = self.ex.fetch_funding_rate_history(
                market.ccxt_symbol, since=cursor, limit=page, params={"until": end}
            )
            if len(batch) >= page and window > HOUR_MS:
                window = max(window // 2, HOUR_MS)
                continue
            for item in batch:
                if cursor <= item["timestamp"] <= end and item.get("fundingRate") is not None:
                    rates[int(item["timestamp"])] = float(item["fundingRate"])
            cursor = end + 1
            if len(batch) < page // 4:
                window = min(window * 2, widest)
        stamps = sorted(rates)
        hours = np.round(np.diff(stamps) / HOUR_MS) if len(stamps) > 1 else np.array([])
        intervals = np.concatenate([hours[:1], hours]) if len(hours) else np.full(len(stamps), np.nan)
        return [
            {
                "symbol": market.symbol, "funding_time": np.datetime64(stamp, "ms"),
                "funding_interval_hours": float(interval), "funding_rate": rates[stamp],
            }
            for stamp, interval in zip(stamps, intervals)
        ]  # fmt: skip

    def fetch_open_interest(self, market: Market, since_ms: int, until_ms: int) -> list[dict]:
        """Open interest journalier dans [since_ms, until_ms], si l'exchange en donne l'historique."""
        if self.exchange_id not in OPEN_INTEREST_HISTORY:
            return []
        last_complete = (self._now() // DAY_MS - 1) * DAY_MS
        until_ms = min(until_ms, last_complete)
        rows: dict[int, dict] = {}
        cursor = since_ms
        while cursor <= until_ms:
            # Le relevé de minuit du jour J + 1 est l'open interest à la CLÔTURE du jour J.
            start, end = cursor + DAY_MS, min(cursor + OPEN_INTEREST_PAGE * DAY_MS, until_ms + DAY_MS)
            batch = self.ex.fetch_open_interest_history(
                market.ccxt_symbol, "1d", since=start, limit=OPEN_INTEREST_PAGE, params={"until": end}
            )
            for item in batch:
                stamp = int(item["timestamp"])
                day = (stamp - 1) // DAY_MS * DAY_MS  # jour dont ce relevé marque la fin
                if since_ms <= day <= until_ms and item.get("openInterestAmount") is not None:
                    rows[day] = item
            cursor = end
        records = []
        for day in sorted(rows):
            item = rows[day]
            value = item.get("openInterestValue")
            records.append(
                {
                    "symbol": market.symbol, "date": np.datetime64(day, "ms"),
                    "oi_close": float(item["openInterestAmount"]),
                    "oi_value_close": float(value) if value is not None else np.nan,
                    "oi_value_mean": np.nan, "n_snapshots": np.nan,
                    "last_snapshot": np.datetime64(int(item["timestamp"]), "ms"),
                    "top_ls_ratio_close": np.nan, "ls_ratio_close": np.nan, "taker_ls_ratio_close": np.nan,
                }
            )  # fmt: skip
        return records

    # -- Synchronisation --------------------------------------------------------------

    def sync(self, dataset: str, shard: tuple[int, int] | None = None) -> SyncReport:
        table = DATASET_TABLE[dataset]
        guard_source(self.cfg, dataset, self.source_id)
        report = SyncReport(dataset=dataset, source=self.source_id)
        started = time.time()
        log.warning(
            "[%s] source ccxt:%s : seuls les contrats encore cotés sont disponibles (biais du survivant)",
            dataset, self.exchange_id,
        )  # fmt: skip
        if dataset == "open_interest" and self.exchange_id not in OPEN_INTEREST_HISTORY:
            log.warning("[%s] pas d'historique d'open interest par l'API de %s", dataset, self.exchange_id)

        markets = self.markets()
        if shard is not None:
            markets = [m for m in markets if shard_of(m.symbol, shard[1]) == shard[0]]
        report.n_symbols = len(markets)
        fetch = {"klines": self.fetch_klines, "funding": self.fetch_funding, "open_interest": self.fetch_open_interest}[dataset]
        start_ms = _ms(self.cfg.data.start_date)
        # Les bougies sont repérées par leur ouverture ; le funding court jusqu'à la fin du dernier jour.
        end_ms = _ms(self.cfg.data.end_date) + (DAY_MS - 1 if dataset == "funding" else 0)

        for index, market in enumerate(markets, 1):
            try:
                previous, _ = self.staging.read(table.name, market.symbol)
                since = start_ms
                if previous is not None and len(previous):
                    # Reprise incrémentale : on repart deux jours avant le dernier point connu.
                    since = max(start_ms, _ms(previous[table.time_col].max()) - 2 * DAY_MS)
                records = fetch(market, since, end_ms)
                self._store(table, market.symbol, previous, since, records)
                report.n_files_fetched += 1
            except Exception as exc:  # noqa: BLE001 - une erreur sur un contrat ne doit pas arrêter les autres
                report.errors.append(f"{market.symbol} : {type(exc).__name__} {exc}")
            if index % 25 == 0 or index == len(markets):
                log.info("[%s] %d / %d contrats (%.0f s)", dataset, index, len(markets), time.time() - started)

        if shard is None:
            self._publish(dataset, [m.symbol for m in markets], report)
            report.seconds = round(time.time() - started, 1)
            Store(self.cfg).write_json(f"_sync_{dataset}.json", report.to_dict())
        return report

    def build(self, dataset: str) -> SyncReport:
        table = DATASET_TABLE[dataset]
        guard_source(self.cfg, dataset, self.source_id)
        symbols = self.staging.symbols(table.name)
        if self.cfg.data.symbols is not None:
            symbols = [s for s in symbols if s in set(self.cfg.data.symbols)]
        report = SyncReport(dataset=dataset, source=self.source_id, n_symbols=len(symbols))
        self._publish(dataset, symbols, report)
        Store(self.cfg).write_json(f"_sync_{dataset}.json", report.to_dict())
        return report

    def _store(
        self, table: TableSpec, symbol: str, previous: pd.DataFrame | None, since_ms: int, records: list[dict]
    ) -> None:
        """Remplace, dans le fichier du contrat, tout ce qui commence à `since_ms` par les nouvelles lignes."""
        parts = []
        if previous is not None and len(previous):
            kept = previous[previous[table.time_col] < pd.Timestamp(since_ms, unit="ms")]
            if len(kept):
                parts.append(kept)
        if records:
            new = enforce(pd.DataFrame.from_records(records), table)
            new[SRC_COL] = self.source_id
            parts.append(new)
        if parts:
            merged = pd.concat(parts, ignore_index=True)
        else:
            merged = empty_frame(table)
            merged[SRC_COL] = pd.Series(dtype=str)
        self.staging.write(table.name, symbol, merged, {"source": self.source_id})

    def _publish(self, dataset: str, symbols: list[str], report: SyncReport) -> None:
        table = DATASET_TABLE[dataset]
        store = Store(self.cfg)
        raw = collect(self.cfg, self.staging, table, symbols, report)
        raw.pop(SRC_COL)
        if dataset == "klines":
            store.write(KLINES_RAW.name, raw)
            clean, cleaning = clean_klines(raw)
        else:
            clean, cleaning = merge_folders(raw, table)
        patch = load_patch(self.cfg, table)
        if patch is not None:
            clean, report.n_rows_patched = apply_patch(clean, patch, table)
        store.write(table.name, clean)
        report.n_rows = len(clean)
        report.cleaning = cleaning.to_dict()
        log.info("[%s] table finale : %d lignes, %d contrats", dataset, len(clean), clean["symbol"].nunique())
