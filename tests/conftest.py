"""Outils communs aux tests. Aucun test n'a besoin d'Internet : le dépôt de Binance est simulé."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest
import yaml

from quantcrypto.backtest.engine import CostModel
from quantcrypto.backtest.market import Market, holding_returns
from quantcrypto.backtest.portfolio import quantile_weights, to_holding_days
from quantcrypto.config import DEFAULT_CONFIG_PATH, Config, parse_config
from quantcrypto.data.sources.binance_vision import BinanceVisionSource, RemoteFile

KLINE_HEADER = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    "taker_buy_volume,taker_buy_quote_volume,ignore"
)
MONTHLY = "data/futures/um/monthly/klines/{symbol}/1d/{symbol}-1d-{month}.zip"
DAILY = "data/futures/um/daily/klines/{symbol}/1d/{symbol}-1d-{day}.zip"
FUNDING = "data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"
METRICS = "data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{day}.zip"


def make_cfg(tmp_path: Path, **overrides) -> Config:
    """Config par défaut, avec les données dans un dossier temporaire.

    `overrides` : « section__clé=valeur », par exemple data__end_date="2021-12-31".
    """
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["paths"] = {"data_dir": str(tmp_path / "data"), "reports_dir": str(tmp_path / "reports")}
    raw["download"]["max_workers"] = 4
    for name, value in overrides.items():
        section, key = name.split("__")
        raw[section][key] = value
    return parse_config(raw, root=tmp_path)


def make_zip(text: str, inner_name: str = "data.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(inner_name, text)
    return buffer.getvalue()


def epoch_ms(day: str) -> int:
    return int(pd.Timestamp(day).value // 1_000_000)


def kline_line(day: str, close: float, volume: float = 1000.0, open_: float | None = None) -> str:
    """Une ligne de bougie au format Binance (plus haut et plus bas à 1 % du corps)."""
    open_ = close if open_ is None else open_
    high, low = max(open_, close) * 1.01, min(open_, close) * 0.99
    start = epoch_ms(day)
    return (
        f"{start},{open_},{high},{low},{close},{volume},{start + 86_400_000 - 1},"
        f"{volume * close},{int(volume)},{volume / 2},{volume * close / 2},0"
    )


def kline_zip(days: dict[str, float], header: bool = True, volume: float = 1000.0) -> bytes:
    """Archive de bougies : {jour: clôture}. Un volume de 0 fabrique des bougies fantômes."""
    lines = [kline_line(day, close, volume) for day, close in days.items()]
    return make_zip("\n".join(([KLINE_HEADER] if header else []) + lines) + "\n")


class FakeBucket:
    """Imite le dépôt data.binance.vision : liste de fichiers et téléchargement, en mémoire."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.downloads: list[str] = []
        self.corrupt: set[str] = set()  # fichiers servis avec un contenu altéré

    def put(self, key: str, content: bytes) -> None:
        self.objects[key] = content

    def list_dir(self, prefix: str) -> tuple[list[RemoteFile], list[str]]:
        files, folders = [], set()
        for key in sorted(self.objects):
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix) :]
            if "/" in rest:
                folders.add(prefix + rest.split("/")[0] + "/")
            else:
                content = self.objects[key]
                files.append(RemoteFile(key, len(content), hashlib.md5(content).hexdigest(), "2026-01-01T00:00:00.000Z"))
        return files, sorted(folders)

    def get(self, url: str, params: dict | None = None) -> bytes:
        key = unquote(url.split(".vision/", 1)[1])
        self.downloads.append(key)
        content = self.objects[key]
        return content[:-1] + b"X" if key in self.corrupt else content


@pytest.fixture
def bucket() -> FakeBucket:
    return FakeBucket()


def make_source(cfg: Config, bucket: FakeBucket) -> BinanceVisionSource:
    """Source branchée sur le faux dépôt."""
    source = BinanceVisionSource(cfg)
    source.list_dir = bucket.list_dir  # type: ignore[method-assign]
    source.http = bucket  # type: ignore[assignment]
    return source


def klines_frame(rows: list[tuple]) -> pd.DataFrame:
    """Table de bougies à partir de (symbole, jour, clôture[, volume])."""
    records = []
    for row in rows:
        symbol, day, close = row[0], row[1], float(row[2])
        volume = float(row[3]) if len(row) > 3 else 1000.0
        records.append(
            {
                "symbol": symbol, "date": pd.Timestamp(day), "open": close, "high": close * 1.01,
                "low": close * 0.99, "close": close, "volume": volume, "quote_volume": volume * close,
                "trades": 10.0, "taker_buy_volume": volume / 2, "taker_buy_quote_volume": volume * close / 2,
            }
        )  # fmt: skip
    return pd.DataFrame(records)


def synthetic_market(n_days: int = 300, seed: int = 0, start: str = "2023-01-01") -> dict:
    """Faux marché reproductible, avec tous les cas tordus rencontrés dans les vraies données.

    Renvoie {"klines", "funding", "open_interest", "reference"}. Contrats particuliers :
      BTCUSDT, ETHUSDT   les deux géants, exclus de l'univers (BTC sert au régime de marché)
      USDCUSDT           stablecoin (prix quasi fixe), exclu par la liste
      PEGUSDT            prix quasi fixe mais NON listé : seul le plancher de volatilité l'arrête
      THINUSDT           volume trop faible
      LATEUSDT           coté tard (jour 150)
      DEADUSDT           radié (dernier jour : 199)
      BACKUSDT           radié au jour 99, recoté au jour 140 à un prix 1000 fois plus élevé
      STOCKUSDT          action (TradFi) depuis le début, d'après la liste officielle
      REUSEUSDT          crypto jusqu'au jour 120, puis nom réutilisé pour une action au jour 180
      A00USDT..A23USDT   altcoins ordinaires
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n_days, freq="D")
    spans: dict[str, list[tuple[int, int, float]]] = {}  # symbole -> [(premier jour, dernier jour, prix de départ)]
    for name in ("BTCUSDT", "ETHUSDT", "USDCUSDT", "PEGUSDT", "THINUSDT", "STOCKUSDT"):
        spans[name] = [(0, n_days - 1, 100.0)]
    spans["LATEUSDT"] = [(150, n_days - 1, 5.0)]
    spans["DEADUSDT"] = [(0, 199, 8.0)]
    spans["BACKUSDT"] = [(0, 99, 0.05), (140, n_days - 1, 50.0)]
    spans["REUSEUSDT"] = [(0, 120, 2.0), (180, n_days - 1, 300.0)]
    for i in range(24):
        spans[f"A{i:02d}USDT"] = [(0, n_days - 1, float(rng.uniform(0.1, 50)))]

    kline_rows, funding_rows, oi_rows = [], [], []
    for symbol, pieces in spans.items():
        daily_vol = 0.0002 if symbol in ("USDCUSDT", "PEGUSDT") else float(rng.uniform(0.02, 0.08))
        volume_level = 1e5 if symbol == "THINUSDT" else float(np.exp(rng.uniform(np.log(2e7), np.log(2e9))))
        funding_hours = 4 if symbol == "A03USDT" else 8
        for first, last, start_price in pieces:
            n = last - first + 1
            closes = start_price * np.exp(np.cumsum(rng.normal(0, daily_vol, n)))
            opens = np.concatenate([[start_price], closes[:-1]])
            volumes = volume_level * np.exp(rng.normal(0, 0.5, n))
            interest = 1e6 * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
            for offset in range(n):
                day = days[first + offset]
                high, low = max(opens[offset], closes[offset]) * 1.01, min(opens[offset], closes[offset]) * 0.99
                kline_rows.append(
                    (symbol, day, opens[offset], high, low, closes[offset], volumes[offset] / closes[offset],
                     volumes[offset], 100.0, volumes[offset] / closes[offset] / 2, volumes[offset] / 2)
                )  # fmt: skip
                for hour in range(0, 24, funding_hours):
                    stamp = day + pd.Timedelta(hours=hour, milliseconds=int(rng.integers(0, 15)))
                    funding_rows.append((symbol, stamp, float(funding_hours), float(rng.normal(1e-4, 3e-4))))
                if first + offset >= 60:  # l'open interest ne commence qu'au jour 60, comme dans la vraie vie
                    oi_rows.append((symbol, day, interest[offset], interest[offset] * closes[offset]))

    klines = pd.DataFrame(
        kline_rows,
        columns=["symbol", "date", "open", "high", "low", "close", "volume", "quote_volume", "trades",
                 "taker_buy_volume", "taker_buy_quote_volume"],
    )  # fmt: skip
    funding = pd.DataFrame(funding_rows, columns=["symbol", "funding_time", "funding_interval_hours", "funding_rate"])
    open_interest = pd.DataFrame(oi_rows, columns=["symbol", "date", "oi_close", "oi_value_close"])
    open_interest["oi_value_mean"] = open_interest["oi_value_close"]
    open_interest["n_snapshots"] = 288.0
    open_interest["last_snapshot"] = open_interest["date"] + pd.Timedelta(hours=23, minutes=55)
    for column in ("top_ls_ratio_close", "ls_ratio_close", "taker_ls_ratio_close"):
        open_interest[column] = 1.0

    def official(symbol: str, contract_type: str, underlying: str, onboard_day: int) -> dict:
        return {
            "symbol": symbol, "contract_type": contract_type, "underlying_type": underlying,
            "underlying_subtype": "", "status": "TRADING", "quote_asset": "USDT",
            "onboard_date": days[onboard_day] + pd.Timedelta(hours=7), "delivery_date": pd.Timestamp("2100-12-25"),
        }  # fmt: skip

    reference = pd.DataFrame(
        [official(symbol, "PERPETUAL", "COIN", pieces[-1][0]) for symbol, pieces in spans.items()
         if symbol not in ("STOCKUSDT", "REUSEUSDT", "DEADUSDT")]
        + [official("STOCKUSDT", "TRADIFI_PERPETUAL", "EQUITY", 0), official("REUSEUSDT", "TRADIFI_PERPETUAL", "EQUITY", 180)]
    )  # fmt: skip
    return {"klines": klines, "funding": funding, "open_interest": open_interest, "reference": reference}


def synthetic_open_by_hour(klines: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Prix d'ouverture des 24 heures de chaque journée du faux marché (table `open_by_hour`).

    La première heure ouvre au prix d'ouverture du jour ; les suivantes glissent vers la clôture.
    """
    rng = np.random.default_rng(seed)
    steps = np.linspace(0.0, 1.0, 25)[:24]
    opens, closes = klines["open"].to_numpy()[:, None], klines["close"].to_numpy()[:, None]
    path = opens + (closes - opens) * steps[None, :]
    path = path * (1 + rng.normal(0, 0.001, path.shape))
    path[:, 0] = klines["open"].to_numpy()
    table = pd.DataFrame(path, columns=[f"h{hour:02d}" for hour in range(24)])
    table.insert(0, "date", klines["date"].to_numpy())
    table.insert(0, "symbol", klines["symbol"].to_numpy())
    return table


# --------------------------------------------------------------------------------------
# Petits marchés pour les tests des moteurs de backtest
# --------------------------------------------------------------------------------------

FREE = CostModel.free()
COSTS = CostModel(fee_rate=5e-4, half_spread=2e-4, impact_coefficient=1.0, capital_usd=1e5, delisting_penalty=0.05, fallback_adv_usd=5e6)
PRICES = {"A": [100, 110, 121, 121], "B": [50, 50, 45, 54], "C": [10, 9, 9, 9.9]}


def make_market(
    prices: dict[str, list[float]],
    close: dict[str, list[float]] | None = None,
    funding: dict[str, list[float]] | None = None,
    adv: float = 1e9,
    volatility: float = 0.8,
) -> Market:
    """Petit marché : une ligne par jour. `prices` = prix d'exécution ; NaN = le contrat ne cote pas."""
    dates = pd.date_range("2024-01-01", periods=len(next(iter(prices.values()))), freq="D")
    price = pd.DataFrame(prices, index=dates, dtype=float)
    closes = price if close is None else pd.DataFrame(close, index=dates, dtype=float)
    returns, delisted = holding_returns(price, closes)
    paid = pd.DataFrame(0.0, index=dates, columns=price.columns) if funding is None else pd.DataFrame(funding, index=dates)
    constant = lambda value: pd.DataFrame(value, index=dates, columns=price.columns)  # noqa: E731
    return Market(price, returns, delisted, paid, constant(adv), constant(volatility), delay_hours=1)


def always(market: Market, weights: dict[str, float]) -> pd.DataFrame:
    """Les mêmes poids visés chaque jour de détention."""
    return pd.DataFrame(weights, index=market.dates, columns=market.symbols).astype(float).fillna(0.0)


def random_market(n_days: int = 500, n_assets: int = 60, seed: int = 0, daily_vol: float = 0.03) -> Market:
    """Marché sans aucune structure : des rendements indépendants, de moyenne nulle."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, daily_vol, (n_days, n_assets))
    prices = 100 * np.exp(np.cumsum(returns - daily_vol**2 / 2, axis=0))
    return make_market({f"A{i:02d}": prices[:, i].tolist() for i in range(n_assets)}, adv=5e7)


def decile_portfolio(market: Market, score: pd.DataFrame, max_weight: float | None = None) -> pd.DataFrame:
    weights = quantile_weights(score, market.volatility, 0.10, long_short=True, max_weight=max_weight)
    return to_holding_days(weights, market.dates, market.symbols)


def scale_prices(frame: pd.DataFrame, mask: pd.Series, factor: float) -> None:
    """Multiplie les prix des lignes choisies, en gardant le volume en USDT cohérent avec eux."""
    columns = ["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"]
    frame.loc[mask, columns] = frame.loc[mask, columns] * factor


def daily_run(symbol: str, start: str, n_days: int, close: float = 10.0, volume: float = 1000.0) -> list[tuple]:
    """`n_days` jours consécutifs pour un symbole."""
    return [(symbol, day, close, volume) for day in pd.date_range(start, periods=n_days, freq="D")]
