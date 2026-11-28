"""Source « data.binance.vision » : les archives publiques de Binance.

Pourquoi cette source plutôt que l'API ?
  * Les archives gardent l'historique des contrats RADIÉS. C'est ce qui évite le biais du
    survivant : la liste de contrats que renvoie l'API ne contient que ceux d'aujourd'hui.
  * Les fichiers sont statiques et le dépôt publie leur empreinte MD5 : on peut vérifier
    chaque fichier, et ne re-télécharger que ce qui est nouveau ou a été corrigé.

Organisation du dépôt pour les contrats « USD-M » (marge en stablecoin) :
    data/futures/um/monthly/klines/<SYMBOLE>/1d/<SYMBOLE>-1d-AAAA-MM.zip          bougies, par mois
    data/futures/um/daily/klines/<SYMBOLE>/1d/<SYMBOLE>-1d-AAAA-MM-JJ.zip         bougies, par jour
    data/futures/um/monthly/fundingRate/<SYMBOLE>/<SYMBOLE>-fundingRate-AAAA-MM.zip
    data/futures/um/daily/metrics/<SYMBOLE>/<SYMBOLE>-metrics-AAAA-MM-JJ.zip      open interest

Trois pièges constatés dans ces archives, et ce qu'on en fait :
  1. Les fichiers MENSUELS de bougies ont des jours manquants (par exemple la fin de vie d'un
     contrat radié), alors que les fichiers JOURNALIERS les ont. On prend donc les mensuels,
     qui sont peu nombreux, puis on comble chaque jour absent avec son fichier journalier.
  2. Quand Binance réutilise un nom de contrat, une partie de l'ancien historique se retrouve
     dans un dossier suffixé « SETTLED » (BNXUSDTSETTLED, ICPUSDT_SETTLED...). Ne garder que
     les dossiers qui finissent par USDT ferait disparaître des contrats morts : on les inclut,
     et le nettoyage (clean.py) les regroupe sous le nom d'origine.
  3. Après une radiation, des bougies à volume nul continuent d'être publiées. Elles sont
     écartées au nettoyage.
"""

from __future__ import annotations

import calendar
import csv
import hashlib
import io
import logging
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Callable
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from quantcrypto.config import Config
from quantcrypto.data.clean import apply_patch, clean_klines, load_patch, merge_folders
from quantcrypto.data.hourly import clean_hourly, open_by_hour, summarize_by_day
from quantcrypto.data.schema import (
    DATASET_TABLE,
    HOURLY_BY_DAY,
    KLINES,
    KLINES_1H,
    KLINES_RAW,
    OPEN_BY_HOUR,
    TableSpec,
    empty_frame,
    enforce,
)
from quantcrypto.data.sources.base import SyncReport, collect, guard_source, shard_of
from quantcrypto.data.store import SRC_COL, Staging, Store

log = logging.getLogger(__name__)

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DOWNLOAD_URL = "https://data.binance.vision"
ROOT_PREFIX = "data/futures/um/"
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
BATCH_SIZE = 2000  # nombre de fichiers intégrés entre deux sauvegardes

_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_SETTLED_RE = re.compile(r"(_?SETTLED)+$")
_PERIOD_RE = re.compile(r"-(\d{4})-(\d{2})(?:-(\d{2}))?\.zip$")
_MD5_RE = re.compile(r"^[0-9a-f]{32}$")


# --------------------------------------------------------------------------------------
# Noms de contrats et de fichiers
# --------------------------------------------------------------------------------------


def ticker_of(symbol: str) -> str:
    """Nom que portait le contrat quand il se négociait (BNXUSDTSETTLED -> BNXUSDT)."""
    return _SETTLED_RE.sub("", symbol)


def is_perpetual(symbol: str, quote_asset: str) -> bool:
    """Vrai pour un perpétuel coté dans `quote_asset`, radié ou non.

    On écarte les contrats à échéance (BTCUSDT_210326) et les autres devises de cotation
    (BTCUSDC, BTCBUSD, ETHBTC...).
    """
    ticker = ticker_of(symbol)
    return ticker.endswith(quote_asset) and len(ticker) > len(quote_asset) and "_" not in ticker


def file_period(key: str) -> tuple[date, date]:
    """Premier et dernier jour couverts par un fichier, d'après son nom."""
    match = _PERIOD_RE.search(key)
    if match is None:
        raise ValueError(f"nom de fichier inattendu : {key}")
    year, month = int(match[1]), int(match[2])
    if match[3] is not None:
        day = date(year, month, int(match[3]))
        return day, day
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


@dataclass(frozen=True, slots=True)
class RemoteFile:
    key: str  # chemin dans le dépôt
    size: int
    etag: str  # empreinte publiée par le dépôt (MD5 du fichier)
    last_modified: str


# --------------------------------------------------------------------------------------
# Lecture des fichiers
# --------------------------------------------------------------------------------------


def _csv_table(content: bytes) -> tuple[list[str] | None, list[list[str]]]:
    """Ouvre le .zip et renvoie (en-tête ou None, lignes). Certains fichiers n'ont pas d'en-tête."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(f"archive inattendue : {len(names)} fichiers")
        text = archive.read(names[0]).decode("utf-8")
    rows = [row for row in csv.reader(io.StringIO(text)) if row]
    if rows and rows[0][0][:1].isalpha():
        return [name.strip() for name in rows[0]], rows[1:]
    return None, rows


def _columns(header: list[str] | None, default: list[str], needed: list[str]) -> dict[str, int]:
    """Position des colonnes utiles. Sans en-tête, on suppose l'ordre documenté par Binance."""
    names = header if header is not None else default
    missing = [name for name in needed if name not in names]
    if missing:
        raise ValueError(f"colonne(s) absente(s) du fichier : {missing} (trouvé : {names})")
    return {name: names.index(name) for name in needed}


def _epoch_ms(value: str) -> int:
    """Horodatage en millisecondes. Tolère les microsecondes, que Binance utilise parfois."""
    number = int(value)
    return number // 1000 if number >= 10**14 else number


def _float(value: str) -> float:
    return float(value) if value not in ("", None) else float("nan")


_KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]  # fmt: skip


def parse_klines(content: bytes, symbol: str) -> list[dict]:
    """Bougies journalières d'un fichier (mensuel ou journalier)."""
    header, rows = _csv_table(content)
    col = _columns(header, _KLINE_COLS, _KLINE_COLS[:6] + _KLINE_COLS[7:11])
    records = []
    for row in rows:
        open_ms = _epoch_ms(row[col["open_time"]])
        if open_ms % DAY_MS:
            raise ValueError(f"{symbol} : bougie qui ne commence pas à minuit UTC ({open_ms})")
        records.append(
            {
                "symbol": symbol,
                "date": np.datetime64(open_ms, "ms"),
                "open": float(row[col["open"]]),
                "high": float(row[col["high"]]),
                "low": float(row[col["low"]]),
                "close": float(row[col["close"]]),
                "volume": float(row[col["volume"]]),
                "quote_volume": float(row[col["quote_volume"]]),
                "trades": float(row[col["count"]]),
                "taker_buy_volume": float(row[col["taker_buy_volume"]]),
                "taker_buy_quote_volume": float(row[col["taker_buy_quote_volume"]]),
            }
        )
    return records


_FUNDING_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def parse_funding(content: bytes, symbol: str) -> list[dict]:
    """Paiements de funding d'un fichier mensuel (un toutes les 8 h en général)."""
    header, rows = _csv_table(content)
    col = _columns(header, _FUNDING_COLS, _FUNDING_COLS)
    return [
        {
            "symbol": symbol,
            "funding_time": np.datetime64(_epoch_ms(row[col["calc_time"]]), "ms"),
            "funding_interval_hours": _float(row[col["funding_interval_hours"]]),
            "funding_rate": float(row[col["last_funding_rate"]]),
        }
        for row in rows
    ]


_METRICS_COLS = [
    "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
]  # fmt: skip


def _metrics_time(value: str) -> str:
    """Instant d'un relevé au format « AAAA-MM-JJ HH:MM:SS » (texte ou horodatage)."""
    if value.isdigit():
        return str(np.datetime64(_epoch_ms(value), "s")).replace("T", " ")
    return value.strip()[:19].replace("T", " ")


def parse_metrics(content: bytes, symbol: str, day: date) -> list[dict]:
    """Résume en UNE ligne les relevés d'open interest d'une journée (un toutes les 5 minutes).

    On garde le dernier relevé du jour (23:55 en temps normal) : c'est une valeur réellement
    connue avant la clôture, donc utilisable sans regarder le futur.
    """
    header, rows = _csv_table(content)
    col = _columns(header, _METRICS_COLS, [c for c in _METRICS_COLS if c != "symbol"])
    day_text = day.isoformat()
    snapshots = []
    for row in rows:
        stamp = _metrics_time(row[col["create_time"]])
        value = _float(row[col["sum_open_interest_value"]])
        if stamp[:10] == day_text and value == value:  # value == value écarte les NaN
            snapshots.append((stamp, value, row))
    if not snapshots:
        return []
    snapshots.sort(key=lambda item: item[0])
    last_stamp, last_value, last = snapshots[-1]
    return [
        {
            "symbol": symbol,
            "date": np.datetime64(day_text, "ms"),
            "oi_close": _float(last[col["sum_open_interest"]]),
            "oi_value_close": last_value,
            "oi_value_mean": float(np.mean([value for _, value, _ in snapshots])),
            "n_snapshots": float(len(snapshots)),
            "last_snapshot": np.datetime64(last_stamp.replace(" ", "T"), "ms"),
            "top_ls_ratio_close": _float(last[col["sum_toptrader_long_short_ratio"]]),
            "ls_ratio_close": _float(last[col["count_long_short_ratio"]]),
            "taker_ls_ratio_close": _float(last[col["sum_taker_long_short_vol_ratio"]]),
        }
    ]


def parse_hourly_klines(content: bytes, symbol: str) -> pd.DataFrame:
    """Bougies horaires d'un fichier (mensuel ou journalier), directement en tableau.

    Un fichier mensuel contient environ 740 lignes et il y en a des dizaines de milliers : on
    laisse pandas lire le CSV, ce qui est bien plus rapide que ligne par ligne.
    """
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(f"archive inattendue : {len(names)} fichiers")
        raw = archive.read(names[0])
    has_header = raw[:1].isalpha()
    frame = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None, names=None if has_header else _KLINE_COLS)
    needed = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count"]
    missing = [name for name in needed if name not in frame.columns]
    if missing:
        raise ValueError(f"colonne(s) absente(s) du fichier : {missing} (trouvé : {list(frame.columns)})")
    stamp = frame["open_time"].astype("int64")
    stamp = stamp.where(stamp < 10**14, stamp // 1000)  # microsecondes tolérées
    if (stamp % HOUR_MS != 0).any():
        raise ValueError(f"{symbol} : bougie horaire qui ne commence pas à une heure ronde")
    return pd.DataFrame(
        {
            "symbol": symbol,
            "time": pd.to_datetime(stamp, unit="ms"),
            "open": frame["open"].astype("float64"),
            "high": frame["high"].astype("float64"),
            "low": frame["low"].astype("float64"),
            "close": frame["close"].astype("float64"),
            "volume": frame["volume"].astype("float64"),
            "quote_volume": frame["quote_volume"].astype("float64"),
            "trades": frame["count"].astype("float64"),
        }
    )


@dataclass(frozen=True)
class _Dataset:
    prefix: str  # dossier distant principal ({symbol} est remplacé)
    parse: Callable[[bytes, str, date], list[dict] | pd.DataFrame]
    fill_prefix: str | None = None  # dossier de fichiers journaliers qui comblent les jours absents
    rows_per_day: int = 1  # lignes attendues par jour : sert à savoir si un jour est entièrement couvert


DATASETS: dict[str, _Dataset] = {
    "klines": _Dataset(
        prefix=ROOT_PREFIX + "monthly/klines/{symbol}/1d/",
        parse=lambda content, symbol, day: parse_klines(content, symbol),
        fill_prefix=ROOT_PREFIX + "daily/klines/{symbol}/1d/",
    ),
    "klines_1h": _Dataset(
        prefix=ROOT_PREFIX + "monthly/klines/{symbol}/1h/",
        parse=lambda content, symbol, day: parse_hourly_klines(content, symbol),
        fill_prefix=ROOT_PREFIX + "daily/klines/{symbol}/1h/",
        rows_per_day=24,
    ),
    "funding": _Dataset(
        prefix=ROOT_PREFIX + "monthly/fundingRate/{symbol}/",
        parse=lambda content, symbol, day: parse_funding(content, symbol),
    ),
    "open_interest": _Dataset(prefix=ROOT_PREFIX + "daily/metrics/{symbol}/", parse=parse_metrics),
}


# --------------------------------------------------------------------------------------
# Réseau
# --------------------------------------------------------------------------------------


class Http:
    """Requêtes GET : une session par thread, et de nouvelles tentatives si l'échec est passager."""

    RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(self, timeout_s: int, max_retries: int) -> None:
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def get(self, url: str, params: dict | None = None) -> bytes:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            if attempt:
                time.sleep(min(0.5 * 2**attempt, 20.0))
            try:
                response = self._session().get(url, params=params, timeout=self.timeout_s)
            except requests.RequestException as exc:
                last_error = exc
                continue
            if response.status_code == 200:
                return response.content
            if response.status_code in self.RETRY_STATUS:
                last_error = OSError(f"HTTP {response.status_code}")
                continue
            raise OSError(f"HTTP {response.status_code} pour {url}")
        raise OSError(f"échec après {self.max_retries} tentatives : {url} ({last_error})")


def _is_intact(content: bytes, remote: RemoteFile) -> bool:
    """Le contenu a-t-il la taille et l'empreinte MD5 annoncées par le dépôt ?"""
    if len(content) != remote.size:
        return False
    if _MD5_RE.match(remote.etag):
        return hashlib.md5(content).hexdigest() == remote.etag
    return True  # empreinte d'un autre type (envoi en plusieurs parties) : seule la taille est vérifiable


# --------------------------------------------------------------------------------------
# La source
# --------------------------------------------------------------------------------------

_Plan = tuple[int, list[RemoteFile]]  # (fichiers utiles dans le dépôt, fichiers à intégrer)


class BinanceVisionSource:
    name = "binance_vision"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.http = Http(cfg.download.timeout_s, cfg.download.max_retries)
        self.raw_dir = cfg.raw_dir / self.name
        self.staging = Staging(cfg.staging_dir / self.name)
        self.ignored: list[str] = []  # fichiers du dépôt au nom inattendu, laissés de côté

    # -- Exploration du dépôt ---------------------------------------------------------

    def list_dir(self, prefix: str) -> tuple[list[RemoteFile], list[str]]:
        """Contenu direct d'un dossier du dépôt : (fichiers, sous-dossiers)."""
        files: list[RemoteFile] = []
        folders: list[str] = []
        params = {"delimiter": "/", "prefix": prefix}
        while True:
            root = ElementTree.fromstring(self.http.get(LIST_URL, params=params))
            for node in root.findall(f"{_S3}Contents"):
                files.append(
                    RemoteFile(
                        key=node.findtext(f"{_S3}Key"),
                        size=int(node.findtext(f"{_S3}Size")),
                        etag=node.findtext(f"{_S3}ETag").strip('"'),
                        last_modified=node.findtext(f"{_S3}LastModified"),
                    )
                )
            for node in root.findall(f"{_S3}CommonPrefixes"):
                folders.append(node.findtext(f"{_S3}Prefix"))
            if root.findtext(f"{_S3}IsTruncated") != "true":
                return files, folders
            # Le dépôt répond par pages de 1000 entrées : on reprend après la dernière reçue.
            marker = root.findtext(f"{_S3}NextMarker")
            if not marker:
                marker = files[-1].key if files else folders[-1]
            params["marker"] = marker

    def list_all_folders(self) -> list[str]:
        """Tous les dossiers de contrats du dépôt, quels que soient leur type et leur devise."""
        names: set[str] = set()
        # Un contrat très récent n'a pas encore de fichier mensuel : on regarde les deux dossiers.
        for period in ("monthly", "daily"):
            _, folders = self.list_dir(f"{ROOT_PREFIX}{period}/klines/")
            names.update(folder.rstrip("/").rsplit("/", 1)[-1] for folder in folders)
        return sorted(names)

    def list_symbols(self) -> list[str]:
        """Dossiers de perpétuels cotés dans la devise de la config, contrats radiés compris."""
        symbols = [s for s in self.list_all_folders() if is_perpetual(s, self.cfg.data.quote)]
        return self._selected(symbols, strict=True)

    def _selected(self, symbols: list[str], strict: bool) -> list[str]:
        """Restreint aux symboles demandés dans la config, s'il y en a."""
        if self.cfg.data.symbols is None:
            return symbols
        wanted = set(self.cfg.data.symbols)
        unknown = sorted(wanted - set(symbols))
        if unknown and strict:
            raise ValueError(f"symbole(s) absent(s) du dépôt : {unknown}")
        return [s for s in symbols if s in wanted]

    # -- Synchronisation --------------------------------------------------------------

    def sync(self, dataset: str, shard: tuple[int, int] | None = None) -> SyncReport:
        """Télécharge ce qui manque, puis reconstruit la table finale.

        `shard=(i, n)` ne traite que le lot i parmi n et ne reconstruit pas la table : cela
        permet de lancer plusieurs téléchargements en parallèle pour la toute première charge.
        """
        spec = DATASETS[dataset]
        table = DATASET_TABLE[dataset]
        guard_source(self.cfg, dataset, self.name)
        report = SyncReport(dataset=dataset, source=self.name)
        started = time.time()

        symbols = self.list_symbols()
        if shard is not None:
            symbols = [s for s in symbols if shard_of(s, shard[1]) == shard[0]]
        report.n_symbols = len(symbols)
        log.info("[%s] %d dossiers de perpétuels %s", dataset, len(symbols), self.cfg.data.quote)

        with ThreadPoolExecutor(max_workers=self.cfg.download.max_workers) as pool:
            planner = lambda symbol: self._plan(spec, table, symbol)  # noqa: E731
            self._run_pass(pool, dataset, "principal", planner, symbols, report, started)
            if spec.fill_prefix is not None:
                planner = lambda symbol: self._plan_fill(spec, table, symbol)  # noqa: E731
                self._run_pass(pool, dataset, "comblement", planner, symbols, report, started)

        report.ignored_files = sorted(set(self.ignored))
        self.ignored.clear()
        if shard is None:
            self._publish(dataset, symbols, report)
        report.seconds = round(time.time() - started, 1)
        if shard is None:
            Store(self.cfg).write_json(f"_sync_{dataset}.json", report.to_dict())
        log.info(
            "[%s] terminé : %d fichiers intégrés, %d erreur(s), %.0f s",
            dataset, report.n_files_fetched, len(report.errors), report.seconds,
        )  # fmt: skip
        return report

    def build(self, dataset: str) -> SyncReport:
        """Reconstruit la table finale à partir des fichiers déjà téléchargés (sans réseau)."""
        table = DATASET_TABLE[dataset]
        guard_source(self.cfg, dataset, self.name)
        staged = [s for s in self.staging.symbols(table.name) if is_perpetual(s, self.cfg.data.quote)]
        symbols = self._selected(staged, strict=False)
        report = SyncReport(dataset=dataset, source=self.name, n_symbols=len(symbols))
        previous = Store(self.cfg).read_json(f"_sync_{dataset}.json") or {}
        for name in ("n_files_remote", "n_files_fetched", "n_bytes_downloaded", "errors", "ignored_files"):
            setattr(report, name, previous.get(name, getattr(report, name)))
        self._publish(dataset, symbols, report)
        Store(self.cfg).write_json(f"_sync_{dataset}.json", report.to_dict())
        return report

    def _publish_hourly(self, symbols: list[str], report: SyncReport) -> None:
        """Bougies horaires : un contrat à la fois, pour ne jamais charger les 15 millions de lignes d'un coup."""
        store = Store(self.cfg)
        if not store.exists(KLINES.name):
            raise RuntimeError("les bougies journalières doivent être construites avant les bougies horaires")
        # Seule la liste des jours cotés est lue : c'est une information de structure, pas de prix.
        daily = store.read(KLINES.name, include_holdout=True)
        traded = {symbol: pd.DatetimeIndex(days) for symbol, days in daily.groupby("symbol")["date"]}
        start = pd.Timestamp(self.cfg.data.start_date)
        end = pd.Timestamp(self.cfg.data.end_date) + pd.Timedelta(days=1)
        fill_root = DATASETS["klines_1h"].fill_prefix.split("{symbol}")[0]

        folders_of: dict[str, list[str]] = {}
        for folder in symbols:
            folders_of.setdefault(ticker_of(folder), []).append(folder)

        schema = pa.schema(
            [("symbol", pa.string()), ("time", pa.timestamp("ns"))]
            + [(name, pa.float64()) for name in list(KLINES_1H.dtypes)[2:]]
        )
        path = store.path(KLINES_1H.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        totals = {"n_raw_rows": 0, "n_ghost_rows": 0, "n_folder_duplicates": 0, "n_clean_rows": 0}
        summaries, opens = [], []
        with pq.ParquetWriter(tmp, schema) as writer:
            for ticker in sorted(folders_of):
                parts = []
                for folder in folders_of[ticker]:
                    frame, _ = self.staging.read(KLINES_1H.name, folder)
                    if frame is None or frame.empty:
                        continue
                    frame = frame[(frame["time"] >= start) & (frame["time"] < end)]
                    # Même heure livrée par un fichier mensuel et un journalier : le mensuel fait foi.
                    frame = frame.sort_values(["time", SRC_COL], kind="stable")
                    repeated = frame.duplicated("time", keep="last")
                    report.n_duplicates_dropped += int(repeated.sum())
                    frame = frame[~repeated]
                    report.n_rows_filled += int(frame[SRC_COL].str.startswith(fill_root).sum())
                    parts.append(frame.drop(columns=[SRC_COL]))
                if not parts:
                    continue
                raw = pd.concat(parts, ignore_index=True)
                clean, counts = clean_hourly(raw, ticker, traded.get(ticker, pd.DatetimeIndex([])))
                totals["n_raw_rows"] += counts["raw"]
                totals["n_ghost_rows"] += counts["ghost"]
                totals["n_folder_duplicates"] += counts["duplicates"]
                totals["n_clean_rows"] += len(clean)
                if len(clean):
                    writer.write_table(pa.Table.from_pandas(clean, schema=schema, preserve_index=False))
                    summaries.append(summarize_by_day(clean))
                    opens.append(open_by_hour(clean))
        tmp.replace(path)
        store.write(HOURLY_BY_DAY.name, pd.concat(summaries, ignore_index=True))
        store.write(OPEN_BY_HOUR.name, pd.concat(opens, ignore_index=True))
        report.n_rows = totals["n_clean_rows"]
        report.cleaning = {"table": KLINES_1H.name, **totals}
        log.info("[klines_1h] table finale : %d lignes, %d contrats", totals["n_clean_rows"], len(summaries))

    def _publish(self, dataset: str, symbols: list[str], report: SyncReport) -> None:
        """Assemble, nettoie et écrit la table finale d'un jeu de données."""
        if dataset == "klines_1h":
            self._publish_hourly(symbols, report)
            return
        table = DATASET_TABLE[dataset]
        store = Store(self.cfg)
        raw = collect(self.cfg, self.staging, table, symbols, report)
        source_files = raw.pop(SRC_COL)
        fill_prefix = DATASETS[dataset].fill_prefix
        if fill_prefix is not None:
            fill_root = fill_prefix.split("{symbol}")[0]
            report.n_rows_filled = int(source_files.str.startswith(fill_root).sum())
        if dataset == "klines":
            store.write(KLINES_RAW.name, raw)
            clean, cleaning = clean_klines(raw, ticker_of)
        else:
            clean, cleaning = merge_folders(raw, table, ticker_of)
        patch = load_patch(self.cfg, table)
        if patch is not None:
            clean, report.n_rows_patched = apply_patch(clean, patch, table)
        store.write(table.name, clean)
        report.n_rows = len(clean)
        report.cleaning = cleaning.to_dict()
        log.info("[%s] table finale : %d lignes, %d contrats", dataset, len(clean), clean["symbol"].nunique())

    def _run_pass(
        self,
        pool: ThreadPoolExecutor,
        dataset: str,
        label: str,
        planner: Callable[[str], _Plan | Exception],
        symbols: list[str],
        report: SyncReport,
        started: float,
    ) -> None:
        """Une passe : établir la liste des fichiers à intégrer, puis les traiter par lots."""
        spec = DATASETS[dataset]
        table = DATASET_TABLE[dataset]
        keep_raw = self.cfg.download.keep_raw[dataset]

        todo: list[tuple[str, RemoteFile]] = []
        for symbol, plan in zip(symbols, pool.map(planner, symbols)):
            if isinstance(plan, Exception):
                report.errors.append(f"{symbol} (liste des fichiers, {label}) : {plan}")
                continue
            n_remote, missing = plan
            report.n_files_remote += n_remote
            todo.extend((symbol, remote) for remote in missing)
        log.info("[%s/%s] %d fichiers à intégrer", dataset, label, len(todo))

        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start : start + BATCH_SIZE]
            results = list(pool.map(lambda task: self._load(spec, keep_raw, *task), batch))
            self._merge(table, batch, results, report)
            log.info(
                "[%s/%s] %d / %d fichiers (%.0f s, %.1f Mo téléchargés)",
                dataset, label, min(start + BATCH_SIZE, len(todo)), len(todo),
                time.time() - started, report.n_bytes_downloaded / 1e6,
            )  # fmt: skip

    def _wanted(self, prefix: str, symbol: str) -> list[RemoteFile]:
        """Fichiers .zip d'un dossier distant qui recoupent la période de la config."""
        files, _ = self.list_dir(prefix.format(symbol=symbol))
        start, end = self.cfg.data.start_date, self.cfg.data.end_date
        wanted = []
        for remote in files:
            if not remote.key.endswith(".zip"):
                continue  # fichiers .CHECKSUM : inutiles, l'empreinte est déjà dans la liste
            try:
                first, last = file_period(remote.key)
            except ValueError:
                # Le dépôt contient quelques fichiers égarés (« TRBUSDT-metrics-1993.zip ») :
                # on les laisse de côté et on le note, sans bloquer le reste du contrat.
                self.ignored.append(remote.key)
                continue
            if last >= start and first <= end:
                wanted.append(remote)
        return wanted

    def _plan(self, spec: _Dataset, table: TableSpec, symbol: str) -> _Plan | Exception:
        """Fichiers du dossier principal qui manquent chez nous ou ont changé dans le dépôt."""
        try:
            wanted = self._wanted(spec.prefix, symbol)
            manifest = self.staging.manifest(table.name, symbol)
            return len(wanted), [r for r in wanted if manifest.get(r.key) != r.etag]
        except Exception as exc:  # noqa: BLE001 - une erreur sur un contrat ne doit pas arrêter les autres
            return exc

    def _plan_fill(self, spec: _Dataset, table: TableSpec, symbol: str) -> _Plan | Exception:
        """Fichiers journaliers des jours que les fichiers mensuels ne couvrent pas."""
        try:
            previous, manifest = self.staging.read(table.name, symbol)
            covered: set[date] = set()
            if previous is not None and len(previous):
                monthly = previous[previous[SRC_COL].str.startswith(spec.prefix.format(symbol=symbol))]
                # Un jour est couvert si le fichier mensuel en donne toutes les lignes attendues
                # (une seule pour les bougies journalières, vingt-quatre pour les horaires).
                per_day = monthly.groupby(monthly[table.time_col].dt.date).size()
                covered = set(per_day[per_day >= spec.rows_per_day].index)
            wanted = [
                remote
                for remote in self._wanted(spec.fill_prefix, symbol)
                if file_period(remote.key)[0] not in covered
            ]
            return len(wanted), [r for r in wanted if manifest.get(r.key) != r.etag]
        except Exception as exc:  # noqa: BLE001
            return exc

    def _fetch(self, remote: RemoteFile, keep_raw: bool) -> tuple[bytes, int]:
        """Contenu d'un fichier (depuis le cache local si possible) et nombre d'octets téléchargés."""
        local = self.raw_dir / remote.key
        if keep_raw and local.exists():
            content = local.read_bytes()
            if _is_intact(content, remote):
                return content, 0
        content = self.http.get(f"{DOWNLOAD_URL}/{quote(remote.key)}")
        if not _is_intact(content, remote):
            # Le site passe par un cache qui peut avoir un temps de retard sur le dépôt :
            # en cas de désaccord, on redemande le fichier directement au dépôt.
            content = self.http.get(f"{LIST_URL}/{quote(remote.key)}")
            if not _is_intact(content, remote):
                raise OSError("contenu différent de l'empreinte publiée")
        if keep_raw:
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_name(local.name + ".tmp")
            tmp.write_bytes(content)
            tmp.replace(local)
        return content, len(content)

    def _load(
        self, spec: _Dataset, keep_raw: bool, symbol: str, remote: RemoteFile
    ) -> tuple[list[dict], int] | Exception:
        try:
            content, downloaded = self._fetch(remote, keep_raw)
            first_day, _ = file_period(remote.key)
            return spec.parse(content, symbol, first_day), downloaded
        except Exception as exc:  # noqa: BLE001 - idem : on note l'erreur et on continue
            return exc

    def _merge(
        self,
        table: TableSpec,
        batch: list[tuple[str, RemoteFile]],
        results: list[tuple[list[dict], int] | Exception],
        report: SyncReport,
    ) -> None:
        """Intègre un lot de fichiers dans les fichiers par symbole."""
        by_symbol: dict[str, list[tuple[RemoteFile, list[dict]]]] = {}
        for (symbol, remote), result in zip(batch, results):
            if isinstance(result, Exception):
                report.errors.append(f"{remote.key} : {result}")
                continue
            records, downloaded = result
            report.n_bytes_downloaded += downloaded
            by_symbol.setdefault(symbol, []).append((remote, records))

        for symbol, items in by_symbol.items():
            previous, manifest = self.staging.read(table.name, symbol)
            replaced = {remote.key for remote, _ in items}
            parts = []
            if previous is not None and len(previous):
                kept = previous[~previous[SRC_COL].isin(replaced)]
                if len(kept):
                    parts.append(kept)
            fresh = []
            for remote, parsed in items:
                frame = parsed if isinstance(parsed, pd.DataFrame) else pd.DataFrame.from_records(parsed)
                if len(frame):
                    fresh.append(frame.assign(**{SRC_COL: remote.key}))
                manifest[remote.key] = remote.etag
            if fresh:
                new = pd.concat(fresh, ignore_index=True)
                typed = enforce(new, table)
                typed[SRC_COL] = new[SRC_COL].astype(str).to_numpy()
                parts.append(typed)
            if parts:
                merged = pd.concat(parts, ignore_index=True)
            else:
                merged = empty_frame(table)
                merged[SRC_COL] = pd.Series(dtype=str)
            self.staging.write(table.name, symbol, merged, manifest)
            report.n_files_fetched += len(items)
