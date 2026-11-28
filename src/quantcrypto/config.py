"""Chargement et validation de la configuration (config/default.yaml).

Deux règles :
  * aucune valeur par défaut cachée dans le code : tout paramètre vit dans le YAML ;
  * une clé inconnue ou manquante arrête le programme. Une faute de frappe dans un nom de
    paramètre ne doit jamais être ignorée en silence, sinon on croit tester une chose et on
    en teste une autre.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any, Callable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

KNOWN_DATASETS = ("klines", "funding", "open_interest", "klines_1h")
KNOWN_SOURCES = ("binance_vision", "ccxt")


class ConfigError(ValueError):
    """Configuration invalide."""


@dataclass(frozen=True)
class ProjectConfig:
    seed: int


@dataclass(frozen=True)
class PathsConfig:
    data_dir: str
    reports_dir: str


@dataclass(frozen=True)
class DataConfig:
    exchange: str
    source: str
    ccxt_exchange: str
    quote: str
    start_date: date
    end_date: date
    datasets: tuple[str, ...]
    symbols: tuple[str, ...] | None


@dataclass(frozen=True)
class DownloadConfig:
    max_workers: int
    timeout_s: int
    max_retries: int
    keep_raw: dict[str, bool]


@dataclass(frozen=True)
class ValidationConfig:
    holdout_start: date
    research_start: date


@dataclass(frozen=True)
class ExecutionConfig:
    delay_hours: int


@dataclass(frozen=True)
class BacktestConfig:
    capital_usd: float
    quantile: float
    fee_bps: float
    half_spread_bps: float
    impact_coefficient: float
    delisting_penalty: float
    cost_multipliers: tuple[float, ...]
    rebalance_days: tuple[int, ...]
    label_horizons: tuple[int, ...]
    suspicious_sharpe: float


@dataclass(frozen=True)
class UniverseConfig:
    top_n: int
    min_size: int
    liquidity_window: int
    min_adv_usd: float
    min_history_days: int
    min_annual_vol: float
    allowed_contract_types: tuple[str, ...]
    allowed_underlying_types: tuple[str, ...]
    exclude_symbols: tuple[str, ...]


@dataclass(frozen=True)
class FeaturesConfig:
    momentum_windows: tuple[int, ...]
    momentum_skip: int
    reversal_windows: tuple[int, ...]
    volatility_window: int
    volume_short_window: int
    volume_long_window: int
    funding_window: int
    open_interest_window: int
    open_interest_start: date
    regime_symbol: str
    regime_window: int
    normalization: str

    @property
    def required_history(self) -> int:
        """Jours consécutifs de cotation nécessaires pour que toutes les features d'un contrat existent."""
        return max(
            max(self.momentum_windows) + self.momentum_skip + 1,  # w rendements décalés = w + saut + 1 clôtures
            max(self.reversal_windows) + 1,
            self.volatility_window + 1,
            self.volume_long_window + 1,
            2 * self.funding_window,  # le niveau du funding, et celui d'une fenêtre plus tôt
            self.open_interest_window + 1,
        )


@dataclass(frozen=True)
class QualityConfig:
    episode_gap_days: int
    return_up: float
    return_down: float
    wick_ratio: float
    open_gap: float
    funding_abs: float


@dataclass(frozen=True)
class Config:
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    download: DownloadConfig
    validation: ValidationConfig
    execution: ExecutionConfig
    backtest: BacktestConfig
    universe: UniverseConfig
    features: FeaturesConfig
    quality: QualityConfig
    fingerprint: str  # empreinte du contenu de la config
    root: Path  # dossier par rapport auquel les chemins relatifs sont résolus

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    @property
    def data_dir(self) -> Path:
        return self._resolve(self.paths.data_dir)

    @property
    def raw_dir(self) -> Path:
        """Fichiers d'origine, tels que téléchargés."""
        return self.data_dir / "raw"

    @property
    def staging_dir(self) -> Path:
        """Un fichier Parquet par symbole : l'état intermédiaire du téléchargement incrémental."""
        return self.data_dir / "staging"

    @property
    def parquet_dir(self) -> Path:
        """Tables finales, lues par tout le reste du projet."""
        return self.data_dir / "parquet" / self.data.exchange

    @property
    def reports_dir(self) -> Path:
        return self._resolve(self.paths.reports_dir)


def _to_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _to_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        raise ConfigError(f"une liste est attendue, pas la chaîne {value!r}")
    return tuple(str(v) for v in value)


def _to_int_tuple(value: Any) -> tuple[int, ...]:
    if isinstance(value, (str, int)) or not value:
        raise ConfigError(f"une liste non vide d'entiers est attendue, pas {value!r}")
    numbers = tuple(int(v) for v in value)
    if any(n <= 0 for n in numbers):
        raise ConfigError(f"les fenêtres doivent être strictement positives : {value!r}")
    return numbers


def _section(cls: type, raw: Any, name: str, converters: dict[str, Callable] | None = None):
    """Construit une section en refusant les clés inconnues ou manquantes."""
    if not isinstance(raw, dict):
        raise ConfigError(f"section « {name} » absente ou mal formée")
    expected = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - expected)
    missing = sorted(expected - set(raw))
    if unknown:
        raise ConfigError(f"section « {name} » : clé(s) inconnue(s) {unknown}")
    if missing:
        raise ConfigError(f"section « {name} » : clé(s) manquante(s) {missing}")
    values = dict(raw)
    for key, convert in (converters or {}).items():
        if values[key] is not None:
            values[key] = convert(values[key])
    return cls(**values)


def fingerprint_of(raw: dict) -> str:
    """Empreinte courte du contenu de la config (indépendante de l'ordre des clés)."""
    canonical = json.dumps(raw, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def parse_config(raw: dict, root: Path = PROJECT_ROOT) -> Config:
    sections = {
        "project", "paths", "data", "download", "validation", "execution", "backtest", "universe", "features", "quality",
    }  # fmt: skip
    unknown = sorted(set(raw) - sections)
    if unknown:
        raise ConfigError(f"section(s) inconnue(s) dans la config : {unknown}")

    universe = _section(
        UniverseConfig,
        raw.get("universe"),
        "universe",
        {"allowed_contract_types": _to_tuple, "allowed_underlying_types": _to_tuple, "exclude_symbols": _to_tuple},
    )
    features = _section(
        FeaturesConfig,
        raw.get("features"),
        "features",
        {"momentum_windows": _to_int_tuple, "reversal_windows": _to_int_tuple, "open_interest_start": _to_date},
    )
    execution = _section(ExecutionConfig, raw.get("execution"), "execution")
    if not 0 <= execution.delay_hours <= 23:
        raise ConfigError("execution.delay_hours doit être compris entre 0 et 23")
    backtest = _section(
        BacktestConfig,
        raw.get("backtest"),
        "backtest",
        {
            "cost_multipliers": lambda values: tuple(float(v) for v in values),
            "rebalance_days": _to_int_tuple,
            "label_horizons": _to_int_tuple,
        },
    )
    if not 0 < backtest.quantile <= 0.5:
        raise ConfigError("backtest.quantile doit être compris entre 0 (exclu) et 0,5")
    if min(backtest.fee_bps, backtest.half_spread_bps, backtest.impact_coefficient, backtest.delisting_penalty) < 0:
        raise ConfigError("les coûts de la section backtest ne peuvent pas être négatifs")
    if backtest.capital_usd <= 0 or not backtest.cost_multipliers or min(backtest.cost_multipliers) < 0:
        raise ConfigError("backtest.capital_usd doit être positif et backtest.cost_multipliers non vide et positif")
    if universe.min_size <= 0 or universe.min_size > universe.top_n:
        raise ConfigError("il faut 0 < universe.min_size <= universe.top_n")
    if features.normalization not in ("rank", "zscore"):
        raise ConfigError(f"features.normalization = {features.normalization!r} ; valeurs possibles : rank, zscore")
    if not 0 < features.volume_short_window < features.volume_long_window:
        raise ConfigError("il faut 0 < features.volume_short_window < features.volume_long_window")
    if universe.top_n <= 0 or universe.liquidity_window <= 0:
        raise ConfigError("universe.top_n et universe.liquidity_window doivent être strictement positifs")
    needed = max(features.required_history, universe.liquidity_window)
    if universe.min_history_days < needed:
        raise ConfigError(
            f"universe.min_history_days = {universe.min_history_days} est trop court : les features demandent "
            f"{needed} jours consécutifs de cotation. Un contrat entrerait dans l'univers sans toutes ses features."
        )

    data = _section(
        DataConfig,
        raw.get("data"),
        "data",
        {"start_date": _to_date, "end_date": _to_date, "datasets": _to_tuple, "symbols": _to_tuple},
    )
    download = _section(DownloadConfig, raw.get("download"), "download")
    validation = _section(
        ValidationConfig,
        raw.get("validation"),
        "validation",
        {"holdout_start": _to_date, "research_start": _to_date},
    )
    if not data.start_date <= validation.research_start < validation.holdout_start:
        raise ConfigError(
            "il faut start_date <= research_start < holdout_start "
            f"(reçu {data.start_date}, {validation.research_start}, {validation.holdout_start})"
        )

    if data.source not in KNOWN_SOURCES:
        raise ConfigError(f"data.source = {data.source!r} ; valeurs possibles : {KNOWN_SOURCES}")
    bad = sorted(set(data.datasets) - set(KNOWN_DATASETS))
    if bad:
        raise ConfigError(f"data.datasets : inconnu(s) {bad} ; valeurs possibles : {KNOWN_DATASETS}")
    if not data.start_date < validation.holdout_start <= data.end_date:
        raise ConfigError(
            "il faut start_date < holdout_start <= end_date "
            f"(reçu {data.start_date}, {validation.holdout_start}, {data.end_date})"
        )
    missing_raw = sorted(set(KNOWN_DATASETS) - set(download.keep_raw))
    if missing_raw:
        raise ConfigError(f"download.keep_raw : entrée(s) manquante(s) {missing_raw}")

    return Config(
        project=_section(ProjectConfig, raw.get("project"), "project"),
        paths=_section(PathsConfig, raw.get("paths"), "paths"),
        data=data,
        download=download,
        validation=validation,
        execution=execution,
        backtest=backtest,
        universe=universe,
        features=features,
        quality=_section(QualityConfig, raw.get("quality"), "quality"),
        fingerprint=fingerprint_of(raw),
        root=Path(root),
    )


def _deep_merge(base: dict, override: dict) -> dict:
    """Fusionne deux configurations : `override` l'emporte, section par section."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_raw_config(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """Lit un fichier YAML. La clé `extends: autre.yaml` fait hériter d'un autre fichier.

    Cela permet d'écrire une variante en quelques lignes (un autre exchange, des coûts
    doublés...) sans recopier toute la configuration.
    """
    path = Path(path).resolve()
    if path in _seen:
        raise ConfigError(f"héritage circulaire entre fichiers de config : {path}")
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(read_raw_config(path.parent / parent, (*_seen, path)), raw)


def load_config(path: str | Path | None = None, root: Path | None = None) -> Config:
    """Charge une configuration (par défaut config/default.yaml)."""
    raw = read_raw_config(Path(path) if path is not None else DEFAULT_CONFIG_PATH)
    return parse_config(raw, root=root if root is not None else PROJECT_ROOT)
