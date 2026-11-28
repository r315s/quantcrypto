"""La configuration refuse tout ce qui est ambigu."""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from quantcrypto.config import DEFAULT_CONFIG_PATH, ConfigError, fingerprint_of, load_config, parse_config


def _raw() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def test_default_config_loads():
    cfg = load_config()
    assert cfg.data.quote == "USDT"
    assert isinstance(cfg.data.start_date, date)
    assert cfg.data.start_date < cfg.validation.holdout_start <= cfg.data.end_date


def test_holdout_is_the_last_twelve_months():
    cfg = load_config()
    holdout, end = cfg.validation.holdout_start, cfg.data.end_date
    assert (end.year - holdout.year) * 12 + (end.month - holdout.month) + 1 == 12
    assert holdout.day == 1


def test_unknown_key_is_rejected():
    raw = _raw()
    raw["data"]["start_dat"] = "2021-01-01"  # faute de frappe volontaire
    with pytest.raises(ConfigError, match="inconnue"):
        parse_config(raw)


def test_missing_key_is_rejected():
    raw = _raw()
    del raw["quality"]["return_up"]
    with pytest.raises(ConfigError, match="manquante"):
        parse_config(raw)


def test_unknown_section_is_rejected():
    raw = _raw()
    raw["backtset"] = {}
    with pytest.raises(ConfigError, match="section"):
        parse_config(raw)


def test_holdout_must_lie_inside_the_data():
    raw = _raw()
    raw["validation"]["holdout_start"] = "2030-01-01"
    with pytest.raises(ConfigError, match="holdout_start"):
        parse_config(raw)


def test_research_must_start_inside_the_data_and_before_the_holdout():
    raw = _raw()
    raw["validation"]["research_start"] = "2025-12-01"
    with pytest.raises(ConfigError, match="research_start"):
        parse_config(raw)


def test_a_contract_cannot_enter_the_universe_without_all_its_features():
    raw = _raw()
    raw["universe"]["min_history_days"] = 40  # plus court que le momentum sur 60 jours
    with pytest.raises(ConfigError, match="min_history_days"):
        parse_config(raw)
    assert load_config().features.required_history == 62


def test_execution_delay_is_bounded():
    raw = _raw()
    raw["execution"]["delay_hours"] = 30
    with pytest.raises(ConfigError, match="delay_hours"):
        parse_config(raw)


def test_fingerprint_follows_content_not_key_order():
    raw = _raw()
    reordered = dict(reversed(list(raw.items())))
    original = fingerprint_of(raw)
    assert fingerprint_of(reordered) == original
    raw["project"]["seed"] += 1
    assert fingerprint_of(raw) != original
