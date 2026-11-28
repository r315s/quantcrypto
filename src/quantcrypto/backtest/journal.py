"""Journal des expériences : une ligne par backtest lancé, sans exception.

Pourquoi tout noter ? Si l'on essaie cent stratégies sans valeur, la meilleure affichera
quand même un beau Sharpe, par pur hasard. Pour juger honnêtement un résultat, il faut
savoir combien d'essais l'ont précédé : c'est ce que corrige le Deflated Sharpe Ratio
(phase 5). Un essai non noté est un essai qu'on se cache à soi-même.

Format : un objet JSON par ligne, dans experiments/journal.jsonl. On n'y fait qu'ajouter.

  * `kind` distingue les stratégies (« baseline », plus tard « model ») des contrôles du
    moteur (« engine_check »), qui ne sont pas des tentatives de gagner de l'argent.
  * `strategy_key` identifie une stratégie indépendamment du niveau de coûts et de la date
    du lancement : relancer deux fois le même backtest ne compte pas pour deux essais.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantcrypto.config import Config


def journal_path(cfg: Config) -> Path:
    return cfg.root / "experiments" / "journal.jsonl"


def strategy_key(kind: str, name: str, params: dict, cfg: Config, period: dict) -> str:
    """Empreinte d'une stratégie : mêmes réglages et mêmes données = même clé."""
    payload = json.dumps([kind, name, params, cfg.fingerprint, period], sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def record(cfg: Config, entry: dict) -> dict:
    """Ajoute une ligne au journal et la renvoie complétée (identifiant, date, empreinte de la config)."""
    full = {
        "id": uuid.uuid4().hex[:12],
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.fingerprint,
        **entry,
    }
    path = journal_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(full, ensure_ascii=False, default=str) + "\n")
    return full


def load(cfg: Config) -> pd.DataFrame:
    """Le journal sous forme de tableau (une colonne par champ, les champs imbriqués étant aplatis)."""
    path = journal_path(cfg)
    if not path.exists():
        return pd.DataFrame()
    with open(path, encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    return pd.json_normalize(entries)


def count_trials(cfg: Config, kinds: tuple[str, ...] = ("baseline", "model")) -> int:
    """Nombre de stratégies DISTINCTES essayées jusqu'ici (hors contrôles du moteur)."""
    journal = load(cfg)
    if journal.empty:
        return 0
    return int(journal.loc[journal["kind"].isin(kinds), "strategy_key"].nunique())
