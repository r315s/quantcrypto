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


def register_plan(cfg: Config, path: Path) -> dict:
    """Inscrit au journal l'empreinte d'un plan d'expériences, AVANT de lancer ces expériences.

    Le journal est daté et on n'y fait qu'ajouter : l'empreinte prouve que le plan existait
    sous cette forme avant les résultats. Si le plan est modifié ensuite (pour y noter un
    écart, par exemple), on l'inscrit de nouveau : les deux empreintes restent visibles.
    """
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        shown = path.resolve().relative_to(cfg.root.resolve()).as_posix()
    except ValueError:
        shown = path.name
    return record(cfg, {"kind": "plan", "name": path.stem, "strategy_key": digest[:16], "path": shown, "sha256": digest})


def load(cfg: Config) -> pd.DataFrame:
    """Le journal sous forme de tableau (une colonne par champ, les champs imbriqués étant aplatis)."""
    path = journal_path(cfg)
    if not path.exists():
        return pd.DataFrame()
    with open(path, encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    return pd.json_normalize(entries)


TRIAL_KINDS = ("baseline", "model")  # ce qui compte comme une tentative de gagner de l'argent


def entries(cfg: Config) -> list[dict]:
    """Les lignes du journal, telles qu'elles ont été écrites."""
    path = journal_path(cfg)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def trial_identity(entry: dict) -> str:
    """Identité d'une stratégie : son type, son nom et tout ce qui la définit (`params`).

    Elle ne dépend ni du niveau de coûts, ni de la période, ni de la date du lancement, ni des
    réglages de la config qui ne concernent pas la stratégie. Relancer la même stratégie, ou la
    rejouer sur une sous-période, ne crée donc pas un nouvel essai ; changer quoi que ce soit à
    sa définition en crée un.
    """
    payload = json.dumps([entry.get("kind"), entry.get("name"), entry.get("params")], sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def trials(cfg: Config, kinds: tuple[str, ...] = TRIAL_KINDS) -> dict[str, dict]:
    """Une ligne par stratégie distincte : la plus récente à coûts x 1 (à défaut, la plus récente)."""
    latest: dict[str, dict] = {}
    for entry in entries(cfg):
        if entry.get("kind") not in kinds:
            continue
        identity = trial_identity(entry)
        central = entry.get("costs", {}).get("multiplier", 1.0) == 1.0
        if identity not in latest or central or latest[identity].get("costs", {}).get("multiplier", 1.0) != 1.0:
            latest[identity] = entry
    return latest


def count_trials(cfg: Config, kinds: tuple[str, ...] = TRIAL_KINDS) -> int:
    """Nombre de stratégies DISTINCTES essayées jusqu'ici (hors contrôles du moteur et sensibilités)."""
    return len(trials(cfg, kinds))
