"""Univers d'investissement : quels contrats a-t-on le droit de regarder, chaque jour ?

L'univers du jour J est décidé avec les seules données connues à la clôture de J :
  1. le contrat est d'un type admis (crypto, pas une action ni un indice) et n'est pas exclu ;
  2. il cote sans interruption depuis assez longtemps pour que toutes ses features existent ;
  3. son volume moyen récent dépasse le minimum ;
  4. sa volatilité récente dépasse le plancher (ce n'est pas un stablecoin déguisé) ;
  5. parmi ceux qui restent, on garde les `top_n` plus échangés.

Un contrat qui sera radié demain fait encore partie de l'univers aujourd'hui : on ne peut
pas le savoir. C'est voulu, et c'est ce qui évite le biais du survivant.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantcrypto.config import UniverseConfig


@dataclass(frozen=True)
class Universe:
    member: pd.DataFrame  # vrai si le contrat est dans l'univers ce jour-là
    liquidity_rank: pd.DataFrame  # 1 = le plus échangé des candidats du jour
    adv: pd.DataFrame  # volume moyen en USDT sur la fenêtre de liquidité
    funnel: pd.DataFrame  # par jour : nombre de contrats restants après chaque filtre


def type_eligibility(
    dates: pd.DatetimeIndex, symbols: pd.Index, ucfg: UniverseConfig, reference: pd.DataFrame | None
) -> pd.DataFrame:
    """Vrai si le contrat est d'un type admis ce jour-là.

    Un nom de contrat peut changer de nature : MDTUSDT était un altcoin jusqu'à sa radiation
    en 2024, puis le nom a été réutilisé en 2026 pour une action. La liste officielle décrit le DERNIER contrat
    à avoir porté ce nom, avec sa date de cotation : le type officiel ne s'applique donc qu'à
    partir de cette date. Avant, et pour les contrats absents de la liste, le contrat est
    considéré comme une crypto, sauf s'il figure dans `exclude_symbols`.
    """
    eligible = pd.DataFrame(True, index=dates, columns=symbols)
    excluded = [symbol for symbol in ucfg.exclude_symbols if symbol in eligible.columns]
    eligible[excluded] = False

    filter_by_type = bool(ucfg.allowed_contract_types or ucfg.allowed_underlying_types)
    if filter_by_type and reference is None:
        raise ValueError(
            "universe.allowed_contract_types / allowed_underlying_types demandent la liste officielle des "
            "contrats (config/reference/<exchange>_contracts.csv), qui est absente. "
            "Créez-la, ou videz ces deux listes pour renoncer au filtre par type."
        )
    if filter_by_type:
        for row in reference.itertuples():
            if row.symbol not in eligible.columns:
                continue
            contract_ok = not ucfg.allowed_contract_types or row.contract_type in ucfg.allowed_contract_types
            underlying_ok = not ucfg.allowed_underlying_types or row.underlying_type in ucfg.allowed_underlying_types
            if not (contract_ok and underlying_ok):
                eligible.loc[eligible.index >= pd.Timestamp(row.onboard_date).floor("D"), row.symbol] = False
    return eligible


def build_universe(
    close: pd.DataFrame,
    quote_volume: pd.DataFrame,
    volatility: pd.DataFrame,
    eligible: pd.DataFrame,
    ucfg: UniverseConfig,
) -> Universe:
    """Applique les filtres dans l'ordre et garde les `top_n` contrats les plus échangés de chaque jour."""
    traded = close.notna()
    history = ucfg.min_history_days
    seasoned = traded.astype(float).rolling(history, min_periods=history).sum() == history
    adv = quote_volume.rolling(ucfg.liquidity_window, min_periods=ucfg.liquidity_window).mean()

    steps = {"cotés": traded}
    steps["type admis"] = steps["cotés"] & eligible
    steps["historique suffisant"] = steps["type admis"] & seasoned
    steps["volume suffisant"] = steps["historique suffisant"] & (adv >= ucfg.min_adv_usd)
    steps["volatilité suffisante"] = steps["volume suffisant"] & (volatility >= ucfg.min_annual_vol)
    candidates = steps["volatilité suffisante"]

    # method="first" : à volume égal, l'ordre alphabétique départage, donc le résultat est reproductible.
    liquidity_rank = adv.where(candidates).rank(axis=1, ascending=False, method="first")
    member = liquidity_rank <= ucfg.top_n

    funnel = pd.DataFrame({name: mask.sum(axis=1) for name, mask in steps.items()})
    funnel["retenus"] = member.sum(axis=1)
    return Universe(member=member, liquidity_rank=liquidity_rank, adv=adv, funnel=funnel)
