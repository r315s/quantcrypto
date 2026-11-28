"""Le panel : pour chaque jour et chaque contrat de l'univers, les features connues à la clôture.

Lecture du temps (tout est en UTC) :
  * la ligne (J, contrat) ne contient que ce qui est connu à J + 1 00:00, l'instant où la
    bougie journalière du jour J se ferme. C'est l'heure de calcul du signal ;
  * dernières données utilisées : la clôture du jour J (23:59:59.999), le dernier paiement
    de funding du jour J (16:00, 20:00 ou 23:00 selon la cadence du contrat) et le relevé
    d'open interest de 23:55 ;
  * le paiement de funding de J + 1 00:00, qui tombe à l'instant même de la clôture, est
    rangé dans le jour J + 1 : le signal du jour J ne s'en sert pas ;
  * l'exécution a lieu `execution.delay_hours` heures plus tard (voir backtest/).

Calcul par épisode : une fenêtre de calcul ne franchit jamais un jour sans cotation. Un
contrat radié puis recoté repart de zéro, comme un contrat neuf.

Le panel ne contient AUCUN rendement futur. Les cibles à prédire sont construites à part,
au moment du backtest : on ne peut pas mélanger par accident ce qu'on sait et ce qu'on prédit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcrypto.config import Config, FeaturesConfig
from quantcrypto.data.reference import load_reference
from quantcrypto.data.schema import FUNDING, KLINES, OPEN_INTEREST
from quantcrypto.data.store import Store
from quantcrypto.features import library as lib
from quantcrypto.features.universe import Universe, build_universe, type_eligibility

NORMALIZED_SUFFIX = "_cs"  # « cross-section » : valeur comparée aux autres contrats du même jour
OPEN_INTEREST_FAMILY = "open interest"
AVAILABLE_AT = "J + 1 à 00:00 UTC"

_PRICE_INPUT = "clôture du jour J (23:59:59.999 UTC)"
_VOLUME_INPUT = "volume en USDT du jour J, arrêté à 23:59:59.999 UTC"
_FUNDING_INPUT = "dernier paiement de funding du jour J (16:00, 20:00 ou 23:00 UTC selon la cadence)"
_OI_INPUT = "relevé d'open interest du jour J à 23:55 UTC"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    family: str
    formula: str
    rationale: str  # pourquoi cette grandeur pourrait renseigner sur le rendement futur
    last_input: str  # donnée la plus tardive entrant dans le calcul
    available_at: str = AVAILABLE_AT


@dataclass(frozen=True)
class FeatureSet:
    name: str
    description: str
    columns: tuple[str, ...]  # colonnes normalisées, à donner aux modèles
    start: pd.Timestamp  # premier jour où ce jeu est utilisable


@dataclass(frozen=True)
class Panel:
    data: pd.DataFrame  # index (date, symbol) ; uniquement les membres de l'univers
    specs: tuple[FeatureSpec, ...]
    feature_sets: dict[str, FeatureSet]
    regime: tuple[str, ...]  # état du marché : même valeur pour tous les contrats d'un jour
    universe: Universe
    research_start: pd.Timestamp
    volatility: pd.DataFrame  # volatilité annualisée de TOUS les contrats (jour x contrat), pour le backtest

    @property
    def raw_features(self) -> tuple[str, ...]:
        """Noms des features avant normalisation."""
        return tuple(spec.name for spec in self.specs if spec.name not in self.regime)

    def dataset(self, name: str, start: pd.Timestamp | None = None, with_regime: bool = False) -> pd.DataFrame:
        """Lignes et colonnes d'un jeu de features, à partir de son premier jour utilisable.

        Pour comparer deux jeux à périmètre égal, on passe la même date `start` aux deux :
        `dataset("base", start=panel.feature_sets["with_oi"].start)`.
        """
        feature_set = self.feature_sets[name]
        first = feature_set.start if start is None else max(feature_set.start, pd.Timestamp(start))
        columns = [*feature_set.columns, *(self.regime if with_regime else ())]
        return self.data.loc[self.data.index.get_level_values("date") >= first, columns]


def feature_specs(fcfg: FeaturesConfig) -> tuple[FeatureSpec, ...]:
    """Liste des features, avec leur formule, leur justification économique et leur disponibilité."""
    skip, vol, short, long = fcfg.momentum_skip, fcfg.volatility_window, fcfg.volume_short_window, fcfg.volume_long_window
    skipped = {0: "", 1: ", sans compter le dernier jour"}.get(skip, f", sans compter les {skip} derniers jours")
    specs = [
        FeatureSpec(
            f"mom_{w}", "momentum",
            f"rendement cumulé sur {w} jours{skipped}",
            "Les tendances se prolongent souvent : l'information se diffuse lentement et les hausses attirent de nouveaux acheteurs.",
            _PRICE_INPUT.replace("jour J", f"jour J - {skip}") if skip else _PRICE_INPUT,
        )
        for w in fcfg.momentum_windows
    ]  # fmt: skip
    specs += [
        FeatureSpec(
            f"ret_{w}", "retournement",
            f"rendement cumulé sur {'le dernier jour' if w == 1 else f'les {w} derniers jours'}",
            "Un mouvement brutal dépasse souvent sa cible, car ceux qui fournissent la liquidité se font payer ; une partie se corrige ensuite.",
            _PRICE_INPUT,
        )
        for w in fcfg.reversal_windows
    ]  # fmt: skip
    specs += [
        FeatureSpec(
            f"vol_{vol}", "risque", f"écart-type annualisé des rendements journaliers sur {vol} jours",
            "Les actifs très volatils attirent les parieurs et sont souvent surpayés. Sert aussi à régler la taille des positions.",
            _PRICE_INPUT,
        ),
        FeatureSpec(
            "volume_shock", "volume", f"volume en USDT du jour rapporté à la moyenne des {long} jours précédents (logarithme)",
            "Un volume anormal signale une attention soudaine, qui s'accompagne souvent d'un excès de prix.",
            _VOLUME_INPUT,
        ),
        FeatureSpec(
            "volume_trend", "volume",
            f"volume moyen en USDT sur {short} jours rapporté au volume moyen sur {long} jours (logarithme)",
            "L'intérêt pour le contrat monte ou s'éteint depuis plusieurs jours.",
            _VOLUME_INPUT,
        ),
        FeatureSpec(
            "funding_level", "funding",
            f"funding payé par jour (somme des paiements du jour, quelle que soit leur cadence), en moyenne sur {fcfg.funding_window} jours",
            "Un funding élevé révèle des acheteurs à effet de levier nombreux, qui paient pour le rester : position encombrée et coûteuse à porter.",
            _FUNDING_INPUT,
        ),
        FeatureSpec(
            "funding_change", "funding",
            f"funding par jour moyen sur {fcfg.funding_window} jours, moins celui des {fcfg.funding_window} jours d'avant",
            "Le positionnement des acheteurs à effet de levier se tend ou se relâche.",
            _FUNDING_INPUT,
        ),
        FeatureSpec(
            "oi_change", OPEN_INTEREST_FAMILY,
            f"variation de l'open interest, en unités de l'actif, sur {fcfg.open_interest_window} jours (logarithme)",
            "De nouvelles positions à effet de levier s'ouvrent ou se ferment : conviction, ou encombrement.",
            _OI_INPUT,
        ),
    ]  # fmt: skip
    return tuple(specs)


def regime_specs(fcfg: FeaturesConfig) -> tuple[FeatureSpec, ...]:
    w, name = fcfg.regime_window, fcfg.regime_symbol
    return (
        FeatureSpec(
            f"regime_ret_{w}", "régime de marché", f"rendement cumulé de {name} sur {w} jours",
            "Tendance générale du marché : les effets ci-dessus peuvent ne jouer que dans un marché haussier, ou baissier.",
            _PRICE_INPUT,
        ),
        FeatureSpec(
            f"regime_vol_{w}", "régime de marché", f"volatilité annualisée de {name} sur {w} jours",
            "Marché calme ou agité : même remarque.",
            _PRICE_INPUT,
        ),
    )  # fmt: skip


def _blank_before(frame: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Efface toutes les lignes antérieures à `start`."""
    out = frame.copy()
    out.loc[out.index < start] = np.nan
    return out


def _wide(table: pd.DataFrame | None, column: str, dates: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    """Passe d'une table longue à un tableau jour x contrat, sur le calendrier complet."""
    if table is None or table.empty:
        return pd.DataFrame(np.nan, index=dates, columns=symbols)
    return table.pivot(index="date", columns="symbol", values=column).reindex(index=dates, columns=symbols)


def daily_funding(funding: pd.DataFrame | None, dates: pd.DatetimeIndex, symbols: pd.Index) -> pd.DataFrame:
    """Somme des taux de funding payés chaque jour, par contrat. Manquant s'il n'y a eu aucun paiement.

    On additionne les paiements réels : un contrat payé toutes les 4 heures (six paiements par
    jour) et un contrat payé toutes les 8 heures (trois paiements) deviennent comparables. La
    cadence annoncée n'entre pas dans le calcul.

    Un paiement appartient au jour où il tombe. Celui de minuit pile, à l'instant de la
    clôture du jour J, est rangé dans le jour J + 1 : la feature du jour J ne s'en sert pas.
    """
    if funding is None or funding.empty:
        return pd.DataFrame(np.nan, index=dates, columns=symbols)
    day = funding["funding_time"].dt.round("min").dt.floor("D").rename("date")
    daily = funding.groupby([day, funding["symbol"]])["funding_rate"].sum().unstack("symbol")
    return daily.reindex(index=dates, columns=symbols)


def raw_features(
    close: pd.DataFrame,
    quote_volume: pd.DataFrame,
    funding_by_day: pd.DataFrame,
    open_interest: pd.DataFrame,
    fcfg: FeaturesConfig,
) -> dict[str, pd.DataFrame]:
    """Features avant normalisation : un tableau jour x contrat par feature, dans l'ordre de `feature_specs`."""
    traded = close.notna()
    # Hors des jours de cotation, rien n'existe : ni volume, ni funding, ni open interest. Une
    # fenêtre qui touche un tel jour est donc incomplète et ne donne aucune valeur, ce qui
    # interdit tout calcul à cheval sur une radiation suivie d'une recotation.
    quote_volume = quote_volume.where(traded)
    funding_by_day = funding_by_day.where(traded)
    open_interest = open_interest.where(traded)

    returns = lib.log_returns(close)
    raw: dict[str, pd.DataFrame] = {}
    for window in fcfg.momentum_windows:
        raw[f"mom_{window}"] = lib.trailing_return(returns, window, skip=fcfg.momentum_skip)
    for window in fcfg.reversal_windows:
        raw[f"ret_{window}"] = lib.trailing_return(returns, window)
    raw[f"vol_{fcfg.volatility_window}"] = lib.realized_volatility(returns, fcfg.volatility_window)
    raw["volume_shock"] = lib.volume_shock(quote_volume, fcfg.volume_long_window)
    raw["volume_trend"] = lib.volume_trend(quote_volume, fcfg.volume_short_window, fcfg.volume_long_window)
    raw["funding_level"] = lib.trailing_mean(funding_by_day, fcfg.funding_window)
    raw["funding_change"] = lib.funding_change(funding_by_day, fcfg.funding_window)
    oi_change = lib.open_interest_change(open_interest, traded, fcfg.open_interest_window)
    # Avant la date de départ de l'open interest, la feature n'existe pas du tout.
    raw["oi_change"] = _blank_before(oi_change, pd.Timestamp(fcfg.open_interest_start))
    # Une feature n'existe que les jours où le contrat a coté (le momentum, qui ignore le
    # dernier jour, aurait sinon encore une valeur le lendemain d'une radiation).
    return {name: frame.where(traded) for name, frame in raw.items()}


def regime_features(close: pd.DataFrame, fcfg: FeaturesConfig) -> pd.DataFrame:
    """État du marché, mesuré sur le contrat de référence : une valeur par jour."""
    if fcfg.regime_symbol not in close.columns:
        raise ValueError(f"le contrat de référence {fcfg.regime_symbol} est absent des données")
    returns = lib.log_returns(close[[fcfg.regime_symbol]])
    window = fcfg.regime_window
    return pd.DataFrame(
        {
            f"regime_ret_{window}": lib.trailing_return(returns, window)[fcfg.regime_symbol],
            f"regime_vol_{window}": lib.realized_volatility(returns, window)[fcfg.regime_symbol],
        }
    )


def build_panel_from_tables(
    klines: pd.DataFrame,
    funding: pd.DataFrame | None,
    open_interest: pd.DataFrame | None,
    reference: pd.DataFrame | None,
    cfg: Config,
) -> Panel:
    """Construit le panel à partir des tables. Fonction pure : mêmes tables, même résultat.

    Seul le volume en USDT (`quote_volume`) est lu, pour les features comme pour le filtre
    de liquidité. La colonne `volume`, en unités de l'actif, n'est jamais utilisée.
    """
    fcfg, ucfg = cfg.features, cfg.universe
    research_start = pd.Timestamp(cfg.validation.research_start)
    oi_start = pd.Timestamp(fcfg.open_interest_start)
    dates = pd.date_range(klines["date"].min(), klines["date"].max(), freq="D", name="date")
    symbols = pd.Index(sorted(klines["symbol"].unique()), name="symbol")
    close = _wide(klines, "close", dates, symbols)
    quote_volume = _wide(klines, "quote_volume", dates, symbols)

    raw = raw_features(
        close, quote_volume, daily_funding(funding, dates, symbols), _wide(open_interest, "oi_close", dates, symbols), fcfg
    )
    regime = regime_features(close, fcfg)

    eligible = type_eligibility(dates, symbols, ucfg, reference)
    universe = build_universe(close, quote_volume, raw[f"vol_{fcfg.volatility_window}"], eligible, ucfg)
    sizes = universe.member.sum(axis=1)[dates >= research_start]
    if len(sizes) and sizes.min() < ucfg.min_size:
        raise ValueError(
            f"le {sizes.idxmin().date()}, l'univers ne compte que {int(sizes.min())} contrats, moins que "
            f"universe.min_size = {ucfg.min_size}. Reculez validation.research_start ou baissez min_size."
        )

    specs = feature_specs(fcfg)
    normalize = lib.cross_sectional_rank if fcfg.normalization == "rank" else lib.cross_sectional_zscore
    normalized: dict[str, pd.DataFrame] = {}
    for spec in specs:
        frame = normalize(raw[spec.name], universe.member)
        if spec.family == OPEN_INTEREST_FAMILY:
            # Pas de valeur neutre avant la date de départ : la colonne est vide, donc inutilisable.
            frame = _blank_before(frame, oi_start)
        normalized[spec.name + NORMALIZED_SUFFIX] = frame

    # Passage au format long : une ligne par (jour, contrat membre de l'univers).
    rows, columns = np.nonzero(universe.member.to_numpy())
    index = pd.MultiIndex.from_arrays([dates[rows], symbols[columns]], names=["date", "symbol"])
    data = {
        "adv": universe.adv.to_numpy()[rows, columns],
        "liquidity_rank": universe.liquidity_rank.to_numpy()[rows, columns],
    }
    for name, frame in {**raw, **normalized}.items():
        data[name] = frame.to_numpy()[rows, columns]
    for name in regime.columns:
        data[name] = regime[name].to_numpy()[rows]

    base = tuple(s.name + NORMALIZED_SUFFIX for s in specs if s.family != OPEN_INTEREST_FAMILY)
    with_oi = tuple(s.name + NORMALIZED_SUFFIX for s in specs)
    feature_sets = {
        "base": FeatureSet("base", "sans open interest", base, research_start),
        "with_oi": FeatureSet("with_oi", "avec open interest", with_oi, max(research_start, oi_start)),
    }
    return Panel(
        data=pd.DataFrame(data, index=index),
        specs=specs + regime_specs(fcfg),
        feature_sets=feature_sets,
        regime=tuple(regime.columns),
        universe=universe,
        research_start=research_start,
        volatility=raw[f"vol_{fcfg.volatility_window}"],
    )


def load_tables(cfg: Config, *, include_holdout: bool = False) -> dict[str, pd.DataFrame | None]:
    """Tables d'entrée du panel. Par défaut, le holdout n'est pas lu."""
    store = Store(cfg)
    tables: dict[str, pd.DataFrame | None] = {"klines": store.read(KLINES.name, include_holdout=include_holdout)}
    for key, spec in (("funding", FUNDING), ("open_interest", OPEN_INTEREST)):
        tables[key] = store.read(spec.name, include_holdout=include_holdout) if store.exists(spec.name) else None
    return tables


def build_panel(cfg: Config, *, include_holdout: bool = False) -> Panel:
    """Panel de la période de recherche. `include_holdout=True` est réservé à l'évaluation finale."""
    tables = load_tables(cfg, include_holdout=include_holdout)
    return build_panel_from_tables(tables["klines"], tables["funding"], tables["open_interest"], load_reference(cfg), cfg)
