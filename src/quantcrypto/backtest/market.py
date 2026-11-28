"""Le marché vu par le backtest : prix d'exécution, rendements de détention, funding.

Calendrier (tout en UTC). Pour chaque jour D :
  * instant d'exécution  T(D) = D à 00:00 + `execution.delay_hours` ;
  * prix d'exécution     prix d'ouverture de la bougie horaire qui commence à T(D) ;
  * jour de détention D  l'intervalle de T(D) à T(D + 1) ;
  * signal utilisé       celui du jour D - 1, calculé à D 00:00, donc `delay_hours` avant T(D).

Le prix qui a servi à calculer le signal (la clôture de D - 1, à D 00:00) n'est donc jamais
le prix auquel on traite.

Fin des données. Le dernier jour du calendrier n'a pas de lendemain : il n'y a PAS de
rendement de détention pour lui. Pendant la recherche, le calendrier s'arrête la veille du
holdout, donc aucun rendement n'utilise un prix du holdout.

Radiation. Si un contrat a un prix d'exécution le jour D mais plus le jour D + 1 (alors que
le calendrier continue), il a cessé de coter pendant la détention : la position sort au
dernier prix connu, et le moteur applique une pénalité.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantcrypto.backtest.funding import funding_by_holding_day
from quantcrypto.config import Config
from quantcrypto.data.hourly import execution_prices
from quantcrypto.data.schema import FUNDING, KLINES, OPEN_BY_HOUR
from quantcrypto.data.store import Store
from quantcrypto.features.panel import Panel


@dataclass(frozen=True)
class Market:
    """Tableaux jour x contrat, tous sur le même calendrier complet et les mêmes colonnes."""

    price: pd.DataFrame  # prix d'exécution à T(D)
    holding_return: pd.DataFrame  # rendement du prix de T(D) à T(D + 1), sortie de radiation comprise
    delisted: pd.DataFrame  # vrai si le contrat cesse de coter pendant le jour de détention D
    funding: pd.DataFrame  # somme des taux de funding réglés pendant le jour de détention D
    adv: pd.DataFrame  # volume moyen en USDT connu à T(D), c'est-à-dire mesuré à la clôture de D - 1
    volatility: pd.DataFrame  # volatilité annualisée connue à T(D), idem
    delay_hours: int

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.price.index

    @property
    def symbols(self) -> pd.Index:
        return self.price.columns

    @property
    def last_holding_day(self) -> pd.Timestamp:
        """Dernier jour de détention simulable : l'avant-dernier jour du calendrier."""
        return self.dates[-2]


def holding_returns(price: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rendement de T(D) à T(D + 1) et indicateur de radiation, à partir des prix d'exécution.

    `close` : clôtures journalières, pour le dernier prix connu d'un contrat qui cesse de coter.
    Renvoie (rendement, radiation). Le dernier jour du calendrier n'a aucun rendement.
    """
    following = price.shift(-1)
    normal = price.notna() & following.notna()
    stopped = price.notna() & following.isna()
    stopped.iloc[-1] = False  # le lendemain du dernier jour n'existe pas dans les données : ce n'est pas une radiation
    # Dernier prix connu : la clôture du lendemain si le contrat a encore un peu coté, sinon celle du jour.
    next_close = close.shift(-1)
    last_price = next_close.where(next_close.notna(), close)
    exit_return = (last_price / price - 1).where(stopped)
    returns = (following / price - 1).where(normal, exit_return)
    return returns, stopped & exit_return.notna()


def build_market(
    klines: pd.DataFrame,
    open_table: pd.DataFrame,
    funding: pd.DataFrame | None,
    adv: pd.DataFrame,
    volatility: pd.DataFrame,
    delay_hours: int,
) -> Market:
    """Assemble le marché à partir des tables. Fonction pure."""
    dates = pd.date_range(klines["date"].min(), klines["date"].max(), freq="D", name="date")
    symbols = pd.Index(sorted(klines["symbol"].unique()), name="symbol")
    close = klines.pivot(index="date", columns="symbol", values="close").reindex(index=dates, columns=symbols)
    price = execution_prices(open_table, delay_hours, dates, symbols)
    returns, delisted = holding_returns(price, close)
    if funding is None or funding.empty:
        paid = pd.DataFrame(0.0, index=dates, columns=symbols)
    else:
        paid = funding_by_holding_day(funding, dates, symbols, delay_hours)
    # À T(D), on ne connaît que les mesures arrêtées à la clôture de D - 1 : décalage d'un jour.
    known = lambda frame: frame.reindex(index=dates, columns=symbols).shift(1)  # noqa: E731
    return Market(
        price=price, holding_return=returns, delisted=delisted, funding=paid,
        adv=known(adv), volatility=known(volatility), delay_hours=delay_hours,
    )  # fmt: skip


def load_market(cfg: Config, panel: Panel, *, include_holdout: bool = False) -> Market:
    """Marché de la période de recherche. `include_holdout=True` est réservé à l'évaluation finale."""
    store = Store(cfg)
    klines = store.read(KLINES.name, include_holdout=include_holdout)
    open_table = store.read(OPEN_BY_HOUR.name, include_holdout=include_holdout)
    funding = store.read(FUNDING.name, include_holdout=include_holdout) if store.exists(FUNDING.name) else None
    return build_market(klines, open_table, funding, panel.universe.adv, panel.volatility, cfg.execution.delay_hours)
