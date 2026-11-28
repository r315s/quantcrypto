"""Mesures de performance, toutes calculées sur des rendements journaliers.

Le marché crypto étant ouvert tous les jours, une année compte 365 jours de rendement.
Le taux sans risque est pris égal à zéro.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365


def performance(returns: pd.Series) -> dict[str, float]:
    """Résumé d'une série de rendements journaliers.

    * sharpe : rendement moyen divisé par la volatilité, annualisé. Combien on gagne par unité de risque.
    * sortino : pareil, mais seule la volatilité des jours perdants compte comme du risque.
    * max_drawdown : la pire chute du capital depuis un sommet (-0,30 = on a rendu 30 %).
    * skew, kurtosis : asymétrie et épaisseur des queues, nécessaires au Deflated Sharpe Ratio.
    """
    r = returns.dropna()
    n = len(r)
    if n < 2:
        return {"n_days": float(n)}
    mean, std = float(r.mean()), float(r.std(ddof=1))
    downside = math.sqrt(float((np.minimum(r, 0.0) ** 2).mean()))
    equity = (1.0 + r).cumprod()
    final = float(equity.iloc[-1])
    # Le sommet tient compte du capital de départ (1) : perdre dès le premier jour est déjà une chute.
    # Une chute ne peut pas dépasser -100 % : au-delà, le capital est simplement épuisé.
    peak = equity.cummax().clip(lower=1.0)
    drawdown = max(float((equity / peak - 1.0).min()), -1.0)
    annual = final ** (DAYS_PER_YEAR / n) - 1.0 if final > 0 else -1.0
    scale = math.sqrt(DAYS_PER_YEAR)
    return {
        "n_days": float(n),
        "total_return": final - 1.0,
        "annual_return": annual,
        "annual_volatility": std * scale,
        "sharpe": mean / std * scale if std > 0 else float("nan"),
        "sortino": mean / downside * scale if downside > 0 else float("nan"),
        "max_drawdown": drawdown,
        "hit_rate": float((r > 0).mean()),
        "skew": float(r.skew()),
        "kurtosis": float(r.kurt()),  # excès de kurtosis : 0 pour une loi normale
        "daily_mean": mean,
        "daily_std": std,
    }


def beta_to(returns: pd.Series, benchmark: pd.Series) -> dict[str, float]:
    """Sensibilité au marché : de combien bouge le portefeuille quand la référence bouge de 1 %.

    Un portefeuille vraiment neutre a un bêta proche de 0.
    """
    both = pd.concat([returns, benchmark], axis=1, keys=["x", "b"], join="inner", sort=False).dropna()
    if len(both) < 3 or both["b"].var() == 0:
        return {"beta": float("nan"), "correlation": float("nan")}
    covariance = float(both["x"].cov(both["b"]))
    return {"beta": covariance / float(both["b"].var()), "correlation": float(both["x"].corr(both["b"]))}


def contributions(daily: pd.DataFrame) -> dict[str, float]:
    """Ce que chaque poste ajoute ou retire par an (moyenne journalière x 365).

    Les postes s'additionnent exactement : brut + frais + slippage + funding + radiations = net.
    """
    return {name: float(daily[name].mean() * DAYS_PER_YEAR) for name in ("gross", "fees", "slippage", "funding", "delisting", "net")}


def turnover(daily: pd.DataFrame) -> dict[str, float]:
    """Rotation du portefeuille : montant traité (achats + ventes) rapporté au capital."""
    return {
        "daily_turnover": float(daily["turnover"].mean()),
        "annual_turnover": float(daily["turnover"].mean() * DAYS_PER_YEAR),
    }


def by_year(daily: pd.DataFrame) -> pd.DataFrame:
    """Performance année par année, avant et après coûts."""
    rows = []
    for year, part in daily.groupby(daily.index.year):
        gross, net = performance(part["gross"]), performance(part["net"])
        rows.append(
            {
                "year": int(year),
                "n_days": len(part),
                "gross_return": gross.get("total_return", float("nan")),
                "net_return": net.get("total_return", float("nan")),
                "gross_sharpe": gross.get("sharpe", float("nan")),
                "net_sharpe": net.get("sharpe", float("nan")),
                "max_drawdown": net.get("max_drawdown", float("nan")),
                "turnover": float(part["turnover"].mean()),
            }
        )
    return pd.DataFrame(rows)


def newey_west_tstat(values: pd.Series, lags: int) -> dict[str, float]:
    """Moyenne d'une série et sa significativité, corrigée de l'autocorrélation (Newey-West).

    Quand les observations se recouvrent (un rendement futur à 7 jours partage 6 jours avec
    celui de la veille), elles ne sont pas indépendantes : un test de Student ordinaire
    exagérerait la significativité. La correction élargit l'erreur type en conséquence.
    """
    x = values.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return {"mean": float("nan"), "t_stat": float("nan"), "p_value": float("nan"), "n": float(n)}
    mean = x.mean()
    centered = x - mean
    variance = float(centered @ centered) / n
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1.0 - lag / (lags + 1.0)
        variance += 2.0 * weight * float(centered[lag:] @ centered[:-lag]) / n
    if variance <= 0:
        return {"mean": float(mean), "t_stat": float("nan"), "p_value": float("nan"), "n": float(n)}
    t_stat = float(mean / math.sqrt(variance / n))
    p_value = math.erfc(abs(t_stat) / math.sqrt(2.0))  # test bilatéral, approximation normale
    return {"mean": float(mean), "t_stat": t_stat, "p_value": p_value, "n": float(n)}
