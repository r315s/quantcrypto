"""Mesures de performance, toutes calculées sur des rendements journaliers.

Le marché crypto étant ouvert tous les jours, une année compte 365 jours de rendement.
Le taux sans risque est pris égal à zéro.
"""

from __future__ import annotations

import math
from statistics import NormalDist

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


_NORMAL = NormalDist()
_EULER = 0.5772156649015329  # constante d'Euler-Mascheroni


def probabilistic_sharpe(sharpe: float, threshold: float, n_days: int, skew: float, excess_kurtosis: float) -> float:
    """Probabilité que le vrai Sharpe dépasse `threshold`, vu ce qu'on a observé (Bailey et López de Prado).

    Tout est en unités journalières (Sharpe non annualisé). Un Sharpe mesuré n'est qu'une
    estimation : elle est d'autant moins sûre que l'historique est court, que les rendements
    sont asymétriques vers le bas (`skew` négatif) et que les journées extrêmes sont fréquentes
    (`excess_kurtosis` élevé).
    """
    if n_days < 2 or not np.isfinite(sharpe):
        return float("nan")
    variance = 1.0 - skew * sharpe + (excess_kurtosis + 2.0) / 4.0 * sharpe**2
    if variance <= 0:
        return float("nan")
    return _NORMAL.cdf((sharpe - threshold) * math.sqrt(n_days - 1) / math.sqrt(variance))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Meilleur Sharpe qu'on s'attend à obtenir PAR HASARD en essayant `n_trials` stratégies sans valeur.

    `sharpe_variance` : dispersion des Sharpe d'un essai à l'autre. Plus on essaie de stratégies,
    plus la meilleure paraît bonne, même si aucune ne vaut rien : c'est ce seuil qu'un résultat
    doit dépasser pour être pris au sérieux.
    """
    if n_trials < 2 or sharpe_variance <= 0:
        return 0.0
    a = _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    b = _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(sharpe_variance) * ((1.0 - _EULER) * a + _EULER * b)


def deflated_sharpe(
    sharpe: float, n_days: int, skew: float, excess_kurtosis: float, n_trials: int, sharpe_variance: float
) -> dict[str, float]:
    """Deflated Sharpe Ratio : probabilité que le Sharpe observé ne soit pas le simple fruit du nombre d'essais.

    C'est la probabilité que le vrai Sharpe dépasse le meilleur Sharpe attendu par hasard parmi
    `n_trials` essais. Au-dessus de 0,95, le résultat est difficile à attribuer à la chance.
    """
    threshold = expected_max_sharpe(n_trials, sharpe_variance)
    return {
        "threshold": threshold,
        "deflated_sharpe": probabilistic_sharpe(sharpe, threshold, n_days, skew, excess_kurtosis),
        "probabilistic_sharpe": probabilistic_sharpe(sharpe, 0.0, n_days, skew, excess_kurtosis),
    }


def sharpe_difference_bootstrap(a: pd.Series, b: pd.Series, block_days: int, draws: int, seed: int) -> dict[str, float]:
    """La stratégie `a` a-t-elle vraiment un meilleur Sharpe que `b`, ou est-ce le hasard de la période ?

    Rééchantillonnage par blocs : on recompose des milliers d'historiques possibles en tirant au
    sort des blocs de `block_days` jours consécutifs (les mêmes jours pour les deux stratégies,
    pour garder leur lien), et on compte la part de ces historiques où `a` fait mieux que `b`.
    Des blocs plutôt que des jours isolés, parce que les jours qui se suivent se ressemblent.
    """
    both = pd.concat([a, b], axis=1, keys=["a", "b"], join="inner", sort=False).dropna()
    n = len(both)
    if n < 2 * block_days:
        return {"probability": float("nan"), "difference": float("nan"), "low": float("nan"), "high": float("nan"), "n_days": float(n)}
    values = both.to_numpy()
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_days)
    starts = rng.integers(0, n, size=(draws, n_blocks))
    index = ((starts[:, :, None] + np.arange(block_days)[None, None, :]) % n).reshape(draws, -1)[:, :n]
    sample = values[index]  # tirages x jours x 2
    mean, std = sample.mean(axis=1), sample.std(axis=1, ddof=1)
    sharpe = np.where(std > 0, mean / np.where(std > 0, std, 1.0), np.nan) * math.sqrt(DAYS_PER_YEAR)
    difference = sharpe[:, 0] - sharpe[:, 1]
    observed = performance(both["a"])["sharpe"] - performance(both["b"])["sharpe"]
    return {
        "probability": float(np.nanmean(difference > 0)),
        "difference": float(observed),
        "low": float(np.nanquantile(difference, 0.05)),
        "high": float(np.nanquantile(difference, 0.95)),
        "n_days": float(n),
    }


def tail_risk(net: pd.Series, n_days: int = 5) -> dict[str, float]:
    """Ce qui peut mal tourner : pires périodes, asymétrie, et dépendance à quelques journées.

    * pire jour, pire semaine (7 jours glissants), pire mois (30 jours glissants), en rendement composé ;
    * `skew` : asymétrie des rendements journaliers. Négative = les mauvaises surprises sont plus
      violentes que les bonnes ;
    * Sharpe sans les `n_days` meilleures journées, puis sans les `n_days` pires.
    """
    r = net.dropna()
    if len(r) < 2 * n_days + 2:
        return {}
    growth = np.log1p(r.clip(lower=-0.999999))
    worst = lambda window: float(np.expm1(growth.rolling(window).sum().min()))  # noqa: E731
    ordered = r.sort_values()
    return {
        "worst_day": float(r.min()),
        "worst_day_date": r.idxmin().date().isoformat(),
        "worst_week": worst(7),
        "worst_month": worst(30),
        "skew": float(r.skew()),
        "sharpe": performance(r)["sharpe"],
        "sharpe_without_best": performance(ordered.iloc[:-n_days])["sharpe"],
        "sharpe_without_worst": performance(ordered.iloc[n_days:])["sharpe"],
    }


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
