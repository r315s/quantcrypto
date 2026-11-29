"""Les deux familles de modèles de la phase 4 : régression ridge et LightGBM.

Chaque estimateur expose la même chose :

  * `grid` : sa petite grille de réglages, rangée DU PLUS RÉGULARISÉ AU MOINS RÉGULARISÉ. À
    égalité de résultat en validation, c'est le premier de la liste qui est retenu : dans le
    doute, le modèle le plus prudent ;
  * `validate` : pour chaque réglage, les prévisions sur un jeu de validation après
    entraînement sur un autre jeu ;
  * `fit`, `predict`, `importance`.

« Régulariser », c'est brider le modèle pour qu'il n'apprenne pas le bruit par cœur. Avec des
rendements de crypto, presque tout est du bruit : un modèle libre de ses mouvements trouve
toujours de belles régularités dans le passé, qui ne se répètent pas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcrypto.config import ModelConfig


@dataclass(frozen=True)
class RidgeModel:
    coefficients: np.ndarray
    intercept: float


class Ridge:
    """Régression linéaire pénalisée : une somme pondérée des features, aux poids rétrécis vers zéro.

    On minimise la moyenne des erreurs au carré, plus `penalty` fois la somme des carrés des
    poids. Plus `penalty` est grand, plus les poids sont petits et le modèle prudent.
    """

    name = "ridge"

    def __init__(self, mcfg: ModelConfig) -> None:
        self.grid = [{"penalty": value} for value in sorted(mcfg.ridge_lambdas, reverse=True)]

    def fit(self, x: np.ndarray, y: np.ndarray, params: dict, columns: list[str] | None = None) -> RidgeModel:
        mean_x, mean_y = x.mean(axis=0), float(y.mean())
        centered = x - mean_x
        gram = centered.T @ centered / len(x) + params["penalty"] * np.eye(x.shape[1])
        coefficients = np.linalg.solve(gram, centered.T @ (y - mean_y) / len(x))
        return RidgeModel(coefficients, mean_y - float(mean_x @ coefficients))

    def predict(self, model: RidgeModel, x: np.ndarray) -> np.ndarray:
        return x @ model.coefficients + model.intercept

    def validate(self, x: np.ndarray, y: np.ndarray, x_validation: np.ndarray, columns: list[str]) -> list[np.ndarray]:
        return [self.predict(self.fit(x, y, params), x_validation) for params in self.grid]

    def importance(self, model: RidgeModel, columns: list[str]) -> pd.Series:
        """Les poids eux-mêmes, avec leur signe : positif = la feature tire la prévision vers le haut."""
        return pd.Series(model.coefficients, index=columns)


class LightGBM:
    """Forêt d'arbres de décision construits l'un après l'autre, chacun corrigeant les précédents.

    Contrairement à la ridge, elle peut capter des effets non linéaires (« le momentum compte
    seulement quand le volume s'emballe »). C'est aussi ce qui la rend dangereuse sur des données
    bruitées. D'où des arbres peu profonds, des feuilles larges, une forte pénalité, et à chaque
    arbre un tirage partiel des lignes et des features.
    """

    name = "lgbm"

    def __init__(self, mcfg: ModelConfig, seed: int) -> None:
        self.mcfg, self.seed = mcfg, seed
        # Du plus régularisé au moins régularisé : grandes feuilles d'abord, peu d'arbres d'abord.
        self.grid = [
            {"min_data_in_leaf": leaf, "n_estimators": trees}
            for leaf in sorted(mcfg.lgbm_min_data_in_leaf, reverse=True)
            for trees in sorted(mcfg.lgbm_n_estimators)
        ]

    def _params(self, min_data_in_leaf: int) -> dict:
        m = self.mcfg
        return {
            "objective": "regression",
            "learning_rate": m.lgbm_learning_rate,
            "max_depth": m.lgbm_max_depth,
            "num_leaves": m.lgbm_num_leaves,
            "min_data_in_leaf": int(min_data_in_leaf),
            "feature_fraction": m.lgbm_feature_fraction,
            "bagging_fraction": m.lgbm_bagging_fraction,
            "bagging_freq": 1,
            "lambda_l2": m.lgbm_lambda_l2,
            "seed": self.seed,
            "deterministic": True,  # mêmes données, même graine : même modèle
            "force_row_wise": True,
            "num_threads": m.lgbm_num_threads,
            "verbosity": -1,
        }

    def _train(self, x: np.ndarray, y: np.ndarray, min_data_in_leaf: int, n_estimators: int, columns: list[str] | None):
        import lightgbm as lgb

        data = lgb.Dataset(x, label=y, feature_name=list(columns) if columns is not None else "auto", free_raw_data=False)
        return lgb.train(self._params(min_data_in_leaf), data, num_boost_round=int(n_estimators))

    def fit(self, x: np.ndarray, y: np.ndarray, params: dict, columns: list[str] | None = None):
        return self._train(x, y, params["min_data_in_leaf"], params["n_estimators"], columns)

    def predict(self, model, x: np.ndarray) -> np.ndarray:
        return model.predict(x)

    def validate(self, x: np.ndarray, y: np.ndarray, x_validation: np.ndarray, columns: list[str]) -> list[np.ndarray]:
        """Un seul entraînement par taille de feuille : la forêt de 150 arbres contient celle de 50 (ses 50 premiers)."""
        most = max(params["n_estimators"] for params in self.grid)
        forests = {leaf: self._train(x, y, leaf, most, columns) for leaf in {params["min_data_in_leaf"] for params in self.grid}}
        return [
            forests[params["min_data_in_leaf"]].predict(x_validation, num_iteration=params["n_estimators"]) for params in self.grid
        ]

    def importance(self, model, columns: list[str]) -> pd.Series:
        """Part de chaque feature dans la réduction d'erreur obtenue par les arbres (total : 1)."""
        gain = pd.Series(model.feature_importance(importance_type="gain"), index=columns, dtype=float)
        total = gain.sum()
        return gain / total if total > 0 else gain
