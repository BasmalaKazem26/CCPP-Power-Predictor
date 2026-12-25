"""Model building, evaluation, tuning and inference (no Streamlit dependency)."""
from __future__ import annotations

import io
from dataclasses import dataclass, replace

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .config import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE

Fitted = dict[str, tuple[Pipeline, list[str]]]


def build_models() -> dict[str, tuple[Pipeline, list[str]]]:
    """Same estimators / hyper-parameters as the notebook."""
    return {
        "Simple Linear Regression": (Pipeline([("m", LinearRegression())]), ["AT"]),
        "Multiple Linear Regression": (Pipeline([("m", LinearRegression())]), FEATURES),
        "Polynomial Regression": (
            Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("m", LinearRegression())]),
            FEATURES,
        ),
        "KNN Regressor": (
            Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=5))]),
            FEATURES,
        ),
        "Decision Tree Regressor": (
            Pipeline([("m", DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE))]),
            FEATURES,
        ),
        "SVR": (
            Pipeline([("sc", StandardScaler()), ("m", SVR(kernel="rbf", C=100, epsilon=0.1))]),
            FEATURES,
        ),
    }


TUNING_GRIDS: dict[str, dict[str, list]] = {
    "Polynomial Regression": {"poly__degree": [2, 3, 4]},
    "KNN Regressor": {"m__n_neighbors": [3, 5, 7, 9, 11, 15], "m__weights": ["uniform", "distance"]},
    "Decision Tree Regressor": {"m__max_depth": [6, 8, 10, 12, 15, None], "m__min_samples_leaf": [1, 3, 5]},
    "SVR": {"m__C": [30, 100, 300], "m__epsilon": [0.1, 0.5]},
}


@dataclass
class Artifacts:
    fitted: Fitted
    results: pd.DataFrame
    preds: dict[str, np.ndarray]
    resid: dict[str, np.ndarray]
    X_tr: pd.DataFrame
    X_te: pd.DataFrame
    y_tr: pd.Series
    y_te: pd.Series

    @property
    def best(self) -> pd.Series:
        return self.results.iloc[0]

    @property
    def names(self) -> list[str]:
        return self.results["Model"].tolist()


def _metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def train_all(df: pd.DataFrame) -> Artifacts:
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    art = Artifacts({}, pd.DataFrame(columns=["Model", "R2", "MAE", "RMSE"]), {}, {}, X_tr, X_te, y_tr, y_te)
    for name, (pipe, cols) in build_models().items():
        pipe.fit(X_tr[cols], y_tr)
        art = add_model(art, name, pipe, cols)
    return art


def add_model(art: Artifacts, name: str, pipe: Pipeline, cols: list[str]) -> Artifacts:
    """Return a new Artifacts with `pipe` evaluated on the held-out set (does not mutate `art`)."""
    p = pipe.predict(art.X_te[cols])
    row = pd.DataFrame([{"Model": name, **_metrics(art.y_te, p)}])
    results = pd.concat([art.results[art.results["Model"] != name], row], ignore_index=True)
    results = results.sort_values("R2", ascending=False).reset_index(drop=True)
    return replace(
        art,
        fitted={**art.fitted, name: (pipe, cols)},
        results=results,
        preds={**art.preds, name: p},
        resid={**art.resid, name: art.y_te.to_numpy() - p},
    )


def cross_validate(art: Artifacts, folds: int = 5) -> pd.DataFrame:
    rows = []
    for name, (pipe, cols) in build_models().items():
        s = cross_val_score(pipe, art.X_tr[cols], art.y_tr, cv=folds, scoring="r2")
        rows.append({"Model": name, "Mean CV R2": s.mean(), "Std CV R2": s.std()})
    return pd.DataFrame(rows).sort_values("Mean CV R2", ascending=False).reset_index(drop=True)


def feature_importance(art: Artifacts, name: str, repeats: int = 8) -> pd.DataFrame:
    pipe, cols = art.fitted[name]
    r = permutation_importance(pipe, art.X_te[cols], art.y_te, scoring="r2",
                               n_repeats=repeats, random_state=RANDOM_STATE)
    out = pd.DataFrame({"Feature": cols, "Importance": r.importances_mean, "Std": r.importances_std})
    return out.sort_values("Importance", ascending=False).reset_index(drop=True)


def tune(art: Artifacts, name: str, cv: int = 3) -> dict:
    base_pipe, cols = build_models()[name]
    gs = GridSearchCV(base_pipe, TUNING_GRIDS[name], cv=cv, scoring="r2", n_jobs=-1, refit=True)
    gs.fit(art.X_tr[cols], art.y_tr)
    cv_table = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    cv_table = cv_table.sort_values("mean_test_score", ascending=False).reset_index(drop=True)
    return {
        "name": name, "cols": cols, "estimator": gs.best_estimator_,
        "best_params": gs.best_params_, "best_cv_r2": float(gs.best_score_),
        "test": _metrics(art.y_te, gs.best_estimator_.predict(art.X_te[cols])),
        "cv_table": cv_table,
    }


def predict(art: Artifacts, name: str, X: pd.DataFrame) -> np.ndarray:
    pipe, cols = art.fitted[name]
    return pipe.predict(X[cols])


def predict_interval(art: Artifacts, name: str, X: pd.DataFrame, level: float = 0.90) -> pd.DataFrame:
    """Point prediction + empirical interval from held-out residual quantiles."""
    pred = predict(art, name, X)
    lo_q, hi_q = np.quantile(art.resid[name], [(1 - level) / 2, 1 - (1 - level) / 2])
    return pd.DataFrame({"PE_predicted": pred, "PE_lower": pred + lo_q, "PE_upper": pred + hi_q})


def export_model(art: Artifacts, name: str) -> bytes:
    pipe, cols = art.fitted[name]
    buf = io.BytesIO()
    metrics = art.results.set_index("Model").loc[name].to_dict()
    joblib.dump({"model": pipe, "features": cols, "target": TARGET, "test_metrics": metrics}, buf)
    return buf.getvalue()
