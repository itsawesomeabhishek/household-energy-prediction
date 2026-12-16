import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import CV_SPLITS, RANDOM_STATE
from src.features import BASELINE

BASELINE_NAME = "Naive (previous value)"


def log_target(model):
    """Fit on log1p(Wh) to tame the long right tail; predictions come back in Wh."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def model_candidates():
    """Each model with a small random-search space. Keys are prefixed for the wrapper."""
    inner = "regressor__"
    return {
        "Linear Regression": (
            log_target(make_pipeline(StandardScaler(), LinearRegression())),
            {},
        ),
        "Ridge": (
            log_target(make_pipeline(StandardScaler(), Ridge())),
            {f"{inner}ridge__alpha": loguniform(1e-2, 1e3)},
        ),
        "Random Forest": (
            log_target(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
            {
                f"{inner}n_estimators": randint(100, 250),
                f"{inner}max_depth": [10, 14, 18],
                f"{inner}min_samples_leaf": randint(3, 15),
                f"{inner}max_features": [0.3, 0.5, 0.7],
            },
        ),
        "Gradient Boosting": (
            log_target(GradientBoostingRegressor(random_state=RANDOM_STATE)),
            {
                f"{inner}n_estimators": randint(100, 250),
                f"{inner}learning_rate": loguniform(0.03, 0.2),
                f"{inner}max_depth": randint(2, 5),
                f"{inner}subsample": uniform(0.6, 0.4),
            },
        ),
        "XGBoost": (
            log_target(XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, tree_method="hist")),
            {
                f"{inner}n_estimators": randint(200, 600),
                f"{inner}learning_rate": loguniform(0.01, 0.2),
                f"{inner}max_depth": randint(3, 9),
                f"{inner}min_child_weight": randint(1, 10),
                f"{inner}subsample": uniform(0.6, 0.4),
                f"{inner}colsample_bytree": uniform(0.5, 0.5),
                f"{inner}reg_lambda": loguniform(0.1, 10),
            },
        ),
    }


def scores(actual, predicted):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "R2": float(r2_score(actual, predicted)),
        "MAPE": float(mean_absolute_percentage_error(actual, predicted)),
    }


def tune(model, space, features, target, n_iter):
    """Light random search scored by RMSE on forward-chaining time-series folds.

    TimeSeriesSplit always validates on rows that come after the rows it trains on.
    A model with no hyperparameters gets one "search" so its CV error is reported the
    same way.
    """
    search = RandomizedSearchCV(
        model,
        space or {"regressor__steps": [model.regressor.steps]},
        n_iter=n_iter if space else 1,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,  # candidates and folds run in parallel; each model uses one core
    )
    search.fit(features, target)
    return search


def train_and_compare(training, test, features, target_name, n_iter=8, verbose=True):
    """Tune every model on the training period, refit, and score it on the test period."""
    x_train, y_train = training[features], training[target_name]
    x_test, y_test = test[features], test[target_name]

    rows, cv_rows = [], []
    predictions = test[["date", target_name]].copy()
    fitted = {}

    baseline = test[BASELINE].to_numpy()
    predictions[BASELINE_NAME] = baseline
    rows.append({"model": BASELINE_NAME, "setting": "y(t) = y(t - 10 min)",
                 **scores(y_test, baseline), "cv_rmse": np.nan, "fit_seconds": 0.0})

    for name, (model, space) in model_candidates().items():
        started = time.perf_counter()
        search = tune(model, space, x_train, y_train, n_iter)
        elapsed = time.perf_counter() - started
        best = search.best_estimator_  # refitted on the whole training period
        predicted = best.predict(x_test)
        predictions[name] = predicted
        fitted[name] = best

        setting = {key.split("__")[-1]: value for key, value in search.best_params_.items()
                   if key != "regressor__steps"}
        setting_text = ", ".join(f"{key}={_short(value)}" for key, value in setting.items()) or "defaults"
        rows.append({"model": name, "setting": setting_text, **scores(y_test, predicted),
                     "cv_rmse": -search.best_score_, "fit_seconds": elapsed})
        results = pd.DataFrame(search.cv_results_)
        for _, result in results.iterrows():
            cv_rows.append({"model": name, "params": str(result["params"]),
                            "cv_rmse": -result["mean_test_score"],
                            "cv_rmse_std": result["std_test_score"]})
        if verbose:
            print(f"  {name:<18} CV RMSE {-search.best_score_:7.2f} | "
                  f"test RMSE {rows[-1]['RMSE']:7.2f} | {elapsed:5.1f}s")

    test_scores = pd.DataFrame(rows)
    return {
        "test_scores": test_scores,
        "cv_scores": pd.DataFrame(cv_rows),
        "test_predictions": predictions,
    }, fitted


def best_model_name(test_scores):
    """Choose by cross-validated RMSE on the training period, not by the test score."""
    candidates = test_scores.dropna(subset=["cv_rmse"])
    return candidates.loc[candidates["cv_rmse"].idxmin(), "model"]


def _short(value):
    if isinstance(value, float):
        return f"{value:.3g}"
    return value
