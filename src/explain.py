import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline

from src.charts import save
from src.config import RANDOM_STATE


def inner_model(model):
    """Unwrap TransformedTargetRegressor (and a pipeline) to reach the fitted estimator."""
    estimator = getattr(model, "regressor_", model)
    if isinstance(estimator, Pipeline):
        return estimator, estimator.steps[-1][1]
    return None, estimator


def feature_importance(model, features):
    pipeline, estimator = inner_model(model)
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:  # linear model: absolute standardized coefficient
        values = np.abs(estimator.coef_)
    table = pd.DataFrame({"feature": features, "importance": values / values.sum()})
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def _tree_shap(estimator, chunk):
    return shap.TreeExplainer(estimator).shap_values(chunk)


def shap_explanation(model, frame, features, sample=1000):
    """SHAP values for the best model on a random sample of test rows.

    The models learn log(1 + Wh), so SHAP values add up to the log-scale prediction.
    A positive value means the feature pushed predicted energy use up. Exact tree SHAP
    on a deep forest is slow, so the rows are split across CPU cores.
    """
    rows = frame[features].sample(min(sample, len(frame)), random_state=RANDOM_STATE)
    pipeline, estimator = inner_model(model)
    if pipeline is None:
        chunks = np.array_split(rows, min(16, len(rows)))
        parts = Parallel(n_jobs=-1)(delayed(_tree_shap)(estimator, chunk) for chunk in chunks)
        base = float(np.ravel(shap.TreeExplainer(estimator).expected_value)[0])
        explanation = shap.Explanation(values=np.vstack(parts), base_values=np.full(len(rows), base),
                                       data=rows.to_numpy(), feature_names=list(features))
    else:  # scaled linear model
        scaled = pd.DataFrame(pipeline[:-1].transform(rows), columns=features, index=rows.index)
        explanation = shap.LinearExplainer(estimator, scaled)(scaled)
        explanation.data = rows.to_numpy()
        explanation.feature_names = list(features)
    return explanation


def shap_ranking(explanation):
    values = np.abs(explanation.values).mean(axis=0)
    table = pd.DataFrame({"feature": explanation.feature_names, "mean_abs_shap": values})
    table = table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    # Direction: correlation between a feature's value and its SHAP contribution.
    data = pd.DataFrame(explanation.data, columns=explanation.feature_names)
    shap_frame = pd.DataFrame(explanation.values, columns=explanation.feature_names)
    direction = {name: np.corrcoef(data[name], shap_frame[name])[0, 1]
                 if data[name].std() > 0 else 0.0 for name in explanation.feature_names}
    table["value_shap_correlation"] = table["feature"].map(direction)
    return table


def plot_shap(explanation, best, folder, top=15):
    plt.figure()
    shap.summary_plot(explanation, max_display=top, show=False, plot_size=(8.4, 5.6))
    figure = plt.gcf()
    figure.suptitle(f"{best}: SHAP summary on {len(explanation.values):,} test intervals (log-Wh scale)",
                    fontsize=11, fontweight="bold")
    figure.tight_layout()
    save(figure, folder, "11_shap_summary")

    plt.figure()
    shap.plots.bar(explanation, max_display=top, show=False)
    figure = plt.gcf()
    figure.set_size_inches(8.4, 5.2)
    figure.suptitle(f"{best}: mean |SHAP| per feature", fontsize=11, fontweight="bold")
    figure.tight_layout()
    save(figure, folder, "12_shap_importance")
