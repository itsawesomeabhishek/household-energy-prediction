"""Run the full pipeline: load, explore, engineer features, compare models, explain.

    python main.py            # full run with RandomizedSearchCV (a few minutes)
    python main.py --quick    # fewer search iterations, for a fast check
"""

import json
import sys
from datetime import datetime, timezone

import joblib

from src import charts
from src.config import BEST_MODEL, MODEL_CARD, MODELS, REPORTS, TARGET, TIME
from src.data import load_data
from src.explain import feature_importance, plot_shap, shap_explanation, shap_ranking
from src.features import FEATURES, build_features, time_split
from src.models import BASELINE_NAME, best_model_name, train_and_compare


def explore(data):
    charts.plot_target_distribution(data, REPORTS)
    charts.plot_time_patterns(data, REPORTS)
    charts.plot_correlations(data, REPORTS)
    charts.plot_outliers(data, REPORTS)


def save_model(model, name, training, test, test_scores):
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, BEST_MODEL, compress=3)
    row = test_scores.set_index("model").loc[name]
    baseline = test_scores.set_index("model").loc[BASELINE_NAME]
    card = {
        "model": name,
        "setting": row["setting"],
        "target": f"{TARGET} (Wh per 10 minutes), fitted on log1p and returned in Wh",
        "features": FEATURES,
        "training_period": [str(training[TIME].min()), str(training[TIME].max())],
        "test_period": [str(test[TIME].min()), str(test[TIME].max())],
        "test_scores": {metric: float(row[metric]) for metric in ["RMSE", "MAE", "R2", "MAPE"]},
        "baseline_scores": {metric: float(baseline[metric]) for metric in ["RMSE", "MAE", "R2", "MAPE"]},
        # Typical values and ranges for the Streamlit inputs come from training rows only.
        "feature_median": training[FEATURES].median().to_dict(),
        "feature_min": training[FEATURES].min().to_dict(),
        "feature_max": training[FEATURES].max().to_dict(),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    MODEL_CARD.write_text(json.dumps(card, indent=2, default=float), encoding="utf-8")


def main(quick=False):
    data = load_data()
    print(f"Read {len(data):,} rows from {data[TIME].min()} to {data[TIME].max()}.")
    REPORTS.mkdir(exist_ok=True)
    explore(data)

    frame = build_features(data)
    training, test = time_split(frame)
    print(f"Features: {len(FEATURES)} | rows after 24 h lag warm-up: {len(frame):,}")
    print(f"Training: {len(training):,} rows to {training[TIME].max()} | "
          f"Test: {len(test):,} rows from {test[TIME].min()}")
    charts.plot_time_split(training, test, REPORTS)

    print("Tuning with RandomizedSearchCV over 5 TimeSeriesSplit folds:")
    tables, fitted = train_and_compare(training, test, FEATURES, TARGET, n_iter=3 if quick else 8)
    best = best_model_name(tables["test_scores"])
    model = fitted[best]
    save_model(model, best, training, test, tables["test_scores"])

    charts.plot_model_comparison(tables["test_scores"], best, REPORTS)
    charts.plot_actual_vs_predicted(tables["test_predictions"], best, REPORTS)
    charts.plot_residuals(tables["test_predictions"], best, REPORTS)

    importance = feature_importance(model, FEATURES)
    charts.plot_feature_importance(importance, best, REPORTS)
    explanation = shap_explanation(model, test, FEATURES)
    plot_shap(explanation, best, REPORTS)
    tables["feature_importance"] = importance
    tables["shap_importance"] = shap_ranking(explanation)

    for name, table in tables.items():
        table.to_csv(REPORTS / f"{name}.csv", index=False, float_format="%.6f")

    print()
    print(tables["test_scores"].drop(columns=["setting"]).round(3).to_string(index=False))
    print(f"\nBest model (lowest CV RMSE): {best}. Saved to {BEST_MODEL.relative_to(BEST_MODEL.parents[1])}.")
    print("Top drivers by mean |SHAP|:", ", ".join(tables["shap_importance"]["feature"].head(10)))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
