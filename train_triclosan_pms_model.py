from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneOut, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "triclosan_pms_experimental_data.csv"
FEATURES = ["pH", "Catalyst_dose_g_L", "Initial_TCS_ug_L", "PMS_concentration_uM"]
TARGET = "Actual_TCS_removal_pct"
ALPHAS = [0.001, 0.01, 0.1, 1.0]

def make_model():
    return Pipeline([
        ("polynomial_features", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge_regression", Ridge()),
    ])

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    if len(data) != 30:
        raise ValueError(f"Expected 30 experimental rows, found {len(data)}.")
    if data[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing input/target values found.")
    X = data[FEATURES].to_numpy(float)
    y = data[TARGET].to_numpy(float)

    # Nested leave-one-out validation; each test run is excluded from alpha tuning.
    oof, alphas = [], []
    for train_idx, test_idx in LeaveOneOut().split(X):
        search = GridSearchCV(
            make_model(),
            {"ridge_regression__alpha": ALPHAS},
            scoring="neg_mean_absolute_error",
            cv=KFold(n_splits=4, shuffle=True, random_state=123),
            n_jobs=1,
        )
        search.fit(X[train_idx], y[train_idx])
        oof.append(float(search.predict(X[test_idx])[0]))
        alphas.append(float(search.best_params_["ridge_regression__alpha"]))

    oof = np.asarray(oof)
    mae = float(mean_absolute_error(y, oof))
    rmse = float(mean_squared_error(y, oof) ** 0.5)
    r2 = float(r2_score(y, oof))

    output = data[["Run"]].copy()
    output["Actual_removal_pct"] = y
    output["Nested_LOOCV_predicted_pct"] = oof
    output["Absolute_error_percentage_points"] = np.abs(y - oof)
    output["Residual_actual_minus_predicted"] = y - oof
    output.to_csv(HERE / "nested_LOOCV_predictions.csv", index=False)

    final_search = GridSearchCV(
        make_model(),
        {"ridge_regression__alpha": ALPHAS},
        scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=1,
    )
    final_search.fit(X, y)
    joblib.dump(final_search.best_estimator_, HERE / "triclosan_pms_ridge_model.joblib")

    metrics = {
        "model": "Quadratic Polynomial Ridge Regression",
        "n_experimental_runs": len(data),
        "validation": "Nested leave-one-out CV with inner 4-fold alpha selection",
        "MAE_percentage_points": mae,
        "RMSE_percentage_points": rmse,
        "R2": r2,
        "final_alpha": float(final_search.best_params_["ridge_regression__alpha"]),
        "source": "Ebrahimi et al. (2025), Supplementary Table S4, actual response column only",
        "source_doi": "https://doi.org/10.1016/j.eti.2025.104360",
        "scope_warning": "Internal interpolation in one study; not external validation."
    }
    (HERE / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(HERE / "model_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y, oof)
    lo, hi = min(y.min(), oof.min()) - 2, max(y.max(), oof.max()) + 2
    ax.plot([lo, hi], [lo, hi], "--")
    ax.set_xlabel("Actual TCS removal (%)")
    ax.set_ylabel("Nested LOOCV predicted TCS removal (%)")
    ax.set_title(f"Nested LOOCV: R²={r2:.3f}, MAE={mae:.2f} pp, RMSE={rmse:.2f} pp")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "actual_vs_nested_LOOCV.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(0, linestyle="--")
    ax.scatter(oof, y - oof)
    ax.set_xlabel("Nested LOOCV predicted TCS removal (%)")
    ax.set_ylabel("Residual (percentage points)")
    ax.set_title("Nested LOOCV residuals")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "nested_LOOCV_residuals.png", dpi=180)
    plt.close(fig)

    print("TRICLOSAN PMS ML MODEL — TRAINING COMPLETE")
    print(f"Rows: {len(data)}")
    print(f"Model: {metrics['model']}")
    print(f"Nested LOOCV MAE:  {mae:.3f} percentage points")
    print(f"Nested LOOCV RMSE: {rmse:.3f} percentage points")
    print(f"Nested LOOCV R²:   {r2:.3f}")
    print(f"Selected final alpha: {metrics['final_alpha']}")
    print("Saved triclosan_pms_ridge_model.joblib and validation outputs.")
    print("Caution: this is internal validation within one study only.")

if __name__ == "__main__":
    main()
