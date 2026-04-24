"""
BLI Project - Model Training
=============================
Trains a Random Forest classifier to predict BLI (Bathroom Line Index) score.

The target variable (bli_label) is derived from setlist_freq:
  - Songs with setlist_freq > 0 are labeled 0 (likely to be played = audience stays)
  - Songs with setlist_freq == 0 are labeled 1 (unlikely to be played = BLI risk)

This is a binary classification problem:
  0 = Low BLI risk  (song gets played live, audience stays)
  1 = High BLI risk (song rarely/never played live, audience may leave)

Input:  data/merged_features.csv
Output: model/model.pkl
        model/feature_importance.csv
        model/cv_results.csv

Usage:
    python train.py

Requirements:
    pip install scikit-learn pandas numpy
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

INPUT_PATH       = "data/merged_features.csv"
MODEL_DIR        = "model"
MODEL_PATH       = "model/model.pkl"
IMPORTANCE_PATH  = "model/feature_importance.csv"
CV_RESULTS_PATH  = "model/cv_results.csv"

# Audio features used as model inputs
# These are all normalized to [0, 1] except loudness/tempo/key (normalized in collector)
FEATURE_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "key",
    "mode",
    "popularity",
      # Reddit NLP features
    "vader_compound_mean",
    "mention_count",
    "positive_ratio",
    "negative_ratio",
]

# Cross-validation settings
CV_FOLDS   = 5      # number of folds -- 5 is standard for datasets this size
RANDOM_STATE = 42   # fixed seed for reproducibility across machines

# Random Forest hyperparameters
RF_PARAMS = {
    "n_estimators":  100,   # number of trees
    "max_depth":     5,     # limit depth to avoid overfitting on small dataset
    "min_samples_leaf": 3,  # require at least 3 samples per leaf
    "random_state":  RANDOM_STATE,
    "class_weight":  "balanced",  # compensate for imbalanced labels (110 vs 34)
}


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # --- Load ---
    print("=== BLI Model Training ===\n")
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} rows from {INPUT_PATH}")

    # --- Create binary label ---
    # setlist_freq > 0 means the song appears in recorded setlists (played live)
    # setlist_freq == 0 means no setlist evidence (likely not played live = BLI risk)
    df["bli_label"] = (df["setlist_freq"] == 0).astype(int)
    print(f"\nLabel distribution:")
    print(f"  0 (low BLI risk  - played live): {(df['bli_label'] == 0).sum()}")
    print(f"  1 (high BLI risk - not played):  {(df['bli_label'] == 1).sum()}")

    # --- Features and labels ---
    X = df[FEATURE_COLS].copy()
    y = df["bli_label"].copy()

    # Sanity check for missing values
    if X.isnull().any().any():
        print("\n[WARN] Missing values found -- filling with column median")
        X = X.fillna(X.median())

    print(f"\nFeature matrix: {X.shape}")
    print(f"Features used: {FEATURE_COLS}")

    # --- Cross-validation ---
    # StratifiedKFold preserves label proportions in each fold
    # This is important since our labels are imbalanced (110 vs 34)
    print(f"\nRunning {CV_FOLDS}-fold stratified cross-validation...")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    model = RandomForestClassifier(**RF_PARAMS)

    cv_results = cross_validate(
        model, X, y,
        cv=cv,
        scoring=["accuracy", "f1_weighted", "roc_auc"],
        return_train_score=True,
    )

    # Print CV results
    print(f"\nCross-validation results ({CV_FOLDS} folds):")
    for metric in ["test_accuracy", "test_f1_weighted", "test_roc_auc"]:
        scores = cv_results[metric]
        print(f"  {metric:25s}: {scores.mean():.3f} +/- {scores.std():.3f}")

    # Save CV results to CSV for reporting
    cv_df = pd.DataFrame({
        "fold":           range(1, CV_FOLDS + 1),
        "train_accuracy": cv_results["train_accuracy"],
        "test_accuracy":  cv_results["test_accuracy"],
        "test_f1":        cv_results["test_f1_weighted"],
        "test_roc_auc":   cv_results["test_roc_auc"],
    })
    cv_df.to_csv(CV_RESULTS_PATH, index=False)
    print(f"\nCV results saved to {CV_RESULTS_PATH}")

    # --- Train final model on all data ---
    # We train on the full dataset after CV to get the best possible model
    print("\nTraining final model on full dataset...")
    model.fit(X, y)

    # --- Feature importance ---
    importance_df = pd.DataFrame({
        "feature":   FEATURE_COLS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    importance_df.to_csv(IMPORTANCE_PATH, index=False)
    print(f"\nFeature importances:")
    print(importance_df.to_string(index=False))

    # --- Save model ---
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {MODEL_PATH}")

    # --- Final report on full training set ---
    y_pred = model.predict(X)
    print(f"\nClassification report (training set -- for reference only):")
    print(classification_report(y, y_pred, target_names=["Low BLI", "High BLI"]))

    print("=== Training complete ===")


if __name__ == "__main__":
    main()
