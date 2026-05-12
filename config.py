import numpy as np

# Model Registry
# Dummy models are included directly in the logic, but these are the main models.
MODEL_REGISTRY = {
    "classification": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ],
    "regression": [
        "Ridge Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ]
}


# Tuning configuration
N_ITER_SEARCH = 20
CV_FOLDS = 5
RANDOM_STATE = 42

# Signal Thresholds (for passive observations)
THRESHOLDS = {
    # If (train_metric - test_metric) > this, potential overfitting
    "train_test_gap": 0.05, 
    
    # If min class recall is below this (classification only)
    "low_minority_recall": 0.30,
    
    # If the range of metrics (max - min) across all models is less than this
    "models_similar_range": 0.01,
    
    # If (best_model_metric - dummy_metric) < this, barely beats baseline
    "barely_beats_dummy": 0.02
}
