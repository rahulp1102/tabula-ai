TUNING_UI_CONFIG = {
    "Random Forest": [
        {"name": "n_estimators", "friendly_name": "Number of Trees", "type": "int_range", "min": 10, "max": 800, "default": (50, 300), "help_text": "More trees improve stability but increase runtime."},
        {"name": "max_depth", "friendly_name": "Maximum Tree Depth", "type": "int_range", "min": 2, "max": 60, "default": (2, 30), "allow_none": True, "default_include_none": True, "help_text": "Controls model complexity. Include 'None' to let trees expand until other stopping rules apply."}
    ],
    "Random Forest Regressor": [
        {"name": "n_estimators", "friendly_name": "Number of Trees", "type": "int_range", "min": 10, "max": 800, "default": (50, 300), "help_text": "More trees improve stability but increase runtime."},
        {"name": "max_depth", "friendly_name": "Maximum Tree Depth", "type": "int_range", "min": 2, "max": 60, "default": (2, 30), "allow_none": True, "default_include_none": True, "help_text": "Controls model complexity. Include 'None' to let trees expand until other stopping rules apply."}
    ],
    "XGBoost": [
        {"name": "n_estimators", "friendly_name": "Number of Trees", "type": "int_range", "min": 50, "max": 1000, "default": (100, 500), "help_text": "More trees improve stability but increase runtime."},
        {"name": "max_depth", "friendly_name": "Maximum Tree Depth", "type": "int_range", "min": 2, "max": 15, "default": (3, 10), "allow_none": False, "help_text": "Controls model complexity and prevents overfitting."},
        {"name": "learning_rate", "friendly_name": "Learning Rate", "type": "float_log", "min": 0.001, "max": 0.5, "default": (0.01, 0.3), "help_text": "Smaller values learn slower but often yield better final performance."}
    ],
    "XGBoost Regressor": [
        {"name": "n_estimators", "friendly_name": "Number of Trees", "type": "int_range", "min": 50, "max": 1000, "default": (100, 500), "help_text": "More trees improve stability but increase runtime."},
        {"name": "max_depth", "friendly_name": "Maximum Tree Depth", "type": "int_range", "min": 2, "max": 15, "default": (3, 10), "allow_none": False, "help_text": "Controls model complexity and prevents overfitting."},
        {"name": "learning_rate", "friendly_name": "Learning Rate", "type": "float_log", "min": 0.001, "max": 0.5, "default": (0.01, 0.3), "help_text": "Smaller values learn slower but often yield better final performance."}
    ],
    "Decision Tree": [
        {"name": "max_depth", "friendly_name": "Maximum Tree Depth", "type": "int_range", "min": 2, "max": 60, "default": (2, 30), "allow_none": True, "default_include_none": True, "help_text": "Controls how deep the tree can grow. Include 'None' to allow unlimited depth."}
    ],
    "Decision Tree Regressor": [
        {"name": "max_depth", "friendly_name": "Maximum Tree Depth", "type": "int_range", "min": 2, "max": 60, "default": (2, 30), "allow_none": True, "default_include_none": True, "help_text": "Controls how deep the tree can grow. Include 'None' to allow unlimited depth."}
    ],
    "Gradient Boosting Regressor": [
        {"name": "n_estimators", "friendly_name": "Number of Trees", "type": "int_range", "min": 50, "max": 800, "default": (100, 400), "help_text": "More trees improve stability but increase runtime."},
        {"name": "learning_rate", "friendly_name": "Learning Rate", "type": "float_log", "min": 0.001, "max": 1.0, "default": (0.01, 0.2), "help_text": "Impacts how quickly the model updates its weights."},
        {"name": "max_depth", "friendly_name": "Maximum Tree Depth", "type": "int_range", "min": 2, "max": 15, "default": (3, 10), "allow_none": False, "help_text": "Limits the depth of the individual regression estimators."}
    ],
    "AdaBoost": [
        {"name": "n_estimators", "friendly_name": "Number of Estimators", "type": "int_range", "min": 50, "max": 800, "default": (50, 300), "help_text": "Number of weak learners to train iteratively."},
        {"name": "learning_rate", "friendly_name": "Learning Rate", "type": "float_log", "min": 0.001, "max": 1.0, "default": (0.01, 1.0), "help_text": "Weight applied to each estimator at each boosting iteration."}
    ],
    "Logistic Regression": [
        {"name": "C", "friendly_name": "Inverse Regularization Strength (C)", "type": "float_log", "min": 1e-4, "max": 1e4, "default": (1e-2, 1e2), "help_text": "Smaller values specify stronger regularization."}
    ],
    "Ridge Regression": [
        {"name": "alpha", "friendly_name": "Regularization Strength (Alpha)", "type": "float_log", "min": 1e-4, "max": 1e4, "default": (1e-2, 1e2), "help_text": "Higher values increase regularization, preventing overfitting."}
    ],
    "Lasso": [
        {"name": "alpha", "friendly_name": "Regularization Strength (Alpha)", "type": "float_log", "min": 1e-5, "max": 1e2, "default": (1e-4, 1.0), "help_text": "Higher values increase regularization and encourage sparsity (zero weights)."}
    ],
    "ElasticNet": [
        {"name": "alpha", "friendly_name": "Regularization Strength (Alpha)", "type": "float_log", "min": 1e-5, "max": 1e2, "default": (1e-4, 10.0), "help_text": "Higher values increase regularization."}
    ],
    "SVM": [
        {"name": "C", "friendly_name": "Regularization Parameter (C)", "type": "float_log", "min": 1e-3, "max": 1e3, "default": (1e-2, 1e2), "help_text": "Controls the trade-off between smooth decision boundary and classifying training points correctly."}
    ],
    "SVR": [
        {"name": "C", "friendly_name": "Regularization Parameter (C)", "type": "float_log", "min": 1e-3, "max": 1e3, "default": (1e-2, 1e2), "help_text": "Controls the penalty for error."}
    ]
}
