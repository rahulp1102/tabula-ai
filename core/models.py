from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, AdaBoostClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import PowerTransformer
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.metrics import accuracy_score, r2_score
import sklearn
import optuna
import traceback
import numpy as np

from config import N_ITER_SEARCH, CV_FOLDS, RANDOM_STATE
optuna.logging.set_verbosity(optuna.logging.WARNING)
from utils.timer import timer
from core.evaluation import evaluate_model

def wrap_regression_target(model, target_transform: str = "None"):
    """Wrap regression estimators so predictions are returned on the original target scale."""
    if target_transform in (None, "None"):
        return model

    if target_transform == "Log Transform":
        return TransformedTargetRegressor(
            regressor=model,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )

    if target_transform == "Yeo-Johnson":
        return TransformedTargetRegressor(
            regressor=model,
            transformer=PowerTransformer(method="yeo-johnson"),
        )

    return model

def get_baseline_models(problem_type: str) -> dict:
    if problem_type == "Classification":
        return {
            "Dummy": DummyClassifier(strategy="prior"),
            "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
            "XGBoost": XGBClassifier(random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss'),
            "SVM": SVC(probability=True, random_state=RANDOM_STATE),
            "KNN": KNeighborsClassifier(),
            "Naive Bayes": GaussianNB(),
            "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE)
        }
    else:
        return {
            "Dummy": DummyRegressor(strategy="mean"),
            "Ridge Regression": Ridge(random_state=RANDOM_STATE),
            "Lasso": Lasso(random_state=RANDOM_STATE),
            "ElasticNet": ElasticNet(random_state=RANDOM_STATE),
            "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "Random Forest Regressor": RandomForestRegressor(random_state=RANDOM_STATE),
            "XGBoost Regressor": XGBRegressor(random_state=RANDOM_STATE),
            "SVR": SVR(),
            "KNN Regressor": KNeighborsRegressor(),
            "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=RANDOM_STATE)
        }

def train_baseline_models(models: dict, X_train, y_train, X_test, y_test, problem_type: str, target_transform: str = "None"):
    """Train multiple models robustly using try/except blocks to prevent pipeline failure."""
    results = {}
    
    for name, model in models.items():
        try:
            if problem_type == "Regression" and target_transform == "Log Transform" and y_train.min() <= -1:
                raise ValueError("Log target transform requires all target values to be greater than -1.")

            if problem_type == "Regression":
                model = wrap_regression_target(model, target_transform)

            with timer() as get_time:
                model.fit(X_train, y_train)
                
            train_time = get_time()
            
            # Predict
            train_preds = model.predict(X_train)
            test_preds = model.predict(X_test)
            
            # Sub-predict logic for probabilities (classification only)
            train_probs = None
            test_probs = None
            if problem_type == "Classification" and hasattr(model, "predict_proba"):
                try:
                    train_probs = model.predict_proba(X_train)
                    if train_probs.shape[1] == 2:
                        train_probs = train_probs[:, 1]
                        
                    test_probs = model.predict_proba(X_test)
                    if test_probs.shape[1] == 2:
                        test_probs = test_probs[:, 1]
                except Exception:
                    pass
            
            # Evaluate
            train_metrics = evaluate_model(y_train, train_preds, train_probs, problem_type)
            test_metrics = evaluate_model(y_test, test_preds, test_probs, problem_type)
            
            results[name] = {
                "status": "success",
                "model_obj": model,
                "predictions": test_preds,
                "probs": test_probs,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
                "train_time": train_time
            }
            
        except Exception as e:
            results[name] = {
                "status": "failed",
                "error": str(e),
                "trace": traceback.format_exc()
            }
            
    return results

from core.tuning_config import TUNING_UI_CONFIG

def suggest_params(trial, model_name, custom_ranges=None):
    if custom_ranges is None:
        custom_ranges = {}
        
    model_ranges = custom_ranges.get(model_name, {})
    config_params = TUNING_UI_CONFIG.get(model_name, [])
    
    # Helper to get the actual range to use
    def get_range(param_name, default_val):
        val = model_ranges.get(param_name)
        # If the user cleared the multiselect, it's an empty list. Fallback to default.
        if val is None or (isinstance(val, list) and len(val) == 0):
            return default_val
        return val

    def get_param_config(param_name):
        return next((p for p in config_params if p["name"] == param_name), {})

    def suggest_int_range(param_name, default_range, allow_none=False):
        range_value = get_range(param_name, {"range": default_range, "include_none": allow_none})
        if isinstance(range_value, dict):
            low, high = range_value.get("range", default_range)
            include_none = range_value.get("include_none", allow_none)
        else:
            low, high = range_value
            include_none = allow_none

        low, high = int(low), int(high)
        if include_none:
            return trial.suggest_categorical(param_name, [None] + list(range(low, high + 1)))
        return trial.suggest_int(param_name, low, high)

    def suggest_float_range(param_name, default_range, log=False):
        low, high = get_range(param_name, default_range)
        return trial.suggest_float(param_name, float(low), float(high), log=log)

    params = {}
    
    if model_name == "Logistic Regression":
        # Get defaults from config
        c_def = next((p["default"] for p in config_params if p["name"] == "C"), (1e-3, 1e3))
        c_range = get_range("C", c_def)
        params["C"] = trial.suggest_float("C", c_range[0], c_range[1], log=True)
        params["penalty"] = trial.suggest_categorical("penalty", ["l2", None])
        
    elif model_name in ["Decision Tree", "Decision Tree Regressor"]:
        d_cfg = get_param_config("max_depth")
        params["max_depth"] = suggest_int_range("max_depth", d_cfg.get("default", (2, 30)), allow_none=d_cfg.get("allow_none", True))
        params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)
        
    elif model_name in ["Random Forest", "Random Forest Regressor"]:
        n_cfg = get_param_config("n_estimators")
        d_cfg = get_param_config("max_depth")
        params["n_estimators"] = suggest_int_range("n_estimators", n_cfg.get("default", (50, 300)))
        params["max_depth"] = suggest_int_range("max_depth", d_cfg.get("default", (2, 30)), allow_none=d_cfg.get("allow_none", True))
        params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)
        
    elif model_name in ["XGBoost", "XGBoost Regressor"]:
        n_cfg = get_param_config("n_estimators")
        d_cfg = get_param_config("max_depth")
        lr_cfg = get_param_config("learning_rate")
        
        params["n_estimators"] = suggest_int_range("n_estimators", n_cfg.get("default", (100, 500)))
        params["max_depth"] = suggest_int_range("max_depth", d_cfg.get("default", (3, 10)), allow_none=False)
        params["learning_rate"] = suggest_float_range("learning_rate", lr_cfg.get("default", (0.01, 0.3)), log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        
    elif model_name in ["Ridge Regression", "Lasso"]:
        a_def = next((p["default"] for p in config_params if p["name"] == "alpha"), (1e-3, 1e3))
        a_range = get_range("alpha", a_def)
        params["alpha"] = trial.suggest_float("alpha", a_range[0], a_range[1], log=True)
        
    elif model_name == "ElasticNet":
        a_def = next((p["default"] for p in config_params if p["name"] == "alpha"), (1e-3, 1e3))
        a_range = get_range("alpha", a_def)
        params["alpha"] = trial.suggest_float("alpha", a_range[0], a_range[1], log=True)
        params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.0, 1.0)
        
    elif model_name in ["SVM", "SVR"]:
        c_def = next((p["default"] for p in config_params if p["name"] == "C"), (1e-2, 1e2))
        c_range = get_range("C", c_def)
        params["C"] = trial.suggest_float("C", c_range[0], c_range[1], log=True)
        params["kernel"] = trial.suggest_categorical("kernel", ["linear", "rbf"])
        
    elif model_name in ["KNN", "KNN Regressor"]:
        params["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 20)
        params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        
    elif model_name == "AdaBoost":
        n_cfg = get_param_config("n_estimators")
        lr_cfg = get_param_config("learning_rate")
        params["n_estimators"] = suggest_int_range("n_estimators", n_cfg.get("default", (50, 300)))
        params["learning_rate"] = suggest_float_range("learning_rate", lr_cfg.get("default", (0.01, 1.0)), log=True)
        
    elif model_name == "Gradient Boosting Regressor":
        n_cfg = get_param_config("n_estimators")
        lr_cfg = get_param_config("learning_rate")
        d_cfg = get_param_config("max_depth")
        params["n_estimators"] = suggest_int_range("n_estimators", n_cfg.get("default", (100, 400)))
        params["learning_rate"] = suggest_float_range("learning_rate", lr_cfg.get("default", (0.01, 0.2)), log=True)
        params["max_depth"] = suggest_int_range("max_depth", d_cfg.get("default", (3, 10)), allow_none=False)
        
    return params

def tune_models(selected_models: list, baseline_models: dict, X_train, y_train, problem_type: str, n_trials=None, custom_ranges=None, target_transform: str = "None"):
    """Tune selected models using Optuna Bayesian Optimization."""
    tuned_results = {}
    
    scoring = 'accuracy' if problem_type == 'Classification' else 'r2'
    direction = 'maximize'
    
    if n_trials is None:
        n_trials = N_ITER_SEARCH
    
    for name in selected_models:
        if name in baseline_models:
            model_base = baseline_models[name]

            if problem_type == "Regression" and target_transform == "Log Transform" and y_train.min() <= -1:
                tuned_results[name] = {
                    "status": "failed",
                    "error": "Log target transform requires all target values to be greater than -1."
                }
                continue
            
            def objective(trial):
                params = suggest_params(trial, name, custom_ranges)
                model = sklearn.base.clone(model_base)
                model.set_params(**params)
                if problem_type == "Regression":
                    model = wrap_regression_target(model, target_transform)
                
                kf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE) if problem_type == 'Classification' else KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
                
                scores = []
                X_np = X_train.values if hasattr(X_train, 'values') else X_train
                y_np = y_train.values if hasattr(y_train, 'values') else y_train
                
                for step, (train_idx, val_idx) in enumerate(kf.split(X_np, y_np)):
                    X_tr, y_tr = X_np[train_idx], y_np[train_idx]
                    X_val, y_val = X_np[val_idx], y_np[val_idx]
                    
                    model.fit(X_tr, y_tr)
                    preds = model.predict(X_val)
                    
                    score = accuracy_score(y_val, preds) if problem_type == 'Classification' else r2_score(y_val, preds)
                    scores.append(score)
                    
                    trial.report(score, step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                        
                return sum(scores) / len(scores)
            
            try:
                with timer() as get_time:
                    study = optuna.create_study(
                        direction=direction, 
                        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0, interval_steps=1)
                    )
                    study.optimize(objective, n_trials=n_trials)
                
                # Refit the best estimator on the full training set
                best_model = sklearn.base.clone(model_base)
                best_model.set_params(**study.best_params)
                if problem_type == "Regression":
                    best_model = wrap_regression_target(best_model, target_transform)
                best_model.fit(X_train, y_train)
                
                train_time = get_time()
                
                tuned_results[name] = {
                    "status": "success",
                    "model_obj": best_model,
                    "best_params": study.best_params,
                    "train_time": train_time
                }
            except Exception as e:
                tuned_results[name] = {
                    "status": "failed",
                    "error": str(e)
                }
        else:
            tuned_results[name] = {"status": "failed", "error": "Model not available."}
            
    return tuned_results
