from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

from config import THRESHOLDS

def evaluate_model(y_true, y_pred, y_probs, problem_type: str) -> dict:
    metrics = {}
    if problem_type == "Classification":
        # Handle multi-class gracefully for simple metrics
        avg_mode = 'macro' if len(np.unique(y_true)) > 2 else 'binary'
        
        metrics['Accuracy'] = accuracy_score(y_true, y_pred)
        
        try:
            metrics['Precision'] = precision_score(y_true, y_pred, average=avg_mode, zero_division=0)
            metrics['Recall'] = recall_score(y_true, y_pred, average=avg_mode, zero_division=0)
            metrics['F1'] = f1_score(y_true, y_pred, average=avg_mode, zero_division=0)
        except Exception:
            pass

        if y_probs is not None:
            try:
                metrics['ROC-AUC'] = roc_auc_score(y_true, y_probs)
            except Exception:
                pass
    else:
        metrics['MAE'] = mean_absolute_error(y_true, y_pred)
        metrics['RMSE'] = mean_squared_error(y_true, y_pred) ** 0.5
        metrics['R2'] = r2_score(y_true, y_pred)
        
    return metrics

def generate_evaluation_signals(models_dict: dict, dummy_name: str, problem_type: str) -> list[str]:
    """Generate passive observation signals from model performance comparisons."""
    signals = []
    if not models_dict:
        return signals
        
    main_metric = 'Accuracy' if problem_type == 'Classification' else 'R2'
    
    # Needs to extract test scores for main metric
    test_scores = {}
    train_scores = {}
    for name, data in models_dict.items():
        if main_metric in data['test_metrics'] and main_metric in data['train_metrics']:
            test_scores[name] = data['test_metrics'][main_metric]
            train_scores[name] = data['train_metrics'][main_metric]
            
    if not test_scores:
        return signals

    dummy_score = test_scores.get(dummy_name, None)
    
    # Gap (overfitting) check
    max_gap = 0
    max_gap_model = ""
    for name in test_scores.keys():
        if problem_type == "Classification":
            gap = train_scores[name] - test_scores[name]
        else:
            # For regression, R2 is higher is better, MAE/RMSE lower is better. We use R2 here.
            gap = train_scores[name] - test_scores[name]
            
        if gap > max_gap:
            max_gap = gap
            max_gap_model = name
            
    if max_gap > THRESHOLDS["train_test_gap"]:
        signals.append(f"Observation: Large train-test gap detected in {max_gap_model} ({max_gap:.2f}). Model may be overfitting.")

    # All models similar check
    if len(test_scores) > 1:
        score_vals = list(test_scores.values())
        if (max(score_vals) - min(score_vals)) < THRESHOLDS["models_similar_range"]:
            signals.append("Observation: Models perform similarly. Feature quality may be the limiting factor.")
            
    # Barely beats dummy
    if dummy_score is not None:
        best_model = max(test_scores, key=test_scores.get)
        if best_model != dummy_name:
            improvement = test_scores[best_model] - dummy_score
            if improvement > 0 and improvement < THRESHOLDS["barely_beats_dummy"]:
                signals.append(f"Observation: Best model ({best_model}) barely beats Dummy ({improvement:.3f} diff). Review data quality and feature engineering.")
                
    # Low minority recall
    if problem_type == "Classification":
        min_recall = 1.0
        min_recall_model = ""
        for name, data in models_dict.items():
            r = data['test_metrics'].get('Recall', 1.0)
            if r < min_recall:
                min_recall = r
                min_recall_model = name
        if min_recall < THRESHOLDS["low_minority_recall"]:
            signals.append(f"Observation: Minority class recall is very low in {min_recall_model} (Recall={min_recall:.2f}). Check class distribution.")
            
    return signals

def generate_model_recommendation(models_dict: dict, dummy_name: str, problem_type: str) -> dict:
    """Recommend a model using score, baseline lift, and train-test gap."""
    if not models_dict:
        return {"model": None, "reason": "No trained models are available.", "warnings": []}

    main_metric = "Accuracy" if problem_type == "Classification" else "R2"
    best_name = max(
        models_dict,
        key=lambda name: models_dict[name]["test_metrics"].get(main_metric, float("-inf"))
    )
    best_data = models_dict[best_name]
    best_test = best_data["test_metrics"].get(main_metric, 0)
    best_train = best_data["train_metrics"].get(main_metric, 0)
    train_test_gap = best_train - best_test

    dummy_score = None
    if dummy_name in models_dict:
        dummy_score = models_dict[dummy_name]["test_metrics"].get(main_metric)

    warnings = []
    if train_test_gap > THRESHOLDS["train_test_gap"]:
        warnings.append(f"Train-test gap is {train_test_gap:.3f}, so monitor possible overfitting.")

    baseline_sentence = "A Dummy baseline was not available for comparison."
    if dummy_score is not None:
        improvement = best_test - dummy_score
        baseline_sentence = f"It improves over the Dummy baseline by {improvement:.3f} {main_metric}."
        if improvement < THRESHOLDS["barely_beats_dummy"]:
            warnings.append("Improvement over the Dummy baseline is small, so feature quality may be limiting performance.")

    tuning_sentence = "It is a tuned Optuna model." if best_data.get("is_tuned") else "It is the strongest baseline model from the current run."
    reason = (
        f"{best_name} is recommended because it has the highest test {main_metric} "
        f"({best_test:.4f}) among the trained models. {baseline_sentence} "
        f"The train score is {best_train:.4f}, giving a train-test gap of {train_test_gap:.4f}. "
        f"{tuning_sentence}"
    )

    return {
        "model": best_name,
        "metric": main_metric,
        "test_score": best_test,
        "train_score": best_train,
        "train_test_gap": train_test_gap,
        "dummy_score": dummy_score,
        "reason": reason,
        "warnings": warnings,
    }
