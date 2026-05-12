import streamlit as st

def init_state():
    """Initialize essential session state keys if they do not exist."""
    keys = [
        ("raw_df", None),
        ("target_col", None),
        ("problem_type", None),
        ("data_quality_report", None),
        ("flagged_columns", []),
        ("preprocessing_config", {}),
        ("is_preprocessing_skipped", False),
        ("fitted_preprocessor", None),
        ("X_train", None),
        ("X_test", None),
        ("y_train", None),
        ("y_test", None),
        ("models_stale", False),
        ("train_stale", False),
        ("trained_models", {}),
        ("experiment_log", []),
        ("run_counter", 1),
        ("user_observations", "")
    ]
    for key, val in keys:
        if key not in st.session_state:
            st.session_state[key] = val

def set_raw_data(df, target_col, problem_type, flagged_columns, data_quality_report=None):
    st.session_state.raw_df = df
    st.session_state.target_col = target_col
    st.session_state.problem_type = problem_type
    st.session_state.data_quality_report = data_quality_report
    st.session_state.flagged_columns = flagged_columns
    
    # New upload clears downstream
    reset_preprocessing_and_models()

def set_preprocessed_data(preprocessor, config, is_skipped, X_train, X_test, y_train, y_test):
    st.session_state.fitted_preprocessor = preprocessor
    st.session_state.preprocessing_config = config
    st.session_state.is_preprocessing_skipped = is_skipped
    st.session_state.X_train = X_train
    st.session_state.X_test = X_test
    st.session_state.y_train = y_train
    st.session_state.y_test = y_test
    
    # New preprocessing makes existing models stale
    st.session_state.models_stale = True

def add_trained_model(name, is_tuned, model_obj, predictions, train_metrics, test_metrics, train_time, best_params=None):
    key = name
    st.session_state.trained_models[key] = {
        "name": name,
        "is_tuned": is_tuned,
        "model": model_obj,
        "predictions": predictions,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "train_time": train_time,
        "best_params": best_params
    }
    st.session_state.models_stale = False

def clear_trained_models():
    st.session_state.trained_models = {}
    st.session_state.models_stale = False

def add_experiment_log(model_name, metric_name, train_metric, test_metric, train_time, user_obs):
    st.session_state.experiment_log.append({
        "Run": st.session_state.run_counter,
        "Problem Type": st.session_state.problem_type,
        "Model": model_name,
        "Primary Metric": metric_name,
        "Train Score": f"{train_metric:.4f}",
        "Test Score": f"{test_metric:.4f}",
        "Time (s)": f"{train_time:.2f}",
        "Observations": user_obs,
        "Time": __import__('datetime').datetime.now().strftime("%H:%M:%S")
    })
    st.session_state.run_counter += 1

def reset_preprocessing_and_models():
    """Clears everything except upload info."""
    st.session_state.preprocessing_config = {}
    st.session_state.is_preprocessing_skipped = False
    st.session_state.fitted_preprocessor = None
    st.session_state.X_train = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_test = None
    st.session_state.trained_models = {}
    st.session_state.models_stale = False
    st.session_state.user_observations = ""

def full_reset():
    """Triggered by the Reset button in sidebar."""
    reset_preprocessing_and_models()
    st.session_state.experiment_log = []
    st.session_state.run_counter = 1
