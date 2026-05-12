import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from core.state import init_state, add_trained_model, clear_trained_models
from core.sanity_checks import run_pre_training_checks
from core.models import (
    get_baseline_models,
    train_baseline_models,
    tune_models,
)
from core.evaluation import evaluate_model
from config import N_ITER_SEARCH
from core.nav import render_top_nav, render_sidebar

st.set_page_config(page_title="Training", layout="wide")

from core.styling import apply_theme

apply_theme()
init_state()
render_top_nav()
render_sidebar()

st.markdown("<div class='page-header'>🧠 Model Training Engine</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Compile baselines and leverage Bayesian Optimization to find the perfect hyperparameters.</div>", unsafe_allow_html=True)

if getattr(st.session_state, "X_train", None) is None:
    st.warning("Please configure preprocessing first.")
    st.stop()

if st.session_state.models_stale:
    st.warning("Preprocessing changed! Existing models have been cleared. Re-run training.")
    clear_trained_models()

X_train = st.session_state.X_train
y_train = st.session_state.y_train
X_test = st.session_state.X_test
y_test = st.session_state.y_test
problem_type = st.session_state.problem_type
target_transform = st.session_state.preprocessing_config.get("target_transform", "None")

# --- Target Encoding (for models like XGBoost) ---
if problem_type == "Classification" and not pd.api.types.is_integer_dtype(y_train):
    le = LabelEncoder()
    y_train = pd.Series(le.fit_transform(y_train), name=y_train.name, index=y_train.index)
    y_test = pd.Series(le.transform(y_test), name=y_test.name, index=y_test.index)
    st.session_state.target_mapping = {int(i): str(cls) for i, cls in enumerate(le.classes_)}
    st.session_state.y_train = y_train
    st.session_state.y_test = y_test

# ----------------------------------------------------

blocks, warnings = run_pre_training_checks(X_train, y_train)

if blocks:
    for b in blocks:
        st.markdown(f"<span class='badge badge-error'>Blocker</span> {b}", unsafe_allow_html=True)
    st.stop()

if warnings:
    for w in warnings:
        st.markdown(f"<span class='badge badge-warning'>Warning</span> {w}", unsafe_allow_html=True)

baseline_dict = get_baseline_models(problem_type)

if problem_type == "Regression" and target_transform != "None":
    st.info(f"Target transformation active: {target_transform}. Models train on the transformed target and predictions are automatically converted back to the original scale for evaluation.")

st.markdown("<br>", unsafe_allow_html=True)

col_base, col_tune = st.columns([1, 1], gap="large")

with col_base:
    st.markdown("### 🏎️ Baseline Algorithms")
    with st.container(border=True):
        available_model_names = list(baseline_dict.keys())
        
        default_selections = []
        if problem_type == "Classification":
            default_selections = ["Dummy", "Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
        else:
            default_selections = ["Dummy", "Ridge Regression", "Decision Tree Regressor", "Random Forest Regressor", "XGBoost Regressor"]
            default_selections = [m for m in default_selections if m in available_model_names]

        selected_baseline_models = st.multiselect(
            "Select models to evaluate:", 
            options=available_model_names,
            default=default_selections
        )

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Compile Baselines", type="primary", use_container_width=True):
            if not selected_baseline_models:
                st.error("Please select at least one model to train.")
            else:
                clear_trained_models()
                selected_baseline_dict = {k: baseline_dict[k] for k in selected_baseline_models}

                with st.spinner("Training baseline models in parallel..."):
                    results = train_baseline_models(selected_baseline_dict, X_train, y_train, X_test, y_test, problem_type, target_transform=target_transform)

                    for name, res in results.items():
                        if res["status"] == "success":
                            add_trained_model(
                                name=name,
                                is_tuned=False,
                                model_obj=res["model_obj"],
                                predictions=res["predictions"],
                                train_metrics=res["train_metrics"],
                                test_metrics=res["test_metrics"],
                                train_time=res["train_time"],
                            )
                        else:
                            st.error(f"✗ {name}: FAILED — {res['error']}")

                st.success("Baseline training complete! Check the Evaluation page.")

with col_tune:
    st.markdown("### 🎯 Hyperparameter Optimization Engine")
    st.markdown("<p style='color:#64748B; margin-top:-0.5rem;'>Fine-tune models intelligently using Optuna Bayesian Optimization.</p>", unsafe_allow_html=True)
    
    if st.session_state.trained_models:
        available_models = [m for m in st.session_state.trained_models.keys() if m != "Dummy" and not st.session_state.trained_models[m].get("is_tuned", False)]

        if available_models:
            with st.container(border=True):
                selected_to_tune = st.multiselect("Select baselines to optimize:", options=available_models, default=available_models)
                
                if "custom_ranges" not in st.session_state:
                    st.session_state.custom_ranges = {}
                    
                from core.tuning_config import TUNING_UI_CONFIG
                
                if selected_to_tune:
                    st.markdown("<hr style='margin:1rem 0; opacity:0.2;'>", unsafe_allow_html=True)
                    
                    # 2. Tuning Presets
                    tuning_preset = st.radio(
                        "Optimization Strategy", 
                        ["⚡ Fast Search", "⚖️ Balanced", "🚀 Deep Search", "⚙️ Custom"],
                        horizontal=True,
                        help="Select the intensity of the optimization search."
                    )
                    
                    # 3. Global Controls
                    with st.expander("🌍 Global Optimization Settings", expanded=False):
                        g_cols = st.columns(4)
                        
                        custom_n_trials = 50
                        if tuning_preset == "⚡ Fast Search": custom_n_trials = 10
                        elif tuning_preset == "⚖️ Balanced": custom_n_trials = 30
                        elif tuning_preset == "🚀 Deep Search": custom_n_trials = 100
                        
                        with g_cols[0]:
                            custom_n_trials = st.number_input("Trials / Model", min_value=1, max_value=500, value=custom_n_trials, disabled=tuning_preset != "⚙️ Custom")
                        with g_cols[1]:
                            st.number_input("CV Folds", min_value=2, max_value=10, value=3, help="Cross-validation folds during search.")
                        with g_cols[2]:
                            st.number_input("Random Seed", value=42, help="Ensures reproducible searches.")
                        with g_cols[3]:
                            st.number_input("Parallel Jobs", min_value=1, max_value=16, value=1, help="Simultaneous execution threads.")

                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # 9. Beginner / Advanced Toggle
                    col_t_title, col_t_tog = st.columns([2, 1])
                    with col_t_title:
                        st.markdown("**Model Search Spaces**")
                    with col_t_tog:
                        show_advanced = st.toggle("Advanced technical labels", value=False)
                    
                    # 4. Model-Based Tuning Cards
                    current_ranges = {}
                    
                    for m_name in selected_to_tune:
                        config = TUNING_UI_CONFIG.get(m_name)
                        if config:
                            with st.expander(f"🛠️ {m_name} Configuration"):
                                m_ranges = {}
                                for param in config:
                                    p_name = param["name"]
                                    f_name = param.get("friendly_name", p_name)
                                    h_text = param.get("help_text", "")
                                    p_type = param["type"]
                                    
                                    display_label = f"{f_name} (`{p_name}`)" if show_advanced else f_name
                                    
                                    saved_val = st.session_state.custom_ranges.get(m_name, {}).get(p_name, param["default"])
                                    
                                    if p_type == "categorical":
                                        if not saved_val: saved_val = param["default"]
                                        valid_default = [v for v in saved_val if v in param["options"]] if isinstance(saved_val, list) else saved_val
                                        val = st.multiselect(display_label, options=param["options"], default=valid_default, key=f"{m_name}_{p_name}", help=h_text)
                                        m_ranges[p_name] = val if val else param["default"]
                                    elif p_type == "int_range":
                                        if isinstance(saved_val, dict):
                                            default_range = saved_val.get("range", param["default"])
                                            include_none_default = saved_val.get("include_none", param.get("default_include_none", False))
                                        else:
                                            default_range = saved_val if isinstance(saved_val, tuple) else param["default"]
                                            include_none_default = param.get("default_include_none", False)

                                        def_low = max(int(param["min"]), int(default_range[0]))
                                        def_high = min(int(param["max"]), int(default_range[1]))

                                        val = st.slider(
                                            display_label,
                                            min_value=int(param["min"]),
                                            max_value=int(param["max"]),
                                            value=(def_low, def_high),
                                            step=1,
                                            key=f"{m_name}_{p_name}",
                                            help=h_text,
                                        )

                                        include_none = False
                                        if param.get("allow_none", False):
                                            include_none = st.checkbox(
                                                "Include unlimited depth (`None`)",
                                                value=include_none_default,
                                                key=f"{m_name}_{p_name}_include_none",
                                                help="Allows Optuna to also test no explicit maximum depth.",
                                            )

                                        m_ranges[p_name] = {"range": val, "include_none": include_none}
                                    elif p_type == "float_log":
                                        def_low = max(param["min"], saved_val[0]) if isinstance(saved_val, tuple) else param["default"][0]
                                        def_high = min(param["max"], saved_val[1]) if isinstance(saved_val, tuple) else param["default"][1]
                                        
                                        # Remove scientific notation by using generic float format
                                        val = st.slider(display_label, min_value=float(param["min"]), max_value=float(param["max"]), value=(float(def_low), float(def_high)), format="%g", key=f"{m_name}_{p_name}", help=h_text)
                                        m_ranges[p_name] = val
                                        
                                current_ranges[m_name] = m_ranges
                        else:
                            with st.expander(f"🛠️ {m_name} Configuration"):
                                st.info("This model uses native Optuna auto-bounds. No custom configuration required.")
                                current_ranges[m_name] = {}
                    
                    st.session_state.custom_ranges = current_ranges
                    
                    # 10. Premium Summary Card
                    st.markdown("<br>", unsafe_allow_html=True)
                    with st.container(border=True):
                        st.markdown("<h4 style='margin-bottom:0;'>📋 Selected Tuning Plan</h4>", unsafe_allow_html=True)
                        st.markdown("<hr style='margin:0.5rem 0; opacity:0.2;'>", unsafe_allow_html=True)
                        s_col1, s_col2 = st.columns(2)
                        with s_col1:
                            st.markdown(f"• **Models Selected**: {len(selected_to_tune)}")
                            st.markdown(f"• **Trials Per Model**: {custom_n_trials}")
                            st.markdown(f"• **Total Trials**: {len(selected_to_tune) * custom_n_trials}")
                        with s_col2:
                            st.markdown(f"• **Search Mode**: {tuning_preset.split(' ', 1)[-1]}")
                            st.markdown(f"• **Engine**: Optuna Bayesian Search (TPE)")
                            est_time = "Fast (< 1 min)" if custom_n_trials <= 10 else "Medium (~ 5 mins)" if custom_n_trials <= 30 else "Slow (> 10 mins)"
                            st.markdown(f"• **Estimated Runtime**: {est_time}")

                st.markdown("<br>", unsafe_allow_html=True)
                
                # 11. Final CTA
                if st.button("🚀 Run Optimization Engine", type="primary", use_container_width=True):
                    if not selected_to_tune:
                        st.warning("Select at least one model to tune.")
                    else:
                        has_error = False
                        for m_name, params in st.session_state.custom_ranges.items():
                            for k, v in params.items():
                                if isinstance(v, list) and len(v) == 0:
                                    st.error(f"Config error: {m_name} '{k}' cannot be empty.")
                                    has_error = True
                                    
                        if not has_error:
                            with st.spinner(f"Bayesian Optimization running... ({custom_n_trials} trials each)"):
                                tuned_results = tune_models(selected_to_tune, baseline_dict, X_train, y_train, problem_type, n_trials=custom_n_trials, custom_ranges=st.session_state.custom_ranges, target_transform=target_transform)

                                for name, res in tuned_results.items():
                                    if res["status"] == "success":
                                        model_obj = res["model_obj"]
                                        try:
                                            train_preds = model_obj.predict(X_train)
                                            test_preds = model_obj.predict(X_test)
                                            train_probs, test_probs = None, None
                                            if hasattr(model_obj, "predict_proba"):
                                                try:
                                                    train_probs = model_obj.predict_proba(X_train)
                                                    if train_probs.shape[1] == 2: train_probs = train_probs[:, 1]
                                                    test_probs = model_obj.predict_proba(X_test)
                                                    if test_probs.shape[1] == 2: test_probs = test_probs[:, 1]
                                                except Exception: pass
                                                
                                            train_metrics = evaluate_model(y_train, train_preds, train_probs, problem_type)
                                            test_metrics = evaluate_model(y_test, test_preds, test_probs, problem_type)
                                            
                                            add_trained_model(
                                                name=f"{name} (Tuned)",
                                                is_tuned=True,
                                                model_obj=model_obj,
                                                predictions={"train_preds": train_preds, "test_preds": test_preds, "train_probs": train_probs, "test_probs": test_probs},
                                                train_metrics=train_metrics,
                                                test_metrics=test_metrics,
                                                train_time=res["train_time"],
                                                best_params=res.get("best_params"),
                                            )
                                        except Exception as e:
                                            st.error(f"Error evaluating {name}: {e}")
                                    else:
                                        st.error(f"✗ Tuning failed for {name}: {res.get('error', 'Unknown Error')}")
                            st.success("Optimization Complete! Proceed to Evaluation.")
        else:
            st.info("No untuned models available. All models have been optimized.")
    else:
        st.info("Compile Baseline Algorithms first to unlock Hyperparameter Tuning.")
