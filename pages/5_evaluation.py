import streamlit as st
import pandas as pd
import io
import pickle
from core.state import init_state, add_experiment_log
from core.evaluation import generate_evaluation_signals, generate_model_recommendation
from utils import plots
from utils.exporters import generate_pdf_report
from core.nav import render_top_nav, render_sidebar

st.set_page_config(page_title="Evaluation & Export", layout="wide")
from core.styling import apply_theme
apply_theme()
init_state()
render_top_nav()
render_sidebar()

st.markdown("<div class='page-header'>🏁 Evaluation & Deployment</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Compare model performance, analyze explainability, and export production-ready artifacts.</div>", unsafe_allow_html=True)

if not st.session_state.trained_models:
    st.warning("No models trained yet. Please run baselines on the Training page.")
    st.stop()

models_dict = st.session_state.trained_models
problem_type = st.session_state.problem_type
y_test = st.session_state.y_test

st.markdown("<br>", unsafe_allow_html=True)

# ----- Main Tabs -----
tabs = st.tabs([
    "🏆 Command Center", 
    "📈 Diagnostics", 
    "🧠 Explainability", 
    "📓 Run Logs", 
    "📦 Deployment Package"
])

# ----- Pre-calculate Metrics Table -----
table_data = []
dummy_name = "Dummy"

for name, data in models_dict.items():
    row = {"Model": name}
    if problem_type == "Classification":
        row.update({
            "Test Acc": data["test_metrics"].get("Accuracy", 0),
            "Train Acc": data["train_metrics"].get("Accuracy", 0),
            "F1": data["test_metrics"].get("F1", 0),
            "Precision": data["test_metrics"].get("Precision", 0),
            "Recall": data["test_metrics"].get("Recall", 0),
            "ROC-AUC": data["test_metrics"].get("ROC-AUC", None)
        })
    else:
        row.update({
            "Test R2": data["test_metrics"].get("R2", 0),
            "Train R2": data["train_metrics"].get("R2", 0),
            "MAE": data["test_metrics"].get("MAE", 0),
            "RMSE": data["test_metrics"].get("RMSE", 0)
        })
    table_data.append(row)

df_metrics = pd.DataFrame(table_data)
main_metric_name = 'Test Acc' if problem_type == 'Classification' else 'Test R2'
display_metric_name = 'Accuracy' if problem_type == 'Classification' else 'R2'

# Ensure Dummy is referenced for delta
if "Dummy" in df_metrics["Model"].values:
    dummy_score = df_metrics.loc[df_metrics["Model"] == "Dummy", main_metric_name].values[0]
    df_metrics[f"Delta vs Dummy ({main_metric_name})"] = df_metrics[main_metric_name] - dummy_score
    
    # Move Delta next to Train metric for visibility
    cols = list(df_metrics.columns)
    idx_train = cols.index("Train Acc" if problem_type == "Classification" else "Train R2")
    cols.insert(idx_train + 1, cols.pop(cols.index(f"Delta vs Dummy ({main_metric_name})")))
    df_metrics = df_metrics[cols]

def style_df(val):
    if isinstance(val, (int, float)):
        return f'{val:.4f}'
    return val

best_name_cache = max(models_dict, key=lambda k: models_dict[k]["test_metrics"].get(display_metric_name, -999))
best_score_cache = models_dict[best_name_cache]["test_metrics"].get(display_metric_name, 0)

delta_cache = None
if "Dummy" in df_metrics["Model"].values:
    dummy_score_cache = df_metrics.loc[df_metrics["Model"] == "Dummy", main_metric_name].values[0]
    delta_cache = best_score_cache - dummy_score_cache

signals_cache = generate_evaluation_signals(models_dict, dummy_name, problem_type)
recommendation_cache = generate_model_recommendation(models_dict, dummy_name, problem_type)


# --- Tab 1: Command Center ---
with tabs[0]:
    st.markdown("<br>", unsafe_allow_html=True)

    target_transform = st.session_state.preprocessing_config.get("target_transform", "None")
    if problem_type == "Regression" and target_transform != "None":
        st.info(f"Target transformation used during training: {target_transform}. Evaluation metrics are calculated after predictions are converted back to the original target scale.")
    
    with st.container(border=True):
        col_metric, col_info = st.columns([1, 2])
        with col_metric:
            st.markdown(f"### 👑 Top Algorithm")
            st.markdown(f"<h2 style='color:var(--primary-color); margin:0;'>{best_name_cache}</h2>", unsafe_allow_html=True)
            st.metric(label=f"Best {display_metric_name}", 
                      value=f"{best_score_cache:.4f}", 
                      delta=f"{delta_cache:.4f} vs Baseline" if delta_cache is not None else None)
        with col_info:
            st.markdown("### 🩺 Quick Diagnostics")
            signals = signals_cache
            if signals:
                for s in signals:
                    st.markdown(f"<div style='margin-bottom:0.5rem;'><span class='badge badge-warning'>Alert</span> {s}</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='margin-bottom:0.5rem;'><span class='badge badge-success'>Healthy</span> All evaluated models appear structurally sound with no severe overfitting detected.</div>", unsafe_allow_html=True)

    st.markdown("### 📊 Complete Leaderboard")
    st.markdown("### Recommended Model")
    with st.container(border=True):
        st.markdown(f"**{recommendation_cache['model']}**")
        st.write(recommendation_cache["reason"])
        for warning in recommendation_cache["warnings"]:
            st.markdown(f"<span class='badge badge-warning'>Note</span> {warning}", unsafe_allow_html=True)

    st.dataframe(df_metrics.style.format(style_df).highlight_max(subset=[main_metric_name], color="rgba(16, 185, 129, 0.2)"), use_container_width=True)

    tuned_param_rows = []
    for model_name, model_data in models_dict.items():
        best_params = model_data.get("best_params")
        if model_data.get("is_tuned") and best_params:
            tuned_param_rows.extend(
                {
                    "Model": model_name,
                    "Hyperparameter": param,
                    "Best Value": value,
                }
                for param, value in best_params.items()
            )

    st.markdown("### ⚙️ Best Hyperparameters")
    if tuned_param_rows:
        st.dataframe(pd.DataFrame(tuned_param_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No tuned hyperparameters available yet. Run Optuna tuning on the Training page to populate this table.")


# --- Tab 2: Diagnostics ---
with tabs[1]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Visual Diagnostics")
    selected_model_name = st.selectbox("Select model for visualization:", options=list(models_dict.keys()), key="chart_select")

    if selected_model_name:
        model_data = models_dict[selected_model_name]
        
        if model_data.get("is_tuned") and model_data.get("best_params"):
            with st.expander("⚙️ View Best Hyperparameters (Optuna)", expanded=False):
                st.json(model_data["best_params"])
        
        y_pred = model_data["predictions"]
        if isinstance(y_pred, dict):
            y_pred = y_pred["test_preds"]
            
        col_a, col_b = st.columns(2)
        
        if problem_type == "Classification":
            labels = sorted(list(y_test.unique()))
            
            y_test_disp = y_test
            y_pred_disp = y_pred
            if "target_mapping" in st.session_state:
                mapping = st.session_state.target_mapping
                y_test_disp = y_test.map(mapping)
                y_pred_disp = pd.Series(y_pred).map(mapping)
                labels = [mapping.get(l, l) for l in labels]
                
            try:
                with st.container(border=True):
                    fig_cm = plots.plot_confusion_matrix(y_test_disp, y_pred_disp, labels=labels)
                    fig_cm.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                    st.plotly_chart(fig_cm, use_container_width=True)
            except Exception as e: st.error(f"CM error: {e}")
            
            if "probs" in model_data and model_data["probs"] is not None and len(labels) == 2:
                try:
                    with st.container(border=True):
                        fig_roc = plots.plot_roc_curve(y_test, model_data["probs"])
                        fig_roc.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                        st.plotly_chart(fig_roc, use_container_width=True)
                except Exception as e: st.error(f"ROC error: {e}")
                
        else:
            try:
                with st.container(border=True):
                    fig_avp = plots.plot_actual_vs_predicted(y_test, y_pred)
                    fig_avp.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                    st.plotly_chart(fig_avp, use_container_width=True)
            except Exception as e: st.error(f"AVP error: {e}")
            
            try:
                with st.container(border=True):
                    fig_res = plots.plot_residuals(y_test, y_pred)
                    fig_res.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                    st.plotly_chart(fig_res, use_container_width=True)
            except Exception as e: st.error(f"Residuals error: {e}")


# --- Tab 3: Explainability ---
with tabs[2]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Model Explainability")
    explain_model_name = st.selectbox("Select model to explain:", options=list(models_dict.keys()), key="explain_select")
    
    if explain_model_name:
        model_data = models_dict[explain_model_name]
        model_obj = model_data["model_obj"] if "model_obj" in model_data else model_data.get("model", None)
        
        if model_obj:
            try:
                import shap
                import matplotlib.pyplot as plt
                from sklearn.inspection import permutation_importance
                
                X_test_sample = st.session_state.X_test.head(500)
                y_test_sample = st.session_state.y_test.loc[X_test_sample.index] if hasattr(st.session_state.y_test, "loc") else st.session_state.y_test[:len(X_test_sample)]
                explain_obj = getattr(model_obj, "regressor_", model_obj)
                model_name = type(explain_obj).__name__
                is_tree = model_name in ['RandomForestClassifier', 'RandomForestRegressor', 'DecisionTreeClassifier', 'DecisionTreeRegressor', 'XGBClassifier', 'XGBRegressor', 'GradientBoostingRegressor']
                
                with st.container(border=True):
                    if is_tree:
                        st.markdown("*Using SHAP TreeExplainer (Sampled 500 rows)*")
                        explainer = shap.TreeExplainer(explain_obj)
                        shap_values = explainer.shap_values(X_test_sample)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        if isinstance(shap_values, list):
                            shap.summary_plot(shap_values[1], X_test_sample, show=False)
                        else:
                            shap.summary_plot(shap_values, X_test_sample, show=False)
                        st.pyplot(fig)
                    elif hasattr(explain_obj, "coef_"):
                        st.markdown("*Using SHAP LinearExplainer (Sampled 500 rows)*")
                        explainer = shap.LinearExplainer(explain_obj, st.session_state.X_train)
                        shap_values = explainer.shap_values(X_test_sample)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        shap.summary_plot(shap_values, X_test_sample, show=False)
                        st.pyplot(fig)
                    elif hasattr(explain_obj, "feature_importances_"):
                        st.markdown("*Using standard Feature Importances*")
                        X_test_cols = st.session_state.X_test.columns.tolist()
                        fig_fi = plots.plot_feature_importance(explain_obj.feature_importances_, X_test_cols)
                        fig_fi.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                        st.plotly_chart(fig_fi, use_container_width=True)
                    else:
                        st.markdown("*Using permutation importance fallback (Sampled 500 rows)*")
                        result = permutation_importance(
                            model_obj,
                            X_test_sample,
                            y_test_sample,
                            n_repeats=5,
                            random_state=42,
                            n_jobs=1,
                        )
                        fig_pi = plots.plot_feature_importance(result.importances_mean, X_test_sample.columns.tolist())
                        fig_pi.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                        st.plotly_chart(fig_pi, use_container_width=True)
            except Exception as e:
                st.error(f"Explainability error: {e}")


# --- Tab 4: Run Logs ---
with tabs[3]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Run History")
    st.markdown("<p style='color:#64748B;'>Persist session metrics for reproducibility.</p>", unsafe_allow_html=True)
    
    col_obs, col_btn = st.columns([3, 1])
    with col_obs:
        user_obs = st.text_area("Observations / Notes for this run:", value=st.session_state.user_observations)
        if user_obs != st.session_state.user_observations:
            st.session_state.user_observations = user_obs
            
    with col_btn:
        st.write("")
        st.write("")
        if st.button("💾 Save to Log", type="primary", use_container_width=True):
            train_score = models_dict[best_name_cache]["train_metrics"].get(display_metric_name, 0)
            test_score = models_dict[best_name_cache]["test_metrics"].get(display_metric_name, 0)
            train_time = models_dict[best_name_cache]["train_time"]
            
            add_experiment_log(best_name_cache, display_metric_name, train_score, test_score, train_time, user_obs)
            st.success("Run saved!")

    if st.session_state.experiment_log:
        st.dataframe(pd.DataFrame(st.session_state.experiment_log), use_container_width=True)
    else:
        st.info("No runs saved yet.")


# --- Tab 5: Deployment Package ---
with tabs[4]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📦 Deployment Package")
    
    raw_df = getattr(st.session_state, "raw_df", None)
    dataset_info = {
        "Rows": raw_df.shape[0] if raw_df is not None else "N/A",
        "Columns": raw_df.shape[1] if raw_df is not None else "N/A",
        "Target Column": st.session_state.target_col,
        "Problem Type": problem_type,
        "Train Rows": len(st.session_state.y_train) if getattr(st.session_state, "y_train", None) is not None else "N/A",
        "Test Rows": len(st.session_state.y_test) if getattr(st.session_state, "y_test", None) is not None else "N/A",
    }
    best_report_data = models_dict[best_name_cache]
    best_report_params = best_report_data.get("best_params")
    pdf_bytes = generate_pdf_report(
        dataset_info=dataset_info,
        prep_config=st.session_state.preprocessing_config,
        best_model={
            "name": best_name_cache,
            "metric": display_metric_name,
            "test_score": f"{best_report_data['test_metrics'].get(display_metric_name, 0):.4f}",
            "train_score": f"{best_report_data['train_metrics'].get(display_metric_name, 0):.4f}",
        },
        signals=signals_cache,
        user_obs=st.session_state.user_observations,
        metrics_df=df_metrics,
        recommendation=recommendation_cache,
        data_quality=getattr(st.session_state, "data_quality_report", None),
        best_params=best_report_params,
    )

    with st.container(border=True):
        col_pdf_info, col_pdf_btn = st.columns([2, 1])
        with col_pdf_info:
            st.markdown("**Auto PDF Report**")
            st.write("Download a submission-ready run summary with data quality, leaderboard, recommendation, diagnostics, and best hyperparameters.")
        with col_pdf_btn:
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name="tabula_ai_model_report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

    export_model_name = st.selectbox("Select model for deployment:", options=list(models_dict.keys()), key="export_select")
    
    if export_model_name:
        with st.container(border=True):
            col_exp_info, col_exp_dl = st.columns([2, 1])
            with col_exp_info:
                st.markdown(f"**Target Application:** API / Microservice")
                st.markdown(f"**Format:** `.pkl` (Serialized Object)")
                if st.session_state.fitted_preprocessor is not None:
                     st.markdown("*(Note: To deploy properly, you must apply the same transformations on incoming data as configured in the Preprocessing step.)*")
            
            with col_exp_dl:
                model_data = models_dict[export_model_name]
                model_obj = model_data.get("model_obj") or model_data.get("model")
                
                buffer = io.BytesIO()
                pickle.dump(model_obj, buffer)
                buffer.seek(0)
                
                st.download_button(
                    label=f"⬇️ Download {export_model_name} (.pkl)",
                    data=buffer,
                    file_name=f"{export_model_name.replace(' ', '_').lower()}_model.pkl",
                    mime="application/octet-stream",
                    type="primary",
                    use_container_width=True
                )
        
        st.markdown("### API Integration Snippet")
        st.code('''import pickle
import pandas as pd

# Load Model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Incoming data must match the schema established during training
# df = pd.DataFrame([json_payload])

# Predict
predictions = model.predict(df)
print({"prediction": predictions.tolist()})
''', language='python')
