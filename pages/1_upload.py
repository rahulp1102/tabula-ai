import streamlit as st
import pandas as pd
from core.state import set_raw_data, init_state
from core.sanity_checks import run_upload_checks
from core.nav import render_top_nav, render_sidebar

st.set_page_config(page_title="Data Upload", layout="wide")
from core.styling import apply_theme
apply_theme()
init_state()
render_top_nav()
render_sidebar()

st.markdown("<div class='page-header'>📤 Data Ingestion</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Securely upload and validate your tabular data for machine learning.</div>", unsafe_allow_html=True)

with st.container(border=True):
    uploaded_file = st.file_uploader("Drop your dataset here (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_preview, col_config = st.columns([2, 1])
        
        with col_preview:
            st.markdown("### 🔍 Data Preview")
            st.markdown(f"<span class='badge badge-success'>{df.shape[0]} Rows</span> <span class='badge badge-success'>{df.shape[1]} Columns</span>", unsafe_allow_html=True)
            st.dataframe(df.head(10), use_container_width=True)
            
            with st.expander("View Schema Types"):
                st.dataframe(df.dtypes.astype(str).reset_index().rename(columns={"index": "Feature", 0: "Data Type"}), use_container_width=True)
                
        with col_config:
            st.markdown("### 🎯 Target Setup")
            with st.container(border=True):
                target_col = st.selectbox("Select Target Feature", options=df.columns)
                
                if target_col:
                    target_series = df[target_col]
                    if pd.api.types.is_numeric_dtype(target_series) and target_series.nunique() > 20:
                        guessed_type = "Regression"
                    else:
                        guessed_type = "Classification"
                        
                    problem_type = st.radio("Problem Type (Auto-detected)", 
                                            options=["Classification", "Regression"], 
                                            index=0 if guessed_type == "Classification" else 1)
                                            
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("Run Sanity Checks", type="primary", use_container_width=True):
                        results = run_upload_checks(df, target_col)
                        quality = results["data_quality"]
                        
                        st.markdown("<hr style='margin:1rem 0;'>", unsafe_allow_html=True)
                        st.markdown("#### Data Quality Score")
                        quality_badge = "badge-success" if quality["score"] >= 70 else "badge-warning" if quality["score"] >= 50 else "badge-error"
                        st.markdown(
                            f"<span class='badge {quality_badge}'>{quality['score']}/100 - {quality['grade']}</span>",
                            unsafe_allow_html=True
                        )
                        if quality["issues"]:
                            with st.expander("View quality factors"):
                                for issue in quality["issues"]:
                                    st.write(f"- {issue}")
                        else:
                            st.write("No major data quality risks detected.")
                        st.markdown("#### 🩺 Diagnostics")
                        
                        if results["blocks"]:
                            for b in results["blocks"]:
                                st.markdown(f"<div style='margin-bottom:0.5rem;'><span class='badge badge-error'>Blocker</span> {b}</div>", unsafe_allow_html=True)
                            st.stop()
                            
                        if results["warnings"]:
                            for w in results["warnings"]:
                                st.markdown(f"<div style='margin-bottom:0.5rem;'><span class='badge badge-warning'>Warning</span> {w}</div>", unsafe_allow_html=True)
                        else:
                            st.markdown("<div style='margin-bottom:0.5rem;'><span class='badge badge-success'>Passed</span> All basic sanity checks cleared!</div>", unsafe_allow_html=True)
                            
                        # Save to State
                        set_raw_data(df, target_col, problem_type, results["flagged_cols"], quality)
                        st.info("Data saved to session! You can now proceed to EDA.")
                        
    except Exception as e:
        st.error(f"Error reading file: {e}")
else:
    st.info("Please upload a CSV file to begin your machine learning pipeline.")
