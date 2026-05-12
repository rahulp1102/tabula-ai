import streamlit as st
import pandas as pd
import numpy as np
from core.state import init_state
from utils import plots
from core.eda_hints import generate_hints
from core.nav import render_top_nav, render_sidebar

st.set_page_config(page_title="EDA", layout="wide")
from core.styling import apply_theme
apply_theme()
init_state()
render_top_nav()
render_sidebar()

st.markdown("<div class='page-header'>📊 Smart EDA</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Interactive data exploration, distributions, and automated insights.</div>", unsafe_allow_html=True)

if getattr(st.session_state, "raw_df", None) is None:
    st.warning("Please upload data on the 'Upload' page first.")
    st.stop()

df = st.session_state.raw_df
target_col = st.session_state.target_col
problem_type = st.session_state.problem_type

# Create tabs for a cleaner, more organized UI
tabs = st.tabs([
    "📊 Summary", 
    "❓ Missing Values", 
    "🔗 Correlation", 
    "🔍 Feature Explorer", 
    "💡 AI Insights"
])

# --- Tab 1: Summary ---
with tabs[0]:
    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with st.container(border=True):
        m1.metric("Total Rows", f"{df.shape[0]:,}")
        m2.metric("Total Features", f"{df.shape[1] - 1}")
        m3.metric("Missing Cells", f"{df.isnull().sum().sum():,}")
        m4.metric("Problem Type", problem_type)

    quality = getattr(st.session_state, "data_quality_report", None)
    if quality:
        st.markdown("### Data Quality Score")
        q_col1, q_col2 = st.columns([1, 3])
        with q_col1:
            st.metric("Quality", f"{quality['score']}/100", quality["grade"])
        with q_col2:
            if quality["issues"]:
                for issue in quality["issues"][:4]:
                    st.markdown(f"<span class='badge badge-warning'>Signal</span> {issue}", unsafe_allow_html=True)
            else:
                st.markdown("<span class='badge badge-success'>Clean</span> No major data quality risks detected.", unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Raw Data Preview")
    st.dataframe(df.head(15), use_container_width=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Summary Statistics")
        st.dataframe(df.describe(include='all').T, use_container_width=True)
    with col_b:
        st.markdown("### Target Distribution")
        with st.container(border=True):
            fig_target = plots.plot_target_distribution(df, target_col, problem_type)
            if fig_target:
                fig_target.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                st.plotly_chart(fig_target, use_container_width=True)

# --- Tab 2: Missing Values ---
with tabs[1]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Missing Value Analysis")
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    missing_df = pd.DataFrame({'Missing Values': missing_data, 'Percentage (%)': missing_percent})
    missing_df = missing_df[missing_df['Missing Values'] > 0].sort_values(by='Percentage (%)', ascending=False)
    
    if not missing_df.empty:
        col_m1, col_m2 = st.columns([1, 2])
        with col_m1:
            st.markdown("**Counts and Percentages:**")
            st.dataframe(missing_df.style.format({'Percentage (%)': '{:.2f}%'}))
        with col_m2:
            with st.container(border=True):
                fig_missing = plots.plot_missing_heatmap(df)
                if fig_missing:
                    fig_missing.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                    st.plotly_chart(fig_missing, use_container_width=True)
    else:
        st.markdown("<div style='padding:2rem; text-align:center; background:rgba(16, 185, 129, 0.05); border-radius:10px; border: 1px solid rgba(16, 185, 129, 0.2);'><span style='font-size:3rem;'>✨</span><br><h3 style='color:#10B981;'>100% Data Completeness</h3><p>No missing values detected in the dataset. Great data quality!</p></div>", unsafe_allow_html=True)

# --- Tab 3: Correlation Matrix ---
with tabs[2]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Interactive Correlation Matrix")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.info("No numerical columns found for correlation analysis.")
    else:
        default_cols = numeric_cols if len(numeric_cols) <= 15 else numeric_cols[:15]
        
        selected_corr_cols = st.multiselect(
            "Select columns to include:",
            options=numeric_cols,
            default=default_cols
        )
        
        if len(selected_corr_cols) > 1:
            with st.container(border=True):
                fig_corr = plots.plot_correlation_matrix(df[selected_corr_cols])
                if fig_corr:
                    fig_corr.update_layout(height=650, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                    st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.warning("Please select at least 2 columns to compute correlation.")

# --- Tab 4: Feature Explorer ---
with tabs[3]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Individual Feature Distributions")
    features = [c for c in df.columns if c != target_col]
    
    col_f1, col_f2 = st.columns([1, 3])
    with col_f1:
        selected_feature = st.selectbox("Select a Feature to inspect:", options=features)
        
    with col_f2:
        if selected_feature:
            with st.container(border=True):
                fig_feat = plots.plot_feature_distribution(df, selected_feature, target_col, problem_type)
                if fig_feat:
                    fig_feat.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=30, b=0))
                    st.plotly_chart(fig_feat, use_container_width=True)

# --- Tab 5: Insights (Replaces Passive Observations) ---
with tabs[4]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Automated Data Insights")
    st.markdown("<p style='color:#64748B;'>Our system has analyzed your dataset and generated the following observations:</p>", unsafe_allow_html=True)
    
    hints = generate_hints(df, target_col, problem_type)
    if hints:
        for idx, hint in enumerate(hints):
            title = f"Insight #{idx + 1}"
            if ":" in hint:
                parts = hint.split(":", 1)
                title = parts[0].strip()
                content = parts[1].strip()
            else:
                content = hint
                
            st.markdown(f"""
            <div style='background:var(--secondary-background-color); border-radius:10px; padding:1.5rem; margin-bottom:1rem; border-left: 4px solid #2563EB;'>
                <h4 style='margin-top:0; color:#2563EB;'>💡 {title}</h4>
                <p style='margin-bottom:0; font-size:1.05rem;'>{content}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.write("No specific observations found.")
