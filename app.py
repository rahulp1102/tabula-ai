import streamlit as st
from core.state import init_state, full_reset
import pandas as pd
from core.nav import render_top_nav, render_sidebar

st.set_page_config(page_title="Tabula", layout="wide")
from core.styling import apply_theme
apply_theme()
init_state()
render_top_nav()
render_sidebar()

# Custom CSS for the landing page
landing_css = """
<style>
/* Add glassmorphism, gradients, hover effects here */
.hero-container {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.05) 0%, rgba(79, 70, 229, 0.1) 100%);
    border-radius: 20px;
    padding: 4rem 2rem;
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 10px 30px -10px rgba(0,0,0,0.05);
    margin-bottom: 3rem;
    margin-top: 1rem;
}
.hero-title {
    font-size: 4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #2563EB, #4F46E5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 1rem;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 1.5rem;
    color: var(--text-color);
    opacity: 0.8;
    margin-bottom: 2rem;
    font-weight: 500;
}
.feature-card {
    background: var(--secondary-background-color);
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid rgba(150, 150, 150, 0.1);
    transition: all 0.3s ease;
    height: 100%;
}
.feature-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 10px 20px rgba(0,0,0,0.08);
    border-color: rgba(37, 99, 235, 0.3);
}
.feature-icon {
    font-size: 2rem;
    margin-bottom: 1rem;
    color: #2563EB;
}
.feature-title {
    font-size: 1.25rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.feature-text {
    font-size: 0.95rem;
    opacity: 0.8;
}
.workflow-arrow {
    text-align: center;
    font-size: 1.5rem;
    color: #94A3B8;
    padding-top: 1.5rem;
}
.footer {
    text-align: center;
    padding-top: 4rem;
    padding-bottom: 2rem;
    opacity: 0.6;
    font-size: 0.9rem;
}
</style>
"""
st.markdown(landing_css, unsafe_allow_html=True)

# 1. Premium Hero Section
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Tabula AI</div>
    <div class="hero-subtitle">End-to-End AutoML for Tabular Data</div>
    <p style="font-size: 1.1rem; opacity: 0.7; max-width: 600px; margin: 0 auto 2rem auto;">
        Seamlessly transition from raw data to production-ready models. Tabula AI automates exploration, preprocessing, hyperparameter tuning, and deployment through a world-class interface.
    </p>
</div>
""", unsafe_allow_html=True)

col_cta1, col_cta2, col_cta3 = st.columns([1, 1, 1])
with col_cta2:
    st.page_link("pages/1_upload.py", label="Get Started Now", icon="🚀", use_container_width=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# 2. Visual Workflow Section
st.markdown("### 🔄 The ML Workflow")
wf_cols = st.columns([2, 1, 2, 1, 2, 1, 2, 1, 2])
with wf_cols[0]:
    st.markdown("<div style='text-align:center; padding:1rem; background:var(--secondary-background-color); border-radius:10px; border: 1px solid rgba(150,150,150,0.1);'><b>1. Upload</b><br><span style='opacity:0.7;font-size:0.9rem;'>CSV/Excel</span></div>", unsafe_allow_html=True)
with wf_cols[1]:
    st.markdown("<div class='workflow-arrow'>➔</div>", unsafe_allow_html=True)
with wf_cols[2]:
    st.markdown("<div style='text-align:center; padding:1rem; background:var(--secondary-background-color); border-radius:10px; border: 1px solid rgba(150,150,150,0.1);'><b>2. Explore</b><br><span style='opacity:0.7;font-size:0.9rem;'>Auto EDA</span></div>", unsafe_allow_html=True)
with wf_cols[3]:
    st.markdown("<div class='workflow-arrow'>➔</div>", unsafe_allow_html=True)
with wf_cols[4]:
    st.markdown("<div style='text-align:center; padding:1rem; background:var(--secondary-background-color); border-radius:10px; border: 1px solid rgba(150,150,150,0.1);'><b>3. Prepare</b><br><span style='opacity:0.7;font-size:0.9rem;'>Impute & Scale</span></div>", unsafe_allow_html=True)
with wf_cols[5]:
    st.markdown("<div class='workflow-arrow'>➔</div>", unsafe_allow_html=True)
with wf_cols[6]:
    st.markdown("<div style='text-align:center; padding:1rem; background:var(--secondary-background-color); border-radius:10px; border: 1px solid rgba(150,150,150,0.1);'><b>4. Train</b><br><span style='opacity:0.7;font-size:0.9rem;'>Optuna Tuning</span></div>", unsafe_allow_html=True)
with wf_cols[7]:
    st.markdown("<div class='workflow-arrow'>➔</div>", unsafe_allow_html=True)
with wf_cols[8]:
    st.markdown("<div style='text-align:center; padding:1rem; background:var(--secondary-background-color); border-radius:10px; border: 1px solid rgba(150,150,150,0.1);'><b>5. Deploy</b><br><span style='opacity:0.7;font-size:0.9rem;'>Export PKL</span></div>", unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# 4. Elegant Feature Cards
st.markdown("### ✨ Platform Features")
f_cols1 = st.columns(4)
with f_cols1[0]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>📤</div><div class='feature-title'>Upload Data</div><div class='feature-text'>Securely ingest CSV or Excel files with automated sanity checks and type inference.</div></div>""", unsafe_allow_html=True)
with f_cols1[1]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>📊</div><div class='feature-title'>Smart EDA</div><div class='feature-text'>Generate dynamic correlation matrices, missing value maps, and intelligent data hints.</div></div>""", unsafe_allow_html=True)
with f_cols1[2]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>⚙️</div><div class='feature-title'>Preprocessing</div><div class='feature-text'>Configure robust Sklearn pipelines with imputers, scalers, and target encoders.</div></div>""", unsafe_allow_html=True)
with f_cols1[3]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>🧠</div><div class='feature-title'>Model Training</div><div class='feature-text'>Train multiple baselines simultaneously across a diverse array of advanced algorithms.</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
f_cols2 = st.columns(4)
with f_cols2[0]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>🎯</div><div class='feature-title'>Optuna Tuning</div><div class='feature-text'>Leverage Bayesian optimization to automatically find the perfect search space.</div></div>""", unsafe_allow_html=True)
with f_cols2[1]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>🏆</div><div class='feature-title'>Evaluation</div><div class='feature-text'>Compare models via an interactive leaderboard, ROC curves, and confusion matrices.</div></div>""", unsafe_allow_html=True)
with f_cols2[2]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>🔍</div><div class='feature-title'>Explainability</div><div class='feature-text'>Unbox the black box using interactive SHAP values and tree feature importances.</div></div>""", unsafe_allow_html=True)
with f_cols2[3]:
    st.markdown("""<div class='feature-card'><div class='feature-icon'>📦</div><div class='feature-title'>Export Outputs</div><div class='feature-text'>Package your final models as serialized pickles ready for production deployment.</div></div>""", unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# 5. Why Tabula AI
st.markdown("### 💡 Why Tabula AI?")
w_cols = st.columns(3)
with w_cols[0]:
    st.markdown("""<div class='feature-card' style='text-align:center;'><div class='feature-icon'>⚡</div><div class='feature-title'>Fast Prototyping</div><div class='feature-text'>Go from raw dataset to tuned model in under 5 minutes.</div></div>""", unsafe_allow_html=True)
with w_cols[1]:
    st.markdown("""<div class='feature-card' style='text-align:center;'><div class='feature-icon'>🧩</div><div class='feature-title'>No-Code ML</div><div class='feature-text'>Democratize machine learning without writing a single line of Python.</div></div>""", unsafe_allow_html=True)
with w_cols[2]:
    st.markdown("""<div class='feature-card' style='text-align:center;'><div class='feature-icon'>🏭</div><div class='feature-title'>Production Ready</div><div class='feature-text'>Strict avoidance of data leakage via unified cross-validation pipelines.</div></div>""", unsafe_allow_html=True)

# 6. Sleek Footer
st.markdown("""
<div class="footer">
    Built with 🤍 using Streamlit, Scikit-Learn, Optuna, and Plotly.<br>
    © 2026 Tabula AI - World-Class Tabular Intelligence.
</div>
""", unsafe_allow_html=True)
