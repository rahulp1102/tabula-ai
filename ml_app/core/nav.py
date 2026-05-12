import streamlit as st
import pandas as pd
from core.state import full_reset

def render_top_nav():
    st.markdown("<br>", unsafe_allow_html=True)
    cols = st.columns(5)
    with cols[0]:
        st.page_link("pages/1_upload.py", label="1. Upload", icon="📤")
    with cols[1]:
        st.page_link("pages/2_eda.py", label="2. EDA", icon="📊")
    with cols[2]:
        st.page_link("pages/3_preprocessing.py", label="3. Preprocessing", icon="⚙️")
    with cols[3]:
        st.page_link("pages/4_training.py", label="4. Training", icon="🧠")
    with cols[4]:
        st.page_link("pages/5_evaluation.py", label="5. Evaluation", icon="🏆")
    st.divider()

def render_sidebar():
    with st.sidebar:
        st.header("Pipeline Status")
        
        has_data = getattr(st.session_state, "raw_df", None) is not None
        st.write(f"1. Upload: {'✅ Done' if has_data else '⏳ Pending'}")
        
        has_preproc = getattr(st.session_state, "X_train", None) is not None
        st.write(f"2. Preprocessing: {'✅ Done' if has_preproc else '⏳ Pending'}")
        
        has_models = bool(st.session_state.trained_models)
        st.write(f"3. Models: {'✅ Done' if has_models else '⏳ Pending'}")
        
        st.divider()
        
        if st.button("Reset Pipeline", use_container_width=True, type="primary"):
            full_reset()
            st.success("Pipeline reset correctly! Data is kept.")
            
        st.divider()
        
        st.header("Session Logs")
        if getattr(st.session_state, "experiment_log", None):
            log_df = pd.DataFrame(st.session_state.experiment_log)
            min_log = log_df[["Run", "Model", "Test Score"]]
            st.dataframe(min_log, hide_index=True)
        else:
            st.write("No recorded runs in this session.")
