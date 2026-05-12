import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from core.state import init_state, set_preprocessed_data
from core.preprocessing import build_preprocessor, apply_preprocessing
from core.nav import render_top_nav, render_sidebar

st.set_page_config(page_title="Preprocessing", layout="wide")

from core.styling import apply_theme

apply_theme()
init_state()
render_top_nav()
render_sidebar()

st.markdown("<div class='page-header'>⚙️ Pipeline Builder</div>", unsafe_allow_html=True)
st.markdown("<div class='page-subtitle'>Construct your robust transformation pipeline to handle missing values, encode categories, and scale features.</div>", unsafe_allow_html=True)

if getattr(st.session_state, "raw_df", None) is None:
    st.warning("Please upload data first.")
    st.stop()

df = st.session_state.raw_df
target_col = st.session_state.target_col
flagged_cols = st.session_state.flagged_columns

st.markdown("<br>", unsafe_allow_html=True)

with st.container(border=True):
    col_mode, col_info = st.columns([1, 1])
    with col_mode:
        st.markdown("### 🚦 Pipeline Mode")
        skip_preprocessing = st.toggle("Bypass Preprocessing (Use raw data as-is)", value=False)
    with col_info:
        st.info("Bypassing is useful if your data is already fully cleaned and scaled prior to upload.")

st.markdown("<br>", unsafe_allow_html=True)

if skip_preprocessing:
    with st.container(border=True):
        st.markdown("### ✂️ Data Split Configuration")
        X = df.drop(columns=[target_col])
        y = df[target_col].copy()

        if st.session_state.problem_type == "Classification" and y.dtype == "object":
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y), name=y.name, index=y.index)
            st.session_state.target_mapping = {int(i): str(cls) for i, cls in enumerate(le.classes_)}

        col_a, col_b = st.columns(2)
        with col_a:
            test_size = st.slider("Test Size Ratio", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
        with col_b:
            random_seed = st.number_input("Random Seed", value=42, step=1)
            stratify_toggle = False
            if st.session_state.problem_type == "Classification":
                stratify_toggle = st.toggle("Stratify Split", value=True)

        target_transform = "None"
        if st.session_state.problem_type == "Regression":
            st.markdown("### 🎯 Target Transformation")
            target_transform = st.selectbox(
                "Handle skewed regression target:",
                ["None", "Log Transform", "Yeo-Johnson"],
                help="Log is useful for positive right-skewed targets. Yeo-Johnson can handle zero or negative values."
            )

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Apply Split & Bypass Preprocessing", type="primary"):
            try:
                strat = y if stratify_toggle else None
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_seed, stratify=strat)
                set_preprocessed_data(None, {"target_transform": target_transform}, True, X_train, X_test, y_train, y_test)
                st.success("Split completed without preprocessing. You can now move to Training.")
            except Exception as e:
                st.error(f"Split Error: {e}")

else:
    col_left, col_right = st.columns([1, 1], gap="large")
    
    with col_left:
        st.markdown("### 🗑️ Feature Selection")
        with st.container(border=True):
            with st.expander("Preview Raw Data"):
                st.dataframe(df.head(5), use_container_width=True)

            selected_to_drop = st.multiselect(
                "Select columns to drop:",
                options=df.columns.drop(target_col),
                default=[c for c in flagged_cols if c in df.columns],
                help="Columns flagged during sanity checks are selected by default."
            )

            remaining_features = [c for c in df.columns if c not in selected_to_drop and c != target_col]
            st.markdown(f"**Remaining feature count:** `<span class='badge badge-success'>{len(remaining_features)}</span>`", unsafe_allow_html=True)

        st.markdown("### ✂️ Train/Test Split")
        with st.container(border=True):
            col3, col4 = st.columns(2)
            with col3:
                test_size = st.slider("Test Size Ratio", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
            with col4:
                random_seed = st.number_input("Random Seed", value=42, step=1)
                stratify_toggle = False
                if st.session_state.problem_type == "Classification":
                    stratify_toggle = st.toggle("Stratify Split", value=True)

        X = df[remaining_features].copy()
        y = df[target_col]

        if st.session_state.problem_type == "Classification" and y.dtype == "object":
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y), name=y.name, index=y.index)
            st.session_state.target_mapping = {int(i): str(cls) for i, cls in enumerate(le.classes_)}

        # Auto datetime handling silently in background
        expanded_dates = []
        for col in list(X.columns):
            if pd.api.types.is_datetime64_any_dtype(X[col]):
                X[f"{col}_Year"] = X[col].dt.year
                X[f"{col}_Month"] = X[col].dt.month
                X[f"{col}_Day"] = X[col].dt.day
                X[f"{col}_DayOfWeek"] = X[col].dt.dayofweek
                X = X.drop(columns=[col])
                expanded_dates.append(col)
            elif X[col].dtype == "object":
                sample = X[col].dropna()
                if not sample.empty:
                    try:
                        parsed = pd.to_datetime(sample.head(50), errors="coerce")
                        if parsed.notna().mean() > 0.5:
                            parsed_col = pd.to_datetime(X[col], errors="coerce")
                            X[f"{col}_Year"] = parsed_col.dt.year
                            X[f"{col}_Month"] = parsed_col.dt.month
                            X[f"{col}_Day"] = parsed_col.dt.day
                            X[f"{col}_DayOfWeek"] = parsed_col.dt.dayofweek
                            X = X.drop(columns=[col])
                            expanded_dates.append(col)
                    except Exception:
                        pass
                        
        if expanded_dates:
            st.markdown(f"<span class='badge badge-warning'>Auto-Action</span> Extracted features from: {', '.join(expanded_dates)}", unsafe_allow_html=True)

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    with col_right:
        st.markdown("### 🔧 Transformation Strategy")
        
        with st.container(border=True):
            st.markdown("#### 1. Missing Values")
            c1, c2 = st.columns(2)
            with c1:
                num_impute = st.selectbox("Numerical Imputation", ["mean", "median", "constant", "KNN", "drop"])
            with c2:
                cat_impute = st.selectbox("Categorical Imputation", ["mode", "constant", "drop"])
                
            st.markdown("<hr style='margin:1rem 0; opacity:0.2;'>", unsafe_allow_html=True)
            
            st.markdown("#### 2. Categorical Encoding")
            encoding = st.selectbox("Encoding Strategy", ["One-Hot Encoding", "Target Encoding", "Label Encoding"], label_visibility="collapsed")
            if encoding == "Label Encoding":
                st.markdown("<span class='badge badge-warning'>Warning</span> Assigns numeric order. Unsafe for linear models.", unsafe_allow_html=True)
            elif encoding == "Target Encoding":
                st.markdown("<span class='badge badge-success'>Tip</span> Good for high cardinality (e.g. >10 unique values).", unsafe_allow_html=True)
                
            st.markdown("<hr style='margin:1rem 0; opacity:0.2;'>", unsafe_allow_html=True)
            
            st.markdown("#### 3. Numerical Scaling")
            scaling = st.selectbox("Scaling Strategy", ["None", "StandardScaler", "MinMaxScaler", "RobustScaler"], label_visibility="collapsed")
            
            st.markdown("<hr style='margin:1rem 0; opacity:0.2;'>", unsafe_allow_html=True)
            
            st.markdown("#### 4. Log Transform (Optional)")
            log_cols = st.multiselect("Select numerical features to log-transform:", options=num_cols)
            for col in log_cols.copy():
                if X[col].min() <= 0:
                    st.error(f"Cannot apply log transform to {col} (contains values <= 0).")
                    log_cols.remove(col)

            st.markdown("<hr style='margin:1rem 0; opacity:0.2;'>", unsafe_allow_html=True)

            target_transform = "None"
            if st.session_state.problem_type == "Regression":
                st.markdown("#### 5. Target Transformation")
                target_transform = st.selectbox(
                    "Handle skewed regression target:",
                    ["None", "Log Transform", "Yeo-Johnson"],
                    help="Log is useful for positive right-skewed targets. Yeo-Johnson can handle zero or negative values."
                )

    st.markdown("<br>", unsafe_allow_html=True)
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    with col_btn2:
        if st.button("Build & Apply Pipeline", type="primary", use_container_width=True):
            config = {
                "num_impute_strategy": num_impute,
                "cat_impute_strategy": cat_impute,
                "encoding": encoding,
                "scaling": scaling,
                "log_transform_cols": log_cols,
                "target_transform": target_transform,
            }
            try:
                # 1. SPLIT FIRST. Absolute zero data leakage.
                strat = y if stratify_toggle else None
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_seed, stratify=strat)
                
                # 2. HANDLE 'DROP' STRATEGY AFTER SPLIT
                if num_impute == "drop":
                    train_mask = X_train[num_cols].notna().all(axis=1)
                    test_mask = X_test[num_cols].notna().all(axis=1)
                    X_train, y_train = X_train[train_mask], y_train[train_mask]
                    X_test, y_test = X_test[test_mask], y_test[test_mask]
                    
                if cat_impute == "drop":
                    train_mask = X_train[cat_cols].notna().all(axis=1)
                    test_mask = X_test[cat_cols].notna().all(axis=1)
                    X_train, y_train = X_train[train_mask], y_train[train_mask]
                    X_test, y_test = X_test[test_mask], y_test[test_mask]

                # 3. FIT PIPELINE
                with st.spinner("Compiling & Fitting Pipeline..."):
                    preprocessor = build_preprocessor(num_cols, cat_cols, config)
                    fitted_prep, X_train_p, X_test_p = apply_preprocessing(preprocessor, X_train, X_test, y_train)
                    
                set_preprocessed_data(fitted_prep, config, False, X_train_p, X_test_p, y_train, y_test)
                st.success(f"Processing Complete! Output Shape Train: {X_train_p.shape}, Test: {X_test_p.shape}")
                st.info("Navigate to Training to begin modeling.")
            except Exception as e:
                st.error(f"Preprocessing Error: {e}")
