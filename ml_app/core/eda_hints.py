import pandas as pd
import numpy as np

def generate_hints(df: pd.DataFrame, target_col: str, problem_type: str) -> list[str]:
    """Generate passive observations (heuristics only, never directives)."""
    hints = []
    n_rows = len(df)
    
    # Missing Values
    total_missing_ratio = df.isnull().sum().sum() / (n_rows * df.shape[1])
    if total_missing_ratio > 0.05:
        cols_with_missing = df.columns[df.isnull().any()].tolist()
        hints.append(f"Observation: {len(cols_with_missing)} columns contain missing values "
                     f"(total {total_missing_ratio*100:.1f}% missing).")
        
    # Skewness in numeric features
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        skewness = numeric_df.skew()
        highly_skewed = skewness[abs(skewness) > 2.0]
        for col, skew in highly_skewed.items():
            if col != target_col:
                hints.append(f"Observation: '{col}' is highly skewed (skewness = {skew:.1f}). "
                             "Log transform may be useful if values are strictly positive.")
                
    # Correlation between features
    if numeric_df.shape[1] > 1:
        corr_matrix = numeric_df.drop(columns=[target_col], errors='ignore').corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        high_corr = [(upper_tri.index[i], upper_tri.columns[j], upper_tri.iloc[i, j]) 
                     for i in range(upper_tri.shape[0]) for j in range(upper_tri.shape[1]) 
                     if upper_tri.iloc[i, j] > 0.90]
                     
        for col1, col2, val in high_corr:
            hints.append(f"Observation: '{col1}' and '{col2}' are {val*100:.1f}% correlated. "
                         "Consider dropping one to reduce redundancy.")

    # High cardinality categoricals
    cat_df = df.select_dtypes(exclude=[np.number])
    for col in cat_df.columns:
        if col != target_col:
            unique_count = df[col].nunique()
            if unique_count > 50 and unique_count < n_rows * 0.9:
                hints.append(f"Observation: Categorical column '{col}' has {unique_count} unique values. "
                             "One-hot encoding this will create many sparse columns.")
                             
    return hints
