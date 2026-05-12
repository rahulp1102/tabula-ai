import pandas as pd
import numpy as np

def check_min_rows(df: pd.DataFrame, min_rows: int = 50) -> tuple[bool, str]:
    if len(df) < min_rows:
        return False, f"Warning: Dataset has only {len(df)} rows. Model results will be unreliable."
    return True, ""

def check_target_constant(df: pd.DataFrame, target_col: str) -> tuple[bool, str]:
    if df[target_col].nunique() <= 1:
        return False, f"BLOCK: Target column '{target_col}' has only 1 unique value. Cannot proceed."
    return True, ""

def check_target_missing(df: pd.DataFrame, target_col: str, threshold: float = 0.1) -> tuple[bool, str]:
    missing_ratio = df[target_col].isnull().mean()
    if missing_ratio > threshold:
        return False, f"Warning: Target column '{target_col}' is missing {missing_ratio*100:.1f}% of its values."
    return True, ""

def check_id_columns(df: pd.DataFrame) -> list[str]:
    """Flag columns whose unique count is nearly equal to row count."""
    n_rows = len(df)
    flags = []
    for col in df.columns:
        if df[col].nunique() >= n_rows * 0.95 and pd.api.types.is_numeric_dtype(df[col]):
            flags.append(col)
        elif df[col].nunique() == n_rows:
            flags.append(col)
    return flags

def check_leakage(df: pd.DataFrame, target_col: str, threshold: float = 0.95) -> list[str]:
    """Flag numeric columns highly correlated with target (potential leakage)."""
    flags = []
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        return flags
        
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        return flags
        
    correlations = numeric_df.corr()[target_col].abs()
    for col, corr in correlations.items():
        if col != target_col and corr > threshold:
            flags.append(col)
    return flags

def check_class_imbalance(df: pd.DataFrame, target_col: str, threshold: float = 0.9) -> tuple[bool, str]:
    """Check if any class occupies more than threshold percentage of the dataset."""
    if pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].nunique() > 20: 
        # Skip regression
        return True, ""
        
    counts = df[target_col].value_counts(normalize=True)
    if counts.max() > threshold:
        return False, f"Warning: Extreme class imbalance detected (majority class is {counts.max()*100:.1f}%). Metrics may mislead."
    return True, ""

def check_zero_variance(X: pd.DataFrame) -> tuple[bool, str]:
    """Check if all features have zero variance after preprocessing/split."""
    if X.empty:
        return False, "BLOCK: Feature set is empty."
        
    variances = X.var()
    if all(variances == 0) or X.shape[1] == 0:
        return False, "BLOCK: All features have zero variance or no features remain. Cannot proceed."
    return True, ""

def check_datetime_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Identify columns that might be datetime strings or already parsed datetimes."""
    flags = []
    for col in df.columns:
        if col == target_col:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            flags.append(col)
        elif df[col].dtype == 'object':
            # sample non-null
            sample = df[col].dropna()
            if not sample.empty:
                # Try parsing first 50 items
                try:
                    parsed = pd.to_datetime(sample.head(50), errors='coerce')
                    # if > 50% parsed successfully
                    if parsed.notna().mean() > 0.5:
                        flags.append(col)
                except Exception:
                    pass
    return flags

def calculate_data_quality_score(df: pd.DataFrame, target_col: str) -> dict:
    """Return a compact quality score and explainable penalties for uploaded tabular data."""
    score = 100
    issues = []
    n_rows, n_cols = df.shape

    if n_rows < 50:
        score -= 15
        issues.append(f"Dataset has only {n_rows} rows, so model estimates may be unstable.")
    elif n_rows < 200:
        score -= 5
        issues.append(f"Dataset has {n_rows} rows; more rows would improve reliability.")

    missing_ratio = df.isna().mean().mean() if n_cols else 0
    if missing_ratio > 0.30:
        penalty = 25
    elif missing_ratio > 0.10:
        penalty = 15
    elif missing_ratio > 0.02:
        penalty = 5
    else:
        penalty = 0
    if penalty:
        score -= penalty
        issues.append(f"Overall missing-cell ratio is {missing_ratio * 100:.1f}%.")

    duplicate_ratio = df.duplicated().mean() if n_rows else 0
    if duplicate_ratio > 0.20:
        score -= 15
        issues.append(f"Duplicate-row ratio is high at {duplicate_ratio * 100:.1f}%.")
    elif duplicate_ratio > 0.05:
        score -= 7
        issues.append(f"Duplicate-row ratio is {duplicate_ratio * 100:.1f}%.")

    target_missing = df[target_col].isna().mean()
    if target_missing > 0.10:
        score -= 20
        issues.append(f"Target column is missing {target_missing * 100:.1f}% of values.")
    elif target_missing > 0:
        score -= 8
        issues.append(f"Target column contains {target_missing * 100:.1f}% missing values.")

    constant_cols = [col for col in df.columns if col != target_col and df[col].nunique(dropna=False) <= 1]
    if constant_cols:
        score -= min(12, 3 * len(constant_cols))
        issues.append(f"{len(constant_cols)} constant feature(s) add no predictive signal.")

    id_cols = check_id_columns(df.drop(columns=[target_col], errors="ignore"))
    if id_cols:
        score -= min(12, 4 * len(id_cols))
        issues.append(f"{len(id_cols)} ID-like feature(s) may not generalize.")

    leakage_cols = check_leakage(df, target_col)
    if leakage_cols:
        score -= min(25, 10 * len(leakage_cols))
        issues.append(f"{len(leakage_cols)} feature(s) are highly correlated with the target and may indicate leakage.")

    ok_imbalance, imbalance_msg = check_class_imbalance(df, target_col)
    if not ok_imbalance:
        score -= 12
        issues.append(imbalance_msg.replace("Warning: ", ""))

    high_cardinality_cols = []
    for col in df.select_dtypes(exclude=[np.number]).columns:
        if col != target_col and 50 < df[col].nunique(dropna=True) < n_rows * 0.9:
            high_cardinality_cols.append(col)
    if high_cardinality_cols:
        score -= min(10, 3 * len(high_cardinality_cols))
        issues.append(f"{len(high_cardinality_cols)} categorical feature(s) have high cardinality.")

    datetime_cols = check_datetime_columns(df, target_col)
    if datetime_cols:
        score -= min(5, len(datetime_cols))
        issues.append(f"{len(datetime_cols)} datetime-like feature(s) require feature extraction.")

    score = max(0, min(100, int(round(score))))
    if score >= 85:
        grade = "Excellent"
    elif score >= 70:
        grade = "Good"
    elif score >= 50:
        grade = "Needs Attention"
    else:
        grade = "High Risk"

    return {
        "score": score,
        "grade": grade,
        "issues": issues,
        "summary": {
            "Rows": n_rows,
            "Columns": n_cols,
            "Missing Cells (%)": round(missing_ratio * 100, 2),
            "Duplicate Rows (%)": round(duplicate_ratio * 100, 2),
            "Constant Features": len(constant_cols),
            "ID-like Features": len(id_cols),
            "Leakage-risk Features": len(leakage_cols),
            "High-cardinality Features": len(high_cardinality_cols),
            "Datetime-like Features": len(datetime_cols),
        }
    }
