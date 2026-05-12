from utils import validators
import pandas as pd

def run_upload_checks(df: pd.DataFrame, target_col: str):
    """Run checks immediately after upload and target selection."""
    results = {
        "blocks": [],
        "warnings": [],
        "flagged_cols": [],
        "data_quality": validators.calculate_data_quality_score(df, target_col)
    }
    
    # 1. Row count
    ok_rows, msg_rows = validators.check_min_rows(df)
    if not ok_rows:
        results["warnings"].append(msg_rows)
        
    # 2. Constant Target
    ok_target, msg_target = validators.check_target_constant(df, target_col)
    if not ok_target:
        results["blocks"].append(msg_target)
        
    # 3. Missing Target
    ok_missing, msg_missing = validators.check_target_missing(df, target_col)
    if not ok_missing:
        results["warnings"].append(msg_missing)
        
    # 4. ID columns
    id_cols = validators.check_id_columns(df.drop(columns=[target_col]))
    if id_cols:
        results["flagged_cols"].extend(id_cols)
        results["warnings"].append(f"Observation: {', '.join(id_cols)} have near-unique values (Likely ID columns).")
        
    # 5. Leakage columns
    leak_cols = validators.check_leakage(df, target_col)
    if leak_cols:
        results["flagged_cols"].extend(leak_cols)
        results["warnings"].append(f"Warning: {', '.join(leak_cols)} are highly correlated (>0.95) with target. Possible leakage.")
        
    # 6. Class Imbalance
    ok_imbalance, msg_imbalance = validators.check_class_imbalance(df, target_col)
    if not ok_imbalance:
        results["warnings"].append(msg_imbalance)
        
    # 7. Datetime Columns
    dt_cols = validators.check_datetime_columns(df, target_col)
    if dt_cols:
        results["flagged_cols"].extend(dt_cols)
        results["warnings"].append(f"Observation: {', '.join(dt_cols)} appear to be Datetime columns. They will be auto-engineered during Preprocessing.")
        
    return results

def run_pre_training_checks(X_train: pd.DataFrame, y_train: pd.Series):
    """Run checks on processed train split before modeling."""
    blocks, warnings = [], []
    
    # 1. Min rows after split
    if len(X_train) < 50:
        warnings.append("Warning: Training set has < 50 rows. Models may not generalize.")
        
    # 2. Constant Target after split (extremely critical)
    if y_train.nunique() <= 1:
        blocks.append("BLOCK: Target column is constant in the training split. Cannot proceed.")
        
    # 3. Zero variance features
    ok_var, msg_var = validators.check_zero_variance(X_train)
    if not ok_var:
        blocks.append(msg_var)
        
    return blocks, warnings
