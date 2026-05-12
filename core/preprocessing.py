from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer, TargetEncoder
import pandas as pd
import numpy as np

def build_preprocessor(numeric_features, categorical_features, config):
    transformers = []
    
    # 1. Numeric Pipeline
    if numeric_features:
        num_steps = []
        
        # Imputer
        if config.get("num_impute_strategy") != "drop":
            strat = config.get("num_impute_strategy")
            if strat == "mean":
                num_steps.append(('imputer', SimpleImputer(strategy='mean')))
            elif strat == "median":
                num_steps.append(('imputer', SimpleImputer(strategy='median')))
            elif strat == "constant":
                num_steps.append(('imputer', SimpleImputer(strategy='constant', fill_value=0)))
            elif strat == "KNN":
                # ADDED: Robust distance-based imputation
                num_steps.append(('imputer', KNNImputer(n_neighbors=5)))

        # Log Transform & Scaling logic
        scale_only_cols = [c for c in numeric_features if c not in config.get("log_transform_cols", [])]
        log_cols = [c for c in numeric_features if c in config.get("log_transform_cols", [])]
        
        scaler = None
        if config.get("scaling") == "StandardScaler":
            scaler = StandardScaler()
        elif config.get("scaling") == "MinMaxScaler":
            scaler = MinMaxScaler()
        elif config.get("scaling") == "RobustScaler":
            scaler = RobustScaler()

        if scale_only_cols:
            so_steps = [s for s in num_steps]
            if scaler:
                so_steps.append(('scaler', scaler))
            if so_steps:
                transformers.append(('num_standard', Pipeline(steps=so_steps), scale_only_cols))
            else:
                transformers.append(('num_standard', 'passthrough', scale_only_cols))
                
        if log_cols:
            log_steps = [s for s in num_steps]
            log_steps.append(('log', FunctionTransformer(np.log1p, validate=False)))
            if scaler:
                log_steps.append(('scaler', scaler))
            transformers.append(('num_log', Pipeline(steps=log_steps), log_cols))

    # 2. Categorical Pipeline
    if categorical_features:
        cat_steps = []
        
        # Imputer
        if config.get("cat_impute_strategy") != "drop":
            strat = config.get("cat_impute_strategy")
            if strat == "mode":
                cat_steps.append(('imputer', SimpleImputer(strategy='most_frequent')))
            elif strat == "constant":
                cat_steps.append(('imputer', SimpleImputer(strategy='constant', fill_value='missing')))
        
        # Encoder
        if config.get("encoding") == "One-Hot Encoding":
            cat_steps.append(('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)))
        elif config.get("encoding") == "Label Encoding":
            cat_steps.append(('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)))
        elif config.get("encoding") == "Target Encoding":
            # ADDED: Solves high-cardinality explosions cleanly
            cat_steps.append(('encoder', TargetEncoder()))
            
        if cat_steps:
            transformers.append(('cat', Pipeline(steps=cat_steps), categorical_features))
        else:
            transformers.append(('cat', 'passthrough', categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
    return preprocessor

# FIX: Added y_train to the signature so TargetEncoder can fit properly
def apply_preprocessing(preprocessor, X_train, X_test, y_train):
    """Fit on train, transform on train and test. Return DataFrames to maintain column readability if possible."""
    preprocessor.fit(X_train, y_train) 
    
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(preprocessor.transform(X_train[:1]).shape[1])]
    
    X_train_transformed = pd.DataFrame(preprocessor.transform(X_train), columns=feature_names, index=X_train.index)
    X_test_transformed = pd.DataFrame(preprocessor.transform(X_test), columns=feature_names, index=X_test.index)
    
    return preprocessor, X_train_transformed, X_test_transformed