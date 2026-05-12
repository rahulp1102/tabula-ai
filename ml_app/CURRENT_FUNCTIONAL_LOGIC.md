# Tabula AI - Current Functional Logic Documentation

## Purpose of This Document

This document explains how the current Tabula AI codebase works internally. It focuses only on the implemented Streamlit pages and supporting modules in the latest codebase:

- Home: `app.py`
- Upload: `pages/1_upload.py`
- EDA: `pages/2_eda.py`
- Preprocessing: `pages/3_preprocessing.py`
- Training: `pages/4_training.py`
- Evaluation: `pages/5_evaluation.py`

It is written for viva, interviews, and internal explanation.

## 1. Home Page - `app.py`

### What the User Sees

The Home page is the landing page for Tabula AI. It shows:

- Hero section with the project name and purpose.
- "Get Started Now" link to the Upload page.
- Visual ML workflow: Upload -> Explore -> Prepare -> Train -> Deploy.
- Feature cards for upload, EDA, preprocessing, training, tuning, evaluation, explainability, and export.
- A brief "Why Tabula AI" section.

### Backend Logic

The page first configures Streamlit:

```python
st.set_page_config(page_title="Tabula", layout="wide")
```

Then it runs:

- `apply_theme()` from `core/styling.py`
- `init_state()` from `core/state.py`
- `render_top_nav()` from `core/nav.py`
- `render_sidebar()` from `core/nav.py`

### Session State Setup

`init_state()` initializes all important workflow variables if they do not already exist. These include:

- `raw_df`
- `target_col`
- `problem_type`
- `data_quality_report`
- `flagged_columns`
- `preprocessing_config`
- `fitted_preprocessor`
- `X_train`, `X_test`, `y_train`, `y_test`
- `trained_models`
- `experiment_log`
- `user_observations`

### Navigation and Sidebar Progress Logic

The Home page itself does not calculate progress directly. It calls `render_sidebar()` from `core/nav.py`, which checks:

- Whether `raw_df` exists -> Upload done.
- Whether `X_train` exists -> Preprocessing done.
- Whether `trained_models` is non-empty -> Models done.

The sidebar also has:

- Reset Pipeline button.
- Session log preview if saved experiment logs exist.

### Why This Page Matters

The Home page sets up the global app environment and gives users a clear mental model of the workflow before they begin.

## 2. Upload Page - `pages/1_upload.py`

### What the User Does

The user uploads a CSV file, previews the data, selects the target column, confirms the problem type, and runs sanity checks.

### CSV Upload Flow

The page uses:

```python
uploaded_file = st.file_uploader("Drop your dataset here (CSV)", type=["csv"])
df = pd.read_csv(uploaded_file)
```

Only CSV upload is implemented in the current UI. The Home page mentions CSV/Excel visually, but the actual uploader accepts CSV only.

### Target Selection

The user selects the target from `df.columns` using a selectbox.

### Classification/Regression Detection

The app guesses the problem type using:

- If target is numeric and has more than 20 unique values -> Regression.
- Otherwise -> Classification.

The user can override the detected choice with a radio button.

### Sanity Checks

When the user clicks "Run Sanity Checks", the page calls:

```python
results = run_upload_checks(df, target_col)
```

This function is in `core/sanity_checks.py` and internally uses validators from `utils/validators.py`.

Implemented upload checks:

- Minimum row count warning.
- Constant target blocker.
- Missing target warning.
- ID-like column warning.
- Leakage-risk column warning.
- Class imbalance warning.
- Datetime-like column warning.
- Data Quality Score calculation.

### Data Quality Score

The upload page receives:

```python
quality = results["data_quality"]
```

It displays:

- Score out of 100.
- Grade: Excellent, Good, Needs Attention, or High Risk.
- Quality factors in an expander if issues exist.

### Warnings and Blockers

Blockers stop the workflow. For example:

- Target column has only one unique value.

Warnings do not stop execution. Examples:

- Low row count.
- Missing target values.
- Possible ID columns.
- Possible leakage columns.
- Class imbalance.

### State Variables Saved

If checks pass without blockers, the page calls:

```python
set_raw_data(df, target_col, problem_type, results["flagged_cols"], quality)
```

This stores:

- `raw_df`
- `target_col`
- `problem_type`
- `flagged_columns`
- `data_quality_report`

It also clears downstream preprocessing/model state so old outputs do not remain after a new upload.

### Connection to Next Page

After upload, the EDA page can read `st.session_state.raw_df`, `target_col`, `problem_type`, and `data_quality_report`.

## 3. EDA Page - `pages/2_eda.py`

### What the User Does

The user explores the uploaded dataset through tabs:

- Summary
- Missing Values
- Correlation
- Feature Explorer
- AI Insights

If no data has been uploaded, the page stops and asks the user to upload data first.

### Summary Metrics

The Summary tab displays:

- Total rows.
- Total features.
- Missing cells.
- Problem type.

It also displays the Data Quality Score from `st.session_state.data_quality_report`.

### Data Quality Score Meaning

The EDA page shows the score and first few quality signals. This helps the user quickly understand whether the data is clean enough for modeling.

### Raw Preview and Statistics

The page shows:

- First 15 rows of the dataset.
- `df.describe(include="all").T`
- Target distribution chart.

### Missing Value Analysis

The Missing Values tab calculates:

```python
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
```

If missing values exist, it shows:

- Missing count table.
- Missing percentage table.
- Missing heatmap from `plots.plot_missing_heatmap(df)`.

If no missing values exist, it shows a clean-data message.

### Correlation Matrix

The Correlation tab selects numeric columns:

```python
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
```

The user chooses columns for correlation. If at least two numeric columns are selected, the app calls:

```python
plots.plot_correlation_matrix(df[selected_corr_cols])
```

### Feature Explorer

The Feature Explorer lets the user select one feature at a time.

If feature is numeric:

- Classification -> histogram colored by target.
- Regression -> scatter plot against target with OLS trendline.

If feature is categorical:

- Classification -> grouped bar chart.
- Regression -> box plot.

### Passive Observations / Insights

The AI Insights tab calls:

```python
hints = generate_hints(df, target_col, problem_type)
```

Implemented logic in `core/eda_hints.py`:

- Missing values: if total missing ratio is above 5%.
- Skewness: numeric features with absolute skewness above 2.0.
- Correlation: numeric feature pairs with correlation above 0.90.
- High-cardinality categoricals: categorical columns with more than 50 unique values but less than 90% of row count.

### Connection to Next Page

EDA does not mutate training data. It helps users decide which columns to drop and which preprocessing options to choose on the Preprocessing page.

## 4. Preprocessing Page - `pages/3_preprocessing.py`

### What the User Does

The user prepares data for training by selecting columns, configuring train-test split, choosing transformations, and building the preprocessing pipeline.

If no dataset is uploaded, the page stops.

### Bypass Preprocessing

The page has a toggle:

```python
skip_preprocessing = st.toggle("Bypass Preprocessing (Use raw data as-is)", value=False)
```

If enabled:

- The app drops only the target column from `X`.
- Encodes classification target labels if needed.
- Performs train-test split.
- Stores raw split data without a fitted preprocessor.

This mode assumes the dataset is already clean and model-compatible.

### Column Dropping

In normal mode, users can drop columns. Columns flagged during upload checks are selected by default:

```python
default=[c for c in flagged_cols if c in df.columns]
```

This is useful for ID-like, leakage-risk, or datetime-like columns flagged earlier.

### Train/Test Split

The user chooses:

- Test size from 0.1 to 0.5.
- Random seed.
- Stratify split if classification.

For classification:

```python
strat = y if stratify_toggle else None
```

The app calls `train_test_split()` before fitting preprocessing. This avoids data leakage.

### Target Encoding for Classification

If the target is object type and the problem is Classification, the page applies `LabelEncoder` and stores:

```python
st.session_state.target_mapping
```

This mapping is later used in Evaluation to display labels.

### Datetime Handling

The page automatically detects datetime-like columns in `X`.

For datetime columns, it creates:

- `_Year`
- `_Month`
- `_Day`
- `_DayOfWeek`

Then it drops the original datetime column.

For object columns, it tries parsing a sample of 50 values. If more than 50% parse successfully, it treats the column as datetime-like.

### Imputation

Numeric options:

- mean
- median
- constant
- KNN
- drop

Categorical options:

- mode
- constant
- drop

If "drop" is selected, rows with missing values in those column groups are dropped after train-test split.

### Encoding

Categorical encoding options:

- One-Hot Encoding
- Target Encoding
- Label Encoding through `OrdinalEncoder`

One-Hot is safer for nominal categories. Target Encoding can help high-cardinality categoricals. Label/Ordinal encoding can introduce artificial order and is warned about in the UI.

### Scaling

Numerical scaling options:

- None
- StandardScaler
- MinMaxScaler
- RobustScaler

### Feature Log Transforms

The user can select numeric features to log-transform. The page blocks log transform for selected columns containing values `<= 0`.

In the backend, `core/preprocessing.py` applies:

```python
FunctionTransformer(np.log1p)
```

### Target Transform

For regression only, the page provides:

- None
- Log Transform
- Yeo-Johnson

This value is stored in `preprocessing_config`. The actual model wrapping happens later in `core/models.py` using `TransformedTargetRegressor`.

### Preprocessing Pipeline Creation

When the user clicks "Build & Apply Pipeline":

1. Train-test split is performed first.
2. Drop strategy is applied if selected.
3. `build_preprocessor(num_cols, cat_cols, config)` creates a `ColumnTransformer`.
4. `apply_preprocessing(preprocessor, X_train, X_test, y_train)` fits only on train and transforms both train and test.
5. `set_preprocessed_data()` stores outputs.

Stored values:

- `fitted_preprocessor`
- `preprocessing_config`
- `is_preprocessing_skipped`
- `X_train`, `X_test`, `y_train`, `y_test`
- `models_stale = True`

### Why This Page Is Important

This page converts raw data into model-ready data while preventing preprocessing leakage.

## 5. Training Page - `pages/4_training.py`

### What the User Does

The user selects baseline models, trains them, then optionally tunes selected models with Optuna.

If preprocessing has not been completed, the page stops.

### Pre-Training Checks

The page calls:

```python
run_pre_training_checks(X_train, y_train)
```

Implemented checks:

- Training set has fewer than 50 rows -> warning.
- Training target has one unique value -> blocker.
- Feature set empty or all zero variance -> blocker.

### Classification Target Encoding

If classification target is not integer dtype, the Training page applies `LabelEncoder` and stores `target_mapping`.

### Baseline Models Available

Classification:

- Dummy
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- SVM
- KNN
- Naive Bayes
- AdaBoost

Regression:

- Dummy
- Ridge Regression
- Lasso
- ElasticNet
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor
- SVR
- KNN Regressor
- Gradient Boosting Regressor

### Model Selection Flow

The page loads model dictionary using:

```python
baseline_dict = get_baseline_models(problem_type)
```

The user selects models through a multiselect. Default selections include Dummy and common models.

### Training Pipeline

When "Compile Baselines" is clicked:

1. Existing trained models are cleared.
2. Selected model dictionary is created.
3. `train_baseline_models()` trains each model.
4. Predictions are created for train/test.
5. Probabilities are collected when available for classification.
6. Metrics are calculated using `evaluate_model()`.
7. Results are saved through `add_trained_model()`.

Stored for each model:

- model object
- predictions
- train metrics
- test metrics
- training time
- tuned status
- best params if tuned

### Metrics Calculation

Classification:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC when probabilities are available

Regression:

- MAE
- RMSE
- R2

### Dummy Baseline Purpose

Dummy models represent simple baseline behavior:

- Dummy Classifier uses class prior.
- Dummy Regressor predicts mean.

If real models barely beat Dummy, the data/features may not contain strong signal.

### Target Transformation During Training

If regression target transformation was selected, `core/models.py` wraps models with:

```python
TransformedTargetRegressor
```

Supported target transforms:

- Log Transform using `np.log1p` and `np.expm1`
- Yeo-Johnson using `PowerTransformer`

Predictions are returned on the original target scale.

### Optuna Tuning Logic

The tuning panel unlocks only after baseline models exist.

The user selects untuned non-Dummy models and chooses:

- Fast Search: 10 trials
- Balanced: 30 trials
- Deep Search: 100 trials
- Custom: user-defined trials

The UI also shows a tuning plan summary:

- number of models
- trials per model
- total trials
- search mode
- engine
- estimated runtime

### Custom Search Ranges

Search spaces come from `core/tuning_config.py`.

Implemented parameter UI types:

- `int_range`: slider for integer ranges.
- `float_log`: slider for log-scaled float ranges.
- `categorical`: multiselect for categorical options.

Examples:

- `n_estimators` uses integer ranges.
- `max_depth` uses integer ranges, with optional `None` for models that allow unlimited depth.
- `learning_rate`, `C`, and `alpha` use log-scaled float ranges.

### Optuna Backend

`core/models.py` uses:

- `optuna.create_study()`
- `TPESampler(seed=RANDOM_STATE)`
- `MedianPruner`
- `StratifiedKFold` for classification
- `KFold` for regression

Each trial:

1. Suggests parameters using `suggest_params()`.
2. Clones the base model.
3. Sets parameters.
4. Runs cross-validation.
5. Reports scores for pruning.

After tuning, the best model is refit on full training data.

### Best Parameter Storage

Tuned model results include:

```python
"best_params": study.best_params
```

The Training page passes this into:

```python
add_trained_model(..., best_params=res.get("best_params"))
```

These parameters appear later in Evaluation.

## 6. Evaluation Page - `pages/5_evaluation.py`

### What the User Does

The user reviews trained models, diagnostics, explainability, logs, PDF report, and model export.

If no models are trained, the page stops.

### Leaderboard Logic

The page builds a metrics table from `st.session_state.trained_models`.

For classification, the table includes:

- Test Acc
- Train Acc
- F1
- Precision
- Recall
- ROC-AUC

For regression, the table includes:

- Test R2
- Train R2
- MAE
- RMSE

If Dummy exists, it adds:

```python
Delta vs Dummy
```

### Best Model Selection

The app selects best model by:

- Classification: highest test Accuracy.
- Regression: highest test R2.

This model appears as the "Top Algorithm".

### Recommendation Logic

The page calls:

```python
generate_model_recommendation(models_dict, dummy_name, problem_type)
```

The recommendation uses:

- best test metric
- train metric
- train-test gap
- Dummy baseline score if available
- whether model is tuned

Runtime is stored but is not currently used as a recommendation criterion.

### Evaluation Signals

The page calls:

```python
generate_evaluation_signals()
```

Implemented signals:

- Large train-test gap -> possible overfitting.
- Very similar model scores -> feature quality may be limiting.
- Best model barely beats Dummy -> weak feature signal.
- Low classification recall -> possible minority class issue.

Thresholds come from `config.py`.

### Classification Charts

For classification, the Diagnostics tab can show:

- Confusion matrix.
- ROC curve for binary classification if model probabilities are stored.

The page uses `target_mapping` to map encoded labels back where possible.

### Regression Charts

For regression, the Diagnostics tab can show:

- Actual vs Predicted.
- Residuals vs Predicted.

### Best Hyperparameter Display

The Evaluation page shows best hyperparameters for tuned models by reading:

```python
model_data.get("best_params")
```

It displays a dataframe with:

- Model
- Hyperparameter
- Best Value

### SHAP and Explainability Logic

The Explainability tab lets the user select a model.

It uses:

- SHAP TreeExplainer for tree models.
- SHAP LinearExplainer for linear models.
- Native feature importances when available.
- Permutation importance fallback for unsupported algorithms.

If the model is a transformed regression model, it unwraps the fitted regressor using:

```python
explain_obj = getattr(model_obj, "regressor_", model_obj)
```

It samples up to 500 rows from `X_test`.

### Experiment Logs

The Run Logs tab allows the user to write observations and save a run.

Saved log fields include:

- Run number
- Problem type
- Model
- Primary metric
- Train score
- Test score
- Training time
- User observations
- Time

### PDF Report Generation

The Deployment Package tab creates `pdf_bytes` using:

```python
generate_pdf_report()
```

The PDF includes:

- dataset info
- preprocessing config
- best model
- metrics
- recommendation
- data quality report
- best hyperparameters
- evaluation signals
- user observations

### Model Export

The user selects a model and downloads it as `.pkl`.

The UI uses:

```python
pickle.dump(model_obj, buffer)
```

Important: active UI export downloads the selected model object. Full preprocessing-plus-model package export is not currently wired into the UI.

## Supporting Modules

## `core/state.py`

Manages Streamlit session state.

Important responsibilities:

- Initialize state keys.
- Store raw data and target settings.
- Store data quality report.
- Store preprocessing outputs.
- Store trained models.
- Store experiment logs.
- Clear downstream state when new data or preprocessing changes.

Why important:

- Streamlit reruns scripts frequently.
- Without session state, multi-page workflow data would be lost.
- It keeps upload, preprocessing, training, and evaluation connected.

## `core/models.py`

Contains:

- model registry
- baseline model creation
- baseline training
- target transformation wrapping
- Optuna parameter suggestion
- Optuna tuning

Why important:

- This is the main ML training engine.
- It separates modeling logic from Streamlit UI.

## `core/preprocessing.py`

Contains:

- `build_preprocessor()`
- `apply_preprocessing()`

It builds Scikit-learn `ColumnTransformer` pipelines for numeric and categorical columns.

Why important:

- Keeps transformation logic modular.
- Ensures train-only fitting and consistent test transformation.

## `core/evaluation.py`

Contains:

- `evaluate_model()`
- `generate_evaluation_signals()`
- `generate_model_recommendation()`

Why important:

- Centralizes metrics, warning signals, and recommendation explanation.

## `core/sanity_checks.py`

Coordinates upload and pre-training checks.

Upload checks return:

- blockers
- warnings
- flagged columns
- data quality report

Pre-training checks return:

- blockers
- warnings

Why important:

- Prevents invalid datasets and invalid feature sets from reaching training.

## `core/eda_hints.py`

Generates passive EDA insights.

Implemented hints:

- missing values
- numeric skewness
- high feature correlation
- high-cardinality categorical columns

Why important:

- Gives users analytical guidance without forcing decisions.

## `core/tuning_config.py`

Stores UI configuration for Optuna search spaces.

Includes:

- friendly parameter names
- parameter types
- min/max/default ranges
- help text

Why important:

- Keeps tuning UI metadata separate from tuning execution.

## `core/styling.py`

Injects custom CSS into Streamlit.

Styles:

- buttons
- inputs
- metrics
- tabs
- containers
- badges
- page headers
- dataframes

Why important:

- Gives the app a consistent dashboard feel.

## `utils/plots.py`

Contains Plotly chart functions for:

- target distribution
- missing heatmap
- correlation matrix
- feature distribution
- confusion matrix
- ROC curve
- precision-recall curve
- actual vs predicted
- residuals
- error histogram
- feature importance

Why important:

- Keeps visualization logic reusable and separate from pages.

## `utils/exporters.py`

Contains export helpers:

- Joblib pipeline serialization utility.
- JSON config export utility.
- CSV dataframe export utility.
- PDF report generation.

Current UI uses PDF generation. Current UI model export uses direct Pickle logic in `pages/5_evaluation.py`.

## `utils/validators.py`

Contains validation and data quality logic.

Important functions:

- row count check
- constant target check
- target missing check
- ID column detection
- leakage-risk detection
- class imbalance detection
- zero variance check
- datetime detection
- data quality score calculation

Why important:

- Provides the foundation for Upload diagnostics, Pre-training diagnostics, and Data Quality Score.

## Automated Insights in the App

## Data Quality Score

Detected by:

```python
calculate_data_quality_score(df, target_col)
```

Starts at 100 and subtracts penalties.

Thresholds and penalties:

| Issue | Threshold | Penalty |
|---|---:|---:|
| Very low row count | `< 50` rows | 15 |
| Small row count | `< 200` rows | 5 |
| Missing cells | `> 30%` | 25 |
| Missing cells | `> 10%` | 15 |
| Missing cells | `> 2%` | 5 |
| Duplicate rows | `> 20%` | 15 |
| Duplicate rows | `> 5%` | 7 |
| Target missing | `> 10%` | 20 |
| Target missing | `> 0%` | 8 |
| Constant features | per column capped | up to 12 |
| ID-like columns | per column capped | up to 12 |
| Leakage-risk columns | per column capped | up to 25 |
| Class imbalance | majority class `> 90%` | 12 |
| High-cardinality categoricals | per column capped | up to 10 |
| Datetime-like columns | per column capped | up to 5 |

Grades:

- 85-100: Excellent
- 70-84: Good
- 50-69: Needs Attention
- 0-49: High Risk

Why useful:

- Gives a fast health signal before modeling.
- Helps users decide whether to clean data or proceed carefully.

## Missingness Insights

Detected in:

- Upload checks through target missing checks.
- Data Quality Score through total missing-cell ratio.
- EDA Missing Values tab through per-column missing counts.
- EDA hints if total missing ratio is above 5%.

Why useful:

- Guides imputation and row-dropping choices.

## Correlation Warnings

Detected in:

```python
generate_hints()
```

Threshold:

- absolute correlation between numeric feature pairs above 0.90.

Why useful:

- Helps detect redundant features.

## Skewness Alerts

Detected in:

```python
numeric_df.skew()
```

Threshold:

- absolute skewness above 2.0.

Why useful:

- Suggests possible log transform for strictly positive numeric features.

## Leakage Warnings

Detected in:

```python
check_leakage()
```

Threshold:

- absolute correlation with numeric target above 0.95.

Why useful:

- Flags suspicious features that may artificially inflate model performance.

## Duplicate Warnings

Detected in:

```python
df.duplicated().mean()
```

Thresholds:

- above 5% duplicate rows: penalty and issue.
- above 20% duplicate rows: larger penalty.

Why useful:

- Duplicate rows can bias model training and evaluation.

## Overfitting Signals

Detected in:

```python
generate_evaluation_signals()
```

Threshold:

- train-test gap greater than `THRESHOLDS["train_test_gap"]`, currently 0.05.

Why useful:

- Helps identify models that may not generalize.

## Best Model Recommendation

Detected in:

```python
generate_model_recommendation()
```

Logic:

- classification: best test Accuracy.
- regression: best test R2.
- includes train-test gap.
- includes Dummy baseline improvement if Dummy exists.
- notes whether model is tuned or baseline.

Why useful:

- Converts leaderboard results into an explainable decision.

## Important Partial/Non-Implemented Notes

- Batch prediction page is not implemented.
- Full preprocessing-plus-model deployment package is not wired into UI.
- `utils/exporters.py` has a Joblib pipeline export helper, but active UI model export uses Pickle for selected model only.
- Dedicated outlier detection is not implemented.
- Groq LLM helper exists in `core/llm_insights.py`, but no current Streamlit page imports or calls it.
