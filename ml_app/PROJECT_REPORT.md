# Tabula AI - Professional Project Documentation Report

## 1. Title Page Content

**Project Title:** Tabula AI  
**Project Type:** End-to-End AutoML Dashboard for Tabular Data  
**Primary Domain:** Machine Learning, Data Analytics, Automated Model Training  
**Interface:** Streamlit Web Application  
**Core Language:** Python  
**Primary Libraries:** Streamlit, Pandas, NumPy, Scikit-learn, XGBoost, Optuna, Plotly, SHAP, FPDF, Joblib  

**Project Summary:**  
Tabula AI is a multi-page machine learning application that helps users move from raw tabular data to trained, evaluated, explained, and exportable machine learning models. The system provides data upload, sanity checking, data quality scoring, exploratory data analysis, preprocessing, model training, hyperparameter tuning, evaluation, explainability, model recommendation, PDF reporting, and deployment-oriented model export.

## 2. Abstract

Tabula AI is an end-to-end AutoML-style dashboard designed for tabular machine learning workflows. Many machine learning projects require repeated steps such as data loading, target selection, missing value handling, feature encoding, scaling, model training, hyperparameter tuning, evaluation, and deployment packaging. These steps are often scattered across notebooks or scripts, making the process difficult for beginners and repetitive for experienced users.

This project solves that problem by organizing the machine learning lifecycle into a guided Streamlit application. Users can upload a CSV dataset, choose a target variable, run dataset sanity checks, inspect a data quality score, explore data visually, configure preprocessing, train multiple baseline models, tune selected models using Optuna, evaluate results through metrics and visual diagnostics, inspect SHAP-based explainability where supported, receive a best model recommendation, and export model/report artifacts.

The system is built with a modular architecture. Page files handle the user workflow, `core` modules implement state management, preprocessing, modeling, tuning, evaluation, styling, navigation, and insights, while `utils` modules provide plotting, validation, timing, and export helpers. This separation makes the project easier to understand, test, maintain, and extend.

## 3. Introduction

Tabular data is one of the most common forms of real-world data. Business datasets, academic datasets, customer records, financial tables, healthcare records, employee data, sales data, and operational logs are often stored as rows and columns. Although modern machine learning libraries make modeling possible, building a correct workflow still requires careful design.

A typical machine learning project must answer several questions:

- Is the dataset large enough?
- Is the target variable valid?
- Are there missing values?
- Are there duplicate rows?
- Are there ID-like columns that may not generalize?
- Are there leakage-risk columns?
- Is the target imbalanced?
- Which features are numeric or categorical?
- Which preprocessing strategy should be used?
- Which models should be compared?
- Does the model beat a simple baseline?
- Is the model overfitting?
- Which hyperparameters worked best?
- Can the trained model be exported?

Tabula AI addresses these questions through an interactive workflow. Instead of hiding the pipeline inside a notebook, the system exposes each step through a clear page-based interface. This makes the project useful for learning, demonstration, project submission, viva explanation, and practical experimentation.

## 4. Project Overview

### Meaning of the Name

The name **Tabula AI** comes from the idea of working with tabular data. "Tabula" suggests a table, board, or structured surface where information is arranged. The name is appropriate because the system focuses on machine learning for structured datasets.

### Project Vision

The vision of Tabula AI is to make tabular machine learning more accessible, guided, and reliable. The project does not only train models; it also helps users inspect data quality, understand preprocessing choices, compare algorithms, identify risks, and prepare outputs for deployment or reporting.

### Main Objective

The main objective is to provide a complete no-code or low-code workflow for tabular machine learning:

- Upload a dataset.
- Select a prediction target.
- Detect classification or regression.
- Run sanity checks.
- Score data quality.
- Explore the dataset.
- Configure preprocessing.
- Train baseline models.
- Tune selected models with Optuna.
- Compare train/test metrics.
- Explain model behavior.
- Recommend a model.
- Export model and PDF report artifacts.

### Target Users

Tabula AI is designed for:

- Students building final year or academic machine learning projects.
- Beginners learning the ML lifecycle.
- Data analysts who want quick tabular modeling.
- Instructors demonstrating AutoML concepts.
- Interview candidates explaining an end-to-end ML system.
- Small teams prototyping models on structured datasets.

## 5. Problem Statement

Machine learning workflows on tabular data are often repetitive and error-prone. A user must load data, inspect column types, identify the target, handle missing values, encode categorical variables, scale numeric features, split data correctly, train models, compare metrics, tune hyperparameters, and prepare results for presentation or deployment.

Several common problems appear in basic machine learning projects:

- Preprocessing is sometimes fitted before train-test split, causing data leakage.
- Models are trained without comparing against a Dummy baseline.
- Users rely only on accuracy and ignore overfitting or class imbalance.
- Hyperparameters are manually chosen without systematic search.
- Model evaluation is not explained visually.
- Exported models may not be accompanied by documentation.
- Data quality risks are not summarized clearly.

Tabula AI solves these issues by converting the workflow into a structured dashboard. It guides users from data upload to model export while preserving important machine learning practices such as sanity checks, leakage-aware preprocessing, baseline comparison, cross-validation, Optuna optimization, and explainability.

## 6. Objectives

The project objectives are:

- Build a professional multi-page Streamlit application for tabular ML.
- Support CSV data upload and target selection.
- Automatically infer classification or regression based on target values.
- Run sanity checks before training.
- Generate a data quality score with explainable penalties.
- Provide exploratory visual analytics using Plotly.
- Allow configurable preprocessing for numeric and categorical features.
- Support target transformation for skewed regression targets.
- Train multiple baseline classification and regression models.
- Tune models with Optuna using presets and custom search ranges.
- Display best hyperparameters in the Evaluation section.
- Evaluate models using task-appropriate metrics.
- Generate model recommendation explanations.
- Provide SHAP or feature-importance-based explainability.
- Export selected trained models as `.pkl` files.
- Generate downloadable PDF reports.
- Maintain a clean, modular, and extensible codebase.

## 7. Real-World Use Cases

Tabula AI can be used for many structured-data problems:

| Use Case | Example Target | Problem Type |
|---|---:|---|
| Customer churn prediction | Churn / No Churn | Classification |
| Loan approval prediction | Approved / Rejected | Classification |
| Employee attrition analysis | Attrition status | Classification |
| House price prediction | Sale price | Regression |
| Sales forecasting from tabular features | Sales amount | Regression |
| Insurance charge prediction | Claim amount | Regression |
| Marketing response prediction | Responded / Not Responded | Classification |
| Academic dataset experimentation | Any selected target | Classification or Regression |

The project is especially useful when a user has a CSV file and wants to quickly understand whether a machine learning model can learn useful patterns from it.

## 8. Technology Stack

| Technology | Role in Project |
|---|---|
| Python | Main programming language for application and ML logic. |
| Streamlit | Multi-page web dashboard and interactive UI. |
| Pandas | CSV loading, dataframe manipulation, summaries, metric tables. |
| NumPy | Numeric operations, transformations, array handling. |
| Scikit-learn | Preprocessing, models, metrics, train-test split, cross-validation, target transformation. |
| XGBoost | Gradient boosting models for classification and regression. |
| Optuna | Bayesian hyperparameter optimization with TPE sampler and pruning. |
| Plotly | Interactive EDA and evaluation visualizations. |
| SHAP | Model explainability for tree and linear models. |
| Matplotlib | Rendering SHAP plots in Streamlit. |
| FPDF | PDF report generation. |
| Joblib | Utility support for serializing pipelines. |
| Pickle | Active UI export of selected trained models. |
| Statsmodels | Supports statistical plotting/trendline functionality used by Plotly. |
| Groq | Present only for the optional helper in `core/llm_insights.py`; it is not integrated into the active Streamlit workflow. |

### Why This Stack Is Appropriate

Python is the standard ecosystem for data science. Streamlit is suitable because the project is an ML dashboard, not a general-purpose web application. Scikit-learn provides reliable reusable abstractions such as `Pipeline`, `ColumnTransformer`, `fit`, `predict`, and metrics. Optuna improves hyperparameter tuning compared to manual search. Plotly and SHAP make the project easier to explain visually and analytically.

## 9. Full System Architecture

Tabula AI follows a modular architecture:

```text
User Interface Layer
    app.py
    pages/1_upload.py
    pages/2_eda.py
    pages/3_preprocessing.py
    pages/4_training.py
    pages/5_evaluation.py

Application State Layer
    core/state.py

Core ML Logic Layer
    core/preprocessing.py
    core/models.py
    core/evaluation.py
    core/tuning_config.py

Validation and Insight Layer
    core/sanity_checks.py
    core/eda_hints.py
    utils/validators.py

Visualization and Export Layer
    utils/plots.py
    utils/exporters.py

UI Support Layer
    core/nav.py
    core/styling.py

Configuration Layer
    config.py
    .streamlit/config.toml
    requirements.txt
```

### Design Rationale

The architecture separates UI pages from backend logic. This is useful because Streamlit pages can focus on presentation and user interaction, while the `core` and `utils` modules hold reusable logic. For example, preprocessing is not written directly inside model training code; it is separated into `core/preprocessing.py`. Similarly, evaluation metrics and recommendation logic are centralized in `core/evaluation.py`.

This modularity makes the project easier to explain in viva because every file has a clear responsibility.

## 10. Folder Structure

```text
ml_app/
|-- app.py
|-- config.py
|-- requirements.txt
|-- PROJECT_REPORT.md
|-- .streamlit/
|   |-- config.toml
|-- pages/
|   |-- 1_upload.py
|   |-- 2_eda.py
|   |-- 3_preprocessing.py
|   |-- 4_training.py
|   |-- 5_evaluation.py
|-- core/
|   |-- eda_hints.py
|   |-- evaluation.py
|   |-- llm_insights.py
|   |-- models.py
|   |-- nav.py
|   |-- preprocessing.py
|   |-- sanity_checks.py
|   |-- state.py
|   |-- styling.py
|   |-- tuning_config.py
|-- utils/
|   |-- exporters.py
|   |-- plots.py
|   |-- timer.py
|   |-- validators.py
```

Python-generated `__pycache__` folders are present but are not project source modules. They contain bytecode cache files generated automatically by Python.

## 11. File-by-File Breakdown

### `app.py`

**Why it exists:**  
This is the main landing page of Tabula AI.

**Main purpose:**  
It introduces the project, applies the theme, initializes session state, renders navigation, and displays a polished overview of the platform features and ML workflow.

**Key behavior:**

- Calls `st.set_page_config()`.
- Applies the shared theme using `apply_theme()`.
- Initializes shared state using `init_state()`.
- Renders top navigation and sidebar through `core.nav`.
- Displays the hero section, workflow overview, feature cards, and platform value propositions.

**Interactions:**  
Imports `init_state` from `core/state.py`, `render_top_nav` and `render_sidebar` from `core/nav.py`, and `apply_theme` from `core/styling.py`.

**Value added:**  
It gives the project a professional first impression and helps users understand the workflow before starting.

### `config.py`

**Why it exists:**  
It stores global constants and configuration values.

**Main purpose:**  
Centralize model registry names, tuning defaults, random state, cross-validation folds, and diagnostic thresholds.

**Key variables:**

- `MODEL_REGISTRY`
- `N_ITER_SEARCH`
- `CV_FOLDS`
- `RANDOM_STATE`
- `THRESHOLDS`

**Interactions:**  
Used by `core/models.py` for tuning and random state, and by `core/evaluation.py` for diagnostic threshold rules.

**Value added:**  
Central configuration avoids scattering important constants across the application.

### `requirements.txt`

**Why it exists:**  
It defines the Python dependencies needed to install and run the project.

**Main purpose:**  
Make environment setup reproducible.

**Value added:**  
It allows evaluators or users to recreate the software environment.

### `.streamlit/config.toml`

**Why it exists:**  
It configures Streamlit behavior.

**Main purpose:**  
It disables Streamlit's default sidebar page navigation using:

```toml
[client]
showSidebarNavigation = false
```

**Value added:**  
The project uses custom navigation in `core/nav.py`, so hiding default navigation creates a cleaner user experience.

### `pages/1_upload.py`

**Why it exists:**  
This page handles dataset ingestion and initial validation.

**Main purpose:**

- Upload CSV files.
- Preview uploaded data.
- Show schema/data types.
- Select target variable.
- Detect classification or regression.
- Run sanity checks.
- Display Data Quality Score.
- Store raw data and metadata in session state.

**Key functions used:**

- `pd.read_csv()`
- `run_upload_checks()`
- `set_raw_data()`

**Interactions:**  
Uses `core/sanity_checks.py` for validation and `core/state.py` for storing dataset state. It also uses navigation and styling modules.

**Value added:**  
It prevents invalid data from entering the ML pipeline and gives the user immediate feedback about dataset quality.

### `pages/2_eda.py`

**Why it exists:**  
This page provides exploratory data analysis.

**Main purpose:**

- Show dataset summary metrics.
- Display Data Quality Score summary.
- Show raw preview and descriptive statistics.
- Visualize target distribution.
- Analyze missing values.
- Build correlation matrix.
- Explore individual feature distributions.
- Display heuristic data insights.

**Key functions used:**

- `plots.plot_target_distribution()`
- `plots.plot_missing_heatmap()`
- `plots.plot_correlation_matrix()`
- `plots.plot_feature_distribution()`
- `generate_hints()`

**Interactions:**  
Reads uploaded dataset and metadata from `st.session_state`. Uses `utils/plots.py` and `core/eda_hints.py`.

**Value added:**  
It helps users understand data patterns before making preprocessing and modeling decisions.

### `pages/3_preprocessing.py`

**Why it exists:**  
This page turns raw data into model-ready training and testing sets.

**Main purpose:**

- Allow feature dropping.
- Configure train-test split.
- Support optional preprocessing bypass.
- Encode classification target labels.
- Auto-extract datetime features.
- Select imputation, encoding, scaling, feature log transforms, and target transformations.
- Build and apply a Scikit-learn preprocessing pipeline.

**Key features:**

- Numeric imputation: mean, median, constant, KNN, or drop.
- Categorical imputation: mode, constant, or drop.
- Encoding: One-Hot Encoding, Target Encoding, Label/Ordinal Encoding.
- Scaling: none, StandardScaler, MinMaxScaler, RobustScaler.
- Feature log transform for selected numeric features.
- Target transformation for regression: None, Log Transform, Yeo-Johnson.
- Train-test split before fitting transformations.

**Interactions:**  
Uses `core/preprocessing.py` to build and apply transformations and `core/state.py` to store processed data.

**Value added:**  
The page prevents data leakage by splitting data before fitting preprocessing. This is a strong design decision because the test set must remain unseen until evaluation.

### `pages/4_training.py`

**Why it exists:**  
This page trains baseline models and tuned models.

**Main purpose:**

- Validate preprocessed data before training.
- Select baseline models.
- Train classification or regression models.
- Display tuning controls.
- Run Optuna optimization.
- Save model objects, predictions, metrics, best parameters, and training time.

**Key functions used:**

- `get_baseline_models()`
- `train_baseline_models()`
- `tune_models()`
- `evaluate_model()`
- `add_trained_model()`
- `clear_trained_models()`
- `run_pre_training_checks()`

**Current tuning features:**

- Fast, Balanced, Deep, and Custom tuning presets.
- Custom trial count.
- Model-specific tuning cards.
- Integer range sliders for parameters such as `n_estimators` and `max_depth`.
- Float log sliders for parameters such as `learning_rate`, `C`, and `alpha`.
- Optional `None` depth for tree and random forest models where valid.

**Value added:**  
This page separates baseline training from hyperparameter optimization. That is useful because baseline models establish whether advanced tuning is actually improving performance.

### `pages/5_evaluation.py`

**Why it exists:**  
This page evaluates models, explains results, records experiments, and exports artifacts.

**Main purpose:**

- Display best model and best metric.
- Compare models in a leaderboard.
- Show model recommendation explanation.
- Display best hyperparameters for tuned models.
- Generate diagnostics and warning signals.
- Show visual diagnostics.
- Provide SHAP/feature importance explainability.
- Store run logs.
- Generate downloadable PDF report.
- Export selected model as `.pkl`.

**Key functions used:**

- `generate_evaluation_signals()`
- `generate_model_recommendation()`
- `generate_pdf_report()`
- Plotting functions from `utils/plots.py`
- `add_experiment_log()`

**Value added:**  
It turns trained model outputs into a decision-making dashboard. It explains not only what model performed best, but also why it is recommended.

### `core/state.py`

**Why it exists:**  
Streamlit reruns scripts after interactions. `state.py` centralizes session state so the multi-page workflow behaves like one connected application.

**Main purpose:**

- Initialize state keys.
- Store raw data, target, problem type, and data quality report.
- Store preprocessing configuration and outputs.
- Store trained models.
- Store run logs and user observations.
- Reset downstream workflow when upstream data changes.

**Key functions:**

- `init_state()`
- `set_raw_data()`
- `set_preprocessed_data()`
- `add_trained_model()`
- `clear_trained_models()`
- `add_experiment_log()`
- `reset_preprocessing_and_models()`
- `full_reset()`

**Why this design is smart:**  
ML workflows are sequential. If a user uploads new data or changes preprocessing, old trained models are no longer valid. Centralized state management helps avoid inconsistent results.

### `core/preprocessing.py`

**Why it exists:**  
It contains reusable preprocessing pipeline logic.

**Main purpose:**

- Build numeric and categorical preprocessing pipelines.
- Use `ColumnTransformer` to apply transformations by column type.
- Fit preprocessing on training data and transform both train and test data.

**Key functions:**

- `build_preprocessor()`
- `apply_preprocessing()`

**Key tools used:**

- `SimpleImputer`
- `KNNImputer`
- `StandardScaler`
- `MinMaxScaler`
- `RobustScaler`
- `OneHotEncoder`
- `OrdinalEncoder`
- `TargetEncoder`
- `FunctionTransformer`
- `ColumnTransformer`
- `Pipeline`

**Value added:**  
Separating preprocessing from UI code makes transformation logic easier to maintain and reuse.

### `core/models.py`

**Why it exists:**  
It contains model definitions, training logic, target transformation wrapping, and Optuna tuning logic.

**Main purpose:**

- Provide model dictionaries for classification and regression.
- Train selected baseline models.
- Wrap regression models with target transformation when selected.
- Suggest hyperparameters to Optuna.
- Tune selected models using cross-validation.
- Refit best tuned models on the full training set.

**Key functions:**

- `wrap_regression_target()`
- `get_baseline_models()`
- `train_baseline_models()`
- `suggest_params()`
- `tune_models()`

**Supported classification models:**

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- SVM
- KNN
- Naive Bayes
- AdaBoost

**Supported regression models:**

- Dummy Regressor
- Ridge Regression
- Lasso
- ElasticNet
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor
- SVR
- KNN Regressor
- Gradient Boosting Regressor

**Value added:**  
This module is the main ML engine of the project.

### `core/evaluation.py`

**Why it exists:**  
It centralizes model metric calculation, evaluation signals, and recommendation logic.

**Main purpose:**

- Calculate classification and regression metrics.
- Generate passive evaluation signals.
- Recommend the best model with explanation.

**Key functions:**

- `evaluate_model()`
- `generate_evaluation_signals()`
- `generate_model_recommendation()`

**Implemented evaluation signals:**

- Large train-test gap.
- Models performing very similarly.
- Best model barely beating Dummy baseline.
- Low recall in classification.

**Value added:**  
Centralized evaluation logic keeps metrics and recommendations consistent across the app.

### `core/sanity_checks.py`

**Why it exists:**  
It orchestrates upload-time and pre-training checks.

**Main purpose:**

- Run checks after upload.
- Return blockers, warnings, flagged columns, and data quality score.
- Run checks before model training.

**Key functions:**

- `run_upload_checks()`
- `run_pre_training_checks()`

**Value added:**  
It protects the workflow from obvious data and modeling failures.

### `core/eda_hints.py`

**Why it exists:**  
It generates heuristic observations for EDA.

**Main purpose:**

- Detect missing value patterns.
- Detect highly skewed numeric features.
- Detect high correlations between numeric features.
- Detect high-cardinality categorical columns.

**Key function:**

- `generate_hints()`

**Value added:**  
It gives users guided observations without forcing automatic decisions.

### `core/tuning_config.py`

**Why it exists:**  
It stores model-specific tuning UI metadata.

**Main purpose:**

- Define user-friendly tuning controls.
- Define parameter ranges and help text.
- Keep UI tuning configuration separate from Optuna execution logic.

**Important object:**

- `TUNING_UI_CONFIG`

**Implemented tuning control types:**

- `int_range`
- `float_log`
- `categorical`

**Value added:**  
The tuning UI can be modified without rewriting the training engine.

### `core/nav.py`

**Why it exists:**  
It defines reusable navigation components.

**Main purpose:**

- Render top navigation links.
- Render sidebar pipeline status.
- Provide reset functionality.
- Show session logs in the sidebar.

**Key functions:**

- `render_top_nav()`
- `render_sidebar()`

**Value added:**  
It keeps navigation consistent across all pages.

### `core/styling.py`

**Why it exists:**  
It injects custom CSS for the Streamlit UI.

**Main purpose:**

- Apply typography and button styling.
- Style inputs, cards, metrics, tabs, sidebars, badges, and dataframes.
- Create a more polished dashboard appearance.

**Key function:**

- `apply_theme()`

**Value added:**  
It makes the application feel more professional than a default Streamlit prototype.

### `core/llm_insights.py`

**Why it exists:**  
It provides optional Groq-powered executive summary generation as a helper module.

**Main purpose:**

- Read `GROQ_API_KEY`.
- Send model metrics and feature context to a Groq LLM if the helper is called.
- Generate a non-technical executive summary from supplied metrics.

**Key function:**

- `generate_executive_summary()`

**Implementation status:**  
The helper exists in the repository, but no current Streamlit page imports or calls it. Therefore, Groq should be understood as a prepared optional extension, not an active user-facing feature.

### `utils/validators.py`

**Why it exists:**  
It contains reusable validation and data quality functions.

**Main purpose:**

- Check dataset quality.
- Detect target issues.
- Detect ID-like columns.
- Detect leakage-risk columns.
- Detect class imbalance.
- Detect zero-variance features.
- Detect datetime-like columns.
- Calculate Data Quality Score.

**Key functions:**

- `check_min_rows()`
- `check_target_constant()`
- `check_target_missing()`
- `check_id_columns()`
- `check_leakage()`
- `check_class_imbalance()`
- `check_zero_variance()`
- `check_datetime_columns()`
- `calculate_data_quality_score()`

**Value added:**  
The module gives the platform a reusable validation foundation.

### `utils/plots.py`

**Why it exists:**  
It centralizes Plotly chart generation.

**Main purpose:**

- Generate EDA charts.
- Generate evaluation charts.
- Generate feature importance plots.

**Key functions:**

- `plot_target_distribution()`
- `plot_missing_heatmap()`
- `plot_correlation_matrix()`
- `plot_feature_distribution()`
- `plot_confusion_matrix()`
- `plot_roc_curve()`
- `plot_pr_curve()`
- `plot_actual_vs_predicted()`
- `plot_residuals()`
- `plot_error_histogram()`
- `plot_feature_importance()`

**Value added:**  
It avoids duplicating plotting code across pages.

### `utils/exporters.py`

**Why it exists:**  
It provides export utilities.

**Main purpose:**

- Export pipelines using Joblib.
- Export configuration JSON.
- Export dataframes as CSV.
- Generate PDF reports.

**Key functions:**

- `export_pipeline_joblib()`
- `export_config_json()`
- `export_csv()`
- `generate_pdf_report()`

**Implementation status:**  
PDF generation is wired into the Evaluation page. Pipeline Joblib export exists as a utility, while the active UI currently exports the selected model object as `.pkl`.

### `utils/timer.py`

**Why it exists:**  
It provides a reusable context manager for measuring runtime.

**Key function:**

- `timer()`

**Value added:**  
It enables training time to be stored with trained model results.

## 12. Module Interaction Flow

The core interaction flow is:

```text
Upload Page
  -> core.sanity_checks
  -> utils.validators
  -> core.state

EDA Page
  -> core.state
  -> utils.plots
  -> core.eda_hints

Preprocessing Page
  -> core.preprocessing
  -> sklearn train_test_split
  -> core.state

Training Page
  -> core.models
  -> core.evaluation
  -> core.tuning_config
  -> utils.timer
  -> core.state

Evaluation Page
  -> core.evaluation
  -> utils.plots
  -> utils.exporters
  -> core.state
```

This flow keeps the system structured. Pages are responsible for UI, while reusable logic remains inside modules.

## 13. User Workflow Across Pages

### Home Page

The user sees the Tabula AI landing screen, workflow overview, and feature cards. The page explains the main pipeline: upload, explore, prepare, train, and deploy.

### Upload Page

The user uploads a CSV dataset, previews records, checks schema, selects the target column, and confirms classification or regression. After clicking the sanity check button, the app displays diagnostics and a data quality score.

### EDA Page

The user explores:

- Dataset summary.
- Data quality score.
- Raw preview.
- Summary statistics.
- Target distribution.
- Missing values.
- Correlation matrix.
- Feature distributions.
- Automated insights.

### Preprocessing Page

The user configures feature selection, train-test split, imputers, encoders, scalers, feature log transforms, and regression target transformation. The system then creates train and test sets and applies preprocessing safely.

### Training Page

The user trains baseline models first. After baselines exist, the user can tune selected models with Optuna using tuning presets and custom search ranges.

### Evaluation Page

The user compares trained models, reviews diagnostics, sees a recommendation explanation, inspects best hyperparameters, views visual diagnostics, explores SHAP explanations where supported, saves run notes, downloads a PDF report, and exports a model `.pkl`.

## 14. Machine Learning Pipeline Flow

```text
CSV Upload
  -> Target Selection
  -> Sanity Checks and Data Quality Score
  -> EDA and Insights
  -> Feature Selection
  -> Train-Test Split
  -> Preprocessing Fit on Training Data
  -> Transform Train/Test
  -> Baseline Training
  -> Optuna Tuning
  -> Evaluation
  -> Recommendation and Explainability
  -> PDF / Model Export
```

The most important design decision is that preprocessing is fitted after train-test split. This avoids using test-set information during training.

## 15. Preprocessing Engine

The preprocessing engine is implemented through `pages/3_preprocessing.py` and `core/preprocessing.py`.

### Numeric Processing

Supported numeric imputation:

- Mean
- Median
- Constant fill with 0
- KNN imputation
- Drop rows with missing numeric values

Supported scaling:

- None
- StandardScaler
- MinMaxScaler
- RobustScaler

Supported numeric feature transformation:

- Optional `log1p` transform for selected positive numeric features.

### Categorical Processing

Supported categorical imputation:

- Most frequent value
- Constant value `"missing"`
- Drop rows with missing categorical values

Supported encoding:

- One-Hot Encoding
- Ordinal Encoding for label-style encoding
- Target Encoding

### Datetime Handling

Datetime-like columns are identified and transformed into:

- Year
- Month
- Day
- Day of week

This is useful because raw datetime strings cannot be directly used by most models.

### Regression Target Transformation

For regression tasks, the app supports:

- None
- Log Transform
- Yeo-Johnson

The model layer uses `TransformedTargetRegressor`, so models train on the transformed target but predictions are converted back to the original target scale before evaluation. This makes metrics easier to interpret.

## 16. Model Training Engine

The training engine is implemented in `core/models.py` and triggered by `pages/4_training.py`.

### Classification Models

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- SVM
- KNN
- Naive Bayes
- AdaBoost

### Regression Models

- Dummy Regressor
- Ridge Regression
- Lasso
- ElasticNet
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor
- SVR
- KNN Regressor
- Gradient Boosting Regressor

### Why Dummy Models Matter

Dummy models provide a baseline. A model that does not beat the Dummy baseline may not be learning meaningful patterns. This is an important professional practice because it prevents overvaluing complex models.

### Runtime Tracking

The `timer()` context manager records training time. Runtime is stored with model results and shown indirectly in experiment logs and tuning plan estimates.

## 17. Hyperparameter Tuning System

Tabula AI uses Optuna for hyperparameter tuning.

### Tuning Workflow

1. User trains baseline models.
2. User selects models to tune.
3. User chooses a tuning preset.
4. User optionally adjusts search ranges.
5. Optuna creates trials.
6. Each trial trains and validates a model through cross-validation.
7. Optuna uses TPE sampling and MedianPruner.
8. Best parameters are selected.
9. Best model is refitted on the full training data.
10. Tuned model is evaluated and stored.

### Tuning Presets

The UI provides:

- Fast Search: 10 trials.
- Balanced: 30 trials.
- Deep Search: 100 trials.
- Custom: user-controlled trials.

### Custom Search Ranges

The current code supports:

- `suggest_int()` for integer parameters such as `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, and `n_neighbors`.
- `suggest_float(..., log=True)` for parameters such as `learning_rate`, `C`, and `alpha`.
- `suggest_float()` for XGBoost subsampling parameters.
- `suggest_categorical()` for truly categorical options such as kernel, weights, and penalty.

### Best Hyperparameter Display

Best parameters returned by Optuna are saved through `add_trained_model()` and shown in the Evaluation page under Best Hyperparameters.

## 18. Evaluation and Explainability System

### Classification Metrics

The project calculates:

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC where probabilities are available and compatible

For multiclass classification, macro averaging is used for precision, recall, and F1.

### Regression Metrics

The project calculates:

- MAE
- RMSE
- R2

### Visual Diagnostics

Classification:

- Confusion matrix.
- ROC curve for binary classification when probability outputs exist.

Regression:

- Actual vs Predicted plot.
- Residual plot.

### Explainability

The Evaluation page supports:

- SHAP TreeExplainer for tree-based models.
- SHAP LinearExplainer for models with coefficients.
- Feature importance plot for models with `feature_importances_`.

SHAP adds trust by helping users understand which features influence predictions. In academic and interview settings, this is important because the project can explain model behavior, not only report scores.

## 19. Insights and Analytics Engine

Tabula AI includes several implemented insight mechanisms.

### Data Quality Insights

**What it detects:**  
Overall dataset quality based on row count, missing values, duplicates, target missingness, constant columns, ID-like columns, leakage-risk columns, class imbalance, high-cardinality categorical features, and datetime-like columns.

**Why it matters:**  
Poor data quality can make model results unreliable.

**How it is calculated:**  
Implemented in `calculate_data_quality_score()` in `utils/validators.py`.

**How it helps decisions:**  
It tells users whether to clean data, drop columns, handle missingness, or be cautious about results.

### Missing Value Insights

**What it detects:**  
Missing cells across the dataset and missing target values.

**Why it matters:**  
Missing values can break models or bias results.

**How it is calculated:**  
EDA uses `df.isnull()` and the data quality scorer uses overall missing-cell ratio.

**Decision value:**  
Guides imputation choices in preprocessing.

### Duplicate Row Detection

**What it detects:**  
Duplicate row ratio.

**Why it matters:**  
Duplicates can distort model training and evaluation.

**How it is calculated:**  
`df.duplicated().mean()` inside `calculate_data_quality_score()`.

**Decision value:**  
Signals whether the dataset may need deduplication.

### Target Imbalance Warnings

**What it detects:**  
Classification targets where one class occupies more than 90 percent of the dataset.

**Why it matters:**  
Accuracy can be misleading in imbalanced datasets.

**How it is calculated:**  
`check_class_imbalance()` calculates normalized target value counts.

**Decision value:**  
Encourages users to consider recall, F1, stratification, or class-balancing strategies.

### Potential Leakage Detection

**What it detects:**  
Numeric features with absolute correlation greater than 0.95 with the numeric target.

**Why it matters:**  
Leakage can produce unrealistically high model scores.

**How it is calculated:**  
`check_leakage()` calculates numeric correlations with the target.

**Decision value:**  
Flags columns that should be reviewed before training.

### ID-like Column Detection

**What it detects:**  
Columns with near-unique or fully unique values.

**Why it matters:**  
ID columns usually do not generalize to new data.

**How it is calculated:**  
`check_id_columns()` checks unique count relative to row count.

**Decision value:**  
Flagged columns are selected by default for dropping in preprocessing.

### Correlation Insights

**What it detects:**  
Highly correlated numeric feature pairs.

**Why it matters:**  
Highly redundant features can complicate models and interpretation.

**How it is calculated:**  
`generate_hints()` computes absolute correlation and flags pairs above 0.90.

**Decision value:**  
Suggests that one of the correlated features may be removable.

### Skewness Detection

**What it detects:**  
Highly skewed numeric input features.

**Why it matters:**  
Skewed features can reduce performance for some models.

**How it is calculated:**  
`generate_hints()` uses Pandas skewness and flags absolute skewness greater than 2.0.

**Decision value:**  
Suggests log transformation when values are strictly positive.

### Datetime Feature Opportunities

**What it detects:**  
Datetime-like columns.

**Why it matters:**  
Raw datetime strings are not directly useful for most models, but derived parts can be predictive.

**How it is calculated:**  
`check_datetime_columns()` attempts datetime parsing on sample values.

**Decision value:**  
Preprocessing extracts year, month, day, and day of week.

### Zero Variance Checks

**What it detects:**  
Empty feature sets or all-zero-variance features after preprocessing.

**Why it matters:**  
Models cannot learn meaningful patterns if all features have no variation.

**How it is calculated:**  
`check_zero_variance()` checks feature variance.

**Decision value:**  
Blocks training when the feature set is invalid.

### Model Overfitting Signals

**What it detects:**  
Large train-test metric gap.

**Why it matters:**  
A large gap suggests the model may memorize training data.

**How it is calculated:**  
`generate_evaluation_signals()` compares train and test Accuracy or R2 against `THRESHOLDS["train_test_gap"]`.

**Decision value:**  
Encourages simpler models, more regularization, or better validation.

### Weak Improvement Over Dummy Baseline

**What it detects:**  
Best model barely beating Dummy baseline.

**Why it matters:**  
If a complex model barely beats a trivial baseline, feature quality may be poor.

**How it is calculated:**  
Compares best test metric against Dummy score using `THRESHOLDS["barely_beats_dummy"]`.

**Decision value:**  
Encourages feature engineering or data review.

### Similar Model Performance

**What it detects:**  
All models performing within a very small metric range.

**Why it matters:**  
If all models perform similarly, the limiting factor may be data quality or feature signal.

**How it is calculated:**  
Compares max and min model scores against `THRESHOLDS["models_similar_range"]`.

**Decision value:**  
Helps users avoid unnecessary model complexity.

### Low Recall Signal

**What it detects:**  
Low classification recall.

**Why it matters:**  
In imbalanced problems, recall may be more important than accuracy.

**How it is calculated:**  
Checks model recall against `THRESHOLDS["low_minority_recall"]`.

**Decision value:**  
Encourages attention to minority class performance.

### Best Model Recommendation

**What it detects:**  
The model with the best test Accuracy or R2.

**Why it matters:**  
Users need a clear reason for selecting a model.

**How it is calculated:**  
`generate_model_recommendation()` uses test score, train score, train-test gap, Dummy baseline comparison, and tuning status.

**Decision value:**  
Turns raw leaderboard values into an explanation.

### SHAP Top Drivers

**What it detects:**  
Feature contribution patterns for supported models.

**Why it matters:**  
It improves model transparency.

**How it is calculated:**  
The Evaluation page uses SHAP explainers for tree and linear models on a sample of up to 500 test rows.

**Decision value:**  
Helps users explain which features drive predictions.

### Runtime and Training Efficiency Insights

**What it detects:**  
Model training duration and estimated tuning runtime.

**Why it matters:**  
Runtime affects practical model selection.

**How it is calculated:**  
Training time is measured using `utils/timer.py`; tuning runtime estimate is based on the selected number of trials.

**Decision value:**  
Helps users balance performance and computational cost.

### Not Implemented as Current Features

The code does not currently implement dedicated outlier/anomaly penalties in the Data Quality Score. It also does not implement a separate invalid datatype scoring penalty beyond datetime-like detection and normal dtype handling.

## 20. Data Quality Score Methodology

The Data Quality Score is implemented in `utils/validators.py` inside `calculate_data_quality_score()`. It starts from 100 and subtracts penalties based on detected issues. The final score is clamped between 0 and 100.

### Scoring Factors

| Factor | Logic | Penalty |
|---|---|---:|
| Low row count | `< 50` rows | 15 |
| Small row count | `< 200` rows | 5 |
| Missing cells | `> 30%` | 25 |
| Missing cells | `> 10%` | 15 |
| Missing cells | `> 2%` | 5 |
| Duplicate rows | `> 20%` | 15 |
| Duplicate rows | `> 5%` | 7 |
| Target missingness | `> 10%` | 20 |
| Target missingness | `> 0%` | 8 |
| Constant features | 3 per column, capped | up to 12 |
| ID-like features | 4 per column, capped | up to 12 |
| Leakage-risk features | 10 per column, capped | up to 25 |
| Class imbalance | majority class `> 90%` | 12 |
| High-cardinality categorical features | 3 per column, capped | up to 10 |
| Datetime-like features | 1 per column, capped | up to 5 |

### Score Grades

| Score Range | Grade |
|---:|---|
| 85-100 | Excellent |
| 70-84 | Good |
| 50-69 | Needs Attention |
| 0-49 | High Risk |

### Why the Score Is Useful

The score gives a quick quality summary before modeling. It does not replace detailed EDA, but it helps the user immediately understand whether the dataset is likely to produce reliable results.

### Honest Scope

The score is heuristic. It is not a statistical guarantee of model quality. It does not currently include a dedicated outlier penalty or invalid datatype penalty beyond datetime-like feature detection and regular dataframe type handling.

## 21. Model Recommendation Logic

The model recommendation is implemented in `core/evaluation.py` through `generate_model_recommendation()`.

### Metrics Used

- Classification: Accuracy.
- Regression: R2.

### Selection Logic

The system selects the model with the highest test Accuracy or R2.

### Explanation Factors

The recommendation explanation includes:

- Best model name.
- Test metric score.
- Train metric score.
- Train-test gap.
- Improvement over Dummy baseline if Dummy exists.
- Whether the model is tuned with Optuna or is an untuned baseline.

### Runtime Consideration

Runtime is stored in model results and experiment logs, but the current recommendation algorithm does not use runtime as a selection criterion.

### Why This Is Useful

The recommendation section helps users justify model selection. Instead of saying "this model is best because the score is highest," the app explains the decision using baseline improvement and train-test behavior.

## 22. Export and Deployment System

### Active Model Export

In the Evaluation page, the user can select a trained model and download it as a `.pkl` file. This is implemented using Python `pickle`.

The UI also displays a small API integration snippet showing how to load the model and call `predict()`.

### PDF Report Export

The Evaluation page generates a downloadable PDF report through `generate_pdf_report()` in `utils/exporters.py`.

The PDF includes:

- Dataset information.
- Data Quality Score.
- Preprocessing choices.
- Best model and metric.
- Model recommendation.
- Best hyperparameters if available.
- Leaderboard summary.
- Evaluation signals.
- User observations.

### Pipeline Export Utility

`utils/exporters.py` includes `export_pipeline_joblib()`, which can serialize a Scikit-learn pipeline with Joblib. However, the current UI does not yet provide a full preprocessing-plus-model package export. The active user-facing deployment export is the selected model `.pkl`.

### Deployment Readiness

The project is partially deployment-ready. It can export trained models and reports, but a complete production package should also include the fitted preprocessor, feature schema, target mapping, and selected model together.

## 23. UI/UX Design Philosophy

Tabula AI uses Streamlit with custom CSS to create a clean dashboard experience.

### UI Design Choices

- Multi-page workflow matching the ML lifecycle.
- Top navigation for page-to-page movement.
- Sidebar pipeline status and session logs.
- Tabs for dense evaluation and EDA content.
- Styled cards, badges, buttons, metrics, and containers.
- Clear page headers and subtitles.

### Why Streamlit Is a Good Choice

Streamlit allows ML apps to be built directly in Python. Since the project is data-centric, Streamlit's support for dataframes, charts, controls, file uploaders, download buttons, and session state makes it practical and efficient.

### Why Modular Pages Are Useful

Each page represents one workflow stage:

- Upload
- EDA
- Preprocessing
- Training
- Evaluation

This mirrors how real ML projects are executed and makes the system easier to explain during viva.

## 24. Strengths of the Project

Tabula AI has several strengths:

- Complete end-to-end workflow.
- Multi-page Streamlit design.
- Centralized session state.
- Data quality scoring.
- Sanity checks before modeling.
- EDA with interactive Plotly charts.
- Heuristic insights for missingness, skewness, correlation, and cardinality.
- Leakage-aware preprocessing order.
- Configurable preprocessing.
- Target transformation for skewed regression targets.
- Multiple classification and regression models.
- Dummy baseline comparison.
- Optuna hyperparameter tuning.
- Custom integer and float tuning ranges.
- Best hyperparameter display.
- Train-test metric comparison.
- Evaluation warning signals.
- Model recommendation explanation.
- SHAP/feature importance explainability.
- PDF report generation.
- Model `.pkl` export.
- Professional UI styling.
- Modular code organization.

These features make the project stronger than a basic ML student project because it addresses workflow, data quality, evaluation, explainability, and reporting.

## 25. Limitations

The current system has some limitations:

- Upload page currently supports CSV only.
- Active UI model export saves the selected model object, not a combined preprocessing-plus-model package.
- Full Joblib pipeline export exists as a utility but is not fully wired into the UI.
- Batch prediction on new uploaded data is not implemented.
- Data Quality Score is heuristic and does not include dedicated outlier detection.
- Invalid datatype scoring is not implemented as a separate scoring category.
- ROC curve handling is mainly suitable for binary classification.
- SHAP may not work for every estimator or wrapped model configuration.
- Session data is not persisted after the Streamlit session ends unless exported.
- LLM executive summary helper exists but is not integrated into the main UI.
- Runtime is tracked, but model recommendation does not currently optimize for runtime.

## 26. Future Enhancements

Future improvements could include:

- Full preprocessing-plus-model package export.
- Batch prediction page for new CSV files.
- Excel upload support.
- Database connector support.
- Persistent experiment tracking database.
- Downloadable predictions CSV.
- Model card generation.
- Integrated LLM executive summary.
- Outlier detection and outlier-aware scoring.
- More advanced class imbalance handling such as class weights or SMOTE.
- Precision-recall curve display.
- Multi-class ROC support.
- Fairness and bias checks.
- Drift monitoring for deployed models.
- Authentication for multi-user usage.
- Cloud deployment templates.

## 27. Conclusion

Tabula AI is a professional end-to-end machine learning dashboard for tabular data. It guides users from CSV upload to model training, tuning, evaluation, recommendation, reporting, and export. The project is designed with a clear workflow and modular architecture, making it both practical and explainable.

The system demonstrates important machine learning engineering principles: sanity checking, data quality assessment, leakage-aware preprocessing, baseline comparison, cross-validated hyperparameter tuning, train-test evaluation, explainability, and deployment awareness.

From an academic perspective, the project shows understanding of the full ML lifecycle. From an industry perspective, it includes several practical components that are often missing from basic projects, such as model recommendation, PDF reporting, data quality scoring, and export support.

Overall, Tabula AI is not just a model training script. It is a structured AutoML-style system that combines machine learning, analytics, usability, and software modularity into a coherent project suitable for submission, viva, interview discussion, and portfolio presentation.
