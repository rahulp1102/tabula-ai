import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ----- EDA Plots -----

def plot_target_distribution(df: pd.DataFrame, target_col: str, problem_type: str):
    if problem_type == "Classification":
        counts = df[target_col].value_counts().reset_index()
        counts.columns = [target_col, "Count"]
        return px.bar(counts, x=target_col, y="Count", title="Target Distribution", color=target_col)
    else:
        return px.histogram(df, x=target_col, title="Target Distribution", marginal="box")

def plot_missing_heatmap(df: pd.DataFrame):
    missing = df.isnull()
    if not missing.any().any():
        return None
    fig = px.imshow(missing.T, aspect="auto", color_continuous_scale="Reds", title="Missing Values Heatmap")
    fig.update_layout(coloraxis_showscale=False)
    return fig

def plot_correlation_matrix(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return None
    corr = numeric_df.corr()
    fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu", title="Correlation Matrix")
    return fig

def plot_feature_distribution(df: pd.DataFrame, feature_col: str, target_col: str, problem_type: str):
    if pd.api.types.is_numeric_dtype(df[feature_col]):
        if problem_type == "Classification":
            return px.histogram(df, x=feature_col, color=target_col, marginal="box", barmode="overlay", title=f"{feature_col} Distribution by Target")
        else:
            return px.scatter(df, x=feature_col, y=target_col, title=f"{feature_col} vs {target_col}", trendline="ols")
    else:
        if problem_type == "Classification":
            counts = df.groupby([feature_col, target_col]).size().reset_index(name='Count')
            return px.bar(counts, x=feature_col, y="Count", color=target_col, barmode="group", title=f"{feature_col} counts by Target")
        else:
            return px.box(df, x=feature_col, y=target_col, title=f"{feature_col} vs {target_col}")

# ----- Evaluation Plots -----

def plot_confusion_matrix(y_true, y_pred, labels=None):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion Matrix")
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
    if labels is not None:
        fig.update_xaxes(tickvals=list(range(len(labels))), ticktext=labels)
        fig.update_yaxes(tickvals=list(range(len(labels))), ticktext=labels)
    return fig

def plot_roc_curve(y_true, y_probs, pos_label=1):
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_probs, pos_label=pos_label)
    roc_auc = auc(fpr, tpr)
    fig = px.area(x=fpr, y=tpr, title=f'ROC Curve (AUC={roc_auc:.3f})',
                  labels=dict(x='False Positive Rate', y='True Positive Rate'))
    fig.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_xaxes(constrain='domain')
    return fig

def plot_pr_curve(y_true, y_probs, pos_label=1):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(y_true, y_probs, pos_label=pos_label)
    ap = average_precision_score(y_true, y_probs, pos_label=pos_label)
    fig = px.area(x=recall, y=precision, title=f'Precision-Recall Curve (AP={ap:.3f})',
                  labels=dict(x='Recall', y='Precision'))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_xaxes(constrain='domain')
    return fig

def plot_actual_vs_predicted(y_true, y_pred):
    fig = px.scatter(x=y_true, y=y_pred, labels={'x': 'Actual', 'y': 'Predicted'}, title="Actual vs Predicted")
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    fig.add_shape(type='line', x0=min_val, y0=min_val, x1=max_val, y1=max_val, line=dict(dash='dash', color='red'))
    return fig

def plot_residuals(y_true, y_pred):
    residuals = y_true - y_pred
    fig = px.scatter(x=y_pred, y=residuals, labels={'x': 'Predicted', 'y': 'Residuals'}, title="Residuals vs Predicted")
    fig.add_hline(y=0, line_dash="dash", line_color="red")
    return fig

def plot_error_histogram(y_true, y_pred):
    residuals = y_true - y_pred
    fig = px.histogram(residuals, nbins=50, title="Error Distribution", labels={'value': 'Residuals'})
    return fig

def plot_feature_importance(importances, feature_names):
    df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    df = df.sort_values(by="Importance", ascending=True).tail(20) # Top 20
    fig = px.bar(df, x="Importance", y="Feature", orientation='h', title="Feature Importance")
    return fig
