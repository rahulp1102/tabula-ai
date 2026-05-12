import pandas as pd
import joblib
import io
import json
from fpdf import FPDF
from datetime import datetime

def export_pipeline_joblib(pipeline) -> bytes:
    """Serialize the scikit-learn pipeline using joblib."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.getvalue()

def export_config_json(config: dict) -> str:
    """Serialize preprocessing configuration as JSON."""
    return json.dumps(config, indent=4)

def export_csv(df: pd.DataFrame) -> str:
    """Serialize dataframe to CSV."""
    return df.to_csv(index=False)

def _safe_pdf_text(value) -> str:
    return str(value).encode("latin-1", "replace").decode("latin-1")

def _pdf_multicell(pdf: FPDF, text, height: int = 6):
    """Write wrapped text from the left margin using explicit page width."""
    safe_text = _safe_pdf_text(text)
    # Very long unbroken tokens can still confuse FPDF wrapping, so insert breaks.
    safe_text = " ".join(
        token if len(token) <= 80 else " ".join(token[i:i + 80] for i in range(0, len(token), 80))
        for token in safe_text.split(" ")
    )
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, height, safe_text)

def generate_pdf_report(dataset_info: dict, prep_config: dict, best_model: dict,
                        signals: list, user_obs: str, metrics_df: pd.DataFrame | None = None,
                        recommendation: dict | None = None, data_quality: dict | None = None,
                        best_params: dict | None = None) -> bytes:
    """Generate a PDF summary of the ML pipeline run."""
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Tabula AI - Machine Learning Run Summary", ln=True, align="C")
    pdf.ln(5)
    
    # Dataset Info
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Dataset Information", ln=True)
    pdf.set_font("Arial", "", 10)
    for key, val in dataset_info.items():
        pdf.cell(0, 6, _safe_pdf_text(f"{key}: {val}"), ln=True)
    pdf.ln(5)

    if data_quality:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Data Quality", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.cell(0, 6, _safe_pdf_text(f"Score: {data_quality.get('score', 'N/A')}/100 ({data_quality.get('grade', 'N/A')})"), ln=True)
        for issue in data_quality.get("issues", [])[:6]:
            _pdf_multicell(pdf, f"- {issue}")
        pdf.ln(5)
    
    # Preprocessing
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Preprocessing Choices", ln=True)
    pdf.set_font("Arial", "", 10)
    for key, val in prep_config.items():
        _pdf_multicell(pdf, f"{key}: {val}")
    pdf.ln(5)
    
    # Best Model
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Best Model & Metrics", ln=True)
    pdf.set_font("Arial", "", 10)
    if best_model:
        pdf.cell(0, 6, _safe_pdf_text(f"Model: {best_model.get('name', 'N/A')}"), ln=True)
        pdf.cell(0, 6, _safe_pdf_text(f"Primary Metric: {best_model.get('metric', 'N/A')}"), ln=True)
        pdf.cell(0, 6, _safe_pdf_text(f"Test Score: {best_model.get('test_score', 'N/A')}"), ln=True)
        pdf.cell(0, 6, _safe_pdf_text(f"Train Score: {best_model.get('train_score', 'N/A')}"), ln=True)
    else:
        pdf.cell(0, 6, "No models trained.", ln=True)
    pdf.ln(5)

    if recommendation:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Model Recommendation", ln=True)
        pdf.set_font("Arial", "", 10)
        _pdf_multicell(pdf, recommendation.get("reason", "No recommendation available."))
        for warning in recommendation.get("warnings", []):
            _pdf_multicell(pdf, f"- {warning}")
        pdf.ln(5)

    if best_params:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Best Hyperparameters", ln=True)
        pdf.set_font("Arial", "", 10)
        for key, val in best_params.items():
            _pdf_multicell(pdf, f"{key}: {val}")
        pdf.ln(5)

    if metrics_df is not None and not metrics_df.empty:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Model Leaderboard", ln=True)
        pdf.set_font("Arial", "", 8)
        for _, row in metrics_df.head(10).iterrows():
            row_text = " | ".join(f"{col}: {row[col]}" for col in metrics_df.columns)
            _pdf_multicell(pdf, row_text, height=5)
        pdf.ln(5)
    
    # Signals
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Passive Observation Signals", ln=True)
    pdf.set_font("Arial", "", 10)
    if signals:
        for signal in signals:
            _pdf_multicell(pdf, f"- {signal}")
    else:
        pdf.cell(0, 6, "No signals triggered.", ln=True)
    pdf.ln(5)
    
    # User Observations
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Your Written Observations", ln=True)
    pdf.set_font("Arial", "", 10)
    if user_obs:
        _pdf_multicell(pdf, user_obs)
    else:
        pdf.cell(0, 6, "None provided.", ln=True)
    
    pdf.ln(10)
    pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 4, f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="R")
    
    return bytes(pdf.output())
