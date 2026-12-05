"""Build a PDF report from measured project outputs and observed run evidence."""

from datetime import datetime
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    PageBreak,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
)
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "Public_Bus_Demand_MLOps_Completion_Report.pdf"


def architecture_diagram() -> Drawing:
    drawing = Drawing(500, 102)
    boxes = [
        (4, "Existing\nCSV files"),
        (104, "Validate +\nengineer"),
        (204, "Train +\nevaluate"),
        (304, "MLflow\nregistry"),
        (404, "FastAPI\npredictions"),
    ]
    for x, label in boxes:
        drawing.add(Rect(x, 27, 82, 48, rx=6, ry=6, fillColor=colors.HexColor("#e9f1fb"), strokeColor=colors.HexColor("#24527a")))
        for index, line in enumerate(label.split("\n")):
            drawing.add(String(x + 41, 54 - index * 14, line, textAnchor="middle", fontName="Helvetica-Bold", fontSize=8, fillColor=colors.HexColor("#17324d")))
    for x in (87, 187, 287, 387):
        drawing.add(Line(x, 51, x + 14, 51, strokeColor=colors.HexColor("#52708d"), strokeWidth=1.5))
        drawing.add(Polygon([x + 14, 51, x + 9, 54, x + 9, 48], fillColor=colors.HexColor("#52708d"), strokeColor=colors.HexColor("#52708d")))
    drawing.add(String(250, 7, "Prefect orchestrates validation, feature storage, model training, held-out evaluation, and registration", textAnchor="middle", fontSize=7, fillColor=colors.HexColor("#52606d")))
    return drawing


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#d6dee8"))
    canvas.line(0.65 * inch, 0.55 * inch, 7.85 * inch, 0.55 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#52606d"))
    canvas.drawString(0.65 * inch, 0.36 * inch, "Public Bus Passenger Demand MLOps")
    canvas.drawRightString(7.85 * inch, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_report() -> Path:
    comparison = pd.read_csv(ROOT / "models" / "model_comparison.csv")
    production = __import__("json").loads((ROOT / "models" / "production_model.json").read_text(encoding="utf-8"))
    registry = __import__("json").loads((ROOT / "models" / "mlflow_registry_evidence.json").read_text(encoding="utf-8"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    doc = BaseDocTemplate(
        str(OUTPUT), pagesize=letter,
        leftMargin=0.65 * inch, rightMargin=0.65 * inch,
        topMargin=0.58 * inch, bottomMargin=0.72 * inch,
        title="Public Bus Demand MLOps Completion Report",
        author="Public Bus Demand MLOps Project",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates(PageTemplate(id="report", frames=frame, onPage=footer))
    base = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=base["Title"], fontSize=22, leading=27, textColor=colors.HexColor("#17324d"), alignment=TA_CENTER, spaceAfter=5)
    sub = ParagraphStyle("Subtitle", parent=base["Normal"], fontSize=9, leading=13, alignment=TA_CENTER, textColor=colors.HexColor("#52606d"), spaceAfter=12)
    h1 = ParagraphStyle("Section", parent=base["Heading1"], fontSize=15, leading=18, textColor=colors.HexColor("#17324d"), spaceBefore=5, spaceAfter=7)
    h2 = ParagraphStyle("Subsection", parent=base["Heading2"], fontSize=10, leading=13, textColor=colors.HexColor("#24527a"), spaceBefore=7, spaceAfter=4)
    body = ParagraphStyle("Body", parent=base["BodyText"], fontSize=8.6, leading=12, spaceAfter=5)
    small = ParagraphStyle("Small", parent=body, fontSize=7.4, leading=9.5)

    def para(text, style=body):
        return Paragraph(text, style)

    table_style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("LEADING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])

    story = [
        para("Public Bus Passenger Demand MLOps", title),
        para(f"Completion and verification report | {datetime.now().strftime('%d %B %Y')}", sub),
        para("System architecture", h1),
        architecture_diagram(),
        Spacer(1, 7),
        para("Dataset and isolation checks", h1),
        Table([
            ["Split", "Rows", "Routine", "Festival", "Held-out ID overlap"],
            ["V1 training", "280", "280", "0", "0"],
            ["V2 training", "380", "280", "100", "0"],
            ["Common held-out", "40", "20", "20", "-"],
        ], colWidths=[1.45 * inch, 0.75 * inch, 0.8 * inch, 0.8 * inch, 1.45 * inch], style=table_style),
        para("Record-ID checks confirm that none of the 40 held-out records is present in either training file. The original CSVs were read only and were not modified. The project validates these conditions before training.", body),
        para("Feature engineering adds route_demand_index, peak_activity_score, and is_weekend. Stored feature CSVs are consumed by the model tasks. A shared feature function generates inference features. Numerical median imputation and scaling, plus categorical most-frequent imputation and one-hot encoding, are fitted in the sklearn pipeline.", body),
        para("Measured model results", h1),
    ]

    metric_headers = ["Model", "Validation\nMAE", "Held-out\nMAE", "RMSE", "R2", "Routine\nMAE", "Festival\nMAE"]
    metric_rows = [metric_headers]
    for _, row in comparison.iterrows():
        metric_rows.append([
            f"{row['model']} {row['algorithm'].replace('Regressor','')}" if row["model"] == "V1" else f"{row['model']} {row['algorithm'].replace('Regressor','')}",
            f"{row['validation_mae']:.6f}", f"{row['mae']:.6f}", f"{row['rmse']:.6f}",
            f"{row['r2']:.6f}", f"{row['routine_mae']:.6f}", f"{row['festival_mae']:.6f}",
        ])
    story += [
        Table(metric_rows, colWidths=[1.45 * inch, 0.88 * inch, 0.88 * inch, 0.75 * inch, 0.65 * inch, 0.88 * inch, 0.88 * inch], style=table_style),
        para(f"Production selection: {production['selected_model']} ({production['algorithm']}, dataset {production['dataset_version']}) was selected using validation MAE only. The selected model was not chosen using held-out results.", body),
        PageBreak(),
        para("Workflow, registry, and serving", h1),
        para("Prefect execution", h2),
        para("The Prefect flow completed preprocessing, feature generation/storage, model training, held-out evaluation, and MLflow registration. To avoid touching prior user state, this run used a fresh project-local Prefect home under .runtime/prefect-final; analytics was disabled. The previous .prefect database was preserved.", body),
        para("MLflow registration", h2),
        para(
            "The latest run registered both models under " + registry["registry_name"] + ": "
            + "; ".join(
                f"{name} {item['algorithm']} dataset {item['dataset_version']} as registry version {item['registry_version']} (run {item['run_id']})"
                for name, item in registry["registered_models"].items()
            ) + f". Production selects version {production['registry_version']} (run {production['run_id']}).",
            body,
        ),
        para("FastAPI checks", h2),
        Table([
            ["Request", "HTTP", "Observed response"],
            ["GET /health", "200", "status=ok; model_loaded=true"],
            ["Routine POST /predict", "200", "116.095 predicted passengers"],
            ["Festival POST /predict", "200", "147.705 predicted passengers"],
            ["Invalid or missing fields", "422", "Pydantic validation response"],
        ], colWidths=[1.55 * inch, 0.75 * inch, 4.15 * inch], style=table_style),
        para("Automated tests", h2),
        para("python -m pytest -v completed with 12 passed and 0 failed. Coverage includes API health, routine and festival prediction, validation errors, dataset integrity, feature reuse, and missing-value preprocessing.", body),
        para("GitHub Actions status", h2),
        para("GitHub Actions run 2 passed on commit 260ac208ae11a1efaf4c8395aa89f11cc0fdad47. The job installed dependencies, completed Prefect training/registration, and passed python -m pytest -v. Run 1 failed during test collection because bare pytest omitted the checkout root from Python's import path; changing the workflow to python -m pytest -v fixed it. Run 2 details: https://github.com/Saketh-CSE/Public-Bus-Demand-MLOps/actions/runs/47481363550. The GitHub CLI is not installed, but the push used the configured Git Credential Manager.", body),
        para("Generated project artifacts", h1),
        Table([
            ["Artifact", "Project-relative location"],
            ["V1 engineered features", "features/train_features_v1.csv"],
            ["V2 engineered features", "features/train_features_v2.csv"],
            ["Held-out engineered features", "features/test_features.csv"],
            ["Production model", "models/best_model.pkl"],
            ["Evaluation comparison", "models/model_comparison.csv"],
            ["Production selection and registry details", "models/production_model.json"],
            ["Both MLflow registrations", "models/mlflow_registry_evidence.json"],
            ["MLflow history and registered models", "mlflow.db and mlruns/"],
            ["Isolated Prefect run state", ".runtime/prefect-final/"],
        ], colWidths=[2.35 * inch, 4.1 * inch], style=table_style),
        Spacer(1, 8),
        para("Report generated from the measured comparison CSV, production configuration, successful Prefect task logs, MLflow registry query, FastAPI responses, pytest output, and the successful GitHub Actions run 2 on commit 260ac208ae11a1efaf4c8395aa89f11cc0fdad47.", small),
    ]
    doc.build(story)
    return OUTPUT


if __name__ == "__main__":
    print(build_report())
