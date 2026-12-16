# DBTITLE 1,6. Export all fairness CSVs to a single Excel workbook
"""Consolidate the published RFC and BupaML fairness evidence.

Inputs:
    Section 5 evaluation_run_id and openpyxl in the current Python environment.
Outputs:
    One filtered worksheet per CSV under the same MLflow run's fairness folder.
Checks:
    Verify the six core tables and report the number of worksheets published.
"""
import csv
import tempfile
from pathlib import Path
import mlflow
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def export_fairness_workbook(run_id: str) -> str:
    """Export aggregate evidence without rerunning inference or model evaluation.

    Args:
        run_id: Completed MLflow fairness evaluation run.
    Returns:
        MLflow URI of the workbook attached to that run.
    """
    client = mlflow.tracking.MlflowClient()
    # Keep the same first six tabs as the business workbook, with corrected labels.
    core = {
        "population_profile": "Fairness population",
        "observed_outcomes": "Observed outcome rate",
        "group_performance": "Model performance",
        "group_fairness_metrics": "Fairness metrics",
        "fairness_disparities": "Fairness disparity",
        "supported_fairness_disparities": "With min group support",
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(client.download_artifacts(run_id, "fairness", tmp))
        files = [root / f"{key}.csv" for key in core]
        missing = [p.name for p in files if not p.is_file()]
        if missing:
            raise ValueError(f"Missing core fairness CSVs in {run_id}: {missing}")
        files.extend(sorted(set(root.rglob("*.csv")) - set(files)))
        book = Workbook()
        book.remove(book.active)
        for path in files:
            # Distinguish detailed and aggregate tables for each targeting scenario.
            label = core.get(path.stem, path.stem.replace("_", " ").capitalize())
            if path.parent != root:
                label = path.parent.name.replace("_", " ").title() + " " + label
            sheet = book.create_sheet(label[:31])
            sheet.freeze_panes = "C2"
            with path.open(encoding="utf-8-sig", newline="") as source:
                rows = csv.reader(source)
                headers = next(rows, [])
                if not headers:
                    sheet.append(["No eligible groups"])
                    continue
                sheet.append(headers)
                widths = [len(h) + 4 for h in headers]
                for row_number, row in enumerate(rows, start=2):
                    values = []
                    for i, value in enumerate(row):
                        # Preserve category labels and identifiers, including leading zeros.
                        h = headers[i]
                        if not value:
                            value = None
                        elif h not in {"group", "group_a", "group_b", "model_version"} and not h.endswith("_id"):
                            try:
                                value = int(value) if value.isdigit() else float(value)
                            except ValueError:
                                pass
                        values.append(value)
                        widths[i] = max(widths[i], min(42, len(str(value)) + 2))
                    sheet.append(values)
                    for cell in sheet[row_number]:
                        if cell.data_type == "f":
                            cell.data_type = "s"
                        if isinstance(cell.value, float):
                            cell.number_format = "0.000E+00" if headers[cell.column-1].startswith("p_value") else "0.000000"
                sheet.auto_filter.ref = sheet.dimensions
                for cell, width in zip(sheet[1], widths):
                    cell.fill = PatternFill("solid", fgColor="16465C")
                    cell.font = Font(color="FFFFFF", bold=True)
                    sheet.column_dimensions[get_column_letter(cell.column)].width = max(14, width)
        output = Path(tmp) / "RFC_Fairness_Assessment.xlsx"
        book.save(output)
        check = load_workbook(output, read_only=True)
        if len(check.sheetnames) != len(files):
            raise ValueError("Worksheet count differs from the number of source CSVs.")
        check.close()
        client.log_artifact(run_id, str(output), artifact_path="fairness")
        print(f"Published {len(files)} worksheets from run {run_id}")
        return f"runs:/{run_id}/fairness/{output.name}"


# Reuse the run created by Section 5. No new MLflow run is started.
workbook_uri = export_fairness_workbook(evaluation_run_id)
print(workbook_uri)
