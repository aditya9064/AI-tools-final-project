"""Execute the analysis notebook without refitting; fail on any cell error."""

import json
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parents[1]
    runtime = Path("/private/tmp/neurodrive-jupyter")
    runtime.mkdir(exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime)
    os.environ["MPLCONFIGDIR"] = "/private/tmp/neurodrive-matplotlib"
    path = root / "notebooks/NeuroDrive_Model_Comparison.ipynb"
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(root)}}
    ).execute()
    nbformat.write(notebook, path)
    errors = [
        out
        for cell in notebook.cells
        if cell.cell_type == "code"
        for out in cell.get("outputs", [])
        if out.output_type == "error"
    ]
    if errors:
        raise RuntimeError("Executed notebook contains errors.")
    summary = {
        "status": "passed",
        "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
        "errors": len(errors),
        "retraining": False,
    }
    (root / "results/model-v1/notebook-execution.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
