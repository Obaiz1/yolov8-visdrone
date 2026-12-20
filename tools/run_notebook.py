"""Execute YOLOv8_VisDrone_Assignment.ipynb in place so it keeps its real outputs.

python tools/run_notebook.py   (uses the current Python environment as the kernel; VISDRONE_DATA_ROOT is inherited)
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "YOLOv8_VisDrone_Assignment.ipynb"
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
try:
    client.execute()
finally:
    nbformat.write(nb, path)
codes = [c for c in nb.cells if c.cell_type == "code"]
print(f"executed {sum(1 for c in codes if c.get('execution_count'))}/{len(codes)} code cells -> {path.name}")
