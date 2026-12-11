"""Execute the read-only result notebook and retain its tables and figures inline."""
import base64
import os
from pathlib import Path

root = Path(__file__).resolve().parent
os.environ.setdefault("IPYTHONDIR", str(root / "cache/ipython"))
os.environ.setdefault("MPLCONFIGDIR", str(root / "cache/matplotlib"))

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import print_figure
from IPython.utils.capture import capture_output
from matplotlib.figure import Figure

shell = InteractiveShell.instance()
shell.history_manager.enabled = False
shell.display_formatter.formatters["image/png"].for_type(Figure, lambda fig: print_figure(fig, "png"))
notebook_path = root / "validation_comparison.ipynb"
nb = nbformat.read(notebook_path, as_version=4)
count = 0
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    count += 1
    with capture_output(stdout=True, stderr=True, display=True) as captured:
        result = shell.run_cell(cell.source, store_history=False)
    if result.error_before_exec or result.error_in_exec:
        print(captured.stdout)
        print(captured.stderr)
        raise RuntimeError(f"Notebook code cell {count} failed") from result.error_in_exec
    outputs = []
    if captured.stdout:
        outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
    if captured.stderr:
        outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
    for output in captured.outputs:
        data = {mime: base64.b64encode(value).decode("ascii") if isinstance(value, bytes) else value
                for mime, value in output.data.items()}
        outputs.append(nbformat.v4.new_output("display_data", data=data, metadata=output.metadata))
    cell.outputs = outputs
    cell.execution_count = count
nbformat.validate(nb)
nbformat.write(nb, notebook_path)
print(f"Saved {count} executed code cells with inline outputs: {notebook_path}")
