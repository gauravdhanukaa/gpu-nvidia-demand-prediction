import io
import tokenize
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "gpu_session_notebook_student_friendly.ipynb"


def remove_comments(source):
    reader = io.StringIO(source).readline
    tokens = tokenize.generate_tokens(reader)
    pieces = []
    for token in tokens:
        if token.type == tokenize.COMMENT:
            continue
        pieces.append(token)
    result = tokenize.untokenize(pieces)
    lines = [line for line in result.splitlines() if line.strip()]
    return "\n".join(lines) + ("\n" if lines else "")


notebook = nbformat.read(SOURCE, as_version=4)
code_cells = []

for cell in notebook.cells:
    if cell.cell_type == "code":
        code = remove_comments(cell.source)
        if code.strip():
            code_cells.append(nbformat.v4.new_code_cell(source=code))

notebook.cells = code_cells
notebook.metadata.pop("celltoolbar", None)

nbformat.write(notebook, SOURCE)

executor = ExecutePreprocessor(timeout=600, kernel_name="python3")
executor.preprocess(notebook, {"metadata": {"path": str(ROOT)}})

nbformat.write(notebook, SOURCE)
executed = ROOT / "gpu_session_notebook_student_friendly_executed.ipynb"
nbformat.write(notebook, executed)
print(f"Code-only cells: {len(code_cells)}")
print(f"Executed notebook: {executed}")
