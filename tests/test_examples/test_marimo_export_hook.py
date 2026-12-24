import json
from pathlib import Path

import pytest

from docs.marimo_export_hook import on_pre_build

NOTEBOOK = """import marimo

app = marimo.App()


@app.cell
def _():
    print("exported " + "output")
    return


if __name__ == "__main__":
    app.run()
"""


@pytest.mark.notebooks
@pytest.mark.timeout(60)
def test_on_pre_build_exports_notebook_with_outputs(tmp_path: Path) -> None:
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "small.py").write_text(NOTEBOOK, encoding="utf-8")
    (examples / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")

    on_pre_build({"docs_dir": str(tmp_path)})

    notebook = json.loads((examples / "small.ipynb").read_text(encoding="utf-8"))
    outputs = [output for cell in notebook["cells"] for output in cell.get("outputs", [])]
    # The concatenated text appears only in a cell output, not in the source.
    assert "exported output" in json.dumps(outputs)
    assert not (examples / "helper.ipynb").exists()
