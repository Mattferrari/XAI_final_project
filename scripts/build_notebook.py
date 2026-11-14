"""Generate notebooks/01_proyecto_xai.ipynb (narrative: data -> models -> XAI -> actions -> critique).

The notebook imports from src/ and loads cached results, so it runs in about a minute.
    python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/01_proyecto_xai.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NARR = ROOT / "scripts" / "notebook_text.md"   # markdown blocks separated by lines "%%"


def main():
    texts = NARR.read_text(encoding="utf-8").split("\n%%\n")
    code = (ROOT / "scripts" / "notebook_code.py").read_text(encoding="utf-8").split("\n# %%\n")
    assert len(texts) == len(code), (len(texts), len(code))
    nb = nbf.v4.new_notebook()
    cells = []
    for md, py in zip(texts, code):
        if md.strip():
            cells.append(nbf.v4.new_markdown_cell(md.strip()))
        if py.strip():
            cells.append(nbf.v4.new_code_cell(py.strip()))
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / "notebooks" / "01_proyecto_xai.ipynb"
    nbf.write(nb, out)
    print("written", out, len(cells), "cells")


if __name__ == "__main__":
    main()
