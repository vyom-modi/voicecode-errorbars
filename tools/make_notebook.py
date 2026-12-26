"""Turn notebook_src.py (cells separated by '# %%' and '# %% [markdown]') into an .ipynb. No dependencies."""
import json
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text().split("\n")
cells, kind, buf = [], None, []


def flush():
    if kind is None:
        return
    text = "\n".join(buf).strip("\n")
    if not text:
        return
    if kind == "markdown":
        text = "\n".join(l[2:] if l.startswith("# ") else ("" if l.strip() == "#" else l) for l in text.split("\n"))
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)})


for line in src:
    if line.startswith("# %%"):
        flush()
        kind, buf = ("markdown" if "[markdown]" in line else "code"), []
    else:
        buf.append(line)
flush()
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
Path(sys.argv[2]).write_text(json.dumps(nb, indent=1))
print(f"{len(cells)} cells -> {sys.argv[2]}")
