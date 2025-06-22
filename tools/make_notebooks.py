"""Generate the ten teaching notebooks in ``notebooks/``.

Each notebook is plain nbformat 4 JSON built from ``(text, "md" | "code")``
pairs.  Regenerate everything with::

    python3 tools/make_notebooks.py

The script is deterministic: cell ids, execution counts and sources stay the
same between runs, so diffs stay readable in review.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"

BOOTSTRAP = '''import sys
from pathlib import Path

SRC = Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mlnotes

print("mlnotes", mlnotes.__version__, "loaded from", Path(mlnotes.__file__).parent.parent)'''

METADATA = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.11.0",
    },
}


def _source(text: str) -> list[str]:
    """Split cell text into the line list nbformat expects."""
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def build(cells: Iterable[tuple[str, str]], prefix: str) -> dict:
    """Assemble a notebook document from ``(text, kind)`` pairs."""
    result: list[dict] = []
    execution_count = 0
    for index, (text, kind) in enumerate(cells, start=1):
        cell_id = f"{prefix}-{index:02d}"
        if kind == "md":
            result.append(
                {
                    "cell_type": "markdown",
                    "id": cell_id,
                    "metadata": {},
                    "source": _source(text),
                }
            )
        elif kind == "code":
            execution_count += 1
            result.append(
                {
                    "cell_type": "code",
                    "execution_count": execution_count,
                    "id": cell_id,
                    "metadata": {},
                    "outputs": [],
                    "source": _source(text),
                }
            )
        else:  # pragma: no cover - guards typos in the cell lists
            raise ValueError(f"unknown cell kind {kind!r}")
    return {
        "cells": result,
        "metadata": METADATA,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


