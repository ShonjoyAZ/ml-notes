"""Test package for mlnotes.

Importing the package puts ``src/`` on ``sys.path`` so the tests can run with::

    python3 -m unittest discover -s tests -t .

without installing anything or setting ``PYTHONPATH``.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
