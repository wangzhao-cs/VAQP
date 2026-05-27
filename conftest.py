"""Pytest configuration: ensure the local ``vaqp/`` package is importable.

We deliberately avoid installing the package; this lets ``pytest`` and the
experiment scripts be run directly from a freshly cloned repo.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
