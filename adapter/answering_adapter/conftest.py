"""
Shared setup for the answering-adapter test suite.

Run pytest **from this directory**. The data-preparation scripts in `prep/`
import each other by bare module name, and `train.py` sits at the top of the
module, so both directories go on `sys.path`. CUDA is hidden before torch
loads: no test here may touch the GPU.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "prep"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
