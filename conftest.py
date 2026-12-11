"""pytest: put the project (and simulation/) on the import path.  (python aerotherm.py test does not need it.)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "simulation", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
