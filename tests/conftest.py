import os
from pathlib import Path

# Tests read configs/ relative to the repository root.
os.chdir(Path(__file__).resolve().parents[1])
