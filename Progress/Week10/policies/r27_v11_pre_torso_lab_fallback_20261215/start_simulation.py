"""Explicit v11 fallback preview. Never changes the active V20 selection."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WEEK = HERE.parents[1]

if __name__ == '__main__':
    raise SystemExit(subprocess.call([sys.executable, '-B', '-u', str(WEEK / 'code/run_viewer.py'), '--checkpoint', str(HERE / 'model_199.pt'), *sys.argv[1:]], cwd=WEEK))
