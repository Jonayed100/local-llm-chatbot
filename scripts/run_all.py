"""Run scripts/run_all.sh (setup, tests, benchmark, scenarios, docs update).

Lets you start everything with VS Code's "Run Python File" button:
open this file and press the ▷ button in the top-right corner.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.exit(subprocess.call(["bash", str(ROOT / "scripts" / "run_all.sh")], cwd=ROOT))
