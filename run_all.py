"""Run every step in order (about 1 h on 2 CPU cores).

python run_all.py              everything, including the download
python run_all.py --from 3     start at step 3
"""
import argparse
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--from", dest="start", type=int, default=1, help="first step to run")
start = parser.parse_args().start
for script in sorted((Path(__file__).parent / "scripts").glob("[0-9][0-9]_*.py")):
    if int(script.name[:2]) >= start:
        print(f"\n=== {script.name}", flush=True)
        subprocess.run([sys.executable, str(script)], check=True)
