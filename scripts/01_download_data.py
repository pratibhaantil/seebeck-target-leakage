"""Download JARVIS-DFT 2D and 3D data; keep only materials with Seebeck values.

Writes data/raw/jarvis_2d_seebeck.json.gz and data/raw/jarvis_3d_seebeck.json.gz.
"""
import gzip
import json
import math

from jarvis.db.figshare import data

from common import RAW


def is_number(value):
    """JARVIS writes missing values as the text 'na'."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def main():
    for name, short in (("dft_2d", "2d"), ("dft_3d", "3d")):
        rows = data(name)
        kept = [r for r in rows
                if is_number(r.get("n-Seebeck")) and is_number(r.get("p-Seebeck"))]
        path = RAW / f"jarvis_{short}_seebeck.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(kept, f)
        print(f"{name}: {len(rows)} entries, {len(kept)} with Seebeck values -> {path.name}")


if __name__ == "__main__":
    main()
