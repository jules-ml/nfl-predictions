"""Single entry point: refresh the backtest, charts, and app data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from nfl_ats.pipeline import main

if __name__ == "__main__":
    refresh = "--refresh" in sys.argv
    main(refresh=refresh)
    from scripts.publish_lines import main as publish_lines

    publish_lines()
