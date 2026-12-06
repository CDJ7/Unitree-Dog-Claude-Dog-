"""Open the vinyl review window on a finished run (no dog: photos and yes / no labels only).

    python scripts/review_gui.py outputs/real_mission/<run>       # default: the newest run
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.review_gui import ReviewGUI  # noqa: E402


def main():
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
    else:
        runs = sorted((ROOT / "outputs/real_mission").glob("2*"))
        if not runs:
            sys.exit("no runs in outputs/real_mission")
        out = runs[-1]
    labels = ReviewGUI(out).run()
    yes = [k for k, v in labels.items() if v.get("vinyl")]
    no = [k for k, v in labels.items() if v.get("vinyl") is False]
    print(f"{out.name}: vinyl {yes}; not vinyl {no}; labels in {out / 'labels.json'}")


if __name__ == "__main__":
    main()
