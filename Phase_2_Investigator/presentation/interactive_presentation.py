"""
interactive_presentation.py - the Phase 2 final project as a live, interactive Python slideshow.

    cd Phase_2_Investigator
    python presentation/interactive_presentation.py              # windowed
    python presentation/interactive_presentation.py --fullscreen
    python presentation/interactive_presentation.py --screenshots presentation/screenshots   # PNG of every slide

Keys: Right / Space / PageDown next · Left / PageUp back · F fullscreen · Esc quit.
Each slide lists its own keys in the bar at the bottom. Videos play inside the slides (GIFs);
clicking a video opens the real MP4 in the computer's own video player.

Fourteen slides (about 12 minutes):
    1 title (the final run playing)   2 the project's journey   3 how a mission works
    4 Stage A crime scene   5 bloodstain analysis   6 Stage R zone map   7 Stage C stain search
    8 the distilled mission policy   9 three multi-room buildings
    10 every full real-dog run   11 run 22 on video   12 run 22's photo tour
    13 what the real dog taught us   14 results at a glance
Every number is read from the project's result files by data.py (the file is named on each slide).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data import load  # noqa: E402
from engine import run_cli  # noqa: E402
from slides_closing import ClosingSlide, LessonsSlide  # noqa: E402
from slides_intro import JourneySlide, SystemSlide, TitleSlide  # noqa: E402
from slides_mission import BuildingsSlide, PolicySlide  # noqa: E402
from slides_real import PhotoTourSlide, RealRunsSlide, Run22VideoSlide  # noqa: E402
from slides_sim import BPASlide, StageASlide, StageCSlide, StageRSlide  # noqa: E402

SLIDES = [TitleSlide, JourneySlide, SystemSlide,
          StageASlide, BPASlide, StageRSlide, StageCSlide,
          PolicySlide, BuildingsSlide,
          RealRunsSlide, Run22VideoSlide, PhotoTourSlide,
          LessonsSlide, ClosingSlide]


def main():
    run_cli(SLIDES, "ENG 6010 · Final project · Go2 crime-scene investigator", __doc__, context={"data": load()})


if __name__ == "__main__":
    main()
