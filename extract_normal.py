"""Extract gaze from YawDD Mirror Normal. No label for downward looks in these videos."""
from pathlib import Path
from unittest.mock import patch
from networks import load_models
from vision import Vision
from extended_study import extract
from yawdd_study import groups

OUT = Path('runs-v5/normal')


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    view = Vision(load_models())
    try:
        with patch("vision.phones", lambda *args: []), patch("extended_study.OUT",OUT):
            for uid,group in groups().items():
                extract(uid, group['Normal'], view, (0,0,1,1))
    finally:
        view.close()


if __name__ == '__main__':
    run()
