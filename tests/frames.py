from analysis_core import fit

FRAME = dict(
    head=[0, 0, 0, 0],
    gaze=[0, 0],
    ear=[0.3, 0.3],
    mar=0.33,
    face=[0.2, 0.1, 0.6, 0.5],
    phones=[],
    scene=True,
)
FORWARD = fit([FRAME] * 6)
DOWN = fit([dict(FRAME, head=[0, 14, 0, 0], gaze=[0, 20])] * 6)


def sample(t, valid=True, pitch=0):
    return dict(
        t=t,
        head=[0, pitch, 0, 0] if valid else None,
        gaze=[0, pitch] if valid else None,
        ear=[0.30, 0.31] if valid else [None, None],
        face=[0.25, 0.25, 0.6, 0.7] if valid else None,
        mar=0.4,
        scene=True,
        phones=[],
    )


def pose(t, gaze=0, head=0, ear=0.30, horizontal=0):
    return dict(FRAME, t=t, head=[0, head, 0, 0], gaze=[horizontal, gaze], ear=[ear, ear])
