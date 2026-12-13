"""One BGR crop per eye for Open Model Zoo open-closed-eye-0001."""
import cv2
import numpy as np

from vision import EYES, inside, ratio, create_mesh
from networks import eye_network


def eye_input(rgb, pts):
    """Align the two canthi horizontally. Never pad an off-frame eye."""
    vx, vy = pts[3] - pts[0]
    width = np.hypot(vx, vy)
    if not np.isfinite(pts).all() or width < 12:
        return None
    center = (pts[0] + pts[3]) * .5
    # Backward mapping, side length = 1.5 times the measured eye width.
    basis = np.array([[vx, -vy], [vy, vx]]) * (1.5 / 32)
    origin = center - basis @ [15.5, 15.5]
    corners = np.array([[0, 0], [31, 0], [0, 31], [31, 31]]) @ basis.T + origin
    if corners.min() < 0 or (corners.max(0) >= np.array(rgb.shape[1::-1])-1).any():
        return None
    crop = cv2.warpAffine(rgb, np.column_stack((basis, origin)), (32, 32),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if gray.std() < 3 or (gray < 5).mean() > .85 or (gray > 250).mean() > .85:
        return None
    bgr = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    return (bgr - 127.) / 255.


class EyeVision:
    """Independent refined landmarks. Does not alter the gaze/phone pipeline."""
    def __init__(self):
        self.net = eye_network()
        self.mesh = create_mesh(refined=True)

    def close(self):
        self.mesh.close()

    def measure(self, rgb, roi=(0., 0., 1., 1.)):
        h, w = rgb.shape[:2]
        out = dict(lid_ear=[None, None], p_closed=[None, None])
        faces = [face for face in (self.mesh.process(rgb).multi_face_landmarks or [])
                 if inside(roi, face.landmark[1].x, face.landmark[1].y)]
        if len(faces) != 1:
            return out
        lm = faces[0].landmark
        for k, ids in enumerate(EYES):
            pts = np.array([(lm[i].x*w, lm[i].y*h) for i in ids])
            tensor = eye_input(rgb, pts)
            if tensor is None:
                continue
            out['lid_ear'][k] = round(ratio(pts), 5)
            probs = self.net.run(['19'], {'input.1':tensor})[0].reshape(2)
            if np.isfinite(probs).all() and abs(float(probs.sum())-1.) < 1e-4:
                # The OMZ demo (eye_state_estimator.cpp) treats output 1 as
                # OPEN, despite the class list in the model card. Verified
                # independently on annotated images before event scoring.
                out['p_closed'][k] = round(float(probs[0]), 6)
        return out
