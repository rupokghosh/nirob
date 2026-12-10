"""Find the mouth in each camera frame and cut out the small square the lip reader expects.

The lip reader was trained on faces that were turned and scaled to one standard face,
then cropped to 96 x 96 pixels around the mouth. This file does the same.
"""
import contextlib
import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

from nirob import settings

# Where right eye, left eye, nose tip and mouth centre sit on the standard 256 x 256 face.
STANDARD = np.array([[102.07, 94.27], [156.36, 93.58], [129.0, 135.9], [129.31, 157.82]], dtype=np.float32)
FACE, CROP, KEEP = 256, 96, 88
SMOOTH = 6  # average the face points over this many frames on each side, to stop jitter


@contextlib.contextmanager
def quiet():
    """The face finder prints start-up notes that mean nothing to a user. Hide them."""
    kept, nowhere = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 2)
    try:
        yield
    finally:
        os.dup2(kept, 2)
        os.close(kept), os.close(nowhere)


class MouthCropper:
    def __init__(self):
        options = vision.FaceDetectorOptions(base_options=tasks.BaseOptions(model_asset_path=settings.FACE_MODEL),
                                             min_detection_confidence=0.5)
        with quiet():
            self.detector = vision.FaceDetector.create_from_options(options)
        self.near_face = None  # square around the face in the last frame
        self.last_frame = None

    def look(self, frame):
        """One camera frame (BGR) -> (gray frame, four face points or None)."""
        self.last_frame = frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # The face finder works on a small picture, so a face in a wide frame can be too tiny
        # for it. Look first where the face was last time, then in the middle, then everywhere.
        middle = ((w - h) // 2, 0, h, h) if w > h else (0, 0, w, h)
        for x, y, rw, rh in filter(None, (self.near_face, middle, (0, 0, w, h))):
            rgb = cv2.cvtColor(frame[y:y + rh, x:x + rw], cv2.COLOR_BGR2RGB)
            found = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).detections
            if found:
                best = max(found, key=lambda d: d.bounding_box.width * d.bounding_box.height)
                face = best.bounding_box
                side = int(2.2 * max(face.width, face.height))
                cx, cy = x + face.origin_x + face.width // 2, y + face.origin_y + face.height // 2
                left, top = max(0, min(cx - side // 2, w - side)), max(0, min(cy - side // 2, h - side))
                self.near_face = (left, top, min(side, w), min(side, h))
                return gray, np.array([[x + k.x * rw, y + k.y * rh] for k in best.keypoints[:4]], dtype=np.float32)
        self.near_face = None
        return gray, None

    def crops(self, looks):
        """List of look() results -> uint8 array (frames, 88, 88), or None when no face was seen."""
        points = _fill_gaps([p for _, p in looks])
        if points is None:
            return None
        out = np.empty((len(looks), KEEP, KEEP), dtype=np.uint8)
        edge = (CROP - KEEP) // 2
        for i, (gray, _) in enumerate(looks):
            lo, hi = max(0, i - SMOOTH), min(len(looks), i + SMOOTH + 1)
            steady = points[lo:hi].mean(axis=0)
            steady += points[i].mean(axis=0) - steady.mean(axis=0)  # smooth the shape, keep this frame's place
            turn = cv2.estimateAffinePartial2D(steady, STANDARD, method=cv2.LMEDS)[0]
            face = cv2.warpAffine(gray, turn, (FACE, FACE))
            mx, my = turn[:, :2] @ steady[3] + turn[:, 2]  # mouth centre on the standard face
            x = int(round(min(max(mx - CROP / 2, 0), FACE - CROP))) + edge
            y = int(round(min(max(my - CROP / 2, 0), FACE - CROP))) + edge
            out[i] = face[y:y + KEEP, x:x + KEEP]
        return out


def _fill_gaps(points):
    """Frames where no face was found borrow their points from the nearest frames that had one."""
    seen = [i for i, p in enumerate(points) if p is not None]
    if not seen:
        return None
    filled = np.empty((len(points), 4, 2), dtype=np.float32)
    for axis in range(8):
        values = [points[i].flat[axis] for i in seen]
        filled.reshape(len(points), 8)[:, axis] = np.interp(range(len(points)), seen, values)
    return filled
