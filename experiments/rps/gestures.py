"""The player's hand in the laptop camera: MediaPipe's Hand Landmarker (21 keypoints per hand, Google's model
hand_landmarker.task) and rules on those keypoints for rock, paper, scissors and the thumbs-up that starts a
round.

The rules use the keypoints in metres (MediaPipe's world landmarks, centred on the hand), so they do not depend on how
far away or how turned the hand is (from the front or from the side): a finger is straight when its tip is clearly
farther from the wrist than its middle knuckle; the thumb is down when its tip lies on the index or middle finger.

  rock       no finger straight, the thumb down on the hand (over or along the fist; THUMB_DOWN_RATIO)
  thumbs_up  no finger straight, the thumb raised, even a little: the sign to start a round (as a throw it is
             rock)
  paper      index, middle, ring and pinky straight
  scissors   index and middle straight, ring and pinky bent (the thumb does not count)
"""

import time
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/"
             "hand_landmarker.task")
DEFAULT_MODEL = Path.home() / ".cache/rwr_rps/hand_landmarker.task"

WRIST = 0
THUMB = (1, 2, 3, 4)  # CMC, MCP, IP, tip
FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
# a finger is straight when its tip is clearly farther from the wrist than its middle knuckle (PIP) and its segments
# do not bend back much: robust from the side too, where the fingers hide each other and the angles are noisy
EXTEND_RATIO = 1.15        # wrist->tip at least this times wrist->PIP
STRAIGHT_DEG = 75.0        # MCP->PIP and DIP->tip less than this apart
THUMB_OUT_RATIO = 0.6      # the thumb is out when its tip is this far from the index knuckle (in palm lengths)
# a fist is rock only with the thumb tip this close to the index or middle finger (palm lengths, ~3 cm): lying on the
# fist or along it. Raised even a little: a thumbs-up
THUMB_DOWN_RATIO = 0.3
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def _angle_deg(u, v):
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def fingers_out(points):
    """{finger: straight?} for thumb, index, middle, ring and pinky, from the 21 keypoints (n x 3)."""
    p = np.asarray(points, dtype=float)
    out = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        extended = np.linalg.norm(p[tip] - p[WRIST]) > EXTEND_RATIO * np.linalg.norm(p[pip] - p[WRIST])
        out[name] = bool(extended and _angle_deg(p[pip] - p[mcp], p[tip] - p[dip]) < STRAIGHT_DEG)
    palm = np.linalg.norm(p[FINGERS["middle"][0]] - p[WRIST])
    thumb_away = np.linalg.norm(p[THUMB[3]] - p[FINGERS["index"][0]]) / (palm + 1e-9)
    thumb_straight = _angle_deg(p[THUMB[2]] - p[THUMB[1]], p[THUMB[3]] - p[THUMB[2]]) < 40.0
    out["thumb"] = bool(thumb_away > THUMB_OUT_RATIO and thumb_straight)
    return out


def thumb_down(points):
    """Is the thumb down on the hand: its tip near a joint of the index or middle finger (as in a fist)?"""
    p = np.asarray(points, dtype=float)
    palm = np.linalg.norm(p[FINGERS["middle"][0]] - p[WRIST])
    joints = p[list(FINGERS["index"]) + list(FINGERS["middle"])]
    return bool(np.min(np.linalg.norm(joints - p[THUMB[3]], axis=1)) / (palm + 1e-9) < THUMB_DOWN_RATIO)


def classify(points):
    """'rock', 'thumbs_up', 'paper', 'scissors' or None, from the 21 keypoints."""
    f = fingers_out(points)
    i, m, r, k = f["index"], f["middle"], f["ring"], f["pinky"]
    if i and m and r and k:
        return "paper"
    if not (i or m or r or k):  # a fist: rock only with the thumb down on it, any raised thumb is a thumbs-up
        return "rock" if thumb_down(points) else "thumbs_up"
    if i and m and not r and not k:
        return "scissors"
    return None


def throw(gesture):
    """The gesture as a throw of the game: a thumbs-up is a fist, so rock."""
    return "rock" if gesture == "thumbs_up" else gesture


def model_path(path=None, log=print):
    """The Hand Landmarker's model file: path, or DEFAULT_MODEL (downloaded from Google the first time)."""
    if path:
        path = Path(path).expanduser()
        if not path.exists():
            raise SystemExit(f"no hand landmarker model at {path}")
        return path
    if not DEFAULT_MODEL.exists():
        log(f"  downloading MediaPipe's hand landmarker model to {DEFAULT_MODEL}", "dim")
        DEFAULT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        tmp = DEFAULT_MODEL.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(DEFAULT_MODEL)
    return DEFAULT_MODEL


class Detector:
    """MediaPipe's Hand Landmarker on camera frames (video mode: it tracks the hand from frame to frame)."""

    def __init__(self, model):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=1, min_hand_detection_confidence=0.4,
            min_hand_presence_confidence=0.4, min_tracking_confidence=0.4)  # a hand seen from the side scores lower
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.t0 = time.monotonic()
        self.last_ms = -1

    def detect(self, rgb):
        """(gesture or None, keypoints in the image (21 x 2, 0..1) or None) of the hand in an RGB frame."""
        ms = max(self.last_ms + 1, int((time.monotonic() - self.t0) * 1000))  # strictly increasing
        self.last_ms = ms
        result = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                                data=np.ascontiguousarray(rgb)), ms)
        if not result.hand_landmarks:
            return None, None
        image_points = np.array([(lm.x, lm.y) for lm in result.hand_landmarks[0]])
        world = result.hand_world_landmarks[0] if result.hand_world_landmarks else result.hand_landmarks[0]
        return classify(np.array([(lm.x, lm.y, lm.z) for lm in world])), image_points

    def close(self):
        self.landmarker.close()
