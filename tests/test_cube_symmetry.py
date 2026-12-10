"""Offline tests of the cube detector on a cube whose faces look alike: no network, no camera. A fake network gives the
corners of a spinning cube, labelled in one of the cube's 24 symmetric ways that changes from frame to frame."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rl_inference"))

from cube_eval.symmetry import CUBE_SYMMETRIES, angle_deg, closest_equivalent  # noqa: E402

torch = pytest.importorskip("torch")
from cube_eval.detector import CubePoseEstimator, cube_corners  # noqa: E402

K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
EDGE = 0.045
T = np.array([0.01, -0.02, 0.30])  # the cube 30 cm in front of the camera
SYMMETRIES = CUBE_SYMMETRIES.as_matrix()


def test_closest_equivalent_undoes_any_symmetric_relabelling():
    rng = np.random.default_rng(0)
    for _ in range(200):
        truth = Rotation.random(random_state=rng).as_matrix()
        reference = truth @ Rotation.from_rotvec(rng.normal(size=3) * 0.15).as_matrix()  # within ~30 deg
        relabelled = truth @ SYMMETRIES[rng.integers(24)]
        assert angle_deg(closest_equivalent(relabelled, reference), truth) < 1e-6


class FakeNetwork:
    """get_detections() as the Mask R-CNN gives them: the cube's 8 corners in pixels, labelled with symmetry S."""

    def __init__(self):
        self.R, self.S, self.noise_px, self.rng = np.eye(3), np.eye(3), 0.0, np.random.default_rng(1)

    def get_detections(self, images):
        rvec = cv2.Rodrigues(self.R @ self.S)[0]
        pixels, _ = cv2.projectPoints(cube_corners(EDGE).astype(float), rvec, T, K, None)
        pixels = pixels.reshape(8, 2) + self.rng.normal(scale=self.noise_px, size=(8, 2))
        keypoints = np.concatenate([pixels, np.ones((8, 1))], axis=1)
        return [dict(scores=torch.tensor([0.95]), keypoints=torch.tensor(keypoints[None], dtype=torch.float32))]


def estimator(symmetric):
    est = CubePoseEstimator.__new__(CubePoseEstimator)  # without loading the checkpoint
    est.torch, est.device, est.model = torch, torch.device("cpu"), FakeNetwork()
    est.model_points, est.min_score, est.crop = cube_corners(EDGE), 0.3, None
    est.last_pose, est.misses, est.symmetric, est.reference = None, 0, symmetric, None
    return est


IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.mark.parametrize("rate", [1.0, 2.0, 4.0])  # rad/s, detections at 10 Hz
def test_a_plain_cube_spinning_with_relabelled_corners_is_tracked(rate):
    est = estimator(symmetric=True)
    est.model.noise_px = 0.5
    rng = np.random.default_rng(2)
    axis = np.array([0.3, -0.2, 1.0]) / np.linalg.norm([0.3, -0.2, 1.0])
    start = Rotation.from_euler("xyz", [20, -30, 10], degrees=True)
    errors, steps = [], []
    previous = None
    for i in range(60):
        truth = (Rotation.from_rotvec(axis * rate * i / 10) * start).as_matrix()
        est.model.R, est.model.S = truth, SYMMETRIES[rng.integers(24)]  # a new labelling every frame
        R, t, _, _ = est.detect(IMAGE, K)
        assert np.linalg.norm(t - T) < 0.003
        if i == 0:
            offset = R.T @ truth  # which of the 24 the first detection was taken as: the rest must follow it
        errors.append(angle_deg(R @ offset, truth))
        if previous is not None:
            steps.append(angle_deg(previous, R))
        previous = R
    assert max(errors) < 3.0, max(errors)
    assert max(steps) < np.degrees(rate / 10) + 3.0  # no 90 or 180 deg jumps


def test_without_snapping_the_relabelled_corners_make_the_orientation_jump():
    est = estimator(symmetric=False)
    rng = np.random.default_rng(3)
    jumps = 0
    previous = None
    for i in range(30):
        est.model.R = Rotation.from_rotvec([0, 0, 0.2 * i / 10]).as_matrix()
        est.model.S = SYMMETRIES[rng.integers(24)]
        R = est.detect(IMAGE, K)[0]
        if previous is not None and angle_deg(previous, R) > 45:
            jumps += 1
        previous = R
    assert jumps > 10


def test_a_lettered_cube_is_unchanged_by_snapping():
    est = estimator(symmetric=True)
    for i in range(20):
        truth = Rotation.from_rotvec([0.1, 0, 1.5 * i / 10]).as_matrix()
        est.model.R = truth  # always labelled the same way (S = identity)
        assert angle_deg(est.detect(IMAGE, K)[0], truth) < 0.5


def test_the_orientation_is_kept_while_the_cube_is_lost():
    est = estimator(symmetric=True)
    est.model.R = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    first = est.detect(IMAGE, K)[0]
    est.misses = 10  # lost long enough that the refinement no longer starts from the last pose
    est.last_pose = None
    est.model.R = Rotation.from_euler("z", 25, degrees=True).as_matrix()
    est.model.S = SYMMETRIES[7]
    assert abs(angle_deg(first, est.detect(IMAGE, K)[0]) - 15) < 1.0
