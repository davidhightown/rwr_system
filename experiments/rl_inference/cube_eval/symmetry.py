"""A cube without markings looks the same in 24 orientations, so the detector's corner labels are only defined up to
one of them: a plain cube's detections can jump by 90 or 180 degrees from one frame to the next. These functions pick,
of the 24 equivalent orientations, the one closest to a reference. Rotation matrices map the cube frame to the camera
frame; the cube frame's origin is the cube's centre and its axes the face normals."""

import numpy as np
from scipy.spatial.transform import Rotation

CUBE_SYMMETRIES = Rotation.create_group("O")  # the 24 rotations that map a cube onto itself
_SYMMETRY_MATRICES = CUBE_SYMMETRIES.as_matrix()


def closest_symmetry(R, ref):
    """The 3x3 symmetry S of the cube for which R @ S is closest to ref (both 3x3, cube to camera)."""
    candidates = np.asarray(R, dtype=float) @ _SYMMETRY_MATRICES       # (24, 3, 3)
    # angle of ref^T R S is arccos((trace - 1) / 2): the largest trace is the smallest angle
    traces = np.einsum("ij,nij->n", np.asarray(ref, dtype=float), candidates)
    return _SYMMETRY_MATRICES[int(np.argmax(traces))]


def closest_equivalent(R, ref):
    """Of the 24 orientations that look like R, the one closest to ref (both 3x3)."""
    return np.asarray(R, dtype=float) @ closest_symmetry(R, ref)


def angle_deg(R1, R2):
    """Angle in degrees of the rotation from R1 to R2 (both 3x3)."""
    return float(np.degrees(Rotation.from_matrix(np.asarray(R1).T @ np.asarray(R2)).magnitude()))
