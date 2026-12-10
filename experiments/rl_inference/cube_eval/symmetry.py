"""A cube without markings looks the same in 24 orientations, so the detector's corner labels are only defined up to
one of them: a plain cube's detections can jump by 90 or 180 degrees from one frame to the next. Rotation matrices map
the cube frame to the camera frame; the cube frame's origin is the cube's centre and its axes the face normals."""

import numpy as np
from scipy.spatial.transform import Rotation

CUBE_SYMMETRIES = Rotation.create_group("O")  # the 24 rotations that map a cube onto itself
SYMMETRY_MATRICES = CUBE_SYMMETRIES.as_matrix()


def closest_symmetry(R, ref):
    """The 3x3 symmetry S of the cube for which R @ S is closest to ref (both 3x3, cube to camera)."""
    candidates = np.asarray(R, dtype=float) @ SYMMETRY_MATRICES        # (24, 3, 3)
    # angle of ref^T R S is arccos((trace - 1) / 2): the largest trace is the smallest angle
    traces = np.einsum("ij,nij->n", np.asarray(ref, dtype=float), candidates)
    return SYMMETRY_MATRICES[int(np.argmax(traces))]


def relabel(model_points, R, ref):
    """For PnP that found R from the network's corner labels: the cube's model points in the labelling of ref, and the
    pose R would be in it. PnP with the returned points gives orientations next to ref (both 3x3), not 90 or 180 degrees
    away when the network labelled the corners differently from the frame of ref."""
    S = closest_symmetry(R, ref)
    # R @ p_i = (R @ S) @ (S.T @ p_i): rows p_i become p_i @ S
    return (np.asarray(model_points) @ S).astype(np.float32), np.asarray(R, dtype=float) @ S
