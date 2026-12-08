"""The 7 mm rule of the rock-paper-scissors hand: the inside of the hand carries sticky pads, so no two palm-side
surfaces may come closer than MIN_CLEARANCE_M, in any pose the game commands and on the way between them.

The URDF has no collision geometry, so the distances are measured on the visual meshes (the STL files RViz and the
digital twin draw): each link's mesh is sampled as a point cloud (SPACING_M apart), placed with the forward kinematics
of pybullet (the same URDF and joint names as cube_eval/twin_render.py) and the closest pair of points between two
links is found with a k-d tree. The sampled distance is at most about one spacing above the true one, so a pose
passes only with MIN_CLEARANCE_M + margin.

Checked pairs (PROTECTED_PAIRS), the surfaces that face each other when the hand closes:
- every fingertip (index, middle, ring, pinky fingertip_assembly) and the thumb's two outer links (thumb_pp, thumb_dp)
  against the palm,
- the thumb's two outer links against every link of the four fingers.
Not checked: neighbouring fingers side by side, and each knuckle against the palm. They touch already in the open
hand (<= 0.1 mm in the model), through the mechanism and not with the palm side.
"""

import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

MIN_CLEARANCE_M = 0.007
DEFAULT_MARGIN_M = 0.0015  # sampling error (<= SPACING_M) and some tracking error of the motors
SPACING_M = 0.001
FINGERS = ("index", "middle", "ring", "pinky")
THUMB_OUTER = ("thumb_pp", "thumb_dp")


def protected_pairs():
    pairs = [("palm", f"{f}_fingertip_assembly") for f in FINGERS]
    pairs += [("palm", t) for t in THUMB_OUTER]
    pairs += [(t, f"{f}_{part}") for t in THUMB_OUTER for f in FINGERS for part in ("ap", "pp", "fingertip_assembly")]
    return pairs


PROTECTED_PAIRS = protected_pairs()


def _sample_mesh(path, scale, spacing):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(path))
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)] * scale  # (n, 3 corners, xyz)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = max(300, int(area.sum() / spacing ** 2))
    rng = np.random.default_rng(0)  # the same points every time
    pick = rng.choice(len(tri), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    t = tri[pick]
    # the vertices too: the corners and edges, where the closest points of two parts often are
    return np.vstack([t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0]),
                      np.unique(tri.reshape(-1, 3), axis=0)])


class Clearance:
    """Distances between the protected links of --hand's model in given joint angles (degrees, by joint name)."""

    def __init__(self, hand="v2", spacing=SPACING_M, pairs=PROTECTED_PAIRS):
        import pybullet as p
        from ament_index_python.packages import get_package_share_directory
        from cube_eval.twin import hand_urdf
        from cube_eval.twin_render import hand_urdf_for_pybullet, quiet

        share = Path(get_package_share_directory("viz"))
        urdf = hand_urdf(hand)
        self.pairs = list(pairs)
        wanted = {name for pair in self.pairs for name in pair}
        self.points = {}  # link -> points in the link's frame
        for link in ET.fromstring(urdf).iter("link"):
            name, visual = link.get("name"), link.find("visual")
            if name not in wanted or visual is None:
                continue
            origin, mesh = visual.find("origin"), visual.find("geometry/mesh")
            xyz = np.array([float(v) for v in origin.get("xyz").split()]) if origin is not None else np.zeros(3)
            rpy = [float(v) for v in origin.get("rpy").split()] if origin is not None else [0.0, 0.0, 0.0]
            path = share / re.sub(r"^package://viz/", "", mesh.get("filename"))
            scale = float((mesh.get("scale") or "1").split()[0])
            self.points[name] = Rotation.from_euler("xyz", rpy).apply(_sample_mesh(path, scale, spacing)) + xyz
        missing = wanted - set(self.points)
        if missing:
            raise RuntimeError(f"the {hand} model has no mesh for {sorted(missing)}")

        self.p = p
        with tempfile.TemporaryDirectory() as folder, quiet():
            self.client = p.connect(p.DIRECT)
            self.body = p.loadURDF(str(hand_urdf_for_pybullet(share, folder, hand)), useFixedBase=True,
                                   physicsClientId=self.client)
        infos = [p.getJointInfo(self.body, i, physicsClientId=self.client)
                 for i in range(p.getNumJoints(self.body, physicsClientId=self.client))]
        self.joint_index = {info[1].decode(): info[0] for info in infos}
        self.link_index = {info[12].decode(): info[0] for info in infos}

        # a k-d tree per link in its own frame, built once; a pose moves the other link's points into that frame
        self.trees = {name: cKDTree(pts) for name, pts in self.points.items()}
        self.centre = {name: pts.mean(axis=0) for name, pts in self.points.items()}
        self.radius = {name: float(np.max(np.linalg.norm(pts - self.centre[name], axis=1)))
                       for name, pts in self.points.items()}

    def _frames(self, pose_deg):
        """{link: (rotation matrix, position)} in the model's root frame."""
        p = self.p
        for name, deg in pose_deg.items():
            if name in self.joint_index:
                p.resetJointState(self.body, self.joint_index[name], np.radians(float(deg)),
                                  physicsClientId=self.client)
        frames = {}
        for name in self.points:
            if name in self.link_index:
                state = p.getLinkState(self.body, self.link_index[name], computeForwardKinematics=True,
                                       physicsClientId=self.client)
                pos, orn = state[4], state[5]
            else:  # the base link
                pos, orn = p.getBasePositionAndOrientation(self.body, physicsClientId=self.client)
            frames[name] = (Rotation.from_quat(orn).as_matrix(), np.asarray(pos))
        return frames

    def distances(self, pose_deg, upto=0.02):
        """{(link a, link b): closest distance (m)} of the protected pairs; pairs farther than upto get upto."""
        frames = self._frames(pose_deg)
        out = {}
        for a, b in self.pairs:
            Ra, pa = frames[a]
            Rb, pb = frames[b]
            gap = np.linalg.norm(Ra @ self.centre[a] + pa - Rb @ self.centre[b] - pb) - self.radius[a] - self.radius[b]
            if gap >= upto:  # the bounding spheres are farther apart than upto
                out[(a, b)] = upto
                continue
            if len(self.points[a]) < len(self.points[b]):  # query the smaller cloud in the larger one's tree
                (a_, Ra, pa), (b_, Rb, pb) = (b, Rb, pb), (a, Ra, pa)
            else:
                a_, b_ = a, b
            pts = (self.points[b_] @ Rb.T + pb - pa) @ Ra  # b_'s points in a_'s frame
            d, _ = self.trees[a_].query(pts, distance_upper_bound=upto)
            out[(a, b)] = float(min(np.min(d), upto))
        return out

    def closest(self, pose_deg, upto=0.02):
        """(distance (m), (link a, link b)) of the closest protected pair (upto: no closer pair within upto)."""
        d = self.distances(pose_deg, upto)
        pair = min(d, key=d.get)
        return d[pair], pair


def path_samples(start, end, max_step_deg=2.0):
    """Joint-space samples from start to end (dicts of degrees, the same keys), at most max_step_deg apart per joint,
    end included, start not."""
    keys = list(start)
    a = np.array([start[k] for k in keys], dtype=float)
    b = np.array([end[k] for k in keys], dtype=float)
    n = max(1, int(np.ceil(np.max(np.abs(b - a)) / max_step_deg)))
    return [dict(zip(keys, a + (b - a) * i / n)) for i in range(1, n + 1)]


def check_motion(clearance, keyframes, start, required):
    """The closest approach along the joint-space path start -> keyframes[0] -> ...: (distance (m), pair, index of
    the keyframe whose way in it was on). Stops at the first sample below required."""
    worst = (np.inf, None, None)
    previous = start
    for i, frame in enumerate(keyframes):
        for sample in path_samples(previous, frame):
            d, pair = clearance.closest(sample, upto=required + 0.003)
            if d < worst[0]:
                worst = (d, pair, i)
            if d < required:
                return worst
        previous = frame
    return worst
