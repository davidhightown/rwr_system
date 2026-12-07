"""
Build the baby hand's robot models from the Fusion 360 export (hand_model.json + meshes/*.stl, task_x).

    python build_from_fusion.py <export>   # fusion_export/<date>/ + the export's meshes/ (fusion_export/README.md)

Current models: the export of 7 Dec 2026 (model v2). The 27 Nov export (v1) had the thumb rotated 33.35 deg.

Writes, next to this file:
  orcahand_baby.urdf.xacro   RViz, digital twin, retargeting (same link and joint names as orcahand_v2)
  scheme_orcahand_baby.yaml  retargeter scheme (as scheme_orcahand_v2.yaml)
  meshes/right/*.stl         reduced meshes in each link's frame (mm, scaled by 0.001 in the URDF)
  sim/orcahand_baby_sim.urdf the simulation's URDF (right_ prefix, collisions; from right_forearm, as the ORCA v2
                             USD of faive_lab), converted to USD with faive_lab's scripts/convert_baby_hand.py

Frames: the baby hand replaces the full-size hand's top tower with its wrist adapter (same 96 x 93 mm footprint on
the unchanged forearm), so hand_root, mount and forearm are orcahand_v2's. Every hand link's frame sits on its
joint's pivot with the export's hand-frame axes (+z fingers, +y palm, +x pinky side). Joint angles follow ORCA's
convention (the ORCA v2 URDF): bending positive, abduction positive towards the THUMB side (the export counts towards
the pinky; mirrored here), thumb_cmc positive across the palm. Masses and inertias: solid PLA (the export's *_print).
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "orcahand_v2"
FOREARM_STL = V2 / "meshes/right/ForeArmStructure-Model.stl"

# from orcahand_v2.urdf.xacro (unchanged stand)
HAND_ROOT_TO_FOREARM_RPY = (1.5707963267948966, 0.0, 0.0)
MOUNT_XYZ = (-0.01, 0.0, -0.058)
FOREARM_TO_TOWER = dict(xyz=(-0.010000000000000018, 0.05230000000000584, -2.0816681711721685e-17),
                        rpy=(-1.5707963267948966, 1.570796326794894, 0.0))
ADAPTER_YAW_ON_TOWER = np.pi
"""The adapter's design frame on the tower's place: its footprint is symmetric, so the orientation comes from the hand:
turned by pi about the vertical, the palm faces the forearm's palm side as on orcahand_v2 (checked: palm normal and
thumb->pinky direction then agree with orcahand_v2's in the forearm frame)."""
FOREARM_INERTIAL = dict(xyz=(0, 0, 0), mass=7.422534035794272,
                        inertia=dict(ixx=128.42914594201977, iyy=109.76325397225321, izz=132.90351561760636,
                                     ixy=-2.0853774551088136, ixz=2.8418689623777025e-14, iyz=-2.1822987861241932e-17))

# export link -> URDF link (the names the ROS code, the retargeter and faive_lab's ".*_fingertip_assembly" expect)
LINK_NAMES = {"carpal": "palm", "wrist_adapter": "wrist_adapter",
              **{f"{f}_{p}": f"{f}_{p}" for f in ("index", "middle", "ring", "pinky") for p in ("ap", "pp")},
              **{f"{f}_ip": f"{f}_fingertip_assembly" for f in ("index", "middle", "ring", "pinky")},
              **{f"thumb_{p}": f"thumb_{p}" for p in ("tp", "ap", "pp", "dp")}}
SIM_NAMES = {"palm": "carpals"}  # the ORCA v2 USD calls the palm right_carpals
DISTAL = {"thumb": "thumb_dp", "index": "index_ip", "middle": "middle_ip", "ring": "ring_ip", "pinky": "pinky_ip"}
ABD_MIRRORED = ("index_abd", "middle_abd", "ring_abd", "pinky_abd")
JOINT_ORDER = ["wrist", "thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip", "index_abd", "index_mcp", "index_pip",
               "middle_abd", "middle_mcp", "middle_pip", "ring_abd", "ring_mcp", "ring_pip", "pinky_abd", "pinky_mcp",
               "pinky_pip"]
CLUSTER_MM = {"carpal": 0.35, "wrist_adapter": 0.6}  # vertex-cluster size for the big meshes; others are kept
# Simulation collisions, as the ORCA v2 USD: a few convex hulls per link (PhysX's automatic convex decomposition, up to
# 32 hulls per link, made training 9x slower than ORCA v2). The palm: a grid of slabs across (x) and along (z) the
# hand, each through the palm's full thickness; the finger and thumb links: slices along their length. The forearm
# and the wrist adapter get none: the cube never reaches them before an episode ends, and a hull of the adapter
# would enclose the base of the palm.
COLLISION_GRID = {"carpal": (3, 4)}
COLLISION_SLICES = {"ap": 2, "pp": 3, "ip": 3, "tp": 2, "dp": 3}


# ---------------------------------------------------------------------------------------------------- meshes
def read_stl(path):
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    tri = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return tri["v"].reshape(-1, 3, 3).astype(np.float64)


def write_stl(path, triangles):
    triangles = np.asarray(triangles, dtype=np.float64)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    out = np.zeros(len(triangles), dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    out["n"], out["v"] = normals, triangles.reshape(-1, 9)
    Path(path).write_bytes(b"baby hand mesh".ljust(80, b"\0") + struct.pack("<I", len(out)) + out.tobytes())


def split_triangles(triangles, axis_bins):
    """Pieces of a mesh for convex hulls: [(axis, bins), ...] cut the vertices into equal-width bins per axis (a grid);
    a triangle belongs to every piece one of its vertices falls in, so neighbouring pieces overlap and leave no gap."""
    verts = triangles.reshape(-1, 3)
    cell = np.zeros(len(verts), dtype=np.int64)
    for axis, bins in axis_bins:
        t = verts @ axis
        edges = np.linspace(t.min(), t.max(), bins + 1)
        cell = cell * bins + np.clip(np.searchsorted(edges, t, side="right") - 1, 0, bins - 1)
    cell = cell.reshape(-1, 3)
    pieces = [triangles[(cell == c).any(axis=1)] for c in np.unique(cell)]
    return [p for p in pieces if len(p) >= 4]


def collision_pieces(link, triangles):
    """The convex pieces of a link's simulation collision (COLLISION_GRID / COLLISION_SLICES), in its frame."""
    if link in COLLISION_GRID:
        nx, nz = COLLISION_GRID[link]
        return split_triangles(triangles, [(np.array([1.0, 0, 0]), nx), (np.array([0, 0, 1.0]), nz)])
    verts = triangles.reshape(-1, 3)
    axis = np.linalg.svd(verts - verts.mean(0), full_matrices=False)[2][0]  # the link's long axis
    return split_triangles(triangles, [(axis, COLLISION_SLICES[link.split("_")[-1]])])


def cluster(triangles, size):
    """Vertex clustering: merge the vertices in each size-mm cell to their mean; drop collapsed and duplicate faces."""
    verts = triangles.reshape(-1, 3)
    keys, inverse = np.unique(np.floor(verts / size).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(keys), 3))
    np.add.at(sums, inverse, verts)
    centres = sums / np.bincount(inverse, minlength=len(keys))[:, None]
    faces = inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return centres[faces[np.sort(unique)]]


# ---------------------------------------------------------------------------------------------------- maths
def rpy_of(rot):
    """URDF roll-pitch-yaw (fixed-axis xyz) of a rotation matrix."""
    pitch = np.arcsin(-np.clip(rot[2, 0], -1, 1))
    if abs(np.cos(pitch)) > 1e-9:
        return np.arctan2(rot[2, 1], rot[2, 2]), pitch, np.arctan2(rot[1, 0], rot[0, 0])
    return np.arctan2(-rot[1, 2], rot[1, 1]), pitch, 0.0


def matrix_of(rpy):
    """Rotation matrix of URDF roll-pitch-yaw (fixed-axis xyz)."""
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def inertia_tensor(moments, axes):
    axes = np.asarray(axes, dtype=float)  # rows = principal axes
    return axes.T @ np.diag(moments) @ axes


def fmt(values):
    return " ".join(f"{float(v):.9g}" for v in values)


# ---------------------------------------------------------------------------------------------------- the model
class Model:
    def __init__(self, export_dir):
        self.dir = Path(export_dir)
        model = json.loads((self.dir / "hand_model.json").read_text())
        self.links, self.joints = model["links"], {j["name"]: dict(j) for j in model["joints"]}
        for name in ABD_MIRRORED:  # export: positive towards the pinky; ORCA v2 URDF: towards the thumb
            j = self.joints[name]
            j["axis_orca_positive"] = [-a for a in j["axis_orca_positive"]]
            j["range_deg"] = [-j["range_deg"][1], -j["range_deg"][0]]
        adapter = self.links["wrist_adapter"]
        m = np.array(adapter["native_to_hand_matrix_cm"], dtype=float).reshape(4, 4)
        self.r_nh, self.t_nh = m[:3, :3], m[:3, 3] * 10.0  # hand = r_nh @ native + t_nh (mm)
        self.child_of = {j["child"]: j for j in self.joints.values()}

    def origin_mm(self, link):
        """A hand link's frame origin in the hand frame: its joint's pivot."""
        return np.array(self.child_of[link]["point_on_axis_mm"], dtype=float)

    def to_link(self, link, points_hand):
        if link == "wrist_adapter":
            return (points_hand - self.t_nh) @ self.r_nh  # = r_nh.T @ (p - t) per row
        return points_hand - self.origin_mm(link)

    def fingertip(self, finger):
        """Fingertip frame: the distal mesh's point furthest along its link (pivot -> mesh centre), in its frame."""
        link = DISTAL[finger]
        verts = read_stl(self.dir / self.links[link]["stl"]).reshape(-1, 3) - self.origin_mm(link)
        direction = verts.mean(0) / np.linalg.norm(verts.mean(0))
        return verts[np.argmax(verts @ direction)]

    def write_meshes(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "collision").mkdir(exist_ok=True)
        for old in (out_dir / "collision").glob("*.stl"):
            old.unlink()
        report, self.collisions = [], {}
        for link, info in self.links.items():
            tri = self.to_link(link, read_stl(self.dir / info["stl"]).reshape(-1, 3)).reshape(-1, 3, 3)
            before = len(tri)
            if link in CLUSTER_MM:
                tri = cluster(tri, CLUSTER_MM[link])
            write_stl(out_dir / f"{LINK_NAMES[link]}.stl", tri)
            pieces = [] if link == "wrist_adapter" else collision_pieces(link, tri)
            for i, piece in enumerate(pieces):  # stored as its convex hull: all PhysX uses of it
                points = piece.reshape(-1, 3)
                write_stl(out_dir / "collision" / f"{LINK_NAMES[link]}_{i}.stl", points[ConvexHull(points).simplices])
            self.collisions[LINK_NAMES[link]] = len(pieces)
            report.append((LINK_NAMES[link], before, len(tri), len(pieces)))
        shutil.copyfile(FOREARM_STL, out_dir / "forearm.stl")
        return report

    def inertial(self, link):
        info = self.links[link]
        com = np.array(info["com_mm"], dtype=float)
        tensor = inertia_tensor(info["principal_moments_kg_m2_print"], info["principal_axes"])
        if link != "wrist_adapter":  # COM and axes of the hand links are in the hand frame; the adapter's native
            com = com - self.origin_mm(link)
        return com / 1000.0, float(info["mass_kg_print"]), tensor

    def joint_origin(self, joint):
        """(xyz m, rpy) of a joint's child frame in its parent's frame at zero."""
        j = self.joints[joint]
        if joint == "wrist":  # adapter (native) -> palm (hand axes at the wrist pivot)
            rot = self.r_nh.T
            return rot @ (np.array(j["point_on_axis_mm"]) - self.t_nh) / 1000.0, rpy_of(rot)
        parent_origin = self.origin_mm(j["parent"]) if j["parent"] != "wrist_adapter" else None
        return (np.array(j["point_on_axis_mm"]) - parent_origin) / 1000.0, (0.0, 0.0, 0.0)

    # ---------------------------------------------------------------------------------------------- URDF
    def urdf(self, sim):
        name = (lambda n: "right_" + SIM_NAMES.get(n, n)) if sim else (lambda n: n)
        mesh = (lambda n: f"../meshes/right/{n}.stl") if sim else \
            (lambda n: f"package://viz/models/orcahand_baby/meshes/right/{n}.stl")
        out = ['<?xml version="1.0" ?>',
               f'<robot name="{"orcahand_right" if sim else "orcahand_baby"}" xmlns:xacro="http://www.ros.org/wiki/xacro">',
               "\t<!-- generated by build_from_fusion.py from the Fusion export; do not edit by hand -->"]
        if not sim:
            out += ['\t<xacro:arg name="hand_chirality" default="right"/>',
                    '\t<material name="white">\n\t\t<color rgba="1 1 1 1"/>\n\t</material>',
                    '\t<link name="hand_root"/>',
                    self.fixed("hand_root_fixed", "hand_root", "forearm", (0, 0, 0), HAND_ROOT_TO_FOREARM_RPY,
                               "stand the hand upright, fingers along +z, as orcahand_v2"),
                    '\t<!-- centre of the forearm\'s flat bottom face, same orientation as hand_root (as orcahand_v2) -->',
                    '\t<link name="mount"/>', self.fixed("mount_fixed", "hand_root", "mount", MOUNT_XYZ, (0, 0, 0))]
        f = FOREARM_INERTIAL
        out.append(self.link(name("forearm"), mesh("forearm"), np.array(f["xyz"]), f["mass"], None, sim,
                             inertia_dict=f["inertia"], collisions=[]))
        adapter_rpy = rpy_of(matrix_of(FOREARM_TO_TOWER["rpy"]) @ matrix_of((0.0, 0.0, ADAPTER_YAW_ON_TOWER)))
        out.append(self.fixed("right_wrist_adapter_fixed" if sim else "wrist_adapter_fixed",
                              name("forearm"), name("wrist_adapter"), FOREARM_TO_TOWER["xyz"], adapter_rpy,
                              "the wrist adapter sits where orcahand_v2's top tower sits (same footprint), turned so "
                              "the palm faces the forearm's palm side"))
        for link in ["wrist_adapter", "carpal"] + [l for l in self.links if l not in ("wrist_adapter", "carpal")]:
            com, mass, tensor = self.inertial(link)
            pieces = [f"../meshes/right/collision/{LINK_NAMES[link]}_{i}.stl"
                      for i in range(self.collisions.get(LINK_NAMES[link], 0))]
            out.append(self.link(name(LINK_NAMES[link]), mesh(LINK_NAMES[link]), com, mass, tensor, sim, collisions=pieces))
        for joint in JOINT_ORDER:
            j = self.joints[joint]
            xyz, rpy = self.joint_origin(joint)
            lo, hi = np.radians(j["range_deg"])
            out.append(
                f'\t<joint name="{name(joint)}" type="revolute">\n'
                f'\t\t<parent link="{name(LINK_NAMES[j["parent"]])}"/>\n\t\t<child link="{name(LINK_NAMES[j["child"]])}"/>\n'
                f'\t\t<origin xyz="{fmt(xyz)}" rpy="{fmt(rpy)}"/>\n\t\t<axis xyz="{fmt(j["axis_orca_positive"])}"/>\n'
                f'\t\t<limit lower="{lo:.9g}" upper="{hi:.9g}" effort="100" velocity="100"/>\n\t</joint>')
        if not sim:
            for finger, link in DISTAL.items():
                out += [f'\t<link name="{finger}_fingertip"/>',
                        self.fixed(f"{finger}_fingertip_fixed", LINK_NAMES[link], f"{finger}_fingertip",
                                   self.fingertip(finger) / 1000.0, (0, 0, 0))]
        out.append("</robot>")
        return "\n".join(out) + "\n"

    @staticmethod
    def fixed(joint, parent, child, xyz, rpy, comment=None):
        note = f"\t<!-- {comment} -->\n" if comment else ""
        return (f'{note}\t<joint name="{joint}" type="fixed">\n\t\t<parent link="{parent}"/>\n\t\t<child link="{child}"/>\n'
                f'\t\t<origin xyz="{fmt(xyz)}" rpy="{fmt(rpy)}"/>\n\t</joint>')

    @staticmethod
    def link(name, mesh, com, mass, tensor, sim, inertia_dict=None, collisions=()):
        if inertia_dict is None:
            t = tensor
            inertia_dict = dict(ixx=t[0, 0], iyy=t[1, 1], izz=t[2, 2], ixy=t[0, 1], ixz=t[0, 2], iyz=t[1, 2])
        inertia = " ".join(f'{k}="{float(v):.9g}"' for k, v in inertia_dict.items())
        geometry = f'<geometry>\n\t\t\t\t<mesh filename="{mesh}" scale="0.001 0.001 0.001"/>\n\t\t\t</geometry>'
        visual = f'\t\t<visual>\n\t\t\t<origin xyz="0 0 0" rpy="0 0 0"/>\n\t\t\t{geometry}\n' + \
                 ('' if sim else '\t\t\t<material name="white"/>\n') + '\t\t</visual>\n'
        collision = "".join(
            f'\t\t<collision>\n\t\t\t<origin xyz="0 0 0" rpy="0 0 0"/>\n\t\t\t<geometry>\n\t\t\t\t<mesh filename="{piece}" '
            f'scale="0.001 0.001 0.001"/>\n\t\t\t</geometry>\n\t\t</collision>\n' for piece in collisions) if sim else ""
        return (f'\t<link name="{name}">\n\t\t<inertial>\n\t\t\t<origin xyz="{fmt(com)}" rpy="0 0 0"/>\n'
                f'\t\t\t<mass value="{mass:.9g}"/>\n\t\t\t<inertia {inertia}/>\n\t\t</inertial>\n{visual}{collision}\t</link>')

    def scheme(self):
        v2 = (V2 / "scheme_orcahand_v2.yaml").read_text()
        head, _, _ = v2.partition("gc_limits_lower")
        head = head.replace("orcahand_v2", "orcahand_baby").replace("forearm: tower", "forearm: wrist_adapter") \
                   .replace("wrist_name: tower", "wrist_name: wrist_adapter")
        lows = "".join(f"  {self.joints[j]['range_deg'][0]},  # {j}\n" for j in JOINT_ORDER)
        highs = "".join(f"  {self.joints[j]['range_deg'][1]},  # {j}\n" for j in JOINT_ORDER)
        return head + f"gc_limits_lower : [\n{lows}]\n\ngc_limits_upper : [\n{highs}]\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export_dir", type=Path, help="The Fusion export (hand_model.json, meshes/).")
    args = p.parse_args()
    model = Model(args.export_dir.expanduser())
    for name, before, after, pieces in model.write_meshes(HERE / "meshes/right"):
        print(f"mesh {name:<28} {before:>7} -> {after:>7} triangles, {pieces} collision hulls")
    (HERE / "orcahand_baby.urdf.xacro").write_text(model.urdf(sim=False))
    (HERE / "sim").mkdir(exist_ok=True)
    (HERE / "sim/orcahand_baby_sim.urdf").write_text(model.urdf(sim=True))
    (HERE / "scheme_orcahand_baby.yaml").write_text(model.scheme())
    print("wrote orcahand_baby.urdf.xacro, sim/orcahand_baby_sim.urdf, scheme_orcahand_baby.yaml")


if __name__ == "__main__":
    main()
