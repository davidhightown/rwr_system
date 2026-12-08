"""The simulated hand of the rock-paper-scissors window: the hand's URDF (the viz package's model, as RViz and the
evaluation's digital twin use it) in the given joint angles, drawn offscreen by pybullet (on the GPU through EGL where
it can) in a process of its own, like cube_eval/twin_render.py.

The hand lies horizontally (MOUNTS): world +z is up, the fingers point along world +x, towards the player; the
picture is taken from the player's side, looking at the fingers' front (camera()).

Renderer draws one picture; run() is the process: it takes (time, joint angles in rad in joint_ids order, (width,
height)) from state_q and puts (time, BGR image of that size) on image_q. The picture is drawn at SUPERSAMPLE times
its size and scaled down, so the edges are smooth at any window size.
"""

import queue
import signal
import tempfile
import time
import traceback

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

RATE_HZ = 30.0
FOV_DEG = 39.0
SUPERSAMPLE = 2
MAX_SIDE = 1400           # the largest side drawn (before the supersampling)
BACKGROUND = (57, 44, 37)  # BGR: the dashboard's INNER (cube_eval/dashboard.py), the card the picture sits in
HAND_RGBA = [0.80, 0.82, 0.86, 1.0]
LIGHT = dict(lightDirection=[0.8, -0.5, 1.6], lightAmbientCoeff=0.42, lightDiffuseCoeff=0.62,
             lightSpecularCoeff=0.12)


def _frame(fingers, palm):
    """The rotation (model hand_root -> world) that points the fingers (model +z) and the palm's normal (model +y,
    the side the fingers close to) along the given world directions."""
    z, y = np.asarray(fingers, float), np.asarray(palm, float)
    return np.column_stack([np.cross(y, z), y, z])


# hand_root's orientation in the world for --palm (the forearm horizontal in every case)
MOUNTS = {
    "down": _frame((1, 0, 0), (0, 0, -1)),   # palm to the table
    "up": _frame((1, 0, 0), (0, 0, 1)),      # palm to the ceiling
    "side": _frame((1, 0, 0), (0, 1, 0)),    # palm to the side, thumb up (a handshake)
}


def camera(mount):
    """(eye, target) for a hand mounted as MOUNTS[mount]: from the player's side (+x), above and a little to the
    side, so each straight finger is seen on its own and the curled ones disappear under the hand (palm down or up);
    palm to the side (the default, thumb up): from in front of the palm, where the straight fingers stand out of the
    fist."""
    return {"down": ((0.39, -0.20, 0.28), (0.07, 0.0, -0.03)),
            "up": ((0.39, -0.20, 0.28), (0.07, 0.0, 0.0)),
            "side": ((0.48, 0.37, 0.15), (0.08, 0.0, 0.0))}[mount]


class Renderer:
    """The hand model in pybullet (DIRECT, EGL if available)."""

    def __init__(self, joint_ids, hand="v2", mount="down"):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl_inference"))
        from ament_index_python.packages import get_package_share_directory
        from cube_eval.twin_render import hand_urdf_for_pybullet, quiet

        share = Path(get_package_share_directory("viz"))
        with tempfile.TemporaryDirectory() as folder, quiet():
            import pybullet as p
            self.p = p
            self.client = p.connect(p.DIRECT)
            self.renderer, self.gpu = p.ER_TINY_RENDERER, False
            try:  # the GPU through EGL (~10 ms a frame); without it pybullet's CPU renderer (~250 ms)
                import pkgutil
                egl = pkgutil.get_loader("eglRenderer")
                if egl is not None and p.loadPlugin(egl.get_filename(), "_eglRendererPlugin") >= 0:
                    self.renderer, self.gpu = p.ER_BULLET_HARDWARE_OPENGL, True
            except Exception:
                pass
            self.body = p.loadURDF(str(hand_urdf_for_pybullet(share, folder, hand)), useFixedBase=True)
        x, y, z, w = Rotation.from_matrix(MOUNTS[mount]).as_quat()
        p.resetBasePositionAndOrientation(self.body, [0, 0, 0], [x, y, z, w])
        index = {p.getJointInfo(self.body, i)[1].decode(): i for i in range(p.getNumJoints(self.body))}
        self.joints = [(index[name], k) for k, name in enumerate(joint_ids) if name in index]
        for link in range(-1, p.getNumJoints(self.body)):
            p.changeVisualShape(self.body, link, rgbaColor=HAND_RGBA)
        eye, target = camera(mount)
        self.view = p.computeViewMatrix(eye, target, [0, 0, 1])

    def render(self, q_rad, size):
        """BGR picture (height, width) of the hand in the joint angles q_rad (joint_ids order)."""
        p = self.p
        for j, k in self.joints:
            p.resetJointState(self.body, j, float(q_rad[k]))
        width, height = max(16, int(size[0])), max(16, int(size[1]))
        ss = SUPERSAMPLE if self.gpu else 1  # the CPU renderer is too slow for it
        k = min(1.0, MAX_SIDE / max(width, height)) * ss
        w, h = max(16, int(width * k)), max(16, int(height * k))
        aspect = w / h
        fov = FOV_DEG if aspect >= 1.0 else float(np.degrees(2 * np.arctan(np.tan(np.radians(FOV_DEG) / 2) / aspect)))
        projection = p.computeProjectionMatrixFOV(fov, aspect, 0.01, 2.0)
        _, _, rgba, _, mask = p.getCameraImage(w, h, self.view, projection, renderer=self.renderer, shadow=0,
                                               **LIGHT)
        image = cv2.cvtColor(np.reshape(rgba, (h, w, 4))[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
        image[np.reshape(mask, (h, w)) < 0] = BACKGROUND
        if (w, h) != (width, height):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return image


def run(state_q, image_q, stop, joint_ids, hand="v2", mount="down"):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process stops this one
    try:
        _run(state_q, image_q, stop, list(joint_ids), str(hand), str(mount))
    except Exception:
        print("The simulated hand stopped:")
        traceback.print_exc()


def _run(state_q, image_q, stop, joint_ids, hand_name, mount):
    renderer = Renderer(joint_ids, hand_name, mount)
    state, shown = None, None
    while not stop.is_set():
        t0 = time.time()
        try:
            while True:
                state = state_q.get_nowait()
        except queue.Empty:
            pass
        if state is not None and state is not shown:
            shown = state
            _, q, size = state
            image = renderer.render(q, size)
            try:
                image_q.get_nowait()
            except queue.Empty:
                pass
            try:
                image_q.put_nowait((time.time(), image))
            except queue.Full:
                pass
        time.sleep(max(0.0, 1.0 / RATE_HZ - (time.time() - t0)))
