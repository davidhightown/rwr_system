#!/usr/bin/env python3
"""Rock-paper-scissors against the ORCA hand, with the laptop's camera.

    python experiments/rps/rps_game.py --sim               # no hand: only the simulated hand moves (try it first)
    python experiments/rps/rps_game.py                     # the hand (starts the hand controller)
    python experiments/rps/rps_game.py --palm down         # the hand lies palm down (default: palm to the side)
    python experiments/rps/rps_game.py --hand baby         # the baby hand

Show a thumbs-up to the camera: the hand counts three, two, one with its fingers the German way (thumb, index, middle),
with the big counter, then
throws rock, paper or scissors at random while you throw yours. The camera sees your throw (MediaPipe's Hand
Landmarker, gestures.py); when the hand loses it slumps (the fingers fall one by one, a sigh),
when it wins it ripples its fingers and pumps a thumbs-up. Then it goes back to
neutral and waits for the next thumbs-up.

The window: left what the camera sees (with the keypoints of your hand and the gesture), right the simulated hand
(its URDF, in the joint angles the hand measures, or with --sim in the commanded ones), the big counter and the score.
Keys: Q or ESC quit, R reset the score, F full screen.

The 7 mm rule (sticky pads inside the hand): every pose and every way between two of them is checked on the hand's
meshes before the hand moves (clearance.py, motions.py); the game does not start if one comes closer than 7 mm plus
--margin-mm. The first start takes ~1 min for that, later ones use the cached result.

Ctrl+C or Q: the hand goes to neutral and the torque goes off.
"""

import argparse
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")  # the window in the screen's own pixels: sharp text

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "experiments/rl_inference"), str(REPO / "src/hand_control/orca")]

import hands  # noqa: E402
import sim_view  # noqa: E402
from clearance import DEFAULT_MARGIN_M, MIN_CLEARANCE_M  # noqa: E402
from game import MOVE_S, Game  # noqa: E402
from gestures import Detector, model_path  # noqa: E402
from ui import Screen  # noqa: E402

HAND_NODE = REPO / "src/hand_control/hand_control_node.py"
COMMAND_HZ = 50.0
MAX_SPEED_DEG_S = 300.0   # the fastest joint of a move at most this fast (a shorter given time gets longer)
STALE_JOINTS_S = 1.0
WINDOW = "ORCA Hand - rock paper scissors"
WINDOW_SIZE = (1600, 900)  # at the start; the window is drawn at whatever size it gets
CAMERA_SIZE = (1280, 720)  # asked of the camera
DETECT_WIDTH = 640         # the hand detector gets the picture this wide (as fast, as good)
STYLES = dict(info="", ok="32", warn="33", error="31;1", head="36;1", dim="2")
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def log(message, style="info"):
    code = STYLES.get(style, "")
    text = f"\033[{code}m{message}\033[0m" if COLOR and code else message
    print(f"{datetime.now():%H:%M:%S}  {text}", flush=True)


# ---------------------------------------------------------------------------------------------------- the hand
class RosHand:
    """The hand controller's topics: joint angles in, joint targets (rad, joint_ids order) out, torque service."""

    def __init__(self):
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from std_msgs.msg import Float32MultiArray
        from std_srvs.srv import SetBool
        self._msg, self._SetBool = Float32MultiArray, SetBool
        self.lock = threading.Lock()
        self.q, self.q_time = None, 0.0
        self.node = Node("orca_rps")
        self.node.create_subscription(Float32MultiArray, "/right/hand/joint_position_from_motor", self._position, 20)
        self.pub = self.node.create_publisher(Float32MultiArray, "/right/hand/policy_output", 10)
        self.torque_client = self.node.create_client(SetBool, "/right/hand/set_torque_enabled")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True, name="ros").start()

    def _position(self, msg):
        with self.lock:
            self.q, self.q_time = np.array(msg.data, dtype=float), time.time()

    def measured(self):
        """The measured joint angles (rad), or None without a recent reading."""
        with self.lock:
            if self.q is None or time.time() - self.q_time > STALE_JOINTS_S:
                return None
            return self.q.copy()

    def publish(self, q_rad):
        self.pub.publish(self._msg(data=np.asarray(q_rad, dtype=np.float32).tolist()))

    def set_torque(self, enabled, timeout=5.0):
        if enabled:  # the measured pose as the goal first, so the hand does not jump to an old goal
            q = self.measured()
            if q is not None and np.all(np.isfinite(q)):
                for _ in range(3):
                    self.publish(q)
                    time.sleep(0.05)
        if not self.torque_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("no torque service: is the hand controller running?")
        future = self.torque_client.call_async(self._SetBool.Request(data=bool(enabled)))
        t0 = time.time()
        while not future.done():
            if time.time() - t0 > timeout:
                raise RuntimeError("the hand controller did not answer the torque request")
            time.sleep(0.02)
        if not future.result().success:
            raise RuntimeError(f"could not switch the torque: {future.result().message}")

    def close(self):
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()


class Player:
    """Plays moves (lists of (pose in degrees, seconds)) one after the other, never one into another: every way the
    hand takes is one the clearance check went along. Sends the joint targets at COMMAND_HZ (to the hand, unless
    --sim) and keeps them for the simulated hand."""

    def __init__(self, library, start_deg, send=None):
        self.library, self.send = library, send
        self.lock = threading.Lock()
        self.command = np.asarray(start_deg, dtype=float)  # degrees
        self.pose_name = None   # the named pose the last move ended in (None: an arbitrary start)
        self.current = None     # the move under way, or the last one (for the window)
        self.queue = []         # names of the poses and moves asked for, in order
        self._moving = False
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        """From now on the moves of request() play in a thread of their own, and the hand holds between them."""
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True, name="player")
        self.thread.start()

    def request(self, name):
        """The hand to pose name, or one of the moves 'sad' (the loser's slump) and 'win' (the winner's cheer)."""
        with self.lock:
            self.queue.append(name)

    def busy(self):
        with self.lock:
            return bool(self.queue) or self._moving

    def play(self, frames):
        """Play keyframes now, in this thread (only while the player's thread does not run: the start and the
        end)."""
        for target, seconds in frames:
            self._ramp(np.asarray(target, dtype=float), seconds)

    def _keyframes(self, name):
        lib = self.library
        if name in lib.moves:
            return lib.move(name, self.pose_name)
        seconds = {"neutral": 0.9}.get(name, MOVE_S)
        return lib.go(self.pose_name, name, seconds), name

    def _run(self):
        while not self.stop_event.is_set():
            with self.lock:
                name = self.queue.pop(0) if self.queue else None
                self._moving = name is not None
            if name is None:
                self._send(self.command)  # hold
                self.stop_event.wait(1.0 / COMMAND_HZ)
                continue
            self.current = name
            frames, end = self._keyframes(name)
            for target, seconds in frames:
                self._ramp(target, seconds)
            self.pose_name = end
            with self.lock:
                self._moving = False

    def _ramp(self, target, seconds):
        start = self.command.copy()
        seconds = max(seconds, float(np.max(np.abs(target - start))) / MAX_SPEED_DEG_S)
        n = max(1, int(round(seconds * COMMAND_HZ)))
        t_next = time.perf_counter()
        for i in range(1, n + 1):
            if self.stop_event.is_set():
                return
            s = 0.5 - 0.5 * np.cos(np.pi * i / n)  # smooth start and stop, on the straight line in joint space
            self.command = start + (target - start) * s
            self._send(self.command)
            t_next += 1.0 / COMMAND_HZ
            time.sleep(max(0.0, t_next - time.perf_counter()))

    def _send(self, q_deg):
        if self.send is not None:
            self.send(np.radians(q_deg))

    def stop(self):
        """The thread ends (the move under way stops where it is: wait for busy() first)."""
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None
        self.stop_event.clear()


# ---------------------------------------------------------------------------------------------------- main
def start_controller(a, log_dir):
    """The hand controller node as a child process (like demo.py)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    params = log_dir / "hand_params.yaml"
    params.write_text(yaml.safe_dump({"/**": {"ros__parameters": {
        "hand_controller/hand_name": "orca_v2", "hand_controller/hand_chirality": "right",
        "hand_controller/hand_cfg_name": hands.cfg_name(a.hand), "hand_controller/calibrate": False,
        "hand_controller/compliant_test_mode": False, "hand_controller/torque_off_on_exit": True}}}))
    cmd = [sys.executable, str(HAND_NODE), "--ros-args", "-r", "__ns:=/right", "--params-file", str(params)]
    out = open(log_dir / "hand_controller.log", "a")
    out.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd)}\n")
    out.flush()
    return subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    for sig, patience in ((signal.SIGINT, 8), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=patience)
            return
        except subprocess.TimeoutExpired:
            continue
        except ProcessLookupError:
            return


def _terminate(*_):
    raise KeyboardInterrupt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hands.add_hand_argument(parser)
    parser.add_argument("--sim", action="store_true", help="No hand: only the simulated hand moves.")
    parser.add_argument("--palm", choices=sorted(sim_view.MOUNTS), default="side",
                        help="How the horizontal hand lies: palm to the side with the thumb up (default, as a person "
                             "plays), palm down or palm up. Sets the simulated view and which way the sad wrist "
                             "bends (down where it can; palm to the side: towards the palm).")
    parser.add_argument("--camera-id", type=int, default=0, help="The laptop camera's OpenCV index (default 0).")
    parser.add_argument("--landmarker", default=None,
                        help="MediaPipe's hand_landmarker.task (default: downloaded once to ~/.cache/rwr_rps).")
    parser.add_argument("--margin-mm", type=float, default=DEFAULT_MARGIN_M * 1000,
                        help=f"Safety margin on top of the {MIN_CLEARANCE_M * 1000:.0f} mm (default "
                             f"{DEFAULT_MARGIN_M * 1000:g}; covers the sampling of the meshes and the motors' error).")
    parser.add_argument("--no-launch", action="store_true",
                        help="The hand controller runs already (do not start one).")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="The hand's random throws (for a repeatable demo).")
    parser.add_argument("--out", type=Path, default=REPO / "logs/rps", help="The hand controller's log.")
    return parser.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    import random

    from motions import MotionLibrary
    config = hands.load_config(a.hand)
    joint_ids = list(config["joint_ids"])
    log(f"rock-paper-scissors: {a.hand} hand, palm {a.palm}" + (", simulation only" if a.sim else ""), "head")
    log(f"the 7 mm rule: every pose and move kept >= {MIN_CLEARANCE_M * 1000:.0f} + {a.margin_mm:g} mm apart "
        "(fingertips and thumb to the palm, thumb to the fingers)")
    library = MotionLibrary(a.hand, config, sim_view.MOUNTS[a.palm], margin=a.margin_mm / 1000.0, log=log)
    mm, name, pair = library.worst()
    log(f"  ok; closest: {mm:.1f} mm in {name} ({pair[0]} - {pair[1]}); the sad wrist at "
        f"{library.poses['sad']['wrist']:+.0f} deg", "ok")

    detector = Detector(model_path(a.landmarker, log))
    cap = cv2.VideoCapture(a.camera_id)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 30 frames/s at 1280 x 720
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"no picture from camera {a.camera_id} (--camera-id)")
    log(f"  camera {a.camera_id}: {frame.shape[1]}x{frame.shape[0]}", "dim")

    ctx = multiprocessing.get_context("spawn")
    sim_q, image_q, sim_stop = ctx.Queue(maxsize=1), ctx.Queue(maxsize=1), ctx.Event()
    sim_process = ctx.Process(target=sim_view.run, args=(sim_q, image_q, sim_stop, joint_ids, a.hand, a.palm),
                              daemon=True)
    sim_process.start()

    ros = hand = controller = player = None
    neutral = library.vector(library.poses["neutral"])
    signal.signal(signal.SIGTERM, _terminate)
    try:
        if a.sim:
            player = Player(library, neutral)
        else:
            import rclpy
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl+C must reach our clean-up
            ros = rclpy
            hand = RosHand()
            if not a.no_launch:
                controller = start_controller(a, a.out / "node_logs")
                log(f"  hand controller started (log: {a.out / 'node_logs/hand_controller.log'})", "dim")
            t0 = time.time()
            while hand.measured() is None:
                if controller is not None and controller.poll() is not None:
                    raise RuntimeError("the hand controller stopped; see its log")
                if time.time() - t0 > 90:
                    raise RuntimeError("no joint angles from the hand controller after 90 s")
                time.sleep(0.1)
            q_deg = np.degrees(hand.measured())
            frames = library.safe_from(q_deg)
            if frames is None:
                raise RuntimeError("from the hand's present pose the way to neutral comes closer than allowed: "
                                   "open the hand (torque off) and start again")
            hand.set_torque(True)
            player = Player(library, q_deg, send=hand.publish)
            log("  to neutral ...", "dim")
            player.play([(library.vector(f), 2.0) for f in frames])
        player.pose_name = "neutral"
        player.start()

        game = Game(player.request, random.Random(a.seed))
        screen = Screen(sim=a.sim)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(WINDOW, *WINDOW_SIZE)
        if a.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        size = WINDOW_SIZE
        t0 = time.time()
        sim_q.put((time.time(), np.radians(player.command), screen.sim_size(size)))
        while True:  # the simulated hand's first picture (its process loads the model)
            try:
                sim_img = image_q.get(timeout=1.0)[1]
                break
            except queue.Empty:
                if not sim_process.is_alive() or time.time() - t0 > 60:
                    raise RuntimeError("the simulated hand's process did not start (see the error above)")
        log("ready: show a thumbs-up to the camera.  Q quit, R reset the score, F full screen", "ok")
        last_state, last_move = None, None
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("the camera stopped")
            now = time.monotonic()
            small = cv2.resize(frame, (DETECT_WIDTH, round(frame.shape[0] * DETECT_WIDTH / frame.shape[1])),
                               interpolation=cv2.INTER_AREA)
            gesture, points = detector.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            game.update(now, gesture)
            if game.state != last_state:
                last_state = game.state
                if game.state == "result":
                    log(f"  you {game.player} (held from {game.player_at:+.2f} s after GO!), hand {game.robot}: "
                        f"{dict(player='you win', robot='the hand wins', draw='draw')[game.outcome]}   "
                        f"({game.score['player']}:{game.score['robot']})")
            if player.current != last_move:
                last_move = player.current
                log(f"  hand: {last_move}", "dim")
            # the window's size in its own pixels: everything is drawn at it (nothing stretched)
            try:
                rect = cv2.getWindowImageRect(WINDOW)
                if rect[2] >= 320 and rect[3] >= 180:
                    size = (rect[2], rect[3])
            except cv2.error:
                pass
            # the simulated hand: the measured angles (the commanded ones with --sim or without a reading)
            q = hand.measured() if hand is not None else None
            measured = q is not None and len(q) == len(joint_ids)
            q = q if measured else np.radians(player.command)
            try:
                sim_q.put_nowait((time.time(), q, screen.sim_size(size)))
            except queue.Full:
                pass
            try:
                sim_img = image_q.get_nowait()[1]
            except queue.Empty:
                pass
            status = "simulation" if a.sim else ("measured pose" if measured else "no joint angles!")
            cv2.imshow(WINDOW, screen.render(size, frame, points, gesture, sim_img, game.view(now), game.score,
                                             player.current or "neutral", status))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                game.reset_score()
            if key == ord("f"):
                full = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
            if not sim_process.is_alive():
                raise RuntimeError("the simulated hand's process stopped (see the error above)")
    except KeyboardInterrupt:
        log("Ctrl+C", "warn")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not interrupt the clean-up
        if player is not None:
            t0 = time.time()
            while player.busy() and time.time() - t0 < 6:  # the move under way ends (a verified way)
                time.sleep(0.05)
            player.stop()
            if hand is not None:
                try:
                    if player.pose_name:
                        player.play(library.go(player.pose_name, "neutral", 1.5))
                    hand.set_torque(False)
                    log("  the hand is in neutral, the torque is off")
                except Exception as e:
                    log(f"  could not switch the torque off ({e}): SWITCH THE HAND'S POWER OFF if it holds a pose",
                        "error")
        stop_process(controller)
        if hand is not None:
            hand.close()
        if ros is not None:
            ros.try_shutdown()
        sim_stop.set()
        sim_process.join(timeout=3)
        if sim_process.is_alive():
            sim_process.terminate()
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
