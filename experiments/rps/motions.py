"""The hand's poses and moves in rock-paper-scissors, and their check against the 7 mm rule (clearance.py).

Poses are joint angles in degrees by the hand driver's joint names, written as changes to the hand's neutral_position
(its config.yaml). A move is a list of keyframes (pose, seconds to get there); the hand goes from one to the next in
joint space with a smooth (cosine) timing, so the path is the straight line the check samples.

Before the hand moves, MotionLibrary checks every pose and every way between two of them (and every keyframe of the
moves), with the margin of clearance.DEFAULT_MARGIN_M:
- a pose that comes closer than allowed is relaxed towards OPEN (the open hand, thumb out to the side; far from
  every limit) until it passes, and the terminal says so (the v2 hand's poses below pass as they are),
- a way between two poses that comes closer is taken through OPEN instead,
- if that does not pass either, the game does not start.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

import clearance as clearance_module
from clearance import DEFAULT_MARGIN_M, MIN_CLEARANCE_M, Clearance, check_motion

CACHE_DIR = Path.home() / ".cache/rwr_rps"  # the result of the check of every way (it takes ~40 s), by its inputs

FINGERS = ("index", "middle", "ring", "pinky")
THUMB_OUT = dict(thumb_cmc=-30, thumb_abd=0, thumb_mcp=0, thumb_dip=0)    # in the palm's plane, away from the fingers
CURL = dict(mcp=80, pip=85)        # a curled finger: ~0.8 of the range; the fingertip stays > 10 mm from the palm
PINKY_CURL = dict(mcp=75, pip=80)  # the pinky reaches the palm sooner (0.83 of the range is the limit of 8.5 mm)
SPREAD = dict(index_abd=15, middle_abd=0, ring_abd=-10, pinky_abd=0)
SCISSORS_ABD = dict(index_abd=5, middle_abd=-20)
THUMB_FIST = dict(thumb_cmc=-25, thumb_abd=20, thumb_mcp=30, thumb_dip=30)  # over the top of the fist, >= 14 mm clear
THUMB_UP = dict(thumb_cmc=-40, thumb_abd=40, thumb_mcp=0, thumb_dip=0)  # straight up over the fist (palm to the side)
THUMB_DROOP = dict(thumb_cmc=-15, thumb_abd=10, thumb_mcp=40, thumb_dip=40)  # fallen onto the index finger
SLUMP = dict(index=(22, 30), middle=(28, 38), ring=(36, 46), pinky=(44, 54))  # limp fingers (mcp, pip), uneven


def _hand(up, thumb, extra=None):
    """Fingers in up straight, the others curled, the thumb as given."""
    pose = dict(thumb)
    for f in FINGERS:
        if f in up:
            pose.update({f"{f}_mcp": 0, f"{f}_pip": 0})
        else:
            curl = PINKY_CURL if f == "pinky" else CURL
            pose.update({f"{f}_mcp": curl["mcp"], f"{f}_pip": curl["pip"]})
    pose.update(extra or {})
    return pose


# changes to neutral_position (degrees)
POSES = {
    "neutral": {},
    "open": _hand(FINGERS, THUMB_OUT),
    "rock": _hand((), THUMB_FIST),
    "paper": _hand(FINGERS, THUMB_OUT, SPREAD),
    "scissors": _hand(("index", "middle"), THUMB_FIST, SCISSORS_ABD),
    # counting the German way: the thumb first
    "count3": _hand(("index", "middle"), THUMB_UP),
    "count2": _hand(("index",), THUMB_UP),
    "count1": _hand((), THUMB_UP),
    "thumbs_up": _hand((), THUMB_UP),
    # the start of the loser's slump: a loose, slightly open hand, the thumb out of the falling fingers' way
    "sad_open": dict(THUMB_OUT, **{f"{f}_mcp": 10 for f in FINGERS}, **{f"{f}_pip": 15 for f in FINGERS}),
    # the end of it: the fingers fallen loose (more towards the pinky), the thumb fallen onto the index finger, the
    # wrist turned away (down where the mount lets it, see sad_wrist_deg)
    "sad": dict(THUMB_DROOP, **{f"{f}_{j}": SLUMP[f][k] for f in FINGERS for k, j in enumerate(("mcp", "pip"))}),
}
SAD_WRIST_DEG = 20.0          # how far the wrist turns away when the hand lost (from straight)
SIGH_MCP_DEG, SIGH_WRIST_DEG = 14.0, 10.0  # the sigh at the end of the slump: the fingers and the wrist lift this much
WAVE_MCP, WAVE_PIP = 55, 40   # a finger's bend in the winner's ripple
PUMP_WRIST_DEG = (-22.0, 6.0)  # the winner's fist pump with the thumb up: the wrist between these (from straight)
CHOICES = ("rock", "paper", "scissors")


class MotionLibrary:
    """The poses of one hand (absolute degrees, every joint) and the checked moves between them."""

    def __init__(self, hand, config, mount_R, margin=DEFAULT_MARGIN_M, log=print):
        self.log = log
        self.joint_ids = list(config["joint_ids"])
        self.neutral = {j: float(config["neutral_position"][j]) for j in self.joint_ids}
        roms = config["joint_roms"]
        self.lo = {j: float(roms[j][0]) for j in self.joint_ids}
        self.hi = {j: float(roms[j][1]) for j in self.joint_ids}
        self.required = MIN_CLEARANCE_M + margin
        self.clearance = Clearance(hand)
        self.mount_R = np.asarray(mount_R, dtype=float)

        self.poses = {name: self._absolute(delta) for name, delta in POSES.items()}
        self.poses["sad"]["wrist"] = self._clip("wrist", self.sad_wrist_deg())
        for name in list(self.poses):
            self.poses[name] = self._fit(name, self.poses[name])
        self.moves = {"sad": ("sad_open", self._sad_frames()), "win": ("paper", self._win_frames())}
        self.via_open = set()  # (a, b) of the ways that go through OPEN
        key = self._cache_key()
        cache = CACHE_DIR / f"{hand}_{key}.json"
        if cache.exists():
            self.via_open = {tuple(pair) for pair in json.loads(cache.read_text())["via_open"]}
            self.log(f"  every way checked before (same poses, model and rule): {cache}", "dim")
        else:
            self.log("  checking every pose and every way between two of them (once, ~1 min) ...", "dim")
            self._check_all()
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"via_open": sorted(self.via_open)}))

    # -- poses
    def _clip(self, joint, deg):
        return float(np.clip(deg, self.lo[joint], self.hi[joint]))

    def _absolute(self, delta):
        pose = dict(self.neutral)
        pose.update(delta)
        return {j: self._clip(j, pose[j]) for j in self.joint_ids}

    def vector(self, pose):
        """Degrees in joint_ids order."""
        return np.array([pose[j] for j in self.joint_ids], dtype=float)

    def sad_wrist_deg(self):
        """The wrist angle that lowers the fingertips (world -z, with the hand mounted as mount_R) by SAD_WRIST_DEG
        from a straight wrist; where neither way lowers them (palm to the side), towards the palm."""
        heights = {}
        for sign in (-1.0, 1.0):
            pose = dict(self.poses["sad"], wrist=sign * SAD_WRIST_DEG)
            frames = self.clearance._frames(pose)
            R, p = frames["middle_fingertip_assembly"]
            heights[sign] = float((self.mount_R @ (R @ self.clearance.centre["middle_fingertip_assembly"] + p))[2])
        if abs(heights[1.0] - heights[-1.0]) < 0.005:  # palm to the side: the wrist bends sideways either way;
            return SAD_WRIST_DEG                          # towards the palm, the hand slumps
        return min(heights, key=heights.get) * SAD_WRIST_DEG

    def _ok(self, pose):
        d, pair = self.clearance.closest(pose, upto=self.required + 0.003)
        return d >= self.required, d, pair

    def _fit(self, name, pose):
        ok, d, pair = self._ok(pose)
        if ok:
            return pose
        open_ = self._absolute(POSES["open"])
        lo, hi = 0.0, 1.0  # the share of the way from OPEN to the pose
        for _ in range(12):
            mid = (lo + hi) / 2
            if self._ok(self._blend(open_, pose, mid))[0]:
                lo = mid
            else:
                hi = mid
        self.log(f"  pose {name}: {pair[0]}-{pair[1]} {d * 1000:.1f} mm < {self.required * 1000:.1f} mm; "
                 f"relaxed to {lo:.0%} of the way from the open hand", "warn")
        return self._blend(open_, pose, lo)

    @staticmethod
    def _blend(a, b, t):
        return {j: a[j] + (b[j] - a[j]) * t for j in a}

    def _sad_frames(self):
        """The loser's slump from sad_open: the fingers fall one after the other (index to pinky), then the thumb
        falls and the wrist turns away, then one slow sigh (all lift a little and sink again). Ends in SAD."""
        pose, end, frames = dict(self.poses["sad_open"]), self.poses["sad"], []
        for f in FINGERS:
            pose = {**pose, f"{f}_mcp": end[f"{f}_mcp"], f"{f}_pip": end[f"{f}_pip"]}
            frames.append((self._fit(f"slump {f}", pose), 0.32))
        frames.append((end, 1.0))
        sigh = {**end, "wrist": end["wrist"] - np.sign(end["wrist"]) * SIGH_WRIST_DEG,
                **{f"{f}_mcp": end[f"{f}_mcp"] - SIGH_MCP_DEG for f in FINGERS}}
        frames += [(self._fit("sigh", sigh), 0.8), (end, 1.2)]
        return frames

    def _win_frames(self):
        """The winner's cheer from paper: a quick ripple through the fingers (pinky to index), then a fist with the
        thumb up, pumped twice with the wrist. Ends in THUMBS_UP."""
        base, up = self.poses["paper"], self.poses["thumbs_up"]
        frames = [(self._fit(f"ripple {f}", {**base, f"{f}_mcp": WAVE_MCP, f"{f}_pip": WAVE_PIP}), 0.11)
                  for f in ("pinky", "ring", "middle", "index")]
        frames += [(base, 0.15), (up, 0.35)]
        for _ in range(2):
            for w in PUMP_WRIST_DEG:
                frames.append(({**up, "wrist": self._clip("wrist", w)}, 0.16))
        frames.append((up, 0.16))
        return frames

    def _cache_key(self):
        """A hash of all that the check depends on: the poses as fitted, the moves, the required distance, the
        model (its URDF and the sampled points) and the check's code."""
        h = hashlib.sha256()
        h.update(json.dumps([self.poses, {k: [a, [[f, s] for f, s in m]] for k, (a, m) in self.moves.items()},
                             self.required, self.joint_ids],
                            sort_keys=True).encode())
        for name in sorted(self.clearance.points):
            h.update(name.encode())
            h.update(np.round(self.clearance.points[name], 6).tobytes())
        h.update(Path(clearance_module.__file__).read_bytes())
        h.update(Path(__file__).read_bytes())
        return h.hexdigest()[:16]

    # -- the check of every way the game can take
    def _check_all(self):
        names = [n for n in self.poses if n != "open"]
        bad = []
        for a in names + ["open"]:
            for b in names + ["open"]:
                if a == b:
                    continue
                d, pair, _ = check_motion(self.clearance, [self.poses[b]], self.poses[a], self.required)
                if d >= self.required:
                    continue
                d2, pair2, _ = check_motion(self.clearance, [self.poses["open"], self.poses[b]], self.poses[a],
                                            self.required)
                if d2 >= self.required:
                    self.via_open.add((a, b))
                else:
                    bad.append(f"{a} -> {b}: {pair2[0]}-{pair2[1]} {d2 * 1000:.1f} mm")
        for name, (start, frames) in self.moves.items():
            d, pair, _ = check_motion(self.clearance, [pose for pose, _ in frames], self.poses[start], self.required)
            if d < self.required:
                bad.append(f"{name}: {pair[0]}-{pair[1]} {d * 1000:.1f} mm")
        if bad:
            raise RuntimeError(f"moves closer than {self.required * 1000:.1f} mm:\n  " + "\n  ".join(bad))
        if self.via_open:
            self.log(f"  {len(self.via_open)} ways go through the open hand to keep the clearance", "dim")

    def worst(self):
        """The closest approach of all poses: (mm, pose name, pair)."""
        rows = [(self.clearance.closest(p)[0] * 1000, n, self.clearance.closest(p)[1]) for n, p in self.poses.items()]
        return min(rows)

    def safe_from(self, q_deg):
        """The keyframes from an arbitrary pose (the measured one at the start) to neutral, or None if that way comes
        too close (then the operator has to open the hand first)."""
        start = dict(zip(self.joint_ids, (float(v) for v in q_deg)))
        for frames in ([self.poses["neutral"]], [self.poses["open"], self.poses["neutral"]]):
            if check_motion(self.clearance, frames, start, self.required)[0] >= self.required:
                return frames
        return None

    # -- moves: lists of (pose (degrees, joint_ids order), seconds)
    def go(self, a, b, seconds):
        """From pose a to pose b (names), through OPEN where the direct way comes too close."""
        if (a, b) in self.via_open:
            return [(self.vector(self.poses["open"]), seconds / 2), (self.vector(self.poses[b]), seconds / 2)]
        return [(self.vector(self.poses[b]), seconds)]

    def move(self, name, start_from):
        """A move of MOVES ('sad', 'win') from pose start_from (a name): the way to the move's start, then its
        keyframes; and the pose it ends in."""
        start, frames = self.moves[name]
        end = {"sad": "sad", "win": "thumbs_up"}[name]
        return self.go(start_from, start, 0.6) + [(self.vector(p), sec) for p, sec in frames], end
