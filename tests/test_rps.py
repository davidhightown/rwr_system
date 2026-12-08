"""Tests of the rock-paper-scissors game (experiments/rps): the gesture rules on made-up hand keypoints, the rounds
with a made-up clock, and (with the viz package installed) the 7 mm rule on the hand's meshes."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/rps"), str(ROOT / "experiments/rl_inference"),
                str(ROOT / "src/hand_control/orca")]

import game as game_module  # noqa: E402
from game import (BACK_S, BEAT_S, LEAD_S, REACT_S, RESULT_S, SHOOT_FROM_S, SHOOT_TO_S,  # noqa: E402
                  TRIGGER_S, Game, winner)
from gestures import classify, throw  # noqa: E402

MCP_X = {"index": -0.03, "middle": -0.01, "ring": 0.01, "pinky": 0.03}


def hand(straight=(), thumb_out=False):
    """21 keypoints (m) of a right hand, palm in the x-y plane, fingers along +y; fingers in straight are straight,
    the others curled into the palm (towards -z, then back)."""
    p = np.zeros((21, 3))
    p[1], p[2] = (-0.025, 0.02, 0.0), (-0.045, 0.04, 0.0)
    if thumb_out:
        p[3], p[4] = (-0.07, 0.06, 0.0), (-0.095, 0.08, 0.0)
    else:  # across the palm, the tip at the index knuckle
        p[3], p[4] = (-0.04, 0.065, -0.015), (-0.028, 0.085, -0.02)
    for k, finger in enumerate(("index", "middle", "ring", "pinky")):
        base = 5 + 4 * k
        mcp = np.array([MCP_X[finger], 0.09, 0.0])
        p[base] = mcp
        if finger in straight:
            p[base + 1], p[base + 2], p[base + 3] = mcp + (0, 0.04, 0), mcp + (0, 0.065, 0), mcp + (0, 0.085, 0)
        else:
            p[base + 1] = mcp + (0, 0.03, -0.02)
            p[base + 2] = p[base + 1] + (0, 0.0, -0.025)
            p[base + 3] = p[base + 2] + (0, -0.02, 0.0)
    return p


@pytest.mark.parametrize("straight,thumb,expected", [
    ((), False, "rock"),
    ((), True, "thumbs_up"),
    (("index", "middle", "ring", "pinky"), True, "paper"),
    (("index", "middle", "ring", "pinky"), False, "paper"),
    (("index", "middle"), False, "scissors"),
    (("index", "middle"), True, "scissors"),
    (("index", "middle", "ring"), False, None),
    (("index",), False, None),
])
def test_classify(straight, thumb, expected):
    assert classify(hand(straight, thumb)) == expected


def test_fist_with_the_thumb_a_bit_up_is_thumbs_up():
    p = hand(())
    p[3], p[4] = (-0.045, 0.06, 0.01), (-0.045, 0.07, 0.025)  # raised ~3 cm off the fist, bent
    assert classify(p) == "thumbs_up"
    p = hand(())
    p[3], p[4] = (-0.04, 0.07, -0.005), (-0.035, 0.09, -0.008)  # along the side of the index finger
    assert classify(p) == "rock"


def test_classify_any_rotation():
    rng = np.random.default_rng(1)
    from scipy.spatial.transform import Rotation
    for _ in range(20):
        R = Rotation.random(random_state=rng).as_matrix()
        assert classify(hand(("index", "middle")) @ R.T) == "scissors"
        assert classify(hand(()) @ R.T) == "rock"


def test_classify_turned_and_noisy():
    """From the side (any turn) and with the joint noise a side view brings (2 mm), nearly every frame is right."""
    rng = np.random.default_rng(2)
    from scipy.spatial.transform import Rotation
    cases = [((), False, "rock"), ((), True, "thumbs_up"), (("index", "middle"), False, "scissors"),
             (("index", "middle", "ring", "pinky"), True, "paper")]
    for straight, thumb, expected in cases:
        right = 0
        for _ in range(100):
            R = Rotation.random(random_state=rng).as_matrix()
            right += classify((hand(straight, thumb) + rng.normal(0, 0.002, (21, 3))) @ R.T) == expected
        assert right >= 95, (expected, right)


def test_throw_and_winner():
    assert throw("thumbs_up") == "rock" and throw("rock") == "rock" and throw(None) is None
    assert winner("rock", "scissors") == "player"
    assert winner("rock", "paper") == "robot"
    assert winner("paper", "paper") == "draw"
    assert winner("scissors", "paper") == "player"


class Clock:
    def __init__(self, game):
        self.t, self.game = 100.0, game

    def run(self, seconds, gesture, hz=30.0):
        for _ in range(int(round(seconds * hz))):
            self.t += 1.0 / hz
            self.game.update(self.t, gesture)


def play_round(robot_choice, player_throw):
    moves = []
    rng = random.Random()
    rng.choice = lambda seq: robot_choice
    g = Game(moves.append, rng)
    c = Clock(g)
    c.run(0.2, None)
    c.run(TRIGGER_S + 0.1, "thumbs_up")
    assert g.state == "countdown" and moves == ["count3"]
    assert g.view(c.t)["big"] is None  # the hand is still on its way to three
    c.run(LEAD_S, None)
    assert g.view(c.t)["big"] == "3"
    c.run(BEAT_S - LEAD_S, None)
    # each move is asked for LEAD_S before its digit shows: the hand is not behind the counter
    assert moves[-1] == "count2" and g.view(c.t)["big"] == "3"
    c.run(LEAD_S, None)
    assert g.view(c.t)["big"] == "2"
    c.run(BEAT_S, None)
    assert moves[-1] == "count1" and g.view(c.t)["big"] == "1"
    c.run(BEAT_S - LEAD_S, None)
    assert moves[-1] == robot_choice and g.state == "countdown"  # the throw is under way before GO!
    c.run(LEAD_S + 0.05, None)
    assert g.state == "shoot"
    c.run(SHOOT_TO_S + 0.1, player_throw)  # the player throws with the hand
    return g, c, moves


def go(robot_choice="rock"):
    """A game at GO! (after the countdown), the player's hand unseen so far."""
    rng = random.Random()
    rng.choice = lambda seq: robot_choice
    g = Game(lambda name: None, rng)
    c = Clock(g)
    c.run(TRIGGER_S + 0.1, "thumbs_up")
    while g.state == "countdown":
        c.run(1 / 30, "scissors")  # before GO! nothing counts
    return g, c


def test_throw_is_the_settled_gesture_after_go():
    g, c = go()
    c.run(0.35, "rock")       # still the fist of the countdown, on the way
    c.run(0.1, None)          # moving: the detector sees nothing clear
    c.run(SHOOT_TO_S, "paper")
    assert g.player == "paper" and g.outcome == "player"
    assert SHOOT_FROM_S < g.player_at < 0.6


def test_both_throws_appear_together():
    g, c = go("paper")
    while g.state == "shoot":
        v = g.view(c.t)
        assert v["robot"] is None and v["player"] is None  # neither throw is written while the player throws
        c.run(1 / 30, "scissors")
    v = g.view(c.t)
    assert (v["player"], v["robot"]) == ("scissors", "paper")


def test_late_throw_still_counts():
    g, c = go()
    c.run(0.7, None)          # the player reacts late
    c.run(SHOOT_TO_S, "scissors")
    assert g.player == "scissors"


def test_a_flicker_does_not_change_the_throw():
    g, c = go()
    c.run(SHOOT_FROM_S, None)
    c.run(0.5, "paper")
    c.run(0.07, "scissors")   # two frames misread
    c.run(SHOOT_TO_S, "paper")
    assert g.player == "paper"


def test_round_robot_loses_is_sad():
    g, c, moves = play_round("scissors", "rock")
    assert g.state == "result" and g.outcome == "player" and g.score["player"] == 1
    assert g.view(c.t)["big"] == "YOU WIN!"
    c.run(RESULT_S + 0.1, None)
    assert moves[-1] == "sad"
    c.run(REACT_S["sad"] + 0.1, None)
    assert moves[-1] == "neutral"
    # the thumbs-up held through the end of the round: the next round starts TRIGGER_S after the hand is ready
    c.run(BACK_S / 2, "thumbs_up")
    assert g.state == "back"
    while g.state == "back":
        c.run(1 / 30, "thumbs_up")
    c.run(TRIGGER_S / 2, "thumbs_up")
    assert g.state == "idle" and 0 < g.view(c.t)["hold"] < 1
    c.run(TRIGGER_S, "thumbs_up")
    assert g.state == "countdown"


def test_hold_survives_a_missed_frame_but_not_a_pause():
    g = Game(lambda name: None, random.Random(0))
    c = Clock(g)
    c.run(TRIGGER_S / 2, "thumbs_up")
    c.run(0.1, None)  # the detector missed the hand for three frames
    c.run(TRIGGER_S / 2 + 0.05, "thumbs_up")
    assert g.state == "countdown"
    g = Game(lambda name: None, random.Random(0))
    c = Clock(g)
    c.run(TRIGGER_S * 0.8, "thumbs_up")
    c.run(0.5, "rock")  # put away: the hold starts over
    assert g.view(c.t)["hold"] == 0
    c.run(TRIGGER_S * 0.8, "thumbs_up")
    assert g.state == "idle"


def test_round_robot_wins_cheers():
    g, c, moves = play_round("paper", "rock")
    assert g.outcome == "robot" and g.view(c.t)["big"] == "I WIN!"
    c.run(RESULT_S + 0.1, None)
    assert moves[-1] == "win"


def test_round_thumbs_up_as_throw_is_rock():
    g, _, _ = play_round("paper", "thumbs_up")
    assert g.player == "rock" and g.outcome == "robot"


def test_round_without_a_throw():
    g, c, moves = play_round("rock", None)
    assert g.state == "back" and g.outcome is None and moves[-1] == "neutral"
    assert "did not see" in g.view(c.t)["banner"]
    assert sum(g.score.values()) == 0


def test_throws_are_random():
    choices = set()
    for seed in range(30):
        g = Game(lambda name: None, random.Random(seed))
        c = Clock(g)
        c.run(TRIGGER_S + 0.1, "thumbs_up")
        choices.add(g.robot)
    assert choices == set(game_module.CHOICES)


@pytest.mark.parametrize("mount", ["side", "down"])
def test_poses_keep_7mm(mount):
    """Every pose of the v2 hand passes the 7 mm rule as written (none needs relaxing) and every way is checked."""
    pytest.importorskip("pybullet")
    pytest.importorskip("open3d")
    ament = pytest.importorskip("ament_index_python.packages")
    try:
        ament.get_package_share_directory("viz")
    except Exception:
        pytest.skip("the viz package is not installed (source the workspace)")
    import hands
    import sim_view
    from clearance import DEFAULT_MARGIN_M, MIN_CLEARANCE_M
    from motions import MotionLibrary
    warnings = []
    lib = MotionLibrary("v2", hands.load_config("v2"), sim_view.MOUNTS[mount],
                        log=lambda m, s="": warnings.append(m) if s == "warn" else None)
    assert not warnings
    for name, pose in lib.poses.items():
        d, pair = lib.clearance.closest(pose)
        assert d >= MIN_CLEARANCE_M + DEFAULT_MARGIN_M, (name, pair, d)
    # palm down: the sad wrist flexes, so the fingers hang down; palm to the side: it slumps towards the palm
    assert lib.poses["sad"]["wrist"] > 0
