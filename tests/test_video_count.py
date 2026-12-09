"""Offline tests of the turn and drop count from the video (cube_eval/video_count.py), without video and GPU."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rl_inference"))

from cube_eval.video_count import find_events, note_of, run_clock, summarise, unsure_drops  # noqa: E402

FPS = 30.0
T = np.arange(0, 60, 1 / FPS)


def span(*spans):
    return np.any([(T >= a) & (T < b) for a, b in spans], axis=0) if spans else np.zeros(len(T), bool)


def test_drop_taken_by_hand_and_lost_track():
    in_hand = ~span((10, 12), (30, 30.3), (40, 43))
    covered = span((11, 12.2), (39.8, 43.2))  # hand puts the cube back; hand takes the cube out
    held, drops, handled = find_events(T, in_hand, covered)
    assert np.allclose(drops, [10], atol=0.2)
    assert np.allclose(handled, [40], atol=0.2)
    assert held[(T > 29) & (T < 32)].all()  # 0.3 s without the track is no drop


def test_drop_at_the_end_counts():
    _, drops, _ = find_events(T, T < 58, span())
    assert np.allclose(drops, [58], atol=0.2)


def test_unsure_drops():
    held = ~span((10, 12), (12.5, 14), (30, 32), (50, 52))
    skin = 0.2 * span((30.1, 30.5))  # a hand next to the third drop
    assert unsure_drops(T, held, skin, [10.0, 12.5, 30.0, 50.0]) == [12.5, 30.0]


def test_turns_only_while_held():
    held = ~span((20, 30))
    step = np.full(len(T), 1.5 / FPS)  # 1.5 rad/s
    step[0] = np.nan
    c = summarise(T, held, step, step, [20.0], [])
    assert np.isclose(c["held_s"], 50, atol=0.1)
    assert np.isclose(c["turns"], 1.5 * 50 / 2 / np.pi, atol=0.05)
    assert np.isclose(c["turns_before_first_drop"], 1.5 * 20 / 2 / np.pi, atol=0.05)
    assert np.isclose(c["turns_per_min"], 1.5 * 60 / 2 / np.pi, atol=0.05)
    assert "1 drop," in note_of({**c, "warnings": []})


def test_run_clock_finds_the_pause(tmp_path):
    rows = [(0.2 + i, i) for i in range(10)] + [(17.2 + i, 10 + i) for i in range(10)]  # 7 s pause after 9 s
    (tmp_path / "temperatures.csv").write_text(
        "time_s,policy_time_s,state\n" + "".join(f"{a},{b},running\n" for a, b in rows))
    (tmp_path / "meta.json").write_text('{"active_s": 20.0}')
    start, end, pauses = run_clock(tmp_path)
    assert np.isclose(start, 0.2) and np.isclose(end, 27.2)
    assert np.allclose(pauses, [(9.2, 17.2)])


def test_run_clock_cuts_out_cooling(tmp_path):
    rows = [(0.2 + i, i, "running") for i in range(10)] + [(10.2 + i, 9.5, "cooling") for i in range(30)] \
        + [(40.2 + i, 10 + i, "running") for i in range(10)]
    (tmp_path / "temperatures.csv").write_text(
        "time_s,policy_time_s,state\n" + "".join(f"{a},{b},{c}\n" for a, b, c in rows))
    (tmp_path / "meta.json").write_text('{"active_s": 20.0}')
    start, end, pauses = run_clock(tmp_path)
    assert np.isclose(start, 0.2) and np.isclose(end, 20.2, atol=1.0) and not pauses
