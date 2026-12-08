"""The rock-paper-scissors window, in the look of the demo's dashboard (cube_eval/dashboard.py: its colours, cards,
fonts and countdown ring).

    +--------------------------------------------------------------------------+
    | Rock Paper Scissors           YOU  2 : 3  HAND             state  keys   |   header: the score
    +-----------------------+   +-----------+   +--------------------------+
    | YOU                   |   |  ROUND 6  |   | ORCA HAND                |
    |  the camera, mirrored |   |   (3)     |   |  the simulated hand      |   the round in the middle: VS, the
    |  your keypoints       |   |  . . .    |   |                          |   countdown ring, GO!, who won,
    |  [your gesture]       |   | you  ROCK |   |  [what the hand does]    |   and both throws
    |                       |   | hand PAPER|   |                          |
    +-----------------------+   +-----------+   +--------------------------+
    | > what to do now                                   history  o o o o   |   instruction and the past rounds
    +--------------------------------------------------------------------------+

Drawn with OpenCV at the window's own size in pixels (the layout is made for 1600 x 900 and scaled), so nothing is
stretched and the text stays sharp on any screen. No camera, hand or ROS: Screen.render() takes images and plain
values and returns a BGR image.
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl_inference"))
from cube_eval.dashboard import (  # noqa: E402
    AA, BG, CARD, EDGE, GREEN, HEADER, INNER, MUTED, NUM, ORANGE, RED, SANS, SUB, TEAL, TXT, YELLOW, tsize)

from gestures import HAND_CONNECTIONS  # noqa: E402

REF = (1600, 900)
CAM_CARD, MID_CARD, SIM_CARD = (16, 100, 664, 748), (680, 100, 920, 748), (936, 100, 1584, 748)
BAR = (16, 764, 1584, 884)
ACCENT = TEAL
GESTURE_COLORS = dict(rock=ORANGE, paper=TEAL, scissors=YELLOW, thumbs_up=GREEN)
STATE_LABELS = dict(idle=("WAITING", SUB), countdown=("COUNTDOWN", YELLOW), shoot=("THROW!", GREEN),
                    result=("RESULT", TXT), react=("RESULT", TXT), back=("NEXT ROUND", SUB))
OUTCOME_COLORS = dict(player=GREEN, robot=RED, draw=YELLOW)
HAND_LABELS = dict(count3="3", count2="2", count1="1", rock="ROCK", paper="PAPER", scissors="SCISSORS",
                   sad="SO SAD ...", win="YES!", neutral="READY", open="OPEN", throw="...")
HISTORY_SHOWN = 12


def picture_rect(card):
    """The picture's place in a card (reference pixels): under the card's title."""
    x0, y0, x1, y1 = card
    return x0 + 12, y0 + 46, x1 - 12, y1 - 12


class Screen:
    def __init__(self, sim=False):
        self.sim = sim
        self.size = None
        self.static = None
        self.masks = {}

    # -- scaling: reference pixels (1600 x 900) to the window's
    def _setup(self, size):
        W, H = size
        self.size = size
        self.k = min(W / REF[0], H / REF[1])
        self.ox, self.oy = (W - REF[0] * self.k) / 2, (H - REF[1] * self.k) / 2
        self.static = self._build_static()

    def px(self, x, y):
        return int(round(self.ox + x * self.k)), int(round(self.oy + y * self.k))

    def rect(self, r):
        (x0, y0), (x1, y1) = self.px(r[0], r[1]), self.px(r[2], r[3])
        return x0, y0, x1, y1

    def n(self, v):
        """A length in window pixels (at least 1)."""
        return max(1, int(round(v * self.k)))

    def text(self, img, s, x, y, scale, color, thick=1, font=SANS, anchor="l", max_w=None):
        """Text with its baseline at y (reference pixels); anchor l/c/r; shrunk to max_w. Returns the width
        (reference pixels)."""
        s = str(s)
        scale, thick = scale * self.k, max(1, int(round(thick * self.k)))
        w, _ = tsize(s, scale, thick, font)
        if max_w and w > max_w * self.k:
            scale *= max_w * self.k / w
            w, _ = tsize(s, scale, thick, font)
        X, Y = self.px(x, y)
        X = int(X - w / 2) if anchor == "c" else int(X - w) if anchor == "r" else X
        cv2.putText(img, s, (X, Y), font, scale, color, thick, AA)
        return w / self.k

    def text_size(self, s, scale, thick=1, font=SANS):
        w, h = tsize(str(s), scale * self.k, max(1, int(round(thick * self.k))), font)
        return w / self.k, h / self.k

    def rrect(self, img, r, color, radius=12, thick=-1):
        x0, y0, x1, y1 = self.rect(r)
        rad = int(max(0, min(radius * self.k, (x1 - x0) // 2, (y1 - y0) // 2)))
        t = thick if thick < 0 else self.n(thick)
        if thick < 0:
            cv2.rectangle(img, (x0 + rad, y0), (x1 - rad, y1), color, -1)
            cv2.rectangle(img, (x0, y0 + rad), (x1, y1 - rad), color, -1)
            for cx, cy in ((x0 + rad, y0 + rad), (x1 - rad, y0 + rad), (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)):
                cv2.circle(img, (cx, cy), rad, color, -1, AA)
            return
        for p, q in (((x0 + rad, y0), (x1 - rad, y0)), ((x0 + rad, y1), (x1 - rad, y1)),
                     ((x0, y0 + rad), (x0, y1 - rad)), ((x1, y0 + rad), (x1, y1 - rad))):
            cv2.line(img, p, q, color, t, AA)
        for (cx, cy), a in (((x0 + rad, y0 + rad), 180), ((x1 - rad, y0 + rad), 270), ((x1 - rad, y1 - rad), 0),
                            ((x0 + rad, y1 - rad), 90)):
            cv2.ellipse(img, (cx, cy), (rad, rad), a, 0, 90, color, t, AA)

    def pill(self, img, s, x, y, color, scale=0.5, fill=True, anchor="l"):
        """A rounded label with its left (or right, or centre) at x and its top at y; returns its width."""
        w = self.text_size(s, scale, 1)[0] + 28 * scale / 0.5
        x0 = x - w if anchor == "r" else x - w / 2 if anchor == "c" else x
        h = 30 * scale / 0.5
        self.rrect(img, (x0, y, x0 + w, y + h), color, h / 2, -1 if fill else 1)
        self.text(img, s, x0 + w / 2, y + h / 2 + 6 * scale / 0.5, scale, BG if fill else color, 1, anchor="c")
        return w

    def circle(self, img, x, y, r, color, thick=-1):
        cv2.circle(img, self.px(x, y), self.n(r), color, thick if thick < 0 else self.n(thick), AA)

    def paste(self, img, picture, r, radius=10):
        """picture into r (reference pixels), cut to fill it, with rounded corners."""
        x0, y0, x1, y1 = self.rect(r)
        w, h = x1 - x0, y1 - y0
        if picture.shape[1] != w or picture.shape[0] != h:
            picture = cover(picture, w, h)
        key = (w, h)
        if key not in self.masks:
            mask = np.zeros((h, w), np.uint8)
            rad = self.n(radius)
            cv2.rectangle(mask, (rad, 0), (w - 1 - rad, h - 1), 255, -1)
            cv2.rectangle(mask, (0, rad), (w - 1, h - 1 - rad), 255, -1)
            for cx, cy in ((rad, rad), (w - 1 - rad, rad), (rad, h - 1 - rad), (w - 1 - rad, h - 1 - rad)):
                cv2.circle(mask, (cx, cy), rad, 255, -1, AA)
            self.masks[key] = (mask.astype(np.float32) / 255.0)[:, :, None]
        a = self.masks[key]
        roi = img[y0:y1, x0:x1]
        roi[:] = (picture * a + roi * (1 - a)).astype(np.uint8)

    # -- the parts that do not change
    def _build_static(self):
        W, H = self.size
        img = np.full((H, W, 3), BG, np.uint8)
        _, hy = self.px(0, 84)
        cv2.rectangle(img, (0, 0), (W, hy), HEADER, -1)
        cv2.line(img, (0, hy), (W, hy), EDGE, self.n(1))
        cv2.rectangle(img, (0, 0), (self.n(6), hy), ACCENT, -1)
        # the game's name as a logo: each word in its gesture's colour, dots between them
        x = 28
        for i, word in enumerate(("ROCK", "PAPER", "SCISSORS")):
            if i:
                self.circle(img, x + 11, 30, 3.5, MUTED)
                x += 22
            x += self.text(img, word, x, 44, 1.0, GESTURE_COLORS[word.lower()], 2, NUM)
        self.text(img, "team skin", 29, 74, 0.6, SUB, 1)
        for card, title, note in ((CAM_CARD, "YOU", "laptop camera"),
                                  (SIM_CARD, "ORCA HAND", None)):
            self.rrect(img, card, CARD, 12)
            self.rrect(img, picture_rect(card), INNER, 10)
            self.text(img, title, card[0] + 18, card[1] + 30, 0.56, SUB, 1)
            if note:
                self.text(img, note, card[2] - 18, card[1] + 30, 0.44, MUTED, 1, anchor="r")
        self.rrect(img, MID_CARD, CARD, 12)
        self.rrect(img, BAR, CARD, 12)
        self.text(img, "Q quit    R reset    F full screen", 1584, 72, 0.42, MUTED, 1, anchor="r")
        return img

    # -- every frame
    def render(self, size, camera, points, gesture, sim_image, view, score, hand_label, sim_status):
        """size: the window's (width, height). camera: the camera's BGR picture (not mirrored); points: the player's
        hand keypoints in it (21 x 2, 0..1) or None; gesture: gestures.classify(); sim_image: the simulated hand
        (BGR, any size; drawn at sim_size()); view: Game.view(); score: Game.score; hand_label: the hand's present
        move (HAND_LABELS' names); sim_status: the text in the hand's card's corner."""
        size = (max(320, int(size[0])), max(180, int(size[1])))
        if size != self.size:
            self._setup(size)
        img = self.static.copy()
        self._header(img, view, score)
        # the throws are labelled only together, once the round is decided: while the hand counts and while the
        # player throws, neither the player's gesture nor the hand's throw is written
        state = view.get("state")
        hidden = state in ("countdown", "shoot")
        if state in ("result", "react") and view.get("player"):
            gesture = view["player"]  # the throw as read, not the live gesture
        self._camera(img, camera, points, None if hidden else gesture, hidden, state)
        if hidden and hand_label in ("rock", "paper", "scissors"):
            hand_label = "throw"
        self._hand(img, sim_image, hand_label, sim_status)
        self._winner(img, view)
        self._middle(img, view)
        self._bar(img, view)
        return img

    def sim_size(self, size):
        """The simulated hand's picture size in window pixels (for its renderer)."""
        if size != self.size:
            self._setup(size)
        x0, y0, x1, y1 = self.rect(picture_rect(SIM_CARD))
        return x1 - x0, y1 - y0

    def _header(self, img, view, score):
        cx = 800
        self.text(img, "YOU", cx - 112, 54, 0.6, SUB, 1, anchor="r")
        self.text(img, str(score.get("player", 0)), cx - 30, 62, 1.9, TXT, 3, NUM, anchor="r")
        self.circle(img, cx, 36, 4, MUTED)
        self.circle(img, cx, 54, 4, MUTED)
        self.text(img, str(score.get("robot", 0)), cx + 30, 62, 1.9, TXT, 3, NUM)
        self.text(img, "HAND", cx + 112, 54, 0.6, SUB, 1)
        label, color = STATE_LABELS.get(view.get("state"), ("", SUB))
        w = self.pill(img, "SIMULATION" if self.sim else "LIVE HAND", 1584, 18, EDGE if self.sim else GREEN, 0.44,
                      anchor="r")
        if label:
            self.pill(img, label, 1584 - w - 10, 18, color, 0.44, fill=False, anchor="r")

    def _camera(self, img, camera, points, gesture, hidden=False, state=None):
        r = picture_rect(CAM_CARD)
        x0, y0, x1, y1 = self.rect(r)
        w, h = x1 - x0, y1 - y0
        picture, (s, ox, oy) = cover(camera, w, h, return_transform=True)
        picture = cv2.flip(picture, 1)  # as in a mirror
        if points is not None:
            fh, fw = camera.shape[:2]
            pts = [(int(w - 1 - (x * fw * s - ox)), int(y * fh * s - oy)) for x, y in points]
            line, dot = max(2, self.n(3)), max(3, self.n(5))
            for a, b in HAND_CONNECTIONS:
                cv2.line(picture, pts[a], pts[b], (0, 0, 0), line + 2, AA)
                cv2.line(picture, pts[a], pts[b], GESTURE_COLORS.get(gesture, TXT), line, AA)
            for p in pts:
                cv2.circle(picture, p, dot, (0, 0, 0), -1, AA)
                cv2.circle(picture, p, dot - 1, TXT, -1, AA)
        self.paste(img, picture, r)
        if hidden:
            label, color = ("NO HAND" if points is None else "THROW!" if state == "shoot" else "WAIT FOR GO!"), MUTED
        elif points is None:
            label, color = "NO HAND", MUTED
        elif gesture in GESTURE_COLORS:
            label, color = ("THUMBS UP" if gesture == "thumbs_up" else gesture.upper()), GESTURE_COLORS[gesture]
        else:
            label, color = "?", SUB
        self.pill(img, label, (r[0] + r[2]) / 2, r[3] - 54, SUB if hidden else color, 0.7, fill=not hidden, anchor="c")

    def _hand(self, img, sim_image, hand_label, status):
        r = picture_rect(SIM_CARD)
        if sim_image is not None:
            self.paste(img, sim_image, r)
        label = HAND_LABELS.get(hand_label, str(hand_label or "").upper())
        if label in ("3", "2", "1"):
            label = f"{label} FINGER{'S' * (label != '1')}"
        if label:  # a throw in its colour (as the player's), the other moves in white
            self.pill(img, label, (r[0] + r[2]) / 2, r[3] - 54, GESTURE_COLORS.get(hand_label, TXT), 0.7,
                      anchor="c")
        self.text(img, status, SIM_CARD[2] - 18, SIM_CARD[1] + 30, 0.44,
                  RED if "no joint" in status else MUTED, 1, anchor="r")

    def _winner(self, img, view):
        """The winner's card outlined in its colour, with a WINNER label, while the result shows."""
        if view.get("state") not in ("result", "react") or view.get("outcome") in (None, "draw"):
            return
        card = CAM_CARD if view["outcome"] == "player" else SIM_CARD
        color = OUTCOME_COLORS[view["outcome"]]
        self.rrect(img, card, color, 12, 3)
        r = picture_rect(card)
        self.pill(img, "WINNER", (r[0] + r[2]) / 2, r[1] + 16, color, 0.6, anchor="c")

    def _middle(self, img, view):
        x0, y0, x1, y1 = MID_CARD
        cx, cy = (x0 + x1) / 2, 380
        state = view.get("state")
        rounds = int(view.get("rounds", 0))
        number = rounds + (1 if state in ("idle", "countdown", "shoot") else 0)
        self.text(img, f"ROUND {max(1, number)}", cx, y0 + 30, 0.56, SUB, 1, anchor="c")
        if state == "countdown" and view.get("big"):
            self._ring(img, cx, cy, view.get("big") or "", YELLOW, 1.0 - float(view.get("beat", 0.0)))
            done = 3 - int(view["big"]) if (view.get("big") or "").isdigit() else 0
            for i in range(3):
                x = cx - 28 + 28 * i
                self.circle(img, x, cy + 132, 7, YELLOW if i <= done else EDGE)
        elif state == "shoot":
            self._ring(img, cx, cy, "GO!", GREEN, 1.0)
        elif state in ("result", "react", "back") and view.get("outcome") is not None:
            outcome = view["outcome"]
            color = OUTCOME_COLORS[outcome]
            lines = {"player": ("YOU", "WIN!"), "robot": ("HAND", "WINS"), "draw": ("DRAW", "")}[outcome]
            self.text(img, lines[0], cx, cy - 6, 1.5, color, 3, NUM, anchor="c", max_w=200)
            if lines[1]:
                self.text(img, lines[1], cx, cy + 52, 1.5, color, 3, NUM, anchor="c", max_w=200)
        elif view.get("hold", 0) > 0:  # the thumbs-up is held: the ring fills, then the countdown starts
            self._ring(img, cx, cy, "HOLD", GREEN, float(view["hold"]))
        else:
            self.text(img, "VS", cx, cy + 26, 2.4, EDGE, 6, NUM, anchor="c")
        # both throws, once the hand has shown its own
        player, robot = view.get("player"), view.get("robot")
        if robot is None:
            return
        cv2.line(img, self.px(x0 + 24, 560), self.px(x1 - 24, 560), EDGE, self.n(1), AA)
        if state == "idle":
            self.text(img, "LAST ROUND", cx, 548, 0.42, MUTED, 1, anchor="c")
        for i, (who, g) in enumerate((("you", player), ("hand", robot))):
            y = 600 + 62 * i
            self.text(img, who, cx, y, 0.48, SUB, 1, anchor="c")
            self.text(img, (g or "...").upper(), cx, y + 32, 0.82, GESTURE_COLORS.get(g, MUTED), 2, anchor="c",
                      max_w=200)

    def _ring(self, img, cx, cy, s, color, frac):
        rad = 92
        self.circle(img, cx, cy, rad + 14, INNER)
        self.circle(img, cx, cy, rad, EDGE, 8)
        if frac >= 0.999:
            self.circle(img, cx, cy, rad, color, 8)
        elif frac > 0:
            cv2.ellipse(img, self.px(cx, cy), (self.n(rad),) * 2, -90, 0, 360 * frac, color, self.n(8), AA)
        one = len(s) == 1
        scale, thick = (4.2, 10) if one else (1.9, 5) if len(s) <= 3 else (1.3, 4)
        _, th = self.text_size(s, scale, thick, NUM)
        self.text(img, s, cx, cy + th / 2, scale, TXT if one else color, thick, NUM, anchor="c")

    def _bar(self, img, view):
        x0, y0, x1, y1 = BAR
        state = view.get("state")
        color = {"countdown": YELLOW, "shoot": GREEN}.get(state, ACCENT)
        if state in ("result", "react") and view.get("outcome"):
            color = OUTCOME_COLORS[view["outcome"]]
        self.rrect(img, (x0, y0 + 16, x0 + 6, y1 - 16), color, 3)
        prompt = view.get("prompt") or ("Next round in a moment" if state == "back" else "")
        if state in ("result", "react") and view.get("player") and view.get("robot"):
            prompt = f"{view['player'].capitalize()} against {view['robot']}"
        banner = view.get("banner") if view.get("outcome") is None else None
        self.text(img, prompt, x0 + 32, y0 + (62 if banner else 74), 0.95, TXT, 2, max_w=900)
        if banner:
            self.text(img, banner, x0 + 32, y0 + 98, 0.52, ORANGE, 1, max_w=900)
        # the past rounds, newest at the right: green you won, red the hand won, yellow a draw
        history = list(view.get("history") or [])[-HISTORY_SHOWN:]
        self.text(img, "HISTORY", x1 - 24, y0 + 34, 0.44, SUB, 1, anchor="r")
        step, r = 34, 11
        for i in range(HISTORY_SHOWN):
            x = x1 - 24 - r - step * (HISTORY_SHOWN - 1 - i)
            j = i - (HISTORY_SHOWN - len(history))
            if j >= 0:
                self.circle(img, x, y0 + 78, r, OUTCOME_COLORS[history[j]])
            else:
                self.circle(img, x, y0 + 78, r, EDGE, 1)
        if not history:
            self.text(img, "no rounds yet", x1 - 24 - step * HISTORY_SHOWN - 10, y0 + 84, 0.46, MUTED, 1,
                      anchor="r")


def cover(picture, w, h, return_transform=False):
    """picture scaled to fill (w, h) and cut in the middle; with return_transform also (scale, cut x, cut y)."""
    fh, fw = picture.shape[:2]
    s = max(w / fw, h / fh)
    sw, sh = max(w, int(math.ceil(fw * s))), max(h, int(math.ceil(fh * s)))
    scaled = cv2.resize(picture, (sw, sh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    ox, oy = (sw - w) // 2, (sh - h) // 2
    out = scaled[oy:oy + h, ox:ox + w]
    return (out, (s, ox, oy)) if return_transform else out
