"""The rounds of rock-paper-scissors, as a state machine without camera, hand or window: update(now, gesture) takes
the time and what the camera sees, asks the hand for moves (move(name)) and says what the window shows (view()).

A round:
  idle       the hand in neutral; a thumbs-up held for TRIGGER_S starts the next round (the window fills a ring while
             it is held; a thumbs-up held through the end of a round counts from when the hand is ready again)
  countdown  the hand counts three, two, one with its fingers the German way (thumb, index, middle; thumb, index;
             thumb), one BEAT_S each, and the big counter with it; the hand's throw is drawn at random now (it does not
             look at the player's hand). Every move is asked for LEAD_S before its digit (and the throw before GO!),
             so the hand is there when the digit shows, not behind it
  shoot      GO!: the hand has its throw out; the player throws at the same time. The camera reads the player from
             SHOOT_FROM_S to SHOOT_TO_S after GO! (a person needs ~0.3-0.5 s to react and move, the detector trails a
             little); the throw is the last gesture held for STABLE_S in that window (the frames on the way to it do not
             count), and nothing shown before GO! counts
  result     both throws and who won, for RESULT_S
  react      the hand lost: it slumps sadly; it won: it cheers (a ripple, then thumbs up); a draw: back to neutral
  back       neutral again, then idle
"""

import random

from gestures import throw

BEAT_S = 0.9          # one count of the countdown
TRIGGER = "thumbs_up"  # the player's sign to start a round
TRIGGER_S = 0.8       # the sign held this long starts a round
TRIGGER_GAP_S = 0.25  # the sign unseen this long (a frame the detector missed is no gap) and the hold starts over
MOVE_S = 0.35         # how long the hand takes to a count or a throw (rps_game.Player)
LEAD_S = 0.4          # a move is asked for this long before its digit (MOVE_S and the motors' delay)
SHOOT_FROM_S, SHOOT_TO_S = 0.25, 1.25  # the player's throw is read in this window after GO!
STABLE_S = 0.2        # the player's throw: the last gesture held this long in the window
GAP_S = 0.15          # a gesture unseen longer than this ends a hold
RESULT_S = 1.4
REACT_S = {"sad": 5.2, "win": 3.2, "draw": 1.0}  # the moves of motions.py, and a moment to see them
BACK_S = 1.2
BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}  # winner: loser
CHOICES = tuple(BEATS)


def winner(player, robot):
    """'player', 'robot' or 'draw'."""
    if player == robot:
        return "draw"
    return "player" if BEATS[player] == robot else "robot"


class Game:
    def __init__(self, move, rng=None):
        self.move = move            # move(name): the hand goes to a pose or plays a move (names of motions.py)
        self.rng = rng or random.Random()
        self.state, self.since = "idle", 0.0
        self.trigger_since = None   # when the player started holding the sign (in idle), or None
        self.trigger_seen = None    # when the sign was seen last
        self.robot = self.player = self.outcome = None
        self.seen = []              # (time, throw) during the shoot window
        self.score = {"player": 0, "robot": 0, "draw": 0}
        self.history = []           # the outcomes of the rounds played, oldest first
        self.count_shown = None
        self.thrown = False
        self.player_at = None
        self.message = ""

    def _enter(self, state, now):
        self.state, self.since = state, now

    def update(self, now, gesture):
        """One camera frame: the time (s) and the gesture seen (gestures.classify(), or None)."""
        t = now - self.since
        if self.state == "idle":
            self._idle(now, gesture)
        elif self.state == "countdown":
            # the moves LEAD_S ahead of the digits: count k at k beats, the throw at three
            for k in range(3):
                if t >= k * BEAT_S and (self.count_shown is None or self.count_shown > 3 - k):
                    self.count_shown = 3 - k
                    self.move(f"count{3 - k}")
            if t >= 3 * BEAT_S and not self.thrown:
                self.thrown = True
                self.move(self.robot)
            if t >= LEAD_S + 3 * BEAT_S:
                self._enter("shoot", now)
        elif self.state == "shoot":
            self._read(now, gesture, SHOOT_FROM_S <= t <= SHOOT_TO_S)
            if t > SHOOT_TO_S:
                self._decide(now)
        elif self.state == "result":
            if t >= RESULT_S:
                if self.outcome == "player":
                    self.move("sad")
                    self.reaction = "sad"
                elif self.outcome == "robot":
                    self.move("win")
                    self.reaction = "win"
                else:
                    self.move("neutral")
                    self.reaction = "draw"
                self._enter("react", now)
        elif self.state == "react":
            if t >= REACT_S[self.reaction]:
                if self.reaction != "draw":
                    self.move("neutral")
                self._enter("back", now)
        elif self.state == "back":
            if t >= BACK_S:
                self.trigger_since = self.trigger_seen = None  # a sign held through the round counts from now
                self._enter("idle", now)

    def _idle(self, now, gesture):
        if gesture == TRIGGER:
            if self.trigger_since is None:
                self.trigger_since = now
            self.trigger_seen = now
            if now - self.trigger_since >= TRIGGER_S:
                self.robot = self.rng.choice(CHOICES)
                self.player = self.outcome = None
                self.count_shown = None
                self.thrown = False
                self.seen = []
                self.message = ""
                self.trigger_since = self.trigger_seen = None
                self._enter("countdown", now)
                self.update(now, gesture)  # the first count at once
        elif self.trigger_seen is None or now - self.trigger_seen > TRIGGER_GAP_S:
            self.trigger_since = self.trigger_seen = None

    def hold(self, now):
        """How far the player's thumbs-up is to starting a round (0..1; 0 when not held)."""
        if self.state != "idle" or self.trigger_since is None:
            return 0.0
        return min(1.0, (now - self.trigger_since) / TRIGGER_S)

    def _read(self, now, gesture, active):
        """The player's throw in this frame, while the window around GO! is open."""
        if active and gesture is not None:
            g = throw(gesture)
            if g in CHOICES:
                self.seen.append((now, g))

    def _settled(self):
        """(gesture, time it began) of the last hold of at least STABLE_S in self.seen (time, gesture); without one,
        the longest hold."""
        runs = []  # [gesture, first time, last time]
        for t, g in self.seen:
            if runs and runs[-1][0] == g and t - runs[-1][2] <= GAP_S:
                runs[-1][2] = t
            else:
                runs.append([g, t, t])
        held = [r for r in runs if r[2] - r[1] >= STABLE_S]
        g, t0, _ = held[-1] if held else max(runs, key=lambda r: r[2] - r[1])
        return g, t0

    def _decide(self, now):
        if not self.seen:
            self.player, self.outcome = None, None
            self.message = "I did not see your throw - show it to the camera"
            self.move("neutral")
            self._enter("back", now)
            return
        self.player, start = self._settled()
        self.player_at = start - self.since  # when the throw was there, after GO! (for the log)
        self.outcome = winner(self.player, self.robot)
        self.score[self.outcome] += 1
        self.history.append(self.outcome)
        self.message = ""
        self._enter("result", now)

    def reset_score(self):
        self.score = {"player": 0, "robot": 0, "draw": 0}
        self.history = []

    def view(self, now):
        """What the window shows: dict(big = the big counter's text or None, big_color, banner, prompt, state,
        beat = the share of the present count gone (countdown) or of the throw's window (shoot), the throws and the
        outcome of the round shown (None before), the number of rounds played and their outcomes, hold = how far the
        player's thumbs-up is to starting the next round)."""
        t = now - self.since
        v = dict(big=None, big_color="white", banner=None, prompt="", state=self.state, beat=0.0,
                 player=self.player,  # both throws only once decided:
                 robot=self.robot if self.state not in ("countdown", "shoot") else None,  # shown together
                 outcome=self.outcome, rounds=sum(self.score.values()), history=list(self.history),
                 hold=self.hold(now))
        if self.state == "countdown":  # the digits LEAD_S behind the moves (the first one shows at once)
            v["beat"] = min(1.0, (max(0.0, t - LEAD_S) % BEAT_S) / BEAT_S) if t >= LEAD_S else 0.0
        elif self.state == "shoot":
            v["beat"] = min(1.0, t / SHOOT_TO_S)
        if self.state == "idle":
            v["prompt"] = "Hold it ..." if v["hold"] > 0 else "Thumbs up to start!"
            if self.message:
                v["banner"] = self.message
        elif self.state == "countdown":
            # the first digit too only once the hand shows three (till then the hold ring stays full)
            v["big"] = str(3 - min(2, int((t - LEAD_S) // BEAT_S))) if t >= LEAD_S else None
            v["hold"] = 1.0 if t < LEAD_S else 0.0
            v["prompt"] = "Get ready: throw on GO!"
        elif self.state == "shoot":
            v["big"], v["big_color"] = "GO!", "yellow"
            v["prompt"] = "Throw rock, paper or scissors!"
        elif self.state in ("result", "react") or (self.state == "back" and self.outcome is not None):
            v["big"] = {"player": "YOU WIN!", "robot": "I WIN!", "draw": "DRAW"}[self.outcome]
            v["big_color"] = {"player": "green", "robot": "red", "draw": "yellow"}[self.outcome]
            v["banner"] = f"you: {self.player.upper()}    hand: {self.robot.upper()}"
        elif self.state == "back":
            v["banner"] = self.message
        return v
