#!/usr/bin/env python3
"""Counts turns and drops of a run of eval_policies.py from its video, for a cube WITHOUT painted faces: one half grey,
one half black (split parallel to a face). The live detector needs painted faces; this tool fits a 3D model of the cube
(known edge length, two colours) to every frame instead.

    python cube_eval/video_count.py logs/real_eval/20261209_212026_baby_core_k8_2250            # one or more runs
    python cube_eval/video_count.py logs/real_eval/20261209_2* --wandb                          # and note it on W&B

Per run folder it writes
- video_count.json: turns, turns/min, drops with their times, seconds the cube was held, warnings,
- video_count_track.csv: per frame the pose of the cube and whether it is in the hand,
- video_count_check.png: the fitted cube drawn into one frame per second, and every drop frame by frame. LOOK AT IT.

How it works
- Pose: particle filter; score = black half on dark pixels + grey half on smooth, lighter pixels + cube edges and colour
  split line on image edges of the same direction. Two independent passes; their difference is the error estimate.
- Turns: rotation rate about the camera axis, summed over the frames with the cube in the hand. Positive = counter-
  clockwise seen by the camera = +z (camera looks into the palm, as in eval_policies.py).
- Drop: the cube was in the hand and is then gone from it for DROP_S or longer. If a human hand covered the palm at that
  moment it is "handled" instead (taken out or put right by the user): listed, not counted as a drop.

Limits: the camera must look into the palm as in eval_policies.py. A cube thrown up and caught again within DROP_S is
not a drop. Needs a GPU (about 2 min per 60 s of video).
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cube_eval import wandb_results  # noqa: E402

DROP_S = 0.7          # s without the cube in the hand: a drop (putting it back by hand takes 0.8 s or more)
HELD_MIN_S = 0.3      # s in the hand before it counts as held (again)
MARK = "Counted from the video"  # a W&B note with this text has been counted already
DIRECTIONS = 6        # bins of edge direction
cv2.setNumThreads(4)
K3 = np.ones((3, 3), np.uint8)


# -- geometry of the cube (unit: half edges; the grey half is z > 0)
def cube_geometry():
    g = (np.arange(7) + 0.5) / 7 * 2 - 1
    points, normals = [], []
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for s in (1, -1):
            u, v = np.meshgrid(g, g)
            p = np.zeros((49, 3))
            p[:, ax], p[:, o[0]], p[:, o[1]] = s, u.ravel(), v.ravel()
            points.append(p)
            normals.append(np.eye(3)[ax] * s)
    edges, faces = [], []

    def face(ax, s):
        return ax * 2 + (0 if s > 0 else 1)

    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for s1 in (1, -1):
            for s2 in (1, -1):
                a = np.zeros(3)
                a[ax], a[o[0]], a[o[1]] = -1, s1, s2
                b = a.copy()
                b[ax] = 1
                edges.append((a, b))
                faces.append((face(o[0], s1), face(o[1], s2)))
    for ax in (0, 1):  # the split line on the four side faces
        for s in (1, -1):
            a = np.zeros(3)
            a[ax], a[1 - ax] = s, -1
            b = a.copy()
            b[1 - ax] = 1
            edges.append((a, b))
            faces.append((face(ax, s),) * 2)
    return np.array(points), np.array(normals), edges, faces


def expm(r):
    th = r.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    k = r / th
    th = th[..., None]
    x = torch.zeros(*r.shape[:-1], 3, 3, device=r.device)
    x[..., 0, 1], x[..., 0, 2], x[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    x[..., 1, 2], x[..., 2, 0], x[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    return torch.eye(3, device=r.device) + torch.sin(th) * x + (1 - torch.cos(th)) * (x @ x)


def skin_mask(hsv):
    s, v = hsv[..., 1], hsv[..., 2]
    skin = ((hsv[..., 0] < 20) & (s > 60) & (s < 200) & (v > 60)).astype(np.uint8)
    skin = cv2.erode(skin, np.ones((9, 9), np.uint8))  # the thin drawings of the tool are not skin
    return cv2.dilate(skin, np.ones((13, 13), np.uint8))


class Tracker:
    """The cube's pose in the camera frame, frame by frame."""

    def __init__(self, camera_matrix, edge_m, distance_m, palm_px, device):
        self.dev, self.h = device, edge_m / 2
        self.fx, self.cx, self.cy = camera_matrix[0][0], camera_matrix[0][2], camera_matrix[1][2]
        self.z, self.palm = distance_m, palm_px
        points, normals, self.edges, self.edge_faces = cube_geometry()
        self.fp, self.fn = self.t(points * self.h), self.t(normals)
        self.grey = self.fp[..., 2] > 0
        w = np.linspace(0.04, 0.96, 14)
        self.ep = self.t(np.array([[a + (b - a) * x for x in w] for a, b in self.edges]) * self.h)
        self.ef = torch.tensor(self.edge_faces, device=device)
        self.px = self.fx * edge_m / distance_m  # edge length in the image

    def t(self, a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

    def project(self, p):
        return self.fx * p[..., 0] / p[..., 2] + self.cx, self.fx * p[..., 1] / p[..., 2] + self.cy

    def features(self, im):
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        skin = skin_mask(hsv)
        line = cv2.dilate(((hsv[..., 1] > 110) & (hsv[..., 2] > 70)).astype(np.uint8), K3, iterations=2) & (1 - skin)
        clean = cv2.inpaint(im, line, 3, cv2.INPAINT_TELEA) if line.any() else im  # without the tool's drawings
        gr = cv2.GaussianBlur(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        dark = np.clip((75 - gr.astype(np.float32)) / 30, -1, 1)
        lit = np.where(gr < 70, -1.0, np.where(gr > 185, -0.6, np.where(gr > 172, 0.0, 0.5))).astype(np.float32)
        edge = cv2.Canny(gr, 18, 50) > 0
        lit[cv2.dilate(edge.astype(np.uint8), K3) > 0] -= 0.6  # the faces of the cube are smooth
        lit[skin > 0] = dark[skin > 0] = -1
        ang = (np.arctan2(cv2.Sobel(gr, cv2.CV_32F, 0, 1), cv2.Sobel(gr, cv2.CV_32F, 1, 0)) + np.pi / 2) % np.pi
        near = []
        for b in range(DIRECTIONS):
            off = np.abs((ang - (b + 0.5) * np.pi / DIRECTIONS + np.pi / 2) % np.pi - np.pi / 2)
            mask = edge & (off < np.pi / DIRECTIONS * 0.95)
            near.append(cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3))
        return (self.t(cv2.blur(dark, (3, 3))), self.t(cv2.blur(lit, (3, 3))),
                torch.exp(-self.t(np.array(near)) ** 2 / 8.0), skin)

    def score(self, r, t, f, z_free=False):
        dark, lit, near, _ = f
        hh, ww = dark.shape

        def at(p):
            u, v = self.project(p)
            return u, v, u.long().clamp(0, ww - 1), v.long().clamp(0, hh - 1)

        n = self.fn @ r.transpose(1, 2)
        centre = n * self.h + t[:, None]
        facing = -(n * centre).sum(-1) / centre.norm(dim=-1)
        u, v, ui, vi = at(torch.einsum("nij,fpj->nfpi", r, self.fp) + t[:, None, None])
        inside = (u > 0) & (u < ww) & (v > 0) & (v < hh)
        val = torch.where(self.grey[None], lit[vi, ui], 1.3 * dark[vi, ui]) * inside
        region = (val.mean(-1) * facing.clamp(min=0)).sum(-1)
        u, v, ui, vi = at(torch.einsum("nij,epj->nepi", r, self.ep) + t[:, None, None])
        du, dv = u[..., -1] - u[..., 0], v[..., -1] - v[..., 0]
        b = (torch.atan2(dv, du) % math.pi / math.pi * DIRECTIONS).long().clamp(0, DIRECTIONS - 1)
        visible = facing > 0.03
        w = torch.hypot(du, dv) * (visible[:, self.ef[:, 0]] | visible[:, self.ef[:, 1]])
        fit = (near[b[..., None].expand_as(ui), vi, ui].mean(-1) * w).sum(-1) / w.sum(-1).clamp(min=1)
        u, v = self.project(t)
        # only near the hand (2.6 edges around the palm), and not on the black wrist mount below it
        out = ((u - self.palm[0]).abs() > 2.6 * self.px) | (v < self.palm[1] - 2.6 * self.px) \
            | (v > self.palm[1] + 1.15 * self.px)
        total = region + 2 * fit - 5.0 * out
        if not z_free:
            dz = t[:, 2] / self.z - 1
            total = total - 0.15 * (dz / 0.08) ** 2 - 5.0 * (dz.abs() > 0.14)
        return total, fit

    def refine(self, r, t, f, schedule, z_free=False):
        for deg, metres, count, keep in schedule:
            i = torch.arange(count, device=self.dev) % len(r)
            dr = torch.randn(count, 3, device=self.dev) * math.radians(deg)
            dt = torch.randn(count, 3, device=self.dev) * self.t([metres, metres, 1.5 * metres])
            dr[:len(r)] = dt[:len(r)] = 0
            r, t = expm(dr) @ r[i], t[i] + dt
            s, fit = self.score(r, t, f, z_free)
            best = s.topk(keep).indices
            r, t, s, fit = r[best], t[best], s[best], fit[best]
        return r, t, s, fit

    def search(self, f, z_free=False):
        n = 30000
        rnd = torch.randn(n, 3, device=self.dev)
        z = self.z * (1 + rnd[:, 2] * (0.12 if z_free else 0.03))
        u, v = self.palm[0] + rnd[:, 0] * 0.75 * self.px, self.palm[1] + rnd[:, 1] * 0.75 * self.px
        t = torch.stack([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fx, z], 1)
        q = torch.randn(n, 4, device=self.dev)
        a, b, c, d = (q / q.norm(dim=1, keepdim=True)).T
        r = torch.stack([1 - 2 * (c * c + d * d), 2 * (b * c - d * a), 2 * (b * d + c * a),
                         2 * (b * c + d * a), 1 - 2 * (b * b + d * d), 2 * (c * d - b * a),
                         2 * (b * d - c * a), 2 * (c * d + b * a), 1 - 2 * (b * b + c * c)], 1).view(n, 3, 3)
        best = self.score(r, t, f, z_free)[0].topk(300).indices
        return self.refine(r[best], t[best], f, [(10, .003, 6000, 150), (5, .0015, 4000, 60), (2, .0007, 3000, 20)],
                           z_free)

    def step(self, state, f, recheck):
        """state: dict of one pass (empty at the start). Returns the row of the frame."""
        new = False
        if not state or state["bad"] > 4:
            p, new = self.search(f), True
        else:
            r, t = state["r"], state["t"]
            p = self.refine(torch.cat([expm(state["spin"][None] * 0.6) @ r, r]), torch.cat([t, t]), f,
                            [(9, .0025, 2500, 100), (4, .0012, 2000, 50), (1.5, .0005, 1500, 25)])
            if recheck:  # is the cube somewhere else? (another place, not only another orientation)
                g = self.search(f)
                if float(g[2][0] - p[2][0]) > 0.35 and float((g[1][0] - p[1][0]).norm()) > self.h:
                    p, new = g, True
        r, t, s, fit = p
        good = float(s[0]) > 1.55 and float(fit[0]) > 0.45
        rb = r[0].cpu().numpy().astype(float)
        step = np.full(3, np.nan)
        if not new and state["good"] and good:
            step = cv2.Rodrigues(rb @ state["rb"].T)[0].ravel()
            if np.linalg.norm(step) > 0.45:
                step = np.full(3, np.nan)
        spin = self.t(step) if np.isfinite(step).all() and np.linalg.norm(step) < 0.35 else self.t(np.zeros(3))
        state.update(r=r, t=t, rb=rb, good=good, spin=spin, bad=0 if good else state.get("bad", 0) + 1)
        tb = t[0].cpu().numpy().astype(float)
        return dict(score=float(s[0]), fit=float(fit[0]), good=int(good), yaw_step=-float(step[2]),
                    rot_step=float(np.linalg.norm(step)), pos=tb, rot=rb)

    def draw(self, im, rot, pos, color):
        c = im.copy()
        n = self.fn.cpu().numpy() @ rot.T
        visible = -(n * (n * self.h + pos)).sum(1) > 0
        for (a, b), (f1, f2) in zip(self.edges, self.edge_faces):
            if visible[f1] or visible[f2]:
                q = [rot @ (x * self.h) + pos for x in (a, b)]
                q = [(int(self.fx * x[0] / x[2] + self.cx), int(self.fx * x[1] / x[2] + self.cy)) for x in q]
                cv2.line(c, q[0], q[1], color, 1)
        m = rot @ np.array([self.h, 0, self.h]) + pos  # this dot turns with the cube
        cv2.circle(c, (int(self.fx * m[0] / m[2] + self.cx), int(self.fx * m[1] / m[2] + self.cy)), 3,
                   (255, 0, 255), -1)
        return c


# -- events from the per-frame rows (plain numpy, tested without a GPU)
def smooth(x, n):
    """Majority over n frames."""
    n = max(int(n) | 1, 1)
    return np.convolve(np.pad(np.asarray(x, float), n // 2, mode="edge"), np.ones(n) / n, "valid") > 0.5


def intervals(mask):
    d = np.diff(np.concatenate([[0], np.asarray(mask, int), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def find_events(t, in_hand, covered, drop_s=DROP_S, held_s=HELD_MIN_S):
    """(held mask, drop times, handled times). in_hand: the cube is seen in the hand; covered: a human hand is over the
    palm (the cube cannot be seen then)."""
    dt = float(np.median(np.diff(t)))
    held = smooth(in_hand, 0.17 / dt)
    for a, b in intervals(held):
        if (b - a) * dt < held_s:
            held[a:b] = False
    drops, handled = [], []
    for a, b in intervals(~held):
        if a == 0:
            continue
        if (b - a) * dt < drop_s:
            held[a:b] = True  # a short loss of the track
            continue
        # covered from the start of the gap: the user took the cube; else it was already gone when the hand came
        first = covered[max(a - int(0.1 / dt), 0):a + int(0.35 / dt)]
        (handled if first.mean() > 0.5 else drops).append(float(t[a]))
    return held, drops, handled


def unsure_drops(t, held, skin, drops):
    """Drops to check by eye: a human hand is near the palm within 0.3 s, so it may have taken the cube, or the cube was
    back in the hand for less than 1 s, so it may have been put back only once."""
    out = []
    for d in drops:
        before = held[(t >= d - 1.0) & (t < d - 0.1)]
        if skin[np.abs(t - d) < 0.3].max() > 0.05 or before.mean() < 0.95:
            out.append(d)
    return out


def summarise(t, held, yaw_step, rot_step, drops, handled):
    dt = float(np.median(np.diff(t)))
    ok = held & np.isfinite(yaw_step)
    z = np.where(ok, yaw_step, 0.0)
    cum = np.cumsum(z) / (2 * np.pi)
    held_s = float(held.sum() * dt)
    first = drops[0] if drops else float(t[-1])
    n = int(10 / dt)
    windows = [cum[i + n] - cum[i] for i in range(0, len(cum) - n, max(int(0.5 / dt), 1)) if held[i:i + n].mean() > .95]
    return dict(turns=float(cum[-1]), turns_per_min=float(cum[-1]) / max(held_s, 1e-6) * 60, held_s=held_s,
                rad_per_s_held=float(cum[-1]) * 2 * np.pi / max(held_s, 1e-6), drops=len(drops),
                first_drop_s=drops[0] if drops else None,
                turns_before_first_drop=float(cum[max(np.searchsorted(t, first) - 1, 0)]),
                turns_forward=float(z[z > 0].sum() / 2 / np.pi), turns_backward=float(-z[z < 0].sum() / 2 / np.pi),
                turns_any_axis=float(np.where(ok, rot_step, 0).sum() / 2 / np.pi),
                slowest_10s_turns=float(min(windows)) if windows else None,
                fastest_10s_turns=float(max(windows)) if windows else None,
                measured_fraction=float(ok.sum() / max(held.sum(), 1)), drop_times_s=drops, handled_times_s=handled)


def run_clock(run_dir):
    """(start, end, pauses) of the policy in video time. pauses: the (from, to) spans in which the policy stood still
    after a drop, to about 1 s. Cooling pauses are in the logs but not in the video (eval_policies.py stops recording),
    so they are cut out; the times after one are exact to about 1 s."""
    with open(run_dir / "temperatures.csv") as f:
        log = [(float(r["time_s"]), float(r["policy_time_s"]), r["state"]) for r in csv.DictReader(f)]
    active = float(json.loads((run_dir / "meta.json").read_text())["active_s"])
    cut, before, rows = 0.0, None, []  # rows: (video time, policy time) while the policy runs
    for wall, policy, state in log:
        if state != "running" and before is not None:
            cut += wall - before
        elif state == "running":
            rows.append((wall - cut, policy))
        before = wall
    pauses = [(a[0], b[0]) for a, b in zip(rows, rows[1:]) if (b[0] - a[0]) - (b[1] - a[1]) > 1.5]
    return rows[0][0] - rows[0][1], rows[-1][0] + max(active - rows[-1][1], 0.0), pauses


# -- one run
def count(run_dir, args):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    options = meta.get("options") or {}
    edge = args.cube_edge or float(options.get("cube_edge") or 0.0225)
    k = np.array(meta["camera"]["K"])
    cap = cv2.VideoCapture(str(run_dir / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start, end, pauses = run_clock(run_dir)
    pauses = [(a - start, b - start) for a, b in pauses]
    torch.manual_seed(0)
    tracker = Tracker(k, edge, args.distance, tuple(args.palm), args.device)
    passes = [dict() for _ in range(2)]
    rows, frames = [], {}
    i = 0
    while True:
        ok, im = cap.read()
        t = i / fps - start
        if not ok or t > end - start:
            break
        i += 1
        if t < 0:
            continue
        f = tracker.features(im)
        x, y, rad = int(args.palm[0]), int(args.palm[1]), int(0.75 * tracker.px)
        row = dict(t=t, skin=float(f[3][y - rad:y + rad, x - rad:x + rad].mean()),
                   passes=[tracker.step(p, f, recheck=i % 10 == 0) for p in passes])
        rows.append(row)
        a = row["passes"][0]
        c = tracker.draw(im, a["rot"], a["pos"], (0, 255, 0) if a["good"] else (0, 0, 255))
        s = int(1.5 * tracker.px)
        frames[len(rows) - 1] = cv2.resize(c[y - s:y + s - 10, x - s:x + s], (200, 187))
    cap.release()
    if len(rows) < 30:
        raise SystemExit(f"{run_dir.name}: the video has no running policy")
    result = evaluate(rows, tracker, args, pauses)
    out = [summarise(*r) for r in result]
    a, b = out
    count_ = {key: (round((a[key] + b[key]) / 2, 3) if isinstance(a[key], float) and isinstance(b[key], float)
                    else a[key]) for key in a}
    count_["turns_passes"] = [round(a["turns"], 2), round(b["turns"], 2)]
    count_["drops_passes"] = [a["drops"], b["drops"]]
    warnings = [f"policy paused for {b - a:.0f} s at {a:.0f} s" for a, b in pauses]
    if abs(a["turns"] - b["turns"]) > 0.5:
        warnings.append(f"the two passes differ by {abs(a['turns'] - b['turns']):.1f} turns")
    if a["drops"] != b["drops"]:
        warnings.append(f"the two passes count {a['drops']} and {b['drops']} drops")
    if min(a["measured_fraction"], b["measured_fraction"]) < 0.85:
        warnings.append(f"rotation measured in only {100 * a['measured_fraction']:.0f} % of the held time")
    unsure = unsure_drops(result[0][0], result[0][1], np.array([r["skin"] for r in rows]), a["drop_times_s"])
    if unsure:
        warnings.append("drops that may be the user's hand, at " + ", ".join(f"{d:.0f}" for d in unsure) + " s")
    if a["handled_times_s"]:
        warnings.append(f"cube taken or covered by a human hand {len(a['handled_times_s'])} time(s)")
    count_.update(run=run_dir.name, model=meta.get("model"), warnings=warnings)
    (run_dir / "video_count.json").write_text(json.dumps(count_, indent=1))
    write_track(run_dir / "video_count_track.csv", rows, [r[1] for r in result])
    write_check(run_dir / "video_count_check.png", rows, frames, result[0][1], result[0][4], run_dir.name)
    return count_


def evaluate(rows, tracker, args, pauses=()):
    t = np.array([r["t"] for r in rows])
    covered = np.array([r["skin"] for r in rows]) > 0.35
    out = []
    for p in range(len(rows[0]["passes"])):
        q = [r["passes"][p] for r in rows]
        pos = np.array([x["pos"] for x in q])
        u, v = tracker.project(torch.tensor(pos))
        near = np.hypot(u.numpy() - args.palm[0], v.numpy() - args.palm[1]) < 0.95 * tracker.px
        seen = np.array([x["score"] > 1.7 and x["fit"] > 0.5 for x in q])
        held, drops, handled = find_events(t, seen & near, covered)
        for a, b in pauses:  # the policy stood still: neither held time nor turns
            held = held & ~((t >= a) & (t < b))
        yaw, rot = (np.array([x[key] for x in q]) for key in ("yaw_step", "rot_step"))
        out.append((t, held, yaw, rot, drops, handled))
    return out


def write_track(path, rows, held):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy_time_s", "skin"] + [f"{n}_{p}" for p in (1, 2) for n in
                   ["held", "score", "fit", "yaw_step_rad", "x_m", "y_m", "z_m", *[f"r{i}" for i in range(9)]]])
        for i, r in enumerate(rows):
            line = [round(r["t"], 3), round(r["skin"], 3)]
            for p, q in enumerate(r["passes"]):
                line += [int(held[p][i]), round(q["score"], 3), round(q["fit"], 3), round(q["yaw_step"], 5),
                         *np.round(q["pos"], 5), *np.round(q["rot"].ravel(), 5)]
            w.writerow(line)


def write_check(path, rows, frames, held, drops, title):
    t = np.array([r["t"] for r in rows])

    def tile(i):
        c = frames[i].copy()
        cv2.putText(c, f"{t[i]:.1f}s {'' if held[i] else 'NOT IN HAND'}", (4, 14), 0, 0.45, (0, 0, 255), 1)
        return c

    strips = [[int(np.searchsorted(t, s)) for s in range(int(t[-1]) + 1)]]
    strips += [[min(max(int(np.searchsorted(t, d + x)), 0), len(t) - 1) for x in np.arange(-0.6, 1.15, 0.15)]
               for d in drops]
    cols, out = 12, []
    for n, strip in enumerate(strips):
        bar = np.zeros((24, cols * 200, 3), np.uint8)
        text = f"{title}: one frame per second" if n == 0 else f"drop {n} at {drops[n - 1]:.1f} s"
        cv2.putText(bar, text, (6, 17), 0, 0.55, (0, 255, 255), 1)
        tiles = [tile(i) for i in strip]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        out += [bar] + [np.hstack(tiles[j:j + cols]) for j in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(out))


# -- W&B
def note_of(c):
    text = (f"{MARK} (video_count.py): {c['turns']:+.1f} turns about +z, {c['drops']} drop{'s' * (c['drops'] != 1)}, "
            f"cube in the hand {c['held_s']:.0f} s, {c['turns_per_min']:+.1f} turns/min while held.")
    if c["drops"]:
        text += f" First drop after {c['first_drop_s']:.0f} s, {c['turns_before_first_drop']:+.1f} turns until then."
    if c["warnings"]:
        text += " Check the video: " + "; ".join(c["warnings"]) + "."
    return text + " The result/* and cube/* values come from the live detector, which needs painted faces."


def log_to_wandb(run_dir, c, args):
    import wandb
    meta = json.loads((Path(run_dir) / "meta.json").read_text())
    options = meta.get("options") or {}
    project = args.project or options.get("wandb_project") or wandb_results.PROJECT
    path = f"{args.entity}/{project}/{wandb_results.run_id(meta, run_dir)}"
    try:
        run = wandb.Api(timeout=60).run(path)
    except (ValueError, wandb.errors.CommError):
        return f"not on W&B ({path})"
    old = run.notes or ""
    if MARK in old and not args.force:
        return "W&B: has a video count already, left as it is (--force replaces it)"
    old = "" if MARK in old else old
    run.notes = (old + "\n\n" + note_of(c)).strip()
    keys = ("turns", "turns_per_min", "drops", "held_s", "rad_per_s_held", "turns_before_first_drop")
    run.summary.update({f"video_count/{key}": c[key] for key in keys})
    run.update()
    return f"W&B: note written ({run.url})"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="Run folders of eval_policies.py (with video.mp4).")
    p.add_argument("--wandb", action="store_true", help="Write the count into the notes and the summary "
                   "(video_count/*) of the run on W&B.")
    p.add_argument("--force", action="store_true", help="Count again, and replace an earlier count on W&B.")
    p.add_argument("--cube-edge", type=float, help="Edge length in m (default: the run's, else 0.0225).")
    p.add_argument("--distance", type=float, default=0.252, help="Camera to cube in m (default %(default)s).")
    p.add_argument("--palm", type=float, nargs=2, default=(498, 345), metavar=("U", "V"),
                   help="Pixel where the cube rests in the palm (default %(default)s, the 960x540 video).")
    p.add_argument("--entity", default=wandb_results.ENTITY)
    p.add_argument("--project", help="W&B project (default: the one the run was uploaded to).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    for run_dir in args.runs:
        if not (run_dir / "video.mp4").exists() or not (run_dir / "meta.json").exists():
            print(f"{run_dir.name}: no video.mp4 or meta.json, skipped")
            continue
        done = run_dir / "video_count.json"
        c = json.loads(done.read_text()) if done.exists() and not args.force else count(run_dir, args)
        print(f"{run_dir.name}: {c['turns']:+.1f} turns ({c['turns_per_min']:+.1f}/min), {c['drops']} drops "
              f"{[round(x, 1) for x in c['drop_times_s']]}, held {c['held_s']:.0f} s"
              + "".join(f"\n  CHECK: {w}" for w in c["warnings"]), flush=True)
        if args.wandb:
            print("  " + log_to_wandb(run_dir, c, args), flush=True)


if __name__ == "__main__":
    main()
