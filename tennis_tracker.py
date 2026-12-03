#!/usr/bin/env python3
"""
tennis_tracker.py - motion-track the two players in a tennis match, from a
recorded video or live.

Pipeline
  1. Detect and track every person (YOLO + ByteTrack); for recorded video on
     about 10 frames a second (--track-fps), which is plenty for position and speed.
  2. Pick out the two players. Players move far more than umpires, line judges,
     ball kids or the crowd, so each track is scored by how much it moves, and
     the best-scoring person on each side of the net is the player there. With a
     calibrated court this is done afresh for each stretch between cut-aways
     (about one point), only counting people whose median position is on or
     just around the court.
  3. Smooth the trajectories. If the court is calibrated, map the players onto
     real court coordinates (metres) for distance covered and speed, and pause
     tracking whenever a broadcast cuts away from the court (close-ups, replays).
  4. Draw boxes, motion trails and a top-down mini-map; log positions to CSV.

Recorded video (two passes over the file: best accuracy)
  python tennis_tracker.py match.mp4 --calibrate
  python tennis_tracker.py match.mp4 --court "x1,y1 x2,y2 x3,y3 x4,y4" --start 60 --end 120

Live (one pass, frame by frame, shown in a window as it happens)
  python tennis_tracker.py screen --calibrate           # a match playing on your screen
  python tennis_tracker.py 0 --calibrate                # webcam / phone camera (index 0, 1, ...)
  python tennis_tracker.py rtsp://... --calibrate       # network camera or stream URL (rtsp, http, .m3u8)
  python tennis_tracker.py match.mp4 --live             # replay a file as if it were live
  Add --csv live.csv to log positions as they happen, -o live.mp4 to record.
  Window keys: q quit, c recalibrate the court, r reset distance counters.

Install
  pip install -r requirements-tennis.txt   (ultralytics, opencv-python, numpy, lap, mss)
"""

import argparse
import csv
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

# ITF court dimensions, metres.
COURT_LENGTH = 23.77
DOUBLES_WIDTH = 10.97
SINGLES_WIDTH = 8.23
ALLEY = (DOUBLES_WIDTH - SINGLES_WIDTH) / 2
SERVICE_LINE_FROM_NET = 6.40
NET_POST_OUTSIDE = 0.914

# How far outside the lines a person can be and still count as a player.
PLAY_AREA_SIDE_MARGIN = 4.0
PLAY_AREA_BACK_MARGIN = 8.0
# Where a player's median position over one point can be. Tighter than the play
# area: it rules out ball kids at the net posts and back corners, camera
# operators and line judges, who spend the point beside or well behind the court.
PLAYER_ZONE_SIDE_MARGIN = 1.0
PLAYER_ZONE_BACK_MARGIN = 6.0

# Faster than this is a tracking glitch, not a tennis player.
MAX_PLAUSIBLE_SPEED = 11.0  # m/s

NEAR, FAR = "near", "far"
COLORS = {NEAR: (0, 140, 255), FAR: (255, 200, 0)}  # BGR: orange, light blue
FONT = cv2.FONT_HERSHEY_SIMPLEX
CORNER_NAMES = ["far-left", "far-right", "near-right", "near-left"]

DEFAULTS = {  # (model, imgsz); live has to keep up with real time
    "offline": ("yolo11n.pt", 1280),   # as accurate as yolo11s here (positions within ~7 cm), 2x faster
    "live": ("yolo11n.pt", 960),
}


# --------------------------------------------------------------------------- court

class Court:
    """Homography between the video frame and a top-down court in metres.

    Court coordinates: x runs across the court (0 = left doubles sideline as
    seen from the camera), y runs along it (0 = far baseline, COURT_LENGTH =
    near baseline). The net is at y = COURT_LENGTH / 2.
    """

    def __init__(self, image_corners, singles_corners=False):
        self.singles_corners = singles_corners
        x0, x1 = (ALLEY, DOUBLES_WIDTH - ALLEY) if singles_corners else (0.0, DOUBLES_WIDTH)
        court_corners = np.float32([[x0, 0], [x1, 0], [x1, COURT_LENGTH], [x0, COURT_LENGTH]])
        self.image_corners = np.float32(image_corners)
        self.img_to_court = cv2.getPerspectiveTransform(self.image_corners, court_corners)
        self.court_to_img = np.linalg.inv(self.img_to_court)

    def to_court(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.img_to_court).reshape(-1, 2)

    def to_image(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.court_to_img).reshape(-1, 2)

    @staticmethod
    def in_play_area(xy):
        x, y = xy[..., 0], xy[..., 1]
        return ((x > -PLAY_AREA_SIDE_MARGIN) & (x < DOUBLES_WIDTH + PLAY_AREA_SIDE_MARGIN)
                & (y > -PLAY_AREA_BACK_MARGIN) & (y < COURT_LENGTH + PLAY_AREA_BACK_MARGIN))

    @staticmethod
    def lines():
        """Court line segments in court coordinates."""
        L, W, a = COURT_LENGTH, DOUBLES_WIDTH, ALLEY
        net = L / 2
        s_far, s_near = net - SERVICE_LINE_FROM_NET, net + SERVICE_LINE_FROM_NET
        return [
            ((0, 0), (W, 0)), ((0, L), (W, L)),                    # baselines
            ((0, 0), (0, L)), ((W, 0), (W, L)),                    # doubles sidelines
            ((a, 0), (a, L)), ((W - a, 0), (W - a, L)),            # singles sidelines
            ((a, s_far), (W - a, s_far)), ((a, s_near), (W - a, s_near)),  # service lines
            ((W / 2, s_far), (W / 2, s_near)),                     # centre service line
        ]

    @staticmethod
    def net():
        return (-NET_POST_OUTSIDE, COURT_LENGTH / 2), (DOUBLES_WIDTH + NET_POST_OUTSIDE, COURT_LENGTH / 2)

    def draw_on_frame(self, frame, color=(255, 255, 255), thickness=1):
        for a, b in self.lines() + [self.net()]:
            pa, pb = self.to_image([a, b]).astype(int)
            cv2.line(frame, tuple(pa), tuple(pb), color, thickness, cv2.LINE_AA)


class CourtViewCheck:
    """Notices when the picture cuts away from the calibrated court view.

    On the calibrated view the court lines are bright exactly where calibration
    says they are; on a close-up, replay angle or crowd shot they mostly aren't.
    Compares against how well the lines matched on the best of the reference
    frames, so a clip that opens on a close-up still gets a proper reference.

    With follow=True (recorded video) it also follows the main camera as it
    pans, zooms and drifts over a match (TennisTV's moves 30-70 px): whenever
    the lines fit noticeably worse, the corners are re-fitted on that frame,
    staying within MAX_DRIFT px of the original calibration. A re-fit only
    sticks if the court lines match, which also tells a moved camera apart
    from a cut-away. self.court is the calibration in effect.
    """

    WIDTH = 640                    # work on a downscaled, lightly blurred grey frame
    ON_LINE = (-1, 0, 1)           # px across the line; the brightest counts (tolerates calibration error)
    BESIDE = (-7, -4, 4, 7)        # px across the line where the court surface should be
    CONTRAST = 12                  # grey levels the line must beat all of those by
    REFIT_BELOW = 0.8              # re-fit when the lines fit worse than this share of the reference
    REFIT_GATE = 0.9               # coarse search score a frame needs before a full (slow) re-fit
    MAX_DRIFT = 150                # px a corner may move from the original calibration (TennisTV's
                                   # camera pans 60+ px to follow rallies; the lines must still match)
    REFIT_COOLDOWN = 20            # analysed frames to wait after a re-fit that didn't work (~2 s)

    def __init__(self, court, ref_frames, follow=False):
        self.original, self.follow = court, follow
        h, w = ref_frames[0].shape[:2]
        self.scale = self.WIDTH / w
        self.size = (self.WIDTH, max(1, round(h * self.scale)))
        inside = self._place(court)
        self.refits, self.max_drift, self._wait = 0, 0.0, 0
        fits = [self.score(f) for f in ref_frames] if inside >= 20 else [0.0]
        if follow:
            # The clip may start after the camera has moved: fit the corners to the reference
            # frames first, so the reference is what a well-placed court scores.
            for k in np.argsort(fits)[::-1][:5]:
                if self._try_refit(ref_frames[k], accept_from=max(fits)):
                    break
            fits = [self.score(f) for f in ref_frames]
        self.reference = max(fits)
        self.threshold = 0.5 * self.reference
        self.usable = self.reference >= 0.25
        self.in_view, self._good = True, 3

    def _place(self, court):
        """Where to sample the frame for this calibration. Returns how many line points are on screen."""
        self.court = court
        W, H = self.size
        pts, normals = [], []
        for a, b in Court.lines():
            n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 0.25))
            p = court.to_image(np.linspace(a, b, n)) * self.scale
            d = p[-1] - p[0]
            pts.append(p)
            normals.append(np.tile(np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9), (n, 1)))
        pts, normals = np.concatenate(pts), np.concatenate(normals)
        samples = [(pts + normals * o).round().astype(int) for o in self.ON_LINE + self.BESIDE]
        inside = np.all([(q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H) for q in samples], axis=0)
        samples = [q[inside] for q in samples]
        self.on, self.beside = samples[:len(self.ON_LINE)], samples[len(self.ON_LINE):]
        return int(inside.sum())

    def score(self, frame):
        """Fraction of points along the court lines where a bright line sits between darker court."""
        gray = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.int16)
        line = np.max([g[q[:, 1], q[:, 0]] for q in self.on], axis=0)
        beside = np.max([g[q[:, 1], q[:, 0]] for q in self.beside], axis=0)
        return float(np.mean(line > beside + self.CONTRAST))

    def __call__(self, frame):
        """True while the frame shows the calibrated court view."""
        if not self.usable:
            return True
        fit = self.score(frame)
        if self.follow:
            fit = self._follow(frame, fit)
        # Leave the court view at once, but only come back after 3 good frames in a row.
        if fit < self.threshold:
            self._good, self.in_view = 0, False
        else:
            self._good += 1
            self.in_view = self.in_view or self._good >= 3
        return self.in_view

    def _follow(self, frame, fit):
        """Re-fit the corners on this frame if the lines fit noticeably worse than they should
        (the camera has moved, or this is a cut-away; the re-fit tells them apart). Returns the new fit."""
        if fit >= self.REFIT_BELOW * self.reference:
            return fit
        if self._wait > 0:
            self._wait -= 1
            return fit
        if self._try_refit(frame, accept_from=self.REFIT_BELOW * self.reference):
            return self.score(frame)
        self._wait = self.REFIT_COOLDOWN
        return fit

    def _try_refit(self, frame, accept_from):
        """Re-fit the corners on this frame, starting from the current calibration and from the
        original one (the camera often swings back home). A quick coarse search first rules out
        most cut-aways. Keeps the best result that fits at least accept_from, has every line but
        one matching (one may be hidden by an overlay or a player), and has no corner more than
        MAX_DRIFT px from the original."""
        singles = self.court.singles_corners
        starts = [self.court.image_corners]
        if np.abs(self.court.image_corners - self.original.image_corners).max() > 16:   # else the search covers it
            starts.append(self.original.image_corners)
        coarse_map, strict_map = LineMap(frame, reach=3), LineMap(frame, reach=1)
        good = []
        for start in starts:
            gate, near = coarse_align(start, coarse_map, singles)
            if gate < self.REFIT_GATE:
                continue
            pts, fit, _ = fit_court(near, frame, singles)
            second_worst = np.sort(strict_map.per_line(pts, singles))[1]
            drift = float(np.abs(np.array(pts) - self.original.image_corners).max())
            if fit >= max(accept_from, 0.5) and second_worst >= 0.7 and drift <= self.MAX_DRIFT:
                good.append((fit, pts, drift))
        if not good:
            return False
        fit, pts, drift = max(good, key=lambda g: g[0])
        self._place(Court(pts, self.court.singles_corners))
        self.refits += 1
        self.max_drift = max(self.max_drift, drift)
        return True


def line_fit(pts, frame, singles):
    """Share of the court lines that sit on a bright line in this frame (0-1; ~0.95 for a good calibration)."""
    return CourtViewCheck(Court(pts, singles), [frame]).reference


def court_line_points():
    """Points every 0.25 m along the court lines, in court metres, and which line each is on."""
    segs = [np.linspace(a, b, max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 0.25))) for a, b in Court.lines()]
    return np.concatenate(segs), np.concatenate([np.full(len(s), i) for i, s in enumerate(segs)])


class LineMap:
    """The thin bright lines in a frame, widened by `reach` pixels (at 640 wide), so a
    calibration that is off by about that much still scores. Much faster than line_fit."""

    WIDTH = 640
    POINTS, LINE_OF = court_line_points()

    def __init__(self, frame, reach):
        h, w = frame.shape[:2]
        self.scale = self.WIDTH / w
        gray = cv2.cvtColor(cv2.resize(frame, (self.WIDTH, round(h * self.scale)), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        lines = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8)) > 12
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        self.mask = cv2.dilate(lines.astype(np.uint8), disk) > 0

    def hits(self, pts, singles):
        """For each court line point: does it land on (or near) a bright line? Off-screen points don't."""
        p = np.round(Court(pts, singles).to_image(self.POINTS) * self.scale).astype(int)
        H, W = self.mask.shape
        inside = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
        hit = np.zeros(len(p), bool)
        hit[inside] = self.mask[p[inside, 1], p[inside, 0]]
        return hit

    def fit(self, pts, singles):
        return float(self.hits(pts, singles).mean())

    def per_line(self, pts, singles):
        """Fit of each court line on its own (in Court.lines() order)."""
        return np.bincount(self.LINE_OF, weights=self.hits(pts, singles)) / np.bincount(self.LINE_OF)

    def worst_line(self, pts, singles):
        """Fit of the worst-matching single line, so one misplaced corner can't hide behind the others."""
        return float(self.per_line(pts, singles).min())


def coarse_align(pts, linemap, singles):
    """Quick wide search: slide (64 px across, 48 down/up) and zoom (5%) the whole court in big
    steps. Returns (best fit, those points). ~40 ms; a cut-away rarely scores 0.9 even here."""
    pts = np.asarray(pts, float)
    centre = pts.mean(axis=0)
    best, best_pts = linemap.fit(pts, singles), pts
    for zoom in (0.95, 1.0, 1.05):
        for dx in range(-64, 65, 8):
            for dy in range(-48, 49, 8):
                trial = centre + (pts - centre) * zoom + (dx, dy)
                fit = linemap.fit(trial, singles)
                if fit > best:
                    best, best_pts = fit, trial
    return best, best_pts


def align(pts, linemap, singles):
    """Slide (up to 40 px) and zoom (up to 6%) the whole court to where its lines best overlap the frame's."""
    pts = np.asarray(pts, float)
    centre = pts.mean(axis=0)
    best, best_pts = linemap.fit(pts, singles), pts
    for zoom in (0.94, 0.97, 1.0, 1.03, 1.06):
        for dx in range(-40, 41, 4):
            for dy in range(-40, 41, 4):
                trial = centre + (pts - centre) * zoom + (dx, dy)
                fit = linemap.fit(trial, singles)
                if fit > best:
                    best, best_pts = fit, trial
    return best_pts


def search_corners(pts, linemap, singles, reach=16, step=2):
    """Move each corner in turn to its best spot within `reach` px while the others stay put."""
    pts = np.array(pts, float)
    offsets = [(dx, dy) for dx in range(-reach, reach + 1, step) for dy in range(-reach, reach + 1, step)]
    for _ in range(2):
        for i in range(4):
            base = pts[i].copy()
            best, best_at = linemap.fit(pts, singles), base
            for dx, dy in offsets:
                pts[i] = base + (dx, dy)
                fit = linemap.fit(pts, singles)
                if fit > best:
                    best, best_at = fit, pts[i].copy()
            pts[i] = best_at
    return pts


def nudge(pts, score, steps):
    """Move single corners a few pixels at a time for as long as score(pts) improves."""
    pts = np.array(pts, float)
    best = score(pts)
    for step in steps:
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for j in range(2):
                    for d in (-step, step):
                        trial = pts.copy()
                        trial[i, j] += d
                        s = score(trial)
                        if s > best:
                            pts, best, improved = trial, s, True
    return pts, best


def refine_corners(pts, frame, singles):
    """Fine-tune corners that are within ~16 px of the court: (points, line fit, worst single line's fit)."""
    pts = search_corners(pts, LineMap(frame, reach=2), singles)
    pts, fit = nudge(pts, lambda p: line_fit(p, frame, singles), (2, 1))
    return [tuple(p) for p in pts], fit, LineMap(frame, reach=1).worst_line(pts, singles)


def fit_court(pts, frame, singles):
    """Move a calibration from a slightly different camera position onto this frame's court:
    slide/zoom the whole court, then fine-tune each corner. (points, line fit, worst line's fit)"""
    return refine_corners(align(pts, LineMap(frame, reach=6), singles), frame, singles)


def to_court_each(courts, frame_idx, pts):
    """Image points -> court metres, each with the calibration in effect on its own frame."""
    H = np.stack([courts[f].img_to_court for f in frame_idx])
    v = np.einsum("nij,nj->ni", H, np.column_stack([pts, np.ones(len(pts))]))
    return v[:, :2] / v[:, 2:]


def parse_court_points(text):
    try:
        pts = [tuple(float(v) for v in p.split(",")) for p in text.split()]
    except ValueError:
        pts = []
    if len(pts) != 4 or any(len(p) != 2 for p in pts):
        sys.exit('--court needs 4 points like "x1,y1 x2,y2 x3,y3 x4,y4" '
                 "(far-left, far-right, near-right, near-left)")
    return pts


def calibrate_court(frame, singles_corners):
    """Let the user click the four court corners. Returns the points, or None if skipped."""
    h, w = frame.shape[:2]
    scale = min(1.0, 1400 / w, 850 / h)
    base = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    pts = []
    kind = "singles" if singles_corners else "doubles"
    win = "Court calibration"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        disp = base.copy()
        if len(pts) == 4:
            preview = Court(pts, singles_corners)
            for a, b in preview.lines() + [preview.net()]:
                pa, pb = (preview.to_image([a, b]) * scale).astype(int)
                cv2.line(disp, tuple(pa), tuple(pb), (0, 255, 255), 1, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts):
            p = (int(x * scale), int(y * scale))
            cv2.circle(disp, p, 5, (0, 0, 255), -1)
            cv2.putText(disp, CORNER_NAMES[i], (p[0] + 8, p[1] - 8), FONT, 0.55, (0, 0, 255), 2)
        if len(pts) < 4:
            msg = f"Click the {CORNER_NAMES[len(pts)]} corner of the {kind} court   (u = undo, Esc = skip)"
        else:
            msg = "Yellow lines should sit on the court lines.  Enter = accept, u = undo"
        draw_label(disp, msg, (10, 10), (40, 40, 40), scale=0.6)
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(pts) == 4:
            break
        if key == ord("u") and pts:
            pts.pop()
        if key == 27:
            pts = None
            break
    close_window(win)
    return pts


def setup_court(args, frame):
    """Court from --court or interactive --calibrate, else None."""
    if args.court:
        return Court(parse_court_points(args.court), args.singles_corners)
    if not args.calibrate:
        return None
    pts = calibrate_court(frame, args.singles_corners)
    if not pts:
        print("Calibration skipped; tracking without court coordinates.")
        return None
    flag = " --singles-corners" if args.singles_corners else ""
    print('Court calibrated. To reuse it next time (same camera view):\n  --court "'
          + " ".join(f"{x:.0f},{y:.0f}" for x, y in pts) + '"' + flag)
    return Court(pts, args.singles_corners)


def make_view_check(court, ref_frames, args, follow=False):
    if court is None or args.no_cut_detect:
        return None
    check = CourtViewCheck(court, ref_frames, follow)
    if not check.usable:
        print("Note: court lines aren't clear enough on any reference frame to detect camera cuts; cut detection is off.")
        return None
    return check


def close_window(name):
    cv2.destroyWindow(name)
    for _ in range(5):  # macOS needs a few event-loop turns to actually close the window
        cv2.waitKey(1)


# ---------------------------------------------------------------------- detection

def pick_device(requested):
    if requested:
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def make_detector(args):
    """Returns detect(frame) -> array of rows (track_id, x1, y1, x2, y2, conf), one per tracked person."""
    from ultralytics import YOLO

    device = pick_device(args.device)
    print(f"Loading {args.model} on {device} (imgsz {args.imgsz})")
    model = YOLO(args.model)

    def detect(frame):
        b = model.track(frame, persist=True, classes=[0], conf=args.conf, imgsz=args.imgsz,
                        device=device, tracker=args.tracker, verbose=False)[0].boxes
        if b is None or b.id is None or len(b) == 0:
            return np.empty((0, 6), np.float32)
        return np.column_stack([b.id.cpu().numpy(), b.xyxy.cpu().numpy(), b.conf.cpu().numpy()]).astype(np.float32)

    return detect


def split_sides(dets, court, net_y_px):
    """Which detections could be players, and which of them are on the near side of the net."""
    if len(dets) == 0:
        return np.zeros(0, bool), np.zeros(0, bool)
    feet = np.column_stack([(dets[:, 1] + dets[:, 3]) / 2, dets[:, 4]])
    if court is not None:
        cxy = court.to_court(feet)
        return court.in_play_area(cxy), cxy[:, 1] > COURT_LENGTH / 2
    return np.ones(len(dets), bool), feet[:, 1] > net_y_px


# -------------------------------------------------------- offline (recorded video)

def sample_frames(video, start_f, end_f, n=30):
    """n frames spread evenly over [start_f, end_f), for finding a clear court view."""
    cap = cv2.VideoCapture(str(video))
    frames = []
    for f in np.linspace(start_f, end_f - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def track_people(video, start_f, end_f, step, detect, view_check, court):
    """Run the detector on every step-th frame of the clip. Returns one detection
    array per analysed frame (empty while the picture is cut away from the court),
    a matching array that is True on frames showing the court view, and the court
    calibration in effect on each frame (it follows the camera when view_check
    re-fits it; all None without a court)."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frames, in_view, courts = [], [], []
    t0 = time.time()
    n = -(-(end_f - start_f) // step)
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        on_court = view_check is None or view_check(frame)
        frames.append(detect(frame) if on_court else np.empty((0, 6), np.float32))
        in_view.append(on_court)
        courts.append(view_check.court if view_check is not None else court)
        progress("Tracking", len(frames), n, t0)
        for _ in range(step - 1):   # skipped frames still have to be decoded, but not detected
            cap.grab()
    cap.release()
    print()
    return frames, np.array(in_view, bool), courts


def link_fragments(hist, fps):
    """Group track fragments that are probably one person whose track ID changed:
    a track that starts within 2 s of another one ending, close to where that one
    ended. Returns {track_id: id of the first track in its chain}."""
    info = {}
    ends = defaultdict(list)
    for tid, rows in hist.items():
        info[tid] = (rows[0][0], rows[-1][0], np.array(rows[0][1:3]), np.array(rows[-1][1:3]),
                     float(np.median([r[3] for r in rows])))
        ends[rows[-1][0]].append(tid)

    root = {tid: tid for tid in info}
    linked = set()
    for tid in sorted(info, key=lambda k: info[k][0]):
        start, _, start_foot, _, _ = info[tid]
        best, best_d = None, np.inf
        for end in range(max(0, start - round(2 * fps)), start):
            for other in ends.get(end, ()):
                if other in linked:
                    continue
                h, end_foot = info[other][4], info[other][3]
                d = np.hypot(*(start_foot - end_foot))
                if d <= h * min(2 + 4 * (start - end) / fps, 8) and d < best_d:
                    best, best_d = other, d
        if best is not None:
            linked.add(best)
            root[tid] = root[best]
    return root


def movement(rows, fps):
    """How much one person moves, in body heights. rows: (frame, foot_x, foot_y, box_h), sorted by frame.

    Uses the foot point sampled every ~0.5 s and ignores steps under 0.1 body
    heights, so box jitter on a stationary person adds up to ~0 while a player
    who is constantly moving scores high. Dividing by box height keeps the far
    (small) player comparable to the near (large) one.
    """
    a = np.array(rows, float)
    if len(a) < fps * 0.5:
        return 0.0
    # Resample on a fixed time grid so gaps in the track don't skew the result.
    grid = np.arange(a[0, 0], a[-1, 0] + 1, max(1, round(fps * 0.5)))
    fx = np.interp(grid, a[:, 0], a[:, 1])
    fy = np.interp(grid, a[:, 0], a[:, 2])
    steps = np.hypot(np.diff(fx), np.diff(fy)) / max(np.median(a[:, 3]), 1.0)
    return float(steps[steps > 0.1].sum())


def score_tracks(frames, fps):
    """How much each track moves (see movement). Fragments of one person (see
    link_fragments) are scored together, so a short-lived track ID still gets
    the player's full score."""
    hist = defaultdict(list)
    for fi, dets in enumerate(frames):
        for tid, x1, y1, x2, y2, _ in dets:
            hist[int(tid)].append((fi, (x1 + x2) / 2, y2, y2 - y1))

    root = link_fragments(hist, fps)
    chains = defaultdict(list)
    for tid, rows in hist.items():
        chains[root[tid]].extend(rows)

    chain_scores = {cid: movement(sorted(rows), fps) for cid, rows in chains.items()}
    return {tid: chain_scores[root[tid]] for tid in hist}


class PlayerTrack:
    def __init__(self, n):
        self.boxes = np.full((n, 4), np.nan)     # raw detection box, NaN when not detected
        self.track_ids = np.full(n, -1, int)
        self.foot = np.full((n, 2), np.nan)       # smoothed foot point, image pixels
        self.court = np.full((n, 2), np.nan)      # smoothed position, metres
        self.speed = np.full(n, np.nan)           # km/h
        self.distance = np.zeros(n)               # cumulative metres


def assign_players(frames, scores, frame_h, court, args):
    """For each frame, the best-scoring person on each side of the net is that side's player."""
    n = len(frames)
    players = {NEAR: PlayerTrack(n), FAR: PlayerTrack(n)}
    net_y_px = args.net_y * frame_h

    for fi, dets in enumerate(frames):
        usable, near_side = split_sides(dets, court, net_y_px)
        for side, mask in ((NEAR, near_side), (FAR, ~near_side)):
            best, best_score = None, args.min_move
            for i in np.flatnonzero(usable & mask):
                s = scores.get(int(dets[i, 0]), 0.0)
                if s > best_score:
                    best, best_score = i, s
            if best is not None:
                p = players[side]
                p.boxes[fi] = dets[best, 1:5]
                p.track_ids[fi] = int(dets[best, 0])
    return players


def view_stretches(in_view):
    """(start, end) frame ranges of each unbroken run of court-view frames, roughly one per point."""
    edges = np.flatnonzero(np.diff(np.r_[0, in_view.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def assign_players_by_stretch(frames, in_view, courts, fps):
    """Pick the players separately in each court-view stretch (needs a calibrated
    court; courts[fi] is the calibration in effect on analysed frame fi).

    Within a stretch, people whose median position is outside the player zone
    are ruled out, and on each side the person who moves most is the player
    (or, between points when nobody moves, the one on screen longest). Other
    people's tracks only fill frames where that player wasn't tracked, so there
    is never more than one player per side.
    """
    n = len(frames)
    players = {NEAR: PlayerTrack(n), FAR: PlayerTrack(n)}
    for a, b in view_stretches(in_view):
        hist = defaultdict(list)
        for fi in range(a, b):
            dets = frames[fi]
            usable, _ = split_sides(dets, courts[fi], 0)
            for i in np.flatnonzero(usable):
                tid, x1, y1, x2, y2, _ = dets[i]
                hist[int(tid)].append((fi, (x1 + x2) / 2, y2, y2 - y1, i))

        root = link_fragments(hist, fps)
        chains = defaultdict(list)
        for tid, rows in hist.items():
            chains[root[tid]].extend(rows)

        candidates = {NEAR: [], FAR: []}
        for rows in chains.values():
            if len(rows) < fps * 0.5:
                continue            # a flicker, not a person
            rows.sort()
            x, y = np.median(to_court_each(courts, [r[0] for r in rows], np.array([r[1:3] for r in rows])), axis=0)
            if not (-PLAYER_ZONE_SIDE_MARGIN < x < DOUBLES_WIDTH + PLAYER_ZONE_SIDE_MARGIN
                    and -PLAYER_ZONE_BACK_MARGIN < y < COURT_LENGTH + PLAYER_ZONE_BACK_MARGIN):
                continue
            rank = (movement([r[:4] for r in rows], fps), len(rows))
            candidates[NEAR if y > COURT_LENGTH / 2 else FAR].append((rank, rows))

        for side, chains_here in candidates.items():
            p = players[side]
            for _, rows in sorted(chains_here, key=lambda c: c[0], reverse=True):
                fis = [r[0] for r in rows]
                if np.any(p.track_ids[fis] >= 0):
                    continue        # overlaps someone already chosen on this side
                for fi, *_, i in rows:
                    p.boxes[fi] = frames[fi][i, 1:5]
                    p.track_ids[fi] = int(frames[fi][i, 0])
    return players


def fill_and_smooth(arr, max_gap, win):
    """Linearly fill NaN gaps up to max_gap frames, then moving-average each continuous run."""
    out = arr.copy()
    idx = np.flatnonzero(~np.isnan(arr[:, 0]))
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            t = np.linspace(0, 1, b - a + 1)[1:-1, None]
            out[a + 1:b] = arr[a] * (1 - t) + arr[b] * t

    if win < 2:
        return out
    valid = ~np.isnan(out[:, 0])
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        seg = out[s:e]
        k = min(win, len(seg) if len(seg) % 2 else len(seg) - 1)  # odd, no longer than the run
        if k < 3:
            continue
        padded = np.pad(seg, ((k // 2, k // 2), (0, 0)), mode="edge")
        kernel = np.ones(k) / k
        out[s:e] = np.column_stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(seg.shape[1])])
    return out


def compute_motion(players, courts, fps):
    """courts: the calibration in effect on each analysed frame, or None without one."""
    max_gap = round(fps * 0.5)
    win = max(1, round(fps * 0.3)) | 1
    speed_lag = max(1, round(fps * 0.5))

    for p in players.values():
        foot_raw = np.column_stack([(p.boxes[:, 0] + p.boxes[:, 2]) / 2, p.boxes[:, 3]])
        p.foot = fill_and_smooth(foot_raw, max_gap, win)
        if courts is None:
            continue

        valid = ~np.isnan(p.foot[:, 0])
        if valid.any():
            p.court[valid] = to_court_each(courts, np.flatnonzero(valid), p.foot[valid])

        step = np.r_[np.nan, np.linalg.norm(np.diff(p.court, axis=0), axis=1)]
        step[step * fps > MAX_PLAUSIBLE_SPEED] = np.nan
        p.distance = np.nancumsum(step)

        lagged = np.full_like(p.court, np.nan)
        lagged[speed_lag:] = p.court[:-speed_lag]
        v = np.linalg.norm(p.court - lagged, axis=1) * fps / speed_lag
        v[v > MAX_PLAUSIBLE_SPEED] = np.nan
        p.speed = v * 3.6


def offline_view(players, fi, trail_len):
    view = {}
    for side, p in players.items():
        s = max(0, fi - trail_len)
        box = p.boxes[fi]
        view[side] = dict(box=None if np.isnan(box[0]) else box, trail=p.foot[s:fi + 1],
                          court_pos=p.court[fi], court_trail=p.court[s:fi + 1],
                          speed=p.speed[fi], distance=p.distance[fi])
    return view


def open_video_writer(path, fps, size):
    """H.264 if this OpenCV build can write it (small files that play anywhere), else MPEG-4."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    sys.exit(f"Could not open {path} for writing")


def render(video, out_path, start_f, step, players, courts, fps, args):
    """Write every frame of the clip; boxes update on the analysed frames (every step-th)."""
    n = len(players[NEAR].boxes) * step
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_video_writer(out_path, fps, (w, h))

    trail_len = max(1, round(fps / step * args.trail))
    minimap = MiniMap(w, h) if courts is not None else None
    t0 = time.time()

    for k in range(n):
        court = courts[k // step] if courts is not None else None
        ok, frame = cap.read()
        if not ok:
            break
        annotate(frame, offline_view(players, k // step, trail_len), court, minimap, args.show_court)
        writer.write(frame)
        if args.show:
            cv2.imshow("Tennis tracker (q to stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nStopped early.")
                break
        progress("Rendering", k + 1, n, t0)

    print()
    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()


def write_csv(path, players, start_f, step, fps, court):
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        header = ["frame", "time_s", "player", "track_id", "x1", "y1", "x2", "y2", "foot_x", "foot_y"]
        if court is not None:
            header += ["court_x_m", "court_y_m", "speed_kmh", "distance_m"]
        out.writerow(header)

        n = len(players[NEAR].boxes)
        for fi in range(n):
            for side, p in players.items():
                if np.isnan(p.foot[fi, 0]):
                    continue
                frame = start_f + fi * step
                row = [frame, f"{frame / fps:.3f}", side,
                       p.track_ids[fi] if p.track_ids[fi] >= 0 else "",
                       *(fmt(v) for v in p.boxes[fi]), fmt(p.foot[fi, 0]), fmt(p.foot[fi, 1])]
                if court is not None:
                    row += [fmt(p.court[fi, 0], 2), fmt(p.court[fi, 1], 2),
                            fmt(p.speed[fi]), f"{p.distance[fi]:.1f}"]
                out.writerow(row)


def print_summary(players, court):
    print("\nSummary")
    for side, p in players.items():
        seen = np.mean(~np.isnan(p.boxes[:, 0])) * 100
        line = f"  {side.title():5s} player: detected in {seen:.0f}% of frames"
        if court is not None and len(p.distance):
            speeds = p.speed[~np.isnan(p.speed)]
            line += f", covered {p.distance[-1]:.0f} m"
            if len(speeds):
                line += f", top speed {np.percentile(speeds, 99):.1f} km/h"
        print(line)
    if court is None:
        print("  (Calibrate the court with --calibrate to get distance and speed in real units.)")


def run_offline(args):
    video = Path(args.source)
    out_path = args.output or video.with_name(video.stem + "_tracked.mp4")
    csv_path = args.csv or video.with_name(video.stem + "_tracks.csv")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = int(args.start * fps)
    end_f = int(args.end * fps) if args.end is not None else (total if total > 0 else 10**9)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    ok, first = cap.read()
    cap.release()
    if not ok:
        sys.exit("Could not read a frame at the start time")

    court = setup_court(args, first)
    if court is not None and not args.no_cut_detect:
        clip_end = min(end_f, total) if total > 0 else start_f + 1
        view_check = make_view_check(court, [first] + sample_frames(video, start_f, clip_end), args, follow=True)
    else:
        view_check = None
    step = max(1, round(fps / args.track_fps)) if args.track_fps > 0 else 1
    rate = fps / step               # analysed frames per second; all timing below is in these frames
    print(f"Analysing every {step} frame(s): {rate:.1f} of {fps:.1f} fps")
    frames, in_view, courts = track_people(video, start_f, end_f, step, make_detector(args), view_check, court)
    if not frames:
        sys.exit("No frames were read")
    if view_check is not None and view_check.refits:
        print(f"Followed the camera: court re-fitted {view_check.refits} times, "
              f"corners up to {view_check.max_drift:.0f} px from the calibration")

    if court is not None:
        players = assign_players_by_stretch(frames, in_view, courts, rate)
    else:
        players = assign_players(frames, score_tracks(frames, rate), first.shape[0], None, args)
        courts = None
    compute_motion(players, courts, rate)

    if not args.no_video:
        render(video, out_path, start_f, step, players, courts, fps, args)
    write_csv(csv_path, players, start_f, step, fps, courts)
    print_summary(players, courts)
    print(f"\nVideo: {'(skipped)' if args.no_video else out_path}\nCSV:   {csv_path}")


# ------------------------------------------------------------------------ live

class FrameSource:
    """Reads a camera, stream, screen region or file on a background thread and
    hands out only the newest frame.

    If tracking is slower than the feed, frames are dropped rather than queued,
    so the output stays live instead of drifting further and further behind.
    A file is played back at its real frame rate so it behaves like a live feed.
    """

    def __init__(self, spec, region=None, start_s=0.0, end_s=None):
        self.kind = "screen" if spec == "screen" else "camera" if spec.isdigit() else \
                    "stream" if "://" in spec else "file"
        self.region = region
        self.fps = 30.0
        self.end_s = end_s
        self.cap = None
        if self.kind != "screen":
            self.cap = cv2.VideoCapture(int(spec) if self.kind == "camera" else spec)
            if not self.cap.isOpened():
                hint = " (on macOS, allow camera access for your terminal app)" if self.kind == "camera" else ""
                sys.exit(f"Could not open {spec}{hint}")
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if fps and 1 < fps < 240:
                self.fps = fps
            if self.kind == "file" and start_s:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * self.fps))
        self.start_s = start_s if self.kind == "file" else 0.0

        self._cond = threading.Condition()
        self._frame, self._t, self._seq, self._taken = None, 0.0, 0, 0
        self._done = self._stop = False
        self._first_n = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        if self.kind == "file":
            # Hold a file at its first frame until start(), so the replay doesn't
            # run on (skipping ahead) while calibration and model loading happen.
            ok, frame = self.cap.read()
            if ok:
                self._publish(frame, self.start_s)
                self._first_n = 1
            else:
                self._done = True
        else:
            self._thread.start()

    def start(self):
        """Start a held file playing. Cameras, streams and the screen start straight away."""
        if self._thread.ident is None and not self._done:
            self._thread.start()

    def _publish(self, frame, t):
        with self._cond:
            self._frame, self._t = frame, t
            self._seq += 1
            self._cond.notify_all()

    def _run(self):
        sct = None
        if self.kind == "screen":
            sct = open_mss()  # mss objects must be used on the thread that made them
        t0, n = time.monotonic(), self._first_n
        try:
            while not self._stop:
                if sct is not None:
                    frame = np.ascontiguousarray(np.asarray(sct.grab(self.region))[:, :, :3])
                else:
                    ok, frame = self.cap.read()
                    if not ok:
                        break
                if self.kind == "file":
                    t = self.start_s + n / self.fps   # media time
                    if self.end_s is not None and t >= self.end_s:
                        break
                    wait = (n - self._first_n) / self.fps - (time.monotonic() - t0)
                    if wait > 0:
                        time.sleep(wait)
                else:
                    t = time.monotonic() - t0
                    if sct is not None:  # don't grab the screen faster than ~30 fps
                        time.sleep(max(0.0, (n + 1) / 30 - t))
                n += 1
                self._publish(frame, t)
        finally:
            with self._cond:
                self._done = True
                self._cond.notify_all()

    def read(self, timeout=15.0):
        """Wait for a frame newer than the last one returned. Returns (frame, t) or None when the feed ends."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._taken or self._done, timeout)
            if self._seq == self._taken:
                return None
            self._taken = self._seq
            return self._frame, self._t

    def close(self):
        self._stop = True
        if self._thread.ident is not None:
            self._thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()


def parse_region(text):
    try:
        x, y, w, h = (int(float(v)) for v in text.split(","))
    except ValueError:
        sys.exit('--region needs "x,y,width,height" in screen points')
    return {"left": x, "top": y, "width": w, "height": h}


def open_mss():
    import mss
    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()  # mss.mss() is the name before mss 10.2


def select_screen_region():
    """Screenshot the main display and let the user drag a box around the video."""
    with open_mss() as sct:
        mon = sct.monitors[1]
        shot = np.ascontiguousarray(np.asarray(sct.grab(mon))[:, :, :3])
    px_per_pt = shot.shape[1] / mon["width"]  # 2 on a Retina display
    scale = min(1.0, 1400 / shot.shape[1], 850 / shot.shape[0])
    win = "Drag a box around the match video, then press Enter (Esc = whole screen)"
    x, y, w, h = cv2.selectROI(win, cv2.resize(shot, None, fx=scale, fy=scale), showCrosshair=False)
    close_window(win)
    if w < 10 or h < 10:
        region = dict(mon)
    else:
        f = 1 / (scale * px_per_pt)
        region = {"left": mon["left"] + round(x * f), "top": mon["top"] + round(y * f),
                  "width": round(w * f), "height": round(h * f)}
    print(f'Screen region: --region "{region["left"]},{region["top"]},{region["width"]},{region["height"]}"')
    return region


def place_live_window(win, region, frame_w, frame_h):
    """Move the live window where it can't cover the captured part of the screen;
    if it did, the tracker would be recording its own window instead of the match.

    Uses another display if there is one, otherwise the biggest free strip beside
    the video. Returns the scale to show frames at, or None if there's no room.
    """
    with open_mss() as sct:
        monitors = sct.monitors[1:]
    cx, cy = region["left"] + region["width"] / 2, region["top"] + region["height"] / 2
    home = next((m for m in monitors if m["left"] <= cx < m["left"] + m["width"]
                 and m["top"] <= cy < m["top"] + m["height"]), monitors[0])
    others = [m for m in monitors if m is not home]
    if others:
        m = others[0]
        spaces = [(m["left"], m["top"], m["width"], m["height"])]
    else:
        left, top = home["left"], home["top"]
        right, bottom = left + home["width"], top + home["height"]
        r_left, r_top = region["left"], region["top"]
        r_right, r_bottom = r_left + region["width"], r_top + region["height"]
        spaces = [(r_right, top, right - r_right, bottom - top),    # right of the video
                  (left, top, r_left - left, bottom - top),         # left of it
                  (left, r_bottom, right - left, bottom - r_bottom),  # below it
                  (left, top, right - left, r_top - top)]           # above it
    title_bar = 32  # points
    fit = lambda s: min(s[2] / frame_w, (s[3] - title_bar) / frame_h)
    best = max(spaces, key=fit)
    scale = min(1.0, fit(best))
    if scale * frame_w < 320:
        return None
    cv2.moveWindow(win, int(best[0]), int(best[1]))
    return scale


def status_line(tracker, on_court, fps, elapsed):
    parts = [f"[{int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}] {fps:4.1f} fps",
             "court view" if on_court else "PAUSED - not the court view"]
    for side, p in tracker.players.items():
        if p.box is None:
            parts.append(f"{side}: searching")
        else:
            parts.append(f"{side}: tracking" + ("" if np.isnan(p.speed) else f" {p.speed:.0f} km/h"))
    return " | ".join(parts)


class TrackStats:
    __slots__ = ("first_seen", "last_seen", "h", "sample_t", "sample_foot", "score")

    def __init__(self, t, foot, h):
        self.first_seen = self.last_seen = self.sample_t = t
        self.sample_foot, self.h, self.score = foot, h, 0.0


class LivePlayer:
    """One side's player as the match goes: smoothed position, trail, speed, distance."""

    SMOOTH_TAU = 0.1  # s; exponential smoothing of the foot point

    def __init__(self, trail_s):
        self.trail_s = trail_s
        self.tid = None
        self.box = None
        self.raw_foot = self.foot = self.court_pos = None
        self.h = 0.0
        self.last_seen = -1e9
        self.lost = None                 # where the player was when their track disappeared
        self.trail = deque()             # (t, x, y) image; NaN rows break the line
        self.court_trail = deque()       # (t, x, y) metres
        self.recent = deque()            # (t, x, y) metres over the last 0.5 s, for speed
        self.speed = np.nan
        self.distance = 0.0
        self._anchor = None              # last point distance was measured from

    def update(self, det, t, court):
        for q in (self.trail, self.court_trail):
            while q and q[0][0] < t - self.trail_s:
                q.popleft()
        if det is None:
            self.box = None
            if t - self.last_seen > 0.5:
                self.speed, self.court_pos = np.nan, None
            return

        x1, y1, x2, y2 = det[1:5]
        raw, h = np.array([(x1 + x2) / 2, y2], float), float(y2 - y1)
        restart = (self.foot is None or t - self.last_seen > 0.5
                   or np.hypot(*(raw - self.foot)) > 1.5 * max(h, 1.0))
        if restart:
            self.foot = raw.copy()
            self.trail.append((t, np.nan, np.nan))
            self.court_trail.append((t, np.nan, np.nan))
            self.recent.clear()
            self._anchor = None
        else:
            self.foot += (1 - np.exp(-(t - self.last_seen) / self.SMOOTH_TAU)) * (raw - self.foot)
        self.tid, self.box, self.raw_foot, self.h, self.last_seen = int(det[0]), det[1:5].copy(), raw, h, t
        self.trail.append((t, *self.foot))
        if court is None:
            return

        c = court.to_court(self.foot)[0]
        self.court_pos = c
        self.court_trail.append((t, *c))
        self.recent.append((t, *c))
        while self.recent[0][0] < t - 0.5:
            self.recent.popleft()
        t0, *c0 = self.recent[0]
        v = np.hypot(*(c - c0)) / (t - t0) if t - t0 >= 0.25 else np.nan
        self.speed = v * 3.6 if v <= MAX_PLAUSIBLE_SPEED else np.nan

        # Distance from points ~0.2 s apart, so leftover jitter doesn't add up.
        if self._anchor is None or t - self._anchor[0] > 1.0:
            self._anchor = (t, c)
        elif t - self._anchor[0] >= 0.2:
            step = np.hypot(*(c - self._anchor[1]))
            if step / (t - self._anchor[0]) <= MAX_PLAUSIBLE_SPEED:
                self.distance += step
            self._anchor = (t, c)

    def view(self):
        as_arr = lambda q: np.array([p[1:] for p in q]) if q else np.empty((0, 2))
        return dict(box=self.box, trail=as_arr(self.trail), court_pos=self.court_pos,
                    court_trail=as_arr(self.court_trail), speed=self.speed, distance=self.distance)


class LiveTracker:
    """Frame-by-frame version of the player selection.

    Movement scores build up as the match goes on, and each side's player is the
    highest-scoring person there right now. It takes a few seconds of play to
    lock on at the start. When the player's track is lost (occlusion, camera
    cut), a new track that appears near where they were inherits their score,
    so they're picked up again straight away instead of having to earn it back.
    """

    def __init__(self, court, frame_h, args):
        self.court = court
        self.net_y_px = args.net_y * frame_h
        self.min_move = args.min_move
        self.tracks = {}
        self.players = {NEAR: LivePlayer(args.trail), FAR: LivePlayer(args.trail)}

    def update(self, dets, t):
        self._update_scores(dets, t)
        present = {int(tid) for tid in dets[:, 0]}
        usable, near_side = split_sides(dets, self.court, self.net_y_px)
        for side, mask in ((NEAR, near_side), (FAR, ~near_side)):
            p = self.players[side]
            if p.lost is not None and t - p.lost["t"] > 30:
                p.lost = None
            if p.lost is None and p.tid is not None and p.tid not in present:
                st = self.tracks.get(p.tid)
                p.lost = dict(tid=p.tid, t=p.last_seen, foot=p.raw_foot, h=p.h, score=st.score if st else 0.0)

            best, best_score, best_bonus = None, self.min_move, 0.0
            for i in np.flatnonzero(usable & mask):
                st = self.tracks[int(dets[i, 0])]
                bonus = self._inherited(p, st, dets[i], t)
                if st.score + bonus > best_score:
                    best, best_score, best_bonus = i, st.score + bonus, bonus
            if best is not None:
                tid = int(dets[best, 0])
                if best_bonus or (p.lost is not None and tid == p.lost["tid"]):
                    self.tracks[tid].score += best_bonus
                    p.lost = None
            p.update(dets[best] if best is not None else None, t, self.court)

        if len(self.tracks) > 200:
            self.tracks = {k: v for k, v in self.tracks.items() if v.last_seen > t - 30}

    def _update_scores(self, dets, t):
        for tid, x1, y1, x2, y2, _ in dets:
            foot, h = np.array([(x1 + x2) / 2, y2]), float(y2 - y1)
            st = self.tracks.get(int(tid))
            if st is None:
                self.tracks[int(tid)] = TrackStats(t, foot, h)
                continue
            st.last_seen = t
            st.h += 0.1 * (h - st.h)
            if t - st.sample_t >= 0.5:
                step = min(np.hypot(*(foot - st.sample_foot)) / max(st.h, 1.0), 2.0)
                if step > 0.1:
                    st.score += step
                st.sample_t, st.sample_foot = t, foot

    @staticmethod
    def _inherited(p, st, det, t):
        lost = p.lost
        if lost is None or st.first_seen < lost["t"] - 0.2 or t - lost["t"] > 30:
            return 0.0
        foot = np.array([(det[1] + det[3]) / 2, det[4]])
        gate = lost["h"] * min(2 + 4 * (t - lost["t"]), 8)
        return lost["score"] if np.hypot(*(foot - lost["foot"])) <= gate else 0.0

    def reset_distance(self):
        for p in self.players.values():
            p.distance = 0.0

    def view(self):
        return {side: p.view() for side, p in self.players.items()}


class LiveRecorder:
    """Writes the annotated live feed at a steady frame rate, repeating frames
    when tracking runs slower than that so playback runs at real speed."""

    def __init__(self, path, fps, size):
        self.writer = open_video_writer(path, fps, size)
        self.fps, self.size, self.t0, self.written = fps, size, None, 0

    def write(self, frame, t):
        if self.t0 is None:
            self.t0 = t
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size)
        due = int((t - self.t0) * self.fps) + 1 - self.written
        for _ in range(due):
            self.writer.write(frame)
        self.written += max(due, 0)

    def close(self):
        self.writer.release()


LIVE_CSV_HEADER = ["timestamp", "time_s", "player", "track_id", "x1", "y1", "x2", "y2",
                   "foot_x", "foot_y", "court_x_m", "court_y_m", "speed_kmh", "distance_m"]


def live_csv_rows(tracker, t, court):
    now = f"{time.time():.3f}"
    for side, p in tracker.players.items():
        if p.box is None:
            continue
        row = [now, f"{t:.3f}", side, p.tid, *(fmt(v) for v in p.box), fmt(p.foot[0]), fmt(p.foot[1])]
        if court is not None and p.court_pos is not None:
            row += [fmt(p.court_pos[0], 2), fmt(p.court_pos[1], 2), fmt(p.speed), f"{p.distance:.1f}"]
        else:
            row += ["", "", "", ""]
        yield row


def run_live(args):
    region = None
    if args.source == "screen":
        region = parse_region(args.region) if args.region else select_screen_region()
    source = FrameSource(args.source, region, args.start, args.end)
    first = source.read()
    if first is None:
        sys.exit("No frames from the source")
    frame, t = first
    h, w = frame.shape[:2]

    court = setup_court(args, frame)
    view_check = make_view_check(court, [frame], args)
    detect = make_detector(args)
    detect(frame)  # warm-up: the first call loads the rest of PyTorch, so do it before the window opens
    tracker = LiveTracker(court, h, args)
    minimap = MiniMap(w, h) if court is not None else None

    recorder = LiveRecorder(args.output, source.fps, (w, h)) if args.output else None
    csv_file = open(args.csv, "w", newline="") if args.csv else None
    csv_out = csv.writer(csv_file) if csv_file else None
    if csv_out:
        csv_out.writerow(LIVE_CSV_HEADER)
    last_flush = time.monotonic()

    win = "Tennis tracker - live  (q quit, c recalibrate, r reset distance)"
    show_window = not args.no_window
    display_scale = min(1.0, 1400 / w, 850 / h)
    if show_window:
        cv2.namedWindow(win)
        if region is not None:
            placed = place_live_window(win, region, w, h)
            if placed is None:
                show_window = False
                close_window(win)
                print("There's no free space on screen beside the video for the tracker window, and putting it on "
                      "top would make the tracker record itself. Running without a window; make the video player "
                      "smaller (not full screen or theater mode) to see it, or add -o out.mp4 to record the output.")
            else:
                display_scale = placed
        if show_window:
            try:
                cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)  # so it doesn't open hidden behind the browser
            except cv2.error:
                pass

    proc_fps, last_tick = 0.0, time.monotonic()
    started = last_status = time.monotonic()
    paused_since = None
    print("Tracking live. Status updates print here every 3 s. Stop with "
          + ("q in the tracker window or " if show_window else "") + "Ctrl+C.")
    source.start()
    try:
        while True:
            on_court = view_check is None or view_check(frame)
            tracker.update(detect(frame) if on_court else np.empty((0, 6), np.float32), t)

            if on_court:
                annotate(frame, tracker.view(), court, minimap, args.show_court)
            now = time.monotonic()
            proc_fps = 0.9 * proc_fps + 0.1 / max(now - last_tick, 1e-3) if proc_fps else 1 / max(now - last_tick, 1e-3)
            last_tick = now
            status = f"LIVE  {proc_fps:4.1f} fps"
            if not on_court:
                status += "  |  camera is off the court view - paused"
            draw_label(frame, status, (10, 10), (0, 0, 180) if not on_court else (40, 40, 40))

            if now - last_status >= 3:
                print("  " + status_line(tracker, on_court, proc_fps, now - started), flush=True)
                last_status = now
            if on_court:
                paused_since = None
            elif paused_since is None:
                paused_since = now
            elif paused_since > 0 and now - paused_since > 10:
                print("  Still no match for the calibrated court after 10 s. If the camera hasn't cut away, the "
                      "calibration may be off: press c to recalibrate, or restart with --no-cut-detect.", flush=True)
                paused_since = -1.0  # only say it once per pause

            if recorder:
                recorder.write(frame, t)
            if csv_out:
                csv_out.writerows(live_csv_rows(tracker, t, court))
                if now - last_flush > 1.0:
                    csv_file.flush()
                    last_flush = now

            if show_window:
                cv2.imshow(win, cv2.resize(frame, None, fx=display_scale, fy=display_scale)
                           if display_scale < 1 else frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    tracker.reset_distance()
                if key == ord("c"):
                    latest = source.read()
                    if latest is not None:
                        args.court, args.calibrate = None, True
                        new_court = setup_court(args, latest[0])
                        if new_court is not None:
                            court, tracker.court = new_court, new_court
                            view_check = make_view_check(court, [latest[0]], args)
                            minimap = minimap or MiniMap(w, h)

            nxt = source.read()
            if nxt is None:
                break
            frame, t = nxt
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if recorder:
            recorder.close()
        if csv_file:
            csv_file.close()
        if show_window:
            cv2.destroyAllWindows()

    print("\nStopped.")
    if court is not None:
        for side, p in tracker.players.items():
            print(f"  {side.title():5s} player covered {p.distance:.0f} m")
    for label, path in (("Video", args.output), ("CSV", args.csv)):
        if path:
            print(f"  {label}: {path}")


# ---------------------------------------------------------------------- drawing

def draw_label(img, text, org, bg, fg=(255, 255, 255), scale=0.55, thickness=1):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y), (x + tw + 8, y + th + base + 6), bg, -1)
    cv2.putText(img, text, (x + 4, y + th + 3), FONT, scale, fg, thickness, cv2.LINE_AA)


def draw_trail(img, pts, color, max_thickness=4):
    n = len(pts)
    for i in range(1, n):
        a, b = pts[i - 1], pts[i]
        if np.isnan(a[0]) or np.isnan(b[0]):
            continue
        t = max(1, int(round(max_thickness * i / n)))
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, t, cv2.LINE_AA)


class MiniMap:
    """Top-down court in a corner of the frame showing where the players are."""

    def __init__(self, frame_w, frame_h):
        self.margin_x, self.margin_y = 3.0, 5.0
        self.s = frame_h * 0.42 / (COURT_LENGTH + 2 * self.margin_y)  # pixels per metre
        self.w = int((DOUBLES_WIDTH + 2 * self.margin_x) * self.s)
        self.h = int((COURT_LENGTH + 2 * self.margin_y) * self.s)
        self.x0 = frame_w - self.w - 20
        self.y0 = 20
        self.base = np.zeros((self.h, self.w, 3), np.uint8)
        self.base[:] = (70, 110, 50)
        for a, b in Court.lines():
            cv2.line(self.base, self.px(a), self.px(b), (255, 255, 255), 1, cv2.LINE_AA)
        a, b = Court.net()
        cv2.line(self.base, self.px(a), self.px(b), (200, 200, 200), 2, cv2.LINE_AA)

    def px(self, xy):
        return int((xy[0] + self.margin_x) * self.s), int((xy[1] + self.margin_y) * self.s)

    def draw(self, frame, view):
        panel = self.base.copy()
        for side, v in view.items():
            trail = [self.px(q) if not np.isnan(q[0]) else (np.nan, np.nan) for q in v["court_trail"]]
            draw_trail(panel, trail, COLORS[side], max_thickness=2)
            pos = v["court_pos"]
            if pos is not None and not np.isnan(pos[0]):
                cv2.circle(panel, self.px(pos), 5, COLORS[side], -1, cv2.LINE_AA)
                cv2.circle(panel, self.px(pos), 5, (0, 0, 0), 1, cv2.LINE_AA)
        roi = frame[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w]
        cv2.addWeighted(panel, 0.85, roi, 0.15, 0, dst=roi)
        cv2.rectangle(frame, (self.x0, self.y0), (self.x0 + self.w, self.y0 + self.h), (255, 255, 255), 1)


def annotate(frame, view, court, minimap, show_court):
    """Draw boxes, trails, speeds and the mini-map. view: {side: player state} from offline_view or LivePlayer.view."""
    if court is not None and show_court:
        court.draw_on_frame(frame, (200, 200, 200))

    for side, v in view.items():
        color = COLORS[side]
        draw_trail(frame, v["trail"], color)
        if v["box"] is None:
            continue
        x1, y1, x2, y2 = np.asarray(v["box"]).astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{side.title()} player"
        if not np.isnan(v["speed"]):
            label += f"  {v['speed']:.0f} km/h"
        draw_label(frame, label, (x1, max(0, y1 - 24)), color, fg=(0, 0, 0))

    if minimap is not None:
        minimap.draw(frame, view)
        y = minimap.y0 + minimap.h + 8
        for side, v in view.items():
            draw_label(frame, f"{side.title()}: {v['distance']:.0f} m", (minimap.x0, y), COLORS[side], fg=(0, 0, 0))
            y += 26


# ------------------------------------------------------------------------- misc

def fmt(v, d=1):
    return "" if v is None or np.isnan(v) else f"{v:.{d}f}"


def progress(label, i, n, t0):
    if i % 10 and i != n:
        return
    elapsed = time.time() - t0
    rate = i / elapsed if elapsed > 0 else 0.0
    eta = (n - i) / rate if rate else 0.0
    sys.stdout.write(f"\r{label}: {i}/{n} frames  {rate:5.1f} fps  ETA {eta:4.0f}s   ")
    sys.stdout.flush()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Motion-track the players in a tennis match, recorded or live.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("source", help="video file, camera index (0, 1, ...), stream URL, or 'screen'")
    ap.add_argument("--live", action="store_true",
                    help="process a video file frame by frame as if live (cameras, streams and screen always are)")
    ap.add_argument("-o", "--output", type=Path,
                    help="annotated output video (recorded default: <video>_tracked.mp4; live: not saved unless given)")
    ap.add_argument("--csv", type=Path,
                    help="positions CSV (recorded default: <video>_tracks.csv; live: not saved unless given)")
    ap.add_argument("--start", type=float, default=0.0, help="video files: start time in seconds")
    ap.add_argument("--end", type=float, help="video files: end time in seconds")
    ap.add_argument("--track-fps", type=float, default=10.0,
                    help="recorded video: analyse about this many frames per second (every Nth frame); "
                         "0 = every frame")

    court = ap.add_argument_group("court calibration (enables mini-map, distance, speed and cut detection)")
    court.add_argument("--calibrate", action="store_true", help="click the 4 court corners on the first frame")
    court.add_argument("--court", help='corner pixels "x1,y1 x2,y2 x3,y3 x4,y4" in order '
                                       "far-left, far-right, near-right, near-left")
    court.add_argument("--singles-corners", action="store_true",
                       help="the corners given are the singles court, not the doubles court")
    court.add_argument("--show-court", action="store_true", help="draw the calibrated court lines on the video")
    court.add_argument("--no-cut-detect", action="store_true",
                       help="keep tracking even when the picture no longer matches the calibrated court")

    det = ap.add_argument_group("detection")
    det.add_argument("--model", help="Ultralytics model (default: yolo11n.pt)")
    det.add_argument("--imgsz", type=int,
                     help="inference size; larger finds the small far player more reliably but is slower "
                          "(default: 1280 recorded, 960 live)")
    det.add_argument("--conf", type=float, default=0.15, help="detection confidence threshold")
    det.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    det.add_argument("--device", help="cpu, mps, or a CUDA index (default: auto)")

    sel = ap.add_argument_group("player selection")
    sel.add_argument("--net-y", type=float, default=0.45,
                     help="without calibration: net height as a fraction of frame height (near/far split)")
    sel.add_argument("--min-move", type=float, default=3.0,
                     help="minimum movement score (body heights) for a track to count as a player "
                          "(live, or recorded video without a calibrated court)")

    viz = ap.add_argument_group("display")
    viz.add_argument("--trail", type=float, default=1.5, help="motion trail length in seconds")
    viz.add_argument("--show", action="store_true", help="recorded video: show the output while rendering")
    viz.add_argument("--no-video", action="store_true", help="recorded video: only write the CSV, skip the annotated video")
    viz.add_argument("--region", help="live screen capture: 'x,y,width,height' in screen points "
                                      "(default: drag to select)")
    viz.add_argument("--no-window", action="store_true", help="live: don't open a video window (log/record only)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    is_file = Path(args.source).is_file()
    if not is_file and not (args.source.isdigit() or "://" in args.source or args.source == "screen"):
        sys.exit(f"No such file: {args.source}")
    mode = "live" if args.live or not is_file else "offline"
    args.model = args.model or DEFAULTS[mode][0]
    args.imgsz = args.imgsz or DEFAULTS[mode][1]
    if mode == "live":
        print(f"Running in live mode on {args.source} (model {args.model}, size {args.imgsz})")
        run_live(args)
    else:
        print(f"Running in offline mode on {args.source} (model {args.model}, size {args.imgsz})")
        run_offline(args)


if __name__ == "__main__":
    main()
