#!/usr/bin/env python3
"""
track_all.py - run tennis_tracker.py over a whole folder of match videos.

Step 1: save a few frames from every video (unattended; downloads each video once).
  python track_all.py frames
  Saves 10 full-size frames from each match to court_frames.nosync/, so step 2
  never waits for iCloud. Already-done videos are skipped; safe to stop and rerun.

Step 2: calibrate every court in one sitting.
  python track_all.py calibrate
  For each video, earlier calibrations are tried on its frames and the best one
  is nudged into place. A close fit is accepted on its own; otherwise you see
  the frames (with the suggestion drawn, if there is one) and click the four
  court corners. Saved to courts.json as you go, so you can quit (q) and pick
  up later. Without a court, the CSVs only have pixel positions (no metres,
  speed, distance) and broadcast cutaways/replays aren't filtered out.

Step 3: track every video and write one CSV per match into motion_data/.
  python track_all.py run
  Already-finished matches are skipped, so it's safe to stop (Ctrl+C) and rerun.
  If splice_footage.py has found a video's match (match_segments.csv), only the
  match is tracked, not the warm-up or ceremony; --full-video turns that off.
  The tracker analyses about 10 frames a second (tennis_tracker.py --track-fps).

Test on one video first:
  python track_all.py frames --only 001
  python track_all.py calibrate --only 001
  python track_all.py run --only 001 --start 600 --end 900   # 10:00-15:00 of the video

Only the videos the model can use (charted, liquid in-play Kalshi market):
  python track_all.py run --usable-only      # list them first: python worth_tracking.py

Anything after "--" is passed straight to tennis_tracker.py, e.g.
  python track_all.py run -- --model yolo11s.pt     # the larger model (about half as fast)

iCloud: videos that only live in iCloud are downloaded one at a time (the next
one is fetched while the current one is used) and removed from this Mac again
once done, so only a couple of matches take up disk space at once. Videos that
were already downloaded are left alone. --keep-local turns this off.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

import tennis_tracker as tt

HERE = Path(__file__).resolve().parent
DEFAULT_VIDEOS = Path.home() / "Desktop" / "Tennis Matches"
FRAMES_PER_VIDEO = 10
CANDIDATE_FRAMES = 30   # sampled per video; the FRAMES_PER_VIDEO most typical are kept
AUTO_ACCEPT = 0.8    # line fit (overall, and of every single line) at which a reused calibration
                     # is accepted without asking; a good calibration scores ~0.95 and ~1.0
SUGGEST = 0.5        # line fit at which a reused calibration is shown as a starting point


def find_videos(args):
    videos = sorted(args.videos.glob("*.mp4"))
    if args.usable_only:
        import worth_tracking   # Kalshi prices + Match Charting Project: see worth_tracking.py
        keep = worth_tracking.worth_numbers()
        videos = [v for v in videos if v.name[:3] in keep]
    if args.only:
        videos = [v for v in videos if any(v.name.startswith(o) or o in v.stem for o in args.only)]
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        sys.exit(f"No matching .mp4 files in {args.videos}")
    return videos


# ---------------------------------------------------------------------- iCloud

SF_DATALESS = 0x40000000  # st_flags bit: file's contents are in iCloud only


def in_cloud_only(path):
    return bool(getattr(os.stat(path), "st_flags", 0) & SF_DATALESS)


def request_download(path):
    """Ask iCloud to start downloading; returns immediately."""
    if sys.platform == "darwin" and in_cloud_only(path):
        subprocess.run(["brctl", "download", str(path)], capture_output=True)


@contextmanager
def local_copy(path, args, prefetch=None):
    """Make sure `path` is on disk while in use; evict it afterwards if it wasn't before."""
    was_cloud = sys.platform == "darwin" and in_cloud_only(path)
    if was_cloud:
        print(f"Downloading {path.name} from iCloud...", end="", flush=True)
        request_download(path)
        t0 = time.time()
        while in_cloud_only(path):
            if time.time() - t0 > args.download_timeout:
                raise TimeoutError(f"iCloud download of {path.name} took over {args.download_timeout:.0f}s")
            time.sleep(2)
        print(f" done ({time.time() - t0:.0f}s)")
    if prefetch is not None:
        request_download(prefetch)
    try:
        yield
    finally:
        if was_cloud and not args.keep_local:
            subprocess.run(["brctl", "evict", str(path)], capture_output=True)


def load_courts(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save_courts(path, courts):
    path.write_text(json.dumps(courts, indent=1, sort_keys=True))


def load_segments(path):
    """Match start/end per video from splice_footage.py."""
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def match_times(video, segments):
    """(start, end) of the match, only for the exact file splice_footage.py measured
    (a trimmed copy with the same name has a different size)."""
    row = segments.get(video.name)
    if row and row.get("video_bytes") == str(video.stat().st_size):
        return float(row["match_start_s"]), float(row["match_end_s"])
    return None


# ---------------------------------------------------------------------- frames

def save_frames(video, segments, args):
    """Save FRAMES_PER_VIDEO full-size frames from the match, named by their time in seconds.

    Samples CANDIDATE_FRAMES over the match and keeps the ones that look most
    like the others: the main court camera keeps coming back to the same view,
    while close-ups, replays and crowd shots all differ.
    """
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    span = match_times(video, segments) or (0.1 * duration, 0.9 * duration)
    sampled = []
    for t in np.linspace(*span, CANDIDATE_FRAMES + 2)[1:-1]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if ok:
            sampled.append((t, frame))
    cap.release()
    if not sampled:
        raise RuntimeError(f"couldn't read any frames from {video.name}")

    thumbs = np.array([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA)
                       for _, f in sampled], np.float32)
    dist = np.abs(thumbs[:, None] - thumbs[None]).mean(axis=(2, 3))
    typical = np.sort(dist, axis=1)[:, 1:6].mean(axis=1)    # how close its 5 nearest look-alikes are
    keep = sorted(np.argsort(typical)[:FRAMES_PER_VIDEO])

    out = args.frames_dir / video.stem
    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for i in keep:
        t, frame = sampled[i]
        cv2.imwrite(str(partial / f"{t:07.1f}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    shutil.rmtree(out, ignore_errors=True)
    partial.rename(out)
    return len(keep)


def load_saved_frames(video, args):
    """[(label, image)] of the frames saved for this video, or [] if there are none."""
    folder = args.frames_dir / video.stem
    if not folder.is_dir():
        return []
    return [(f"{float(p.stem) / 60:.1f} min", cv2.imread(str(p))) for p in sorted(folder.glob("*.jpg"))]


def extract(args):
    segments = load_segments(args.segments)
    todo = [v for v in find_videos(args) if args.redo or not (args.frames_dir / v.stem).is_dir()]
    print(f"{len(todo)} videos to save frames from -> {args.frames_dir}")
    failures = []
    for i, video in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {video.name}", flush=True)
        try:
            with local_copy(video, args, prefetch=todo[i] if i < len(todo) else None):
                print(f"  saved {save_frames(video, segments, args)} frames", flush=True)
        except (TimeoutError, RuntimeError) as e:
            print(f"  failed: {e}", flush=True)
            failures.append(video.name)
        except KeyboardInterrupt:
            print("\nStopped. Rerun the same command to continue where you left off.")
            break
    if failures:
        print(f"\n{len(failures)} failed (rerun to retry): " + ", ".join(failures))


# ------------------------------------------------------------------- calibrate

def suggest(frames, courts, singles):
    """Best earlier calibration for these frames, moved into place:
    (line fit, worst single line's fit, points, frame index)."""
    maps = [tt.LineMap(img, reach=6) for _, img in frames]
    tried = []
    for text in {v for v in courts.values() if v}:
        pts = tt.parse_court_points(text)
        tried += [(m.fit(pts, singles), k, pts) for k, m in enumerate(maps)]
    tried.sort(key=lambda c: -c[0])
    best = (0.0, 0.0, None, 0)
    for _, k, pts in tried[:3]:
        pts, fit, worst = tt.fit_court(pts, frames[k][1], singles)
        if fit > best[0]:
            best = (fit, worst, pts, k)
    return best


def calibrate_ui(win, name, frames, k, pts, note, singles):
    """Show a video's saved frames and let the user place the four corners.
    Returns (points, frame index), None for no court, or "quit"."""
    pts = list(pts or [])
    h, w = frames[0][1].shape[:2]
    scale = min(1.0, 1400 / w, 850 / h)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))

    cv2.setMouseCallback(win, on_mouse)
    kind = "singles" if singles else "doubles"
    while True:
        label, frame = frames[k]
        disp = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
        if len(pts) == 4:
            court = tt.Court(pts, singles)
            for a, b in court.lines() + [court.net()]:
                pa, pb = (court.to_image([a, b]) * scale).astype(int)
                cv2.line(disp, tuple(pa), tuple(pb), (0, 255, 255), 1, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts):
            p = (int(x * scale), int(y * scale))
            cv2.circle(disp, p, 5, (0, 0, 255), -1)
            cv2.putText(disp, tt.CORNER_NAMES[i], (p[0] + 8, p[1] - 8), tt.FONT, 0.55, (0, 0, 255), 2)
        if len(pts) < 4:
            msg = f"Click the {tt.CORNER_NAMES[len(pts)]} corner of the {kind} court"
        else:
            msg = "Yellow lines should sit on the court lines: Enter = accept"
        tt.draw_label(disp, f"{name}   frame {k + 1}/{len(frames)} @ {label}   {note}", (10, 10), (40, 40, 40), scale=0.5)
        tt.draw_label(disp, msg + "   n/p = next/prev frame   u = undo   r = start over   s = no court   q = quit",
                      (10, 36), (40, 40, 40), scale=0.5)
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(pts) == 4:
            return pts, k
        if key == ord("n"):
            k = (k + 1) % len(frames)
        elif key == ord("p"):
            k = (k - 1) % len(frames)
        elif key == ord("u") and pts:
            pts.pop()
        elif key == ord("r"):
            pts.clear()
        elif key == ord("s"):
            return None
        elif key == ord("q"):
            return "quit"


def calibrate(args):
    courts = load_courts(args.courts)
    segments = load_segments(args.segments)
    todo = [v for v in find_videos(args) if args.redo or v.name not in courts]
    print(f"{len(todo)} videos to calibrate ({len(courts)} already in {args.courts.name})")
    singles = args.singles_corners
    win = "Calibrate court"
    window_open = False
    try:
        for i, video in enumerate(todo, 1):
            head = f"[{i}/{len(todo)}] {video.name}"
            frames = load_saved_frames(video, args)
            if not frames:
                print(f"{head}: no saved frames, reading them from the video", flush=True)
                try:
                    with local_copy(video, args):
                        save_frames(video, segments, args)
                except (TimeoutError, RuntimeError) as e:
                    print(f"  {e}; skipping for now")
                    continue
                frames = load_saved_frames(video, args)

            fit, worst, pts, k = suggest(frames, courts, singles)
            if fit >= AUTO_ACCEPT and worst >= AUTO_ACCEPT and not args.confirm_all:
                courts[video.name] = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
                save_courts(args.courts, courts)
                print(f"{head}: reused an earlier calibration (line fit {fit:.2f}, worst line {worst:.2f})", flush=True)
                continue

            if fit >= SUGGEST:
                note = f"suggested from an earlier video (line fit {fit:.2f}, worst line {worst:.2f})"
            else:
                note, pts, k = "no earlier calibration fits", None, 0
            if not window_open:
                cv2.namedWindow(win)
                window_open = True
            result = calibrate_ui(win, video.name, frames, k, pts, note, singles)
            if result == "quit":
                break
            if result is None:
                courts[video.name] = None
                print(f"{head}: no court")
            else:
                pts, k = result
                pts, fit, worst = tt.refine_corners(pts, frames[k][1], singles)
                courts[video.name] = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
                warn = "" if fit >= AUTO_ACCEPT and worst >= AUTO_ACCEPT else \
                    "  <- lines don't all match; check it with --redo --only"
                print(f"{head}: calibrated (line fit {fit:.2f}, worst line {worst:.2f}){warn}", flush=True)
            save_courts(args.courts, courts)
    finally:
        if window_open:
            tt.close_window(win)
    done = sum(1 for v in courts.values() if v)
    print(f"Saved {args.courts}: {done} calibrated, {len(courts) - done} without a court")


# ------------------------------------------------------------------------- run

def run(args):
    courts = load_courts(args.courts)
    segments = {} if args.full_video else load_segments(args.segments)
    args.out.mkdir(parents=True, exist_ok=True)
    videos = find_videos(args)
    todo = [v for v in videos if not (args.out / f"{v.stem}_tracks.csv").exists()]
    print(f"{len(todo)} of {len(videos)} videos left to track -> {args.out}")

    failures = []
    t0 = time.time()
    for i, video in enumerate(todo, 1):
        final = args.out / f"{video.stem}_tracks.csv"
        partial = args.out / f"{video.stem}_tracks.partial.csv"
        cmd = [sys.executable, str(HERE / "tennis_tracker.py"), str(video),
               "--no-video", "--csv", str(partial)]
        if courts.get(video.name):
            cmd += ["--court", courts[video.name]]
            if args.singles_corners:
                cmd.append("--singles-corners")
        start, end = args.start, args.end
        match = match_times(video, segments) if not args.start and args.end is None else None
        if match:
            start, end = match
        if start:
            cmd += ["--start", str(start)]
        if end is not None:
            cmd += ["--end", str(end)]
        cmd += args.extra

        span = f", match only {start / 60:.1f}-{end / 60:.1f} min" if match else ""
        print(f"\n=== [{i}/{len(todo)}] {video.name}  "
              f"({'court' if courts.get(video.name) else 'no court'}{span}, {(time.time() - t0) / 3600:.1f} h elapsed)")
        try:
            with local_copy(video, args, prefetch=todo[i] if i < len(todo) else None):
                ok = subprocess.run(cmd, cwd=HERE).returncode == 0
        except TimeoutError as e:
            print(f"\n{e}")
            ok = False
        except KeyboardInterrupt:
            partial.unlink(missing_ok=True)
            print("\nStopped. Rerun the same command to continue where you left off.")
            break
        if ok and partial.exists():
            partial.rename(final)
        else:
            partial.unlink(missing_ok=True)
            failures.append(video.name)

    if failures:
        log = args.out / "failures.txt"
        log.write_text("\n".join(failures) + "\n")
        print(f"\n{len(failures)} failed, listed in {log}")


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        extra = argv[argv.index("--") + 1:]
        argv = argv[:argv.index("--")]

    ap = argparse.ArgumentParser(description="Run tennis_tracker.py over a folder of match videos.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("step", choices=["frames", "calibrate", "run"])
    ap.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS, help="folder of .mp4 match videos")
    ap.add_argument("--out", type=Path, default=HERE / "motion_data", help="folder for the CSVs")
    ap.add_argument("--courts", type=Path, default=HERE / "courts.json", help="saved court corners")
    ap.add_argument("--frames-dir", type=Path, default=HERE / "court_frames.nosync",
                    help="saved frames for calibrating (.nosync: iCloud leaves it alone)")
    ap.add_argument("--only", nargs="+", help="only videos whose name starts with / contains these (e.g. 001 Alcaraz)")
    ap.add_argument("--limit", type=int, help="only the first N videos")
    ap.add_argument("--usable-only", action="store_true",
                    help="only videos build_dataset.py could use (charted, liquid in-play market; "
                         "see worth_tracking.py)")
    ap.add_argument("--keep-local", action="store_true",
                    help="don't remove iCloud videos from this Mac after use")
    ap.add_argument("--download-timeout", type=float, default=1800, help="seconds to wait for one iCloud download")
    ap.add_argument("--singles-corners", action="store_true", help="you click singles corners instead of doubles")
    ap.add_argument("--redo", action="store_true", help="frames/calibrate: redo videos that are already done")
    ap.add_argument("--confirm-all", action="store_true",
                    help="calibrate: ask about every video, even when an earlier calibration fits well")
    ap.add_argument("--start", type=float, default=0.0, help="run: start time in seconds")
    ap.add_argument("--end", type=float, help="run: end time in seconds (handy for a quick test)")
    ap.add_argument("--segments", type=Path, default=HERE / "match_segments.csv",
                    help="match start/end times from splice_footage.py")
    ap.add_argument("--full-video", action="store_true", help="run: track the whole video, not just the match")
    args = ap.parse_args(argv)
    args.extra = extra

    {"frames": extract, "calibrate": calibrate, "run": run}[args.step](args)


if __name__ == "__main__":
    main()
