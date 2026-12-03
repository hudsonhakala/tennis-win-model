#!/usr/bin/env python3
"""
splice_footage.py - find where the match itself starts and ends in full-match videos.

Most uploads open with walk-ons, the coin toss and the warm-up, and close with
handshakes and interviews. This finds the match inside every video, saves the
times to match_segments.csv (track_all.py then tracks only that part), and with
--cut also writes trimmed copies.

How the match is found
  1. Decode only the keyframes (one every ~4-5 s) as small edge maps.
  2. Find the score box: the one thing that stays put when the camera cuts away
     (court lines and crowd don't) but isn't on screen all the time (logos are).
  3. Check every keyframe for the score box.
  4. The match runs from the first to the last 2-minute stretch with the box on
     most of the time. Every frame around both ends is then decoded to place
     them to ~0.25 s, and a margin is added (some broadcasts only show the box
     after the first point).
  5. Fallback: when the score box can't be trusted, listen to the umpire with
     Whisper ("... to serve. Ready? Play.", score calls, "game, set and match",
     "two sets to one").

Usage
  python splice_footage.py                     # every video in ~/Desktop/Tennis Matches
  python splice_footage.py --only 194 459      # just these (number or part of the name)
  python splice_footage.py --redo              # find again for videos already in the CSV
  python splice_footage.py --audio always      # also listen to the umpire to check every video
  python splice_footage.py --only 194 --mark   # drag a box around the score yourself
  python splice_footage.py --cut               # also write trimmed copies (needs disk space)

Checking the results
  Every video gets a picture in splice_review/: a timeline of when the score box
  was on screen, plus frames around the chosen start and end. Rows the script
  isn't sure about have status "check" in match_segments.csv. To fix one by hand,
  edit its match_start_s / match_end_s (seconds) and set status to "manual";
  --redo never overwrites manual rows.

iCloud: videos that only live in iCloud are downloaded one at a time and removed
from this Mac again afterwards (--keep-local turns that off). Videos already on
the Mac are done first.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def quiet_stderr():
    """Hide C-level stderr output for a moment.

    PyAV and OpenCV each ship their own copy of FFmpeg's camera-capture library,
    and macOS prints a warning about the duplicate when both load. It's harmless
    here because nothing in this script captures from a camera.
    """
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        yield
        return
    sys.stderr.flush()
    saved = os.dup(fd)
    try:
        with open(os.devnull, "w") as null:
            os.dup2(null.fileno(), fd)
            yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)


with quiet_stderr():
    import av
    import cv2

HERE = Path(__file__).resolve().parent
DEFAULT_VIDEOS = Path.home() / "Desktop" / "Tennis Matches"
SEGMENTS_CSV = HERE / "match_segments.csv"
SCOREBOARDS = HERE / "scoreboards.json"
REVIEW_DIR = HERE / "splice_review"
MATCHES_CSV = HERE / "tennis_kalshi_matches.csv"
DEFAULT_CUT_DIR = Path.home() / "Movies" / "Tennis Match Only"

# Tuning. These were measured on the local US Open, AO, Roland-Garros, WTA and Tennis TV videos.
SCAN_WIDTH = 640                 # keyframes are shrunk to this width; score-box text stays readable
CANNY_LOW, CANNY_HIGH = 50, 150  # fixed edge thresholds, so the box gives the same edges on any background
CUT_SHARE = 0.25                 # neighbouring keyframes sharing fewer edges than this have a camera cut between
SURVIVE = 0.5                    # pixels that are edges on both sides of half the cuts belong to an overlay
MIN_BOX_EDGES = 60               # smaller overlays are ignored
ON_SCORE = 0.5                   # the box is on when this share of its fixed edges is present (x its usual level)
MIN_LEVEL = 0.5                  # weaker matches than this aren't the score box
SUSTAIN_WINDOW = 120             # the match runs from the first to the last 2-minute stretch...
SUSTAIN_SHARE = 0.5              # ...with the box on at least half the time
REFINE_FPS = 4                   # frames per second checked around each end
PAD_START, PAD_END = 30, 5       # seconds kept before the box first appears / after it goes for good
MIN_MATCH_MIN = 15               # shorter "matches" aren't trusted
SPARSE_KEYFRAMES = 15            # keyframes further apart than this: sample a frame every 5 s instead
AUDIO_HEAD, AUDIO_TAIL, AUDIO_NEAR = 30 * 60, 25 * 60, 5 * 60  # seconds of audio searched


def hms(seconds):
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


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
        print("  downloading from iCloud...", end="", flush=True)
        request_download(path)
        t0 = time.time()
        while in_cloud_only(path):
            if time.time() - t0 > args.download_timeout:
                raise TimeoutError(f"iCloud download took over {args.download_timeout:.0f}s")
            time.sleep(2)
        print(f" done ({time.time() - t0:.0f}s)")
    if prefetch is not None:
        request_download(prefetch)
    try:
        yield
    finally:
        if was_cloud and not args.keep_local:
            subprocess.run(["brctl", "evict", str(path)], capture_output=True)


# ---------------------------------------------------------------------- Decode Keyframes

def stream_start(stream):
    return float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0


def scan_size(stream, width=SCAN_WIDTH):
    """640 wide; height from the aspect ratio, rounded to an even number."""
    height = round(width * stream.height / stream.width / 2) * 2
    return width, height


def edge_map(frame, size):
    """One decoded frame -> packed edge bits, shape (height, width / 8)."""
    w, h = size
    # shrink and convert to grayscale inside FFmpeg, then hand it to NumPy
    gray = frame.reformat(width=w, height=h, format="gray", interpolation="AREA").to_ndarray()
    # light blur against compression blocks, then edges with fixed thresholds
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    # 8 pixels per byte, packed along each row so a box can be sliced out later
    return np.packbits(edges > 0, axis=1)


def unpack_box(packed, box):
    """Unpack only the area box = (x, y, w, h) from one or many packed edge maps."""
    x, y, w, h = box
    b0, b1 = x // 8, -(-(x + w) // 8)
    bits = np.unpackbits(packed[..., y:y + h, b0:b1], axis=-1)
    return bits[..., x - 8 * b0: x - 8 * b0 + w]


def decode(path, keyframes_only=True, every=5.0):
    """Times (seconds from 0:00) and packed edge maps of every keyframe.

    If the file has very few keyframes, every frame is decoded instead and one
    is kept every `every` seconds (much slower). Also returns a note if the
    file stopped decoding partway (e.g. an incomplete download).
    """
    times, maps, note = [], [], ""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"
        stream.thread_type = "AUTO"
        size = scan_size(stream)
        start = stream_start(stream)
        next_t = 0.0
        try:
            for frame in container.decode(stream):
                if frame.time is None:
                    continue
                t = frame.time - start
                if not keyframes_only:
                    if t < next_t:
                        continue
                    next_t = t + every
                times.append(t)
                maps.append(edge_map(frame, size))
        except av.error.FFmpegError as e:
            note = f"video stopped decoding at {hms(times[-1]) if times else '0:00:00'} ({e})"
    if len(times) < 10:
        raise RuntimeError(note or "too few frames could be decoded")
    times = np.array(times)
    if keyframes_only and np.median(np.diff(times)) > SPARSE_KEYFRAMES:
        return decode(path, keyframes_only=False, every=every)
    return times, np.stack(maps), note


def video_info(path):
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        if c.duration:
            duration = c.duration / av.time_base
        else:
            duration = float(v.duration * v.time_base)
        return {"duration": duration, "width": v.width, "height": v.height, "has_audio": bool(c.streams.audio)}


def frames_between(path, start, end, every):
    """Decode every frame from `start` to `end` seconds; yield (time, frame) about every `every` s."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        t0 = stream_start(stream)
        container.seek(max(int((start + t0) / stream.time_base), 0), stream=stream)
        next_t = start
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - t0
            if t > end:
                break
            if t + 1e-6 >= next_t:
                yield t, frame
                next_t = t + every


def grab(path, t, size=None):
    """One BGR picture at time t (resized to `size` if given), or None past the end."""
    for _, frame in frames_between(path, t, t + 2, 1.0):
        if size:
            return frame.to_ndarray(format="bgr24", width=size[0], height=size[1])
        return frame.to_ndarray(format="bgr24")
    return None


# ---------------------------------------------------------------------- Find the score box
# Boxes are (x, y, w, h) on the 640-wide scan frame.

def tolerant(crops):
    """Allow edges to be 1 px off: OR over each pixel's 3x3 neighbourhood, for all frames at once."""
    h, w = crops.shape[-2:]
    padded = np.pad(crops, [(0, 0)] * (crops.ndim - 2) + [(1, 1), (1, 1)])
    out = np.zeros_like(crops)
    for dy in range(3):
        for dx in range(3):
            out |= padded[..., dy:dy + h, dx:dx + w]
    return out


def presence(maps, box, mask, penalize=True):
    """How strongly each frame shows the box: the share of its fixed edges present, minus
    twice the edge density in the box's empty parts.

    The penalty stops busy textures from counting: filming through the net or into
    the crowd puts an edge next to every pixel of the box's outline, but a real score
    box also has flat, empty space between its letters and lines.
    """
    raw = unpack_box(maps, box)
    hits = (tolerant(raw) & mask).sum((-2, -1)) / max(int(mask.sum()), 1)
    if not penalize:
        return hits
    empty = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    clutter = (raw & empty).sum((-2, -1)) / max(int(empty.sum()), 1)
    return np.clip(hits - 2 * clutter, 0, 1)


def middle(times):
    """The middle half of the video: match play in practically every upload."""
    return (times > 0.25 * times[-1]) & (times < 0.75 * times[-1])


def clamp_box(box, height):
    x, y, w, h = (int(round(v)) for v in box)
    x, y = min(max(x, 0), SCAN_WIDTH - 8), min(max(y, 0), height - 4)
    return x, y, max(min(w, SCAN_WIDTH - x), 8), max(min(h, height - y), 4)


def survive_map(times, maps):
    """For every pixel: how often it's an edge on both sides of a camera cut (middle half only).

    Court lines, boards and crowd change at a cut; overlays (score box, logos) don't.
    """
    counts = np.bitwise_count(maps).sum((1, 2))
    shared = np.bitwise_count(maps[1:] & maps[:-1]).sum((1, 2))
    share = shared / np.maximum(np.minimum(counts[1:], counts[:-1]), 1)
    mid = middle(times)
    pairs = np.nonzero(mid[:-1] & mid[1:] & (share < CUT_SHARE))[0]
    total = np.zeros((maps.shape[1], maps.shape[2] * 8), np.float32)
    for i in range(0, len(pairs), 200):
        j = pairs[i:i + 200]
        total += np.unpackbits(maps[j] & maps[j + 1], axis=2).sum(0)
    return total[:, :SCAN_WIDTH] / max(len(pairs), 1)


def find_box(times, maps):
    """The score box: an overlay that survives cuts but isn't on screen all the time.

    Returns (box, overlay mask inside it) or None.
    """
    overlay = survive_map(times, maps) >= SURVIVE
    # thicken so the letters, rows and cells of one graphic join into one blob
    blobs = cv2.dilate(overlay.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (31, 11)))
    count, labels = cv2.connectedComponents(blobs)

    def crop(box):
        x, y, w, h = box
        return overlay[y:y + h, x:x + w]

    def on_of(box):
        # plain edge share here: the clutter penalty would also switch small logos "off" on busy
        # backgrounds and make them look like they come and go like the score box
        return presence(maps, box, crop(box), penalize=False) >= ON_SCORE

    parts = []
    for c in range(1, count):
        ys, xs = np.nonzero((labels == c) & overlay)
        if len(xs) >= MIN_BOX_EDGES // 2:
            x0, y0 = max(xs.min() - 2, 0), max(ys.min() - 2, 0)
            x1, y1 = min(xs.max() + 3, SCAN_WIDTH), min(ys.max() + 3, overlay.shape[0])
            box = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
            parts.append((box, on_of(box)))

    # a score box with short names can come out as two pieces (names | scores): join pieces
    # that sit side by side and switch on and off together
    def side_by_side(a, b):
        overlap = a[1] < b[1] + b[3] and b[1] < a[1] + a[3]
        gap = max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]))
        return overlap and gap <= 100

    merged = True
    while merged:
        merged = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                (a, on_a), (b, on_b) = parts[i], parts[j]
                if side_by_side(a, b) and (on_a == on_b).mean() >= 0.95:
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    box = (x0, y0, x1 - x0, y1 - y0)
                    parts[j] = (box, on_of(box))
                    del parts[i]
                    merged = True
                    break
            if merged:
                break

    # logos are on screen ~96-100% of the time, the score box ~70-90%: rank by edges x time off screen
    best, best_score = None, 0.0
    for box, on in parts:
        edges, share = int(crop(box).sum()), float(on.mean())
        if edges >= MIN_BOX_EDGES and 0.3 <= share <= 0.97 and edges * (1 - share) > best_score:
            best, best_score = box, edges * (1 - share)
    return (best, crop(best)) if best else None


def learn_mask(times, maps, box, start_mask=None):
    """The box's edges that never change (border, names) in this video; the digits drop out.

    Starts from `start_mask` (or the edges present in most of the middle half),
    finds the frames where the box is on, and keeps the pixels that are edges in
    at least 70% of them.
    """
    raw = unpack_box(maps, box)
    if start_mask is None:
        freq = raw[middle(times)].mean(0)
        start_mask = freq >= 0.5
        if start_mask.sum() < MIN_BOX_EDGES:
            start_mask = freq >= 0.3
    if start_mask.sum() < MIN_BOX_EDGES // 2:
        return None
    on = presence(maps, box, start_mask) >= ON_SCORE
    if on.sum() < 10:
        return None
    mask = raw[on].mean(0) >= 0.7
    return mask if mask.sum() >= MIN_BOX_EDGES // 2 else start_mask


def check_box(times, maps, box, start_mask=None):
    """Learn the box's mask and timeline; None if it doesn't look like a score box in this video."""
    box = clamp_box(box, maps.shape[1])
    if start_mask is not None and start_mask.shape != (box[3], box[2]):
        start_mask = None
    mask = learn_mask(times, maps, box, start_mask)
    if mask is None:
        return None
    score = presence(maps, box, mask)
    level = float(np.percentile(score, 90))
    if level < MIN_LEVEL:
        return None
    on = score >= ON_SCORE * level
    if on[middle(times)].mean() < 0.3:
        return None
    return {"box": box, "mask": mask, "on": on, "level": level}


def load_scoreboards():
    if SCOREBOARDS.exists():
        return json.loads(SCOREBOARDS.read_text())
    return {"note": "boxes are x, y, w, h on a 640-wide copy of the frame", "channels": {}, "videos": {}}


def save_scoreboards(boards):
    SCOREBOARDS.write_text(json.dumps(boards, indent=1, sort_keys=True))


def overlap_share(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(x1 - x0, 0) * max(y1 - y0, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def remember_box(boards, channel, box):
    saved = boards["channels"].setdefault(channel, [])
    if not any(overlap_share(box, s) > 0.7 for s in saved):
        saved.append(list(box))


def pick_box(video, times, maps, boards, channel, args, notes):
    """Try, in order: --box, a box marked by hand, finding it, then boxes saved from the same channel."""
    tries = []
    if args.box_scan:
        tries.append(("--box", args.box_scan))
    if video.name in boards["videos"]:
        tries.append(("hand-marked", boards["videos"][video.name]))
    for label, box in tries:
        found = check_box(times, maps, box)
        if found:
            found["source"] = label
            return found
        notes.append(f"{label} box doesn't show a score box")

    found = find_box(times, maps)
    if found:
        result = check_box(times, maps, found[0], found[1])
        if result:
            result["source"] = "found"
            remember_box(boards, channel, result["box"])
            return result

    name = channel.rsplit("_", 1)[0]
    others = [k for k in boards["channels"] if k != channel and k.rsplit("_", 1)[0] == name]
    for key in [channel] + others:
        for box in boards["channels"].get(key, []):
            result = check_box(times, maps, box)
            if result:
                result["source"] = f"saved for {key}"
                return result
    return None


# ---------------------------------------------------------------------- Match start and end from the box

def sustained(times, on):
    """First and last keyframe where the box is on and stays on for most of the next / previous 2 minutes."""
    cs = np.concatenate([[0], np.cumsum(on)])

    def share(a, b):
        i, j = np.searchsorted(times, a), np.searchsorted(times, b, side="right")
        return (cs[j] - cs[i]) / max(j - i, 1)

    idx = np.nonzero(on)[0]
    first = next((i for i in idx if share(times[i], times[i] + SUSTAIN_WINDOW) >= SUSTAIN_SHARE), None)
    last = next((i for i in idx[::-1] if share(times[i] - SUSTAIN_WINDOW, times[i]) >= SUSTAIN_SHARE), None)
    return first, last


def refine(video, sb, size, a, b, want_first):
    """Check every frame between keyframe times a and b; first (or last) time the box is on."""
    hits = []
    for t, frame in frames_between(video, a, b, 1 / REFINE_FPS):
        packed = edge_map(frame, size)[None]
        if presence(packed, sb["box"], sb["mask"])[0] >= ON_SCORE * sb["level"]:
            hits.append(t)
    if not hits:
        return None
    return hits[0] if want_first else hits[-1]


def box_span(video, times, sb, duration, size):
    """When the score box says the match starts and ends, and whether each end can be trusted."""
    on = sb["on"]
    first, last = sustained(times, on)
    if first is None:
        return None
    if first == 0:
        start = 0.0
    else:
        start = refine(video, sb, size, times[first - 1], times[first], True) or float(times[first])
    if last == len(times) - 1:
        end = duration
    else:
        end = refine(video, sb, size, times[last], times[last + 1], False) or float(times[last])

    span = {"start": start, "end": end, "start_ok": True, "end_ok": True, "why": []}
    if on[first:last + 1].mean() < 0.5:
        span["why"].append("score box patchy")
        span["start_ok"] = span["end_ok"] = False
    if end - start < MIN_MATCH_MIN * 60 < duration * 0.66:
        span["why"].append(f"only {(end - start) / 60:.0f} min with the score box")
        span["start_ok"] = span["end_ok"] = False
    if start > duration / 2:
        span["why"].append("score box first appears after half-way")
        span["start_ok"] = False
    if end < duration / 2:
        span["why"].append("score box gone before half-way")
        span["end_ok"] = False
    return span


# ---------------------------------------------------------------------- Audio fallback: the umpire

# Whisper often hears the umpire's "love" as "long" or "log" and "forty" as "14"
FIRST = r"(?:love|long|log|fifteen|15|thirty|30|forty|40|14)"
SECOND = r"(?:all|love|long|log|fifteen|15|thirty|30|forty|40|14|0)"
SCORE_CALL = re.compile(rf"\b{FIRST} {SECOND}\b|\bdeuce\b|\badvantage\b|\bgames? to\b")
READY = re.compile(r"\bready\b|\bto serve\b|\bfirst set\b")
PLAY = re.compile(r"\bplay(?:ing)?\b")
# "game, set and match" often comes out as "and set at match"; "set and match point" is commentary
FINAL_STRONG = re.compile(r"\bset (?:and |at |an )?match\b(?! point)|\bgame and match\b")
FINAL_WEAK = re.compile(r"\b(?:two|three|2|3) sets? to (?:love|one|two|nil|0|1|2)\b")

_whisper = {}


def whisper(model_name):
    if model_name not in _whisper:
        from faster_whisper import WhisperModel
        print(f"  loading Whisper model {model_name}...", flush=True)
        _whisper[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
    return _whisper[model_name]


def load_audio(path, start, end, rate=16000):
    """Mono 16 kHz audio from `start` to `end` seconds."""
    chunks, first = [], None
    with av.open(str(path)) as c:
        stream = c.streams.audio[0]
        t0 = stream_start(stream)
        c.seek(max(int((start + t0 - 1) / stream.time_base), 0), stream=stream)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        for frame in c.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - t0
            if t + frame.samples / frame.sample_rate < start:
                continue
            if t > end:
                break
            for out in resampler.resample(frame):
                if first is None:
                    first = t
                chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, np.float32)
    audio = np.concatenate(chunks)
    skip = max(int(round((start - first) * rate)), 0)
    return audio[skip: skip + int((end - start) * rate)]


def normalize(text):
    text = " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())
    return re.sub(r"\b(15|30|40)(15|30|40|0)\b", r"\1 \2", text)  # "1530" -> "15 30"


def transcribe(video, start, end, model_name):
    """Lines Whisper hears between start and end: (start_s, end_s, normalized text)."""
    audio = load_audio(video, start, end)
    if len(audio) < 16000:
        return []
    # Whisper's speech filter throws away the umpire's short calls in crowd noise, so it's off;
    # greedy decoding without retries is ~25x faster on noisy audio
    segments, _ = whisper(model_name).transcribe(
        audio, language="en", beam_size=1, temperature=0.0, vad_filter=False,
        condition_on_previous_text=False)
    lines, last_heard = [], {}
    for s in segments:
        text, t = normalize(s.text), start + s.start
        # Whisper sometimes gets stuck repeating a line (or two in turn) every second or two;
        # a real call repeats much less often than that
        if text and t - last_heard.get(text, -1e9) > 15:
            lines.append((t, start + s.end, text))
        if text:
            last_heard[text] = t
    return lines


def first_score_run(lines):
    """Time of the first score call that starts a run of 3+ calls within 4 minutes."""
    calls = [(t, text) for t, _, text in lines if SCORE_CALL.search(text)]
    for i, (t, _) in enumerate(calls):
        run = [text for u, text in calls[i:] if u <= t + 240]
        if len(run) >= 3 and len(set(run)) >= 2:
            return t
    return None


def audio_start(lines):
    run = first_score_run(lines)
    def short(text):  # the umpire's calls are a few words; commentary comes in long sentences
        return len(text.split()) <= 8

    for t, _, text in lines:
        # "Learner Tien to serve. Ready? ... Play." comes just before the first serve
        if (short(text) and PLAY.search(text)
                and any(short(x) and READY.search(x) for u, _, x in lines if t - 20 <= u <= t)):
            if run is None or t <= run <= t + 600:
                return max(t - 3, 0.0), "umpire: ready, play"
    if run is not None:
        return max(run - 40, 0.0), "umpire's first score calls"
    return None, None


def audio_end(lines):
    strong = [t1 for _, t1, text in lines if FINAL_STRONG.search(text)]
    if strong:
        return strong[-1] + 3, "umpire: game, set and match"
    weak = [t1 for _, t1, text in lines if FINAL_WEAK.search(text)]
    if weak:
        return weak[-1] + 3, "umpire: sets to"
    calls = [t1 for _, t1, text in lines if SCORE_CALL.search(text)]
    if calls:
        return calls[-1] + 30, "umpire's last score call"
    return None, None


SURE_AUDIO = {"umpire: ready, play", "umpire: game, set and match", "umpire: sets to"}


# ---------------------------------------------------------------------- One video

def load_match_info():
    """Row number -> row of tennis_kalshi_matches.csv (videos are named NNN_..., NNN = row number)."""
    if not MATCHES_CSV.exists():
        return {}
    with open(MATCHES_CSV, newline="") as f:
        return {i: row for i, row in enumerate(csv.DictReader(f), 1)}


def splice_one(video, args, boards, matches):
    info = video_info(video)
    duration = info["duration"]
    number = re.match(r"(\d+)_", video.name)
    meta = matches.get(int(number.group(1)), {}) if number else {}
    channel = f"{meta.get('channel') or 'unknown'}_{meta.get('year', '')}"
    notes, unsure = [], []

    times, maps, decode_note = decode(video)
    if decode_note:
        notes.append(decode_note)
    size = (SCAN_WIDTH, maps.shape[1])

    sb = pick_box(video, times, maps, boards, channel, args, notes)
    span = box_span(video, times, sb, duration, size) if sb else None
    if sb is None:
        notes.append("no score box found")
    elif span is None:
        notes.append("score box never on for long")
    else:
        notes += span["why"]
    box_start_ok = bool(span and span["start_ok"])
    box_end_ok = bool(span and span["end_ok"])

    # ---- the umpire, when the score box can't be trusted (or always, with --audio always)
    a_start = a_end = None
    listen_start = args.audio == "always" or (args.audio == "auto" and not box_start_ok)
    listen_end = args.audio == "always" or (args.audio == "auto" and not box_end_ok)
    if (listen_start or listen_end) and not info["has_audio"]:
        notes.append("no audio track")
    elif listen_start or listen_end:
        if listen_start:
            if box_start_ok:
                window = (max(span["start"] - AUDIO_NEAR, 0), min(span["start"] + 120, duration))
            else:
                window = (0.0, min(AUDIO_HEAD, duration))
            print(f"  listening for the umpire {hms(window[0])}-{hms(window[1])}...", flush=True)
            a_start = audio_start(transcribe(video, *window, args.whisper_model))
        if listen_end:
            if box_end_ok:
                window = (max(span["end"] - 120, 0), min(span["end"] + AUDIO_NEAR, duration))
            else:
                window = (max(duration - AUDIO_TAIL, 0), duration)
            print(f"  listening for the umpire {hms(window[0])}-{hms(window[1])}...", flush=True)
            a_end = audio_end(transcribe(video, *window, args.whisper_model))

    # ---- start
    if box_start_ok:
        if span["start"] == 0:
            start, start_source = 0.0, "video start (score box already on)"
        else:
            start, start_source = max(span["start"] - args.pad_start, 0.0), "score box"
        if a_start and a_start[1] == "umpire: ready, play" and span["start"] - 180 <= a_start[0] <= span["start"] + 30:
            start, start_source = a_start
    elif a_start and a_start[0] is not None:
        start, start_source = a_start
        if start_source not in SURE_AUDIO:
            unsure.append("start")
    elif span:
        start, start_source = max(span["start"] - args.pad_start, 0.0), "score box (unsure)"
        unsure.append("start")
    else:
        start, start_source = 0.0, "video start (nothing found)"
        unsure.append("start")

    # ---- end
    if box_end_ok:
        if span["end"] >= duration - 1:
            end, end_source = duration, "video end (score box still on)"
        else:
            end, end_source = min(span["end"] + args.pad_end, duration), "score box"
        if a_end and a_end[0] is not None and a_end[1] in SURE_AUDIO and abs(a_end[0] - span["end"]) > 120:
            notes.append(f"umpire's final call heard at {hms(a_end[0])}")
            unsure.append("end")
    elif a_end and a_end[0] is not None:
        end, end_source = min(a_end[0], duration), a_end[1]
        if end_source not in SURE_AUDIO:
            unsure.append("end")
    elif span:
        end, end_source = min(span["end"] + args.pad_end, duration), "score box (unsure)"
        unsure.append("end")
    else:
        end, end_source = duration, "video end (nothing found)"
        unsure.append("end")

    if end - start < 60:
        notes.append("start and end too close; kept the whole video")
        start, end = 0.0, duration
        unsure.append("both")
    if meta.get("video_note"):
        notes.append(meta["video_note"])

    if sb:
        scale = info["width"] / SCAN_WIDTH
        x, y, w, h = sb["box"]
        notes.append(f"score box {sb['source']}, on screen {sb['on'].mean():.0%} of the video")
    row = {
        "file": video.name, "n": number.group(1) if number else "",
        "tournament": meta.get("tournament", ""), "year": meta.get("year", ""), "round": meta.get("round", ""),
        "players": meta.get("players", ""), "channel": meta.get("channel", ""),
        "kalshi_event": meta.get("kalshi_event", ""), "video_bytes": video.stat().st_size,
        "video_s": f"{duration:.1f}", "match_start_s": f"{start:.1f}", "match_end_s": f"{end:.1f}",
        "start_hms": hms(start), "end_hms": hms(end), "match_min": f"{(end - start) / 60:.0f}",
        "start_source": start_source, "end_source": end_source,
        "status": "check" if unsure else "ok", "notes": "; ".join(notes),
        "score_box": f"{x * scale:.0f},{y * scale:.0f},{w * scale:.0f},{h * scale:.0f}" if sb else "",
    }
    review_sheet(video, duration, row, times, sb, REVIEW_DIR / f"{video.stem}.jpg")
    return row


# ---------------------------------------------------------------------- Review picture

def put(img, text, org, scale=0.5, color=(255, 255, 255), right=False):
    """Text on a dark label so it reads on any picture; `right` puts org at the text's right end."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = (org[0] - w if right else org[0]), org[1]
    cv2.rectangle(img, (x - 3, y - h - 3), (x + w + 3, y + base + 1), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def review_sheet(video, duration, row, times, sb, out_path):
    """Timeline of the score box plus frames around the chosen start and end."""
    tw, th, width = 320, 180, 1600
    start, end = float(row["match_start_s"]), float(row["match_end_s"])

    header = np.full((58, width, 3), 30, np.uint8)
    put(header, video.name, (10, 22), 0.6)
    put(header, f"match {row['start_hms']} - {row['end_hms']} ({row['match_min']} min)   start: {row['start_source']}"
                f"   end: {row['end_source']}   status: {row['status']}", (10, 46), 0.5,
        (120, 255, 120) if row["status"] == "ok" else (80, 200, 255))

    strip = np.full((40, width, 3), 45, np.uint8)
    if sb is not None:
        xs = (times / duration * (width - 1)).astype(int)
        for i, x in enumerate(xs):
            x1 = xs[i + 1] if i + 1 < len(xs) else width
            strip[10:30, x:max(x1, x + 1)] = (70, 190, 70) if sb["on"][i] else (85, 85, 85)
    for hour in range(1, int(duration // 3600) + 1):
        x = int(hour * 3600 / duration * (width - 1))
        strip[:8, x] = (200, 200, 200)
        put(strip, f"{hour}h", (x + 3, 9), 0.3)
    for t in (start, end):
        x = min(int(t / duration * (width - 1)), width - 2)
        strip[:, x:x + 2] = (40, 40, 255)
    put(strip, "green = score box on screen, red = cut points", (width - 6, 37), 0.35, right=True)

    rows = []
    for label, base, offsets in (("START", start, (-30, 0, 15, 30, 60)), ("END", end, (-60, -30, -10, 0, 30))):
        tiles = []
        for off in offsets:
            t = base + off
            img = grab(video, t, (tw, th)) if 0 <= t < duration - 0.5 else None
            tile = img if img is not None else np.zeros((th, tw, 3), np.uint8)
            if sb is not None:
                x, y, w, h = (int(v * tw / SCAN_WIDTH) for v in sb["box"])
                cv2.rectangle(tile, (x, y), (x + w, y + h), (0, 255, 255), 1)
            if off == 0:
                cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), (40, 40, 255), 3)
            put(tile, label if off == 0 else f"{off:+d}s", (8, 22), 0.55)
            put(tile, hms(t) if 0 <= t <= duration else "-", (tw - 8, 22), 0.5, right=True)
            tiles.append(tile)
        rows.append(np.hstack(tiles))

    footer = np.full((26, width, 3), 30, np.uint8)
    put(footer, row["notes"][:220], (10, 18), 0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([header, strip, *rows, footer]), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------------- Mark the box by hand

def mark_box(video, info):
    """Show frames from mid-match; drag a box around the score. Returns a scan-frame box, None or 'quit'."""
    win = "Mark the score box"
    t = info["duration"] / 2
    scale = min(1.0, 1280 / info["width"])
    try:
        while True:
            frame = grab(video, t)
            if frame is None:
                t = info["duration"] / 4
                continue
            disp = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
            shown = disp.copy()
            put(shown, f"{video.name}  @ {hms(t)}", (10, 24), 0.6)
            put(shown, "Enter = draw the box on this frame   n / b = 45 s forward / back   s = skip   q = quit",
                (10, 50), 0.55)
            cv2.imshow(win, shown)
            key = cv2.waitKey(0) & 0xFF
            if key in (13, 10, 32):
                x, y, w, h = cv2.selectROI(win, disp, showCrosshair=False)
                if w > 4 and h > 4:
                    k = SCAN_WIDTH / (info["width"] * scale)
                    return [round(x * k), round(y * k), round(w * k), round(h * k)]
            elif key == ord("n"):
                t = min(t + 45, info["duration"] - 3)
            elif key == ord("b"):
                t = max(t - 45, 0)
            elif key == ord("s"):
                return None
            elif key == ord("q"):
                return "quit"
    finally:
        cv2.destroyWindow(win)
        for _ in range(5):
            cv2.waitKey(1)


# ---------------------------------------------------------------------- Cutting

def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("--cut needs ffmpeg: pip install imageio-ffmpeg")


def cut(video, row, cut_dir, ffmpeg):
    """Copy the match out without re-encoding (fast). It starts at the keyframe at or
    before match_start_s, so up to ~7 s early; that's inside the start margin anyway."""
    out = cut_dir / video.name
    if out.exists():
        return f"already cut: {out}"
    start, end = float(row["match_start_s"]), float(row["match_end_s"])
    need = video.stat().st_size * (end - start) / max(float(row["video_s"]), 1) * 1.05 + 2e9
    free = shutil.disk_usage(cut_dir).free
    if free < need:
        raise RuntimeError(f"not enough disk space to cut ({free / 1e9:.0f} GB free, needs ~{need / 1e9:.0f} GB)")
    partial = out.with_suffix(".partial.mp4")
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video),
                    "-t", f"{end - start:.3f}", "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                    "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(partial)], check=True)
    partial.rename(out)
    return f"cut -> {out}"


# ---------------------------------------------------------------------- Results file

FIELDS = ["file", "n", "tournament", "year", "round", "players", "channel", "kalshi_event", "video_bytes",
          "video_s", "match_start_s", "match_end_s", "start_hms", "end_hms", "match_min", "start_source",
          "end_source", "status", "notes", "score_box"]


def load_segments(path):
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def save_segments(path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    tmp.replace(path)


# ---------------------------------------------------------------------- Main

def find_videos(args):
    if args.paths:
        videos = []
        for p in args.paths:
            videos += sorted(p.glob("*.mp4")) if p.is_dir() else [p]
    else:
        videos = sorted(args.videos.glob("*.mp4"))
    if args.only:
        videos = [v for v in videos if any(v.name.startswith(o) or o in v.stem for o in args.only)]
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        sys.exit("No matching .mp4 files found")
    return videos


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Find the match itself in full-match tennis videos (and optionally cut it out).",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="video files or folders (default: the --videos folder)")
    ap.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS, help="folder of .mp4 match videos")
    ap.add_argument("--only", nargs="+", help="only videos whose name starts with / contains these (e.g. 001 Alcaraz)")
    ap.add_argument("--limit", type=int, help="only the first N videos")
    ap.add_argument("--redo", action="store_true", help="find the match again for videos already in the CSV "
                                                        "(rows with status 'manual' are kept)")
    ap.add_argument("--csv", type=Path, default=SEGMENTS_CSV, help="where the match times are saved")
    ap.add_argument("--audio", choices=["auto", "always", "never"], default="auto",
                    help="auto: listen to the umpire only when the score box can't be trusted")
    ap.add_argument("--whisper-model", default="base.en", help="faster-whisper model for the audio "
                                                               "(small.en hears more but is ~3x slower)")
    ap.add_argument("--pad-start", type=float, default=PAD_START, help="seconds kept before the score box first appears")
    ap.add_argument("--pad-end", type=float, default=PAD_END, help="seconds kept after it goes for good")
    ap.add_argument("--mark", action="store_true", help="drag a box around the score yourself (use with --only)")
    ap.add_argument("--box", help='score box "x,y,w,h" in video pixels, used for every selected video')
    ap.add_argument("--cut", action="store_true", help="also write trimmed copies of the videos")
    ap.add_argument("--cut-dir", type=Path, default=DEFAULT_CUT_DIR, help="where --cut writes them")
    ap.add_argument("--keep-local", action="store_true", help="don't remove iCloud videos from this Mac after use")
    ap.add_argument("--download-timeout", type=float, default=1800, help="seconds to wait for one iCloud download")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    args.box_scan = None
    videos = find_videos(args)
    segments = load_segments(args.csv)
    boards = load_scoreboards()
    matches = load_match_info()
    ffmpeg = None
    if args.cut:
        args.cut_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg = ffmpeg_exe()

    todo = []
    for video in videos:
        row = segments.get(video.name)
        manual = row is not None and row.get("status") == "manual"
        again = args.redo and not manual or args.mark or args.box
        if row is None or again:
            todo.append((video, True))
        elif args.cut:
            todo.append((video, False))
    todo.sort(key=lambda item: in_cloud_only(item[0]))  # videos already on this Mac first
    to_find = sum(f for _, f in todo)
    print(f"{to_find} videos to splice, {len(videos) - to_find} already done "
          f"(in {args.csv.name}); review pictures go to {REVIEW_DIR.name}/")

    failures, t_all = [], time.time()
    for i, (video, find) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {video.name}", flush=True)
        prefetch = todo[i][0] if i < len(todo) else None
        t0 = time.time()
        try:
            with local_copy(video, args, prefetch=prefetch):
                if find:
                    info = None
                    if args.box:
                        info = video_info(video)
                        k = SCAN_WIDTH / info["width"]
                        args.box_scan = [float(v) * k for v in args.box.split(",")]
                    if args.mark:
                        info = info or video_info(video)
                        marked = mark_box(video, info)
                        if marked == "quit":
                            break
                        if marked is None:
                            continue
                        boards["videos"][video.name] = marked
                    row = splice_one(video, args, boards, matches)
                    segments[video.name] = row
                    save_segments(args.csv, segments)
                    save_scoreboards(boards)
                    print(f"  match {row['start_hms']} - {row['end_hms']} ({row['match_min']} min)  "
                          f"start: {row['start_source']}  end: {row['end_source']}  "
                          f"[{row['status']}]  {time.time() - t0:.0f}s", flush=True)
                if args.cut:
                    print(f"  {cut(video, segments[video.name], args.cut_dir, ffmpeg)}", flush=True)
        except KeyboardInterrupt:
            print("\nStopped. Rerun the same command to continue where you left off.")
            break
        except Exception as e:
            failures.append(video.name)
            print(f"  FAILED: {e}", flush=True)

    done = [segments[v.name] for v, _ in todo if v.name in segments]
    checks = [r["file"] for r in done if r["status"] == "check"]
    print(f"\nFinished in {(time.time() - t_all) / 60:.1f} min. Times are in {args.csv}")
    if checks:
        print(f"{len(checks)} to check by eye (status 'check'; see {REVIEW_DIR}/): " + ", ".join(c[:3] for c in checks))
    if failures:
        print(f"{len(failures)} failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
