# How the Tennis Tracker Works

This guide explains how `tennis_tracker.py` follows the two players in a tennis
match. It traces the whole path from raw video pixels to positions in metres,
speeds and distance covered. It covers both ways of running the script
(recorded video and live), the computer-vision ideas behind each step, and why
the numbers in the code are what they are.

Names in `code font` refer to functions, classes and settings in
`tennis_tracker.py` in the project root. For a quick list of options, run
`python tennis_tracker.py --help` or read the docstring at the top of the file.

---

## Contents

1. [The big picture](#1-the-big-picture)
2. [Two modes: recorded and live](#2-two-modes-recorded-and-live)
3. [Finding people: YOLO detection](#3-finding-people-yolo-detection)
4. [Following people over time: ByteTrack](#4-following-people-over-time-bytetrack)
5. [The foot point](#5-the-foot-point)
6. [Court calibration and the homography](#6-court-calibration-and-the-homography)
7. [Which people are the players?](#7-which-people-are-the-players)
8. [Recorded mode in detail](#8-recorded-mode-in-detail)
9. [Live mode in detail](#9-live-mode-in-detail)
10. [Detecting camera cuts](#10-detecting-camera-cuts)
11. [Speed and distance](#11-speed-and-distance)
12. [Drawing the output](#12-drawing-the-output)
13. [Output files](#13-output-files)
14. [Settings you can tune](#14-settings-you-can-tune)
15. [How it was tested](#15-how-it-was-tested)
16. [Known limitations](#16-known-limitations)
17. [Troubleshooting](#17-troubleshooting)
18. [Glossary](#18-glossary)

---

## 1. The big picture

A video is a fast sequence of still images called **frames**, usually 25 to 60
per second. To a computer, each frame is just a grid of coloured pixels; it has
no idea what a "tennis player" is. The script has to answer one question for
every frame: *where are the two players?*

It does that in layers, each one building on the last:

```
 video frame
     │
     ▼
 1. Detect     find every person in the frame              (YOLO neural network)
     │
     ▼
 2. Track      give each person an ID that stays the same   (ByteTrack)
     │         from frame to frame
     ▼
 3. Select     decide which two people are the players      (movement scores)
     │
     ▼
 4. Smooth     remove the frame-to-frame wobble of boxes    (averaging)
     │
     ▼
 5. Map        convert pixels to metres on the court        (homography)
     │
     ▼
 6. Measure    speed and distance covered
     │
     ▼
 7. Output     boxes, trails, mini-map on the video; rows in a CSV
```

Where each stage lives in the code:

| Stage            | Question it answers                                        | Code                                                                                |
| ---------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Detection        | Where are the people in this frame?                        | `make_detector`                                                                     |
| Tracking         | Is this box the same person as that box in the last frame? | ByteTrack, run by Ultralytics inside `make_detector`                                |
| Player selection | Which two of these people are the players?                 | `score_tracks`, `link_fragments`, `assign_players` (recorded); `LiveTracker` (live) |
| Smoothing        | Where is the player really, ignoring jitter?               | `fill_and_smooth` (recorded); `LivePlayer` (live)                                   |
| Court mapping    | Where is that pixel on the court, in metres?               | `Court`                                                                             |
| Cut detection    | Is the camera still showing the court?                     | `CourtViewCheck`                                                                    |
| Output           |                                                            | `annotate`, `MiniMap`, `write_csv`, `live_csv_rows`                                 |

---

## 2. Two modes: recorded and live

The script has two modes because knowing the future makes tracking much
easier, and a live feed doesn't have one.

|                        | Recorded mode                           | Live mode                                                |
| ---------------------- | --------------------------------------- | -------------------------------------------------------- |
| Used for               | A video file                            | Camera, stream URL, your screen, or a file with `--live` |
| Entry point            | `run_offline`                           | `run_live`                                               |
| Passes over the video  | Two: analyse everything, then draw      | One: analyse and draw each frame as it arrives           |
| Can use future frames? | Yes                                     | No                                                       |
| Picking players        | Scores each track over its whole life   | Scores build up as the match goes                        |
| Smoothing              | Centred average (no lag)                | Exponential average (about 0.1 s lag)                    |
| Default model          | `yolo11n.pt` at 1280 px                 | `yolo11n.pt` at 960 px (fast enough for real time)       |
| Output by default      | Annotated video + CSV                   | A window; video and CSV only if you pass `-o` / `--csv`  |

`main` picks the mode: if the source is an existing file, it uses recorded mode
unless you add `--live`. A camera index (`0`, `1`, ...), a URL containing `://`,
or the word `screen` always means live mode. The defaults for each mode are in
the `DEFAULTS` dictionary near the top of the file.

---

## 3. Finding people: YOLO detection

### What object detection is

An **object detector** is a neural network that takes an image and returns a
list of **bounding boxes**: rectangles around things it recognises, each with a
**class** ("person", "car", ...) and a **confidence** between 0 and 1.

The script uses **YOLO11** from the Ultralytics library. YOLO stands for "You
Only Look Once": it finds every object in a single pass through the network,
which makes it fast enough for video. The model comes pre-trained on the
**COCO** dataset, which has 80 classes; class 0 is "person". The script only
asks for class 0 (`classes=[0]`), so it never wastes time on rackets, chairs or
the ball.

### The settings that matter

- **Model size.** `yolo11n` ("nano") is the smallest and fastest; `yolo11s`
  ("small") is noticeably better at spotting small, distant people but slower. Larger
  models exist (`yolo11m`, `yolo11l`) if you have a powerful GPU. The weights
  file (5 to 19 MB) downloads automatically the first time into whatever folder
  you run the script from.
- **Input size (`--imgsz`).** Before the frame goes into the network it is
  shrunk so its longest side equals `imgsz`. This matters a lot for tennis: in
  a 1080p broadcast the far player is only about 60 to 80 pixels tall. At
  `imgsz 640` they shrink to about 25 pixels and are easy to miss; at 1280 they
  stay about 55 pixels tall.
- **Confidence (`--conf 0.15`).** Deliberately low. The far player is small and
  often gets a low confidence score, and the tracker (next section) knows how
  to make use of low-confidence boxes without being fooled by them.
- **Device.** `pick_device` uses an NVIDIA GPU if there is one, then Apple's
  GPU (MPS) on a Mac, and falls back to the CPU.

### Speed trade-off

Measured on an Apple M2 with MPS, detection plus tracking on a 1080p frame:

| Model        | imgsz 640 | imgsz 960 | imgsz 1280 |
| ------------ | --------- | --------- | ---------- |
| `yolo11n.pt` | 36 fps    | 30 fps    | 18 fps     |
| `yolo11s.pt` | 30 fps    | 13 fps    | 10 fps     |

A broadcast is usually 25 to 30 fps, so live mode defaults to `yolo11n` at 960:
the most accurate setting that still keeps up. Recorded mode doesn't need to
keep up, so it uses 1280. It stays with `yolo11n` there too: on broadcast
footage it placed the players as accurately as `yolo11s` (within ~7 cm) at
twice the speed.

### What the detector returns

`make_detector` returns a function, `detect(frame)`. It gives back a NumPy array
with one row per person:

```
track_id, x1, y1, x2, y2, confidence
```

`(x1, y1)` is the top-left corner of the box and `(x2, y2)` the bottom-right,
in pixels. As in almost all image code, the origin is the **top-left** of the
frame and **y grows downwards**.

---

## 4. Following people over time: ByteTrack

### The problem

Detection works on one frame at a time. It can tell you "there are 14 people in
this frame" but not "this box is the same person as that box a frame ago". To
measure movement, each person needs an identity that persists: a **track ID**.

### How ByteTrack solves it

Ultralytics runs a tracker called **ByteTrack** for us (`model.track(...,
persist=True)`; `persist=True` keeps the tracker's memory between calls). For
each new frame it:

1. **Predicts** where every existing track should be now, using a **Kalman
   filter**: a small model that keeps each person's position and velocity and
   extrapolates them forward one frame.
2. **Matches** the predicted boxes to the new detections. Boxes that overlap a
   lot (high **IoU**, intersection over union) are probably the same person.
   Finding the best overall one-to-one pairing is a classic "assignment
   problem", solved by the `lap` package.
3. Does this in **two rounds**. First it matches high-confidence boxes. Then it
   tries to match the tracks still left over to the *low*-confidence boxes.
   This second round is ByteTrack's key idea: when a player is blurred or half
   hidden, their confidence drops, but the box is still useful for keeping
   their track alive.
4. Starts **new tracks** from confident boxes that matched nothing, and deletes
   tracks that have gone unmatched for about 30 frames (`track_buffer` in
   Ultralytics' `bytetrack.yaml`).

You can switch to the alternative BoT-SORT tracker with
`--tracker botsort.yaml`.

### ID switches

Tracking isn't perfect. When two people cross, or someone is hidden for too
long, a person can lose their ID and come back with a new one. This is called an
**ID switch**, and it happens a lot in real footage. Much of the code in
sections 8 and 9 exists to cope with it.

---

## 5. The foot point

Everywhere in the code, a person's position is the **bottom-centre of their
box**:

```python
foot = ((x1 + x2) / 2, y2)
```

The reason is the court mapping in the next section. It converts points *on the
ground* from pixels to metres. The feet touch the ground, so the foot point
maps correctly. The centre of the box is about a metre in the air, and mapping
it as if it were on the ground would put the player several metres further from
the camera than they really are, especially at the far end.

---

## 6. Court calibration and the homography

### Why calibrate

Without calibration, the script only knows positions in pixels, which have no
fixed size. Because of perspective, a metre close to the camera can span ten
times as many pixels as a metre at the far baseline. Speed and distance in
pixels are meaningless, and the near and far players can't be compared fairly.

### The homography

A tennis court is flat, and the image of any flat surface through a camera
follows a simple rule. There is a 3×3 matrix **H**, the **homography**, that
converts any pixel on that surface into a position on the surface:

```
 [x']       [x]
 [y']  = H  [y]          court position = (x' / w', y' / w')
 [w']       [1]
```

H has 8 unknowns (it's only defined up to scale), and every pair of matching
points, "this pixel is that court corner", gives 2 equations. **Four points
give 8 equations, exactly enough**, which is why calibration asks you to click
four corners. `cv2.getPerspectiveTransform` solves the equations, and
`np.linalg.inv` gives the reverse mapping from court to pixels. The `Court` class
wraps both directions as `to_court` and `to_image`.

### The court coordinate system

Positions on the court are in metres, measured like this (seen from the camera):

```
            x = 0                         x = 10.97
   y = 0      ┌───────────────────────────────┐   far baseline
              │                               │
              │                               │
 y = 11.885   ├─────────────  net  ───────────┤
              │                               │
              │                               │
 y = 23.77    └───────────────────────────────┘   near baseline (camera end)
```

The dimensions are the official ITF ones, stored as constants at the top of
the file:

| Constant                | Value   | Meaning                                                |
| ----------------------- | ------- | ------------------------------------------------------ |
| `COURT_LENGTH`          | 23.77 m | Baseline to baseline                                   |
| `DOUBLES_WIDTH`         | 10.97 m | Between the outer (doubles) sidelines                  |
| `SINGLES_WIDTH`         | 8.23 m  | Between the inner (singles) sidelines                  |
| `ALLEY`                 | 1.37 m  | Gap between singles and doubles sidelines              |
| `SERVICE_LINE_FROM_NET` | 6.40 m  | Net to each service line                               |
| `NET_POST_OUTSIDE`      | 0.914 m | Net posts stand this far outside the doubles sidelines |

`Court.lines()` builds every painted line from these numbers. Those lines are
reused in four places: the yellow preview while you calibrate, `--show-court`,
the mini-map, and cut detection (section 10).

### Calibrating

`calibrate_court` shows a frame and asks you to click the corners of the
**doubles** court in the order far-left, far-right, near-right, near-left. If
the doubles corners are hard to see, click the singles corners instead and pass
`--singles-corners`; the code then knows those points sit 1.37 m inside the
outer lines. After the fourth click it draws the whole court in yellow from your
four points. If the yellow lines sit on the real lines, the calibration is good.
Keys: `u` undoes a click, Enter accepts, Esc skips calibration.

Big frames are shrunk to fit the screen, and each click is scaled back up to
full-frame pixels. When you accept, the script prints a `--court "..."` string
you can pass next time to skip clicking (as long as the camera view is the
same).

### The play area

`Court.in_play_area` treats someone as a possible player only if they stand
within **4 m beyond a sideline** or **8 m behind a baseline**
(`PLAY_AREA_SIDE_MARGIN`, `PLAY_AREA_BACK_MARGIN`). Players chase wide balls
and, on clay especially, rally from far behind the baseline, so the margins are
generous. They still rule out the crowd, people at the back of the stadium and
anyone walking around outside the court.

---

## 7. Which people are the players?

A typical broadcast frame contains the two players plus an umpire, line judges,
ball kids and hundreds of spectators. The detector reports them all as
"person". The script tells them apart with one simple observation:

> **Players move far more than anyone else.** The umpire sits, line judges
> stand, ball kids crouch and the crowd sits. Players are moving almost all the
> time.

### The movement score

Each track gets a **score**: how far its foot point travels, measured in **body
heights** (the height of the person's box) rather than pixels. Each detail of
the calculation is there for a reason:

- **Body heights instead of pixels.** The far player is about three times
  smaller on screen than the near player, so the same real movement covers far
  fewer pixels. Dividing by box height makes the two comparable.
- **Sampled every 0.5 s.** Boxes wobble by a few pixels every frame even when
  someone is standing still. Over thousands of frames that wobble would add up
  to a big "distance". Measuring only every half second means far fewer steps,
  and much less wobble gets counted.
- **Steps under 0.1 body heights are ignored.** That removes the remaining
  wobble entirely.

A worked example: a spectator 40 pixels tall whose box jitters by 2 pixels
moves 0.05 body heights per sample, which is below 0.1, so their score stays at
**0**. A player 1.8 m tall who runs 1.5 m in half a second moves about
0.8 body heights per sample, so every step counts.

A track must score more than **`--min-move` (default 3 body heights)** to be
treated as a player at all. That way, if the real player is briefly not
detected, the script shows nobody instead of grabbing a line judge.

### Near side and far side

`split_sides` sorts every candidate onto one side of the net. With a calibrated
court, a person is on the **near** side if their court position is past the net
(`y > 11.885 m`). Without calibration, the script guesses that the net sits 45%
of the way down the frame (`--net-y 0.45`) and splits there. On each side, the
highest-scoring candidate is that side's player.

Players are labelled **near** and **far**, not by name. Players swap ends at
changeovers, so the labels swap with them.

---

## 8. Recorded mode in detail

`run_offline` runs these steps in order:

```
read first frame ─► calibrate ─► set up cut detection
       │
       ▼
track_people   pass 1: run the detector on every frame, store all boxes
       │
       ▼
score_tracks   movement score for every track (joining fragments first)
       │
       ▼
assign_players for each frame, the best-scoring person on each side
       │
       ▼
compute_motion smooth, fill gaps, convert to metres, speed and distance
       │
       ▼
render         pass 2: re-read the video and draw everything
       │
       ▼
write_csv, print_summary
```

### Pass 1: `track_people`

Reads every frame, runs `detect` on it, and keeps the results in a list with one
array per frame. Frames where the camera has cut away from the court (section
10) get an empty array instead of being run through the detector. Nothing is
drawn yet.

### Joining track fragments: `link_fragments`

Because of ID switches, one player's time on screen can be split into several
tracks: say track 1 for 6 seconds, track 7 for 0.7 seconds, then track 8. On its
own, a 0.7 second fragment can't reach a score of 3, so that stretch of the
player would be lost.

`link_fragments` joins fragments that are probably the same person. Track B is
treated as the continuation of track A when:

- B **starts within 2 seconds** after A ends, and
- B's first foot point is **close to A's last one**: within A's body height ×
  `min(2 + 4 × gap in seconds, 8)`. The allowed distance grows with the gap,
  because a hidden player keeps moving, but it's capped at 8 body heights.

If several tracks qualify, the closest one wins, and each track can be continued
only once. Tracks are processed in order of start time, so chains like
1 → 7 → 8 build up naturally. `score_tracks` then scores each chain as a whole,
and every track in the chain gets the chain's score.

### Scoring: `score_tracks`

For each chain, the foot points are put on a regular 0.5 second grid using
`np.interp`, which fills any gaps by drawing a straight line between known
points. Then the steps are measured in body heights, steps under 0.1 are
dropped, and the rest are added up. Chains shorter than half a second score 0.

### Picking players: `assign_players`

For every frame, on each side of the net, it picks the candidate whose track has
the highest score, as long as that score is over `--min-move`. Because a track's
score is fixed over its whole life, the choice is stable: it doesn't flicker
between people from one frame to the next.

### Smoothing: `fill_and_smooth`

Raw foot points still wobble, and there are short gaps where the detector missed
the player. For each player:

1. **Fill gaps** of up to 0.5 s with a straight line between the positions on
   either side.
2. **Average** each continuous stretch with a moving window of about 0.3 s
   (9 frames at 30 fps). The window is **centred**: each frame is averaged with
   frames both before *and after* it, so the smoothed path doesn't lag behind
   the player. This is only possible because the whole video is already known.

### Motion: `compute_motion`

Converts the smoothed foot points to court metres and calculates speed and
distance (see section 11).

### Pass 2: `render`

Seeks back to the start, reads the video again, and draws each frame with
`annotate` (section 12), using that frame's slice of the computed data
(`offline_view`). With `--show`, you can watch it as it renders.

---

## 9. Live mode in detail

Live mode has two constraints that recorded mode doesn't. It can only use the
past and present, and it must keep up with a feed that won't wait for it.

### 9.1 Always the newest frame: `FrameSource`

Suppose detection takes 50 ms per frame, but a new frame arrives every 33 ms. A
simple "read a frame, process it, repeat" loop falls further behind every
second, as unprocessed frames pile up. After a minute you would be watching
something that happened many seconds earlier.

`FrameSource` avoids this with a **background thread**. The thread does nothing
but read frames and overwrite a single "latest frame" slot. The main loop
always takes whatever is newest, and frames it was too slow for are simply
skipped:

```
 reader thread:  f1  f2  f3  f4  f5  f6  f7  f8  f9 ...   (keeps overwriting "latest")
 main loop:      f1 ───────► f3 ──────────► f6 ───────► f9  (processes whatever is newest)
```

The output stays live, at the cost of processing fewer frames when the computer
is slow. A `threading.Condition` lets `read()` sleep until a new frame arrives
instead of checking over and over.

`FrameSource` handles four kinds of source:

| Source                                     | How it's read                                              | Timestamps            |
| ------------------------------------------ | ---------------------------------------------------------- | --------------------- |
| Camera (`0`, `1`, ...)                     | `cv2.VideoCapture(index)`                                  | Seconds since start   |
| Stream URL (`rtsp://`, `http://`, `.m3u8`) | `cv2.VideoCapture(url)` (OpenCV's FFmpeg backend)          | Seconds since start   |
| `screen`                                   | `mss` screenshots of a region, at most about 30 per second | Seconds since start   |
| File with `--live`                         | `cv2.VideoCapture(path)`, slowed down to real time         | Position in the video |

Two details are worth knowing:

- **Everything in live mode uses time in seconds, never frame counts.** Because
  frames get skipped, the gap between processed frames varies, so a speed
  calculated from frame counts would be wrong.
- The `mss` screen-capture object is created *inside* the reader thread,
  because `mss` objects only work on the thread that made them.

**Screen regions.** `select_screen_region` takes a screenshot and lets you drag
a box around the video with OpenCV's `selectROI`. On a Retina display a
screenshot has twice as many pixels as the screen has "points" (the units
`mss` regions use), so the code works out that ratio (`px_per_pt`) and converts
the box. It prints a `--region "..."` string so you can skip this step next time.

### 9.2 Scoring on the fly: `LiveTracker`

Live mode can't score a track over its whole life, because most of that life
hasn't happened yet. Instead, `LiveTracker` keeps a running score for every
track in a small `TrackStats` record:

| Field                     | Meaning                                                                    |
| ------------------------- | -------------------------------------------------------------------------- |
| `first_seen`, `last_seen` | When the track first and last appeared                                     |
| `h`                       | The person's box height, smoothed (each new value moves it 10% of the way) |
| `sample_t`, `sample_foot` | Time and position of the last 0.5 s sample                                 |
| `score`                   | Running total of movement, in body heights                                 |

At least every 0.5 s, `_update_scores` measures how far the foot moved since the
last sample in body heights. It caps each step at 2 body heights, so a track
that jumps after being hidden can't suddenly earn a huge score. Steps over 0.1
are added to the score. This is the same rule as recorded mode, just calculated
as the match goes on.

The catch is the start: nobody has a score yet, so **it takes about 1.5 seconds
of active play** before anyone passes the 3 body-height threshold and the
players appear.

### 9.3 Re-locking after a lost track: score inheritance

If a player's track ID changes, the new ID starts with a score of 0, so the
player would vanish for a couple of seconds while it builds back up. Live mode
can't join fragments afterwards the way recorded mode does, so it passes the
score on at the moment of the switch:

1. When a side's player's track disappears, `LiveTracker.update` writes down a
   `lost` record: the track ID, when and where the player was last seen, their
   box height, and their score.
2. A new track **inherits** that score (`_inherited`) if all of these are true:
   - it **appeared after the player was lost** (`first_seen` no more than 0.2 s
     before the loss);
   - its foot point is within the player's body height × `min(2 + 4 × seconds
     since lost, 8)` of where they were last seen;
   - it's been **less than 30 seconds** since the loss.
3. The first new track that qualifies gets the score added permanently, and the
   `lost` record is cleared. If the original track reappears with its old ID,
   the record is also cleared.

Only *new* tracks can inherit. The ball kids and line judges near the player
were already being tracked before the loss, so they can never steal the
player's score.

In testing, after a 1-second camera cut both players came back with new track
IDs and were picked up on the very first frame that tracking resumed.

### 9.4 Smoothing, trails, speed: `LivePlayer`

Each side has a `LivePlayer` that turns that side's raw boxes into a smooth
position.

**Exponential smoothing.** A centred average needs future frames, so live mode
uses an **exponential moving average** instead:

```
foot = foot + α × (new_position − foot)        α = 1 − e^(−Δt / τ)
```

Each new position pulls the smoothed point part of the way toward it. `τ`
(`SMOOTH_TAU`, 0.1 s) is the **time constant**. Because α depends on `Δt`, the
time since the last processed frame, the smoothing works the same whatever the
frame rate: α ≈ 0.28 at 30 fps and α ≈ 0.63 at 10 fps.

The price is **lag**: the smoothed point trails the real player by roughly τ,
about 0.1 s. For a player sprinting at 4 to 5 m/s, that's 0.3 to 0.5 m behind.
That's what the tests measured (section 15). A smaller τ means less lag but
more wobble.

**Restarts.** If the player hasn't been seen for over 0.5 s, or the new box is
more than 1.5 body heights from the smoothed position (most likely a different
person), the smoothing starts over from the new position. The trail is broken
there (a NaN entry, which means "don't connect these points"), and the speed and
distance calculations reset too. Otherwise the trail would draw a line straight
across the court.

**Trails** are stored as `(time, x, y)` entries in a `deque` (a list that's fast
to add to at one end and remove from at the other). Entries older than
`--trail` seconds (default 1.5) are dropped from the front, so trails fade out
on their own.

### 9.5 The main loop: `run_live`

Each time round the loop:

1. **Check the view.** If the camera has cut away from the court, skip
   detection and pass an empty list, so nobody is assigned.
2. **Detect and update.** `tracker.update(detect(frame), t)`.
3. **Draw** boxes, trails and the mini-map (only while on the court view), plus
   a status bar with the processing rate. The rate is smoothed so it doesn't
   jump around.
4. **Record and log**, if `-o` or `--csv` were given. The CSV is flushed to disk
   every second, so another program can read it while the tracker runs.
   Every 3 seconds a status line also prints in the terminal (`status_line`),
   for example `[01:12] 24.8 fps | court view | near: tracking 18 km/h | far:
   searching`, so you can see what's happening even without the window. If
   the picture stays off the court view for 10 seconds, it also suggests
   recalibrating.
5. **Show** the frame and handle keys: `q`/Esc to quit, `r` to reset the
   distance counters, `c` to recalibrate. Recalibrating grabs the newest frame,
   opens the corner-clicking window, then rebuilds the court, the cut detector
   and the mini-map.
6. **Wait** for the next newest frame. If the source has ended, or nothing has
   arrived for 15 seconds, stop.

**Where the window goes: `place_live_window`.** With screen capture, the
tracker's own window must not sit on top of the video it's capturing.
Otherwise it would record itself, a picture of a picture, and the court
check would pause everything. So before the loop starts, the window is moved
to another display if there is one, or else to the largest free strip beside,
above or below the video, shrunk to fit. If the video fills the whole screen
there's no room, so the tracker runs without a window and prints a note. The
window is also set to stay on top (`WND_PROP_TOPMOST`), because on macOS a
window opened from Terminal can otherwise appear behind the browser.

**Recording at the right speed: `LiveRecorder`.** A video file has a fixed frame
rate, but live mode produces frames at an uneven rate (fewer when the computer
is busy). If every processed frame were written once, the recording would play
too fast. `LiveRecorder` works out how many frames *should* exist by now and
writes the current frame as many times as needed to catch up:

```
due = floor((t − t_start) × fps) + 1 − frames_written_so_far
```

In testing, a 10-second clip produced a recording exactly 10.0 seconds long,
even when only 91 of its 300 frames had been processed.

---

## 10. Detecting camera cuts

### The problem

Live broadcasts don't stay on the main court camera. They cut to close-ups,
slow-motion replays, the crowd, and the players' boxes. During those shots:

- the detector still finds people, and big close-up people moving around
  could steal a player's slot;
- the calibration is meaningless, because the homography only describes the
  main camera's view.

So the script needs to know, for every frame, whether it's looking at the
calibrated court view.

### The idea

On the right view, the court lines are exactly where calibration says they
should be, and on almost any other shot they aren't. So `CourtViewCheck` simply
checks whether bright lines appear where the court lines should be.

### How it works

When it's created, `CourtViewCheck`:

1. Takes points every 0.25 m along every court line and maps them into the image
   with the homography.
2. Works out the direction across each line (the **normal**), and for every
   point picks:
   - 3 spots **on** the line: −1, 0 and +1 pixel across it (`ON_LINE`);
   - 4 spots **beside** the line, where the court surface should be: −7, −4, +4
     and +7 pixels across (`BESIDE`).

For each frame, it shrinks the image to 640 pixels wide, converts it to grey,
and blurs it slightly (a 3×3 Gaussian blur). Then, for every point:

- *line brightness* = the brightest of the 3 on-line spots (so being a pixel
  off doesn't matter);
- *beside brightness* = the brightest of the 4 beside spots;
- the point **counts** if the line is brighter than *everything* beside it by
  at least 12 grey levels (`CONTRAST`).

The **score** is the fraction of points that count. The score on the
calibration frame is the **reference**, and a frame is on the court view if it
scores at least **half** the reference.

### Why it's built this way

An earlier version compared each line point with just two neighbours and no
blur. Random texture, like a crowd shot, passed that test far too often.
Comparing against the *brightest* of four neighbours and blurring away pixel
noise fixed it. Scores relative to the reference, from the tests (section 15):

| Picture                                                       | Score ÷ reference | Treated as |
| ------------------------------------------------------------- | ----------------- | ---------- |
| Realistic court: blurred, JPEG-compressed, low-contrast lines | 0.93              | Court ✓    |
| Court with 1-pixel-thin lines                                 | 0.99              | Court ✓    |
| Same court, camera panned 15 px                               | 0.26              | Cut ✓      |
| Same court, zoomed in 10%                                     | 0.11              | Cut ✓      |
| Close-up of people                                            | 0.06              | Cut ✓      |
| Busy crowd-like texture                                       | 0.13              | Cut ✓      |
| Random noise                                                  | 0.05              | Cut ✓      |

The 0.5 cut-off sits well inside the gap between the two groups.

### Leaving fast, returning slow

`__call__` switches to "off the court" **immediately** when a frame scores low,
but switches back only after **3 good frames in a row**. Tracking the wrong
shot, even for a few frames, can hand a player's slot to a stranger. Missing
one real court frame (say, a player standing on a lot of the lines) costs
almost nothing.

### When it's turned off

- If the reference score is below 0.25, the lines aren't clear enough on the
  calibration frame to judge anything, so cut detection turns itself off and
  prints a note.
- Without calibration there's nothing to check against, so cut detection is
  off.
- `--no-cut-detect` turns it off on purpose.

Cut detection runs in both modes. In recorded mode, `track_people` skips the
frames it flags.

**Side effect:** if the main camera pans or zooms, the lines move and tracking
pauses. That's the right behaviour, because the calibration no longer matches.
Press `c` to recalibrate on the new view.

---

## 11. Speed and distance

Both need court coordinates, so they only work with calibration. Speeds are
calculated in metres per second and shown in km/h (× 3.6).

### Recorded mode (`compute_motion`)

- **Distance:** the sum of the frame-to-frame steps of the smoothed court
  position. Any step implying more than 11 m/s (`MAX_PLAUSIBLE_SPEED`, faster
  than any tennis player runs) is treated as a tracking glitch and skipped.
- **Speed:** distance moved over the last 0.5 s, divided by 0.5 s. Values above
  11 m/s are blanked.
- **Top speed** in the summary is the 99th percentile of all speeds, not the
  maximum, so one bad frame can't set the record.

### Live mode (`LivePlayer.update`)

- **Speed:** a `deque` holds the last 0.5 s of positions. Speed is the distance
  from the oldest to the newest, divided by the time between them. It needs at
  least 0.25 s of history.
- **Distance:** measured between **anchor points at least 0.2 s apart**, not
  every frame. In live mode the positions are noisier, and adding up hundreds of
  tiny wobbles per minute would inflate the total. If the player has been
  missing for more than 1 s, the anchor resets instead of counting a jump.

### How accurate it is

On the synthetic test, compared with the true distance over the same frames:

| Mode     | Near player                   | Far player                    |
| -------- | ----------------------------- | ----------------------------- |
| Recorded | 37.7 m vs 39.1 m true (−3.6%) | 49.2 m vs 50.6 m true (−2.8%) |
| Live     | 30.2 m vs 32.4 m true (−6.8%) | 37.4 m vs 40.0 m true (−6.5%) |

Both modes read slightly low, because any smoothing cuts the corners of a
zig-zagging path. Live mode reads lower still: about half of the extra gap is the
lagging exponential smoothing and the rest is the 0.2 s anchors, which turn
curves into straight segments. Treat distances as close estimates, not exact
measurements.

---

## 12. Drawing the output

Both modes draw through one function, `annotate(frame, view, ...)`. A **view**
is a small dictionary per player:

| Key           | Contents                                                    |
| ------------- | ----------------------------------------------------------- |
| `box`         | The detection box this frame, or `None`                     |
| `trail`       | Recent smoothed foot points in pixels (NaN breaks the line) |
| `court_pos`   | Current position in metres, or `None`                       |
| `court_trail` | Recent positions in metres                                  |
| `speed`       | km/h, or NaN if unknown                                     |
| `distance`    | Metres so far                                               |

Recorded mode builds views from its arrays (`offline_view`); live mode gets them
from `LivePlayer.view()`. Because drawing only ever sees a view, it doesn't
need to know which mode produced it.

What gets drawn:

- **Boxes and labels**, e.g. "Near player 21 km/h", in orange (near) or light
  blue (far). OpenCV stores colours as **BGR**, not RGB, so `COLORS` reads
  backwards: `(0, 140, 255)` is orange.
- **Motion trails** (`draw_trail`): line segments that get thicker towards the
  newest point, so you can see which way the player is moving.
- **Mini-map** (`MiniMap`): a top-down court in the top-right corner, 42% of the
  frame's height, with 3 m of space beside the sidelines and 5 m behind each
  baseline. The court picture is drawn once and copied each frame. Player dots
  and trails go on top, and it's blended onto the video at 85% opacity.
- **Distance counters** under the mini-map.
- In live mode, a **status bar** in the top-left showing the processing rate. It
  turns red and says "paused" during camera cuts.

---

## 13. Output files

### Recorded mode CSV (`<video>_tracks.csv` by default)

One row per player per frame in which that player's position is known
(including gaps of up to 0.5 s that were filled in):

| Column                 | Meaning                                           |
| ---------------------- | ------------------------------------------------- |
| `frame`                | Frame number in the video                         |
| `time_s`               | Seconds from the start of the video               |
| `player`               | `near` or `far`                                   |
| `track_id`             | ByteTrack ID (blank in filled-in gaps)            |
| `x1, y1, x2, y2`       | Detection box in pixels (blank in filled-in gaps) |
| `foot_x, foot_y`       | Smoothed foot point in pixels                     |
| `court_x_m, court_y_m` | Position on court in metres (calibrated only)     |
| `speed_kmh`            | Speed (calibrated only)                           |
| `distance_m`           | Distance covered so far (calibrated only)         |

### Live mode CSV (only with `--csv`)

One row per player per *processed* frame in which they were detected:

| Column                                                | Meaning                                                               |
| ----------------------------------------------------- | --------------------------------------------------------------------- |
| `timestamp`                                           | Unix time when the frame was processed, for lining up with other data |
| `time_s`                                              | Seconds since the feed started (for files, position in the video)     |
| `player`, `track_id`, `x1`...`y2`, `foot_x`, `foot_y` | As above                                                              |
| `court_x_m`, `court_y_m`, `speed_kmh`, `distance_m`   | As above; blank without calibration                                   |

The file is flushed every second, so another script can read it while the
tracker is still running.

### Video

Recorded mode always writes `<video>_tracked.mp4` (or the `-o` path). Live mode
only records with `-o`. Both write H.264 (`open_video_writer`), which plays in
QuickTime, browsers and phones and gives small files. If an OpenCV build can't
write H.264, they fall back to the older `mp4v` codec. A live recording is only
finished properly when the tracker stops normally (`q` or Ctrl+C); force-quitting
can leave an unplayable file.

---

## 14. Settings you can tune

### Command-line options

| Option              | Default                                   | When to change it                                                               |
| ------------------- | ----------------------------------------- | ------------------------------------------------------------------------------- |
| `--model`           | `yolo11n.pt`                              | `yolo11s.pt` (downloaded on first use) if the far player is often missed; slower |
| `--imgsz`           | 1280 recorded / 960 live                  | Raise it if the far player is often missed; lower it if live mode can't keep up |
| `--conf`            | 0.15                                      | Raise it if you see boxes on things that aren't people                          |
| `--tracker`         | `bytetrack.yaml`                          | Try `botsort.yaml` if IDs switch a lot                                          |
| `--device`          | auto                                      | Force `cpu` if MPS gives errors                                                 |
| `--min-move`        | 3.0                                       | Lower it to lock on faster; raise it if a ball kid gets picked                  |
| `--net-y`           | 0.45                                      | Uncalibrated only: where the net is, as a fraction of frame height              |
| `--trail`           | 1.5                                       | Trail length in seconds                                                         |
| `--singles-corners` | off                                       | You clicked the singles corners instead of the doubles corners                  |
| `--show-court`      | off                                       | Draw the calibrated lines, to check calibration                                 |
| `--no-cut-detect`   | off                                       | Cut detection keeps pausing on a view you know is right                         |
| `--start`, `--end`  | whole video                               | Files only: process just part of the video                                      |
| `--region`          | drag to select                            | Screen capture: reuse a region from a previous run                              |
| `--no-window`       | off                                       | Live: run without a window, e.g. to feed the CSV to another program             |

### Constants in the code

| Constant                                          | Value         | Effect                                                   |
| ------------------------------------------------- | ------------- | -------------------------------------------------------- |
| `PLAY_AREA_SIDE_MARGIN` / `PLAY_AREA_BACK_MARGIN` | 4 m / 8 m     | How far outside the lines someone can be and still count |
| `MAX_PLAUSIBLE_SPEED`                             | 11 m/s        | Faster movements are treated as glitches                 |
| `LivePlayer.SMOOTH_TAU`                           | 0.1 s         | Live smoothing: lower = less lag, more wobble            |
| `CourtViewCheck.CONTRAST`                         | 12            | How much brighter than the court a line must be          |
| `DEFAULTS`                                        | see section 2 | Model and input size for each mode                       |

---

## 15. How it was tested

### The synthetic test

Testing on real footage can't tell you whether an answer is *right*, because
nobody knows exactly where the players really were. So the main test uses a
**synthetic** video where the true positions are known exactly:

- A court drawn in perspective from a known homography.
- Two "players" moving along known zig-zag paths (sine waves) behind each
  baseline.
- Distractors: an umpire, two line judges, eleven spectators (all standing still
  with jittery boxes), and a ball kid who runs for one second and then stops.
- Things that go wrong in real footage: the near player's track ID changes at
  6 s, the far player goes undetected for 10 frames, and at 6.7 s the picture
  cuts to a close-up photo of real people for 1 second, after which both players
  come back with new track IDs.

The YOLO step was swapped for a fake detector that returns the known boxes. It
reads each frame's number from a small black-and-white barcode drawn in the
corner, so it still works when live mode skips frames. Everything after
detection (selection, calibration, cut detection, smoothing, speed, drawing,
CSV) is the real code.

Results:

| Check                             | Recorded                  | Live          | Live, slow detector (80 ms/frame) |
| --------------------------------- | ------------------------- | ------------- | --------------------------------- |
| Right person picked on both sides | ✓                         | ✓             | ✓                                 |
| Anyone tracked during the cut     | No                        | No            | No                                |
| Time to first lock-on             | 0 s                       | 1.5 s         | 1.5 s                             |
| Re-lock after the cut             | 0.07 s                    | 0.07 s        | 0.07 s                            |
| Mean position error (near / far)  | 0.04 / 0.07 m             | 0.35 / 0.46 m | 0.24 / 0.33 m                     |
| Frames run through the detector   | 268 of 270 non-cut frames | 268 of 270    | 91 of 270                         |
| Wall-clock time for the 10 s clip | —                         | 10.0 s        | 10.1 s                            |

The 2 frames missing in the first two columns are the cut detector waiting for
3 good frames in a row after the cut (section 10). That wait is also the
0.07 s re-lock time; the players were picked up on the very first frame
tracking resumed. The larger live position error is the 0.1 s smoothing lag
from section 9.4. The slow-detector run shows frame skipping working: with only
about a third of frames processed, live mode stayed in real time and still
followed both players.

### The real detector

The YOLO and ByteTrack code path was run, in both modes, on a short panning clip
made from a sample photo that ships with Ultralytics. It found and tracked the
people with stable IDs, using Apple's GPU (MPS) on an M2.

### Not yet tested

- Real tennis footage.
- Screen capture and webcams (they need macOS permission prompts, so they
  weren't run automatically).

---

## 16. Known limitations

- **One fixed camera view.** Calibration describes one camera position. If the
  camera pans or zooms, tracking pauses until you press `c`.
- **Near and far, not names.** The script doesn't recognise who is who, so the
  labels swap when the players change ends.
- **Singles only.** It picks one player per side; doubles would need two.
- **The far player is small.** They are the most likely to be missed. Bigger
  `--imgsz` or a bigger model helps, at the cost of speed.
- **Live lock-on takes about 1.5 s** of active play at the start, because scores
  have to build up first.
- **Live positions lag by about 0.1 s,** and live distance reads about 7% low.
- **Changeovers.** When players walk to their chairs they may leave the play
  area and drop out of tracking until play resumes.
- **The ball isn't tracked.**
- **Protected streams.** Some paid streaming services show up black in screen
  captures. If that happens, use a stream URL or a different source.
- **Broadcast delay.** A TV or internet stream already runs some seconds behind
  the real match. The tracker can't remove that delay; it only adds its own
  small lag on top.

---

## 17. Troubleshooting

| Symptom                                     | Likely cause and fix                                                                                                               |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| No players for the first few seconds (live) | Normal: scores need about 1.5 s of play. Lower `--min-move` to lock on faster.                                                     |
| A ball kid or line judge gets picked        | Calibrate (`--calibrate`) so the play area filter works; raise `--min-move`.                                                       |
| The far player keeps disappearing           | Raise `--imgsz` (1280) or use `--model yolo11s.pt`.                                                                                |
| Live mode shows a low fps                   | Use `yolo11n.pt` and lower `--imgsz` (640). Close other heavy apps.                                                                |
| "paused" is shown all the time              | The camera view changed since calibration: press `c`. If the view is right, use `--no-cut-detect`.                                 |
| No tracker window after calibrating (live)  | Watch the terminal status lines. If the video fills the screen there's no room for the window: make the player smaller.            |
| "court lines aren't clear enough..."        | Recalibrate on a frame where the lines are clearly visible, or ignore it (tracking still works, just without cut detection).       |
| Screen capture is black                     | Allow screen recording for your terminal app in System Settings → Privacy & Security, or the stream is protected (see section 16). |
| Camera won't open                           | Allow camera access for your terminal app; try index `1` instead of `0`.                                                           |
| A message about `lap` being installed       | Install everything first: `pip install -r requirements-tennis.txt`.                                                                |
| Wrong court position (minimap dots off)     | Recalibrate with `--show-court` and check the drawn lines sit on the real ones.                                                    |

---

## 18. Glossary

| Term                                 | Meaning                                                                                                           |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| **Bounding box**                     | A rectangle around a detected object, given by its top-left and bottom-right corners                              |
| **BGR**                              | The colour order OpenCV uses (blue, green, red), the reverse of the usual RGB                                     |
| **Body height**                      | The script's unit of movement: the height of a person's box, so near and far players can be compared              |
| **COCO**                             | The image dataset YOLO was trained on; 80 object classes, with "person" as class 0                                |
| **Confidence**                       | How sure the detector is about a box, from 0 to 1                                                                 |
| **Exponential moving average (EMA)** | Smoothing where each new value pulls the average part of the way towards it; recent values count most             |
| **FPS**                              | Frames per second                                                                                                 |
| **Frame**                            | One still image in a video                                                                                        |
| **Homography**                       | A 3×3 matrix that maps points on one flat surface (the court in the image) to another (the real court)            |
| **ID switch**                        | When the tracker gives the same person a new track ID                                                             |
| **imgsz**                            | The size the frame is shrunk to before going into YOLO                                                            |
| **IoU**                              | Intersection over union: how much two boxes overlap, from 0 (not at all) to 1 (identical)                         |
| **Kalman filter**                    | A method for estimating position and velocity from noisy measurements and predicting where something will be next |
| **MPS**                              | Metal Performance Shaders: lets PyTorch run neural networks on a Mac's GPU                                        |
| **Normal**                           | The direction at right angles to a line                                                                           |
| **Offline / online**                 | Processing with the whole recording available vs. one frame at a time as it arrives                               |
| **Thread**                           | A part of a program that runs at the same time as the rest; here, the frame reader                                |
| **Track / track ID**                 | One person followed across frames, and the number the tracker gives them                                          |
| **YOLO**                             | "You Only Look Once", a fast family of object-detection neural networks                                           |
