#!/usr/bin/env python3
"""
download_new_matches.py - add the matches in new_matches.csv to the project and download them.

new_matches.csv lists full-match YouTube uploads that pass every check worth_tracking.py can
make before tracking: a Kalshi match market that settled, traded while the match was on and
had a median bid-ask spread of at most 2.5c, and a Match Charting Project chart of the match.

For each match this script
  1. adds a row to tennis_kalshi_matches.csv if the Kalshi event isn't there yet (numbered
     after the last row) and writes that number back into new_matches.csv,
  2. downloads its Kalshi prices to odds_data/ (download_tennis_prices.py),
  3. downloads the video as 720p MP4 to ~/Desktop/Tennis Matches/NNN_<tournament>_<round>_<players>.mp4,
     the same way mac_download_tennis.py did.

Videos with the changeovers and set breaks edited out can't be lined up with the prices, so the
`broadcast` column guesses which uploads are complete from the seconds of video per charted
point: full (40 s or more), maybe (37-40 s), edited (under 37 s). Full broadcasts are downloaded
first and edited ones only with --all.

  python download_new_matches.py --list        # what would be downloaded; changes nothing
  python download_new_matches.py --limit 3     # try the first 3
  python download_new_matches.py               # every full and maybe broadcast
  python download_new_matches.py --evict       # make room by offloading finished downloads to iCloud

Already-downloaded videos (on this Mac or only in iCloud) are skipped, so it's safe to stop and
rerun; failed downloads are retried on the next run.

Needs yt-dlp (pip install -r requirements.txt), node on PATH for YouTube's JS challenge, and
Chrome signed in to YouTube (cookies are read from Chrome; --no-cookies turns that off).
yt-dlp's --remote-components ejs:github fetches its small JS challenge solver from GitHub.

Afterwards, for the new numbers:
  python splice_footage.py --only 461 462 ...   # where the match starts and ends
  python track_all.py frames --usable-only      # then calibrate and run, as usual
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import download_tennis_prices as prices

HERE = Path(__file__).resolve().parent
NEW = HERE / "new_matches.csv"
MATCHES = HERE / "tennis_kalshi_matches.csv"
VIDEOS = Path.home() / "Desktop" / "Tennis Matches"
LOG = VIDEOS / "download_new_matches_log.txt"
MB_PER_MIN = 8.0        # 720p YouTube video took 5-7.5 MB a minute on earlier downloads
MIN_FREE_GB = 5.0       # always leave this much free (below ~5 GB macOS starts evicting the project)
TIER = {"full": 0, "maybe": 1, "edited": 2}
DATALESS = 0x40000000   # st_flags bit for a file that lives only in iCloud
FORMAT = "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv*[height<=720]+ba/best"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def video_name(row):
    """'461_Wimbledon_Round_2_Carlos_Alcaraz_vs_Oliver_Tarvet.mp4', like the earlier downloads."""
    text = f"{row['n']}_{row['tournament']}_{row['round']}_{row['players']}"
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", text)).strip("_") + ".mp4"


def existing_video(n):
    """The video file for number n ('461'), on this Mac or only in iCloud, or None."""
    hits = [p for p in VIDEOS.glob(f"{n}_*.mp4") if p.stat().st_size > 0]
    return hits[0] if hits else None


def free_gb():
    return shutil.disk_usage(VIDEOS).free / 1e9


def size_gb(row):
    return float(row["video_minutes"] or 180) * MB_PER_MIN / 1000


def add_to_match_list(todo):
    """Give every match a row (and number) in tennis_kalshi_matches.csv. Returns how many were added."""
    fields, listed = read_csv(MATCHES)
    number = {r["kalshi_event"]: str(i).zfill(3) for i, r in enumerate(listed, 1) if r["kalshi_event"]}
    added = []
    for row in todo:
        if row["kalshi_event"] in number:
            row["n"] = number[row["kalshi_event"]]
            continue
        row["n"] = str(len(listed) + len(added) + 1).zfill(3)
        number[row["kalshi_event"]] = row["n"]
        added.append(row)
    if added:
        with open(MATCHES, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
        with open(MATCHES, "a", newline="", encoding="utf-8") as f:
            if needs_newline:
                f.write("\n")
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            w.writerows(added)
    return len(added)


def download_prices(todo):
    for row in todo:
        if (prices.OUTPUT_DIR / f"{row['kalshi_event']}.csv").exists():
            continue
        try:
            print(f"  prices {row['n']} {row['kalshi_event']}: {prices.download(row)} minutes")
        except Exception as e:  # noqa: BLE001 - keep going; worth_tracking.py reports what's missing
            print(f"  prices {row['n']} {row['kalshi_event']}: FAILED ({e})")


def ytdlp_command(cookies):
    cmd = [sys.executable, "-m", "yt_dlp", "-f", FORMAT, "--remux-video", "mp4", "--no-overwrites",
           "--sleep-interval", "5", "--max-sleep-interval", "15", "--remote-components", "ejs:github"]
    if cookies:
        cmd += ["--cookies-from-browser", "chrome"]
    for runtime in ("deno", "node"):
        if shutil.which(runtime):
            cmd += ["--js-runtimes", runtime]
            break
    else:
        print("WARNING: no node or deno on PATH; YouTube's challenge will likely fail.")
    try:
        import imageio_ffmpeg
        cmd += ["--ffmpeg-location", imageio_ffmpeg.get_ffmpeg_exe()]
    except ImportError:
        if not shutil.which("ffmpeg"):
            print("WARNING: no ffmpeg (pip install imageio-ffmpeg); video and audio can't be merged.")
    try:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass
    return cmd


def evict(paths):
    """Offload finished downloads that iCloud has already uploaded. Returns the paths still local."""
    left = []
    for p in paths:
        subprocess.run(["brctl", "evict", str(p)], capture_output=True)
        if not (p.exists() and p.stat().st_flags & DATALESS):
            left.append(p)
    return left


def make_room(need_gb, done, use_evict, wait_min):
    """True once need_gb fits above MIN_FREE_GB, evicting this run's downloads if allowed."""
    deadline = time.time() + wait_min * 60
    while free_gb() - need_gb < MIN_FREE_GB:
        if not use_evict:
            return False
        done[:] = evict(done)
        if free_gb() - need_gb >= MIN_FREE_GB:
            break
        if time.time() > deadline or not done:
            return False
        print(f"  waiting for iCloud to finish uploading ({free_gb():.1f} GB free) ...")
        time.sleep(60)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="show what would be downloaded and stop")
    p.add_argument("--all", action="store_true", help="also download likely-edited videos")
    p.add_argument("--limit", type=int, default=0, help="download at most this many videos")
    p.add_argument("--no-cookies", action="store_true", help="don't read YouTube cookies from Chrome")
    p.add_argument("--evict", action="store_true",
                   help="when space runs low, offload this run's finished downloads to iCloud")
    p.add_argument("--wait", type=float, default=30, help="minutes to wait for iCloud uploads with --evict")
    args = p.parse_args()

    fields, rows = read_csv(NEW)
    todo = [r for r in rows if args.all or r["broadcast"] != "edited"]
    todo.sort(key=lambda r: (TIER.get(r["broadcast"], 3), float(r["spread"] or 1)))

    if args.list:
        print(f"{'n':>4}  {'broadcast':9} {'s/pt':>5} {'spread':>6} {'min':>4}  have  match")
        for r in todo:
            have = "yes" if r["n"] and existing_video(r["n"]) else "-"
            print(f"{r['n'] or 'new':>4}  {r['broadcast']:9} {r['s_per_pt']:>5} {r['spread']:>6} "
                  f"{r['video_minutes']:>4}  {have:4}  {r['year']} {r['tournament']} {r['round']}: {r['players']}")
        need = [r for r in todo if not (r["n"] and existing_video(r["n"]))]
        print(f"\n{len(need)} to download, about {sum(map(size_gb, need)):.0f} GB; {free_gb():.1f} GB free "
              f"(keeping {MIN_FREE_GB:.0f} GB free)." + ("" if args.all else " Add --all for the likely-edited ones."))
        return 0

    VIDEOS.mkdir(parents=True, exist_ok=True)
    added = add_to_match_list(todo)
    with open(NEW, "w", newline="", encoding="utf-8") as f:   # keep the numbers for the next run
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"tennis_kalshi_matches.csv: {added} new rows. Kalshi prices:")
    download_prices(todo)

    cmd = ytdlp_command(not args.no_cookies)
    need = [r for r in todo if not existing_video(r["n"])]
    if args.limit:
        need = need[: args.limit]
    print(f"\nVideos: {len(todo) - len([r for r in todo if not existing_video(r['n'])])} already here, "
          f"{len(need)} to download, {free_gb():.1f} GB free")
    done, ok, failed = [], [], []
    with open(LOG, "a", encoding="utf-8") as log:
        for i, r in enumerate(need, 1):
            if not make_room(size_gb(r), done, args.evict, args.wait):
                print(f"\nStopped: {r['n']} needs ~{size_gb(r):.1f} GB and only {free_gb():.1f} GB is free "
                      f"(keeping {MIN_FREE_GB:.0f} GB). Free some space or rerun with --evict.")
                break
            dest = VIDEOS / video_name(r)
            print(f"[{i}/{len(need)}] {r['n']} {r['year']} {r['tournament']} {r['round']}: {r['players']} "
                  f"({r['video_minutes']} min, {r['broadcast']})")
            log.write(f"\n=== {r['n']} {r['players']} {r['youtube_url']} ===\n")
            log.flush()
            proc = subprocess.run(cmd + ["-o", str(dest), r["youtube_url"]], stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode == 0 and dest.exists():
                ok.append(r["n"])
                done.append(dest)
            else:
                failed.append(r["n"])
                print(f"  FAILED (rc={proc.returncode}); see {LOG}")

    print(f"\nDownloaded {len(ok)}, failed {len(failed)}" + (f": {' '.join(failed)}" if failed else "")
          + (". Rerun to retry." if failed else "."))
    if ok:
        print("Next:\n  python splice_footage.py --only " + " ".join(ok) +
              "\n  python worth_tracking.py\n  python track_all.py frames --usable-only   # then calibrate, run")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
