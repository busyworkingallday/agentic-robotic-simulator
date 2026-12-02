#!/usr/bin/env python3
"""Has the global D455 moved? Compare the table's ArUco markers (DICT_4X4_50) in a live or saved colour frame with a
reference frame of the same camera mount.

The depth is not used: it drifts with time and temperature (about +-3 %) with the camera untouched, so a height
read from depth cannot tell a bumped camera from a warm one. Marker pixels can: with the camera unmoved they stay
within a pixel.

  python tools/d455_moved.py --reference outputs/<set>/rgb.png --serial 038122250316
  python tools/d455_moved.py --reference outputs/<set>/rgb.png --image outputs/<other>/rgb.png

Exit status 0: not moved, 1: moved, 2: not enough markers to tell.
"""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

MOVED_PX = 2.0          # median marker shift above this = the camera moved
BUMPED_PX = 2.0         # one marker this far off the others' shift = that marker was moved, not the camera


def load(path):
    path = Path(path)
    if path.suffix == ".npz":
        return np.load(path)["bgr"]
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return img


def markers(bgr):
    """{id: centre (u, v) px} of the DICT_4X4_50 markers in a BGR frame."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).mean(0) for i, c in zip(ids.ravel(), corners)}


def compare(ref, now):
    """Per-marker shift (px) of the markers seen in both, the median shift vector and a verdict:
    'still', 'moved' or 'unknown' (fewer than 2 shared markers), plus the ids of markers moved on their own."""
    common = sorted(set(ref) & set(now))
    shifts = {i: now[i] - ref[i] for i in common}
    if len(common) < 2:
        return {"shared": common, "shifts": shifts, "median": None, "verdict": "unknown", "bumped": []}
    med = np.median(np.array(list(shifts.values())), axis=0)
    bumped = [i for i, s in shifts.items() if np.linalg.norm(s - med) > BUMPED_PX]
    verdict = "moved" if np.linalg.norm(med) > MOVED_PX else "still"
    return {"shared": common, "shifts": shifts, "median": med, "verdict": verdict, "bumped": bumped}


def capture(serial, warmup=30):
    import pyrealsense2 as rs
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipe = rs.pipeline()
    pipe.start(cfg)
    try:
        for _ in range(warmup):
            pipe.wait_for_frames(2000)
        return np.asanyarray(pipe.wait_for_frames(2000).get_color_frame().get_data()).copy()
    finally:
        pipe.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, help="colour frame (png, or npz with 'bgr') of the set in use")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--serial", help="live D455 serial")
    src.add_argument("--image", help="saved colour frame to check instead of a live one")
    ap.add_argument("--save", help="also write the checked frame here (png)")
    args = ap.parse_args()

    now_img = capture(args.serial) if args.serial else load(args.image)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.save, now_img)
    ref, now = markers(load(args.reference)), markers(now_img)
    r = compare(ref, now)
    print(f"markers: reference {sorted(ref)}, now {sorted(now)}, shared {r['shared']}")
    for i, s in r["shifts"].items():
        print(f"  id {i}: du {s[0]:+.1f} dv {s[1]:+.1f} px  ({np.linalg.norm(s):.1f} px)"
              + ("  <- this marker moved on its own" if i in r["bumped"] else ""))
    if r["verdict"] == "unknown":
        print("verdict: unknown - fewer than 2 markers seen in both frames (clear the markers, check the light)")
        return 2
    m = r["median"]
    print(f"median shift {np.linalg.norm(m):.1f} px (du {m[0]:+.1f} dv {m[1]:+.1f}); "
          f"verdict: {'CAMERA MOVED - redo rig-setup from step 1' if r['verdict'] == 'moved' else 'camera still'}")
    return 1 if r["verdict"] == "moved" else 0


if __name__ == "__main__":
    sys.exit(main())
