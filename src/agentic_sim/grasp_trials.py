"""Grasp trials of the program skills and their success map (docs/grasp-refine.md).

Every program grasp on the real arm (task server, grasp-map rounds) appends one JSON line to LOG:
  time, object ("block" / "plush"), color, x / y (mount m, the detected target), yaw_deg, success, reason,
  gripper_pct, version (which parameter set ran: a refinement round's label), source, and extras (cell, plan, ...).

`summarize` counts successes per grid cell (CELL_M squares in the mount frame) and version; `draw` renders one
top-down panel per version (forward up, the base's left on the left, as the D455 coverage figures): cells coloured
by success rate with k/n, every trial as a dot (success) or a cross (miss), the tray outlines and the safe grasp arc.
Comparing two versions on the same cells is the before / after of a refinement round.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "outputs/grasp_trials.jsonl"
CELL_M = 0.04


def record(rec: dict, path=LOG) -> dict:
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load(path=LOG, obj=None, versions=None) -> list:
    path = Path(path)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if (obj is None or r.get("object") == obj)
            and (not versions or r.get("version") in versions)]


def cell_of(x, y, size=CELL_M) -> tuple:
    return int(math.floor(x / size)), int(math.floor(y / size))


def summarize(trials, size=CELL_M) -> dict:
    """{version: {"cells": {(i, j): [successes, trials]}, "success": k, "trials": n}} in first-seen version order."""
    out = {}
    for r in trials:
        v = out.setdefault(str(r.get("version", "")), {"cells": defaultdict(lambda: [0, 0]), "success": 0, "trials": 0})
        c = v["cells"][cell_of(r["x"], r["y"], size)]
        c[0] += bool(r["success"])
        c[1] += 1
        v["success"] += bool(r["success"])
        v["trials"] += 1
    for v in out.values():
        v["cells"] = dict(v["cells"])
    return out


def table(summary, size=CELL_M) -> list:
    """Per cell (centre mm) the k / n of every version: the rows of the before / after comparison."""
    cells = sorted({c for v in summary.values() for c in v["cells"]})
    return [{"cell": list(c), "x_mm": round((c[0] + 0.5) * size * 1000), "y_mm": round((c[1] + 0.5) * size * 1000),
             **{name: v["cells"].get(c, [0, 0]) for name, v in summary.items()}} for c in cells]


def draw(trials, path, size=CELL_M, trays=None, zone=None, title="", px_per_mm=2.0, focus="pink"):
    """One panel per version; trays: {name: N x 2 mount m polygon} (the view frames the trials and the focus tray);
    zone: finals_reach.safe_zone dict (orange arc)."""
    import cv2
    summary = summarize(trials, size)
    framed = [trays[focus]] if trays and focus in trays else list((trays or {}).values())
    pts = [(r["x"], r["y"]) for r in trials] + [tuple(p) for poly in framed for p in poly]
    if not pts:
        raise ValueError("no trials")
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1 = min(xs) - 0.03, max(xs) + 0.03
    y0, y1 = min(ys) - 0.03, max(ys) + 0.03
    k = px_per_mm * 1000
    w, h = int((y1 - y0) * k) + 1, int((x1 - x0) * k) + 1
    head = 46

    def to_px(x, y):                       # +x up, +y to the left
        return int(round((y1 - y) * k)), head + int(round((x1 - x) * k))

    panels = []
    for name, v in summary.items():
        img = np.full((h + head + 8, max(w, 260), 3), 255, np.uint8)
        for (i, j), (ok, n) in v["cells"].items():
            rate = ok / n
            colour = np.array((60, 60, 220)) * (1 - rate) + np.array((60, 180, 60)) * rate   # BGR red -> green
            a, b = to_px((i + 1) * size, (j + 1) * size), to_px(i * size, j * size)
            cv2.rectangle(img, a, b, tuple(int(c) for c in colour * 0.45 + 255 * 0.55), -1)
            cv2.rectangle(img, a, b, (190, 190, 190), 1)
            cv2.putText(img, f"{ok}/{n}", (a[0] + 4, a[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1,
                        cv2.LINE_AA)
        for name_, poly in (trays or {}).items():
            q = np.array([to_px(x, y) for x, y in poly], np.int32)
            cv2.polylines(img, [q], True, (150, 120, 230) if name_ == "pink" else (120, 170, 200), 2, cv2.LINE_AA)
        if zone:
            arc = [to_px(r * math.cos(math.radians(p)), r * math.sin(math.radians(p)))
                   for p, r in zip(zone["phi_deg"], zone["r_safe_m"])]
            cv2.polylines(img, [np.array(arc, np.int32)], False, (0, 120, 240), 2, cv2.LINE_AA)
        for r in trials:
            if str(r.get("version", "")) != name:
                continue
            p = to_px(r["x"], r["y"])
            if r["success"]:
                cv2.circle(img, p, 4, (60, 160, 40), -1, cv2.LINE_AA)
            else:
                cv2.drawMarker(img, p, (30, 30, 220), cv2.MARKER_TILTED_CROSS, 11, 2, cv2.LINE_AA)
        n = v["trials"]
        cv2.putText(img, f"{name or '-'}: {v['success']}/{n} ({100 * v['success'] / n:.0f}%)", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, f"{title}  cell {size * 1000:.0f} mm  up: +x  left: +y  dot ok  x miss  orange: safe zone", (8, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
        panels.append(img)
    hmax = max(p.shape[0] for p in panels)
    out = np.hstack([np.vstack([p, np.full((hmax - p.shape[0], p.shape[1], 3), 255, np.uint8)])
                     if p.shape[0] < hmax else p for p in panels])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out)
    return summary
