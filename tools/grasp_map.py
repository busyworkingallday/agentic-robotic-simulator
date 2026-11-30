#!/usr/bin/env python3
"""Grasp success map of a program skill: the measuring step of a refinement round (docs/grasp-refine.md).

  tools/lab_day.sh grasp-map plush          # on the arm: guided trials over the pink tray's grid cells
  tools/lab_day.sh grasp-map block
  tools/grasp_map.py report --object plush  # outputs/grasp_map/plush.png (+ .json): one panel per version
  tools/grasp_map.py import-auto outputs/261127-auto --label 1127-auto   # 11/27 scripted grasps as block trials
  tools/grasp_map.py demos outputs/261130-plush      # operator demonstrations in the program's parameters

Run (lerobot env, follower + D455, the task server's rig options): cells of CELL_M in the pink tray, inside the safe
grasp zone and far enough from the rim for the object. Per trial the console names the cell (also drawn on the D455
image, outputs/grasp_map/next.png and a preview window when there is a display); the operator places the object and
presses g. D455 look at park -> the program grasp (RealArm.pick: logged to outputs/grasp_trials.jsonl at the
detected position, with the cell) -> success: lift, hold, put it back where it stood and go home; a miss opens and
goes home. --label names the parameter set (the version compared in the report). Each object is grasped where the
D455 sees it, so a cell's trials are binned by the detected position, not the requested one.

Demos: leader demonstrations (tools/lab_day.sh plush / grasp) at the cells that fail. Per episode the commanded grasp
centre at the close (review frames.close, sag-corrected) relative to the D455 target, in the plan's own parameters
(plush: radial_mm / tangential_mm / below_top_mm of configs/real_plush.json "grasp"; block: radial / tangential mm
from the block centre), with the gripper opening before the close and the reading after the lift. The medians are
what the operator did there: the input of the next parameter version.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from agentic_sim import grasp_trials as T  # noqa: E402

OUT = ROOT / "outputs/grasp_map"
MARGIN_M = {"block": 0.025, "plush": 0.050}   # cell centre to the inner rim: half the object plus clearance
YAWS = {"block": [None], "plush": [0, 60, 120]}   # plush: tram heading asked of the operator (deg, 0 = forward)
TRAY_RIM_Z = 0.023


def tray_polygons(cam, quads) -> dict:
    return {name: cam.on_plane(np.asarray(q, float), TRAY_RIM_Z)[:, :2] for name, q in quads.items()}


def grid_cells(poly, zone, size=T.CELL_M, margin=0.025) -> list:
    """Cells (i, j) whose centre lies inside the polygon at least margin from its edges and inside the zone."""
    import cv2
    from finals_reach import in_zone
    poly = np.asarray(poly, np.float32)
    (x0, y0), (x1, y1) = poly.min(0), poly.max(0)
    out = []
    for i in range(int(math.floor(x0 / size)), int(math.ceil(x1 / size))):
        for j in range(int(math.floor(y0 / size)), int(math.ceil(y1 / size))):
            c = ((i + 0.5) * size, (j + 0.5) * size)
            if cv2.pointPolygonTest(poly, c, True) >= margin and in_zone(zone, *c):
                out.append((i, j))
    return out


def overlay(bgr, cam, cells, current, size, z=0.03):
    import cv2
    img = bgr.copy()
    for c in cells:
        i, j = c
        sq = cam.project([[i * size, j * size, z], [(i + 1) * size, j * size, z],
                          [(i + 1) * size, (j + 1) * size, z], [i * size, (j + 1) * size, z]]).astype(np.int32)
        cv2.polylines(img, [sq], True, (0, 220, 255) if c == current else (200, 200, 200), 3 if c == current else 1,
                      cv2.LINE_AA)
        if c == current:
            m = sq.mean(0).astype(int)
            cv2.putText(img, f"{i},{j}", (int(m[0]) - 14, int(m[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 220, 255), 2, cv2.LINE_AA)
    return img


def run(args) -> int:
    from real_route import Terminal, real_devices
    from real_task_server import RealArm, ServerTerminal
    obj = args.object
    name = "玩偶" if obj == "plush" else "方塊"
    session = time.strftime("%y%m%d-%H%M%S")
    with Terminal() as raw:
        term = ServerTerminal(raw)
        term.say(f"抓取成功率地圖（{name}，版本 {args.trial_label or '預設'}）。開扭力前確認：follower 在停放位、扭力關；"
                 f"米盤淨空；工作區淨空；粉盤只放這次要試的{name}。Esc 原地暫停。")
        if term.choose("y 開始（開扭力）／n 離開", {"y": "開始", "n": "離開"}) != "y":
            return 0
        with real_devices(args.config, "right", leader=False) as (_, follower, refs, hz):
            arm = RealArm(args, follower, refs, hz, term)
            try:
                trials(arm, args, term, session)
            finally:
                arm.close()
    report(argparse.Namespace(log=args.trial_log, object=obj, versions=None, cell_mm=args.cell_mm,
                              trays=args.trays, pose=args.pose, out=None))
    return 0


def trials(arm, args, term, session):
    obj, size = args.object, args.cell_mm / 1000
    name = "玩偶" if obj == "plush" else "方塊"
    polys = tray_polygons(arm.cam, arm.quads)
    cells = grid_cells(polys["pink"], arm.zone, size, MARGIN_M[obj])
    if args.cells:
        wanted = {tuple(int(v) for v in c.split(",")) for c in args.cells}
        cells = [c for c in cells if c in wanted]
    yaws = YAWS[obj]
    args.per_cell = args.per_cell or (len(yaws) if obj == "plush" else 2)
    order = [(c, yaws[(k + r) % len(yaws)]) for r in range(args.per_cell) for k, c in enumerate(cells)]
    term.say(f"{len(cells)} 格 × {args.per_cell} 次 = {len(order)} 次。格子 {size * 1000:.0f} mm：{cells}")
    window = None
    arm.scan()
    done = 0
    for n, (c, yaw) in enumerate(order):
        x, y = (c[0] + 0.5) * size, (c[1] + 0.5) * size
        if arm.last_bgr is not None:
            img = overlay(arm.last_bgr, arm.cam, cells, c, size)
            OUT.mkdir(parents=True, exist_ok=True)
            import cv2
            cv2.imwrite(str(OUT / "next.png"), img)
            if window is not False:
                try:
                    if window is None:
                        from finals_reach import Window
                        window = Window("grasp map")
                    window.show(img, force=True)
                except Exception:  # noqa: BLE001 - no display: the PNG is enough
                    window = False
        how = "車身朝向約 {}°（0° = 朝正前方）、坐正".format(yaw) if yaw is not None else "朝向隨意"
        term.say(f"[{n + 1}/{len(order)}] {name}放到格 {c[0]},{c[1]}（x {x * 1000:.0f} mm、y {y * 1000:.0f} mm，"
                 f"畫面黃框），{how}。")
        key = term.choose("g 抓取／s 跳過這次／q 結束", {"g": "抓取", "s": "跳過", "q": "結束"})
        if key == "q":
            break
        if key != "g":
            continue
        blocks, _, _ = arm.scan()
        cands = [b for b in blocks if (b["color"] == "plush") == (obj == "plush")
                 and (obj == "plush" or b.get("tray") == "pink")]
        if not cands:
            term.say(f"D455 沒看到{name}，這次不算。")
            continue
        target = min(cands, key=lambda b: math.hypot(b["x"] - x, b["y"] - y))
        off = math.hypot(target["x"] - x, target["y"] - y) * 1000
        if off > size * 1000:
            term.say(f"看到的{name}離格子中心 {off:.0f} mm：照實際位置記錄。")
        ok, info = arm.pick(target, trial={"source": "grasp-map", "cell": list(c), "session": session,
                                           "asked_yaw_deg": yaw})
        done += 1
        term.say(f"→ {'成功' if ok else '失敗：' + str(info.get('reason'))}（夾爪 {info.get('gripper_pct')}）")
        if ok:
            arm.put_back()
        else:
            arm.home()          # a miss rests at the start pose: park before the operator places the next one
    term.say(f"本輪 {done} 次，紀錄在 {args.trial_log}")


def load_rig(trays_path, pose_path):
    from agentic_sim.real_place import camera_from_pose
    try:
        quads = json.loads(Path(trays_path).read_text())["quads"]
        return tray_polygons(camera_from_pose(pose_path), quads)
    except (OSError, KeyError, ValueError):
        return None


def report(a) -> int:
    trials = T.load(a.log, a.object, a.versions)
    if not trials:
        print(f"no {a.object} trials in {a.log}")
        return 1
    zones = sorted((ROOT / "outputs/d455").glob("safe_zone_*.json"))
    zone = json.loads(zones[0].read_text()) if zones else None
    out = Path(a.out) if a.out else OUT / f"{a.object}.png"
    size = a.cell_mm / 1000
    summary = T.draw(trials, out, size, load_rig(a.trays, a.pose), zone, title=a.object)
    rows = T.table(summary, size)
    out.with_suffix(".json").write_text(json.dumps(
        {"object": a.object, "cell_mm": a.cell_mm,
         "versions": {k: {"success": v["success"], "trials": v["trials"]} for k, v in summary.items()},
         "cells": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k or '-'}: {v['success']}/{v['trials']}")
    names = list(summary)
    print("cell (x, y mm)  " + "  ".join(names))
    for r in rows:
        print(f"({r['x_mm']:4d}, {r['y_mm']:4d})    " + "  ".join(f"{r[k][0]}/{r[k][1]}" for k in names))
    print(out)
    return 0


def import_auto(a) -> int:
    """11/27-style scripted rounds (tools/auto_collect.py): the S episodes' grasps succeeded (target pixel on the
    block top -> mount), the misses are the session's lines in outputs/d455/auto_failures.jsonl."""
    from agentic_sim.real_place import camera_from_pose
    session = Path(a.session)
    cam = camera_from_pose(a.pose)
    have = {(r.get("session"), r.get("episode")) for r in T.load(a.log) if r.get("source") == "auto"}
    rows = []
    for line in (session / "index.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r["episode"].startswith("S") or not r.get("success"):
            continue
        d = json.loads((session / "episodes" / r["episode"] / "review.json").read_text())["target"]["d455"]
        x, y = cam.on_plane(np.array([d["pixel"]], float), a.top_z)[0][:2]
        rows.append({"episode": r["episode"], "color": r["color"], "x": float(x), "y": float(y),
                     "yaw_deg": d.get("yaw_deg"), "success": True, "reason": ""})
    failures = Path(a.failures)
    for line in (failures.read_text().splitlines() if failures.exists() else []):
        r = json.loads(line)
        if Path(r.get("session", "")).name != session.name:
            continue
        rows.append({"episode": r["episode"], "color": r["color"], "x": r["x"], "y": r["y"],
                     "yaw_deg": r.get("yaw_deg"), "success": False, "reason": r.get("why", "missed"),
                     "gripper_pct": r.get("gripper_after_lift")})
    new = [r for r in rows if (session.name, r["episode"]) not in have]
    for r in new:
        T.record({"object": "block", **r, "version": a.label, "method": "program", "source": "auto",
                  "session": session.name}, a.log)
    print(f"{len(new)} trials added ({sum(r['success'] for r in new)} successes), {len(rows) - len(new)} already in")
    return 0


def demo_offsets(ep: Path, model, corr, cam, pan_xy, arm="right") -> dict | None:
    """Where one demonstration closed, in the program's parameters (see the module doc), or None."""
    from agentic_sim.real_place import EDGE_M
    from agentic_sim.real_plush import CENTRE_TO_FIXED_M, grasp_params
    review = json.loads((ep / "review.json").read_text(encoding="utf-8"))
    frames = review.get("frames") or {}
    d = ((review.get("target") or {}).get("d455")) or {}
    if "close" not in frames or not d:
        return None
    rows = [json.loads(line) for line in (ep / "control.jsonl").read_text().splitlines() if line.strip()]
    k = min(frames["close"]["frame"], len(rows) - 1)
    cmd = rows[k]["arms"][arm]["command"]
    p = model.ee(cmd)
    p = p - corr(p)
    plush = d.get("object") == "plush" or d.get("color") == "plush"
    if plush:
        ref = np.asarray(d.get("head_mm") or (d["x_mm"], d["y_mm"]), float) / 1000
    elif "pixel" in d:
        ref = cam.on_plane(np.asarray([d["pixel"]], float), EDGE_M)[0][:2]
    else:
        return None
    r = math.atan2(ref[1] - pan_xy[1], ref[0] - pan_xy[0])
    u, t = np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])
    dxy = p[:2] - ref
    opened = max(float(rows[i]["arms"][arm]["command"]["gripper"]) for i in range(0, k + 1))
    lift = (frames.get("lift") or {}).get("frame")
    held = rows[min(lift, len(rows) - 1)]["arms"][arm].get("readback", {}).get("gripper") if lift is not None else None
    out = {"episode": ep.name, "object": "plush" if plush else "block", "x_mm": round(float(ref[0]) * 1000, 1),
           "y_mm": round(float(ref[1]) * 1000, 1), "yaw_deg": d.get("yaw_deg"), "open_pct": round(opened, 1),
           "held_pct": None if held is None else round(float(held), 1)}
    if plush:
        g = grasp_params()
        shift = (g["head_radius_mm"] + g["fixed_clear_mm"]) - CENTRE_TO_FIXED_M * 1000
        out |= {"radial_mm": round(float(dxy @ u) * 1000 + shift, 1), "tangential_mm": round(float(dxy @ t) * 1000, 1),
                "below_top_mm": round(float(d["height_mm"]) - float(p[2]) * 1000, 1), "upright": d.get("upright")}
    else:
        out |= {"radial_mm": round(float(dxy @ u) * 1000, 1), "tangential_mm": round(float(dxy @ t) * 1000, 1),
                "z_mm": round(float(p[2]) * 1000, 1)}
    return out


def demos(a) -> int:
    from finals_reach import load_pose  # noqa: F401  (the rig modules on the path)
    from agentic_sim.real_kinematics import ArmModel, find_calibration
    from agentic_sim.real_place import camera_from_pose, make_corr
    model = ArmModel.from_file(find_calibration(a.follower_id), ROOT)
    cam, corr = camera_from_pose(a.pose), make_corr(a.corr)
    eps = sorted(p for p in (Path(a.session) / "episodes").iterdir() if (p / "review.json").exists())
    rows = [r for r in (demo_offsets(ep, model, corr, cam, tuple(model.pan_origin[:2])) for ep in eps) if r]
    if not rows:
        print(f"no demonstrations with a close mark in {a.session}")
        return 1
    keys = [k for k in ("radial_mm", "tangential_mm", "below_top_mm", "z_mm", "open_pct", "held_pct") if k in rows[0]]
    print("episode   x_mm   y_mm  " + "  ".join(keys))
    for r in rows:
        print(f"{r['episode']:7s} {r['x_mm']:6.0f} {r['y_mm']:6.0f}  " + "  ".join(f"{r[k]}" for k in keys))
    med = {k: round(float(np.median([r[k] for r in rows if r[k] is not None])), 1)
           for k in keys if any(r[k] is not None for r in rows)}
    print(f"median of {len(rows)}: {med}")
    out = OUT / f"demos-{Path(a.session).name}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"session": Path(a.session).name, "median": med, "episodes": rows}, ensure_ascii=False,
                              indent=1), encoding="utf-8")
    print(out)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("report", "import-auto", "demos"):
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("command")
        ap.add_argument("session", nargs="?")
        ap.add_argument("--object", choices=("block", "plush"), default="block")
        ap.add_argument("--log", default=str(T.LOG))
        ap.add_argument("--versions", nargs="+", help="report only these versions (in this order of appearance)")
        ap.add_argument("--cell-mm", type=float, default=T.CELL_M * 1000)
        ap.add_argument("--trays", default=str(ROOT / "outputs/261125-trays/trays.json"))
        ap.add_argument("--pose", default=str(ROOT / "outputs/d455/pose_261125.json"))
        ap.add_argument("--out")
        ap.add_argument("--label", default="1127-auto")
        ap.add_argument("--failures", default=str(ROOT / "outputs/d455/auto_failures.jsonl"))
        ap.add_argument("--top-z", type=float, default=0.0345, help="block top above the table (m): pixel -> mount")
        ap.add_argument("--follower-id", default="my_awesome_follower_arm")
        ap.add_argument("--corr", default="21,-1.3,20")
        a = ap.parse_args(argv)
        if a.command == "report":
            return report(a)
        if not a.session:
            ap.error(f"{a.command} needs the session directory")
        return demos(a) if a.command == "demos" else import_auto(a)
    from real_task_server import parser
    ap = parser(__doc__)
    ap.add_argument("object", choices=("block", "plush"))
    ap.add_argument("--per-cell", type=int, help="trials per cell (default: the plush 3, one per heading; a block 2)")
    ap.add_argument("--cell-mm", type=float, default=T.CELL_M * 1000)
    ap.add_argument("--cells", nargs="+", help="only these cells, e.g. 5,3 6,3")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
