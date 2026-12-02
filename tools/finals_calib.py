#!/usr/bin/env python3
"""D455 pose in the right follower's mount frame from the arm itself (after mounting or re-mounting the camera).

  tools/lab_day.sh d455-capture     # lerobot env: torque off, move the follower by hand to ~8 poses, Enter each
  tools/lab_day.sh d455-capture --auto --dry-run   # plan only: IK of the automatic poses + preview image, no motion
  tools/lab_day.sh d455-capture --auto             # torque on: park -> route -> each pose, held while it shoots
  tools/lab_day.sh d455-fit         # uv env (MuJoCo): fit -> outputs/d455/pose_<date>.json, then use POSE=...

Capture: per pose, the median of 8 aligned depth frames (colour pixels) and the follower reading. Spread the poses
over both trays and heights (gripper over the near / far part of each tray, arm high and low); keep hands out of
the D455 view while Enter is pressed. The first frame is taken with the arm at park for the table plane.

--auto: the same files, the arm placed by the program instead of by hand (poses a torque-off arm cannot hold). Park
frame first (torque off), then the taught park -> start route, then each target in AUTO_TARGETS_MM (grasp centre,
gripper closed like the fit's mesh, fingers radial, tilted from vertical only as far as the reach needs, up to 60 deg;
low targets via a point 12 cm up); the follower holds with torque while the frames are taken. The fit uses the follower readings, so the sag correction (--corr) only aims the poses.
Esc pauses (route menu); afterwards back to the start pose and the route home, torque off at park.

Fit: the SO-101 Menagerie meshes posed by the calibration-file joint map (agentic_sim.real_kinematics) against the
depth points of the arm, plus the bare table (z = -1.6 mm), Gauss-Newton on the 6 camera parameters from the previous
pose (--init). Reports the median point-to-mesh distance per pose.

The fit starts from --starts initial poses (the --init pose turned about the pan axis and shifted on the table) and
keeps the lowest residual. d455-restore levels height and tilt from the table, but the arm can sit differently against
the trays at another site or with another arm: on 12/01 (competition arm, practice room) the camera was 5 deg / 4 cm
from the lab pose; one start stopped near the lab pose at 10.1 mm and missed the blocks by ~4 cm, 15 starts found
8.6 mm and the aim checks agreed (both captures, same answer). A low residual alone does not prove the pose: the aim
checks (reach, corr-fit) do.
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

TABLE_Z = -0.0016
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# --auto targets, grasp centre mm in the mount frame, over the 11/25-12/01 tray layout (pink x 150..450 y +60..+280,
# beige x 140..480 y -250..0): near / far / sides of both trays, low (~4 cm over the rims) and high; all inside the
# SO-101 reach with a gripper tilted <= 60 deg (12/01 IK map).
AUTO_TARGETS_MM = [
    (180, 165, 70), (180, 165, 150), (300, 165, 150), (300, 165, 70), (350, 130, 110), (250, 240, 110), (250, 90, 110),
    (180, -60, 70), (180, -60, 150), (300, -60, 150), (300, -60, 70), (350, -130, 110), (280, -160, 110),
    (240, -110, 150),
]   # 12/01: (250, -200) and (180, -200) left the arm mostly outside the D455 view (fit residual 15 / 35 mm)
AUTO_TILTS = (15.0, 30.0, 45.0, 60.0)
LIFT_Z = 0.12      # low targets are entered and left through this height
SHOOT_FLUSH = 15   # frames dropped after a move (stale queue + the temporal filter) before the 8 that count

SCREEN_ITERS = 4     # fit: iterations from each start before the best one goes on
START_YAW_DEG = 4.0  # fit starts: the initial pose turned about the vertical through the pan axis by -/0/+ this
START_SHIFT_M = 0.025  # ... and shifted by this along +-x / +-y (or not)


def starts(R0, t0, count=15, pivot=(0.023, 0.021)):
    """Initial camera poses for the fit: the given one first, then turned about the vertical through the arm's pan axis
    and shifted on the table plane (what a re-mounted tripod gets wrong after d455-restore levels height and tilt)."""
    out = []
    c = np.array([pivot[0], pivot[1], 0.0])
    for yaw in (0.0, -START_YAW_DEG, START_YAW_DEG):
        a = math.radians(yaw)
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            out.append((Rz @ R0, Rz @ (t0 - c) + c + START_SHIFT_M * np.array([dx, dy, 0.0])))
    return out[:max(1, count)]


def _median_depth(frames):
    return np.median(np.stack([d for _, d in frames]), 0).astype(np.float32)


def capture(args):
    from agentic_sim.real_d455 import open_aligned
    from agentic_sim.real_hardware import check_devices, load_profile, open_follower
    profile = load_profile(args.config)
    check_devices(profile)
    (arm, pair), = profile["arms"].items()
    read, intr, stop = open_aligned(args.serial)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        with open_follower(arm, pair["follower"], managed=True, resume=True) as follower:
            if any(follower.torque_states().values()):
                sys.exit("follower torque is on: release it first (tools/lab_day.sh recover)")
            for _ in range(10):
                read()
            print("扭力關閉。第 1 筆：手臂在停放位（量桌面）。之後手扶 follower 擺姿勢、手離開畫面再按 Enter；輸入 q 結束。")
            while True:
                cmd = input(f"[{len(rows) + 1}] Enter 拍這個姿勢／q 結束：").strip().lower()
                if cmd == "q":
                    break
                reading = follower.read()
                frames = [read() for _ in range(8)]
                after = follower.read()
                moved = max(abs(after[j] - reading[j]) for j in ARM)
                if moved > 1.0:
                    print(f"  手臂在拍攝中動了 {moved:.1f}°，這筆不收，扶穩再拍")
                    continue
                depth = np.median(np.stack([d for _, d in frames]), 0).astype(np.float32)
                name = f"pose{len(rows):02d}"
                np.savez_compressed(out / f"{name}.npz", depth=depth, bgr=frames[-1][0])
                rows.append({"name": name, "reading": {j: float(reading[j]) for j in ARM}})
                print(f"  已拍 {name}：" + " ".join(f"{reading[j]:6.1f}" for j in ARM))
    finally:
        stop()
    (out / "capture.json").write_text(json.dumps({"intrinsics": intr, "serial": args.serial, "poses": rows,
                                                  "follower_id": pair["follower"]["id"],
                                                  "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(f"{len(rows)} 筆 → {out}；接著跑 tools/lab_day.sh d455-fit")
    return 0


def plan_auto(model, placer, start, grip, targets_mm):
    """IK only: [(target m, lift pose or None, at pose)] from the start pose, and the targets left out with the reason.
    A low target gets a lift pose LIFT_Z up; the arm leaves each point the way it came."""
    def solve(xyz, seed):
        for s in (seed, start):
            for tilt in AUTO_TILTS:
                r, _ = model.hover(xyz + placer.corr_at(xyz), model.radial(xyz), s, tilt)
                if r is not None:
                    return r | {"gripper": grip}
        return None

    plan, skipped, seed, prev = [], [], dict(start), dict(start)
    for x, y, z in targets_mm:
        xyz = np.array([x, y, z], float) / 1000
        at = solve(xyz, seed)
        lift = solve(np.array([xyz[0], xyz[1], LIFT_Z]), at or seed) if xyz[2] < LIFT_Z else None
        if at is None or (xyz[2] < LIFT_Z and lift is None):
            skipped.append(((x, y, z), "IK 無解"))
            continue
        legs = [prev, *([lift] if lift else []), at]
        if not all(placer.path_ok(a, b) for a, b in zip(legs, legs[1:])):
            skipped.append(((x, y, z), "從上一點過來的路徑太低"))
            continue
        plan.append((xyz, lift, at))
        seed, prev = at, (lift or at)
    return plan, skipped


def _project(pose, xyz):
    R, t = np.array(pose["mount_from_color"]["R"]), np.array(pose["mount_from_color"]["t"])
    K = pose.get("intrinsics_640x480") or pose["intrinsics"]
    pc = (np.asarray(xyz, float) - t) @ R
    return K["fx"] * pc[0] / pc[2] + K["cx"], K["fy"] * pc[1] / pc[2] + K["cy"]


def auto_capture(args):
    from agentic_sim.real_d455 import open_aligned
    from agentic_sim.real_kinematics import ArmModel, find_calibration
    from agentic_sim.real_place import Placer, hold_while, make_corr
    from agentic_sim.real_route import LAG_PER_SPEED, Driver, Track, follow, load_route, park_and_release

    data, track = load_route(Path(args.route))
    park, start, support = data["park"]["pose"], data["channel"]["command"], data["park_support"]
    model = ArmModel.from_file(find_calibration(data["calibrations"]["follower"]["id"]), ROOT)
    corr_at = make_corr(args.corr)
    placer = Placer(None, model, corr_at, speed=args.speed)
    grip = float(park["gripper"])     # closed: the fit's mesh has the jaw at 0
    targets = json.loads(Path(args.targets).read_text()) if args.targets else AUTO_TARGETS_MM
    plan, skipped = plan_auto(model, placer, start, grip, targets)
    print(f"自動姿勢 {len(plan)} 個（route {args.route}，補償 {args.corr}，速度 {args.speed:.0f}°/s）：")
    for i, (xyz, lift, at) in enumerate(plan, 1):
        print(f"  {i:2d}  目標 mm {np.round(xyz * 1000).astype(int).tolist()}  關節 "
              + " ".join(f"{at[j]:6.1f}" for j in ARM) + f"  指令處 mm {np.round(model.ee(at) * 1000).astype(int).tolist()}"
              + ("  經 12 cm" if lift else ""))
    for xyz, why in skipped:
        print(f"  略過 {list(xyz)}：{why}")
    if len(plan) < 8:
        sys.exit("可用的姿勢少於 8 個，不拍")

    if args.dry_run:
        import cv2
        read, _, stop = open_aligned(args.serial)
        try:
            for _ in range(SHOOT_FLUSH):
                bgr, _ = read()
        finally:
            stop()
        pose = json.loads(Path(args.pose).read_text())
        for i, (xyz, _, _) in enumerate(plan, 1):
            u, v = _project(pose, xyz)
            u0, v0 = _project(pose, [xyz[0], xyz[1], 0.0])
            cv2.line(bgr, (int(u0), int(v0)), (int(u), int(v)), (0, 255, 255), 1)
            cv2.circle(bgr, (int(u), int(v)), 5, (0, 0, 255) if xyz[2] < 0.1 else (255, 0, 0), -1)
            cv2.putText(bgr, str(i), (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        dest = Path(args.out).with_name(Path(args.out).name.replace("capture-", "plan-"))   # d455-fit takes capture-*
        dest.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest / "plan.png"), bgr)
        print(f"預覽（紅點低、藍點高，黃線到桌面的投影；相機位姿 {args.pose}）→ {dest / 'plan.png'}；沒有動手臂")
        return 0

    from real_route import Terminal, check_calibration, real_devices, run_dir
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def shoot(name, reading_fn, frames_fn, extra):
        before = reading_fn()
        frames = frames_fn()
        after = reading_fn()
        moved = max(abs(after[j] - before[j]) for j in ARM)
        if moved > 1.0:
            return f"拍攝中動了 {moved:.1f}°"
        np.savez_compressed(out / f"{name}.npz", depth=_median_depth(frames), bgr=frames[-1][0])
        rows.append({"name": name, "reading": {j: float(before[j]) for j in ARM}, **extra})
        return None

    read, intr, stop = open_aligned(args.serial)

    def grab():
        for _ in range(SHOOT_FLUSH):
            read()
        return [read() for _ in range(8)]

    try:
        with Terminal() as term:
            term.say("D455 自動拍攝：先在停放位拍桌面（扭力關），再開扭力走路線到起姿，依序到每個姿勢停住拍。"
                     "\n確認 follower 在停放位、扭力關、夾爪空、工作區淨空、托盤上沒有方塊，有人隨時可按 Esc。")
            if term.choose("y 開始（開扭力）／n 離開", {"y": "開始", "n": "離開"}) != "y":
                return 0
            with real_devices(args.config, "right", leader=False) as (_, follower, refs, hz):
                check_calibration(data, refs, leader=False)
                follower_id = refs["follower"]["id"]
                if any(follower.torque_states().values()):
                    sys.exit("follower torque is on: release it first (tools/lab_day.sh recover)")
                err = shoot("pose00", follower.read, grab, {"auto": "park"})
                if err:
                    sys.exit(f"停放位那張沒拍成（{err}），手臂要靠穩在支撐上")
                term.say("已拍 pose00（停放位）。")
                driver = Driver(follower, term, run_dir(Path(args.route), "d455-capture"), hz=hz, drive_leader=False,
                                rate=2.0)
                driver.play_speed, driver.gripper_speed = args.speed, 2 * args.speed
                placer.driver = driver

                def go(points, ends):
                    saved = driver.play_speed, driver.lag_per_speed
                    driver.lag_per_speed = LAG_PER_SPEED
                    try:
                        return follow(driver, Track([dict(driver.target), *points], [0.0] * len(points)), ends) == ends[1]
                    finally:
                        driver.play_speed, driver.lag_per_speed = saved

                driver.arm_at(park)
                follow(driver, track, ("停放位", "起姿"))
                last_above = None
                for i, (xyz, lift, at) in enumerate(plan, 1):
                    if not go([*([lift] if lift else []), at], ("目前位置", f"第 {i} 點")):
                        term.say("已退回，停止拍攝。")
                        break
                    last_above = lift
                    target = {"target_mm": np.round(xyz * 1000, 1).tolist(),
                              "command": {j: float(driver.target[j]) for j in ARM}}
                    for _ in range(2):
                        err = shoot(f"pose{len(rows):02d}", driver.read, lambda: hold_while(driver, grab), target)
                        if err is None:
                            break
                        driver.settle()
                    term.say(f"第 {i} 點：" + (f"沒拍（{err}）" if err else f"已拍 {rows[-1]['name']}"))
                    if lift and not go([lift], (f"第 {i} 點", "上方")):
                        break
                term.say("拍完，回起姿再回停放位。")
                here = model.ee(driver.target)
                if here[2] < 0.10 and last_above is not None:
                    go([last_above], ("目前位置", "上方"))
                go([start], ("目前位置", "起姿"))
                park_and_release(driver, track.reverse(), park, support)
    finally:
        stop()
        if rows:
            (out / "capture.json").write_text(json.dumps(
                {"intrinsics": intr, "serial": args.serial, "poses": rows, "follower_id": follower_id,
                 "mode": "auto", "route": args.route, "corr": args.corr,
                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(f"{len(rows)} 筆 → {out}；接著跑 tools/lab_day.sh d455-fit")
    return 0


def _rot(rv):
    a = np.linalg.norm(rv)
    if a < 1e-12:
        return np.eye(3)
    k = rv / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def fit(args):
    import mujoco
    from agentic_sim.config import load
    from agentic_sim.mujoco_backend.model import build
    from agentic_sim.real_kinematics import ArmModel, find_calibration

    src = Path(args.capture)
    cap = json.loads((src / "capture.json").read_text())
    K = cap["intrinsics"]
    init = json.loads(Path(args.init).read_text())["mount_from_color"]
    R0, t0 = np.array(init["R"]), np.array(init["t"])
    model = ArmModel.from_file(find_calibration(cap["follower_id"]), ROOT)
    sc = build(load(ROOT / "configs/scenes/lab_20261125.yaml"), 1, colors=["red"])
    m, d = sc.model, mujoco.MjData(sc.model)
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    rng = np.random.default_rng(0)

    def descends(b):
        while b > 0:
            if b == base:
                return True
            b = m.body_parentid[b]
        return False
    geoms = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and descends(m.geom_bodyid[g]):
            mid = m.geom_dataid[g]
            vert = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            geoms.append((g, vert[rng.choice(len(vert), min(len(vert), 400), replace=False)]))

    def mesh(reading):
        d.qpos[:] = 0
        d.qpos[sc.arm_qpos] = model.to_shared(reading) + sc.arm_offset
        mujoco.mj_kinematics(m, d)
        return np.concatenate([d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T for g, v in geoms])

    def cam_points(depth, step=2):
        vv, uu = np.nonzero(depth[::step, ::step] > 0.15)
        vv, uu = vv * step, uu * step
        z = depth[vv, uu]
        return np.stack([(uu - K["cx"]) / K["fx"] * z, (vv - K["cy"]) / K["fy"] * z, z], 1)

    poses = []
    for p in cap["poses"]:
        z = np.load(src / f"{p['name']}.npz")
        poses.append({"name": p["name"], "reading": p["reading"], "pc": cam_points(z["depth"]), "mesh": mesh(p["reading"])})
    pm0 = poses[0]["pc"] @ R0.T + t0
    table_sel = (np.abs(pm0[:, 2]) < 0.03) & (np.hypot(pm0[:, 0], pm0[:, 1]) > 0.15) & (pm0[:, 1] < 0.35) \
        & ~((pm0[:, 0] > 0.10) & (pm0[:, 0] < 0.52) & (pm0[:, 1] > -0.30) & (pm0[:, 1] < 0.34))
    table = poses[0]["pc"][np.nonzero(table_sel)[0][rng.choice(int(table_sel.sum()), min(4000, int(table_sel.sum())), replace=False)]]

    def arm_sel(pm):
        return (pm[:, 2] > 0.045) & (np.hypot(pm[:, 0], pm[:, 1]) < 0.45) & (pm[:, 1] < 0.30) & (pm[:, 0] > -0.15)

    def nearest(a, b):
        best, idx = np.full(len(a), np.inf), np.zeros(len(a), int)
        for s in range(0, len(b), 3000):
            dd = ((a[:, None] - b[None, s:s + 3000]) ** 2).sum(-1)
            j = dd.argmin(1)
            dv = dd[np.arange(len(a)), j]
            up = dv < best
            best[up], idx[up] = dv[up], j[up] + s
        return np.sqrt(best), idx

    def solve(Ra, ta, iters, say=print):
        """Gauss-Newton on the 6 camera parameters from (Ra, ta); arm points matched to the posed meshes within a
        shrinking radius, plus the bare table."""
        th = np.zeros(6)
        for it in range(iters):
            R, t = _rot(th[:3]) @ Ra, ta + th[3:]
            blocks = []
            for p in poses:
                pm = p["pc"] @ R.T + t
                k = np.nonzero(arm_sel(pm))[0]
                k = k[rng.choice(len(k), min(len(k), 800), replace=False)] if len(k) else k
                dist, j = nearest(pm[k], p["mesh"])
                keep = dist < (0.04 if it < 3 else 0.02 if it < 6 else 0.012)
                blocks.append((p, k[keep], j[keep]))

            def resid(x):
                R_, t_ = _rot(x[:3]) @ Ra, ta + x[3:]
                out = [((p["pc"][k] @ R_.T + t_) - p["mesh"][j]).ravel() for p, k, j in blocks]
                out.append(np.repeat((table @ R_.T + t_)[:, 2] - TABLE_Z, 6))
                return np.concatenate(out)
            r0 = resid(th)
            J = np.stack([(resid(th + e) - r0) / 1e-4 for e in np.eye(6) * 1e-4], 1)
            w = 1 / np.maximum(1, np.abs(r0) / 0.005)
            th = th - np.linalg.solve(J.T @ (J * w[:, None]) + 1e-4 * np.eye(6), J.T @ (w * r0))
            if say:
                say(f"iter {it}: rms {np.sqrt(np.mean(r0 ** 2)) * 1000:.1f} mm")
        return _rot(th[:3]) @ Ra, ta + th[3:]

    def residuals(R, t):
        report = []
        for p in poses[1:]:
            pm = p["pc"] @ R.T + t
            sel = pm[arm_sel(pm)]
            sel = sel[rng.choice(len(sel), min(len(sel), 2500), replace=False)]
            dist, _ = nearest(sel, p["mesh"])
            report.append({"pose": p["name"], "median_mm": round(float(np.median(dist)) * 1000, 1),
                           "within_10mm": round(float(np.mean(dist < 0.01)), 2), "arm_points": int(len(sel))})
        return report, (float(np.median([r["median_mm"] for r in report])) if report else float("inf"))

    # Several starts around the initial pose (see the docstring; also synthetic depth: from 3 deg / 30 mm off, one start converged to a
    # wrong pose in half the cases, 14-30 mm off over the trays with a residual of only ~9 mm against ~5 mm for the
    # right one): a short fit from each, the lowest residual goes on to the full fit.
    screened = []
    for i, (Ra, ta) in enumerate(starts(R0, t0, args.starts, model.pan_origin[:2])):
        R, t = solve(Ra, ta, SCREEN_ITERS, say=None)
        screened.append((residuals(R, t)[1], i, R, t))
        print(f"start {i + 1}/{args.starts}: residual {screened[-1][0]:.1f} mm", flush=True)
    _, best, Rb, tb = min(screened, key=lambda v: v[0])
    R, t = solve(Rb, tb, args.iters)
    report, med = residuals(R, t)
    rot_change = math.degrees(math.acos(float(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))))
    tz = (table @ R.T + t)[:, 2]
    result = {"mount_from_color": {"R": R.tolist(), "t": t.tolist()},
              "frame": "right follower mount: +X forward, +Y left, +Z up, origin on the table below the base (m); "
                       "columns of R = colour camera x/y/z axes",
              "method": "arm depth (SO-101 meshes, calibration-file joint map) + table plane; tools/finals_calib.py",
              "capture": str(src), "init": args.init, "intrinsics_640x480": K,
              "change_from_init": {"rotation_deg": round(rot_change, 2),
                                   "translation_mm": np.round((t - t0) * 1000, 1).tolist()},
              "starts": {"count": len(screened), "best": best + 1,
                         "residuals_mm": [round(v[0], 1) for v in sorted(screened, key=lambda v: v[1])]},
              "table_z_mm": {"median": round(float(np.median(tz)) * 1000, 1)},
              "per_pose": report,
              "median_mm": round(med, 1) if report else None}
    Path(args.out).write_text(json.dumps(result, indent=1))
    for r in report:
        print(r)
    print(f"camera moved {result['change_from_init']} from the initial pose; table z {result['table_z_mm']['median']} mm; "
          f"median arm residual {result['median_mm']} mm -> {args.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--serial", required=True)
    c.add_argument("--config", default=str(ROOT / "outputs/single.local.yaml"))
    c.add_argument("--out", required=True)
    c.add_argument("--auto", action="store_true", help="program-placed poses held with torque (see --auto above)")
    c.add_argument("--dry-run", action="store_true", help="--auto: IK plan and preview image only, no motion")
    c.add_argument("--route", default=str(ROOT / "outputs/routes/right-park-channel.json"),
                   help="--auto: taught park -> start route (tools/lab_day.sh passes the day's route)")
    c.add_argument("--pose", default=str(ROOT / "outputs/d455/pose_261125.json"), help="--dry-run: camera pose for the preview")
    c.add_argument("--corr", default=None, help="--auto: sag correction 'radial mm,rotation deg,z mm' (default: the lab's)")
    c.add_argument("--speed", type=float, default=40.0, help="--auto: body joint cap, deg/s")
    c.add_argument("--targets", default=None, help="--auto: JSON list of [x, y, z] grasp-centre mm instead of the default")
    f = sub.add_parser("fit")
    f.add_argument("--capture", required=True)
    f.add_argument("--init", default=str(ROOT / "outputs/d455/pose_261125.json"))
    f.add_argument("--out", required=True)
    f.add_argument("--iters", type=int, default=10)
    f.add_argument("--starts", type=int, default=15, help="initial poses tried (1 = only --init)")
    a = ap.parse_args(argv)
    if a.cmd == "capture" and a.auto:
        from agentic_sim.real_place import DEFAULT_CORR
        a.corr = a.corr or DEFAULT_CORR
        return auto_capture(a)
    return capture(a) if a.cmd == "capture" else fit(a)


if __name__ == "__main__":
    sys.exit(main())
