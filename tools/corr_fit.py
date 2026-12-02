#!/usr/bin/env python3
"""Fit the sag correction CORR ("radial mm, rotation deg, z mm") from aim checks (after a camera re-fit or a new rig).

  tools/lab_day.sh reach            # per block: g (hover), nudge w/s a/d until the jaws are centred, l + r/f until the
                                    # fingertips are at grasp height (optional, for z), k logs; 4-8 blocks over both trays
  tools/lab_day.sh corr-fit         # this tool on the checks taken with the current POSE -> export CORR=...

An aim check (tools/finals_reach.py k -> outputs/d455/aim_checks.jsonl) holds the D455 block, the operator's nudge
and the correction in use there (corr_m). What that point needed is corr + nudge (the command aims at block + nudge,
plus the correction there). Per check: the radial component (along the base -> block direction), the tangential one
as a rotation about the base (tangential mm / radius), and the height from checks lowered to the block ("low"; a
hover check's z nudge is the operator's viewing height, not an aim). CORR = the medians; z stays when no low check.
The report gives each check's xy aim error before (the nudge) and after (what the new CORR would still leave).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_sim.real_place import DEFAULT_CORR, make_corr  # noqa: E402

LOG = ROOT / "outputs/d455/aim_checks.jsonl"


def load(path, pose=None, since=None) -> list:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if pose:
        rows = [r for r in rows if Path(str(r.get("pose_file", ""))).name == Path(pose).name]
    if since:
        rows = [r for r in rows if r["t"] >= since]
    return rows


def needed(row) -> dict:
    """What this check says the correction should have been at the block (mount m), split radial / tangential."""
    b = row["block"]
    x, y = float(b["x"]), float(b["y"])
    r = math.hypot(x, y) or 1.0
    u, v = np.array([x, y]) / r, np.array([-y, x]) / r
    need = np.asarray(row["corr_m"], float) + np.asarray(row["nudge_m"], float)
    return {"xy": (x, y), "r": r, "radial_mm": float(need[:2] @ u) * 1000,
            "tangent_deg": math.degrees(float(need[:2] @ v) / r), "z_mm": float(need[2]) * 1000,
            "low": row.get("at") == "low", "nudge_xy_mm": float(np.hypot(*row["nudge_m"][:2])) * 1000}


def fit(rows, current=DEFAULT_CORR) -> dict:
    if not rows:
        raise ValueError("no aim checks for this pose: take some with tools/lab_day.sh reach (k)")
    n = [needed(r) for r in rows]
    cur = [float(c) for c in current.split(",")]
    radial = float(np.median([a["radial_mm"] for a in n]))
    tangent = float(np.median([a["tangent_deg"] for a in n]))
    lows = [a["z_mm"] for a in n if a["low"]]
    z = float(np.median(lows)) if lows else cur[2]
    corr = f"{radial:.0f},{tangent:.1f},{z:.0f}"
    new = make_corr(corr)
    after = []
    for row, a in zip(rows, n):
        b = np.array([a["xy"][0], a["xy"][1], 0.03])
        want = np.asarray(row["corr_m"], float)[:2] + np.asarray(row["nudge_m"], float)[:2]
        after.append(float(np.hypot(*(want - new(b)[:2]))) * 1000)
    return {"corr": corr, "checks": len(n), "low_checks": len(lows), "z_kept": not lows,
            "before_mm": [round(a["nudge_xy_mm"], 1) for a in n], "after_mm": [round(v, 1) for v in after],
            "spread": {"radial_mm": round(float(np.std([a["radial_mm"] for a in n])), 1),
                       "tangent_deg": round(float(np.std([a["tangent_deg"] for a in n])), 2)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--pose", help="only checks taken with this pose file (the POSE in use)")
    ap.add_argument("--since-min", type=float, help="only checks from the last N minutes")
    ap.add_argument("--current", default=DEFAULT_CORR, help="CORR in use (its z stays without low checks)")
    a = ap.parse_args(argv)
    since = time.time() - 60 * a.since_min if a.since_min else None
    rows = load(a.log, a.pose, since)
    try:
        out = fit(rows, a.current)
    except ValueError as e:
        print(e)
        return 1
    print(f"{out['checks']} aim checks ({out['low_checks']} lowered){' — z kept from ' + a.current if out['z_kept'] else ''}")
    print(f"aim error per check before (the nudge, mm): {out['before_mm']}")
    print(f"left with the new CORR (mm):              {out['after_mm']}")
    print(f"spread between checks: radial {out['spread']['radial_mm']} mm, rotation {out['spread']['tangent_deg']} deg")
    if out["checks"] < 4:
        print("fewer than 4 checks: take a few more spread over both trays before trusting it")
    worse = [i for i, (b, f) in enumerate(zip(out["before_mm"], out["after_mm"])) if f > b + 3]
    if worse or float(np.median(out["after_mm"])) > 6:
        print(f"warning: the error changes with the position ({len(worse)} checks get worse, median left "
              f"{float(np.median(out['after_mm'])):.1f} mm): CORR (radial, rotation, z) cannot hold it. Usually the "
              f"camera pose: redo d455-capture with more spread poses (target residual <= 7 mm), then check again. "
              f"Only the z from lowered checks is worth taking now.")
    print(f"export CORR={out['corr']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
