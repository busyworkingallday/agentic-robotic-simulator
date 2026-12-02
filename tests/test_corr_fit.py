"""tools/corr_fit.py: the sag correction from aim checks (reach k)."""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from corr_fit import fit  # noqa: E402
from agentic_sim.real_place import make_corr  # noqa: E402


def test_the_fit_recovers_the_correction_the_nudges_point_to():
    true, used = make_corr("25,-2.0,14"), make_corr("21,-1.3,20")
    rows = []
    for x, y, at in ((0.21, 0.11, "hover"), (0.21, 0.19, "low"), (0.28, -0.08, "hover"), (0.21, -0.10, "low"),
                     (0.27, 0.15, "hover")):
        b = np.array([x, y, 0.03])
        rows.append({"block": {"x": x, "y": y}, "at": at, "corr_m": used(b).tolist(),
                     "nudge_m": (true(b) - used(b)).tolist(), "t": 0, "pose_file": "p.json"})
    out = fit(rows, "21,-1.3,20")
    r, t, z = (float(v) for v in out["corr"].split(","))
    assert abs(r - 25) <= 1 and abs(t + 2.0) <= 0.1 and abs(z - 14) <= 1
    assert max(out["after_mm"]) < 1.0 and min(out["before_mm"]) > 1.0
