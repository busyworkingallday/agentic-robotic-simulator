"""Has the D455 moved: ArUco marker pixels against the reference frame (tools/d455_moved.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from d455_moved import compare  # noqa: E402


def test_a_shift_of_all_markers_is_the_camera_one_marker_alone_was_moved_by_hand():
    ref = {40: np.array([100.0, 200.0]), 41: np.array([300.0, 210.0]), 42: np.array([500.0, 220.0])}
    assert compare(ref, {i: p + [0.6, 0.5] for i, p in ref.items()})["verdict"] == "still"
    moved = compare(ref, {i: p + [4.0, -3.0] for i, p in ref.items()})
    assert moved["verdict"] == "moved" and not moved["bumped"]
    bumped = compare(ref, ref | {42: ref[42] + [15.0, 0.0]})
    assert bumped["verdict"] == "still" and bumped["bumped"] == [42]
    assert compare(ref, {41: ref[41]})["verdict"] == "unknown"
