"""D455 camera pose from the arm (tools/finals_calib.py): the --auto plan and the fit's starting poses."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from agentic_sim.real_kinematics import ARM, ArmModel  # noqa: E402

MID = {j: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": 1047, "range_max": 3047}
       for i, j in enumerate((*ARM, "gripper"))}


def test_auto_plan_reaches_every_default_target_with_the_arm_shape_spread():
    from finals_calib import AUTO_TARGETS_MM, LIFT_Z, plan_auto
    from agentic_sim.real_place import DEFAULT_CORR, Placer, make_corr
    from agentic_sim.real_route_fake import CHANNEL, PARK

    model = ArmModel(MID, ROOT)
    placer = Placer(None, model, make_corr(DEFAULT_CORR), speed=40)
    plan, skipped = plan_auto(model, placer, CHANNEL, float(PARK["gripper"]), AUTO_TARGETS_MM)

    assert not skipped and len(plan) == len(AUTO_TARGETS_MM)
    for xyz, lift, at in plan:
        assert (lift is not None) == (xyz[2] < LIFT_Z)              # low targets entered from above
        # aimed with the sag correction, so the commanded grasp centre sits a little out and up from the target
        assert np.linalg.norm(model.ee(at) - xyz) < 0.035
    # the arm's shape changes, not only the base turn (11/27 by hand: lift and elbow at park in 8 of 9 poses)
    for j, spread in (("shoulder_pan", 60), ("shoulder_lift", 50), ("elbow_flex", 50)):
        values = [at[j] for _, _, at in plan]
        assert max(values) - min(values) > spread, j


def test_fit_starts_turn_and_shift_on_the_table_plane_only():
    from finals_calib import START_SHIFT_M, _rot, starts

    R0, t0 = _rot(np.array([2.9, 0.2, 0.1])), np.array([0.25, 0.05, 0.62])
    s = starts(R0, t0)
    assert len(s) == 15 and np.allclose(s[0][0], R0) and np.allclose(s[0][1], t0)
    for R, t in s:
        assert abs(t[2] - t0[2]) < 1e-9                                  # height kept (d455-restore levels it)
        assert np.allclose(R[2], R0[2])                                   # tilt to the table kept
        assert np.hypot(*(t - t0)[:2]) < 0.06
    assert any(np.isclose(np.hypot(*(t - t0)[:2]), START_SHIFT_M) for R, t in s[1:5])
    assert len(starts(R0, t0, 1)) == 1
