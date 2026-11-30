"""Keyboard operation from the chat page (11/30): move the gripper in small steps, open / close it, end at park.

  jog = Jog(arm)        # arm: RealArm (tools/real_task_server.py) or FakeArm
  jog.start()           # park -> start pose along the taught route (in a worker thread)
  jog.move(dx, dy, dz, dyaw)      # mm / deg in the mount frame (+x forward, +y left, +z up); one step at a time
  jog.hold(vx, vy, vz, vyaw)      # mm/s, deg/s while a key is held: repeat at least every KEEPALIVE_S
  jog.release()                   # key up: stop
  jog.grip(open=True)   # open / close; a reading above HELD_PCT after closing means something is held
  jog.end()             # back to the start pose, the route back to park (refused while something is held)
  jog.state()           # active, busy, target mm / deg, gripper, last message or error

Held keys move continuously (hold): a worker streams one IK target every 1 / STREAM_HZ s at the held velocity.
Safety: speed capped at MAX_SPEED_MM_S / MAX_YAW_DEG_S; a dead-man timeout (the page repeats hold every ~0.1 s; no
repeat for KEEPALIVE_S -> stop, so a closed tab or a lost link stops the arm); a target whose joints jump more than
the arm's per-tick limit stops it (no flip to another IK branch); the height and IK checks below stop it at the edge.

Every motion runs in one worker thread, so the server keeps answering (pause, state, the chat) while the arm moves;
a step that arrives while the previous one still runs is refused, not queued. A step is checked before it moves:
the height stays within Z_MIN_M..Z_MAX_M and the IK must solve with the tilt limits of the program grasp (the arm
does not move otherwise). The task executor does not run while the keyboard has the arm (agentic_sim.real_task.session).
"""

from __future__ import annotations

import threading
import time

import numpy as np

Z_MIN_M = 0.012       # grasp centre above the table: the closed fingertips just clear it (a block's grasp ~0.03)
Z_MAX_M = 0.20
MAX_STEP_MM = 30.0    # one key press moves at most this far
HELD_PCT = 12.0       # agentic_sim.real_place.HELD_PCT
MAX_SPEED_MM_S = 80.0  # held keys: the fastest the grasp centre moves (page: 40 / 60 / 80)
MAX_YAW_DEG_S = 30.0
KEEPALIVE_S = 0.30     # no hold repeat for this long: stop (dead man; at 80 mm/s at most 24 mm more)
STREAM_HZ = 30.0


class Jog:
    def __init__(self, arm, log=print):
        self.arm, self.log = arm, log
        self.active = self.busy = False
        self.xyz = None              # target grasp centre (mount m), sag-corrected by the arm
        self.yaw = 0.0               # gripper opening direction (rad)
        self.grip_open, self.holding = True, False
        self.message, self.error = "", None
        self._lock = threading.Lock()
        self.vel = np.zeros(4)       # held velocity: mm/s x y z, deg/s yaw
        self.deadline = 0.0

    def _run(self, fn):
        with self._lock:
            if self.busy:
                raise RuntimeError("上一步還在動")
            self.busy = True
        self.error = None

        def work():
            try:
                self.message = fn() or ""
            except Exception as e:  # noqa: BLE001  (a refused step, the operator's pause): report, keep the arm
                self.error = str(e) or type(e).__name__
            finally:
                self.busy = False
        threading.Thread(target=work, name="jog", daemon=True).start()

    def start(self):
        if self.active:
            raise RuntimeError("已經在鍵盤操作中")
        if not (self.arm.at_park() or self.arm.at_start()):
            raise RuntimeError("手臂不在停放位或起姿")
        self.active = True

        def begin():
            xyz, self.yaw, self.grip_open = self.arm.jog_begin()
            self.xyz = np.asarray(xyz, float)
            return "到起姿了，可以用鍵盤移動。"
        self._run(begin)

    def move(self, dx=0, dy=0, dz=0, dyaw=0):
        if not self.active or self.xyz is None:
            raise RuntimeError("不在鍵盤操作中")
        d = np.array([dx, dy, dz], float)
        if np.linalg.norm(d) > MAX_STEP_MM or abs(dyaw) > 45:
            raise RuntimeError(f"一步最多 {MAX_STEP_MM:.0f} mm、45°")
        new = self.xyz + d / 1000.0
        if not Z_MIN_M <= new[2] <= Z_MAX_M:
            raise RuntimeError(f"高度要在 {Z_MIN_M * 1000:.0f}–{Z_MAX_M * 1000:.0f} mm（再{'低' if new[2] < Z_MIN_M else '高'}就不動）")
        yaw = self.yaw + np.radians(dyaw)

        def step():
            err = self.arm.jog_move(new, yaw)
            if err:
                raise RuntimeError(err)
            self.xyz, self.yaw = new, yaw
        self._run(step)

    def hold(self, vx=0, vy=0, vz=0, vyaw=0):
        """A held key (repeated): move at this velocity until release() or KEEPALIVE_S without a repeat."""
        if not self.active or self.xyz is None:
            raise RuntimeError("不在鍵盤操作中")
        v = np.array([vx, vy, vz], float)
        speed = float(np.linalg.norm(v))
        if speed > MAX_SPEED_MM_S:
            v *= MAX_SPEED_MM_S / speed
        self.vel = np.array([*v, float(np.clip(vyaw, -MAX_YAW_DEG_S, MAX_YAW_DEG_S))])
        self.deadline = time.monotonic() + KEEPALIVE_S
        if self.busy and self._streaming:
            return
        self._streaming = True
        try:
            self._run(self._stream)
        except RuntimeError:
            self._streaming = False
            raise

    def release(self):
        self.vel = np.zeros(4)

    _streaming = False

    def _stream(self):
        """Worker: one target per tick at the held velocity; stops on release, the dead man, an edge or an error."""
        dt, said = 1.0 / STREAM_HZ, ""
        try:
            while self.active and self.vel.any() and time.monotonic() < self.deadline:
                began = time.monotonic()
                new = self.xyz + self.vel[:3] / 1000.0 * dt
                yaw = self.yaw + np.radians(self.vel[3]) * dt
                if not Z_MIN_M <= new[2] <= Z_MAX_M:
                    said = f"到高度邊界了（{Z_MIN_M * 1000:.0f}–{Z_MAX_M * 1000:.0f} mm），停住。"
                    break
                err = self.arm.jog_stream(new, yaw)
                if err:
                    raise RuntimeError(err)
                self.xyz, self.yaw = new, yaw
                time.sleep(max(0.0, began + dt - time.monotonic()))
        finally:
            self._streaming = False
            self.vel = np.zeros(4)
        return said

    def grip(self, open_: bool):
        if not self.active:
            raise RuntimeError("不在鍵盤操作中")

        def act():
            reading = self.arm.jog_grip(open_)
            self.grip_open = open_
            self.holding = (not open_) and reading is not None and reading > HELD_PCT
            return ("張開了" if open_ else f"閉合了（讀數 {reading:.1f}%，{'夾到東西' if self.holding else '沒夾到東西'}）")
        self._run(act)

    def end(self):
        if not self.active:
            raise RuntimeError("不在鍵盤操作中")
        if self.holding:
            raise RuntimeError("夾爪還夾著東西：先移到要放的地方張開（O），再結束")
        self.release()
        end = time.monotonic() + 2.0
        while self.busy and time.monotonic() < end:     # a held move stops within a tick
            time.sleep(0.02)

        def back():
            self.arm.jog_end()
            self.active, self.xyz = False, None
            return "手臂回到停放位了。"
        self._run(back)

    def state(self) -> dict:
        return {"active": self.active, "busy": self.busy, "moving": self._streaming, "grip_open": self.grip_open, "holding": self.holding,
                "xyz_mm": None if self.xyz is None else [round(float(v) * 1000) for v in self.xyz],
                "yaw_deg": round(float(np.degrees(self.yaw))), "message": self.message, "error": self.error}
