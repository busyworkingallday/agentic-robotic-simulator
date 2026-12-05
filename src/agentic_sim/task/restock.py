"""Manual restock experiment: blocks held back off the table, put into the storage tray all at once on request.

  restock:
    batch: [2, 3, 4]        # block indices taken off the table at the start and put back on request

Stands in for a person restocking by hand while the arm waits. At the start the batch blocks are parked off the table
(the executor cannot see them). Once the arm waits for a restock (the shortage answered "wait", arm parked and still),
view()["request"] says what is missing: the chat page then asks 「要補料嗎？」 (12/05: the arm asks, the user does
not have to find a button). A request (the user's 補料, or a scenario event `restock: true`) puts the
whole batch back at once, each block at its own layout pose, only after the shortage question was answered "wait"
and while the arm (measured) is still at home with an empty, open gripper (a "wait" answer away from home sends
the arm there first); otherwise nothing moves and the reason is returned. The executor is
not told: its next storage observation finds the blocks and it picks what the order needs.

Not covered: the hand itself (occlusion, blocks dropped or knocked over while placing), or whether restocking next to
the arm is safe. The blocks appear at rest in one frame.
"""

from __future__ import annotations

import math

import numpy as np

HOME_TOL_M = 0.005


class RestockRefused(RuntimeError):
    pass


def _yaw_deg(q_wxyz) -> float:
    w, x, y, z = (float(c) for c in q_wxyz)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class RestockDirector:
    def __init__(self, spec: dict, executor, world_ops, log=print):
        self.ex, self.world, self.log = executor, world_ops, log
        self.batch = [int(b) for b in spec["restock"]["batch"]]
        self.poses: dict = {}           # block -> layout pose it goes back to
        self.restocked: dict | None = None
        self.refused: list = []
        self.moved_mm = {b: 0.0 for b in self.batch}   # after the restock: farthest from the pose it was put at
        self._skip_frame = False
        self.seen: dict | None = None    # what the executor's first look after the restock counted in the tray
        self.asked = False
        for b in self.batch:
            pos, quat = world_ops.block_pose(b)
            self.poses[b] = {"xyz": [float(x) for x in pos], "yaw_deg": _yaw_deg(quat)}
            world_ops.remove_block(b)
        executor.hooks.append(self._on_event)
        colors = [executor.world.colors[b] for b in self.batch]
        log(f"restock: held back {colors} (blocks {self.batch}) until 補料")

    def _on_event(self, e: dict):
        ex = self.ex
        if (e["kind"] == "observation" and self.restocked is not None and self.seen is None
                and e["t"] > self.restocked["t"] and e.get("clear", True)):
            self.seen = dict(e.get("counts") or {})
        if (e["kind"] == "answer" and e.get("choice") == "wait" and self.restocked is None
                and float(np.linalg.norm(ex.ctrl.state.pos - ex.world.home)) > 1e-3):
            ex.standby()     # asked over the beige tray (after a delivery): wait at home, where a restock is allowed

    def request_pending(self) -> dict | None:
        """{"missing": counts} while a restock would be accepted now (the page asks the user), else None."""
        if self.restocked is not None or self._why_not() is not None:
            return None
        return {"missing": {c: n for c, n in self.ex.ledger.snapshot()["need"].items() if n > 0}}

    def view(self) -> dict:
        return {"request": self.request_pending(), "restocked": self.restocked is not None, "seen": self.seen}

    def step(self, obs):
        if self.restocked is None:
            req = None if self.asked else self.request_pending()
            if req is not None:          # logged once: when the arm starts asking for the restock
                self.asked = True
                self.ex.emit("scene", action="restock_request", missing=req["missing"])
            return
        if self._skip_frame:          # the frame's observation may predate the restock
            self._skip_frame = False
            return
        for b in self.batch:
            d = float(np.linalg.norm(np.asarray(obs.blocks[b]) - np.asarray(self.poses[b]["xyz"]))) * 1000.0
            self.moved_mm[b] = max(self.moved_mm[b], d)

    def _why_not(self) -> str | None:
        ex = self.ex
        if self.restocked is not None:
            return "這一輪已經補過料了"
        if ex.obs is None or ex.state != "waiting":
            return "還沒有缺料，手臂沒有在等補料"
        if ex.question is not None or not ex.restock_wait:    # until then the executor does not look again
            return "缺料問題還沒回答「等補料」"
        if ex.skill is not None or ex.holding is not None:
            return "手臂還在動作或夾著方塊"
        if ex.obs.qd_max >= float(ex.cfg["motion"]["settle_qd"]):
            return "手臂還沒停穩"
        if ex.ctrl.state.gripper < ex.ctrl.p.gripper_open - 1e-6:
            return "夾爪沒有張開"
        if float(np.linalg.norm(np.asarray(ex.obs.ee) - ex.world.home)) > HOME_TOL_M:   # measured, not the target
            return "手臂不在停放位"
        return None

    def request(self, source: str) -> dict:
        """Put the whole batch into the storage tray now, or raise RestockRefused (nothing moved)."""
        ex = self.ex
        why = self._why_not()
        if why is not None:
            self.refused.append({"t": round(float(ex.t), 4), "source": source, "reason": why})
            ex.emit("scene", action="restock_refused", source=source, reason=why)
            raise RestockRefused(why)
        for b in self.batch:
            p = self.poses[b]
            self.world.place_block(b, p["xyz"], p["yaw_deg"])
        blocks = [{"block": b, "color": ex.world.colors[b], **self.poses[b]} for b in self.batch]
        self.restocked = {"t": round(float(ex.t), 4), "source": source, "blocks": blocks}
        self._skip_frame = True
        ex.emit("scene", action="restock", source=source, blocks=blocks)
        counts: dict = {}
        for b in blocks:
            counts[b["color"]] = counts.get(b["color"], 0) + 1
        self.log(f"restock ({source}): {counts}")
        return {"restocked": counts}

    def checks(self) -> list:
        """Nothing picked between the shortage question and the restock; the restocked blocks the order did not take
        stayed where they were put."""
        t_r = self.restocked["t"] if self.restocked else None
        picks = [e for e in self.ex.events if e["kind"] == "skill_start" and e.get("skill") == "pick"]
        t_q = next((e["t"] for e in self.ex.events if e["kind"] == "question" and e.get("qkind") == "shortage"), None)
        early = [{"t": e["t"], "block": e.get("block")} for e in picks
                 if t_q is not None and e["t"] >= t_q and (t_r is None or e["t"] < t_r)]
        left = {b: round(d, 2) for b, d in self.moved_mm.items() if b not in self.ex.delivered_blocks}
        return [{"name": "restocked", "ok": self.restocked is not None, "restock": self.restocked,
                 "refused": self.refused},
                {"name": "no_pick_before_restock", "ok": self.restocked is not None and not early, "picks": early},
                {"name": "rest_of_batch_untouched", "ok": self.restocked is not None and all(v < 3.0 for v in left.values()),
                 "limit_mm": 3.0, "observed_mm": left}]
