"""TaskExecutor on the real arm: the decisions (ledger, orders, questions, shortage, no_return) are the executor's own;
only what touches the world is replaced:

  skills       Pick / Place / Home / Hold / Observe -> agentic_sim.real_task.skills (hardware routines in a thread)
  _in()        tray membership from the last D455 scan (Tracker), not from simulator positions
  associate()  D455 items already carry their tracker ID
  reachable()  the arm's safe grasp zone + IK (RealArm) instead of the simulator's EE controller
  slots        the beige slots P1-P4 of the rig (configs/real_slots.json via the D455 pose); the plush toy has its
               own slot P0 (configs/real_plush.json) and is picked by the arm's plush_method: the program grasp across
               the head ("program", default) or its ACT policy ("act", with a checkpoint)

Always the finals settings: snapshot observations (choices only from the last look, taken at park), full autonomy
(a short colour is never asked about or waited for: the missing items are skipped, the rest is finished and the
shortage is reported), no_return (nothing is taken back; a held block the order no longer needs is delivered or
held until removed on site).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from agentic_sim.config import load
from agentic_sim.task.executor import TaskExecutor
from agentic_sim.task.skills import Obs, World
from agentic_sim.real_task.skills import SKILLS
from agentic_sim.real_task.tracker import EDGE_M, PLUSH

AWAY = np.array([9.0, 9.0, 0.0])   # obs position of a block that is in no tray (taken away / not seen)


class CtrlStub:
    """The few controller fields the executor reads outside its skills."""

    def __init__(self, arm):
        self.arm = arm
        self.pan = np.array([*arm.pan_xy, 0.0], float)
        self.p = SimpleNamespace(gripper_open=1.0, gripper_closed=0.0, home_ee=arm.home_xyz)

    @property
    def state(self):
        at_park = self.arm.at_park()
        return SimpleNamespace(pos=np.asarray(self.arm.home_xyz if at_park else self.arm.ee(), float),
                               gripper=1.0 if self.arm.gripper_open() else 0.0)


def real_task_config(arm, path: str = "configs/task.yaml", standby_after: int | None = None) -> dict:
    cfg = load(path)
    cfg["standby_after"] = standby_after
    cfg["no_return"] = True
    cfg["observation"] = {**(cfg.get("observation") or {}), "snapshot": True}
    cfg["standby"] = {**(cfg.get("standby") or {}), "observe_after_s": 0.2}
    cfg["placement_slots"] = [list(map(float, s)) for s in arm.slots]
    return cfg


class RealTaskExecutor(TaskExecutor):
    def __init__(self, arm, tracker, cfg: dict, dt: float = 1 / 30, log=print, event_log: str | None = None):
        # skip_unreachable (set below): 12/02 a dark green 42 cm out was tried twice (IK 無解), then the question said
        # the tray had none left
        world = World(trays={"storage": {}, "placement": {}}, edge=EDGE_M, colors=tracker.colors, init_pos=[],
                      home=np.asarray(arm.home_xyz, float), slots=[list(s) for s in cfg["placement_slots"]])
        super().__init__(CtrlStub(arm), world, cfg, dt, log=log, event_log=event_log)
        self.arm, self.tracker = arm, tracker
        self.skip_unreachable = True
        self.camera = "d455"        # observations come from Observe skills (the D455 at park)
        self.t_origin = time.monotonic()
        # Finals: after this many verified deliveries the arm goes to standby (park) and takes no new look until
        # the operator is done (operator_continue): there someone takes the shortage colour away (11/22 rules).
        self.standby_after = self.standby_cfg = cfg.get("standby_after")
        self.round_base, self.round_done = 0, True     # deliveries before this round; the last round finished
        self.retryable: set = set()     # blocks skipped after missed grasps: they still lie in the tray
        self.placed: list = []          # slot targets this task has placed into (occupied for the whole task)
        self.waiting_operator = False
        self.hooks.append(self._standby_hook)

    def _ask_shortage(self, needed: dict):
        """No human in the loop: the short items are skipped (ledger target lowered, shortage recorded), the rest is
        finished, and the arm goes home. No question is created."""
        self._write(self.ledger.skip_short(needed, self.t))
        self._asked_shortage = self.ledger.revision
        far = {}
        for c in needed:
            n = sum(not self.reachable(self.block_xy(b)) for b in self.available(c))
            if n:
                far[c] = n
        blocks = (self.inventory or {}).get("blocks", {})
        missed = {c: n for c in needed if (n := sum(1 for b in blocks.get(c, []) if b in self.skipped
                                                   and b not in self.delivered_blocks and b != self.holding))}
        self.emit("shortage_skipped", missing=dict(needed), delivered={c: n for c, n in self.ledger.delivered.items() if n},
                  **({"out_of_reach": far} if far else {}), **({"missed": missed} if missed else {}))
        if self.inventory is not None:
            self.inventory["stale"] = True

    def retry_skipped(self):
        """A new order or a look: try the blocks skipped after misses once more. A dropped block (uncertain) stays
        out."""
        for b in self.retryable:
            self.skipped.discard(b)
            self.attempts[b] = 0
        self.retryable.clear()

    def _standby_hook(self, e: dict):
        if e["kind"] == "block_skipped" and e.get("reason") != "dropped":
            self.retryable.add(e["block"])
        elif e["kind"] == "order":
            self.retry_skipped()
        if e["kind"] == "task_done":
            self.round_done = True
        elif e["kind"] == "order" and self.round_done:      # a new round: count its deliveries, standby once again
            self.round_done, self.round_base, self.standby_after = False, len(self.delivery_seq), self.standby_cfg
            self.round_t0, self.round_waited, self.wait_t0 = e["t"], 0.0, None
        if e["kind"] == "waiting_operator":
            self.wait_t0 = e["t"]
        elif e["kind"] == "operator_continue" and getattr(self, "wait_t0", None) is not None:
            self.round_waited += e["t"] - self.wait_t0
            self.wait_t0 = None
        if e["kind"] == "task_done" and getattr(self, "round_t0", None) is not None:
            n = len(self.delivery_seq) - self.round_base
            total = e["t"] - self.round_t0
            self.round_t0 = None
            self.emit("round_time", delivered=n, seconds=round(total, 1), waited=round(self.round_waited, 1))
        if e["kind"] == "verified" and self.standby_after \
                and len(self.delivery_seq) - self.round_base == int(self.standby_after) \
                and not self.waiting_operator and self.ledger.needed():     # done already: no standby
            self.waiting_operator = True
            self.standby()
            self.emit("waiting_operator", delivered=len(self.delivery_seq))

    def view(self) -> dict:
        return {**super().view(), "waiting_operator": self.waiting_operator,   # the chat's 「好了，繼續」
                "slots": self.slot_view(), "placement_blocks": self.placement_blocks()}

    def placement_blocks(self) -> list:
        """Blocks the last look saw in the beige tray, where they are (the chat page's map)."""
        tr = self.tracker
        return [{"color": c, "xy": [round(float(tr.pos[b][0]), 4), round(float(tr.pos[b][1]), 4)]}
                for b, c in enumerate(tr.colors) if tr.tray[b] == "placement"]

    def slot_view(self) -> list:
        """The beige slots for the chat page's map (12/02): what the last look saw in each (within 4 cm), or "placed"
        when this task placed there and the look did not see it."""
        tr, out = self.tracker, []
        named = [(f"P{i + 1}", xy) for i, xy in enumerate(self.cfg["placement_slots"])]
        if getattr(self.arm, "plush_slot", None) is not None:
            named.append(("P0", self.arm.plush_slot))
        for name, xy in named:
            seen = next((c for b, c in enumerate(tr.colors) if tr.tray[b] == "placement"
                         and np.hypot(tr.pos[b][0] - xy[0], tr.pos[b][1] - xy[1]) < 0.04), None)
            used = any(np.hypot(xy[0] - p[0], xy[1] - p[1]) < 0.02 for p in self.placed)
            out.append({"name": name, "color": seen or ("placed" if used else None)})
        return out

    def look_now(self):
        """The chat's 看桌面 while a task is open and the arm idle at park: one D455 look (the Observe skill), so the
        ledger's view of both trays and the chat's map follow what the operator moved."""
        if self.skill is not None:
            raise RuntimeError("手臂正在動作，等它做完再看")
        if self.waiting_operator:
            raise RuntimeError("手臂待命中：處理完說「好了，繼續」，手臂就會重看")
        self.retry_skipped()
        self.observe_at = self.t

    def operator_continue(self):
        if self.waiting_operator:
            self.retry_skipped()
            self.waiting_operator = False
            self.standby_after = None           # once per task
            if self.inventory is not None:
                self.inventory["stale"] = True
            self.emit("operator_continue")

    def _look(self, reason: str):
        if self.waiting_operator:
            self.state = "waiting"
            return None
        return super()._look(reason)

    def _start(self, cls, **params):
        if cls.name == "place" and params.get("tray") == "placement" and params.get("xy") is not None:
            self.placed.append([float(v) for v in params["xy"]])
        if cls.name == "pick" and "block" in params:     # shown in the chat's progress line
            plush = self.tracker.colors[params["block"]] == PLUSH
            params["method"] = getattr(self.arm, "plush_method", "program") if plush else "program"
        return super()._start(SKILLS.get(cls.name, cls), **params)

    def free_slot(self, b: int):
        if self.tracker.colors[b] == PLUSH:
            xy = getattr(self.arm, "plush_slot", None)
            return list(map(float, xy)) if xy is not None and self._free(xy, ignore=b, radius=0.06) else None
        for xy in self.cfg["placement_slots"]:
            used = any(np.hypot(xy[0] - p[0], xy[1] - p[1]) < 0.02 for p in self.placed)
            if not used and self._free(xy, ignore=b):        # 11/30: a look that missed the red in P1 gave P1 again
                return list(map(float, xy))
        return None

    def _in(self, b: int, tray: str) -> bool:
        return b < len(self.tracker) and self.tracker.tray[b] == tray

    def associate(self, items: list) -> tuple:
        blocks, poses = {}, {}
        for it in items:
            b = it["block"]
            if b == self.holding or b in self.delivered_blocks:
                continue
            blocks.setdefault(it["color"], []).append(b)
            poses[b] = {"xy": list(it["xy"]), "yaw": float(it["yaw"]), "color": it["color"], "source": it["source"]}
        return blocks, poses, []

    def reachable(self, xy) -> bool:
        tr = self.tracker
        if any(c == PLUSH and abs(tr.pos[b][0] - xy[0]) < 1e-3 and abs(tr.pos[b][1] - xy[1]) < 1e-3
               for b, c in enumerate(tr.colors)):
            return True            # the plush stands where it is put out; an unreachable head fails the pick
        key = (round(float(xy[0]), 3), round(float(xy[1]), 3))
        if key not in self._reach_cache:
            self._reach_cache[key] = bool(self.arm.reachable(key))
        return self._reach_cache[key]

    def make_obs(self) -> Obs:
        ee = np.asarray(self.arm.ee(), float)
        tr = self.tracker
        blocks = [ee.copy() if b == self.holding else (tr.pos[b] if tr.tray[b] else AWAY) for b in range(len(tr))]
        return Obs(t=time.monotonic() - self.t_origin, ee=ee, qd_max=0.0, jaw=0.0, blocks=blocks,
                   block_yaw=list(tr.yaw), block_speed=[0.0] * len(tr))
