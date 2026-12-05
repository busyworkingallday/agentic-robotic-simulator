"""Finals whole-order scene (agentic_sim.task.finals): the task flow in the kinematic fake world of test_task.

A shortage is skipped and reported; the scene removes the shortage colour only at a settled standby; the run
finishes without a question or a wait. Camera observations need rendering and are covered by the MuJoCo GUI
acceptance (tools/finals.py batch).
"""

import copy
import os
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)

from agentic_sim.chat.zh import Words  # noqa: E402
from agentic_sim.config import load, v  # noqa: E402
from agentic_sim.kinematics import So101Chain  # noqa: E402
from agentic_sim.scene_layout import trays, yaw_quat  # noqa: E402
from agentic_sim.task.finals import layout, resolve  # noqa: E402
from agentic_sim.task.ledger import Ledger  # noqa: E402
from agentic_sim.task.runner import TaskRunner  # noqa: E402
from agentic_sim.teleop.ee_target import load_controller  # noqa: E402
from test_task import DT, FakeWorld  # noqa: E402

LAB = load("configs/scenes/lab_20261125.yaml")


class FinalsWorld(FakeWorld):
    """The fake world on the lab scene with the finals layout, plus the scene operations the director uses."""

    def __init__(self, out_dir, roles=("red", "blue", "yellow"), seed=11, answer="substitute", move=False):
        path = "configs/tasks/finals_shortage.yaml"
        spec = load(path)
        spec["finals"].update(roles=dict(zip(("shortage", "priority", "substitute"), roles)), answer=answer,
                              perception="sim_truth")
        spec["finals"]["layout"]["seed"] = seed
        spec["finals"]["move_substitute"] = move
        self.spec_path = os.path.join(out_dir, f"finals_{answer}.yaml")
        with open(self.spec_path, "w") as f:
            yaml.safe_dump(spec, f)
        _, colors, rec = layout(copy.deepcopy(LAB), resolve(spec), "configs/teleop.yaml", log=lambda m: None)
        self.chain = So101Chain.from_dict(load("configs/so101_chain.yaml"))
        self.ctrl = load_controller(self.chain, load("configs/teleop.yaml"), base_pos=v(LAB["robot"]["base_pos"]),
                                    scene=LAB)
        self.edge = float(v(LAB["block"]["edge"]))
        self.blocks = [np.array(p, float) for p in rec["positions_m"]]
        self.yaws = list(rec["yaw_degs"])
        self.trays = trays(LAB)
        self.attached, self.t = {}, 0.0
        self.q_prev = self.ctrl.state.q_cmd.copy()
        self.removed = set()
        self.runner = TaskRunner(self.ctrl, LAB, [p.copy() for p in self.blocks], colors, DT, log=lambda m: None,
                                 scenario=self.spec_path, world_ops=self)
        self.ex = self.runner.ex

    def block_pose(self, b):
        return self.blocks[b].copy(), np.array(yaw_quat(self.yaws[b]))

    def remove_block(self, b):
        self.blocks[b] = np.array([-1.2, -0.6 + 0.06 * b, 0.4])
        self.removed.add(b)

    def place_block(self, b, xyz, yaw_deg):
        self.blocks[b] = np.array(xyz, float)
        self.yaws[b] = yaw_deg
        self.removed.discard(b)


def test_a_shortage_is_skipped_and_reported_and_the_run_finishes(tmp_path):
    """Order 1 blue + 2 red with only 1 red left after standby: skip the short red, report it, finish, no hang."""
    w = FinalsWorld(tmp_path)
    w.run(lambda w: w.runner.done, max_s=300.0)          # FakeWorld.run fails the test on timeout
    res = w.runner.result(w.obs(0.0), "fake")
    failed = [c for c in res["checks"] if not c["ok"]]
    assert not failed, failed
    assert w.ex.question is None and w.ex.state == "done"
    assert w.placed() == {"red": 1, "blue": 1}
    ev = next(e for e in w.ex.events if e["kind"] == "shortage_skipped")
    assert ev["missing"] == {"red": 1} and w.ex.ledger.snapshot().get("short") == {"red": 1}
    words = Words(load("configs/chat.yaml")["colors"])
    assert words.event(ev) == "缺 紅色 1 個／已跳過"
    replayed = Ledger.replay([e for e in w.ex.ledger.events])
    assert replayed.snapshot().get("short") == {"red": 1}
    done = next(e for e in w.ex.events if e["kind"] == "task_done")
    assert "缺 紅色 1 個／已跳過" in words.event(done)
    fin = res["finals"]
    assert fin["removed"] and fin["standby"]["ok"] and not fin["restocked"]


def test_a_new_order_clears_previous_short():
    led = Ledger()
    led.set_order({"red": 2}, "total", 0.0)
    led.verified("red", 1, 1.0, 0)
    led.skip_short({"red": 1}, 2.0)
    assert led.short == {"red": 1} and Ledger.replay(led.events).short == {"red": 1}
    led.set_order({"red": 1}, "total", 3.0)
    assert led.short == {} and "short" not in led.snapshot()
    assert "short" not in Ledger.replay(led.events).snapshot()


def test_roles_are_read_from_the_scene_not_fixed(tmp_path):
    w = FinalsWorld(tmp_path, roles=("purple", "orange", "dark_green"), seed=21)
    w.run(lambda w: w.runner.done, max_s=300.0)
    res = w.runner.result(w.obs(0.0), "fake")
    assert not [c for c in res["checks"] if not c["ok"]]
    first = next(e for e in w.ex.events if e["kind"] == "verified")
    assert first["color"] == "orange" and w.placed() == {"purple": 1, "orange": 1}


def test_finals_question_wording():
    words = Words(load("configs/chat.yaml")["colors"])
    q = {"qkind": "shortage", "id": 1, "options": ["substitute", "wait"], "substitute_candidates": ["yellow"],
         "delivery_sequence": ["blue", "red"], "missing": {"red": 1}}
    assert words.question(q) == "一藍一紅已放好，還缺一紅。要換成黃的，還是等你補紅？（問題 1）"
    q2 = dict(q, delivery_sequence=["blue", "blue"], missing={"blue": 1}, substitute_candidates=["red"])
    assert words.question(q2) == "兩藍已放好，還缺一藍。要換成紅的，還是等你補藍？（問題 1）"   # not 一藍一藍
    assert "看不清" in words.event({"kind": "observation_unclear", "reason": "x"})


def test_resolve_rejects_repeated_roles():
    with pytest.raises(ValueError):
        resolve({"finals": {"roles": {"shortage": "red", "priority": "red", "substitute": "blue"}}})


def test_chat_loads_the_experiment_of_the_finals_scene(monkeypatch):
    """`tools/finals.py chat` starts tools/lab.py with the experiment whose scene is the finals scene (11/25 trays);
    the old default lab_20261120 cannot place the four finals blocks in its storage tray."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("finals_tool", os.path.join(ROOT, "tools", "finals.py"))
    finals_tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(finals_tool)
    assert finals_tool.chat_experiment() == "lab_20261125"
    monkeypatch.setattr(finals_tool, "SCENE", "configs/scenes/no_such_scene.yaml")
    with pytest.raises(SystemExit, match="--lab --experiment"):
        finals_tool.chat_experiment()
