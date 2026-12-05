"""Manual restock experiment (configs/tasks/manual_restock.yaml, agentic_sim.task.restock) in the kinematic fake world.

The scripted run answers "wait" and restocks with the same action as the chat page's 補料 tool: nothing is picked
before the restock, one red is delivered, and the other red, the yellow and the blues stay where they are. A restock
while the arm is still moving is refused and moves nothing.
"""

import os
import time
import sys

import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)

from agentic_sim.config import load, v  # noqa: E402
from agentic_sim.kinematics import So101Chain  # noqa: E402
from agentic_sim.scene_layout import block_in_tray, block_layout, trays, yaw_quat  # noqa: E402
from agentic_sim.task.restock import RestockRefused  # noqa: E402
from agentic_sim.task.runner import TaskRunner  # noqa: E402
from agentic_sim.teleop.ee_target import load_controller  # noqa: E402
from test_task import DT, FakeWorld  # noqa: E402

LAB = load("configs/scenes/lab_20261120.yaml")     # the scene the chat's MuJoCo experiment loads
SPEC = "configs/tasks/manual_restock.yaml"


class RestockWorld(FakeWorld):
    def __init__(self, out_dir, events=(), order=None):
        spec = load(SPEC)
        spec.update(events=list(events), timeout_s=120)
        if order:
            spec["order"] = order
        path = os.path.join(out_dir, "manual_restock.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(spec, f)
        colors = list(spec["blocks"])
        self.chain = So101Chain.from_dict(load("configs/so101_chain.yaml"))
        self.ctrl = load_controller(self.chain, load("configs/teleop.yaml"), base_pos=v(LAB["robot"]["base_pos"]),
                                    scene=LAB)
        lay = block_layout(LAB, colors=colors)
        self.edge = lay.edge
        self.blocks = [np.array(p, float) for p in lay.init_pos]
        self.yaws = [0.0] * len(colors)
        self.trays = trays(LAB)
        self.attached, self.t = {}, 0.0
        self.q_prev = self.ctrl.state.q_cmd.copy()
        self.runner = TaskRunner(self.ctrl, LAB, lay.init_pos, colors, DT, log=lambda m: None, scenario=path,
                                 world_ops=self)
        self.ex = self.runner.ex

    def block_pose(self, b):
        return self.blocks[b].copy(), np.array(yaw_quat(self.yaws[b]))

    def place_block(self, b, xyz, yaw_deg):
        self.blocks[b] = np.array(xyz, float)
        self.yaws[b] = yaw_deg

    def in_storage(self):
        return [b for b, p in enumerate(self.blocks) if block_in_tray(p, self.trays["storage_pink"], self.edge)]


def test_wait_then_restock_takes_one_red_only(tmp_path):
    w = RestockWorld(tmp_path, order={"red": 1}, events=[
        {"when": {"event": "question", "kind": "shortage"}, "after_s": 2.0, "answer": {"choice": "wait"}},
        {"when": {"event": "answer", "choice": "wait"}, "after_s": 3.0, "restock": True}])
    assert w.in_storage() == [0, 1]                     # only the blues on the table at the start
    w.run(lambda w: w.runner.done, max_s=120.0)
    res = w.runner.result(w.obs(0.0), "fake")
    failed = [c for c in res["checks"] if not c["ok"]]
    assert not failed, failed
    assert w.placed() == {"red": 1}
    assert sorted(w.ex.world.colors[b] for b in w.in_storage()) == ["blue", "blue", "red", "yellow"]
    q = next(e for e in w.ex.events if e["kind"] == "question")
    assert q["missing"] == {"red": 1}
    assert [a for _, _, a in w.runner.scenario.applied if "restock" in a][0]["restock"] == {"restocked": {"yellow": 1, "red": 2}}


def test_restock_is_refused_while_the_arm_moves(tmp_path):
    w = RestockWorld(tmp_path)
    w.run(lambda w: w.t > 0.2)
    with pytest.raises(RestockRefused, match="還沒有缺料"):       # no order yet: nothing to restock for
        w.runner.restock.request("tool")
    w.ex.order({"red": 1}, "total")
    w.run(lambda w: w.ex.question is not None)
    with pytest.raises(RestockRefused, match="等補料"):          # asked, not answered: the executor would not look
        w.runner.restock.request("tool")
    w.ex.order({"blue": 1, "red": 1}, "total")                   # a blue first: the arm leaves home
    w.run(lambda w: w.ex.skill is not None and w.ex.skill.name == "pick")
    with pytest.raises(RestockRefused):
        w.runner.restock.request("tool")
    assert w.in_storage() == [0, 1]
    assert [e["action"] for e in w.ex.events if e["kind"] == "scene"] == ["restock_refused"] * 3


def test_wait_after_a_delivery_goes_home_so_restock_is_allowed(tmp_path):
    w = RestockWorld(tmp_path, order={"blue": 1, "red": 1}, events=[
        {"when": {"event": "question", "kind": "shortage"}, "after_s": 2.0, "answer": {"choice": "wait"}},
        {"when": {"event": "answer", "choice": "wait"}, "after_s": 4.0, "restock": True}])
    w.run(lambda w: w.runner.done, max_s=120.0)
    res = w.runner.result(w.obs(0.0), "fake")
    ok = {c["name"]: c["ok"] for c in res["checks"]}
    assert ok["restocked"] and ok["no_pick_before_restock"] and ok["rest_of_batch_untouched"], res["checks"]
    assert w.placed() == {"blue": 1, "red": 1}


def test_the_page_asks_for_the_restock_and_says_what_the_arm_saw(tmp_path):
    """12/05: the arm asks 「要補料嗎？」 once it waits at park; the user's 「補料」 restocks (no tool-list button)."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from agentic_sim.chat.llm import ReplayLLM
    from chat_web import WebChat
    from test_chat import CFG, FakeServer, I

    class RestockServer(FakeServer):          # the two MuJoCo server commands the restock adds
        def cmd_task_state(self):
            return {**super().cmd_task_state(), "restock": self.session.task.restock.view()}

        def cmd_scene_restock(self):
            return self.session.task.restock.request("tool")

    w = RestockWorld(tmp_path)
    srv = RestockServer(w)
    app = WebChat(lambda name: srv, ReplayLLM({"我要一顆紅色": I("order_total", [("red", 1)]),
                                              "等補料": I("answer", question_id=1, choice="wait")}),
                  {**CFG, "restock_tool": True})
    app.connect()
    assert "restock" not in [t["name"] for t in app.tools if t.get("menu", True)]   # not in the 「/」 list

    def say(text):
        app.send(text, app.question and app.question[1], app.question and app.question[1])
        while app.busy:                       # the arm keeps running while the turn (or tool) works
            w.step()
            time.sleep(0.001)
        app.pump()

    say("我要一顆紅色")
    w.run(lambda w: w.ex.question is not None, max_s=w.t + 30)
    app.pump()
    assert "等補料" in app.question[2]
    say("等補料")
    w.run(lambda w: w.runner.restock.request_pending() is not None, max_s=w.t + 30)
    app.pump()
    text, qid, quick = app.question
    assert "要補料嗎" in text and "紅色 1" in text and qid is None and quick == ["補料"]
    say("補料")
    said = [l["text"] for m in app.log if m["kind"] == "lines" for l in m["lines"]]
    assert any("補料完成" in t and "手臂重看粉盤，看到" in t and "紅色 2" in t for t in said), said[-3:]
    w.run(lambda w: w.ex.state == "done", max_s=w.t + 60)
    assert w.placed() == {"red": 1}
    app.pump()
    assert app.question is None
