#!/usr/bin/env python3
"""Finals drill without the chat page: rounds of the finals order on tools/real_task_server.py, the operator laying
out 2 blue, 1 red, 1 yellow again between rounds; every grasp is logged for the success map (docs/grasp-refine.md).

  terminal 1:  LABEL=<version> tools/lab_day.sh task-server      # the arm; y enables torque (operator check first)
  terminal 2:  uv run tools/finals_drill.py --rounds 10 [--order red:1,blue:2,yellow:1]
  afterwards:  tools/lab_day.sh grasp-map report block            # k / n per 40 mm cell, per version

A round: the ledger is cleared -> the D455 looks (arm at park) until the pink tray shows the layout and the beige tray
is empty, with no hand over the trays, twice in a row -> the order (its first colour placed first) -> the executor
picks and places (a missed block is retried, then skipped) -> done: grasps, misses and seconds of the round. A shortage
question is answered with the first substitute, a standby (STANDBY_AFTER) is continued at once: the drill has no
teammate step. The arm parks at the end of every round, so the operator reaches into the trays only then.

Stops after --rounds, after two rounds in a row with nothing delivered, on a question it cannot answer, or on
Ctrl-C (nothing more is sent; a motion under way finishes; end the server with q q in its terminal).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from agentic_sim.server.client import RemoteError, SimClient  # noqa: E402

ZH = {"red": "紅", "blue": "藍", "yellow": "黃", "orange": "橘", "purple": "紫", "cyan": "青", "light_green": "淺綠",
      "dark_green": "深綠"}


def parse_order(text: str) -> dict:
    out = {}
    for part in text.split(","):
        c, n = part.split(":")
        out[c.strip()] = int(n)
    return out


def counts(d: dict) -> str:
    return "、".join(f"{ZH.get(c, c)} {n}" for c, n in d.items() if n) or "無"


def wait_layout(call, want: dict, log, poll_s=2.0):
    """Look until the pink tray shows `want`, the beige tray is empty and nothing is over the trays, twice in a row."""
    last, said = None, None
    while True:
        r = call("scan")
        seen = (tuple(sorted((r.get("storage") or {}).items())), tuple(sorted((r.get("placement") or {}).items())))
        ok = dict(seen[0]) == want and not seen[1] and r.get("clear", True)
        line = f"等擺放：粉盤 {counts(dict(seen[0]))}；米盤 {counts(dict(seen[1]))}" + \
            ("" if r.get("clear", True) else f"（{r.get('reason')}）")
        if line != said:
            log(line)
            said = line
        if ok and seen == last:
            return
        last = seen if ok else None
        time.sleep(poll_s)


def run_round(call, order: dict, log, timeout_s=420.0) -> dict:
    call("task_order", counts=order, mode="total")
    t0, cursor = time.monotonic(), 0
    stats = {"grasps": 0, "missed": 0, "skipped": 0, "delivered": 0, "seconds": None, "stopped": None}
    while time.monotonic() - t0 < timeout_s:
        r = call("task_events", since=cursor)
        cursor = r.get("next", cursor)
        for e in r.get("events", []):
            k = e["kind"]
            if k == "skill_start" and e.get("skill") == "pick":
                stats["grasps"] += 1
            elif k == "skill_done" and e.get("skill") == "pick" and e.get("status") == "failed":
                stats["missed"] += 1
                log(f"  夾空（{e.get('failure_reason')}）")
            elif k == "block_skipped":
                stats["skipped"] += 1
            elif k == "verified":
                stats["delivered"] += 1
                log(f"  交付 {ZH.get(e.get('color'), e.get('color'))}")
            elif k == "round_time":
                stats["seconds"] = e.get("seconds")
        st = call("task_state")
        q = st.get("question")
        if q:
            if q.get("kind") == "shortage" and "substitute" in q.get("options", []) and q.get("substitute_candidates"):
                c = q["substitute_candidates"][0]
                log(f"  缺料：{counts(q.get('missing') or {})}，換成 {ZH.get(c, c)}")
                call("task_answer", id=q["id"], choice="substitute", color=c)
            else:
                stats["stopped"] = f"問題沒辦法自動回答：{q.get('text')}"
                return stats
        if st.get("waiting_operator") and st.get("skill") is None:
            log("  待命：演練沒有隊友步驟，直接繼續")
            call("task_continue")
        if st.get("state") == "done" and st.get("skill") is None and (st.get("ledger") or {}).get("done"):
            if stats["seconds"] is None:
                time.sleep(0.5)
                continue
            return stats
        time.sleep(0.5)
    stats["stopped"] = f"超過 {timeout_s:.0f} 秒沒完成"
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--order", default="red:1,blue:2,yellow:1", help="colour:count,... in placing order")
    ap.add_argument("--layout", default="blue:2,red:1,yellow:1", help="what the pink tray must show before a round")
    a = ap.parse_args(argv)
    order, want = parse_order(a.order), parse_order(a.layout)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)   # noqa: E731
    c = SimClient.for_backend("real", name="finals-drill", timeout=20.0)
    c.connect()
    call = c.call
    total, empty_rounds = [], 0
    try:
        for n in range(1, a.rounds + 1):
            st = call("task_state")
            if st.get("skill") is not None:
                log("手臂還在動，等它停下…")
                while call("task_state").get("skill") is not None:
                    time.sleep(0.5)
            call("task_stop")
            log(f"第 {n} 輪：請在粉盤隨機擺 {counts(want)}，米盤清空，手離開托盤")
            wait_layout(call, want, log)
            log(f"第 {n} 輪開始：下單 {counts(order)}（{ZH.get(next(iter(order)), '')}先放）")
            s = run_round(call, order, log)
            total.append(s)
            sec = f"{s['seconds']:.0f} 秒" if s["seconds"] else "-"
            log(f"第 {n} 輪：交付 {s['delivered']}，夾取 {s['grasps']} 次、夾空 {s['missed']}、跳過 {s['skipped']}，{sec}"
                + (f"；停止：{s['stopped']}" if s["stopped"] else ""))
            if s["stopped"]:
                break
            empty_rounds = empty_rounds + 1 if not s["delivered"] else 0
            if empty_rounds >= 2:
                log("連續兩輪沒有交付，停止")
                break
    except KeyboardInterrupt:
        log("Ctrl-C：不再送指令（手臂做完目前的動作）")
    except RemoteError as e:
        log(f"伺服器拒絕：{e}")
    g = sum(s["grasps"] for s in total)
    m = sum(s["missed"] for s in total)
    secs = [s["seconds"] / s["delivered"] for s in total if s["seconds"] and s["delivered"]]
    log(f"共 {len(total)} 輪：夾取 {g} 次，成功 {g - m}（{100 * (g - m) / g:.0f}%）" if g else f"共 {len(total)} 輪")
    if secs:
        log(f"每顆平均 {sum(secs) / len(secs):.0f} 秒（含夾空重試）")
    log("成功率地圖：tools/lab_day.sh grasp-map report block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
