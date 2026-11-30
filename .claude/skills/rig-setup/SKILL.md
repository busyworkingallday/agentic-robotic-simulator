---
name: rig-setup
description: Set up or restore the real SO-101 rig after the D455, the trays or the table changed (practice room, finals venue, a bumped tripod) — rough camera restore, camera pose fit from the arm, a new tray reference and corners, the sag correction CORR from aim checks, and a short finals drill that proves the grasps. Use when the user moves the camera or trays, arrives at a new site, sees program grasps miss in one direction, or mentions d455-restore, d455-capture, d455-fit, overlay, trays, corr-fit, CORR, 相機調整, 擺放, 抓取補償, 練習場地, 場地還原.
---

# 實機場地設定（相機、托盤、夾取補償）

每一步做完、檢查通過，才做下一步。Agent 讀輸出、判斷能不能進下一步；操作者動手和開扭力。指令都在 repo 根目錄執行，全部用 `tools/lab_day.sh`。

## 規則

- **安全**：照 `AGENTS.md` 的實機規則。
  - 開扭力前跟操作者確認：手臂在停放位、扭力關、工作區淨空。
  - 有人手要伸進托盤時，手臂一定要在停放位。
  - 收工用 `torque` 逐軸確認扭力全關。
- **不要回頭對舊的參考影像擺盤子**：相機只要動過，就不要用 `overlay` 對舊參考影像擺盤子。在新畫面裡對齊舊影像，盤子實際會偏掉。11/30 的例子：相機移了 6.8°、5.6 cm，對齊後盤子會偏約 5 cm。這時盤子擺在實體位置，重拍參考影像、重框盤子。
- **日期**：每一步的輸出照日期分開。
  - 新的一套用新的 `RIG_DATE`，輸出寫到新日期的資料夾，舊的保留。
  - 路線（`route`）跟手臂和停放支撐，相機或托盤動了不用重教；task-server 用路線的日期，再用 `--trays` 指到新的托盤框。
- **環境變數**：開新終端先 `unset LAB_DATE`，避免輸出被寫到別的日期。`POSE`、`CORR` 要 export，後面每一步都會讀。

## 步驟

| # | 誰 | 指令 | 通過條件 |
|---|---|---|---|
| 1 | 操作者 | `d455-restore`（盤子先拿開，手臂在停放位） | 高度差 3 mm 內，兩個傾角 ±0.5° 內，紫色邊緣大致貼著手臂基座和手臂。**不用全綠**：只要讓第 2 步收斂（幾公分、幾度以內） |
| 2 | 操作者擺手臂（扭力關），Agent 看結果 | `d455-capture`（約 8 個姿勢：兩個盤子的近端和遠端、高和低，按 Enter 時手離開畫面），然後 `d455-fit` | 殘差中位數 ≤ 10 mm（11/25 是 6.9 mm）。過大就重拍殘差最大的姿勢。輸出的位姿用 `export POSE=...` |
| 3 | 操作者擺盤子（空盤、手離開） | `RIG_DATE=<新日期> locate`，拿它的 `rgb.png` 當 `REFERENCE` 跑 `trays` 和 `zone-image` | `<新日期>-trays/annotated.png` 兩個框貼著盤緣外側；`overlay-zone.png` 米盤 P1–P4 都在橘色弧線內（不在就把米盤往手臂挪，重拍） |
| 4 | 操作者擺方塊 | `RIG_DATE=<新日期> d455` | 每顆都認得、顏色對；離盤壁至少 1 cm（靠在斜壁上的方塊頂面傾斜，會被當雜訊）；尺量一顆，差 ≤ 5 mm |
| 5 | 操作者用鍵盤對準，Agent 擬合 | `RIG_DATE=<路線日期> reach --trays outputs/<新日期>-trays/trays.json`：選方塊 → `g` → 用 `w/s a/d` 微調到夾爪正對方塊中心 → 想校高度就 `l` 再用 `r/f` → `k`。4–8 顆，分散在兩個盤子的近端、遠端、左、右。`q` 回停放位。然後 `corr-fit` | 「left with the new CORR」多數 ≤ 5 mm。改成 `export CORR=...`。少於 4 筆或兩個盤子結果差很多就補點 |
| 6 | 操作者開 task-server，Agent 跑演練 | `RIG_DATE=<路線日期> LABEL=<版本> task-server --trays outputs/<新日期>-trays/trays.json`，再 `uv run tools/finals_drill.py --rounds 3` | 夾取 ≥ 9 成；夾空沒有集中在同一方向。集中的話回第 5 步，在那一區多對幾顆 |

第 6 步的夾取都記進成功率地圖（版本名稱就是 `LABEL`）。接下來的優化照 `grasp-refine` skill 做。

## 判斷

- **夾空集中在某一個方向**（例如都偏外或偏同一側）：多半是補償或位姿的問題，回第 5 步，不是夾取參數的問題。
- **放置後沒確認到**、**米盤某格被重複使用**、**粉盤的方塊時有時無**：先看相機和托盤框。
  - 第 3 步的框是否貼合盤緣；
  - 方塊有沒有靠在盤壁上；
  - 看桌面時手臂是否在停放位（在起姿看桌面，手臂可能被誤認成玩偶）。
- **`corr-fit` 警告誤差隨位置變化**：本來對準的點，套用新 `CORR` 後反而變差。11/30 就發生過：位姿殘差 9.3 mm，粉盤右側靠手臂幾乎不用修，越往左、越往遠越要修。這是相機位姿的問題，不要套用那個 `CORR`。只採用下降點的高度（z），然後重做第 2 步，姿勢更分散、多拍幾個，目標殘差 ≤ 7 mm，再回第 5 步。
- **擬合殘差偏大**（> 10 mm）：通常是拍的姿勢太集中，或按 Enter 時畫面裡有手。不要拿偏大的位姿進第 5 步，補償會把誤差吸收進去，換個位置就失效。

## 報告

最後給操作者一張表：
- 位姿殘差；
- 相機相對上一套移動了多少；
- 托盤框和 P1–P4 的檢查結果；
- 新舊 `CORR` 和每個對準點補償前、補償後的誤差（mm）；
- 演練的夾取 k/n 和每顆耗時；
- 這一套的檔案：`POSE` 位姿檔、`TRAYS` 托盤框、`REFERENCE` 參考影像。
