# 程式技能的示範引導迭代

方塊和玩偶的夾取都是程式技能。程式由 Claude Code 依 D455 畫面和人工示範寫成，做法參考 Code as Policies（用程式表達策略）。程式在某些位置會失敗，例如盤緣和安全區邊界。這時操作者在失敗的位置用 leader 示範，Agent 讀示範、改參數或規則，再到同一組格子重量一次。每一輪的效果用成功率地圖量化。

這是「有人在迴路裡」的技能修正：人提供示範並核准上機，Agent 修改程式。系統不會自己改自己，所以不稱為 recursive self-improvement。相關做法有 Code as Policies、Voyager 的技能庫（技能失敗後修正再存回），以及 HG-DAgger（失敗時由人接手）。我們不宣稱這是新方法。

Claude Code 的操作步驟寫在 `.claude/skills/grasp-refine/SKILL.md`。

## 一輪的步驟

| 步驟 | 誰 | 入口 | 產出 |
|---|---|---|---|
| 1. 量 | 操作者擺放，手臂執行 | `LABEL=<版本> tools/lab_day.sh grasp-map plush`（或 `block`） | `outputs/grasp_trials.jsonl` 每次一行 |
| 2. 看圖 | Agent | `tools/lab_day.sh grasp-map report plush` | `outputs/grasp_map/plush.png`、`.json`：每個版本一欄，每格 k/n |
| 3. 示範 | 操作者 | 玩偶 `tools/lab_day.sh plush`；方塊 `tools/lab_day.sh grasp`。物件擺在失敗的格子，每格 2–3 筆 | 一般的示範 episode（含 D455、腕相機、閉爪標記） |
| 4. 讀示範 | Agent | `tools/grasp_map.py demos outputs/<日期>-plush` | 每筆閉爪時的抓點，換算成程式參數（徑向、切向、高度、張開量、夾住讀數）和中位數 |
| 5. 改 | Agent，操作者核准 | `configs/real_plush.json` 的 `grasp`（新的 `version`），或程式裡依位置的規則；MuJoCo 檢查 `tools/sim_plush_grasp.py --kinds real --yaws 0 60 120` 和測試 | 新版本 |
| 6. 再量 | 同步驟 1 | 同一組格子、同樣次數 | 地圖上新舊版本並排 |

- 量測時，每次從停放位用 D455 看、程式夾起、抬穩、放回原處、回停放位。夾空就張開、回停放位。
- 成功與否用夾爪讀數判斷（玩偶高於 `held_pct`，方塊高於 `HELD_PCT`），和任務伺服器相同。
- 任務伺服器的每次夾取也會記進同一份紀錄（`source: task-server`）。

## 驗收規則

- 同一組格子、同樣次數、同樣的擺法。玩偶的車身朝向輪流 0°、60°、120°，每格 3 次。方塊每格 2 次，朝向隨意。
- 每次照 D455 實際看到的位置分格，不照要求的位置。
- 報告寫 k/n，不只寫百分比。一格只有 2–3 次，單格差 1 次不算改善，要看整體和邊界區的合計。
- 示範的位置記在示範 session，驗收照全部格子量。示範過的格子進步、其他格子沒退步，才算這一版有效。
- 失敗的原檔保留，包括腕相機和紀錄。

## 可調的東西

| 技能 | 參數 | 位置 |
|---|---|---|
| 玩偶程式夾頭 | `radial_mm`、`tangential_mm`（抓點偏移）、`below_top_mm`（抓點在頭頂下多深）、`open_pct`、`close_pct`、`held_pct`、`lift_mm` | `configs/real_plush.json` 的 `grasp` |
| 方塊程式夾取 | `GRASP_M`（夾取高度）、`RETRY_OUT_MM`（重試往外補）、下垂補償 `CORR` | `agentic_sim/real_place.py`、`tools/real_task_server.py`、`tools/lab_day.sh` |
| 兩者 | 依位置的規則，例如「靠盤右緣時抓點往左移」 | 寫進對應的程式，並加測試 |

玩偶參數在 MuJoCo 的容許範圍（剛體頭）：徑向 −15 到 +5 mm、切向 ±7 mm、頭頂下 15–35 mm，見 `docs/plush.md`。

## 紀錄格式

`outputs/grasp_trials.jsonl` 每次夾取一行，欄位如下。

| 欄位 | 內容 |
|---|---|
| `time` | 時間 |
| `object` | `block` 或 `plush` |
| `color` | 方塊顏色，玩偶是 `plush` |
| `x`、`y` | D455 量到的位置，基座座標 m |
| `yaw_deg` | 朝向 |
| `success` | 是否夾到 |
| `reason` | 失敗原因：`missed`、`fallen`、`IK 無解`、`抬起 IK 無解` |
| `gripper_pct` | 夾爪讀數 |
| `version` | 參數版本 |
| `method` | `program` 或 `act` |
| `source` | `grasp-map`、`task-server` 或 `auto` |

- grasp-map 另外記 `cell`、`session` 和要求的朝向 `asked_yaw_deg`。
- 玩偶另外記 `plan`：實際的抓點、高度和參數。

## 基線：11/27 方塊

`tools/grasp_map.py import-auto outputs/261127-auto` 把 11/27 的程式自動收集匯入成 45 筆紀錄，版本 `1127-auto`：成功 32、夾空 13（71%）。用 40 mm 的格子看：

- 粉盤右緣（x 220、y 100 mm 那格）4/9，夾空最集中；
- 安全區邊界附近（x 260、y 180 mm 那格）8/11；
- 其他格大多全部成功或只失敗 1 次。

這和老師 11/30 的觀察一致：失敗集中在盤緣和安全區邊界。下一輪先在這兩區示範。

11/27 的人工示範（`outputs/261127-park`，40 筆）用 `demos` 讀出來的中位數：

- 閉爪點比方塊中心往外 2 mm、往左 2 mm；
- 抓點高度 35 mm，和程式相同；
- 夾爪張開 26%，夾住讀數 17%。
