---
name: grasp-refine
description: One refinement round of a real-arm program grasp skill (plush head grasp or block grasp) on the SO-101 — measure a per-cell success map, read the operator's leader demonstrations at the failing cells, propose a new parameter version or position rule, check it in MuJoCo and tests, and compare before / after on the same cells. Use when the user asks to improve, tune or quantify the program grasp, mentions grasp-map, success map, coverage, failure cells, tray edge / safe-zone misses, or "示範引導", "成功率地圖", "夾空", "盤緣".
---

# 程式夾取的一輪迭代

方法、驗收規則與紀錄格式：`docs/grasp-refine.md`。玩偶夾法和 MuJoCo 容許範圍：`docs/plush.md`。

## 規則

- **安全**：照 `AGENTS.md` 的實機規則。開扭力前跟操作者確認：
  - 手臂在停放位、扭力關；
  - 工作區淨空、米盤淨空；
  - 粉盤只放這次要試的物件。
- **上機前**：新參數要先過 MuJoCo 檢查和測試，並由操作者核准；Agent 不自行上機。
- **量化**：同一組格子、同樣次數、同樣擺法，報告寫 k/n。示範過的格子進步、其他格子沒退步，才算有效。單格差 1 次不算改善。
- **版本**：每一版參數用新的標籤（玩偶改 `configs/real_plush.json` 的 `grasp.version`，量測時 `LABEL=` 同名）。舊版保留在紀錄裡，用來比較。
- **用詞**：這是有人在迴路裡的技能修正，不稱 recursive self-improvement，也不宣稱是新方法。

## 步驟

1. **現況**：先讀紀錄，不要重量已經有的版本。
   - **還沒有任何實機紀錄的技能**（例如玩偶 p0 只在 MuJoCo 驗過）：先做第 3、4 步。在決賽會用的位置示範 3–5 筆，把示範的中位數跟現行參數比。差很多時，先依示範出一版新參數（過 MuJoCo 檢查），再做第 2 步量測。方塊的參數也是這樣來的：11/27 錄了 40 筆示範。
   ```
   tools/lab_day.sh grasp-map report plush      # 或 block
   ```
   讀 `outputs/grasp_map/<object>.png` 和 `.json`。指出失敗的格子和原因（`reason`、`gripper_pct`、玩偶的 `plan`）。
2. **量測**（沒有這一版的數字時）：請操作者執行，並說明每次要做什麼。
   ```
   LABEL=<版本> tools/lab_day.sh grasp-map plush
   ```
   - 主控台會指定格子和朝向，D455 畫面上用黃框標出。
   - 操作者擺好物件後按 `g`；`s` 跳過這次，`q` 結束。
   - 預設次數：玩偶每格 3 次（朝向 0／60／120°），方塊每格 2 次。
   - 只量部分格子時加 `--cells i,j ...`。
3. **示範**：請操作者在失敗的格子用 leader 示範，每格 2–3 筆。
   - 玩偶用 `tools/lab_day.sh plush`，方塊用 `tools/lab_day.sh grasp`。
   - 示範要一致：同一套動作，抬穩 6 cm 以上再按 `c`。
4. **讀示範**：
   ```
   tools/grasp_map.py demos outputs/<日期>-plush
   ```
   - 這一步把每筆閉爪時的抓點換成程式參數：徑向、切向、頭頂下深度、張開量、夾住讀數。
   - 比較示範的中位數和現行參數。
   - 再看失敗那幾次的腕相機閉爪畫面，判斷原因，例如：
     - 合在物件前面：徑向偏短；
     - 夾到偏側：切向偏移或定位誤差；
     - 壓到頭：抓點太低；
     - 滑落：夾不緊或抬太快。
5. **改**：
   - 示範一致時，改全域參數（新 `version`）。
   - 只有某區不同時，寫依位置的規則，並加測試。
   - 玩偶的新參數要落在 MuJoCo 容許範圍內，跑：
     ```
     MENAGERIE_DIR=$PWD/outputs/mujoco_menagerie uv run --with opencv-python-headless python tools/sim_plush_grasp.py --kinds real --yaws 0 60 120
     ```
     再跑相關測試。
6. **請操作者核准**：說明改了什麼、依據哪幾筆示範、MuJoCo 結果。核准後回到步驟 2，用新標籤量同一組格子。
7. **報告**：
   - 新舊版本的整體 k/n；
   - 示範格和其他格的 k/n；
   - 退步的格子；
   - 下一輪要示範哪裡。
   - 附 `outputs/grasp_map/<object>.png`。
