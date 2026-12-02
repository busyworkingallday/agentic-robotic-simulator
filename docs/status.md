# 狀態、可沿用資產與待確認事項

更新：2026-12-02。

## 已完成

- 本 repo：README 與 docs 架構文件。
- 本 repo：Isaac Sim 最小桌面場景與 keyboard／mouse EE 操作（issue #1），以注入事件的驗收腳本完成抓放、不可達、失焦、暫停、reset 驗收。2026-11-17 加入主畫面滑鼠操作、專注模式與顏色 DR（預設關閉）；使用者實際操作確認手感可接受（2026-11-17）。之後加入面板改版（顏色 DR 與 seed、積木數量 1–8，Reset 套用）與傾斜抓取（到達範圍從約 0.28 m 擴大到約 0.40 m，傾斜上限 provisional）。見 [isaac-ee-teleop.md](isaac-ee-teleop.md)。
- 本 repo：實驗設定檔、選單、模擬伺服器控制協定與常駐 Isaac 伺服器（issue #3 的 P1、P2），見 [sim-server.md](sim-server.md)。MuJoCo backend（P3：同一份場景與控制器、和 Isaac 一致的鍵盤／滑鼠操作與操作面板、俯視圖、常駐伺服器）已完成，見 [mujoco-backend.md](mujoco-backend.md)；跨引擎比較（P4）已完成，見 [cross-engine-comparison.md](cross-engine-comparison.md)。
- 本 repo：需求帳本與可取消的技能執行器（issue #5）：改單、持物詢問、多交取回、缺料詢問在 Isaac 與 MuJoCo 的 GUI 驗收都通過。只用模擬真值，抓取為腳本化技能，此驗收使用腳本命令；#7 已接入聊天，整單的感知核對與 ACT 尚待整合。見 [task-executor.md](task-executor.md)。
- 本 repo：繁中命令列聊天層（issue #7）：自然語言下單、改單、回答問題與查詢進度，轉成任務執行器的結構化命令；模型 Qwen3.5-9B（本機 vLLM，可替換）。見 [chat-layer.md](chat-layer.md)。
- 本 repo：實驗室場景與相機視角（2026-11-20 配置，單臂）。依實驗室 RGB-D 錄影、關節讀值與照片重建托盤擺位與桌面，加入 D455 global 與腕部相機視角（Isaac、MuJoCo 共用場景檔），相機位姿由深度點與手臂網格的 ICP 推算。見 [lab-scene-cameras.md](lab-scene-cameras.md)。
- 本 repo：實驗室環境一鍵入口（#11）。`tools/lab.py` 依序開好模型服務、模擬伺服器（相機畫面固定在主畫面）與獨立的聊天視窗；腕部畫面預設套用由實拍推算的鏡頭變形。兩個引擎都完成「聊天下單 → 缺料詢問 → 聊天回答 → 完成」的競賽流程。見 [lab-entry.md](lab-entry.md)。
- 本 repo：模擬示範採集與讀回（#13，單臂）。Isaac 遙操作時錄 global 與腕部 RGB、同一步的命令與狀態，格式沿用實機原始錄製；讀回工具檢查完整性，並找出夾爪閉合、積木離盤、目標盤放開三個時刻。人工操作的成功示範讀回通過。轉成 LeRobot dataset 與 ACT 訓練留給後續 issue。見 [demo-capture.md](demo-capture.md)。
- 本 repo：共同入口第一版（#16，單臂）。`tools/sim.py` 新增「錄示範」與「檢查上一筆示範」：不必手填 Docker、場景或相機參數，也不需要模型服務；狀態取自錄製端，讀回走同一個離線工具，命令都可複製單獨執行。人工示範從入口錄製並讀回通過。見 [demo-capture.md](demo-capture.md#從共同入口錄製與讀回)。按 M 進入全螢幕操作工作區（兩個引擎）：右欄狀態、雙相機可切換原圖或標註，分開顯示 UI FPS、RTF 與感知結果年齡，右欄可把模擬器視窗錄成 MP4，並附效能對照。自動注入腳本的按鍵依模擬時間移動，開關感知時抓放結果相同。見 [operator-workspace.md](operator-workspace.md)。
- 抓前定位（[#19](https://github.com/jxuan083/agentic-robotic-simulator/pull/19)）：MuJoCo 主測 234/234（首次 233），相鄰紅塊 21/24，錯抓 0。Isaac 的 85000、90010、91053 在選用單次 Z 補償後都通過 80 ± 3 mm 並提起近顆；85000 另從 repo 新入口重播通過。詳見[腕部定位](wrist-alignment.md)。
- 本 repo：MuJoCo 決賽整單（中途缺料，改色或等補料）。
  - 三色角色寫在場景設定，布局依 seed 重現。
  - 第二筆交付後回待命點，停穩才由場景移除缺料色；執行器以相機重新觀測（全域加腕部複查）後才提問。
  - 等補料時，場景把積木放回另一個合法位置。
  - 驗收 12/12（三組角色 × 兩個 seed × 兩種回答），兩條聊天主秀也都通過。
  - 抓取為腳本技能，交付核對仍讀模擬真值；Isaac 本輪暫停。
  - 見 [finals-shortage.md](finals-shortage.md)。
- 實機（2026-11-25，原分支 `feat/real-teleop-record-replay`，已併入 `feat/real-task-server`）：右臂停放位 ⇄ 起姿固定路線（不轉腕）、leader 自動交接、D455 方塊定位（固定盤角，托盤座標）、從停放位開始的取放示範採集 `tools/lab_day.sh grasp`（只收粉 → 米，米盤三格輪替）。11/25 試錄 5 筆、4 筆成功、30 Hz。資料格式與決賽策略見 [real-progress.md](real-progress.md)。
- 實機資料與 ACT（11/26–11/28）：LeRobot 轉檔與 ACT 訓練入口（[real-training.md](real-training.md)）、自動採集與失敗時人工接手的設計（[real-dagger.md](real-dagger.md)）。柴犬玩偶 ACT 在 MuJoCo 研究過：25 筆示範閉環 50/50（[plush.md](plush.md)）。
- 實機整單（11/27 起，分支 `feat/real-task-server`，PR #27）：
  - 實機任務伺服器講模擬端的 `task_*` 協定，聊天層和執行器的決策規則不改；另有模擬桌面，不接硬體也能跑完整流程。
  - 方塊與玩偶都用程式夾取（11/30 決定），每次夾取記進成功率地圖；參數迭代方式見 [grasp-refine.md](grasp-refine.md)。
  - 決賽演練（不經聊天）：11/30 23/25；12/01 相機重裝、重做 D455 位姿後 12/13；12/02 12/13，每顆約 28 秒。夾空集中在粉盤靠手臂的右前角，決賽擺放避開。
  - 玩偶：12/01 錄 21 筆示範，分出坐、斜、躺三種姿態，各有一組夾法；實拍辨識 14/14。12/02 實機 p2 5/10（坐 2/2、躺 2/4、斜 1/4），低於 7 成，**決賽第二幕改用干擾色情境**，玩偶坐姿留作加演。
  - 12/02 實機聊天：打字和語音都能完整下單；干擾色不動、缺料時提問、換色後結單。修正：補料的方塊沿用被取下方塊的編號而一直被跳過；回「沒有某顏色」前先重看桌面；夾不到的方塊不去夾，改在問題裡說明。
  - 聊天頁（12/02）：右上角圖示（暫停、繼續、結束並停放、展示模式、腕部相機）、820 px 以上兩欄、進度只顯示最新一步、米盤格位、腕部相機（自動白平衡）。
  - 場地設定（`.claude/skills/rig-setup/SKILL.md`）：D455 位姿多起點擬合、托盤外框、4 顆方塊對準求補償 `CORR`；相機有沒有動看 ArUco 標記像素；D455 深度漂移逐幀以桌面校正。
  - 聊天在實驗室這台接 Ollama 的 qwen3.5（PR #28），決賽語句表 63/65；語音辨識在 GPU 上每句約 0.2 秒。
  - 見 [real-task.md](real-task.md)。
- 既有實機工作區（尚未移入 main）：雙臂 SO-101 實機遙操作、相機串流、馬達校正、影像／狀態記錄、DAgger 接管與資料保存程式可運作。

## 可沿用與待補介面

| 既有資產 | 沿用方式 | 待補 |
|---|---|---|
| 馬達校正與 LeRobot 校正格式 | 實機端繼續使用，`RobotProfile` 規劃以 ID 引用 | 現場確認指定右臂與校正對應，原始檔留在實機執行端 |
| 早期實機 RGB 設定與後續 D455 RGB-D 紀錄 | 實機 backend 的相機設定來源；位置轉換採用 RealSense 深度 | 在新 episode 讀回實際深度、時間戳及當天架位的內外參，再驗基座定位 |
| 影像／狀態記錄（LeRobot dataset） | 作為 episode 格式基礎 | 追溯欄位（環境來源、版本、結果）；sim 資料命名空間 |
| DAgger 控制權切換、清空動作佇列、人工／政策來源標記 | 實機與模擬 DAgger 的行為依據 | 單臂化；接到命令契約；修正資料 → 檢查 → 再訓練 → 比較的串接 |
| DAgger 加權資料載入器 | 再訓練時沿用加權概念 | 對應到 ACT 訓練流程 |
| WebSocket 推論服務／執行端分離 | 推論架構參考 | 接到 policy adapter |
| Leader 讀取與 JSONL 狀態格式（`validate`／`emit-example`／`replay`） | 同機 leader 輸入的起點；JSONL 用於錄製與重播 | 單臂選擇、本機輸入 adapter、關節與夾爪映射 |
| ACT／Diffusion Policy 訓練設定 | ACT 主線起點 | 單臂積木資料；目前無 ACT checkpoint |

既有實機工作區的資料集與 π0.5 checkpoint 屬雙臂衣物任務，不直接用於單臂積木任務。ACT 需要針對本案單臂積木任務蒐集資料並訓練，但沿用既有 LeRobot ACT 訓練設定，不從零重寫。

## 預計實作

1. 干擾色情境的決賽流程彩排與計時；玩偶坐姿再試 5 次，4/5 以上才加演。
2. 比賽平台（Jetson Thor）：12/04 在練習場地照 rig-setup 重做場地設定，確認模型服務、語音與腕部相機。
3. 決賽前收斂：演練、簡報素材。
4. 決賽後再考慮：ACT 取代程式夾取、DAgger 接管與再訓練比較。

## 待確認

| 項目 | 說明 |
|---|---|
| 軟體版本 | NVIDIA SO-101 Workshop 文件列 Isaac Sim 5.1.0／Isaac Lab 2.3.0／LeRobot 0.4.3；SimReady 文章採另一版本；既有實機工作區的不同環境分別使用 LeRobot 0.4.3 與 0.4.4。先維持各角色環境分開，選定共用資料格式與介面後再處理相容性。模擬端已實測鎖定 `nvcr.io/nvidia/isaac-lab:2.3.2`（Isaac Sim 5.1.0、`isaaclab` 0.54.2），見 [isaac-ee-teleop.md](isaac-ee-teleop.md#測試環境與版本) |
| 單臂選用 | 實驗室首批採集指定右臂 leader／follower，試錄時核對實際裝置與命令來源 |
| RealSense 規格 | 已記錄：D455（韌體 5.12.6、USB 2.1），彩色 1280×720／15 FPS（全程錄影）或 640×480／30 FPS（RGB-D），深度 Z16、1 mm，內參與 depth-to-color 轉換由 SDK 讀出 |
| 相機配置 | Global：D455 位姿已由深度與關節讀值推算（`estimated`，殘差中位數 4.6 mm），未做標定板校正。腕部：Innomaker U20CAM-1080p-S1（640×480／30 FPS），鏡頭由實拍推算（fx 400、k1 −0.15，`estimated`），安裝位姿沿用官方相機座模型；待用棋盤格校正。見 [lab-scene-cameras.md](lab-scene-cameras.md#限制與待補) |
| EE 可行姿態與範圍 | 已定案：基座座標、兩指間抓取中心、向下抓取方向。模型驗證後的偏移、工作區與可達範圍已記錄於 [isaac-ee-teleop.md](isaac-ee-teleop.md#座標系ee-與限制)（provisional，待實機對照） |
| 比賽場地 | 桌面高度與擺法 |
| 托盤尺寸 | 外形與擺位已由 D455 投影核對（與商品標示相差 1–3%）；盤緣高度、壁厚、盤底只有約略值，內底與圓角待量 |
| Controller | 型號與映射 |
| Control Flow | 預留擴充，不是 ACT 基線的必要條件；接入時再取得對應程式與權重 |
| Agent 模型服務 | Qwen3.5-9B。模擬端比較過 BF16（vLLM）與 Q4_K_M（llama.cpp），見 [chat-layer.md](chat-layer.md)。實驗室實機執行端（2080 Ti）的 docker 沒有 GPU 執行環境，改用原生安裝的 Ollama（qwen3.5，Q4_K_M），`tools/lab_day.sh chat-web` 沒指定服務時自動使用；比賽平台待實測 |
| Leader adapter 通訊方式 | 同程序直接讀取或本機程序間通訊，於實作議題決定 |
| 關節增益與重力下垂 | Isaac（Workshop 增益）靜止下垂 3–12 mm，MuJoCo（Menagerie 增益）< 0.5 mm，兩者都不是實機值。Isaac 可選用單次 Z 補償；首輪 ACT 示範直接沿用現有實機設定，見 [cross-engine-comparison.md](cross-engine-comparison.md) |
| 傾斜切換處的命令平滑度 | 共用控制器在開始／結束傾斜時關節命令會抖動（硬增益下 EE 最多約 9 mm）；等實機數據回來後一起處理，見 [cross-engine-comparison.md](cross-engine-comparison.md#觀察) |
| 本機模擬效能 | 接 leader 的電腦執行選定 Isaac Sim 版本的相容性與效能待實測；有問題先回報討論，不改回跨機方案。目前模擬端實測約 40 fps（CPU PhysX），模擬約為真實時間的 0.67 倍，見 [isaac-ee-teleop.md](isaac-ee-teleop.md#效能) |

## 參考來源

| 來源 | 用途 | 查閱快照（2026-11-16） |
|---|---|---|
| [NVIDIA Sim-to-Real SO-101 Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)／[教學](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/index.html) | SO-101 資產、場景、LeRobot 接合；Workshop 使用 Isaac Lab 管理環境，不代表需訓練 RL | `ce807d9` |
| [NVIDIA SimReady 資產流程](https://developer.nvidia.com/blog/5-steps-to-create-simready-assets-for-robotics-with-frontier-ai-models/) | 資產尺度、外觀、物理與動態測試 | — |
| [Seeed SO-100M wiki](https://wiki.seeedstudio.com/lerobot_so100m_new/)、[LeRobot ACT](https://huggingface.co/docs/lerobot/act) | 單臂採集與 ACT 操作 | — |
| [LeHome solution](https://github.com/IliaLarchenko/lehome_solution) | 既有實機工作區的上游；沿用實機與 DAgger 經驗，不沿用其雙臂 checkpoint | `ca73828` |
| [EBiM benchmark](https://github.com/EBiM-Benchmark/benchmark) | 場景與任務組織 | — |
| [EBiM task2 submission](https://github.com/sevleete/ebim-task2-offline-submission) | 推論服務與執行端分離；不沿用其 FR3 動作參數 | `c7d3cd7` |

接手時以各 repo 當下狀態為準，快照僅供追溯。
