# svwb-live-assist · 实时打牌助手（开源版）

**实时视觉读盘 + PIMC 辅助决策系统**：读取《影之诗：超凡世界》实机对局画面，识别阶段、回合归属、主战者血量/PP、手牌与费用、场面随从/护符/倒数，经 `LiveTracker` 维护跨帧盘面后，只读调用 `../svwb-v6/` 的 v8/v7 网络与 PIMC 搜索，在本地网页里给出中文出牌建议。

- 独立服务：`http://127.0.0.1:8041`（**不与 `svwb-v6` 的 `8001` 冲突**）
- 当前默认视觉引擎：**Vision v3**（零 YOLO：确定性画布净化 + 阶段路由 + 1D 轨道切槽 + 绿费用球硬锚定 + DINOv2 Dense-Patch 局部块匹配 + 物理槽位状态锁 + 分域防抖）
- 原则：只读 `../svwb-v6/` 的模块与权重，不写 `../svwb-v6/`；只读外部 `bundle.json` 与 `模拟前端素材/` 卡图；**不自动点击游戏客户端**，仅做读盘与建议。
- **开源边界**：本目录不内置模型权重、卡图、前端数据、本地采集样张、日志或历史归档；基础前端在卡图缺失时自动隐藏图片并保留文字信息。
- 相关文档：[项目总览](../README.md) · [工作区地图](../docs/WORKSPACE_MAP.md) · [术语表](../docs/GLOSSARY.md) · [v6 框架说明](../svwb-v6/README_WORKSPACE.md)

---

## 一、快速开始

### 1.1 准备外部文件

首次运行前，请按 [根目录 README](../README.md) 的「环境准备与外部文件挂载」准备：

- Python 依赖：在仓库根执行 `pip install -r requirements.txt`；
- `../svwb-v6/` 下的 `swb_core` 扩展、`bundle.json`、模型权重与牌组/卡牌数据（供 `advisor.py` 与前端读取）；
- 本目录下被 `.gitignore` 忽略的运行资产：`models_v2/digit_crnn.pt`、`models_v2/timm/vit_small_patch14_dinov2.lvd142m.safetensors`、`vision_v3/cache/dinov2_dense_v1.pt`、`cache/card_art_index.pt`（可选 `cache/card_sift_v2.npz`）；
- 若运行评测/冒烟测试：`samples/eval_frames/`（含 `manifest.json`）；
- 卡图：仓库根 `模拟前端素材/`（`SVWB_ASSETS_DIR` 可覆盖），官方卡牌中文数据 `svwb-v6/data/official_cards_chs.json`（`SVWB_OFFICIAL_CARDS_JSON` 可覆盖）。

### 1.2 手动启动

```bash
cd svwb-live-assist
# Linux/macOS 可用 PYTHONIOENCODING=utf-8；Windows PowerShell 用 $env:PYTHONIOENCODING='utf-8'
python -B server.py
# 浏览器打开 http://127.0.0.1:8041
```

> 首帧需模型暖机（加载 DINOv2 Dense-Patch 模板索引、RapidOCR、DigitCRNN/FastRecOCR），约 2.5–2.8 s；之后战斗帧约 225 ms/帧（17 帧实机评测中 11 张战斗帧中位 224.6 ms，区间 140.2–348.7 ms）。

### 1.3 基本使用流程

1. 网页中选择/导入卡组（支持游戏内「牌组预览」页截图扫描 `/api/deck/scan`；也可从 `../svwb-v6/decks_v6.json` 读取内置卡组或手动组牌）；
2. 选择采集方式：「浏览器窗口采集」或「MuMu 本地直连采集」；
3. 进入对局，助手逐帧更新盘面与手牌，点击「分析」或开启自动建议后给出主推荐与候补步骤；
4. 识别错误处可在页面上手动修正（手动编辑会锁定对应物理槽位的 `card_id`）。

---

## 二、采集方式

| 方式 | 原理 | 优点 | 使用注意 |
|---|---|---|---|
| **浏览器窗口采集** | 浏览器 `navigator.mediaDevices.getDisplayMedia()` 让用户选一个窗口/屏幕，前端按帧上传 `/api/vision/frame` | 零额外依赖，任意模拟器/窗口都可用 | 需浏览器授权屏幕捕获；包含窗口标题栏，由 `canvas.py` 自动净化去边；切窗/遮挡会影响画面 |
| **MuMu 本地直连采集** | 后端 `vision_v3/mumu_capture.py` 主通道调用 MuMu `external_renderer_ipc.dll`（`nemu_connect` / `nemu_get_display_width` / `nemu_get_display_height` / `nemu_capture_display`）拿无标题栏无损 RGB 帧；失败自动降级 ADB `adb exec-out screencap -p` | 无压缩、无标题栏、延迟低；适合固定 MuMu 实机对局 | 需要 MuMu 模拟器在运行且 IPC 版本匹配；相关端点：`GET /api/capture/mumu/status`、`POST /api/capture/mumu/frame`、`GET /api/capture/mumu/preview.jpg`；可用 `python -B -m vision_v3.probe_mumu_capture` 预检 |

**关键接口**：`GET /api/health`、`GET /api/bootstrap`、`POST /api/session/setup`、`POST /api/session/new`、`POST /api/vision/frame`、`POST /api/advice/analyze`、`GET|POST /api/roi`、`POST /api/roi/reset`、`POST /api/deck/scan`、`POST /api/deck/apply`、`DELETE /api/deck/captured/{deck_id}`、`GET /api/card_img/{card_id}`。

---

## 三、环境变量

| 变量 | 默认值 | 作用 |
|---|---|---|
| `SVWB_VISION_ENGINE` | `v3` | 视觉引擎：`v3`（默认，零 YOLO）/ `v2`（YOLO + DINOv2 + 数字网络回退）/ `v1`（旧固定 ROI 规则回退）。v3 若缺 `vision_v3/cache/dinov2_dense_v1.pt` 会尝试回退 v2 → v1 |
| `SVWB_LIVE_PORT` | `8041` | 服务监听端口与前端访问 URL |
| `SVWB_V3_DENSE_POOL` | `3` | v3 Dense-Patch 查询块邻域池化核大小（取奇数，默认 3 即 ±1 格；调大更抗裁剪偏移但更慢/更粗） |
| `SVWB_ROOT` | 仓库根（`svwb-live-assist/..`） | `advisor.py` 寻找 `svwb-v6/` 的根目录 |
| `SVWB_ASSETS_DIR` | `<repo>/模拟前端素材` | 卡图/元数据目录（`card_index.py`、`local_matcher.py` 使用） |
| `SVWB_OFFICIAL_CARDS_JSON` | `<repo>/svwb-v6/data/official_cards_chs.json` | 官方卡牌中文元数据路径 |
| `PYTHONIOENCODING` | 建议 `utf-8` | Windows 控制台 UTF-8 输出，避免中文日志乱码 |

> 决策侧权重在网页里选择：默认读取 `../svwb-v6/models/` 下的权重（如 `v8_lapin_s2.pt` / `v8_long_6h.pt` 等，若不存在则由 `advisor.py` 按可用模型降级）；搜索档位含 `standard`（秒出）/ `deep`（推荐）/ `ultra`。

---

## 四、模块架构与目录释义

### 4.1 请求链路

```
采集（浏览器 getDisplayMedia 或 MuMu IPC/ADB）
   │
   ▼
canvas.py 画布净化（去标题栏/黑边 → 16:9 safe_box）
   │
   ├─▶ phase_router.py 确定性阶段路由（mulligan / match_intro / battle / non_battle）
   ├─▶ hud_v3.py       HUD 精读（回合归属 / HP / PP / 手牌数 / 牌库 / 墓地 / EP/SEP）
   ├─▶ hand_parser.py  绿费用球硬锚定手牌（三路融合 + 重叠截断 + 收起态检测）
   └─▶ board_segmenter.py 1D 轨道场面切槽（攻/血/进化/守护/倒数）
             │
             ▼
       local_matcher.py DINOv2 Dense-Patch 局部块匹配（方案 A 在线；B SIFT 离线精排）
             │
             ▼
       pipeline_v3.py VisionPipelineV3 + FrameDebouncerV3 分域防抖
             │
             ▼
       tracker.py LiveTracker（物理槽位身份锁 / 手牌锁 / 牌库墓地 / 事件日志）
             │
             ▼
       advisor.py 只读桥接 ../svwb-v6（v8/v7 网络 + belief + PIMC + swb_core）→ 中文建议
```

### 4.2 目录与文件（开源白名单）

```
svwb-live-assist/
├── server.py                 ← FastAPI + Uvicorn（8041）：静态资源、视觉帧、MuMu 采集、牌组扫描、建议接口
├── advisor.py                ← 只读桥接 ../svwb-v6：LiveSpec 构造与 PIMC/网络推理、中文步骤生成
├── tracker.py                ← LiveTracker：状态合并、手牌/槽位锁定、对手公开牌、事件日志
├── roi_config.json           ← v1 ROI 配置（网页可调并持久化）
├── static/                   ← 基础单页前端（index.html / app.js / style.css；不含卡图与本地数据）
├── vision_v3/                ← 现役零 YOLO 视觉引擎（全部源码；缓存/叠加图/报告由运行期生成并被忽略）
│   ├── __init__.py  canvas.py  phase_router.py  hud_v3.py
│   ├── board_segmenter.py  local_matcher.py  hand_parser.py
│   ├── pipeline_v3.py  mumu_capture.py  probe_mumu_capture.py  eval_v3.py
├── vision_v2/                ← 仅保留被 v3 复用的轻量模块
│   ├── __init__.py  digit_net.py  pipeline_v2.py
├── vision/                   ← ROI / 牌组扫描 / 卡图索引 / OCR / HUD 公共模块
│   ├── __init__.py  roi_config.py  deck_scanner.py
│   ├── card_index.py  ocr_digits.py  hud_reader.py
└── tests/
    └── smoke_test.py         ← 冒烟与回归测试
```

**现役复用关系（勿移）**：

- `vision_v3` → `vision_v2/digit_net.py`（`DigitCRNN` / `FastRecOCR` / `parse_pp`）、`vision_v2/pipeline_v2.py`（`FrameDebouncerV2`）；需自备 `models_v2/digit_crnn.pt` 与 `models_v2/timm/vit_small_patch14_dinov2.lvd142m.safetensors`；
- `server.py` → `vision/roi_config.py`、`vision/deck_scanner.py` 等公共模块；`vision/card_index.py` 读取外部 `模拟前端素材/`、`svwb-v6/data/official_cards_chs.json` 与 `cache/` 缓存；
- `advisor.py` → `../svwb-v6/` 的网络定义、`belief_v6.py`、`burst_cards.py`、`swb_core` 扩展、`models/*.pt`、`decks_v6.json`；以及外部 `bundle.json` 与 `模拟前端素材/`（全部只读）。

**裁剪说明**：本开源导出保留 v3 主链路所需源码与 v2 数字/防抖复用模块，但未包含 `vision/pipeline.py`（v1 旧管线）、`vision_v2/detector.py`、`vision_v2/card_embedder.py` 及训练数据。将 `SVWB_VISION_ENGINE` 强制切到 v2/v1 或缺少 v3 模板缓存时，回退链路可能因缺失模块/权重不可用，请以 v3 + 外部缓存为准；如需旧版回退请自行补齐这些模块。

---

## 五、评测与回归命令

均在 `svwb-live-assist/` 下执行（`python` 替换为你的虚拟环境解释器）：

```bash
cd svwb-live-assist

# 1) Vision v3 实机评测：读取 samples/eval_frames/，输出叠加图/报告/结果 JSON 到运行目录（已被 gitignore）
python -B -m vision_v3.eval_v3

# 2) 全套冒烟/回归（需评测帧与相关权重/缓存；调试叠加图写入 logs/debug/）
python -B tests/smoke_test.py

# 3) 离线引擎核心单测（需在 svwb-v6/ 下，需 swb_core 与相应数据/权重）
cd ../svwb-v6
python -m unittest test_arena_pimc_fixes.py

# 4) 可选：MuMu 本地取帧探针（写 vision_v3/cache/mumu_probe.json）
cd ../svwb-live-assist
python -B -m vision_v3.probe_mumu_capture
```

> 评测/冒烟脚本依赖外部挂载的评测帧、权重和缓存；若缺少外部文件，部分用例会失败或按脚本逻辑跳过。评测产物属于运行期文件，不会被提交。

---

## 六、当前已知边界

- **定位辅助**：只做读盘与建议，不自动点击、不注入/不修改游戏客户端；手动修正优先于自动识别结果。
- **性能**：首帧暖机约 2.5–2.8 s；战斗帧约 225 ms/帧（17 帧评测中 11 张战斗帧中位 224.6 ms，min 140.2 / max 348.7 ms），HUD/阶段 RapidOCR 占约 34%；静止画面有 4 区域缩略图帧差缓存（<20 ms）。
- **精度边界**：17 帧小样本评测中阶段 17/17、回合归属 11/11、手牌与费用 70/70、攻血 13/13、护符倒数 5/6；极少数槽位 Top1 分差 <0.01（低置信会交给 tracker 锁定/防抖兜底）。
- **实机个例**：手牌数 HUD 与可见卡数偶有遮挡差异；特效辉光处血量读数可能异常并由 `tracker.py` 回落上帧/卡表保护；部分字段可能为 `None`。
- **素材缺失时的前端表现**：仓库不含游戏卡图与本地采集数据；前端卡图请求失败时自动隐藏图片，仅显示文字/状态；牌组扫描、评测帧与视觉缓存需使用者自行准备。
- **采集依赖**：MuMu IPC 依赖 `external_renderer_ipc.dll` 与模拟器版本兼容；不可用时自动降级 ADB；浏览器采集需用户每次授权选窗。
- **依赖裁剪**：`advisor.py` 依赖的 `../svwb-v6/` 权重、`swb_core` 及部分旧网络模块（如 `net_v7.py`/`net_v6.py`）不随本仓库提供，需按根 README 自行补齐；缺失时服务端会在启动或分析时给出降级/错误提示。

---

## 七、后续优化方向

1. **OCR 耗时**：HUD/阶段 RapidOCR 约占单帧 34%，可做区域小图批处理、固定文案缓存与按阶段跳过无关字段，目标把战斗帧中位压到约 180–200 ms。
2. **低分差槽位与遮挡**：针对 Top1 分差 <0.01 的槽位引入 SIFT/局部块二次精排或置信度校准；改进收起态手牌（`hand_compact`）遮挡/重叠场景的候选融合。
3. **评测覆盖**：扩充 `samples/eval_frames/` 的实机帧（不同模拟器分辨率/比例、宽屏/窄屏、辉光与特效遮挡），把人工抽检误差沉淀为固定回归项。
4. **采集兼容**：增强 MuMu IPC 版本探测与 ADB 降级诊断，在 `/api/capture/mumu/status` 中给出更明确的不可用原因；评估更多模拟器窗口的无损采集路径。
5. **依赖完整性**：如需启用 v1/v2 回退或离线复训，可将旧版 `vision/pipeline.py`、`vision_v2/detector.py`、`vision_v2/card_embedder.py` 与对应权重按同样规范整理后纳入独立模块。