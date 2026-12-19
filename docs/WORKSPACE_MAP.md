# 工作区地图（开源版 · 2026-12-19）

本文件释义本 GitHub 开源仓库中**实际保留**的目录与核心模块，以及外部数据、权重和第三方引擎的挂载位置。仓库按白名单导出，不包含训练权重、游戏素材、历史实验归档或私密本地文件。

相关文档：[项目总览](../README.md) · [术语表](GLOSSARY.md) · [v6 框架说明](../svwb-v6/README_WORKSPACE.md) · [实时助手说明](../svwb-live-assist/README.md) · [文档导航](README.md)

---

## 一、子系统划分

| 子系统 | 角色 | 服务端口 | 入口 |
|---|---|---|---|
| `svwb-v6/` | v8 双通道编码 RL 训练、PIMC 搜索评测、SV AiRENA 桥接、本地基础对战前端 | `127.0.0.1:8001` | [`svwb-v6/server.py`](../svwb-v6/server.py) |
| `svwb-live-assist/` | Vision v3 零 YOLO 实时读盘、跨帧状态追踪、只读调用 v6 网络/PIMC 的辅助决策前端 | `127.0.0.1:8041` | [`svwb-live-assist/server.py`](../svwb-live-assist/server.py) |
| `docs/` | 公共文档：导航、工作区地图、术语表 | — | [`docs/README.md`](README.md) |

**跨子系统依赖**：`svwb-live-assist/advisor.py` 只读加载 `svwb-v6/` 的模型定义、`belief_v6.py`、`burst_cards.py`、`swb_core` 扩展与 `svwb-v6/models/*.pt`；`svwb-live-assist/server.py` 读取 `svwb-v6/decks_v6.json` 作为牌组来源之一。实时助手不会写入 `svwb-v6/`。

---

## 二、仓库目录树（仅列仓库内文件）

```
.
├── LICENSE
├── .gitignore
├── requirements.txt
├── README.md
├── docs/
│   ├── README.md
│   ├── WORKSPACE_MAP.md
│   └── GLOSSARY.md
├── svwb-v6/
│   ├── README_WORKSPACE.md
│   ├── net_v8.py            card_features.py
│   ├── train_v8_rl.py       distill_v8.py       exit_v8.py
│   ├── belief_v6.py         burst_cards.py
│   ├── make_splits_v8.py    make_warmstart.py
│   ├── eval_v8_gate.py      eval_heldout.py     eval_heldout_slice.py
│   ├── bench_pimc_v8.py     bench_ab_search.py
│   ├── league_v8.py         league_pimc_finals.py
│   ├── eval_bo10_probes.py  eval_spec_pimc.py
│   ├── arena_bot.py         arena_pimc.py
│   ├── arena_report.py      arena_marathon_summary.py
│   ├── _arena_obs_check.py
│   ├── test_arena_pimc_fixes.py  test_gae_equiv.py
│   ├── test_v8_crossver.py       test_v8_slots.py
│   ├── server.py
│   └── static/
│       └── index.html
└── svwb-live-assist/
    ├── README.md
    ├── server.py            advisor.py            tracker.py
    ├── roi_config.json
    ├── static/
    │   ├── index.html       style.css             app.js
    ├── vision_v3/
    │   ├── __init__.py      canvas.py             phase_router.py
    │   ├── hud_v3.py        board_segmenter.py   local_matcher.py
    │   ├── hand_parser.py   pipeline_v3.py
    │   ├── mumu_capture.py  probe_mumu_capture.py eval_v3.py
    ├── vision_v2/
    │   ├── __init__.py      digit_net.py          pipeline_v2.py
    ├── vision/
    │   ├── __init__.py      roi_config.py         deck_scanner.py
    │   ├── card_index.py    ocr_digits.py         hud_reader.py
    └── tests/
        └── smoke_test.py
```

`.gitignore` 忽略运行时才会出现的目录与文件：`models/`、`models_v2/`、`data/`、`cache/`、`vision_v3/cache/`、`vision_v3/overlays/`、`samples/`、`logs/`、`archive/`、所有权重/图片/视频/压缩包/编译产物与本地凭据。

---

## 三、`svwb-v6/` 核心模块释义

### 3.1 模型与训练

| 模块 | 作用 | 主要依赖 / 被谁使用 |
|---|---|---|
| `net_v8.py` | v8 非对称 Actor-Critic：5.25M 参数、双通道卡牌编码、职业 FiLM、`forward_actor(obs_u8)` 接口 | 依赖 PyTorch；被训练、评测、`advisor.py` 与 `server.py` 使用 |
| `card_features.py` | 从 `bundle.json` 规则 AST 实时提取 40 维静态卡牌特征（`F_STATIC=40`, `CARD_CAP=4096`），不绑定旧行号 | 被 `net_v8.py`、`train_v8_rl.py`、`advisor.py` 等使用 |
| `train_v8_rl.py` | v8 RL 主训练：PPO + R-NaD 锚点 + PFSP + 卡组课程 + AST-Only 周期 + 残差 dropout + 留出监控 | 依赖 `net_v8.py`、`belief_v6.py`、`swb_core` |
| `distill_v8.py` | v7→v8 架构迁移与监督/蒸馏入口 | 依赖 `net_v8.py` 及外部权重 |
| `exit_v8.py` | ExIt 搜索产谱 → 价值头蒸馏 | 依赖 `swb_core`、`arena_pimc.py` 等 |
| `belief_v6.py` | 形态贝叶斯读牌（ArchPosterior），按对手公开牌更新卡组/形态后验 | 被 PIMC、训练与实时助手使用 |
| `burst_cards.py` | 连击/爆发牌辅助特征与工具 | 被训练与 `advisor.py` 使用 |
| `make_splits_v8.py` | 生成 v8 卡池/卡组训练验证测试划分 JSON | 离线工具 |
| `make_warmstart.py` | 生成/转换暖启动权重 | 离线工具，依赖外部权重 |

### 3.2 评测、搜索与联赛

| 模块 | 作用 |
|---|---|
| `eval_v8_gate.py` | v8 门控：对称镜像、OOD/换牌切片、留出校验 |
| `eval_heldout.py` / `eval_heldout_slice.py` | 留出集全量/切片评估 |
| `bench_pimc_v8.py` | PIMC 主基准（同权重/跨权重、arch/oracle 读牌、Stage 0 EXP 配置） |
| `bench_ab_search.py` | 搜索超参 A/B，Stage 0 EXP 的来源 |
| `league_v8.py` / `league_pimc_finals.py` | 全卡组天梯与 PIMC 决赛 |
| `eval_bo10_probes.py` / `eval_spec_pimc.py` | BO10 探针与指定局面搜索评测 |

### 3.3 天梯桥接与测试

| 模块 | 作用 |
|---|---|
| `arena_bot.py` | SV AiRENA 客户端：`GameStateResponse → obs_v3`、纯神经决策、`--pimc` 二期桥接、软停止与统计；本地凭据由使用者自行准备，不入库 |
| `arena_pimc.py` | `LiveSpec → swb_core.live_position → Teacher` 的 PIMC 桥接与动作反查；任一步失败静默回落纯神经 |
| `arena_report.py` / `arena_marathon_summary.py` | 由对局原始产物生成终报与长挂验收汇总 |
| `_arena_obs_check.py` | 竞技场状态 ↔ `obs_v3` 字节对齐回归 |
| `test_arena_pimc_fixes.py` | PIMC 桥接与协议修复单测（12 项） |
| `test_gae_equiv.py` | GAE 计算等价性单测 |
| `test_v8_crossver.py` | v7→v8 跨版本迁移/兼容单测 |
| `test_v8_slots.py` | 残差卡槽表与 `card_id` 迁移单测 |

### 3.4 基础前端

| 模块 | 作用 |
|---|---|
| `server.py` | FastAPI + Uvicorn 本地对战服务（默认 `8001`）；按仓库相对路径读取 `bundle.json`、卡图、`decks_v6.json` 与 `models/*.pt`；支持 `SVWB_V7_MODEL`、`SVWB_V8_LONG_MODEL` 等环境变量覆盖权重路径 |
| `static/index.html` | 单页对战/查看/策略候选前端；卡图通过 `/api/card_image/<id>` 获取，仓库不内置图片 |

> **裁剪说明**：`server.py` 与部分兼容代码可能引用未随白名单导出的旧模块（如 `net_v6.py`、`net_v7.py`、`eval_v7_gate.py`、`train_v7_ppo.py`、`eval_v6.py`）。需运行旧世代/混合入口时，请从上游完整工程补齐源码或仅使用 v8 独立脚本。

---

## 四、`svwb-live-assist/` 核心模块释义

### 4.1 服务与决策

| 模块 | 作用 |
|---|---|
| `server.py` | FastAPI + Uvicorn（默认 `127.0.0.1:8041`）：静态前端、视觉帧上传、MuMu 采集端点、牌组扫描、状态覆盖、建议分析、卡图代理；通过 `SVWB_VISION_ENGINE=v3|v2|v1` 选择视觉引擎 |
| `advisor.py` | 将 `LiveTracker` 盘面构造成引擎可搜局面（LiveSpec），只读调用 `svwb-v6` 的 `net_v8/net_v7`、`belief_v6`、`swb_core` 与 `models/*.pt`，返回中文出牌建议；`SVWB_ROOT` 可覆盖仓库根 |
| `tracker.py` | `LiveTracker`：跨帧状态合并、手牌锁、物理槽位身份锁、对手公开牌/牌库/墓地/事件日志；手动修正优先 |
| `roi_config.json` | Vision v1 的 ROI 配置，可经页面 `/api/roi` 调整并保存 |

### 4.2 Vision v3 视觉引擎

| 模块 | 作用 |
|---|---|
| `vision_v3/canvas.py` | 画布净化：去模拟器标题栏/黑边/纯色留白，求出居中等比 16:9 `safe_box` |
| `vision_v3/phase_router.py` | 确定性阶段路由：`mulligan / match_intro / battle / non_battle` |
| `vision_v3/hud_v3.py` | HUD 精读：回合归属、双方 HP/PP、手牌数、牌库/墓地、EP/SEP |
| `vision_v3/hand_parser.py` | 手牌解析：绿费用球硬锚定、三路融合、重叠截断、`hand_compact` 收起态检测 |
| `vision_v3/board_segmenter.py` | 1D 轨道切槽：红血盾/蓝剑攻/护符倒数等连通域定位槽位并补全攻血/守护/进化/可攻击字段 |
| `vision_v3/local_matcher.py` | DINOv2 Dense-Patch 局部块匹配（方案 A）；SIFT 离线精排（方案 B）；`SVWB_ASSETS_DIR` 可覆盖卡图目录 |
| `vision_v3/pipeline_v3.py` | `VisionPipelineV3`：串联视觉模块、输出统一盘面；`FrameDebouncerV3` 分域防抖 |
| `vision_v3/mumu_capture.py` | MuMu IPC 渲染帧主通道（`external_renderer_ipc.dll`）+ ADB 降级采集 |
| `vision_v3/probe_mumu_capture.py` | MuMu 本地取帧探针，结果写入 `vision_v3/cache/mumu_probe.json`（该目录被忽略） |
| `vision_v3/eval_v3.py` | 17 帧实机评测脚本；读取 `samples/eval_frames/`（需自备），输出叠加图/报告/JSON 到被忽略的运行目录 |

### 4.3 轻量复用层（勿移）

| 模块 | 作用 / 复用关系 |
|---|---|
| `vision/roi_config.py` | ROI 配置读写，被 `server.py` 与 v1 路径复用 |
| `vision/deck_scanner.py` | 牌组预览页截图扫描（`/api/deck/scan`） |
| `vision/card_index.py` | 卡图索引；默认读取 `模拟前端素材/` 与 `svwb-v6/data/official_cards_chs.json`，可用 `SVWB_ASSETS_DIR`、`SVWB_OFFICIAL_CARDS_JSON` 覆盖；缓存目录 `cache/` 被忽略 |
| `vision/ocr_digits.py` | OCR 数字/文本公共辅助 |
| `vision/hud_reader.py` | 旧版 HUD 读取工具，供兼容/复用 |
| `vision/__init__.py` | 包初始化 |
| `vision_v2/digit_net.py` | `DigitCRNN`、`FastRecOCR`、`parse_pp`，供 `vision_v3/hud_v3.py` 复用；需自备 `models_v2/digit_crnn.pt` |
| `vision_v2/pipeline_v2.py` | `FrameDebouncerV2`（供 v3 适配/回退）及 v2 管线；依赖未随白名单导出的 `vision_v2/detector.py`、`card_embedder.py`（若启用 v2 回退需自行补齐） |
| `vision_v2/__init__.py` | 包初始化 |

### 4.4 基础前端与测试

| 模块 | 作用 |
|---|---|
| `static/index.html` / `style.css` / `app.js` | 实时助手单页前端：采集选择、盘面可视化、手动修正、建议展示；不内置游戏卡图与本地采集数据，卡图走 `/api/card_img/<id>`，缺图时自动隐藏 |
| `tests/smoke_test.py` | 冒烟/回归测试；按相对仓库根检查 `svwb-v6/` 与 `模拟前端素材/`，需自备评测帧与权重缓存 |

---

## 五、外部依赖与挂载位置

以下文件**不在仓库中**，但运行时需要；请按表放置（均建议保持在 `.gitignore` 覆盖范围内）：

| 外部文件/目录（相对仓库根） | 使用方 | 如何提供 / 覆盖方式 |
|---|---|---|
| `svwb-v6/swb_core.pyd`（或平台对应扩展） | `svwb-v6/*`、`svwb-live-assist/advisor.py` | 从上游 `swb-core` Rust 项目编译安装到 `svwb-v6/` 或 Python 可导入路径 |
| `社区项目/swb-core-main/data/bundle.json` | `svwb-v6/server.py`、视觉/牌组元数据 | 放置 `bundle.json`；`SVWB_ROOT` 可指定包含该结构的根目录 |
| `svwb-v6/data/official_cards_chs.json` | 卡名/费用/文本元数据、`vision/card_index.py` | 放置该 JSON；`SVWB_OFFICIAL_CARDS_JSON` 可覆盖 |
| `模拟前端素材/`（`cards/`、`tokens/`、`alt_cards_metadata.json`） | v6 前端卡图接口、`vision/card_index.py`、`local_matcher.py` | 放置卡图目录；`SVWB_ASSETS_DIR` 可覆盖 |
| `svwb-v6/decks_v6.json`、`svwb-v6/data/custom_decks.json`、`arena_spec_pool.json` | `svwb-v6/server.py`、`svwb-live-assist/server.py` | 自行准备牌组/自定义牌组数据；若文件存在则读取 |
| `sim_cards.json`、`crest_effects.json`、`卡组效果翻译.md` | v6 前端/部分脚本的可选数据 | 可选，按需放置 |
| `svwb-v6/models/*.pt` | 训练/评测/前端、实时助手 `advisor.py` | 放置你自己的模型权重；支持 `SVWB_V7_MODEL`、`SVWB_V8_LONG_MODEL`、`SVWB_V8_LAPIN_S2_MODEL`、`SVWB_V8_LAPIN_S1_MODEL` 覆盖 |
| `svwb-v6/data/{v8_distill_main.npz, v8_heldout_labelled.npz, splits_v8.json}` 等 | 训练/蒸馏/留出评测脚本 | 按脚本参数自行生成或提供；`splits_v8.json` 可由 `make_splits_v8.py` 生成 |
| `svwb-live-assist/models_v2/digit_crnn.pt` | `vision_v2/digit_net.py` | 自备权重 |
| `svwb-live-assist/models_v2/timm/vit_small_patch14_dinov2.lvd142m.safetensors` | `vision_v3/local_matcher.py` | 自备 DINOv2-Small 权重 |
| `svwb-live-assist/vision_v3/cache/dinov2_dense_v1.pt` | Vision v3 默认匹配模板 | 自备/离线生成 Dense-Patch 模板缓存 |
| `svwb-live-assist/cache/card_art_index.pt`、`card_sift_v2.npz` | `vision/card_index.py` / 离线精排 | 自备/离线生成卡图特征缓存 |
| `svwb-live-assist/samples/eval_frames/` | `vision_v3.eval_v3`、`tests/smoke_test.py` | 自备实机评测帧与 `manifest.json` |

> 仓库不提供任何密钥或账号配置。需要访问第三方平台时，请由使用者通过环境变量或本地未入库文件自行配置，并确保不会提交到 Git。

---

## 六、三类文件速查（开源仓库口径）

| 类别 | 路径示例 | 是否随仓库提供 | 说明 |
|---|---|---|---|
| 核心源码与基础前端 | `svwb-v6/*.py`、`static/`、`svwb-live-assist/*.py`、`vision_v3/`、`vision/`、`vision_v2/` | 是 | 可阅读与二次开发；注意部分旧模块按白名单裁剪 |
| 活跃数据/权重（外部挂载） | `models*/`、`data/`、`cache/`、`vision_v3/cache/`、`模拟前端素材/`、`samples/`、`swb_core.pyd`、`bundle.json` | 否（已忽略） | 需使用者自行准备并通过相对路径或环境变量挂载；缺失将导致对应功能不可用 |
| 运行期产物 | `logs/`、`vision_v3/overlays/`、`*.npz/.pt` 输出、采集缓存 | 否（已忽略） | 可随时重新生成；测试/评测前请保留固定输入素材 |
| 历史/私有归档 | 旧模型、旧日志、离线训练集、私人归档 | 否 | 本开源仓库不包含；仅保留当前白名单源码 |

---

## 七、模块依赖关系总览

```
svwb-v6/
  card_features.py ──▶ net_v8.py ──▶ train_v8_rl.py / distill_v8.py / eval_v8_gate.py
        │                 │
        │                 ├──▶ arena_pimc.py ──▶ arena_bot.py
        │                 └──▶ server.py（8001）
        ├── belief_v6.py ──▶ train_v8_rl.py / bench_pimc_v8.py / arena_pimc.py
        └── burst_cards.py ─┘

svwb-live-assist/
  canvas.py ──▶ phase_router.py / hud_v3.py / hand_parser.py / board_segmenter.py
                     │
                     ▼
               local_matcher.py（DINOv2 Dense-Patch + 可选 SIFT）
                     │
                     ▼
               pipeline_v3.py（FrameDebouncerV3）
                     │
                     ▼
               tracker.py（LiveTracker）
                     │
                     ▼
               advisor.py ──只读──▶ ../svwb-v6/{net_v8,net_v7,belief_v6,burst_cards,swb_core,models}
                     │
               server.py（8041） ──▶ vision/{roi_config,deck_scanner,card_index,ocr_digits}
                     │
               static/{index.html,style.css,app.js}

共享外部资产：
  社区项目/swb-core-main/data/bundle.json
  模拟前端素材/ + svwb-v6/data/official_cards_chs.json
  svwb-v6/swb_core.pyd + svwb-v6/models/*.pt
  models_v2/{digit_crnn.pt, timm/vit_small_patch14_dinov2.lvd142m.safetensors}
  vision_v3/cache/dinov2_dense_v1.pt + cache/card_art_index.pt
```