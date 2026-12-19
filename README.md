# SVWB Data · v8 RL/PIMC 框架与 Vision v3 实时助手

面向《影之诗：超凡世界》（Shadowverse: Worlds Beyond，SVWB）的**非官方社区研究代码**。本仓库由两个可独立运行、但可相互协作的子系统组成：

| 子系统 | 定位 | 默认入口 | 文档 |
|---|---|---|---|
| [`svwb-v6/`](svwb-v6/README_WORKSPACE.md) | v8 双通道卡牌编码 RL 训练框架 + PIMC 搜索 + SV AiRENA 天梯桥接 + 本地基础对战前端 | `python server.py` → `http://127.0.0.1:8001` | [svwb-v6/README_WORKSPACE.md](svwb-v6/README_WORKSPACE.md) |
| [`svwb-live-assist/`](svwb-live-assist/README.md) | Vision v3 零 YOLO 实时画面解析框架 + 物理槽位状态机 + PIMC 辅助决策基础前端 | `python -B server.py` → `http://127.0.0.1:8041` | [svwb-live-assist/README.md](svwb-live-assist/README.md) |

> **重要声明**
> - 本项目采用 [MIT License](LICENSE)（Copyright (c) 2026 qpbl173）。
> - 本项目为**非官方社区研究项目**，与 Cygames, Inc. 无任何关联。游戏《影之诗：超凡世界》的规则、卡名、数值、文本、卡图等知识产权均归 Cygames, Inc. 所有。
> - **仓库仅包含框架源码与基础前端，不包含任何预训练模型权重、游戏卡图/前端数据、第三方 Rust 引擎二进制或任何密钥。** 这些文件需由使用者自行准备并按本文档放置（相关路径已写入 `.gitignore`）。

---

## 一、两个子系统各自做什么

### 1. `svwb-v6/`：v8 RL/PIMC 框架与基础对战前端

- **v8 双通道卡牌编码**（`net_v8.py`、`card_features.py`）：
  - 静态通道：从 `bundle.json` 规则 AST/印刷属性实时推导 40 维静态特征，换卡池无需改代码；
  - 残差通道：按稳定 `card_id` 迁移的 4096 槽嵌入表，新卡残差置零后仍具备静态语义先验；
  - 保持 `obs_v3` 的 1024B 长度与既有布局不变。
- **训练栈**：`train_v8_rl.py`（PPO + 自锚 R-NaD + 卡组课程 + PFSP + AST-Only 排练）、`distill_v8.py`、`exit_v8.py`、`make_splits_v8.py`、`make_warmstart.py`、`belief_v6.py`、`burst_cards.py`。
- **搜索与评测**：`bench_pimc_v8.py`、`bench_ab_search.py`、`eval_v8_gate.py`、`eval_heldout*.py`、`league_v8.py`、`league_pimc_finals.py`、`eval_bo10_probes.py`、`eval_spec_pimc.py`；默认搜索配置为 **Stage 0 EXP**（`worlds=4, beam=16, node_cap=600, reply_firsts=5, reply_cap=5, step_prior_k=6, alpha=0.95` 等）。
- **天梯桥接**：`arena_bot.py`（一期纯神经 / 二期 `--pimc`）、`arena_pimc.py`（`LiveSpec → swb_core.live_position → Teacher`，失败静默回落纯神经）、`arena_report.py`、`arena_marathon_summary.py`、`_arena_obs_check.py`。
- **基础对战前端**：`server.py` + `static/index.html`，提供本地对局、状态查看、策略候选与复盘接口；**不内置卡图与卡组数据**，卡图接口 `/api/card_image/<id>` 依赖本地挂载的 `模拟前端素材/`。

### 2. `svwb-live-assist/`：Vision v3 实时视觉读盘 + PIMC 辅助决策

- **零 YOLO 的 Vision v3**：
  - `canvas.py` 画布净化（去模拟器标题栏/黑边，统一 16:9 `safe_box`）；
  - `phase_router.py` 确定性阶段路由（`mulligan / match_intro / battle / non_battle`）；
  - `hand_parser.py` 绿费用球硬锚定手牌 + 三路融合 + 收起态检测；
  - `board_segmenter.py` 无人检测器、1D 轨道切槽定位随从/护符并按攻血徽章补全字段；
  - `local_matcher.py` DINOv2 Dense-Patch 局部块匹配（方案 A 在线；方案 B SIFT 离线精排接口）；
  - `pipeline_v3.py` 串联各视觉模块，`FrameDebouncerV3` 做分域防抖；
  - `tracker.py` 物理槽位身份锁、手牌锁、墓地/牌库/对手公开牌与事件日志；
  - `advisor.py` 只读复用 `svwb-v6/` 的网络、`swb_core` 与 PIMC，生成中文出牌建议。
- **本地服务**：`server.py` 监听 `http://127.0.0.1:8041`（**不与 `svwb-v6` 的 `8001` 冲突**），支持浏览器窗口采集与 MuMu 本地直连采集（IPC 主通道 + ADB 降级）。
- **基础前端**：`static/index.html`、`style.css`、`app.js`；不内置游戏卡图和本地采集数据，卡图不可用时前端自动隐藏图片并保留文字信息。
- **轻量复用层**：`vision/` 提供 ROI 配置、牌组扫描、卡图索引与 OCR 公共模块；`vision_v2/` 仅保留 `digit_net.py`（`DigitCRNN`/`FastRecOCR`/`parse_pp`）与 `pipeline_v2.py`（`FrameDebouncerV2`）供 v3 复用。

```
             ┌──────────────────────────────┐
             │   svwb-live-assist/ (8041)   │
             │  画面 → Vision v3 → Tracker  │
             │              │               │
             │           Advisor ───────────┼──┐ 只读调用
             └──────────────┼───────────────┘  │
                            │                   ▼
             ┌──────────────┴───────────────────────────┐
             │            svwb-v6/ (8001)                │
             │  net_v8 / belief / PIMC / swb_core / 前端 │
             └──────────────────────────────────────────┘
                       │                    │
                       ▼                    ▼
            外部准备：模型权重 + 卡图/数据 + Rust 引擎二进制
```

---

## 二、仓库目录树（开源白名单）

```
.
├── LICENSE                      # MIT License
├── .gitignore                   # 权重/素材/数据/密钥等忽略规则
├── requirements.txt             # 核心 Python 依赖
├── README.md                    # 本文件
├── docs/
│   ├── README.md                # 文档导航
│   ├── WORKSPACE_MAP.md         # 开源仓库目录与模块释义、外部挂载说明
│   └── GLOSSARY.md              # RL/PIMC/双通道编码 + Vision v3 术语表
├── svwb-v6/
│   ├── README_WORKSPACE.md      # v8 框架与模块说明（开源口径）
│   ├── net_v8.py                # v8 双通道编码 Actor-Critic
│   ├── card_features.py         # 40 维静态卡牌特征（AST 推导）
│   ├── train_v8_rl.py           # v8 RL 训练入口
│   ├── distill_v8.py            # v7→v8 迁移 / 蒸馏
│   ├── exit_v8.py               # ExIt 搜索产谱蒸馏
│   ├── belief_v6.py             # 形态贝叶斯读牌
│   ├── burst_cards.py           # 连击/爆发牌辅助特征
│   ├── make_splits_v8.py        # 训练/验证/测试划分生成
│   ├── make_warmstart.py        # 暖启动权重生成
│   ├── eval_v8_gate.py          # 对称镜像 / OOD 门控评测
│   ├── eval_heldout.py          # 留出集评测
│   ├── eval_heldout_slice.py    # 留出集切片评测
│   ├── bench_pimc_v8.py         # PIMC 主基准
│   ├── bench_ab_search.py       # 搜索超参 A/B
│   ├── league_v8.py             # 全卡组天梯
│   ├── league_pimc_finals.py    # PIMC 决赛
│   ├── eval_bo10_probes.py      # BO10 残局探针
│   ├── eval_spec_pimc.py        # 指定局面 PIMC 评测
│   ├── arena_bot.py             # SV AiRENA 客户端（纯神经/PIMC）
│   ├── arena_pimc.py            # LiveSpec → Rust 引擎 PIMC 桥接
│   ├── arena_report.py          # 天梯终报汇总
│   ├── arena_marathon_summary.py# 长挂验收汇总
│   ├── _arena_obs_check.py      # 字节 ↔ obs_v3 对齐回归
│   ├── test_arena_pimc_fixes.py # PIMC 桥接单测
│   ├── test_gae_equiv.py        # GAE 等价性单测
│   ├── test_v8_crossver.py      # 跨版本迁移单测
│   ├── test_v8_slots.py         # 卡槽/残差表单测
│   ├── server.py                # 基础对战前端服务（8001）
│   └── static/index.html        # 单页前端（不含卡图/数据）
└── svwb-live-assist/
    ├── README.md                # 实时助手说明（开源口径）
    ├── server.py                # FastAPI 服务（8041）
    ├── advisor.py               # 只读桥接 svwb-v6 的 PIMC/网络建议
    ├── tracker.py               # LiveTracker 状态机与槽位锁
    ├── roi_config.json          # v1 ROI 配置
    ├── static/                  # index.html / style.css / app.js
    ├── vision_v3/
    │   ├── __init__.py  canvas.py  phase_router.py  hud_v3.py
    │   ├── board_segmenter.py  local_matcher.py  hand_parser.py
    │   ├── pipeline_v3.py  mumu_capture.py  probe_mumu_capture.py
    │   └── eval_v3.py
    ├── vision_v2/               # 仅保留被 v3 复用的模块
    │   ├── __init__.py  digit_net.py  pipeline_v2.py
    ├── vision/                  # ROI / 牌组扫描 / 卡图索引 / OCR / HUD
    │   ├── __init__.py  roi_config.py  deck_scanner.py
    │   ├── card_index.py  ocr_digits.py  hud_reader.py
    └── tests/
        └── smoke_test.py        # 冒烟与回归测试
```

---

## 三、环境准备与外部文件挂载

### 3.1 Python 环境

建议 Python 3.10+，并优先安装与本机 CUDA 匹配的 PyTorch：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 先按 https://pytorch.org 指引安装适配 CUDA 的 torch，再安装其余依赖
pip install -r requirements.txt
```

### 3.2 必须由使用者提供的外部文件

仓库**不包含**以下内容（均已被 `.gitignore` 忽略），请从合法来源自行准备并按路径放置：

| 类别 | 建议放置位置（相对仓库根） | 用途 / 备注 |
|---|---|---|
| Rust 引擎二进制 | `svwb-v6/swb_core.pyd`（Windows）或对应平台扩展 | 由上游 `swb-core` 项目编译；Python 通过 `import swb_core` 调用 |
| 卡牌真相源 `bundle.json` | `社区项目/swb-core-main/data/bundle.json` | `server.py` 与视觉/决策桥接读取；可用环境变量覆盖根目录 |
| 官方卡牌中文数据 | `svwb-v6/data/official_cards_chs.json` | 卡名、费用、文本等；`SVWB_OFFICIAL_CARDS_JSON` 可覆盖 |
| 基础卡图 | `模拟前端素材/cards/`、`模拟前端素材/tokens/` 及 `alt_cards_metadata.json` | 前端 `/api/card_image/` 与 `vision/card_index.py` 使用；`SVWB_ASSETS_DIR` 可覆盖 |
| 旧引擎数据（可选） | `sim_cards.json`、`crest_effects.json`、`卡组效果翻译.md`、`svwb-v6/decks_v6.json` | 部分前端与评测/牌组先验脚本读取 |
| v8 模型权重 | `svwb-v6/models/*.pt` | 训练/评测/前端/助手只读加载；环境变量如 `SVWB_V8_LONG_MODEL` 可覆盖 |
| DINOv2 底座权重 | `svwb-live-assist/models_v2/timm/vit_small_patch14_dinov2.lvd142m.safetensors` | Vision v3 局部匹配器使用 |
| 数字识别权重 | `svwb-live-assist/models_v2/digit_crnn.pt` | `vision_v2.digit_net` 数字识别使用 |
| Dense-Patch 模板缓存 | `svwb-live-assist/vision_v3/cache/dinov2_dense_v1.pt` | Vision v3 默认匹配模板；缺失时服务会尝试降级 |
| 卡图特征缓存 | `svwb-live-assist/cache/card_art_index.pt`、`card_sift_v2.npz` | v3 模板/离线 SIFT 精排与 `card_index` 使用 |
| 评测帧 | `svwb-live-assist/samples/eval_frames/` | `vision_v3.eval_v3` 与 `tests/smoke_test.py` 的固定输入 |

> **环境变量**：`SVWB_ROOT`（默认仓库根）、`SVWB_ASSETS_DIR`（默认 `<repo>/模拟前端素材`）、`SVWB_OFFICIAL_CARDS_JSON`（默认 `<repo>/svwb-v6/data/official_cards_chs.json`）；实时助手支持 `SVWB_VISION_ENGINE=v3|v2|v1`、`SVWB_LIVE_PORT`（默认 `8041`）、`SVWB_V3_DENSE_POOL`（默认 `3`）。

### 3.3 快速启动

```bash
# 1) svwb-v6 对战前端（需先放置 swb_core、权重、bundle.json、卡图与数据）
cd svwb-v6
python server.py                 # http://127.0.0.1:8001

# 2) svwb-live-assist 实时助手（需先放置 v3 模板缓存、DINOv2/DigitCRNN 权重与卡图）
cd svwb-live-assist
python -B server.py              # http://127.0.0.1:8041
```

Windows 下可在 `svwb-live-assist/` 中运行 `python -B vision_v3.probe_mumu_capture` 预检 MuMu 本地采集；浏览器打开 `http://127.0.0.1:8041` 后选择采集方式。

---

## 四、导出边界与已知裁剪

本仓库按**严格白名单**从完整研究工程导出，除权重/素材/第三方二进制外，还裁掉了部分历史模块与实验文件：

- `svwb-v6/` 未包含 `net_v6.py`、`net_v7.py`、`eval_v6.py`、`eval_v7_gate.py`、`train_v7_ppo.py` 等旧世代脚本；`server.py`、`advisor.py` 或部分 v7/v8 兼容入口在导入这些模块时会需要你从上游补齐相应源码。
- `svwb-live-assist/` 未包含 `vision/pipeline.py`（v1 回退入口）、`vision_v2/detector.py`、`vision_v2/card_embedder.py` 等旧版/可选模块；v3 主链路不依赖 YOLO。
- 未包含任何训练快照、日志、历史结果、实验归档或私有数据。
- 视觉与决策脚本对路径的引用均已改为仓库相对路径或环境变量；若你的目录结构不同，请设置上文环境变量。

---

## 五、常用自检与测试

```bash
# svwb-live-assist 冒烟/回归（需准备评测帧与权重缓存；部分用例会按缺失依赖跳过）
cd svwb-live-assist
python -B tests/smoke_test.py

# Vision v3 17 帧实机评测（需 samples/eval_frames 与 v3 模板缓存）
python -B -m vision_v3.eval_v3

# svwb-v6 离线引擎/PIMC 桥接单测（需 swb_core 与相应权重/数据）
cd ../svwb-v6
python -m unittest test_arena_pimc_fixes.py
```

更多模块说明与参数见：
- [docs/README.md](docs/README.md) — 文档导航
- [docs/WORKSPACE_MAP.md](docs/WORKSPACE_MAP.md) — 目录、模块与外部依赖地图
- [docs/GLOSSARY.md](docs/GLOSSARY.md) — RL/PIMC/双通道编码与 Vision v3 术语
- [svwb-v6/README_WORKSPACE.md](svwb-v6/README_WORKSPACE.md) — v8 框架说明
- [svwb-live-assist/README.md](svwb-live-assist/README.md) — 实时助手说明

---

## 六、许可证与非官方声明

本项目代码以 [MIT License](LICENSE) 开源，供学习与研究使用。游戏《影之诗：超凡世界》（Shadowverse: Worlds Beyond）及其全部规则、卡名、数值、文本、图像、音频等知识产权归 Cygames, Inc. 所有；本项目与 Cygames, Inc. 无关联、未获其认可或赞助。请勿将本项目用于任何侵犯第三方权利或违反游戏服务条款的用途。