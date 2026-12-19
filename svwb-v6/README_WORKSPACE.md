# SVWB v6/v8 框架说明（开源版）

`svwb-v6/` 是本仓库的强化学习与搜索子系统：包含 **v8 双通道卡牌编码**、PPO/R-NaD 训练栈、PIMC 搜索与评测、SV AiRENA 天梯桥接，以及本地基础对战前端。

- 本目录**不包含**预训练权重、卡牌/牌组数据、Rust 引擎二进制或任何密钥；需按 [根目录 README](../README.md) 的环境准备说明自行挂载。
- 相关文档：[项目总览](../README.md) · [工作区地图](../docs/WORKSPACE_MAP.md) · [术语表](../docs/GLOSSARY.md) · [实时助手说明](../svwb-live-assist/README.md)

---

## 一、目录结构（开源白名单）

```
svwb-v6/
├── README_WORKSPACE.md            ← 本文件
├── 模型与训练栈
│   ├── net_v8.py                  ← v8 Actor-Critic（5.25M 参数；d_model=224 / 7 头 / 4 层）
│   ├── card_features.py           ← 40 维静态卡牌特征（规则 AST 推导，F_STATIC=40/CARD_CAP=4096）
│   ├── train_v8_rl.py             ← PPO + 自锚 R-NaD + PFSP + 课程 + AST-Only + res_drop
│   ├── distill_v8.py              ← v7→v8 架构迁移 / 蒸馏入口
│   ├── exit_v8.py                 ← ExIt 搜索产谱 → 价值头蒸馏
│   ├── belief_v6.py               ← 形态贝叶斯读牌 ArchPosterior
│   ├── burst_cards.py             ← 连击/爆发牌辅助特征
│   ├── make_splits_v8.py          ← 训练/验证/测试划分 JSON 生成
│   └── make_warmstart.py          ← 暖启动权重生成/转换
├── 评测与搜索
│   ├── eval_v8_gate.py            ← 对称镜像 / OOD / 换牌门控
│   ├── eval_heldout.py            ← 留出集评估
│   ├── eval_heldout_slice.py      ← 留出集切片评估
│   ├── bench_pimc_v8.py           ← PIMC 主基准
│   ├── bench_ab_search.py         ← 搜索超参 A/B（Stage 0 EXP 来源）
│   ├── league_v8.py               ← 卡组天梯
│   ├── league_pimc_finals.py      ← PIMC 决赛
│   ├── eval_bo10_probes.py        ← BO10 残局探针
│   └── eval_spec_pimc.py          ← 指定局面 PIMC 评测
├── 天梯桥接与测试
│   ├── arena_bot.py               ← SV AiRENA 客户端（纯神经 / --pimc）
│   ├── arena_pimc.py              ← LiveSpec → live_position → Teacher 桥接
│   ├── arena_report.py            ← 天梯终报汇总
│   ├── arena_marathon_summary.py  ← 长挂验收汇总
│   ├── _arena_obs_check.py        ← 字节 ↔ obs_v3 对齐回归
│   ├── test_arena_pimc_fixes.py   ← PIMC 桥接单测（12 项）
│   ├── test_gae_equiv.py          ← GAE 等价性单测
│   ├── test_v8_crossver.py        ← 跨版本迁移单测
│   └── test_v8_slots.py           ← 残差卡槽单测
└── 基础前端
    ├── server.py                  ← FastAPI + Uvicorn（默认 8001）
    └── static/index.html          ← 单页对战前端（不含卡图/数据）
```

---

## 二、现役模块速查

| 模块 | 作用 |
|---|---|
| `net_v8.py` | v8 非对称 Actor-Critic：双通道卡牌编码 = 静态通道（`static_proj`）+ 残差通道（`card_res_emb`，按 `card_id` 迁移）；保留 `forward_actor(obs_u8) -> (logits[112], v_pub, trunk)` 接口与 `obs_v3` 1024B 布局 |
| `card_features.py` | 从外部 `bundle.json` 的规则 AST/印刷属性实时推导 40 维静态向量，不绑定固定卡池行号，支持跨版本零样本先验 |
| `train_v8_rl.py` | v8 RL 主训练：PPO + 自锚 R-NaD + PFSP 对手池 + 卡组课程 + `--ast-only-every` 周期（残差全零排练）+ `--res-drop` + 进程内留出监控 |
| `distill_v8.py` / `make_warmstart.py` | v7→v8 架构迁移、暖启动与蒸馏 |
| `exit_v8.py` | ExIt：PIMC 搜索产生 `best_q` 样本 → 蒸馏回价值头/策略头 |
| `eval_v8_gate.py` | v8 门控：真镜像 N 局、OOD 零样本（AST-only 与真零嵌入对照）、换牌自检等；`--ckpt` 需显式指定 |
| `eval_heldout.py` / `eval_heldout_slice.py` | 留出集评测（全量/切片） |
| `bench_pimc_v8.py` | PIMC 主基准：同权重/跨权重、`--belief arch|oracle|cheat`、`--cfg` 覆盖 |
| `bench_ab_search.py` | 搜索配置 A/B；Stage 0 EXP 即由该脚本消融导出 |
| `league_v8.py` / `league_pimc_finals.py` | 多卡组天梯与 6 强 PIMC 决赛，输出 JSON 到指定运行目录 |
| `eval_bo10_probes.py` / `eval_spec_pimc.py` | 固定残局探针与指定局面搜索评测 |
| `arena_bot.py` | SV AiRENA：`play` 主循环、`self-test` 离线验收、纯神经默认 + `--pimc` 二期桥接、`invalid_choices` 备选重试、软停止文件、逐局统计；账号/凭据由使用者自行配置（环境变量或本地未入库文件） |
| `arena_pimc.py` | `LiveSpec → swb_core.live_position → Teacher.analyze(Stage 0 EXP) → 动作反查`；任一步失败静默回落纯神经 |
| `arena_report.py` / `arena_marathon_summary.py` | 从运行产物生成终报与长挂验收汇总 |
| `_arena_obs_check.py` | 竞技场状态与 `obs_v3` 字节对齐回归 |
| `server.py` | 本地对战前端服务（`127.0.0.1:8001`），默认读取仓库根下的外部素材/数据/权重；支持 `SVWB_V7_MODEL`、`SVWB_V8_LONG_MODEL`、`SVWB_V8_LAPIN_S2_MODEL`、`SVWB_V8_LAPIN_S1_MODEL` 覆盖权重路径 |

---

## 三、v8 设计与训练要点

- **双通道卡牌编码**：`card_emb_of(id) = static_proj(card_static_feats[id]) + card_res_emb(id)`；新卡/换池时按 `card_id` 重排残差、新卡残差置零，静态通道继续提供语义先验。
- **跨版本兼容**：`obs_v3` 总长 1024B 与字节布局保持不变；旧的 `swb_core` 扩展接口不因 v8 改动。
- **训练配方**：自锚 PPO + R-NaD（`--rnad-eta`、`--rnad-sync-every`）、PFSP 快照池、卡组课程、AST-Only 周期与残差 dropout；训练与评测建议拆分独立进程、固定随机种子与留出集。
- **搜索默认 Stage 0 EXP**（`arena_pimc.py::EXP`）：

```python
worlds=4, beam=16, node_cap=600, reply_firsts=5, reply_per_first=1, reply_cap=5,
reply_prior_k=6, reply_lethal_budget=300, lethal_budget=3000,
prior_beam=6, step_prior_k=6, alpha=0.95, heur=(1.2, 1.8), burst=True
```

- **已记录的消融方向**：更深的 reply、更多 worlds、更强读牌（oracle）、`alpha=1.0`、`risk_lambda`、`reuse_consensus`、ExIt 全量蒸馏等在原始研究中未显示可合入的正向收益；复现实验请以本仓库脚本与自己的数据为准。
- **SV AiRENA 桥接**：`GameStateResponse → LiveSpec → Rust 引擎 Game → PIMC → legalActions 映射`，映射失败自动回退纯神经；协议健康度统计覆盖 `invalid_choices`、动作映射缺失、循环护栏等。

---

## 四、环境准备与外部依赖

1. **Python 依赖**：在仓库根执行 `pip install -r requirements.txt`，并按平台安装适配 CUDA 的 PyTorch。
2. **Rust 引擎**：从上游 `swb-core` 编译得到 `swb_core` 扩展（Windows 为 `swb_core.pyd`），放到 `svwb-v6/` 或 Python 可导入路径。
3. **卡牌真相源**：将 `bundle.json` 放到 `社区项目/swb-core-main/data/bundle.json`（或通过 `SVWB_ROOT` 指向包含该结构的仓库根）。
4. **模型权重**：放到 `svwb-v6/models/*.pt`，也可以通过环境变量指定；权重文件已被 `.gitignore` 忽略。
5. **前端/卡牌数据**：`模拟前端素材/`、`svwb-v6/data/official_cards_chs.json`、`svwb-v6/decks_v6.json`、`svwb-v6/data/custom_decks.json`、`svwb-v6/data/arena_spec_pool.json` 等由使用者自行准备。
6. **裁剪依赖说明**：`server.py`、`advisor.py` 或旧兼容入口可能引用未随白名单导出的 `net_v6.py`、`net_v7.py`、`eval_v6.py`、`eval_v7_gate.py`、`train_v7_ppo.py`；运行对应功能前需从上游完整工程补齐这些模块。

---

## 五、常用命令

以下命令均在 `svwb-v6/` 目录执行（Windows PowerShell 或 Bash 均可，`python` 换成你的虚拟环境解释器）：

```bash
cd svwb-v6

# 本地基础对战前端（需先放置外部依赖）
python server.py                                # http://127.0.0.1:8001

# 单测 / 字节回归
python -m unittest test_arena_pimc_fixes.py     # 12 项
python _arena_obs_check.py                      # obs_v3 字节对齐
python -m unittest test_gae_equiv.py test_v8_crossver.py test_v8_slots.py

# 天梯离线自检（真实公开战报 → obs_v3 → 前向 + PIMC 桥接）
python arena_bot.py self-test --pimc --pimc-threads 4

# 天梯对战（纯神经 / 二期 PIMC）；在两局之间检测约定的软停止文件
python arena_bot.py play --model models/v8_long_6h.pt --device cuda --pimc --pimc-threads 4 --games 10

# PIMC 基准与留出集/镜像门控
python bench_pimc_v8.py --pimc models/v8_long_6h.pt --opp models/v8_long_6h.pt --pure-b --games 100
python eval_heldout.py models/v8_long_6h.pt
python eval_v8_gate.py mirror --ckpt models/v8_long_6h.pt --opp models/v8_master_20m.pt --n 200 --device cuda
```

> 端口与数据注意：`server.py` 默认绑定 `127.0.0.1:8001`，实时助手使用 `8041`，两者互不冲突。运行期输出（`logs/`、`results/`、`leagues/`、`data/` 中的自定义数据）均被 `.gitignore` 忽略，可按需指定输出目录。

---

## 六、开源导出边界

- 仅保留最新 v8 核心源码、搜索/评测、天梯桥接、单测与基础前端；不含历史权重、训练快照、日志、结果、历史跑批脚本和实验归档。
- 文件清单以本目录实际内容为准；如某些参数默认值指向不存在的本地权重或数据，请通过命令行参数或环境变量显式指定。
- 第三方游戏内容与素材版权归原权利人所有，详见根目录 [README](../README.md) 的声明。