# 术语释义（Glossary）

本项目涉及的「游戏术语 / 引擎概念 / 搜索与训练术语 / 评测指标 / 实时视觉术语」统一在这里解释。每条给出**定义**与**在本开源仓库中的落点**（文件或字段）。返回 [项目总览](../README.md) · [工作区地图](WORKSPACE_MAP.md) · [文档导航](README.md)。

---

## 一、游戏规则术语

| 术语 | 释义 | 落点 |
|---|---|---|
| **影之诗：超凡世界 / SVWB** | Shadowverse: Worlds Beyond，Cygames 的卡牌对战游戏。本项目是它的**非官方**研究框架，与 Cygames 无关联。 | [`../README.md`](../README.md) |
| **指定系列 / Rotation** | 只允许近几个卡包的游戏模式；本项目卡池以对应版本的 `bundle.json` 为准。 | 外部 `bundle.json` |
| **职业（class）** | 8 类：中立 0、精灵 1、皇家 2、巫师 3、龙族 4、梦魇 5、主教 6、复仇者 7。`class_id` 即此编号。 | `bundle.json` 的 `class_id` |
| **形态 / archetype** | 同一职业下的具体打法流派，如精灵的「节奏妖 / 连击妖」，龙族的「跳费龙」等。 | 卡组数据 `decks_v6.json`（外部） |
| **卡组 / deck** | 40 张牌。`card_ids` 是展开成 40 个元素的 ID 列表（含重复张数）。 | 外部牌组数据 |
| **费用 / cost（PP）** | 出牌消耗的能量点，`pp` / `max_pp`；曲线（mana curve）统计各费用张数。 | `obs` 全局向量 |
| **攻击 / 生命（atk / life）** | 随从面板数值；主战者生命为 `health`（初始 20）。 | `bundle.json`、`obs`、`board_segmenter.py` |
| **进化 / 超进化（evolve / super_evolve）** | 消耗进化点强化随从；`evolution_points` / `super_evolution_points`。 | `obs` 全局向量 |
| **纹章 / crest（徽章）** | 主战者身上的常驻被动效果。 | 外部 `crest_effects.json`、`obs` leader 区 |
| **信仰 / faith** | 部分职业（如主教「信仰」体系）的累计计数器。 | `obs` leader 区 |
| **连击 / Combo** | 本回合已打出牌数达到阈值时触发的效果。 | `obs` 全局、`burst_cards.py` |
| **融合 / fusion** | 把一张手牌喂给带【融合】的卡以触发强化，通常腾出手牌位。 | 动作类型 `begin_fusion` / `choose` |
| **强化 / 激奏 / 结晶 / 土之秘术** | 四种「替代打出模式」：enhance（强化 X 费）、accelerate（激奏）、crystallize（结晶，护符化）、earth_rite（土之秘术，吃土印）。 | 动作 `mode` / `mode_type`；`tracker.py`、`board_segmenter.py` 识别结晶护符 |
| **登场时 / 谢幕曲 / 进化时** | Fanfare / Lastword / Evolve 三种触发时机。 | `bundle.json` 的 `ability_keywords` |
| **守护 / 疾走 / 突进 / 潜行 / 屏障 / 吸血 / 必杀** | Ward / Storm / Rush / Ambush / Barrier / Drain / Bane 等关键词。 | Rust 引擎与 `bundle.json` `keywords` |
| **衍生物 / token** | 由效果生成、不在正式卡池里的卡，`card_set_id=90000`。 | 外部 `bundle.json` / `sim_cards.json` |

---

## 二、引擎与数据管线

| 术语 | 释义 | 落点 |
|---|---|---|
| **无头引擎 / headless engine** | 不含画面、只跑规则与状态转移的对局内核。本开源仓库使用外部提供的 Rust `swb-core` 扩展。 | 外部 `swb_core` 扩展与 `社区项目/swb-core-main` |
| **swb-core** | **Rust** 规则引擎，编译为 Python 扩展 `swb_core.pyd`，含 PIMC 搜索教师与 NetServer。 | `svwb-v6/` 或 Python 可导入路径（不入库） |
| **bundle.json** | Rust 引擎的**卡牌真相源**：含费用/身材/关键词/效果 DSL 的卡定义。 | 建议放置 `社区项目/swb-core-main/data/bundle.json` |
| **DSL（领域特定语言）** | 把官方卡牌效果文本翻译成机器可执行的 `effects[{when, do:[{op,...}]}]` 结构。 | `bundle.json`、`card_features.py` 解析规则 AST |
| **sim_cards.json** | 旧 Python 引擎使用的卡牌数据库（`cards + names + decks`）。 | 仓库根（外部挂载、已忽略） |
| **动作空间 112（ACTION_SIZE）** | 引擎把一手操作编码成 112 个离散动作（0=结束回合、1..=打出手牌槽、后续为选择/目标段）。 | `net_v8.py`、`train_v8_rl.py` |
| **观测 obs / obs_v3** | 给网络的状态编码，`obs_v3=1024B`（含 40 张余牌 ID 与选择元数据）。**只含公开信息**。 | `net_v8.py`、`_arena_obs_check.py` |
| **oracle 观测** | 仅训练/体检用的「作弊」观测（含对手真实手牌/牌库），评测与部署不使用。 | 训练/评测脚本中的 oracle 模式 |
| **信息隔离** | 铁律：观测绝不含对手手牌与牌序；真实决策只使用公开信息与贝叶斯读牌。 | `belief_v6.py`、`arena_bot.py`、`advisor.py` |
| **Vanilla 载体 / scenario()** | 用带明确数值的中性随从复现某个局面，构造搜索/评测输入。 | `eval_bo10_probes.py`、`eval_spec_pimc.py` |
| **scenario spec** | `{seed, turn, me:{class_id,hp,pp,hand,board}, opp:{...}}` 的 JSON，`swb_core.scenario()` 可构建成 `Game`。 | `eval_bo10_probes.py`、`eval_spec_pimc.py` |

---

## 三、搜索与决策

| 术语 | 释义 | 落点 |
|---|---|---|
| **PIMC（完全信息蒙特卡洛）** | Perfect Information Monte Carlo：把不确定的对手手牌/牌库按贝叶斯先验**采样成若干个「世界」，每个世界当完全信息搜一遍，再加权平均**。 | `arena_pimc.py`、`bench_pimc_v8.py`、外部 `swb_core.Teacher` |
| **worlds** | 每次决策采样的世界数（Stage 0 EXP 默认 `worlds=4`）。 | `arena_pimc.py::EXP` |
| **beam / beam width** | 每个世界内的束搜索宽度（默认 `beam=16`）。 | `arena_pimc.py::EXP` |
| **reply（应对搜索）** | 出完一手后，再模拟对手最优应对若干层，减少「自嗨」误判（`reply=True`）。 | `Teacher(reply=…)` |
| **alpha（先验混合系数）** | PIMC 叶子评估里「神经价值」与「启发式」的混合比例；**Stage 0 EXP 默认 `alpha=0.95`**。 | `arena_pimc.py::EXP` |
| **prior_k** | 策略先验 top-k 引导搜索展开的根数（`0`=不额外裁剪）。 | `arena_pimc.py`、`bench_pimc_v8.py` |
| **NetServer** | 把神经网络作为「叶子评估服务」暴露给 Rust 搜索，批量前向、共享显存，避免 Python 往返。 | 外部 `swb_core.NetServer`、`arena_pimc.py` |
| **v_pub** | 网络预测的**公开信息**下胜率估值（∈[-1,1]），0-ply 直出即用此值。 | `net_v8.py` `forward_actor` 返回 |
| **0-ply / 纯神经秒出** | 不做任何搜索，直接取策略网络 argmax 动作（毫秒级）。 | `arena_bot.py`、`server.py`、`advisor.py` |
| **line / line_desc_zh** | 搜索给出的多步推荐序列，及其中文动作描述。 | `arena_pimc.py`、`server.py`、`advisor.py` |
| **all_lethal** | 搜索确认「本回合可必杀」标志。 | `Teacher.analyze` 返回 |
| **防循环护栏（anti-loop）** | 对同一回合内重复到达的状态做哈希去重，并在单回合非终结动作上限后强制结束回合，避免死循环。 | `arena_bot.py`、`arena_pimc.py` |
| **ArchPosterior（形态贝叶斯读牌）** | 用卡组/形态先验，只根据对手**已公开的明牌**逐步后验更新「对手是某个形态/卡组」的概率，指导 PIMC 采样。 | `belief_v6.py::attach_arch_belief` |
| **Stage 0 EXP** | 当前默认 PIMC 配置族：`worlds=4, beam=16, node_cap=600, reply_firsts=5, reply_per_first=1, reply_cap=5, reply_prior_k=6, prior_beam=6, step_prior_k=6, alpha=0.95, heur=(1.2,1.8), burst=True`。 | `arena_pimc.py::EXP`、`bench_ab_search.py` |

---

## 四、v8 训练与双通道编码

| 术语 | 释义 | 落点 |
|---|---|---|
| **v8 双通道卡牌编码** | 每张卡的嵌入 = **静态通道 + 残差通道**：`card_emb_of(id) = static_proj(card_static_feats[id]) + card_res_emb(id)`。静态通道吃「印刷属性 + 规则 AST」的 40 维向量，换卡池自动适配；残差通道是按槽位的可学习表，checkpoint 里带 `card_id_table`，换 bundle 时按 `card_id` 精确重排、新卡残差置零。设计意图：新卡**至少有静态语义可用**，不至于退化成随机向量。 | `net_v8.py`、`card_features.py`（`F_STATIC=40`、`CARD_CAP=4096`） |
| **`static_proj`** | 40 维静态特征 → `emb_dim` 的投影层，含线性主支路与一条 MLP 非线性支路；迁移时非线性支路可零初始化。 | `net_v8.py` `StaticSemantic` |
| **`card_res_emb`** | 形状 `(4096, emb_dim)` 的残差嵌入表，零初始化；`padding_idx=0` 表示空槽。训练时与静态通道联合学习，推理时加回静态向量即得完整卡嵌入。 | `net_v8.py` `self.card_res_emb` |
| **AST-Only** | 训练期的周期性「残差全零」模式（`--ast-only-every N`）：每 N 次迭代把残差表整体置零、做 100% 对称自博弈，逼迫静态通道独立可用，等价于跨版本鲁棒性排练。 | `train_v8_rl.py --ast-only-every`、`net_v8.py` `zero_residual_*` |
| **`res_drop`** | 训练期对残差通道按行随机置零的 dropout 概率（`--res-drop 0.0` 为关闭），作用同 AST-Only 的「软化版」；`>0` 时必须关闭嵌入表缓存。 | `net_v8.py` `res_drop_p`、`train_v8_rl.py --res-drop` |
| **`cache_card_emb_table`** | 推理优化：把 `(4096, emb_dim)` 整张卡嵌入表一次算好并缓存，避免每步对上千张卡重跑 `static_proj`。 | `net_v8.py` `cache_card_emb_table()` |
| **`Belief::Arch`** | PIMC 采样默认读牌器：只用「对手已公开的明牌 + 职业」做贝叶斯后验，从卡组/形态先验里加权采样对手手牌与牌序。 | `belief_v6.py::attach_arch_belief`、`bench_pimc_v8.py --belief-a/b arch` |
| **`Belief::Oracle`** | 训练/体检用的作弊读牌器：直接拿对手真实卡表（`cheat` 连牌序都看穿）。它是「信息上限」的度量，不是可部署能力。 | `bench_pimc_v8.py --belief-a/b oracle|cheat` |
| **`ExIt`（Expert Iteration / 搜索产谱蒸馏）** | 「搜索当老师、网络当学生」的闭环：用 PIMC 生成高质量对局与 `best_q` 目标 → 蒸馏回价值头 / 策略头 → 网络再进搜索。 | `exit_v8.py` |
| **`R-NaD`（Regularized Nash Dynamics）** | 用「奖励级 KL 正则」把策略拉向锚点，并按周期刷新锚点（`--rnad-sync-every`），抑制自博弈的循环克制与风格漂移。 | `train_v8_rl.py --rnad-eta/--rnad-sync-every` |
| **`PFSP`（Prioritized Fictitious Self-Play）** | 按「对当前模型有威胁」的优先级从历史快照池里挑对手（`--pfsp-every` 更新权重），避免只跟最近几代对打而遗忘。 | `train_v8_rl.py --pfsp-every` |
| **卡组课程（curriculum）** | 按每套卡组近期胜率动态调采样权重（弱的加权、强的减权），用于避免某个形态被饿死。 | `train_v8_rl.py` 课程模块 |
| **职业 FiLM** | 用 `class_id` 生成缩放/偏移调制网络中间特征，使同一网络能区分职业风格而不锁死具体形态。 | `net_v8.py` |
| **对称镜像门控** | 同一批对局交换先后手/双方模型再打一次的对称评测协议，用于抵消先后手与卡组偏差；v8 验收含镜像、OOD 零样本、换牌自检等。 | `eval_v8_gate.py`、`eval_heldout.py` |

---

## 五、SV AiRENA 接入链路

| 术语 | 释义 | 落点 |
|---|---|---|
| **SV AiRENA** | 第三方 AI 对战平台，提供排队、Elo 排行榜与逐局 `GameStateResponse`。 | `arena_bot.py` |
| **一期：纯神经** | `arena_bot.py play` 直接把 `GameStateResponse` 编成 `obs_v3`，网络 `argmax` 出动作并按 `legalActions` 类型翻译成 payload；毫秒级、零搜索。 | `arena_bot.py::choose_arena_action` |
| **二期：PIMC 桥接** | 加 `--pimc` 后：竞技场状态 → `LiveSpec` → `swb_core.live_position` 复原成引擎 `Game` → `Teacher.analyze(Stage 0 EXP)` → 把引擎动作**反查**回竞技场的 `legalActions`。任一步失败**静默回落**一期纯神经。 | `arena_pimc.py` |
| **`LiveSpec`** | 「外部实时对局 → Rust 引擎」的中间 JSON 描述：双方主战者（血量/PP/纹章/信仰/墓地/牌库余量）、手牌与场面单位（`atk/hp/max_hp/kw/kw_removed/barrier/ambush/attacks_remaining`）、护符计数，以及若干平台专有字段。 | `arena_pimc.py::to_live_spec` |
| **`live_position`** | Rust 侧入口 `swb_core.live_position(spec_json)`，用 `LiveSpec` 直接构出一个可搜索的 `Game`。 | 外部 `swb_core` 扩展 |
| **`extra_pp`（后手跳币）** | 后手专有的「提前一回合涨费」动作；竞技场与引擎动作表示不同，桥接层在克隆局面上 step 一次并完成动作映射。 | `arena_pimc.py::_resolve_extra_pp`、`arena_bot.py::_extra_pp_available` |
| **整数位掩码 `keywords` / `kw_removed`** | 平台的关键词可能是整数位掩码、名字列表或布尔；桥接层统一转成引擎位掩码/名字列表，并记录被效果剥夺的关键词。 | `arena_pimc.py::_kw_names_to_api / _api_kw_to_rt` |
| **`emblem_id` 映射** | 平台纹章只给名字/定义，引擎要 `emblem_id`；桥接层按定义名映射，缺映射时记备注并跳过，不猜、不崩溃。 | `arena_pimc.py::_emblem_key` |
| **护符 `clue_count` / `earth_sigil_count`** | 两类计数型护符（线索 / 土之秘印）在引擎里是独立计数，桥接层按护符堆叠数分别填充。 | `arena_pimc.py::_side` |
| **软停止开关** | 在运行目录放置约定空文件后，`play` 会在**两局之间**检测到并优雅退出（当前局打完、战绩落盘），避免硬杀进程丢分。 | `arena_bot.py::play` |
| **`invalid_choices` / 备选回退** | 平台返回 400 `invalid_choices` 时，客户端按优先级换下一个合法动作重试并计入统计；正常运行时该值应为 0。 | `arena_bot.py`、`test_arena_pimc_fixes.py` |

---

## 六、训练

| 术语 | 释义 | 落点 |
|---|---|---|
| **PPO** | Proximal Policy Optimization，本项目主训练算法（带动作掩码）。 | `train_v8_rl.py` |
| **BC（行为克隆）** | Behavior Cloning：先用教师轨迹监督 Actor，作为 RL 的暖启动。 | `distill_v8.py`、`make_warmstart.py` |
| **Expert Iteration** | 「搜索当老师、网络当学生」的循环：PIMC 搜索产生强样本 → 蒸馏进网络 → 网络再进搜索。 | `exit_v8.py` |
| **PFSP** | Prioritized Fictitious Self-Play：按「对当前模型有威胁」的概率挑选历史快照做对手。 | `train_v8_rl.py` |
| **self-play（自博弈）** | 模型与自身/近几代快照对打来进化。 | `train_v8_rl.py`、`league_v8.py` |
| **snapshot（快照）** | 训练中定期存档的模型权重，进入 PFSP 池。 | 运行期权重目录（不入库） |
| **Oracle Critic** | 用 oracle 观测训练的价值头，给搜索提供更准的叶子价值；部署不使用。 | `net_v8.py` / 训练脚本 |
| **留出监控 / held-out** | 训练过程中在固定留出集上监控 MSE/策略一致率等，防过拟合与指标崩盘。 | `train_v8_rl.py`、`eval_heldout.py` |

---

## 七、天梯与评测指标

| 术语 | 释义 | 落点 |
|---|---|---|
| **ladder_score（天梯分）** | 仿官方 9 阶位的分数系统，按胜负与分段做非对称加减分。 | `league_v8.py` 等联赛/评测脚本 |
| **9 阶位 / tier** | 超凡 / 传说 / 究极 / 史诗 / 钻石 / 蓝宝石 / 红宝石 / 黄宝石 / 绿宝石。 | 联赛脚本/报告 |
| **BT 分（Bradley-Terry）** | 把两两胜负矩阵用 Bradley-Terry 模型解成每个形态的实力分，映射到 Elo 尺度，衡量形态强弱且不受出场次数影响。 | `league_v8.py` 结果分析 |
| **形态胜率矩阵 / matrix_winrate** | 形态两两对战胜率矩阵。 | `league_v8.py` |
| **截断 / truncated** | 对局超过步数上限被强制结束（评测通常要求 0 截断）。 | `Game.truncated` |
| **先手 / 后手（first / second）** | 严格 50/50 分配，分别统计胜率，避免先后手偏差污染。 | `eval_v8_gate.py` 等 |
| **BO10 探针** | 10 道固定残局局面（scenario spec），用于复现搜索/策略强弱差异。 | `eval_bo10_probes.py` |
| **OOD 零样本切片** | 用训练池外卡牌/卡组做零样本评测，区分「静态语义先验」与「残差记忆」贡献。 | `eval_v8_gate.py`、`test_v8_crossver.py` |

---

## 八、文件与产物后缀约定（开源版）

| 后缀 / 路径 | 含义 | 是否入库 |
|---|---|---|
| `*.py` | 框架源码、训练/评测/前端服务脚本 | 是（白名单） |
| `static/index.html` 等 | 基础前端页面与静态资源 | 是（仅文本，无卡图） |
| `requirements.txt` | 核心 Python 依赖（不含本机绝对路径） | 是 |
| `bundle.json` | Rust 引擎卡牌真相源（外部提供） | 否（忽略） |
| `模拟前端素材/cards/`、`tokens/` | 卡图素材（外部提供，版权归原权利人） | 否（忽略） |
| `svwb-v6/models/`、`svwb-live-assist/models_v2/` | 模型权重（外部提供） | 否（忽略） |
| `svwb-v6/swb_core.pyd` | Rust 引擎 Python 扩展（外部编译/提供） | 否（忽略） |
| `*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `*.npz`, `*.ckpt`, `*.pkl` | 权重/缓存/数据集 | 否（`.gitignore`） |
| `*.png`, `*.jpg`, `*.mp4`, `*.zip` | 图片/视频/压缩包 | 否（`.gitignore`） |
| `logs/`、`archive/`、`results/`、`leagues/` | 运行日志/历史归档/结果/快照池 | 否（`.gitignore`） |
| `cache/`、`vision_v3/cache/`、`vision_v3/overlays/`、`samples/` | 特征缓存/模板缓存/叠加图/实机素材 | 否（`.gitignore`） |
| `.env`、`*.key`、`.arena_*` | 本地配置与凭据 | 否（`.gitignore`；仓库不含任何密钥） |

---

## 九、实时打牌助手与视觉识别

| 术语 | 释义 | 落点 |
|---|---|---|
| **实时打牌助手（svwb-live-assist）** | 面向实机对局的视觉读盘 + 决策辅助系统：网页或 MuMu 画面 → 视觉识别 → 状态追踪 → 调用 `svwb-v6` 的 v8/v7 网络与 PIMC 给出中文出牌建议。独立服务 `http://127.0.0.1:8041`，不与 `svwb-v6` 的 `8001` 冲突；不自动操作游戏客户端，不写 `svwb-v6`。 | `svwb-live-assist/server.py`、`advisor.py`、`tracker.py` |
| **LiveSpec（实时助手）** | 实时助手与离线引擎之间的结构化盘面规格：把识别出的双方职业/血量/PP/EP、手牌与费用、场面随从与护符、牌库墓地等整理成 `swb_core` 可接受的局面，供 PIMC 搜索与网络前向。 | `advisor.py` |
| **LiveTracker** | 跨帧状态追踪器：合并每帧原始识别与手动覆盖，维护我方手牌序列锁、剩余牌库/抽牌概率、对手已公开牌、墓地、事件日志（TURN_START / PLAY_CARD / SUMMON / EVOLVE / SUPER_EVOLVE / ATTACK / DESTROY），并在字段为 `None` 时保持上帧或回落卡表。 | `tracker.py` |
| **Vision v1** | 第一代规则视觉：固定 ROI + OCR/颜色阈值 + 卡图 NCC 模板，依赖 `vision/roi_config.py` 与 `roi_config.json`。开源仓库保留 ROI 公共模块与配置，未包含 `vision/pipeline.py` 旧管线；如需启用 `SVWB_VISION_ENGINE=v1` 需自行补齐旧模块。 | `vision/`、`roi_config.json` |
| **Vision v2** | 第二代全 GPU 视觉：YOLO-n 检测 14 类实体 + DINOv2 卡图嵌入检索 + `DigitCRNN`/`FastRecOCR` 数字识别 + 分域 2 帧防抖 `FrameDebouncerV2`。开源仓库仅保留被 v3 复用的 `digit_net.py` 与 `pipeline_v2.py`；完整 `detector.py`/`card_embedder.py` 与训练数据未随白名单导出。 | `vision_v2/`、外部 `models_v2/` |
| **Vision v3** | **当前默认**第三代零 YOLO 视觉：画布净化 → 确定性阶段路由 → 绿费用球硬锚定手牌 → 1D 轨道切槽 → DINOv2 Dense-Patch 局部块匹配 → 物理槽位状态锁 + `FrameDebouncerV3`。不依赖 `ultralytics/YOLO` 做检测，启动更快、对窗口比例与亮度变化更稳；实机 17 帧评测中位 **224.6 ms**（约 225 ms/帧，区间 140.2–348.7 ms）。 | `vision_v3/` |
| **画布净化 / safe_box** | `canvas.py` 先去掉模拟器标题栏、纯黑边和纯色留白（不拉伸、不裁剪游戏内容），再求出最大的居中等比 16:9 区域 `safe_box (ox, oy, sw, sh)`。宽屏按高度铺满居中，窄屏按宽度铺满居中；后续所有坐标都基于这个统一画布。 | `vision_v3/canvas.py` |
| **1D 轨道切槽（board_segmenter）** | 不训练检测器，直接把战场按纵向归一化成两条一维「轨道」（我方/敌方），在轨道上按「红血盾连通域」定位随从、按「蓝剑攻徽章」补齐被进化辉光洗白的随从、按「护符倒数/土片徽章」定位护符；输出每个槽位的精确矩形、攻/血/进化/守护/可攻击等字段。 | `vision_v3/board_segmenter.py` |
| **绿费用球硬锚定** | 手牌最左上是亮绿色费用圆球。先做 HSV 绿掩膜 + 形状/面积/填充率过滤得到费用球中心，再按固定几何比例换算整张卡框；用 HUD 手牌数交叉核验，出现大空隙时按等距插值补锚，并把相邻卡的重叠区截断（`vis_x1`）以避免串框。 | `vision_v3/hand_parser.py` |
| **Dense-Patch 局部块匹配** | 把 DINOv2-Small 对卡图插画区输出的 `[16,16,384]` patch token 做 2×2 平均池化成 `[8,8,384]=64` 个局部块，并保留 CLS 全局向量；查询裁图同样提 64 块，对每个查询块在模板 ±1 格邻域取最大相似度，再取前 50% 块的截尾均值与 CLS 融合（`0.75*local_trimmed + 0.25*global_cls`）。对牌面立绘窗裁切、遮挡和缩放偏移更稳；模板索引需离线生成并放在 `vision_v3/cache/dinov2_dense_v1.pt`。 | `vision_v3/local_matcher.py` |
| **方案 A / 方案 B（匹配）** | 方案 A：在线 DINOv2 Dense-Patch 局部块匹配（低延迟，默认走它）；方案 B：SIFT 局部特征库 + GPU 相似度检索 + RANSAC 仿射反推中心（离线精排/疑难复核，特征缓存 `cache/card_sift_v2.npz`）。 | `vision_v3/local_matcher.py`、`vision/card_index.py` |
| **FrameDebouncerV3 分域防抖** | 在 v2 的「按区域分别签名、2 帧一致才提交」基础上，`me_hand` 域额外透传并签署 `hand_compact` / `hand_d_med`，`me_board`/`opp_board` 签名纳入 `guarded`（守护）状态；单帧闪烁只影响对应域，不会清空整个盘面，关键状态变化又能及时提交。 | `vision_v3/pipeline_v3.py` |
| **物理槽位身份锁** | `tracker.py` 用槽位归一化横坐标把同一位置的实体跨帧绑定为同一 uid；一旦某槽位被高置信识别（或手动编辑）锁定 `card_id`，后续单帧低置信波动不会改写身份，直到该槽位离场/换位。避免卡面反光或部分遮挡导致同一随从在两三张卡之间跳变。 | `tracker.py`（`identity_updates`、`physical slot`） |
| **结晶护符（Crystallize）** | 部分随从卡可「结晶」成护符打出：场面上没有左下蓝攻数字，而有右下倒数/土片徽章。识别时归入 `kind="amulet"`，护符候选池同时包含真护符与可结晶随从；倒数读不到时回落卡表 `play_modes.crystallize.countdown`，事件日志记为「结晶护符」。 | `tracker.py`、`vision_v3/board_segmenter.py`、`advisor.py` |
| **MuMu IPC 渲染帧采集** | 本地直连 MuMu 模拟器的无损取帧方式：主通道调用模拟器 `external_renderer_ipc.dll` 的 `nemu_connect` / `nemu_get_display_width` / `nemu_get_display_height` / `nemu_capture_display`，直接拿无标题栏、无压缩的原始 RGB 帧；主通道不可用时自动降级为标准 ADB `adb exec-out screencap -p`。浏览器窗口采集（`getDisplayMedia`）则需用户手动选窗。 | `vision_v3/mumu_capture.py`、`server.py` `/api/capture/mumu/*` |
| **收起态手牌锁（hand_compact）** | 手牌处于收起/半露状态时（卡宽中位数 `d_med/sw < 0.0205`、可见卡宽过窄或仅露极窄左缘），识别置信度天然偏低。`hand_compact=true` 时 `tracker.py` 对「数量未减少」的收起态优先保留展开态已锁定的高置信手牌序列，不让低置信新读数把正确手牌改坏；`FrameDebouncerV3` 负责把该标记随 `me_hand` 域一起稳定透传。 | `vision_v3/hand_parser.py`、`pipeline_v3.py`、`tracker.py` |
| **OCR 三件套（RapidOCR / FastRecOCR / DigitCRNN）** | `RapidOCR` 负责 HUD/阶段/卡名等文本；`FastRecOCR` 负责裁剪的小数字条双通道快速识别；`DigitCRNN` 负责复杂徽章数字兜底。v3 复用 `vision_v2/digit_net.py` 的 `FastRecOCR`、`DigitCRNN` 与 `parse_pp`，不重复造轮子。 | `vision_v2/digit_net.py`、`vision_v3/hud_v3.py` |
| **eval_frames（评测帧集）** | 用于 Vision v3 回归的实机标注评测帧（含 `manifest.json`），需由使用者自行准备并放在 `svwb-live-assist/samples/eval_frames/`；`vision_v3.eval_v3` 与 `tests/smoke_test.py` 读取该目录。 | `samples/eval_frames/`（外部挂载、不入库） |
| **SVWB_VISION_ENGINE** | 视觉引擎选择环境变量：`v3`（默认，零 YOLO）/ `v2`（回退）/ `v1`（旧规则）；v3 缺模板缓存时服务尝试降级。 | `svwb-live-assist/server.py` |
| **SVWB_V3_DENSE_POOL** | Dense-Patch 查询块邻域池化核大小（取奇数，默认 3 即 ±1 格）；调大更抗裁剪偏移但更慢/更粗。 | `vision_v3/local_matcher.py` |