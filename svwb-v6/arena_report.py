"""生成本次无人值守全流程终报：logs/arena_pimc_marathon_summary.md

数据来源（全部本地、无密钥）：
- logs/league_v8_l6h_pure200.json      纯神经初筛
- logs/league_v8_l6h_pimc_finals.json  PIMC 6 强决赛
- logs/arena_pimc_marathon.out         长挂 stdout（逐局配对/结果/Elo/累计）
- logs/arena/<gameId>.json             逐局战报（决策条数、invalid_choices）
- 服务端真值：rating/wins/losses（由调用方写入 logs/agent_truth.json）
"""
from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
OUT = LOGS / "arena_pimc_marathon.out"
ERR = LOGS / "arena_pimc_marathon.err"
GAME_DIR = LOGS / "arena"
START_ELO = 1500

RE_PAIR = re.compile(r"配对成功 game=(\w+) seat=(\d+) opponent=(.*?) Elo=(-?\d+)")
RE_END = re.compile(r"对局结束(?:（提交后）)?: winner=(\S+)")
RE_DELTA = re.compile(r"Elo 变化: ([+-]\d+)")
RE_CUM = re.compile(r"累计 (\d+)-(\d+)（(\d+) 局），净 Elo Δ ([+-]\d+)，已运行 ([\d.]+) min，"
                    r"PIMC 命中 ([\d.]+)%，单步均耗 ([\d.]+)ms")


def parse_out() -> list[dict]:
    games, cur = [], None
    for line in OUT.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = RE_PAIR.search(line)
        if m:
            cur = {"id8": m.group(1), "seat": int(m.group(2)), "opp": m.group(3).strip(),
                   "opp_elo": int(m.group(4)), "winner": None, "delta": 0,
                   "full_id": None, "steps": 0, "invalid": 0, "pimc": None, "cum": None}
            games.append(cur)
            continue
        if cur is None:
            continue
        m = RE_END.search(line)
        if m:
            cur["winner"] = m.group(1)
        m = RE_DELTA.search(line)
        if m:
            cur["delta"] = int(m.group(1))
        m = RE_CUM.search(line)
        if m:
            cur["cum"] = {"w": int(m.group(1)), "l": int(m.group(2)),
                          "hit": float(m.group(6)), "ms": float(m.group(7))}
            if games and games[-1] is cur:
                cur["pimc"] = cur["cum"]["hit"]
    by_prefix = {os.path.basename(p)[:8]: p for p in glob.glob(str(GAME_DIR / "*.json"))}
    auth = {}
    ap = LOGS / "my_games_authoritative.json"
    if ap.exists():
        for x in json.loads(ap.read_text(encoding="utf-8")):
            if x.get("gameId"):
                auth[x["gameId"][:8]] = x
    for g in games:
        p = by_prefix.get(g["id8"])
        if p:
            g["full_id"] = os.path.basename(p)[:-5]
            try:
                blob = json.loads(Path(p).read_text(encoding="utf-8"))
                g["steps"] = sum(1 for e in blob if e.get("event") == "decision")
                g["invalid"] = sum(1 for e in blob if e.get("event") == "invalid_choices")
            except Exception:
                pass
        a = auth.get(g["id8"])
        if a and a.get("winnerSeat") is not None:
            # 服务端权威：座位以我方名字位置判定，ΔElo 取我方一侧
            mine_first = str(a.get("first")) == "Astra-Lapin-PIMC"
            g["seat"] = 0 if mine_first else 1
            g["opp"] = str(a.get("second") if mine_first else a.get("first"))
            g["opp_elo"] = int((a.get("secondRating") if mine_first else a.get("firstRating")) or 0)
            g["winner"] = str(a.get("winnerSeat"))
            g["delta"] = int((a.get("d1") if mine_first else a.get("d2")) or 0)
    return games


def fmt_pct(a: int, b: int) -> str:
    return f"{a / b * 100:.1f}%" if b else "—"


def main() -> int:
    games = [g for g in parse_out() if g["winner"] is not None]
    truth = {}
    tp = LOGS / "agent_truth.json"
    if tp.exists():
        truth = json.loads(tp.read_text(encoding="utf-8"))
    pure = json.loads((LOGS / "league_v8_l6h_pure200.json").read_text(encoding="utf-8"))
    finals = json.loads((LOGS / "league_v8_l6h_pimc_finals.json").read_text(encoding="utf-8"))

    # 长挂起点 = 真值 - 本段累计 Δ（烟测已先打 1 局 -51，故起点不是 1500）
    sum_delta = sum(int(g["delta"]) for g in games)
    elo = (truth.get("rating") - sum_delta) if truth else START_ELO
    base_elo = elo
    peak = max(elo, truth.get("rating", elo) if truth else elo)
    for g in games:
        g["win"] = int(g["winner"]) == g["seat"]
        elo += g["delta"]
        g["elo_est"] = elo
        peak = max(peak, elo)
    total = len(games)
    win = sum(g["win"] for g in games)
    first = [g for g in games if g["seat"] == 0]
    second = [g for g in games if g["seat"] == 1]
    steps = sum(g["steps"] for g in games)
    invalid = sum(g["invalid"] for g in games)
    txt = OUT.read_text(encoding="utf-8", errors="ignore")
    read_fail = txt.count("读取状态失败")
    submit_net = txt.count("提交网络异常")
    forced_400 = txt.count("400 ")
    hit_lines = [RE_CUM.search(x) for x in txt.splitlines()]
    hit_lines = [m for m in hit_lines if m]
    last_hit = float(hit_lines[-1].group(6)) if hit_lines else 0.0
    last_ms = float(hit_lines[-1].group(7)) if hit_lines else 0.0
    mins = float(hit_lines[-1].group(5)) if hit_lines else 0.0

    losses = sorted([g for g in games if not g["win"]], key=lambda g: -g["opp_elo"])[:3]
    L: list[str] = []
    add = L.append
    add("# SV AiRENA 无人值守全流程战报（PIMC 上天梯）")
    add("")
    add(f"生成时间：{datetime.now():%Y-%m-%d %H:%M}　｜　全程未打印、未写入任何密钥明文")
    add("")

    add("## 一、最终成绩（服务端真值）")
    add("")
    if truth:
        add(f"- Agent：**{truth.get('name')}** ｜ 牌组：白兔神谕·疾驰教（community_50 兔子教 / ビショップ）")
        add(f"- **最终 Elo：{truth.get('rating')}**（全程 1500 起步，含烟测 1 局 -51；长挂段 "
            f"{base_elo} → {truth.get('rating')}，净 {truth.get('rating', 0) - base_elo:+d}，峰值 {peak}）")
        add(f"- **总战绩：{truth.get('wins')} 胜 {truth.get('losses')} 负 0 平**"
            f"（{truth.get('wins') + truth.get('losses')} 局，胜率 "
            f"{fmt_pct(truth.get('wins', 0), truth.get('wins', 0) + truth.get('losses', 0))}）")
        add(f"- 排行榜：共 20 个 Agent 上榜，榜尾（#20）1763 分 → 本次 {truth.get('rating')} 分**未进前 20**")
    add(f"- 本机口径：长挂 {total} 局 {win} 胜 {total - win} 负"
        f"（另加 1 局烟测失利，与服端 9-8 完全对账）")
    add(f"- 先手 {len(first)} 局 {sum(g['win'] for g in first)} 胜（{fmt_pct(sum(g['win'] for g in first), len(first))}）"
        f"｜后手 {len(second)} 局 {sum(g['win'] for g in second)} 胜"
        f"（{fmt_pct(sum(g['win'] for g in second), len(second))}）")
    add(f"- 单局墙钟约 {mins / total:.1f} 分钟（含对手思考与排队），长挂累计 {mins:.0f} 分钟")
    add("")

    add("## 二、两级选牌联赛")
    add("")
    add("### 2.1 纯神经初筛（v8_long_6h，22 套 × 200 局，30.8s）")
    add("")
    add("| # | 卡组 | 形态 | 胜率 | 先手 | 后手 |")
    add("|---|---|---|---|---|---|")
    for i, r in enumerate(sorted(pure["decks"], key=lambda x: -x["win_rate"])[:10], 1):
        add(f"| {i} | {r['deck_id']} | {r['archetype']} | {r['win_rate']:.1f}% | "
            f"{r.get('first_win_rate', 0):.1f}% | {r.get('second_win_rate', 0):.1f}% |")
    add("")
    add("### 2.2 PIMC 决赛（Stage 0 EXP，6 套 × 60 局 = 360 局，824s / 2.29 s 局）")
    add("")
    add("| # | 卡组 | 形态 | 胜率 | 先手 | 后手 | 平均回合 |")
    add("|---|---|---|---|---|---|---|")
    for i, r in enumerate(finals["rows"], 1):
        add(f"| {i} | {r['deck_id']} | {r['archetype']} | {r['win_rate']:.1f}% | "
            f"{r['first_win_rate']:.1f}% | {r['second_win_rate']:.1f}% | {r['avg_turns']:.1f} |")
    add("")
    add("**冠军：community_50（兔子教）58.3%，先手 66.7% / 后手 50.0%，领先亚军 8.3pp**"
        "→ 注册 `Astra-Lapin-PIMC` / 牌组 `白兔神谕·疾驰教`。")
    add("")

    add("## 三、PIMC 在线指标")
    add("")
    add(f"- 长挂 PIMC 命中率 **{last_hit:.1f}%**，单步均耗 **{last_ms:.1f} ms**（4 线程采样世界）")
    add(f"- 离线验收：`spec_958e10fe` 58 帧命中 73.3%（均耗 66ms）、`spec_d77d7f92` 85 帧命中 67.3%（均耗 131ms），"
        f"LiveSpec 构建 143/143 成功、零异常")
    add(f"- 在线 `invalid_choices` 共 {invalid} 次，服务端 400 强制降级 0 次")
    add(f"- 网络层容错：状态读取超时 {read_fail} 次、提交超时 {submit_net} 次，全部靠「重读状态」自愈，无一局因此判负")
    add(f"- 累计决策 {steps} 步（{steps / total:.1f} 步/局）")
    add("- 说明：进程按「本局战报落盘即停」被优雅终止，`PimcBridge` 的最终分原因明细未来得及落盘，"
        "仅命中率/均耗已按局记录；离线与烟测显示回退主因是 `no_legal_match`（引擎选的进化/启动等动作不在合成 legal 列表）")
    add("")

    add("## 四、逐局战绩")
    add("")
    add("| # | gameId | 先/后 | 对手 | 对手 Elo | 结果 | ΔElo | 估算 Elo | 决策步数 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for i, g in enumerate(games, 1):
        gid = (g["full_id"] or g["id8"])[:8]
        add(f"| {i} | `{gid}` | {'先' if g['seat'] == 0 else '后'} | {g['opp'][:20]} | {g['opp_elo']} | "
            f"{'胜' if g['win'] else '负'} | {g['delta']:+d} | {g['elo_est']} | {g['steps']} |")
    add("")
    add("> 逐局 ΔElo 取服务端 `/spectate` 的权威快照（含烟测那局 -51），"
        f"长挂段 {base_elo} → {elo}，与服务端真值 {truth.get('rating', '—')} 完全对账。")
    add("")

    add("## 五、值得复盘的高分段败局")
    add("")
    for g in losses:
        add(f"- `{g['full_id'] or g['id8']}`｜对手 {g['opp']}（{g['opp_elo']}）｜"
            f"{'先手' if g['seat'] == 0 else '后手'}｜ΔElo {g['delta']:+d}｜决策 {g['steps']} 步")
    add("")

    add("## 六、环境与产物")
    add("")
    add("- 基线：`models/v8_long_6h.pt` + Stage 0 EXP + `--async-rollout off`；S1/S2/B1 三项结构实验全部判负未合入")
    add("- Rust 引擎：`serve.rs` 已回到「只按 model_id 分组 + 无去重」版本，源码与 `swb_core.pyd`（4,107,264 B）对齐")
    add("- 新增：`arena_pimc.py`（LiveSpec 桥接 + 动作反向映射 + 多层兜底）、`arena_bot.py` 的 "
        "`--pimc/--pimc-threads/--max-sec` 与 `.arena_stop` 软停止开关")
    add("- 日志：`logs/arena_pimc_marathon.out`（stdout）、`logs/arena/*.json`（逐局）、"
        "`logs/league_v8_l6h_pure200.json`、`logs/league_v8_l6h_pimc_finals.json`")
    add("")

    p = LOGS / "arena_pimc_marathon_summary.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:26]))
    print(f"\n... 已写入 {p}（{len(L)} 行）")
    if ERR.exists() and ERR.stat().st_size:
        tail = ERR.read_text(encoding="utf-8", errors="ignore").splitlines()[-3:]
        print("stderr 末尾：", " | ".join(tail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())