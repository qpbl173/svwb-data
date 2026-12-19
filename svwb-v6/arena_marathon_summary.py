"""汇总 SV AiRENA 长挂战报：解析 logs/arena_pimc_marathon.out +
logs/arena/<gameId>.json，输出 logs/arena_pimc_marathon_summary.md。

不读取、不打印任何密钥。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "logs"
OUT = LOG_DIR / "arena_pimc_marathon.out"
ERR = LOG_DIR / "arena_pimc_marathon.err"
GAME_DIR = LOG_DIR / "arena"
START_ELO = 1500

RE_PAIR = re.compile(r"配对成功 game=(\w+) seat=(\d+) opponent=(.*?) Elo=(-?\d+)")
RE_END = re.compile(r"对局结束(?:（提交后）)?: winner=(\S+)")
RE_DELTA = re.compile(r"Elo 变化: ([+-]\d+)")
RE_CUM = re.compile(r"累计 (\d+)-(\d+)（(\d+) 局），净 Elo Δ ([+-]\d+)")


def load_games() -> list[dict]:
    games = []
    cur = None
    for line in OUT.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = RE_PAIR.search(line)
        if m:
            cur = {"id8": m.group(1), "seat": int(m.group(2)),
                   "opp": m.group(3).strip(), "opp_elo": int(m.group(4)),
                   "winner": None, "delta": 0, "full_id": None, "steps": 0,
                   "invalid": 0, "pimc": None}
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
    # 关联战报文件（全量 gameId / 决策条数 / 400 次数）
    if GAME_DIR.exists():
        by_prefix = {}
        for p in GAME_DIR.glob("*.json"):
            by_prefix[p.name[:8]] = p
        for g in games:
            p = by_prefix.get(g["id8"])
            if not p:
                continue
            g["full_id"] = p.stem
            try:
                blob = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            g["steps"] = sum(1 for e in blob if e.get("event") == "decision")
            g["invalid"] = sum(1 for e in blob if e.get("event") == "invalid_choices")
            g["mtime"] = p.stat().st_mtime
    return games


def main() -> int:
    games = [g for g in load_games() if g["winner"] is not None]
    if not games:
        print("没有完成的对局")
        return 1
    elo = START_ELO
    peak = elo
    for g in games:
        g["win"] = int(g["winner"]) == g["seat"]
        g["elo_before"] = elo
        elo += g["delta"]
        g["elo_after"] = elo
        peak = max(peak, elo)
    total = len(games)
    win = sum(g["win"] for g in games)
    first = [g for g in games if g["seat"] == 0]
    second = [g for g in games if g["seat"] == 1]
    fw = sum(g["win"] for g in first)
    sw = sum(g["win"] for g in second)
    steps = sum(g["steps"] for g in games)
    invalid = sum(g["invalid"] for g in games)
    hit = None
    cum = None
    tail = OUT.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"PIMC 统计: (\{.*\})", tail)
    if m:
        try:
            hit = json.loads(m.group(1))
        except Exception:
            hit = None
    for line in tail.splitlines():
        mm = RE_CUM.search(line)
        if mm:
            cum = mm.group(0)
    dur_min = None
    m = re.search(r"总耗时 ([\d.]+) min", tail)
    if m:
        dur_min = float(m.group(1))

    losses = sorted([g for g in games if not g["win"]],
                    key=lambda g: -g["opp_elo"])[:3]

    lines = []
    lines.append("# SV AiRENA 长挂战报（v8_long_6h + Stage 0 EXP PIMC）")
    lines.append("")
    lines.append(f"- 生成时间：{datetime.now():%Y-%m-%d %H:%M}")
    lines.append(f"- Agent：Astra-Lapin-PIMC ｜ 牌组：白兔神谕·疾驰教（community_50 兔子教）")
    lines.append(f"- 口径：`v8_long_6h.pt` + Stage 0 EXP + `--pimc --pimc-threads 4`，异步 rollout 关闭")
    lines.append(f"- 完成对局：{total} 局" + (f"，墙钟 {dur_min:.0f} 分钟" if dur_min else ""))
    lines.append("")
    lines.append("## 总战绩")
    lines.append("")
    lines.append(f"- 胜/负：**{win} - {total - win}**（胜率 {win / total * 100:.1f}%）")
    lines.append(f"- 先手 {len(first)} 局 {fw} 胜（{fw / len(first) * 100 if first else 0:.1f}%）｜"
                 f"后手 {len(second)} 局 {sw} 胜（{sw / len(second) * 100 if second else 0:.1f}%）")
    lines.append(f"- Elo：{START_ELO} → **{elo}**（净 {elo - START_ELO:+d}），峰值 {peak}")
    if hit:
        lines.append(f"- PIMC：命中率 {hit.get('hit_rate')}%（命中 {hit.get('hits')} / 回退 "
                     f"{hit.get('misses')} / 无择 {hit.get('idle')}），单步均耗 {hit.get('ms_mean')}ms，"
                     f"p95 {hit.get('ms_p95')}ms，max {hit.get('ms_max')}ms")
        fb = hit.get("fallbacks") or {}
        if fb:
            lines.append(f"- 回退原因：{', '.join(f'{k}={v}' for k, v in fb.items())}")
    lines.append(f"- 每局平均决策 {steps / total:.1f} 步；`invalid_choices` 共 {invalid} 次")
    lines.append("")
    lines.append("## 逐局明细")
    lines.append("")
    lines.append("| # | gameId | 先/后 | 对手 | 对手 Elo | 结果 | ΔElo | Elo | 决策步数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for i, g in enumerate(games, 1):
        gid = (g["full_id"] or g["id8"])[:8]
        lines.append(f"| {i} | {gid} | {'先' if g['seat'] == 0 else '后'} | {g['opp'][:22]} | "
                     f"{g['opp_elo']} | {'胜' if g['win'] else '负'} | {g['delta']:+d} | "
                     f"{g['elo_after']} | {g['steps']} |")
    lines.append("")
    lines.append("## 值得复盘的高分段败局")
    lines.append("")
    if losses:
        for g in losses:
            lines.append(f"- `{g['full_id'] or g['id8']}`｜对手 {g['opp']}（{g['opp_elo']}）｜"
                         f"{'先手' if g['seat'] == 0 else '后手'}｜ΔElo {g['delta']:+d}｜"
                         f"决策 {g['steps']} 步")
    else:
        lines.append("- 本段没有败局")
    lines.append("")
    (LOG_DIR / "arena_pimc_marathon_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))
    print(f"\n已写入 {LOG_DIR / 'arena_pimc_marathon_summary.md'}")
    if ERR.exists() and ERR.stat().st_size:
        print("stderr 非空，最后 5 行：")
        print("\n".join(ERR.read_text(encoding="utf-8", errors="ignore").splitlines()[-5:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())