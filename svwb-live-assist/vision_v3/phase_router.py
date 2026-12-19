"""Vision v3 模块 1a：确定性界面路由（0 YOLO）。

优先级（严格从高到低）：
  1. mulligan    : 起手换牌页（「交换/决定/保留/您的行动顺序/正在选择卡牌」多处文本命中）+ 先后手
  2. match_intro : 开场对阵页（无回合钮，中下部左右两侧命中 7 职业铭牌）
  3. battle      : 战斗帧（右侧回合圆钮检出：亮蓝=我方回合 / 暗红=敌方回合）
  4. non_battle  : 其余界面（卡组编辑网格等）
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_v3.canvas import CanvasCtx, prepare_canvas  # noqa: E402
from vision_v3.hud_v3 import _rapid, detect_turn_button  # noqa: E402

try:
    from advisor import CLASS_CN  # {0:中立,1:精灵,2:皇家护卫,3:巫师,4:龙族,5:梦魇,6:主教,7:超越者}
except Exception:  # noqa: BLE001
    CLASS_CN = {0: "中立", 1: "精灵", 2: "皇家护卫", 3: "巫师", 4: "龙族", 5: "梦魇", 6: "主教", 7: "超越者"}

CLASS_ALIASES: Dict[str, int] = {
    "中立": 0, "精灵": 1, "皇家护卫": 2, "皇家": 2, "护卫": 2, "巫师": 3, "法师": 3,
    "龙族": 4, "梦魇": 5, "梦魔": 5, "主教": 6, "超越者": 7, "复仇者": 7,
}
MULLIGAN_KEYS = ("交换", "决定", "保留", "行动顺序", "正在选择卡牌", "请将想要交换")


def _ocr_items(clean: np.ndarray, long_side: int = 1600) -> List[dict]:
    """整图 RapidOCR（长边缩到 long_side），返回带归一化中心的文本项。"""
    H, W = clean.shape[:2]
    sc = float(long_side) / float(max(H, W))
    sm = cv2.resize(clean, (max(8, int(round(W * sc))), max(8, int(round(H * sc)))), interpolation=cv2.INTER_AREA)
    try:
        res, _ = _rapid()(cv2.cvtColor(sm, cv2.COLOR_RGB2BGR))
    except Exception:  # noqa: BLE001
        res = None
    out: List[dict] = []
    for r in (res or []):
        try:
            box = r[0]
            xs = [float(p[0]) for p in box]; ys = [float(p[1]) for p in box]
            cx = 0.5 * (min(xs) + max(xs)) / sm.shape[1]
            cy = 0.5 * (min(ys) + max(ys)) / sm.shape[0]
            out.append({"text": str(r[1]), "conf": round(float(r[2]), 3),
                        "cx": round(cx, 4), "cy": round(cy, 4),
                        "w": round((max(xs) - min(xs)) / sm.shape[1], 4)})
        except Exception:  # noqa: BLE001
            continue
    return out


def _class_id_from_text(t: str) -> Optional[int]:
    t = t.strip().replace(" ", "")
    if t in CLASS_ALIASES:
        return CLASS_ALIASES[t]
    for name, cid in CLASS_ALIASES.items():
        if len(name) >= 2 and name in t:
            return cid
    return None


def _first_from_items(items: List[dict]) -> Optional[int]:
    """右下角 先手/后手。后手→1（我方为后手，带额外能量点），先手→0。"""
    cands = [it for it in items if ("先手" in it["text"] or "后手" in it["text"])]
    if not cands:
        return None
    cands.sort(key=lambda it: (it["cx"] < 0.6, -it["cy"]))  # 优先右侧、靠下的铭牌
    t = cands[0]["text"]
    if "后手" in t and "先手" not in t:
        return 1
    if "先手" in t and "后手" not in t:
        return 0
    # 同时出现：取靠右下的那个字符
    return 1 if t.rfind("后手") > t.rfind("先手") else 0


def _battle_pixel_features(clean: np.ndarray, ctx: CanvasCtx, button: dict) -> Dict[str, float]:
    """<3ms 轻量像素特征：双侧 PP 框亮绿特征 + 安全框归一化换牌四槽暗框 + 顶/底统计条白字。"""
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    cx, cy = float(button["cx"]), float(button["cy"])

    def _pp_green(yoff0: float, yoff1: float) -> float:
        x0 = max(0, int(round(cx - 0.150 * sw))); x1 = min(W, int(round(cx + 0.072 * sw)))
        y0 = max(0, int(round(cy + yoff0 * sw))); y1 = min(H, int(round(cy + yoff1 * sw)))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        sub = clean[y0:y1, x0:x1]
        hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        return float(((hh >= 35) & (hh <= 92) & (ss >= 70) & (vv >= 100)).mean())

    # 回合钮下方=我方 PP 框，上方=对手 PP 框，双侧同时核验
    pp_my = _pp_green(0.050, 0.128)
    pp_opp = _pp_green(-0.128, -0.050)
    # 换牌四槽：安全框归一化坐标（ctx.ox/oy/sw/sh 兼容宽屏/窄屏/上下留边）
    by0 = max(0, int(round(ctx.oy + 0.08 * sh))); by1 = min(H, int(round(ctx.oy + 0.48 * sh)))
    bx0 = max(0, int(round(ctx.ox + 0.08 * sw))); bx1 = min(W, int(round(ctx.ox + 0.82 * sw)))
    dark = 0.0
    if by1 > by0 and bx1 > bx0:
        band = clean[by0:by1, bx0:bx1]
        dark = float((cv2.cvtColor(band, cv2.COLOR_RGB2HSV)[:, :, 2] < 95).mean())

    def _white_frac(x0: int, y0: int, x1: int, y1: int) -> float:
        x0, x1 = max(0, x0), min(W, x1); y0, y1 = max(0, y0), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        hsv = cv2.cvtColor(clean[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
        return float(((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 80)).mean())

    # 顶部右侧（对手）/ 底部左侧（我方）统计条数字行近白字占比
    stats_top = _white_frac(int(round(W - 0.27 * sw)), int(round(0.015 * sh)),
                            W, int(round(0.085 * sh)))
    stats_bot = _white_frac(0, int(round(H - 0.085 * sh)),
                            int(round(0.27 * sw)), int(round(H - 0.025 * sh)))
    return {
        "pp_green": pp_my,
        "pp_green_opp": pp_opp,
        "slot_dark": dark,
        "btn_cy": (cy - ctx.oy) / max(1.0, sh),
        "stats_white_top": stats_top,
        "stats_white_bot": stats_bot,
    }


def route_phase(clean: np.ndarray, ctx: CanvasCtx, return_items: bool = False) -> dict:
    """确定性界面路由。返回 {phase, my_turn, first, my_class_id, opp_class_id,
    mulligan_cards, conf, signals}；return_items=True 时附带 `_ocr_items` 供 mulligan 卡名复用。"""
    button = detect_turn_button(clean, ctx)
    # ---- 0) 战斗帧快速通道（<3ms 像素检查，跳过 ~430ms 全图 OCR）----
    if button is not None:
        feat = _battle_pixel_features(clean, ctx, button)
        # 同时命中回合钮 + 双侧 PP 框绿特征 + 顶/底统计条白字 + 无换牌四槽暗框特征 → 直接判 battle；
        # 防止绿草地换牌页因背景透绿误入战斗快路径
        pp_dual_ok = (feat["pp_green"] >= 0.022 and feat["pp_green_opp"] >= 0.035)
        stats_ok = (feat["stats_white_top"] >= 0.015 and feat["stats_white_bot"] >= 0.015)
        if (feat["btn_cy"] <= 0.485 and pp_dual_ok and stats_ok and feat["slot_dark"] < 0.66):
            sig = ["fast_pixel", "turn_button=" + ("blue/my_turn" if button.get("my_turn") else "red/enemy_turn"),
                   f"pp_green={feat['pp_green']:.3f}/{feat['pp_green_opp']:.3f}"]
            return {"phase": "battle", "my_turn": bool(button.get("my_turn")), "first": None,
                    "my_class_id": None, "opp_class_id": None,
                    "mulligan_cards": [], "conf": 0.95,
                    "signals": sig, "button": button}
    items = _ocr_items(clean)
    joined = "".join(it["text"] for it in items)
    sig: List[str] = []

    # ---- 1) mulligan（最高优先级；即使右侧「决定」蓝钮被回合钮检测器命中也要先判）----
    m_hits = [k for k in MULLIGAN_KEYS if k in joined]
    if len(m_hits) >= 2:
        first = _first_from_items(items)
        cards = [it["text"] for it in items
                 if 0.52 <= it["cy"] <= 0.68 and len(it["text"].strip()) >= 3
                 and not any(k in it["text"] for k in MULLIGAN_KEYS)]
        sig.append("mulligan_keys=" + ",".join(m_hits))
        if first is not None:
            sig.append("order=" + ("后手" if first else "先手"))
        conf = min(1.0, 0.6 + 0.1 * len(m_hits))
        out = {"phase": "mulligan", "my_turn": None, "first": first,
                "my_class_id": None, "opp_class_id": None,
                "mulligan_cards": cards, "conf": round(conf, 2), "signals": sig,
                "button": button}
        if return_items:
            out["_ocr_items"] = items
        return out

    # ---- 2) match_intro（无回合钮，中下部左右两侧职业铭牌）----
    if button is None:
        left_cls: List[tuple] = []
        right_cls: List[tuple] = []
        for it in items:
            if not (0.52 <= it["cy"] <= 0.80):
                continue
            cid = _class_id_from_text(it["text"])
            if cid is None:
                continue
            (left_cls if it["cx"] < 0.5 else right_cls).append((it["cx"], cid, it["text"]))
        if left_cls and right_cls:
            left_cls.sort(); right_cls.sort()
            my_c = left_cls[0]; opp_c = right_cls[0]
            sig.append(f"my_class={my_c[2]}->{my_c[1]}")
            sig.append(f"opp_class={opp_c[2]}->{opp_c[1]}")
            out = {"phase": "match_intro", "my_turn": None, "first": None,
                    "my_class_id": int(my_c[1]), "opp_class_id": int(opp_c[1]),
                    "mulligan_cards": [], "conf": 0.9, "signals": sig, "button": None}
            if return_items:
                out["_ocr_items"] = items
            return out

    # ---- 3) battle（右侧回合圆钮检出且无换牌文本）----
    if button is not None:
        sig.append("turn_button=" + ("blue/my_turn" if button.get("my_turn") else "red/enemy_turn"))
        if "能量点" in joined or "结束" in joined or "回合" in joined:
            sig.append("battle_text")
        out = {"phase": "battle", "my_turn": bool(button.get("my_turn")), "first": None,
                "my_class_id": None, "opp_class_id": None,
                "mulligan_cards": [], "conf": 0.95,
                "signals": sig, "button": button}
        if return_items:
            out["_ocr_items"] = items
        return out

    # ---- 4) non_battle ----
    if "编辑牌组" in joined or "随从" in joined or "护符" in joined or "法术" in joined:
        sig.append("deck_editor_text")
    out = {"phase": "non_battle", "my_turn": None, "first": None,
            "my_class_id": None, "opp_class_id": None,
            "mulligan_cards": [], "conf": 0.8, "signals": sig, "button": None}
    if return_items:
        out["_ocr_items"] = items
    return out


if __name__ == "__main__":
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "samples", "eval_frames")
    names = ["初期回合.png", "终盘.png", "超进化回合.png", "宽屏对战界面.png", "窄屏界面.png",
             "换牌界面.png", "宽屏换牌.png", "开场信息.png", "宽屏卡组.png",
             "mumu_016_intro.png", "mumu_025_mulligan.png", "mumu_042_early.png",
             "mumu_078_crystal_amulet.png", "mumu_146_evolve_newunit.png", "mumu_170_hand8.png",
             "mumu_194_3amulets.png", "mumu_266_pp0_enemy.png"]
    for fn in names:
        bgr = cv2.imdecode(np.fromfile(os.path.join(src, fn), dtype=np.uint8), cv2.IMREAD_COLOR)
        clean, ctx = prepare_canvas(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        r = route_phase(clean, ctx)
        r2 = {k: v for k, v in r.items() if k != "button"}
        print(f"{fn[:22]:24s} {json.dumps(r2, ensure_ascii=False)}")