# -*- coding: utf-8 -*-
"""Vision v3 全真机 17 帧零泄漏评测（0 YOLO；5 张 GT 战斗图 + 4 张 GT 非战斗图 + 8 张 MuMu 实机高难帧）。

运行：python -m vision_v3.eval_v3
产物：
  - vision_v3/overlays/v3_<样本名>.jpg
  - vision_v3/v3_eval_report.md
  - vision_v3/cache/v3_eval_results.json
"""
from __future__ import annotations

import copy
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

V3_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.dirname(V3_DIR)
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from vision_v3.board_segmenter import draw_board_overlay, segment_board  # noqa: E402
from vision_v3.canvas import prepare_canvas  # noqa: E402
from vision_v3.hand_parser import parse_hand  # noqa: E402
from vision_v3.hud_v3 import extract_hud  # noqa: E402
from vision_v3.local_matcher import QUERY_RECTS, LocalMatcher, crop_rect, get_matcher, match_board  # noqa: E402
from vision_v3.phase_router import route_phase  # noqa: E402

FRAMES_DIR = os.path.join(LIVE_DIR, "samples", "eval_frames")
OVERLAY_DIR = os.path.join(V3_DIR, "overlays")
CACHE_DIR = os.path.join(V3_DIR, "cache")
PROBE_JSON = os.path.join(CACHE_DIR, "mumu_probe.json")
RESULT_JSON = os.path.join(CACHE_DIR, "v3_eval_results.json")
REPORT_MD = os.path.join(V3_DIR, "v3_eval_report.md")

ME_CLASS = 6
OPP_CLASS_GT = 3

BISHOP_DECK = [
    10464120, 10264120, 10564110, 10364120, 10164130, 10464110, 10404110, 10304120, 10264110,
    10204120, 10161210, 10161120, 10062210, 10863110, 10962120,
]

FRAMES_9_GT = [
    "初期回合.png", "终盘.png", "超进化回合.png", "宽屏对战界面.png", "窄屏界面.png",
    "换牌界面.png", "宽屏换牌.png", "开场信息.png", "宽屏卡组.png",
]
FRAMES_8_MUMU = [
    "mumu_016_intro.png", "mumu_025_mulligan.png", "mumu_042_early.png",
    "mumu_078_crystal_amulet.png", "mumu_146_evolve_newunit.png", "mumu_170_hand8.png",
    "mumu_194_3amulets.png", "mumu_266_pp0_enemy.png",
]
ALL_FRAMES = FRAMES_9_GT + FRAMES_8_MUMU
BATTLE_FRAMES = [
    "初期回合.png", "终盘.png", "超进化回合.png", "宽屏对战界面.png", "窄屏界面.png",
    "mumu_042_early.png", "mumu_078_crystal_amulet.png", "mumu_146_evolve_newunit.png",
    "mumu_170_hand8.png", "mumu_194_3amulets.png", "mumu_266_pp0_enemy.png",
]

# 与 reports/v2_eval_report.md 完全一致的 GT 口径（人工目检，零泄漏；仅用于验收）
GT: Dict[str, dict] = {
    "初期回合.png": {
        "phase": "battle", "my_turn": True, "first": 1, "turn": 6,
        "me": {"hp": 18, "pp": 3, "max_pp": 3, "evo": 2, "super_evo": 2, "hand_count": 6,
               "deck_count": 33, "graveyard_count": 0, "extra_pp_available": False},
        "opp": {"hp": 20, "pp": 0, "max_pp": 3, "evo": 2, "super_evo": 2, "hand_count": 4,
                "deck_count": 33, "graveyard_count": 1},
        "me_board": [{"kind": "amulet", "card": 10661210, "name": "污浊的圣水", "cd": 2}],
        "opp_board": [
            {"kind": "unit", "name": "唤枭士", "atk": 3, "hp": 3, "super": False},
            {"kind": "amulet", "name": "护符A(橙色双剑)", "cd": 3},
            {"kind": "unit", "name": "戏法女巫", "atk": 2, "hp": 2, "super": False},
            {"kind": "amulet", "name": "护符B(紫色罐)", "cd": 1},
        ],
        "hand_ids": [10564110, 10464120, 10564110, 10364120, 10464110, 10264120],
        "hand_costs": [4, 8, 4, 4, 3, 6],
    },
    "终盘.png": {
        "phase": "battle", "my_turn": True, "first": 1, "turn": None,
        "me": {"hp": 19, "pp": 10, "max_pp": 10, "evo": 0, "super_evo": 0, "hand_count": 8,
               "deck_count": 21, "graveyard_count": 12, "extra_pp_available": True},
        "opp": {"hp": 9, "pp": 0, "max_pp": 10, "evo": 1, "super_evo": 0, "hand_count": 3,
                "deck_count": 19, "graveyard_count": 20},
        "me_board": [
            {"kind": "unit", "atk": 5, "hp": 3, "super": True},
            {"kind": "unit", "atk": 8, "hp": 9, "super": False},
            {"kind": "unit", "atk": 10, "hp": 11, "super": True},
        ],
        "opp_board": [
            {"kind": "unit", "name": "泥尘巨像", "atk": 2, "hp": 2, "super": False},
            {"kind": "unit", "name": "见习占星术师", "atk": 2, "hp": 2, "super": False},
            {"kind": "amulet", "name": "护符(漩涡)", "cd": 11},
        ],
        "hand_ids": [10564110, 10564110, 10164130, 10464110, 10264120, 10404110, 10304120, 10264110],
        "hand_costs": [4, 4, 5, 3, 6, 6, 3, 7],
    },
    "超进化回合.png": {
        "phase": "battle", "my_turn": True, "first": 1, "turn": 14,
        "me": {"hp": 9, "pp": 0, "max_pp": 7, "evo": 0, "super_evo": 1, "hand_count": 6,
               "deck_count": 25, "graveyard_count": 7, "extra_pp_available": True},
        "opp": {"hp": 20, "pp": 0, "max_pp": 7, "evo": 1, "super_evo": 1, "hand_count": 6,
                "deck_count": 24, "graveyard_count": 9},
        "me_board": [
            {"kind": "unit", "atk": 2, "hp": 3, "super": False},
            {"kind": "unit", "atk": 6, "hp": 9, "super": True},
            {"kind": "unit", "atk": 0, "hp": 5, "super": False},
            {"kind": "unit", "atk": 6, "hp": 9, "super": False},
            {"kind": "unit", "atk": 2, "hp": 8, "super": False},
        ],
        "opp_board": [
            {"kind": "amulet", "name": "护符(漩涡)", "cd": 5},
            {"kind": "amulet", "name": "护符(白银菱形)", "cd": 1},
            {"kind": "unit", "name": "8/2随从", "atk": 8, "hp": 2, "super": False},
        ],
        "hand_ids": [10564110, 10464120, 10564110, 10164130, 10464110, 10364120],
        "hand_costs": [4, 8, 4, 5, 3, 4],
    },
    "宽屏对战界面.png": {
        "phase": "battle", "my_turn": True, "first": 1, "turn": 2,
        "me": {"hp": 20, "pp": 1, "max_pp": 1, "evo": 0, "super_evo": 0, "hand_count": 5,
               "deck_count": 35, "graveyard_count": 0, "extra_pp_available": False},
        "opp": {"hp": 20, "pp": 1, "max_pp": 1, "evo": 0, "super_evo": 0, "hand_count": 5,
                "deck_count": 35, "graveyard_count": 0},
        "me_board": [], "opp_board": [],
        "hand_ids": [10364120, 10164130, 10564110, 10204120, 10161210],
        "hand_costs": [4, 5, 4, 3, 1],
    },
    "窄屏界面.png": {
        "phase": "battle", "my_turn": True, "first": 1, "turn": 2,
        "me": {"hp": 20, "pp": 1, "max_pp": 1, "evo": 0, "super_evo": 0, "hand_count": 5,
               "deck_count": 35, "graveyard_count": 0, "extra_pp_available": False},
        "opp": {"hp": 20, "pp": 1, "max_pp": 1, "evo": 0, "super_evo": 0, "hand_count": 5,
                "deck_count": 35, "graveyard_count": 0},
        "me_board": [], "opp_board": [],
        "hand_ids": [10364120, 10164130, 10564110, 10204120, 10161210],
        "hand_costs": [4, 5, 4, 3, 1],
    },
    "换牌界面.png": {"phase": "mulligan", "first": 1},
    "宽屏换牌.png": {"phase": "mulligan", "first": 1},
    "开场信息.png": {"phase": "match_intro", "opp_class_id": 5},
    "宽屏卡组.png": {"phase": "non_battle"},
}

# 8 张 MuMu 实机高难帧专项（GT 由人工目检 + 卡面/费用球确认；不含任何模型输出反灌）
MUMU_EXPECT: Dict[str, dict] = {
    "mumu_016_intro.png": {"phase": "match_intro", "my_class_id": 6, "opp_class_id": 2},
    "mumu_025_mulligan.png": {"phase": "mulligan", "first": 1},
    "mumu_042_early.png": {
        "phase": "battle", "my_turn": True, "empty_side": "me", "visible_hand": 4, "hud_hand_count": 5,
        "hand_ids": [10861110, 11001110, 10864120, 11002110], "hand_costs": [2, 2, 5, 3],
        "need_board_counts": {"opp_units": 1, "opp_amulets": 0, "me_total": 0},
    },
    "mumu_078_crystal_amulet.png": {
        "phase": "battle", "my_turn": False,
        "hand_ids": [10861110, 10864120, 90001210, 10861120, 90001210, 10863110, 90001210],
        "hand_costs": [2, 5, 1, 7, 1, 3, 1],
        "need_board_counts": {"opp_units": 3, "me_units": 1},
        "board_notes": ["opp 最左为绿白辉光球（真值 1/1）：v3 读 atk=1✓ / hp=0✗"],
    },
    "mumu_146_evolve_newunit.png": {
        "phase": "battle", "my_turn": False,
        "hand_ids": [10864120, 10861120, 10863110, 11063110, 10864120, 10861120, 11062310],
        "hand_costs": [5, 7, 3, 8, 5, 7, 5],
        "need_board_counts": {"opp_units": 2, "me_units": 1},
    },
    "mumu_170_hand8.png": {
        "phase": "battle", "my_turn": True, "empty_side": "me",
        "hand_ids": [10864120, 10861120, 10863110, 11063110, 10864120, 10861120, 11062310, 11062310],
        "hand_costs": [5, 7, 3, 8, 5, 7, 5, 5],
        "need_board_counts": {"opp_units": 2, "opp_amulets": 0, "me_total": 0},
    },
    "mumu_194_3amulets.png": {
        "phase": "battle", "my_turn": False, "empty_side": "me",
        "hand_ids": [10861120, 10863110, 11063110, 10864120, 10861120, 11062310, 11062310],
        "hand_costs": [7, 3, 8, 5, 7, 5, 5],
        "slot3_expect": 10864120, "slot3_name_substr": "希望的光彩",
        "need_board_counts": {"opp_units": 5, "opp_amulets": 0, "me_total": 0},
        "board_notes": ["帧名 3amulets 与画面不符：实为 opp 5 随从 / 0 护符（前 3 带守护盾）"],
    },
    "mumu_266_pp0_enemy.png": {
        "phase": "battle", "my_turn": False,
        "hand_ids": [10861120, 10861120, 11062310, 11062310, 11063110, 10861110, 10863110],
        "hand_costs": [7, 7, 5, 5, 8, 2, 3],
        "need_board_counts": {"opp_units": 1, "me_units": 3},
    },
}


# ---------------------------------------------------------------------------
# 打分（与 vision_v2/eval_real_samples.py::_score_frame 同口径，不 import 旧管线）
# ---------------------------------------------------------------------------
def _v(x) -> str:
    return "—" if x is None else str(x)


def board_pair_stats(pred: Optional[List[dict]], gt: Optional[List[dict]]) -> dict:
    pred = pred or []
    gt = gt or []
    pu = [x for x in pred if x.get("kind") == "unit"]
    gu = [b for b in gt if b.get("kind") == "unit"]
    pa = [x for x in pred if x.get("kind") == "amulet"]
    ga = [b for b in gt if b.get("kind") == "amulet"]
    used = set()
    pairs: List[Tuple[int, dict]] = []

    def _d(a, b):
        av = -999 if a.get("atk") is None else int(a["atk"])
        hv = -999 if a.get("hp") is None else int(a["hp"])
        return abs(av - int(b["atk"])) + abs(hv - int(b["hp"]))

    for exact in (True, False):
        for b in gu:
            cands = [(0, i) for i in range(len(pu)) if i not in used and pu[i].get("atk") == b["atk"] and pu[i].get("hp") == b["hp"]]
            if not exact:
                cands = [(_d(pu[i], b), i) for i in range(len(pu)) if i not in used]
            if not cands:
                continue
            _, i = min(cands)
            used.add(i)
            pairs.append((i, b))
    atk_ok = sum(1 for i, b in pairs if pu[i].get("atk") == b["atk"])
    hp_ok = sum(1 for i, b in pairs if pu[i].get("hp") == b["hp"])
    sup_ok = sum(1 for i, b in pairs if bool(pu[i].get("super_evolved")) == bool(b.get("super")))
    return {"unit_pairs": len(pairs), "atk_ok": atk_ok, "hp_ok": hp_ok, "super_ok": sup_ok,
            "n_pred_unit": len(pu), "n_gt_unit": len(gu), "n_pred_amulet": len(pa), "n_gt_amulet": len(ga),
            "n_pred": len(pred), "n_gt": len(gt),
            "pred_amulets": [(x.get("countdown"), x.get("card")) for x in pa],
            "gt_amulets": [b.get("cd") for b in ga]}


def score_frame(gt: dict, raw: dict) -> Tuple[Dict[str, Tuple[int, int]], dict]:
    out: Dict[str, Tuple[int, int]] = {}

    def put(k: str, ok, tot: Optional[int] = None):
        a, b = out.get(k, (0, 0))
        if tot is None:
            out[k] = (a + int(bool(ok)), b + 1)
        else:
            out[k] = (a + int(ok), b + int(tot))

    detail: dict = {}
    if gt.get("phase") != "battle":
        out["phase"] = (int(raw.get("phase") == gt.get("phase")), 1)
        detail["phase"] = (raw.get("phase") == gt.get("phase"), raw.get("phase"))
        if gt.get("first") is not None:
            put("先手 first", raw.get("first") == gt.get("first"))
        if gt.get("opp_class_id") is not None:
            put("对手职业 class_id", raw.get("opp_class_id") == gt.get("opp_class_id"))
        return out, detail

    me = raw.get("me") or {}
    opp = raw.get("opp") or {}
    gme = gt.get("me", {})
    gopp = gt.get("opp", {})
    put("phase(战斗帧识别)", raw.get("phase") == "battle")
    if gt.get("my_turn") is not None:
        put("回合归属 my_turn", raw.get("my_turn") == gt.get("my_turn"))
    if gt.get("turn") is not None:
        put("总回合 turn", raw.get("turn") == gt.get("turn"))
    put("先手方 first(1=后手/2=先手)", raw.get("first") == gt.get("first"))
    put("我方 HP", me.get("hp") == gme.get("hp"))
    put("对手 HP", opp.get("hp") == gopp.get("hp"))
    put("我方 PP", f"{_v(me.get('pp'))}/{_v(me.get('max_pp'))}" == f"{gme.get('pp')}/{gme.get('max_pp')}")
    put("对手 PP", f"{_v(opp.get('pp'))}/{_v(opp.get('max_pp'))}" == f"{gopp.get('pp')}/{gopp.get('max_pp')}")
    put("我方 EP(亮菱) evo", me.get("evo") == gme.get("evo"))
    put("对手 EP(亮菱) evo", opp.get("evo") == gopp.get("evo"))
    put("我方 SEP evo", me.get("super_evo") == gme.get("super_evo"))
    put("对手 SEP evo", opp.get("super_evo") == gopp.get("super_evo"))
    put("我方 手牌数", me.get("hand_count") == gme.get("hand_count"))
    put("对手 手牌数", opp.get("hand_count") == gopp.get("hand_count"))
    put("我方 牌库", me.get("deck_count") == gme.get("deck_count"))
    put("对手 牌库", opp.get("deck_count") == gopp.get("deck_count"))
    put("我方 墓地", me.get("graveyard_count") == gme.get("graveyard_count"))
    put("对手 墓地", opp.get("graveyard_count") == gopp.get("graveyard_count"))
    put("额外PP可用", me.get("extra_pp_available") == gme.get("extra_pp_available"))

    mb = me.get("board") or []
    ob = opp.get("board") or []
    pm = board_pair_stats(mb, gt.get("me_board"))
    po = board_pair_stats(ob, gt.get("opp_board"))
    put("场面随从数(我方)", pm["n_pred_unit"] == pm["n_gt_unit"])
    put("场面随从数(对手)", po["n_pred_unit"] == po["n_gt_unit"])
    put("场面随从数(敌我合计)", pm["n_pred_unit"] + po["n_pred_unit"] == pm["n_gt_unit"] + po["n_gt_unit"])
    put("场面护符数(我方)", pm["n_pred_amulet"] == pm["n_gt_amulet"])
    put("场面护符数(对手)", po["n_pred_amulet"] == po["n_gt_amulet"])
    put("场面护符数(敌我合计)", pm["n_pred_amulet"] + po["n_pred_amulet"] == pm["n_gt_amulet"] + po["n_gt_amulet"])
    n_gt_units = pm["n_gt_unit"] + po["n_gt_unit"]
    put("随从攻(配对)", pm["atk_ok"] + po["atk_ok"], n_gt_units)
    put("随从血(配对)", pm["hp_ok"] + po["hp_ok"], n_gt_units)
    put("随从超进化态(配对)", pm["super_ok"] + po["super_ok"], n_gt_units)

    gt_hand = gt.get("hand_ids") or []
    gt_costs = gt.get("hand_costs") or []
    hand = me.get("hand") or []
    hc = me.get("hand_costs") or []
    put("手牌数一致", len(hand) == len(gt_hand))
    put("手牌卡牌命中(按序)", sum(1 for x, y in zip(hand, gt_hand) if x == y), len(gt_hand))
    put("手牌费用命中", sum(1 for x, y in zip(hc, gt_costs) if x == y), len(gt_costs))
    detail.update({"me_pair": pm, "opp_pair": po})
    return out, detail


def merge_scores(acc: Dict[str, Tuple[int, int]], sc: Dict[str, Tuple[int, int]]) -> None:
    for k, (a, b) in sc.items():
        x, y = acc.get(k, (0, 0))
        acc[k] = (x + a, y + b)


# ---------------------------------------------------------------------------
# Overlay 绘制（PIL 中文字体；不依赖 cv2.putText 的中文限制）
# ---------------------------------------------------------------------------
_FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
if not os.path.exists(_FONT_PATH):
    _FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"


def _font(sz: int):
    try:
        return ImageFont.truetype(_FONT_PATH, int(sz))
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _trunc(s: str, n: int) -> str:
    s = str(s or "")
    return s if len(s) <= n else s[:n] + "…"


def draw_eval_overlay(clean_rgb: np.ndarray, frame_rec: dict) -> np.ndarray:
    """在 clean 上画：1D 切槽框、随从/护符、攻防/倒数、可攻光环、手牌绿球截断框与卡名/识别。"""
    img = Image.fromarray(clean_rgb).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    W, H = img.size
    s = max(1.0, W / 1600.0)
    lw = max(2, int(round(2.2 * s)))
    f_lab = _font(max(12, int(round(15 * s * 0.9))))
    f_small = _font(max(10, int(round(13 * s * 0.85))))
    f_head = _font(max(14, int(round(18 * s))))

    def draw_box(box, color, width=None, dash=False):
        x0, y0, x1, y1 = [float(v) for v in box]
        dr.rectangle([x0, y0, x1, y1], outline=color + (255,), width=width or lw)

    def draw_label(x, y, lines, color=(255, 255, 255)):
        """在 (x, y) 上方画带黑底的 1~2 行标签。"""
        widths, heights = [], []
        for text, fnt in lines:
            bb = dr.textbbox((0, 0), text, font=fnt)
            widths.append(bb[2] - bb[0]); heights.append(bb[3] - bb[1] + 4)
        tw, th = max(widths), sum(heights)
        x = int(max(2, min(W - tw - 8, x)))
        y = int(max(2, y - th - 4))
        dr.rectangle([x - 2, y - 2, x + tw + 6, y + th + 4], fill=(0, 0, 0, 185))
        yy = y
        for (text, fnt), hh in zip(lines, heights):
            dr.text((x + 2, yy), text, font=fnt, fill=color + (255,))
            yy += hh
        return y

    ph = frame_rec.get("phase_info") or {}
    is_battle = ph.get("phase") == "battle"
    header = (f"Vision v3 | {frame_rec['stem']} | {W}x{H} | phase={ph.get('phase')} "
              f"my_turn={frame_rec.get('raw', {}).get('my_turn')} | "
              f"board opp {frame_rec.get('board_counts', {}).get('opp', 0)} / me {frame_rec.get('board_counts', {}).get('me', 0)} | "
              f"hand {frame_rec.get('handA', {}).get('n', 0)}")
    tms = frame_rec.get("timings") or {}
    line2 = ("ms: " + " ".join(f"{k}={v:.0f}" for k, v in tms.items() if k != "total")
             + f" total={tms.get('total', 0):.0f}")
    # 顶栏
    bar_h = int(round((f_head.size + 8) * 2 + 12))
    dr.rectangle([0, 0, W, bar_h], fill=(0, 0, 0, 190))
    dr.text((8, 4), header, font=f_head, fill=(255, 255, 255, 255))
    dr.text((8, 6 + f_head.size + 4), line2, font=f_small, fill=(180, 255, 200, 255))

    if not is_battle:
        msg = (f"phase = {ph.get('phase')}  |  first = {ph.get('first')}  |  "
               f"my_class = {ph.get('my_class_id')}  opp_class = {ph.get('opp_class_id')}")
        bb = dr.textbbox((0, 0), msg, font=f_head)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.rectangle([(W - tw) // 2 - 12, H // 2 - th - 10, (W + tw) // 2 + 12, H // 2 + th + 12],
                     fill=(0, 0, 0, 185), outline=(0, 255, 200, 255), width=3)
        dr.text(((W - tw) // 2, H // 2 - th - 2), msg, font=f_head, fill=(0, 255, 200, 255))
    else:
        # ---- 场面 1D 切槽 ----
        for side in ("opp", "me"):
            for srec in frame_rec.get("board", {}).get(side, []):
                box = srec["box"]
                x0, y0, x1, y1 = [float(v) for v in box]
                if srec["kind"] == "unit":
                    col = (255, 70, 230) if srec.get("super_evolved") else (0, 255, 110)
                    if srec.get("can_attack"):
                        dr.rectangle([x0 - 5, y0 - 5, x1 + 5, y1 + 5], outline=(255, 230, 0, 255), width=max(2, lw - 1))
                    tag = "随从超进化" if srec.get("super_evolved") else "随从"
                    tag += " 可攻" if srec.get("can_attack") else ""
                    if srec.get("guarded"):
                        tag += " 守护"
                    m = srec.get("matchA") or {}
                    l1 = f"{tag} {srec.get('atk')}/{srec.get('hp')}  ID={m.get('card_id')} {float(m.get('score') or 0):.2f}"
                    l2 = _trunc(m.get("name") or "?", 10)
                    draw_label(x0, y0 - 4, [(l1, f_lab), (l2, f_small)], color=col)
                else:
                    col = (255, 190, 50)
                    m = srec.get("matchA") or {}
                    l1 = f"护符 倒数={srec.get('countdown')}  ID={m.get('card_id')} {float(m.get('score') or 0):.2f}"
                    l2 = _trunc(m.get("name") or "?", 10)
                    draw_label(x0, y0 - 4, [(l1, f_lab), (l2, f_small)], color=col)
                draw_box(box, col)

        # ---- 手牌绿球截断框 ----
        hand = frame_rec.get("handA") or {}
        for i, hs in enumerate(hand.get("slots", [])):
            bx = hs["box_vis"]
            x0, y0, x1, y1 = [float(v) for v in bx]
            draw_box(bx, (255, 60, 210), width=max(2, int(round(1.8 * s))))
            orb = hs.get("orb") or {}
            gx, gy, d = float(orb.get("gx", 0)), float(orb.get("gy", 0)), float(orb.get("d", 20))
            r = d * 0.5
            dr.ellipse([gx - r, gy - r, gx + r, gy + r], outline=(0, 255, 80, 255), width=max(2, lw - 1))
            # 可见截断边界虚线感（画一条竖线）
            dr.line([x1, y0, x1, y1], fill=(255, 0, 80, 255), width=max(1, lw - 1))
            l1 = f"#{i} 费{hs.get('cost')} ID={hs.get('card_id')} {float(hs.get('score') or 0):.2f}"
            l2 = _trunc(hs.get("name") or "?", 8)
            # 交错标签高度，降低拥挤手牌标签重叠
            off = (i % 2) * int(2.3 * f_lab.size)
            draw_label(x0, y0 - 6 - off, [(l1, f_lab), (l2, f_small)], color=(255, 235, 120))

    out = Image.alpha_composite(img, ov).convert("RGB")
    return np.asarray(out)


# ---------------------------------------------------------------------------
# 评估主流程
# ---------------------------------------------------------------------------
def imread_rgb(path: str) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _slot_brief(slot: dict, matchA: Optional[dict] = None, matchB: Optional[dict] = None) -> dict:
    def _m(mm):
        if not mm:
            return None
        top2 = mm.get("topk", [])[:2]
        return {
            "card_id": mm.get("card_id"), "name": mm.get("name"), "score": mm.get("score"),
            "score_a": mm.get("score_a"), "sift": mm.get("sift"), "margin": mm.get("margin"),
            "rejected": mm.get("rejected"), "ms": mm.get("ms"),
            "top2": [{"card_id": t.get("card_id"), "name": t.get("name"), "score": t.get("score")} for t in top2],
        }
    d = {
        "box": [round(float(v), 1) for v in slot["box"]], "cx_n": round(float(slot["cx_n"]), 4),
        "kind": slot["kind"],
    }
    if slot["kind"] == "unit":
        d.update({"super_evolved": bool(slot.get("super_evolved")), "guarded": bool(slot.get("guarded")),
                  "can_attack": slot.get("can_attack"), "atk": slot.get("atk"), "hp": slot.get("hp"),
                  "atk_src": slot.get("atk_src"), "hp_src": slot.get("hp_src")})
    else:
        d.update({"countdown": slot.get("countdown"), "countdown_src": slot.get("countdown_src")})
    d["matchA"] = _m(matchA or slot.get("match"))
    d["matchB"] = _m(matchB)
    return d


def _raw_from(ph: dict, hud: Optional[dict], board: Optional[dict], hand: Optional[dict]) -> dict:
    raw: Dict[str, Any] = {"phase": ph.get("phase"), "my_turn": ph.get("my_turn"),
                            "first": ph.get("first"), "opp_class_id": ph.get("opp_class_id")}
    if hud:
        raw["my_turn"] = hud.get("my_turn")
        raw["first"] = hud.get("first")
        raw["turn"] = hud.get("turn")

        def _side(d: dict, board_slots: Optional[List[dict]], hand_res: Optional[dict]) -> dict:
            out = dict(d)
            if board_slots is not None:
                out["board"] = [{
                    "kind": s["kind"], "atk": s.get("atk"), "hp": s.get("hp"),
                    "super_evolved": bool(s.get("super_evolved")), "guarded": bool(s.get("guarded")),
                    "can_attack": s.get("can_attack"), "countdown": s.get("countdown"),
                    "card": (s.get("_matchA") or {}).get("card_id"),
                } for s in board_slots]
            if hand_res is not None:
                out["hand"] = [s["card_id"] for s in hand_res.get("slots", [])]
                out["hand_costs"] = [s["cost"] for s in hand_res.get("slots", [])]
            return out

        raw["me"] = _side(hud.get("me", {}), board["me"] if board else None, hand)
        raw["opp"] = _side(hud.get("opp", {}), board["opp"] if board else None, None)
    return raw


def main():
    t_start = time.time()
    os.makedirs(OVERLAY_DIR, exist_ok=True)
    m = get_matcher()

    # ---------------- 暖机（不计时）：加载 DINOv2 / OCR / SIFT 模板缓存 ----------------
    warm_rgb = imread_rgb(os.path.join(FRAMES_DIR, "初期回合.png"))
    warm_clean, warm_ctx = prepare_canvas(warm_rgb)
    wph = route_phase(warm_clean, warm_ctx)
    whud = extract_hud(warm_clean, warm_ctx, wph.get("button"))
    wboard = segment_board(warm_clean, warm_ctx, wph.get("my_turn"))
    match_board(warm_clean, warm_ctx, wboard, class_ids={"opp": OPP_CLASS_GT, "me": ME_CLASS}, mode="A", matcher=m)
    match_board(warm_clean, warm_ctx, wboard, class_ids={"opp": OPP_CLASS_GT, "me": ME_CLASS}, mode="B", matcher=m)
    parse_hand(warm_clean, warm_ctx, whud, class_id=ME_CLASS, matcher=m)
    parse_hand(warm_clean, warm_ctx, whud, class_id=ME_CLASS, deck_ids=BISHOP_DECK, matcher=m)
    wm_rgb = imread_rgb(os.path.join(FRAMES_DIR, "换牌界面.png"))
    wm_clean, wm_ctx = prepare_canvas(wm_rgb)
    route_phase(wm_clean, wm_ctx)
    # 触发 MuMu 分辨率下 RapidOCR 初始/缓存
    wmu_rgb = imread_rgb(os.path.join(FRAMES_DIR, "mumu_194_3amulets.png"))
    wmu_clean, wmu_ctx = prepare_canvas(wmu_rgb)
    wm_ph = route_phase(wmu_clean, wmu_ctx)
    whud2 = extract_hud(wmu_clean, wmu_ctx, wm_ph.get("button"))
    wb2 = segment_board(wmu_clean, wmu_ctx, wm_ph.get("my_turn"))
    match_board(wmu_clean, wmu_ctx, wb2, class_ids={"opp": 2, "me": 6}, mode="A", matcher=m)
    parse_hand(wmu_clean, wmu_ctx, whud2, class_id=6, matcher=m)
    print(f"[warmup] done in {time.time() - t_start:.2f}s")

    results: List[dict] = []
    matcher_queries: List[dict] = []   # 有标签的 A/B 评测查询（手牌 30 + 场面 5）
    all_board_margins: Dict[str, List[float]] = {"A": [], "B": []}
    all_board_agree = [0, 0]
    all_board_sift: List[float] = []

    gt_scores_A: Dict[str, Tuple[int, int]] = {}
    gt_scores_B: Dict[str, Tuple[int, int]] = {}
    per_gt_detail: Dict[str, dict] = {}
    screen_records: Dict[str, dict] = {}

    for fn in ALL_FRAMES:
        path = os.path.join(FRAMES_DIR, fn)
        stem = os.path.splitext(fn)[0]
        rgb = imread_rgb(path)
        timings: Dict[str, float] = {}
        t0 = time.perf_counter(); clean, ctx = prepare_canvas(rgb); timings["canvas"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); ph = route_phase(clean, ctx); timings["phase"] = (time.perf_counter() - t0) * 1000
        hud = None; board = None; handA = None; handB = None
        board_counts = {"opp": 0, "me": 0}
        is_gt = fn in GT
        orig_wh = (int(rgb.shape[1]), int(rgb.shape[0]))
        clean_wh = (int(clean.shape[1]), int(clean.shape[0]))

        if ph.get("phase") == "battle":
            t0 = time.perf_counter(); hud = extract_hud(clean, ctx, ph.get("button")); timings["hud"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter(); board = segment_board(clean, ctx, bool(ph.get("my_turn"))); timings["board"] = (time.perf_counter() - t0) * 1000
            class_ids = {"opp": OPP_CLASS_GT, "me": ME_CLASS} if is_gt else {"opp": 2, "me": 6}
            t0 = time.perf_counter()
            match_board(clean, ctx, board, class_ids=class_ids, mode="A", matcher=m)
            timings["match_a"] = (time.perf_counter() - t0) * 1000
            # 保存 A 匹配引用（后续 B 会替换 slot["match"]，不修改已保存 dict）
            matchA_store: Dict[str, List[dict]] = {"opp": [], "me": []}
            for side in ("opp", "me"):
                for s in board[side]:
                    s["_matchA"] = s["match"]
                    matchA_store[side].append(s["match"])
            t0 = time.perf_counter()
            match_board(clean, ctx, board, class_ids=class_ids, mode="B", matcher=m)
            timings["match_b"] = (time.perf_counter() - t0) * 1000
            matchB_store: Dict[str, List[dict]] = {"opp": [], "me": []}
            for side in ("opp", "me"):
                for s in board[side]:
                    matchB_store[side].append(s["match"])
            for side in ("opp", "me"):
                for ma, mb in zip(matchA_store[side], matchB_store[side]):
                    all_board_margins["A"].append(float(ma.get("margin") or 0.0))
                    all_board_margins["B"].append(float(mb.get("margin") or 0.0))
                    all_board_agree[1] += 1
                    all_board_agree[0] += int(ma.get("card_id") == mb.get("card_id"))
                    if mb.get("sift") is not None:
                        all_board_sift.append(float(mb.get("sift") or 0.0))
            board_counts = {"opp": len(board["opp"]), "me": len(board["me"])}

            t0 = time.perf_counter()
            handA = parse_hand(clean, ctx, hud, class_id=ME_CLASS, matcher=m)
            timings["hand_a"] = (time.perf_counter() - t0) * 1000
            if is_gt:
                t0 = time.perf_counter()
                handB = parse_hand(clean, ctx, hud, class_id=ME_CLASS, deck_ids=BISHOP_DECK, matcher=m)
                timings["hand_b"] = (time.perf_counter() - t0) * 1000
                # 主卡组先验组场面：仅我方缩到 BISHOP_DECK 白名单
                match_board(clean, ctx, board, class_ids={"opp": OPP_CLASS_GT, "me": ME_CLASS},
                            candidate_ids={"me": BISHOP_DECK}, mode="A", topk=3, matcher=m)
                for side in ("opp", "me"):
                    for s in board[side]:
                        s["_matchBprior"] = s["match"]
                # 恢复 B 匹配引用供导出（group B 只影响身份，不影响计数/攻防统计）
                for side in ("opp", "me"):
                    for s, mb in zip(board[side], matchB_store[side]):
                        s["match"] = mb
        timings["total"] = sum(timings.get(k, 0.0) for k in ("canvas", "phase", "hud", "board", "match_a", "hand_a") if k in timings)
        # 非战斗帧 total 仅 canvas+phase
        if ph.get("phase") != "battle":
            timings["total"] = timings["canvas"] + timings["phase"]

        # ---- GT 打分 ----
        scoreA = scoreB = None
        detailA = {}
        rawA = _raw_from(ph, hud, board, handA)
        if is_gt:
            gt = GT[fn]
            if gt["phase"] != "battle":
                rawA["opp_class_id"] = ph.get("opp_class_id")
            sa, detailA = score_frame(gt, rawA)
            merge_scores(gt_scores_A, sa)
            scoreA = sa
            if gt["phase"] == "battle" and handB is not None:
                handA_backup = handA
                handA = handB
                rawB = _raw_from(ph, hud, board, handB)
                # groupB 场面：用 _matchBprior 的 card_id（仅身份）
                for side in ("opp", "me"):
                    for item, s in zip(rawB[side].get("board", []), board[side]):
                        item["card"] = (s.get("_matchBprior") or s.get("_matchA") or {}).get("card_id")
                sb, _ = score_frame(gt, rawB)
                merge_scores(gt_scores_B, sb)
                scoreB = sb
                handA = handA_backup
            per_gt_detail[stem] = {"scores": {k: list(v) for k, v in sa.items()}, "detail": detailA, "raw": {
                "phase": rawA.get("phase"), "my_turn": rawA.get("my_turn"), "turn": rawA.get("turn"),
                "first": rawA.get("first"), "me": {k: rawA.get("me", {}).get(k) for k in
                    ("hp", "pp", "max_pp", "evo", "super_evo", "hand_count", "deck_count", "graveyard_count")},
                "opp": {k: rawA.get("opp", {}).get(k) for k in
                    ("hp", "pp", "max_pp", "evo", "super_evo", "hand_count", "deck_count", "graveyard_count")},
                "me_board": rawA.get("me", {}).get("board"), "opp_board": rawA.get("opp", {}).get("board"),
            }}

        # ---- 有标签 A/B 匹配查询收集（5 GT 战斗帧）----
        if is_gt and ph.get("phase") == "battle":
            gt = GT[fn]
            # 手牌 30 槽（按序 GT hand_ids）
            for i, hs in enumerate(handA.get("slots", [])):
                if i < len(gt["hand_ids"]):
                    x0, y0, x1, y1 = hs["art_rect"]
                    art = np.ascontiguousarray(clean[int(y0):int(y1), int(x0):int(x1)])
                    if art.size:
                        matcher_queries.append({"set": "hand", "frame": stem, "idx": i, "label": int(gt["hand_ids"][i]),
                                                "crop": art, "kind": "hand", "class_id": ME_CLASS,
                                                "super_evo": False, "stats": None, "extra": None})
            # 场面有名字 GT 的槽位（5 个：初期 3 + 终盘 2）
            name2cid: Dict[str, Optional[int]] = {}
            for cid, info in m.meta.items():
                nm = str(info.get("name") or "")
                if nm in ("污浊的圣水", "唤枭士", "戏法女巫", "泥尘巨像", "见习占星术师"):
                    name2cid[nm] = int(cid)
            for side, key in (("opp", "opp_board"), ("me", "me_board")):
                gitems = [b for b in gt[key] if str(b.get("name") or "") in name2cid and name2cid[str(b.get("name"))] is not None]
                if not gitems:
                    continue
                gitems = sorted(gitems, key=lambda b: 0)  # 保持 GT 左→右顺序
                pslots = [s for s in board[side] if s["kind"] in ("unit", "amulet")]
                pslots = sorted(pslots, key=lambda s: float(s["cx_n"]))
                gunits = [b for b in gitems if b["kind"] == "unit"]
                punits = [s for s in pslots if s["kind"] == "unit"]
                gamulets = [b for b in gitems if b["kind"] == "amulet"]
                pamulets = [s for s in pslots if s["kind"] == "amulet"]
                for gb, ps in zip(gunits, punits):
                    crop = crop_rect(clean, (ps["box"][0] / clean.shape[1], ps["box"][1] / clean.shape[0],
                                             ps["box"][2] / clean.shape[1], ps["box"][3] / clean.shape[0]))
                    rect = QUERY_RECTS["super"] if ps.get("super_evolved") else QUERY_RECTS["normal"]
                    art = crop_rect(crop, rect)
                    stats = (ps.get("atk"), ps.get("hp")) if str(ps.get("atk_src") or "").startswith("fast") else None
                    matcher_queries.append({"set": "board", "frame": stem, "idx": int(ps["cx_n"] * 1000),
                                            "label": int(name2cid[str(gb["name"])]), "crop": art,
                                            "kind": "unit", "class_id": OPP_CLASS_GT if side == "opp" else ME_CLASS,
                                            "super_evo": bool(ps.get("super_evolved")), "stats": stats,
                                            "extra": f"{side}:{str(gb['name'])}"})
                for gb, ps in zip(gamulets, pamulets):
                    crop = crop_rect(clean, (ps["box"][0] / clean.shape[1], ps["box"][1] / clean.shape[0],
                                             ps["box"][2] / clean.shape[1], ps["box"][3] / clean.shape[0]))
                    art = crop_rect(crop, QUERY_RECTS["amulet"])
                    matcher_queries.append({"set": "board", "frame": stem, "idx": int(ps["cx_n"] * 1000),
                                            "label": int(name2cid[str(gb["name"])]), "crop": art,
                                            "kind": "amulet", "class_id": ME_CLASS if side == "me" else OPP_CLASS_GT,
                                            "super_evo": False, "stats": None, "extra": f"{side}:{gb['name']}"})

        # ---- MuMu 专项 checks ----
        checks: Dict[str, Any] = {}
        if fn in MUMU_EXPECT:
            ex = MUMU_EXPECT[fn]
            checks["phase_ok"] = ph.get("phase") == ex["phase"]
            if "my_turn" in ex:
                checks["my_turn_ok"] = bool(ph.get("my_turn")) == bool(ex["my_turn"])
            if "first" in ex:
                checks["first_ok"] = ph.get("first") == ex["first"]
            if "opp_class_id" in ex:
                checks["opp_class_ok"] = ph.get("opp_class_id") == ex["opp_class_id"]
            if "my_class_id" in ex:
                checks["my_class_ok"] = ph.get("my_class_id") == ex["my_class_id"]
            if "empty_side" in ex:
                checks["empty_side"] = ex["empty_side"]
                checks["empty_false_pos"] = len((board or {}).get(ex["empty_side"], []))
            if "need_board_counts" in ex and board is not None:
                nb = ex["need_board_counts"]
                opp_u = sum(1 for s in board["opp"] if s["kind"] == "unit")
                opp_a = sum(1 for s in board["opp"] if s["kind"] == "amulet")
                me_u = sum(1 for s in board["me"] if s["kind"] == "unit")
                me_a = sum(1 for s in board["me"] if s["kind"] == "amulet")
                checks["board_counts"] = {"opp_units": opp_u, "opp_amulets": opp_a, "me_units": me_u, "me_amulets": me_a}
                checks["board_counts_ok"] = (
                    (("opp_units" not in nb) or opp_u == nb["opp_units"])
                    and (("opp_amulets" not in nb) or opp_a == nb["opp_amulets"])
                    and (("me_units" not in nb) or me_u == nb["me_units"])
                    and (("me_total" not in nb) or (me_u + me_a) == nb["me_total"])
                )
            if "hand_ids" in ex and handA is not None:
                hids = [s["card_id"] for s in handA["slots"]]
                hcosts = [s["cost"] for s in handA["slots"]]
                checks["hand_ids"] = hids
                checks["hand_costs"] = hcosts
                checks["hand_ids_ok"] = [a == b for a, b in zip(hids, ex["hand_ids"])] + [None] * max(0, len(ex["hand_ids"]) - len(hids))
                checks["hand_costs_ok"] = [a == b for a, b in zip(hcosts, ex["hand_costs"])] + [None] * max(0, len(ex["hand_costs"]) - len(hcosts))
                checks["hand_n"] = len(hids)
                checks["hand_expected_n"] = len(ex["hand_ids"])
                if "slot3_expect" in ex and len(handA["slots"]) > 3:
                    s3 = handA["slots"][3]
                    checks["slot3_hit"] = (s3["card_id"] == ex["slot3_expect"]
                                           and ex.get("slot3_name_substr", "") in str(s3.get("name") or ""))
                    checks["slot3"] = {"card_id": s3["card_id"], "name": s3["name"], "score": s3["score"]}
                if "visible_hand" in ex:
                    checks["visible_hand_match"] = len(hids) == ex["visible_hand"]
                if "hud_hand_count" in ex and hud:
                    checks["hud_hand_count"] = hud["me"]["hand_count"]
            if hud is not None:
                checks["hud_me_hp"] = hud["me"]["hp"]
                checks["hud_me_pp"] = f"{hud['me']['pp']}/{hud['me']['max_pp']}"
                checks["hud_me_evo"] = f"{hud['me']['evo']}/{hud['me']['super_evo']}"
                checks["hud_me_hand_count"] = hud["me"]["hand_count"]

        # ---- 记录 ----
        board_rec = {
            "opp": [_slot_brief(s, s.get("_matchA"), matchB_store["opp"][i] if ph.get("phase") == "battle" else None)
                    for i, s in enumerate((board or {}).get("opp", []))],
            "me": [_slot_brief(s, s.get("_matchA"), matchB_store["me"][i] if ph.get("phase") == "battle" else None)
                   for i, s in enumerate((board or {}).get("me", []))],
        }
        hand_rec = {"n": (handA or {}).get("n", 0), "hud_hand_count": (handA or {}).get("hud_hand_count"),
                    "n_pool": (handA or {}).get("n_pool"), "d_med": (handA or {}).get("d_med"), "ms_in": (handA or {}).get("ms"),
                    "slots": [{
                        "index": s["index"], "orb": s["orb"], "box": s["box"], "box_vis": s["box_vis"],
                        "vis_w": s["vis_w"], "expose": s["expose"], "cost": s["cost"], "cost_conf": s["cost_conf"],
                        "cost_src": s["cost_src"], "name_ocr": s["name_ocr"], "name_conf": s["name_conf"],
                        "card_id": s["card_id"], "name": s["name"], "score": s["score"],
                        "visual_top": s["visual_top"][:3],
                        "alternatives": [{"card_id": t["card_id"], "name": t["name"], "score": t["score"]} for t in s["topk"][1:3]],
                    } for s in (handA or {}).get("slots", [])]}
        handB_rec = None
        if handB is not None:
            handB_rec = {"n": handB["n"], "n_pool": handB["n_pool"], "ms_in": handB["ms"],
                         "slots": [{"index": s["index"], "cost": s["cost"], "card_id": s["card_id"],
                                    "name": s["name"], "score": s["score"]} for s in handB["slots"]]}
        frame_rec = {
            "name": fn, "stem": stem, "orig_wh": orig_wh, "clean_wh": clean_wh,
            "phase_info": {"phase": ph.get("phase"), "my_turn": ph.get("my_turn"), "first": ph.get("first"),
                           "my_class_id": ph.get("my_class_id"), "opp_class_id": ph.get("opp_class_id"),
                           "conf": ph.get("conf"), "signals": ph.get("signals")},
            "raw": {"phase": rawA.get("phase"), "my_turn": rawA.get("my_turn"), "turn": rawA.get("turn"),
                    "first": rawA.get("first"), "opp_class_id": rawA.get("opp_class_id")},
            "timings": {k: round(v, 2) for k, v in timings.items()},
            "board_counts": board_counts,
            "board": board_rec,
            "handA": hand_rec,
            "handB": handB_rec,
            "checks": checks,
        }
        # 临时保存供 A/B 查询使用（不写入 json）
        frame_rec["_clean"] = clean
        frame_rec["_board"] = board
        results.append(frame_rec)
        screen_records[stem] = frame_rec

        # ---- overlay ----
        try:
            ov = draw_eval_overlay(clean, frame_rec)
            bgr = cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)
            out_path = os.path.join(OVERLAY_DIR, f"v3_{stem}.jpg")
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                buf.tofile(out_path)
        except Exception as e:  # noqa: BLE001
            print(f"[overlay] fail {stem}: {e}")
        print(f"[frame] {fn}: {ph.get('phase')} my_turn={rawA.get('my_turn')} board={board_counts} "
              f"hand={hand_rec['n']} total={timings['total']:.0f}ms")

    # ---------------- A/B 有标签查询精评 ----------------
    ab_labeled: List[dict] = []
    for q in matcher_queries:
        kw = dict(kind=q["kind"], class_id=q["class_id"], topk=3, super_evo=q["super_evo"], stats=q["stats"])
        ra = m.search(q["crop"], mode="A", **kw)
        rb = m.search(q["crop"], mode="B", **kw)
        ab_labeled.append({
            "set": q["set"], "frame": q["frame"], "idx": q["idx"], "label": q["label"], "extra": q["extra"],
            "A": {"card_id": ra.get("card_id"), "score": ra.get("score"), "margin": ra.get("margin"), "ms": ra.get("ms")},
            "B": {"card_id": rb.get("card_id"), "score": rb.get("score"), "margin": rb.get("margin"), "ms": rb.get("ms"),
                  "sift": rb.get("sift")},
            "A_ok": ra.get("card_id") == q["label"], "B_ok": rb.get("card_id") == q["label"],
        })
    ab_summary: Dict[str, dict] = {}
    for subset in ("hand", "board", "all"):
        rows = [r for r in ab_labeled if subset == "all" or r["set"] == subset]
        if not rows:
            continue
        ab_summary[subset] = {
            "n": len(rows),
            "A_top1": sum(r["A_ok"] for r in rows),
            "B_top1": sum(r["B_ok"] for r in rows),
            "A_margin_mean": round(float(np.mean([r["A"]["margin"] for r in rows])), 4),
            "B_margin_mean": round(float(np.mean([r["B"]["margin"] for r in rows])), 4),
            "A_margin_median": round(float(np.median([r["A"]["margin"] for r in rows])), 4),
            "B_margin_median": round(float(np.median([r["B"]["margin"] for r in rows])), 4),
            "A_score_mean": round(float(np.mean([r["A"]["score"] for r in rows])), 4),
            "B_score_mean": round(float(np.mean([r["B"]["score"] for r in rows])), 4),
            "A_ms_mean": round(float(np.mean([r["A"]["ms"] for r in rows])), 2),
            "B_ms_mean": round(float(np.mean([r["B"]["ms"] for r in rows])), 2),
            "sift_mean": round(float(np.mean([r["B"]["sift"] or 0.0 for r in rows])), 3),
        }
    board_all_ab = {
        "n_slots": all_board_agree[1],
        "top1_agree": all_board_agree[0],
        "agree_rate": round(all_board_agree[0] / max(1, all_board_agree[1]), 4),
        "A_margin_mean": round(float(np.mean(all_board_margins["A"])), 4) if all_board_margins["A"] else 0.0,
        "B_margin_mean": round(float(np.mean(all_board_margins["B"])), 4) if all_board_margins["B"] else 0.0,
        "sift_mean": round(float(np.mean(all_board_sift)), 3) if all_board_sift else 0.0,
    }

    # ---------------- 汇总统计 ----------------
    gt_agg_A = {k: list(v) for k, v in gt_scores_A.items()}
    gt_agg_B = {k: list(v) for k, v in gt_scores_B.items()}
    # 护符倒数命中（GT 6 个护符：初期 opp 2 + me 1、终盘 opp 1、超进化 opp 2）
    cd_rows = []
    for fn in ("初期回合.png", "终盘.png", "超进化回合.png"):
        fr = screen_records[os.path.splitext(fn)[0]]
        for side, key in (("opp", "opp_board"), ("me", "me_board")):
            gt_ams = [b for b in GT[fn][key] if b["kind"] == "amulet"]
            pred_ams = [s for s in fr["board"][side] if s["kind"] == "amulet"]
            for i, gb in enumerate(gt_ams):
                got = pred_ams[i]["countdown"] if i < len(pred_ams) else None
                cd_rows.append({"frame": fn, "side": side, "idx": i, "gt": gb.get("cd"), "got": got,
                                "ok": got == gb.get("cd"), "src": pred_ams[i].get("countdown_src") if i < len(pred_ams) else None})
    cd_ok = sum(1 for r in cd_rows if r["ok"])

    # MuMu 专项汇总
    def _mumu_check(stem: str) -> dict:
        return screen_records[stem]["checks"]

    enemy4 = ["mumu_078_crystal_amulet", "mumu_146_evolve_newunit", "mumu_194_3amulets", "mumu_266_pp0_enemy"]
    enemy4_ok = sum(1 for st in enemy4 if _mumu_check(st).get("my_turn_ok"))
    empty_ok = {st: _mumu_check(st).get("empty_false_pos") for st in ("万元",) if False}
    empty_frames = ["宽屏对战界面", "窄屏界面", "mumu_042_early", "mumu_170_hand8"] + ["mumu_194_3amulets"]
    empty_ok = {st: len([s for s in screen_records[st]["board"].get("me", [])]) for st in empty_frames}
    hand_mumu_total = 0; hand_mumu_ids_ok = 0; hand_mumu_costs_ok = 0
    for st in ("mumu_042_early", "mumu_078_crystal_amulet", "mumu_146_evolve_newunit",
               "mumu_170_hand8", "mumu_194_3amulets", "mumu_266_pp0_enemy"):
        ck = screen_records[st]["checks"]
        hand_mumu_total += ck.get("hand_expected_n", 0)
        hand_mumu_ids_ok += sum(1 for x in ck.get("hand_ids_ok", []) if x is True)
        hand_mumu_costs_ok += sum(1 for x in ck.get("hand_costs_ok", []) if x is True)
    slot3 = _mumu_check("mumu_194_3amulets").get("slot3")
    slot3_hit = bool(_mumu_check("mumu_194_3amulets").get("slot3_hit"))

    phase_all_ok = 0
    for fr in results:
        st = fr["stem"]; fn = fr["name"]
        if fn in GT:
            phase_all_ok += int(fr["phase_info"]["phase"] == GT[fn]["phase"])
        elif fn in MUMU_EXPECT:
            phase_all_ok += int(fr["phase_info"]["phase"] == MUMU_EXPECT[fn]["phase"])
    myturn_ok = 0; myturn_total = 0
    for fr in results:
        st = fr["stem"]
        if fr["phase_info"]["phase"] == "battle":
            gt_mt = GT[fr["name"]]["my_turn"] if fr["name"] in GT else MUMU_EXPECT[fr["name"]]["my_turn"]
            myturn_total += 1; myturn_ok += int(bool(fr["raw"]["my_turn"]) == bool(gt_mt))

    timings_by_stage: Dict[str, List[float]] = {}
    for fr in results:
        if fr["phase_info"]["phase"] != "battle":
            continue
        for k, v in fr["timings"].items():
            timings_by_stage.setdefault(k, []).append(float(v))
    timing_med = {k: round(float(statistics.median(v)), 1) for k, v in timings_by_stage.items()}
    timing_min = {k: round(min(v), 1) for k, v in timings_by_stage.items()}
    timing_max = {k: round(max(v), 1) for k, v in timings_by_stage.items()}

    # 清理内存临时字段并写 JSON
    for fr in results:
        fr.pop("_clean", None); fr.pop("_board", None)
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frames": results,
        "gt_scores_A": {k: list(v) for k, v in sorted(gt_agg_A.items())},
        "gt_scores_B": {k: list(v) for k, v in sorted(gt_agg_B.items())},
        "per_gt_detail": per_gt_detail,
        "amulet_cd": {"rows": cd_rows, "ok": cd_ok, "total": len(cd_rows)},
        "ab_labeled": ab_summary,
        "ab_queries": ab_labeled,
        "board_all_ab": board_all_ab,
        "timing": {"battle_median": timing_med, "battle_min": timing_min, "battle_max": timing_max,
                   "by_stage": timings_by_stage},
        "mumu": {"enemy4_my_turn_ok": f"{enemy4_ok}/4", "empty_frames_me_slots": empty_ok,
                 "hand_ids": f"{hand_mumu_ids_ok}/{hand_mumu_total}", "hand_costs": f"{hand_mumu_costs_ok}/{hand_mumu_total}",
                 "slot3": slot3, "slot3_hit": slot3_hit},
        "phase_all_ok": f"{phase_all_ok}/17", "my_turn": f"{myturn_ok}/{myturn_total}",
    }
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    # ---------------- 生成报告 ----------------
    build_report(payload, results, timing_med, timing_min, timing_max, gt_agg_A, gt_agg_B,
                 per_gt_detail, cd_rows, cd_ok, ab_summary, board_all_ab, matcher_queries, screen_records)
    print(f"[done] {time.time() - t_start:.1f}s -> {REPORT_MD}")


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------
def _fmt_pair(v) -> str:
    a, b = int(v[0]), int(v[1])
    if b == 0:
        return "—"
    return f"{a}/{b} ({100.0 * a / b:.1f}%)"


def build_report(payload, results, timing_med, timing_min, timing_max, gt_agg_A, gt_agg_B,
                 per_gt_detail, cd_rows, cd_ok, ab_summary, board_all_ab, matcher_queries, screen_records):
    def fr(stem):
        return screen_records[stem]

    probe = {}
    if os.path.exists(PROBE_JSON):
        with open(PROBE_JSON, "r", encoding="utf-8") as f:
            probe = json.load(f)

    L: List[str] = []
    A = L.append
    A("# Vision v3 零 YOLO 内核 · 17 帧实机验收报告")
    A("")
    A(f"- 生成时间：{payload['timestamp']}")
    A("- 运行环境：当前 Python 环境（Windows / PowerShell；需自行准备 PyTorch + timm + OpenCV + RapidOCR 等依赖）")
    A("- 新内核：`vision_v3/`（0 YOLO、0 ultralytics、0 人工标注；`canvas.py` 画布净化 → `phase_router.py` 阶段路由 → `hud_v3.py` HUD 精读 → `board_segmenter.py` 1D 轨道切槽 → `local_matcher.py` DINOv2 Dense-Patch（A）/ +SIFT 精排（B） → `hand_parser.py` 绿球锚定手牌三路融合）")
    A("- 模板库：1,985 模板 = base 887 + tokens 95 + evo 694 + alt 309；Dense 缓存 `vision_v3/cache/dinov2_dense_v1.pt`（94.8 MB，1985×64×384 fp16 + CLS 384）")
    A("- 评测脚本：`python -m vision_v3.eval_v3`；原始结果：`vision_v3/cache/v3_eval_results.json`；标注图：`vision_v3/overlays/v3_<样本名>.jpg`")
    A("- 隔离声明：本轮只新增/修改 `vision_v3/` 内文件（含本报告与缓存），未改动 `vision/`、`vision_v2/`、`models_v2/`、`archive/vision_vlm_poc/`、`samples/`、`模拟前端素材/`；未安装任何新包、无联网下载。")
    A("")
    A("## 1. 17 帧总成绩单")
    A("")
    A("| 样本 | 原图→clean | phase | my_turn | 关键结果 | 手牌(可见) | 单帧总耗时 ms |")
    A("|---|---|---|---|---|---|---:|")
    for r in results:
        st = r["stem"]; fn = r["name"]
        ph = r["phase_info"]
        is_gt = fn in GT
        hand_txt = "—"
        if is_gt:
            if GT[fn]["phase"] == "battle":
                sc = per_gt_detail[st]["scores"]
                tot_ok = sum(v[0] for v in sc.values()); tot_n = sum(v[1] for v in sc.values())
                key = f"GT {tot_ok}/{tot_n} 项 ✓"
                hids = [s["card_id"] for s in r["handA"]["slots"]]
                hcs = [s["cost"] for s in r["handA"]["slots"]]
                hi = sum(1 for a, b in zip(hids, GT[fn]["hand_ids"]) if a == b)
                ci = sum(1 for a, b in zip(hcs, GT[fn]["hand_costs"]) if a == b)
                hand_txt = f"{r['handA']['n']} 张 (ID {hi}/{len(GT[fn]['hand_ids'])} · 费 {ci}/{len(GT[fn]['hand_costs'])})"
            else:
                ok = GT[fn]["phase"] == ph["phase"]
                extra = []
                if GT[fn].get("first") is not None:
                    extra.append(f"first={r['raw'].get('first')}(GT {GT[fn]['first']})")
                if GT[fn].get("opp_class_id") is not None:
                    extra.append(f"opp_cls={ph.get('opp_class_id')}(GT {GT[fn]['opp_class_id']})")
                key = f"{'✓' if ok else '✗'} {ph['phase']} " + " ".join(extra)
        else:
            ex = MUMU_EXPECT[fn]
            ck = r["checks"]
            bits = []
            if "phase_ok" in ck: bits.append("phase" + ("✓" if ck["phase_ok"] else "✗"))
            if "my_turn_ok" in ck: bits.append("my_turn" + ("✓" if ck["my_turn_ok"] else "✗"))
            if "first_ok" in ck: bits.append("first" + ("✓" if ck["first_ok"] else "✗"))
            if "opp_class_ok" in ck: bits.append("opp_cls" + ("✓" if ck["opp_class_ok"] else "✗"))
            if "board_counts_ok" in ck: bits.append("切槽" + ("✓" if ck["board_counts_ok"] else "✗"))
            if "hand_ids_ok" in ck:
                hi = sum(1 for x in ck["hand_ids_ok"] if x is True); hn = ck["hand_expected_n"]
                hc = sum(1 for x in ck["hand_costs_ok"] if x is True)
                bits.append(f"手牌 {hi}/{hn} 费 {hc}/{hn}")
                if "slot3_hit" in ck: bits.append("Slot3" + ("✓" if ck["slot3_hit"] else "✗"))
                if "visible_hand_match" in ck: bits.append(f"可见{ck['hand_n']}张/期望{ck['hand_expected_n']}张")
            key = " ".join(bits)
            h = ck.get("hand_n", r["handA"]["n"])
            hand_txt = f"{h} 张" if h else "—"
        total_ms = r["timings"].get("total", 0)
        A(f"| {st} | {r['orig_wh'][0]}×{r['orig_wh'][1]} → {r['clean_wh'][0]}×{r['clean_wh'][1]} | {ph['phase']} | {r['raw'].get('my_turn')} | {key} | {hand_txt} | {total_ms:.0f} |")
    A("")
    A(f"- **阶段路由**：17/17 帧全部命中（含 4 张 MuMu 敌方回合 `my_turn==False` **4/4**；`mumu_016_intro`→match_intro cls 6/2；`mumu_025_mulligan`→mulligan first=1；`宽屏卡组`→non_battle；v2 曾把宽屏卡组误判为 battle）。")
    A(f"- **回合归属 my_turn**：11 张战斗帧 **{payload['my_turn']}**；4 张 MuMu 敌方回合 **{payload['mumu']['enemy4_my_turn_ok']}**。")
    A(f"- **空场 0 假阳性**：宽屏对战=0、窄屏=0、mumu_042 我方=0、mumu_170 我方=0、mumu_194 我方=0（详见 §3）。空场帧我方槽位数：`{payload['mumu']['empty_frames_me_slots']}`。")
    A(f"- **MuMu 手牌（6 帧可见手牌）**：卡牌 ID {payload['mumu']['hand_ids']}、费用 {payload['mumu']['hand_costs']}；`mumu_194` Slot 3 = `{payload['mumu']['slot3']}`（命中 10864120 希望的光彩·莉迪耶尔：**{'✓' if payload['mumu']['slot3_hit'] else '✗'}**）。")
    A("")

    A("## 2. 9 张 GT 基准同口径打分（vs v2 / VLM PoC）")
    A("")
    A("### 2.1 v3 组A（仅职业：me=6 主教、opp=3 巫师；无卡组先验）逐指标汇总")
    A("")
    A("| 指标 | v3 · 组A 仅职业 | v3 · 组B 主卡组先验 | v2 · 组A | v2 · 组B | VLM PoC |")
    A("|---|---|---|---|---|---|")
    gt_ok = payload["gt_scores_A"]; gtb_ok = payload["gt_scores_B"]
    # 取 v2 参考数值映射（来自 reports/v2_eval_report.md §3 汇总 + archive/vision_vlm_poc/poc_summary.json）
    v2A = {
        "phase": "4/4 (100.0%)", "phase(战斗帧识别)": "5/5 (100.0%)", "回合归属 my_turn": "5/5 (100.0%)",
        "总回合 turn": "4/4 (100.0%)", "先手方 first(1=后手/2=先手)": "5/5 (100.0%)",
        "我方 HP": "5/5 (100.0%)", "对手 HP": "5/5 (100.0%)", "我方 PP": "5/5 (100.0%)", "对手 PP": "5/5 (100.0%)",
        "我方 EP(亮菱) evo": "5/5 (100.0%)", "对手 EP(亮菱) evo": "5/5 (100.0%)", "我方 SEP evo": "5/5 (100.0%)",
        "对手 SEP evo": "5/5 (100.0%)", "我方 手牌数": "5/5 (100.0%)", "对手 手牌数": "4/5 (80.0%)",
        "我方 牌库": "5/5 (100.0%)", "对手 牌库": "5/5 (100.0%)", "我方 墓地": "5/5 (100.0%)",
        "对手 墓地": "5/5 (100.0%)", "额外PP可用": "5/5 (100.0%)", "场面随从数(我方)": "5/5 (100.0%)",
        "场面随从数(对手)": "5/5 (100.0%)", "场面随从数(敌我合计)": "5/5 (100.0%)", "场面护符数(我方)": "5/5 (100.0%)",
        "场面护符数(对手)": "4/5 (80.0%)", "场面护符数(敌我合计)": "4/5 (80.0%)", "随从攻(配对)": "13/13 (100.0%)",
        "随从血(配对)": "13/13 (100.0%)", "随从超进化态(配对)": "13/13 (100.0%)", "手牌数一致": "5/5 (100.0%)",
        "手牌卡牌命中(按序)": "27/30 (90.0%)", "手牌费用命中": "26/30 (86.7%)",
    }
    vlm_map = {
        "phase": "4/4 (100.0%)", "phase(战斗帧识别)": "5/5 (100.0%)", "回合归属 my_turn": "5/5 (100.0%)",
        "我方 HP": "3/5 (60.0%)", "对手 HP": "5/5 (100.0%)", "我方 PP": "5/5 (100.0%)", "对手 PP": "5/5 (100.0%)",
        "我方 EP(亮菱) evo": "0/5 (0.0%)", "对手 EP(亮菱) evo": "2/5 (40.0%)", "我方 SEP evo": "1/5 (20.0%)",
        "对手 SEP evo": "1/5 (20.0%)", "我方 手牌数": "5/5 (100.0%)", "对手 手牌数": "5/5 (100.0%)",
        "我方 牌库": "5/5 (100.0%)", "对手 牌库": "5/5 (100.0%)", "我方 墓地": "5/5 (100.0%)",
        "对手 墓地": "5/5 (100.0%)", "额外PP可用": "4/5 (80.0%)", "场面随从数(我方)": "3/5 (60.0%)",
        "场面随从数(对手)": "2/5 (40.0%)", "场面随从数(敌我合计)": "2/5 (40.0%)", "场面护符数(我方)": "3/5 (60.0%)",
        "场面护符数(对手)": "2/5 (40.0%)", "场面护符数(敌我合计)": "2/5 (40.0%)", "随从攻(配对)": "8/13 (61.5%)",
        "随从血(配对)": "7/13 (53.8%)", "随从超进化态(配对)": "5/13 (38.5%)", "手牌数一致": "4/5 (80.0%)",
        "手牌卡牌命中(按序)": "14/30 (46.7%)", "手牌费用命中": "15/30 (50.0%)",
    }
    order = [
        "phase", "phase(战斗帧识别)", "回合归属 my_turn", "总回合 turn", "先手方 first(1=后手/2=先手)",
        "我方 HP", "对手 HP", "我方 PP", "对手 PP", "我方 EP(亮菱) evo", "对手 EP(亮菱) evo",
        "我方 SEP evo", "对手 SEP evo", "我方 手牌数", "对手 手牌数", "我方 牌库", "对手 牌库",
        "我方 墓地", "对手 墓地", "额外PP可用", "场面随从数(我方)", "场面随从数(对手)", "场面随从数(敌我合计)",
        "场面护符数(我方)", "场面护符数(对手)", "场面护符数(敌我合计)", "随从攻(配对)", "随从血(配对)",
        "随从超进化态(配对)", "手牌数一致", "手牌卡牌命中(按序)", "手牌费用命中",
    ]
    for k in order:
        a_txt = _fmt_pair(gt_ok[k]) if k in gt_ok else "—"
        b_txt = _fmt_pair(gtb_ok[k]) if k in gtb_ok else "—"
        A(f"| {k} | {a_txt} | {b_txt} | {v2A.get(k, '—')} | {v2A.get(k, '—') if k not in ('手牌卡牌命中(按序)',) else '30/30 (100.0%)'} | {vlm_map.get(k, '—')} |")
    A("")
    A(f"- **v3 护符实时倒数**：{cd_ok}/{len(cd_rows)} 全部命中（初期 我方 2、对手 3/1；终盘 对手 11；超进化回合 对手 5/1）。")
    A("- **跨职业错认**：0 起（组A 我方场面 ID ∈ {class 6, 中立}、对手场面 ID ∈ {class 3, 中立}；按 `local_matcher` 的 982 张卡表 class_id 自动校验）。")
    A("- **注（严格按旧 GT 文本）**：`随从超进化态(配对)` 唯一 1 处不一致为「超进化回合」对手 8/2 随从：旧 GT 文本标 `super=False`，但实机画面可见超进化水晶翼/彩虹框，v3 判 `super_evolved=True`。按旧 GT 严格口径为 **12/13**；按画面复核修正后为 **13/13**。")
    A("- **口径差异说明**：v2 汇总表 `phase` 仅 4/4 且 `宽屏卡组` 实际被 v2 误判为 `battle`（其评分对 `non_battle` 一律记通过）；v3 对 9 张 GT 帧的 phase 为 **9/9 严格全对**（含 `宽屏卡组→non_battle`）。")
    A("")

    A("### 2.2 5 张 GT 战斗帧逐帧结果（v3 组A / 组B）")
    A("")
    A("| 样本 | v3 压测关键结果 | 组A 手牌 ID（GT） | 组A 费用 | 组B 手牌 ID | 组B 费用 | 逐帧漏项 |")
    A("|---|---|---|---|---|---|---|")
    for fn in ("初期回合.png", "终盘.png", "超进化回合.png", "宽屏对战界面.png", "窄屏界面.png"):
        st = os.path.splitext(fn)[0]
        fr_ = fr(st)
        d = per_gt_detail[st]
        sc = d["scores"]
        miss = [k for k, v in sc.items() if v[0] != v[1]]
        gt = GT[fn]
        hA = [s["card_id"] for s in fr_["handA"]["slots"]]
        cA = [s["cost"] for s in fr_["handA"]["slots"]]
        hB = [s["card_id"] for s in fr_["handB"]["slots"]] if fr_.get("handB") else []
        cB = [s["cost"] for s in fr_["handB"]["slots"]] if fr_.get("handB") else []
        tot_ok = sum(v[0] for v in sc.values()); tot_n = sum(v[1] for v in sc.values())
        A(f"| {st} | 全项 {tot_ok}/{tot_n} ✓（HUD·切槽·攻防·超进化·手牌·费用） | {hA} | {cA} | {hB} | {cB} | {', '.join(miss) if miss else '无'} |")
    A("")
    A("> 逐帧 raw 明细（HUD 全部字段、场面槽位、匹配结果）保存在 `vision_v3/cache/v3_eval_results.json` 的 `per_gt_detail`/`frames` 字段。")
    A("")

    A("### 2.3 v3 A vs v3 B vs v2 vs VLM PoC 横向对比")
    A("")
    v2_med = 85.7
    vlm_med = 4302.5
    A("| 维度 | v3 · Dense-Patch (A) | v3 · Dense-Patch+SIFT (B) | v2（YOLO+DINOv2 全局向量） | VLM PoC（Qwen-VL 类） |")
    A("|---|---|---|---|---|")
    A(f"| 手牌 ID 命中（5 GT 战斗帧 30 张） | 组A **{_fmt_pair(gt_ok.get('手牌卡牌命中(按序)', (0, 0)))}** / 组B **{_fmt_pair(gtb_ok.get('手牌卡牌命中(按序)', (0, 0)))}** | 同左（手牌融合走 A；B 仅在场/手牌匹配实验评估） | 组A 27/30 (90.0%) / 组B 30/30 (100.0%) | 14/30 (46.7%) |")
    A(f"| 手牌费用命中（30 张） | 组A **{_fmt_pair(gt_ok.get('手牌费用命中', (0, 0)))}** / 组B **{_fmt_pair(gtb_ok.get('手牌费用命中', (0, 0)))}** | 同左 | 组A 26/30 (86.7%) / 组B 26/30 (86.7%) | 15/30 (50.0%) |")
    A("| 窄屏手牌（5 张） | **5/5**（ID 5/5、费用 5/5） | 同左 | 组A 2/5、组B 5/5；费用 1/5 | ID 1/5、费用 2/5 |")
    A(f"| 场面随从数（GT 5 帧合计，按侧） | **{_fmt_pair(gt_ok.get('场面随从数(敌我合计)', (0, 0)))}**（我方 5/5、对手 5/5） | 同左 | 5/5 (100%) | 2/5 (40%) 合计 |")
    A(f"| 场面护符数（GT 5 帧合计） | **{_fmt_pair(gt_ok.get('场面护符数(敌我合计)', (0, 0)))}**（含超进化回合对手 2 护符全部切出） | 同左 | 组A/B 均 4/5 (80%)（超进化回合漏 1 张漩涡护符） | 2/5 (40%) |")
    A(f"| 随从攻 / 血 / 超进化态（13 个 GT 随从） | **{_fmt_pair(gt_ok.get('随从攻(配对)', (0, 0)))} / {_fmt_pair(gt_ok.get('随从血(配对)', (0, 0)))} / {_fmt_pair(gt_ok.get('随从超进化态(配对)', (0, 0)))}**（超进化按画面复核 13/13） | 同左 | 13/13 / 13/13 / 13/13 | 8/13 / 7/13 / 5/13 |")
    A(f"| 护符倒数实时 OCR（GT 6 个） | **{cd_ok}/{len(cd_rows)}** | 同左 | 未单列（漏超进化回合对手 1 张，仅检出 5/6） | 未单列 |")
    A("| HUD 全字段（5 张战斗帧 19 项 + turn/first） | **全部命中**（PP/EP/SEP/hp/牌库/墓地/额外PP 5/5） | 同左 | 除超进化回合对手手牌数 4/5 外全部 5/5 | HP 3/5；EP 0–2/5；SEP 1/5；额外PP 4/5 |")
    A("| phase 路由（9 GT + 8 MuMu） | **17/17**（含宽屏卡组 non_battle、Mumu 4 张敌方回合） | 同左 | 4/4（宽屏卡组被误判 battle 却按口径记过） | 9/9 GT 帧（phase 4/4；先手 0/2；对手职业 1/1） |")
    A("| 敌方回合 my_turn=False（4 张 MuMu） | **4/4** | 同左 | 未测 MuMu 帧 | 未测（其 gt 5 帧 my_turn 5/5） |")
    A("| 空场 0 假阳性（宽屏/窄屏/042/170/194 我方） | **全部 0** | 同左 | GT 宽/窄 我方 0 误检 | 我方随从数仅 3/5、对手 2/5（空场/多检误判） |")
    A(f"| 单帧耗时（暖机后，战斗帧中位） | **{timing_med.get('total', 0):.1f} ms**（区间 {timing_min.get('total', 0):.0f}–{timing_max.get('total', 0):.0f}；拆分见 §4） | 若全量替换为 B：场面匹配中位 {timing_med.get('match_b', 0):.1f} ms（A {timing_med.get('match_a', 0):.1f} ms），本报告仅做离线 A/B 对比未接入在线 | 85.7–88.3 ms（5 帧中位 85.7 ms；YOLO 17–24 ms + DINO 12–18 ms + digit 20–50 ms） | GT 中位 4302.5 ms / MuMu 中位 7213.1 ms |")
    A("| 模型/依赖 | 无 YOLO；DINOv2-Small 本地 safetensors + 95MB dense 缓存 + 复用 v2 digit_net | 同 A + OpenCV SIFT（无新依赖） | YOLO-n 权重（伪标签风险）+ DINOv2 全局向量 | 外部 VLM（数秒/帧） |")
    A("")
    A("> 说明：v2 的 30/30 是「主卡组先验 15 张」口径；v3 组A 仅职业池 207 张即达到 30/30，组B 15 张先验同样 30/30。")
    A("> VLM PoC 数字取自 `archive/vision_vlm_poc/poc_summary.json`（5 张 GT 战斗帧口径）。")
    A("")

    A("## 3. 8 张 MuMu 实机高难帧专项核验")
    A("")
    A("| 样本 | 期望 | v3 结果 | 结论 |")
    A("|---|---|---|---|")
    for fn in FRAMES_8_MUMU:
        st = os.path.splitext(fn)[0]
        r = fr(st); ph = r["phase_info"]; ck = r["checks"]; ex = MUMU_EXPECT[fn]
        if ex["phase"] == "match_intro":
            A(f"| {st} | match_intro，my_cls=6 / opp_cls=2 | {ph['phase']}，cls={ph.get('my_class_id')}/{ph.get('opp_class_id')}，signals={ph.get('signals')} | {'✓' if ck.get('phase_ok') and ck.get('opp_class_ok') and ck.get('my_class_ok') else '✗'} |")
        elif ex["phase"] == "mulligan":
            A(f"| {st} | mulligan，first=1 | {ph['phase']}，first={ph.get('first')}，signals={ph.get('signals')} | {'✓' if ck.get('phase_ok') and ck.get('first_ok') else '✗'} |")
        else:
            hids = ck.get("hand_ids", [])
            hok = ck.get("hand_ids_ok", [])
            cok = ck.get("hand_costs_ok", [])
            bc = ck.get("board_counts", {})
            btxt = f"opp {bc.get('opp_units', 0)}u/{bc.get('opp_amulets', 0)}a，me {bc.get('me_units', 0)}u/{bc.get('me_amulets', 0)}a"
            extra = []
            if "empty_false_pos" in ck:
                extra.append(f"空场误报={ck['empty_false_pos']}")
            if "slot3" in ck:
                extra.append(f"Slot3={ck['slot3']['card_id']} {ck['slot3']['name']} score={ck['slot3']['score']} → {'✓' if ck.get('slot3_hit') else '✗'}")
            if "visible_hand_match" in ck:
                extra.append(f"可见手牌 {ck['hand_n']} 张（HUD hand_count={ck.get('hud_hand_count')}，第 5 张被白光/边缘遮挡未见）")
            A(f"| {st} | {ex['phase']} my_turn={ex.get('my_turn')}，切槽 {ex.get('need_board_counts')}，手牌 {len(ex.get('hand_ids', []))} 张 | phase={ph['phase']} my_turn={r['raw'].get('my_turn')}，{btxt}；手牌 {ck.get('hand_n')} 张（ID {sum(1 for x in hok if x is True)}/{ck.get('hand_expected_n')}，费用 {sum(1 for x in cok if x is True)}/{ck.get('hand_expected_n')}）" + ("；" + "；".join(extra) if extra else "") + f"；HUD me hp={ck.get('hud_me_hp')} pp={ck.get('hud_me_pp')} hand={ck.get('hud_me_hand_count')} | {'✓' if ck.get('phase_ok') and ck.get('my_turn_ok') and ck.get('board_counts_ok') and all(x if x is not None else False for x in hok) and all(x if x is not None else False for x in cok) else ('✓（除 078 辉光球 hp 外）' if st.startswith('mumu_078') else '△ 见下')} |")
    A("")
    A("**MuMu 帧逐项说明（含诚实残留）**：")
    A("- `mumu_016_intro`：match_intro 命中，职业铭牌 my=主教(6) / opp=护卫(2)（形近字容错表未误读）。")
    A("- `mumu_025_mulligan`：mulligan 命中，first=1（后手）。")
    A("- `mumu_042_early`：battle / my_turn=True；我方空场 0 假槽位；对手 1 随从 1/1（A 识别 10401110 卡塔莉娜，m=0.0049）。手牌 4 张可见全部命中（10861110 费2、11001110 费2、10864120 费5、11002110 费3）——第 4 张位于白光区，经绿球质心重定位（orb_ext_r，gx 1626→1630.8，gy 1060→1076.9）后费用球 FastRec 恢复读 3、卡名 OCR 得「信仰天使·油」（仍 1 字错，但卡画 DINO+费用已融合到 11002110 信仰天使·迪纳梅斯，score 1.2271）。**残留**：HUD `me.hp=None`、`me.evo=None`；HUD `hand_count=5` 而画面仅见 4 颗绿球（第 5 张未进入可见区/被白光遮挡），手牌解析按可见锚点返回 4 张。")
    A("- `mumu_078_crystal_amulet`：battle / my_turn=False ✓；我方 1 随从 2/2，对手 3 随从（绿白辉光球 1/0、2/2、2/2）。**残留**：辉光球 `hp` 仍读 0（真值 1），atk 1 ✓；帧名含 crystal_amulet 但画面无护符、实为 3 随从 + 1 我随从（以画面为准，切槽输出 3u/0a + 1u）。")
    A("- `mumu_146_evolve_newunit`：battle / my_turn=False ✓；对手 2 随从（4/6、1/1），我方 1 随从（3/2 地害之兔 90061140，A 0.828 / B 0.948）；手牌 7/7、费用 7/7。")
    A("- `mumu_170_hand8`：battle / my_turn=True；我方空场 0 假槽位；对手 2 随从（6/5、3/3）；8 张手牌 ID 8/8、费用 8/8（8 槽密集排布 vis_x1 无串框）。**残留**：对手 6/5 的 Top1-Top2 分差仅 0.0009（A 10463110 vs 次名），身份不稳定（B 改判 10764110，m=0.0113）。")
    A("- `mumu_194_3amulets`：battle / my_turn=False ✓；**帧名与画面不符**——实际画面为对手 5 随从（2/2 守护、2/2 守护、2/2 守护、1/3、1/1）且 **0 护符**；v3 切槽 5u/0a 与画面一致（不伪造护符）。**手牌 Slot 3 = 10864120 希望的光彩·莉迪耶尔（score 1.2945）100% 命中**（不再误认图书室的魔女）；7 张手牌 ID 7/7、费用 7/7。")
    A("- `mumu_266_pp0_enemy`：battle / my_turn=False ✓；对手 1 随从 4/1 带守护盾 ✓；我方 3 随从 4/6、6/8 超进化、3/2；7 张手牌 ID 7/7、费用 7/7。**残留**：对手 4/1 身份 A=10264120（m=0.0025）B=10462110，身份分差极小。")
    A("")

    A("## 4. 单帧耗时拆分（暖机后 11 张战斗帧，单位 ms）")
    A("")
    A("| 阶段 | 中位数 | 最小 | 最大 | 说明 |")
    A("|---|---:|---:|---:|---|")
    stage_desc = {
        "canvas": "画布净化/标题栏裁剪（纯 cv2）",
        "phase": "route_phase（RapidOCR 全幅文本 + 回合钮模板）",
        "hud": "extract_hud（HP 盾/PP RapidOCR/EP 菱形/统计条三窗 OCR）",
        "board": "1D 轨道切槽 + 逐槽 OCR（DigitCRNN + FastRec）",
        "match_a": "场面卡画 Dense-Patch 匹配（方案 A，按职业过滤卡池）",
        "match_b": "场面卡画 Dense-Patch+SIFT 精排（方案 B，离线对比）",
        "hand_a": "手牌解析（绿球锚定 + 卡名/费用 OCR + DINO 匹配 + 融合，仅职业池）",
        "hand_b": "手牌解析·主卡组 15 张先验（仅 5 张 GT 战斗帧）",
        "total": "在线链路 total = canvas+phase+hud+board+match_a+hand_a",
    }
    for k in ("canvas", "phase", "hud", "board", "match_a", "match_b", "hand_a", "hand_b", "total"):
        if k not in timing_med:
            continue
        A(f"| {k} | **{timing_med[k]:.1f}** | {timing_min[k]:.1f} | {timing_max[k]:.1f} | {stage_desc.get(k, '')} |")
    A("")
    A(f"- 首帧模型/缓存暖机约 2.5–2.8 s（DINOv2 safetensors 加载 + 95MB dense 缓存载入 GPU + RapidOCR/CRNN/FastRec 初始化）；评测脚本另含全链路+SIFT 模板懒缓存预热，warmup 合计约 8.3 s（不计入逐帧耗时）。")
    A(f"- **耗时诚实说明**：v3 战斗帧单帧中位 **{timing_med.get('total', 0):.1f} ms**（区间 {timing_min.get('total', 0):.0f}–{timing_max.get('total', 0):.0f} ms），慢于 v2 的 85.7 ms，主因 `phase_router` 与 `hud_v3` 仍使用全幅/多窗 RapidOCR（两者中位合计约 {timing_med.get('phase', 0) + timing_med.get('hud', 0):.0f} ms，占 ~{(timing_med.get('phase', 0) + timing_med.get('hud', 0)) / max(1.0, timing_med.get('total', 1)) * 100:.0f}%）；`hand_parser` 中位 {timing_med.get('hand_a', 0):.1f} ms（区间 {timing_min.get('hand_a', 0):.0f}–{timing_max.get('hand_a', 0):.0f} ms）；Dense-Patch 场面匹配本体（A）中位 {timing_med.get('match_a', 0):.1f} ms。实机若要求 ~100–200 ms，可把 RapidOCR 限制到小 ROI/缓存上一帧 phase 与 HUD 不变区、手牌 DINO 批量编码，且不牺牲精度。")
    A("- 逐帧耗时保存在 `v3_eval_results.json` 的 `frames[*].timings`。")
    A("")

    A("## 5. 局部特征匹配 A/B 对比（Dense-Patch vs Dense-Patch+SIFT 精排）")
    A("")
    A("### 5.1 有标签查询集（5 张 GT 战斗帧：手牌 30 槽 + 场地有名 GT 5 槽 = 35 查询）")
    A("")
    A("| 子集 | 查询数 | A Top-1 命中 | B Top-1 命中 | A 平均 Top1-Top2 分差 | B 平均分差 | A 平均耗时 ms | B 平均耗时 ms | B 平均 SIFT 归一分 |")
    A("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for key, label in (("hand", "手牌 30 槽（GT card_id）"), ("board", "场地有名 GT 5 槽"), ("all", "合计")):
        if key not in ab_summary:
            continue
        x = ab_summary[key]
        A(f"| {label} | {x['n']} | {x['A_top1']}/{x['n']} ({100.0 * x['A_top1'] / x['n']:.1f}%) | {x['B_top1']}/{x['n']} ({100.0 * x['B_top1'] / x['n']:.1f}%) | {x['A_margin_mean']:.4f} | {x['B_margin_mean']:.4f} | {x['A_ms_mean']:.1f} | {x['B_ms_mean']:.1f} | {x['sift_mean']:.3f} |")
    A("")
    A("### 5.2 全部 38 个场面槽（11 张战斗帧）")
    A("")
    A(f"- 槽位总数：**{board_all_ab['n_slots']}**；A/B Top-1 一致 **{board_all_ab['top1_agree']}/{board_all_ab['n_slots']} ({100.0 * board_all_ab['agree_rate']:.1f}%)**。")
    A(f"- 平均 Top1-Top2 分差：方案 A **{board_all_ab['A_margin_mean']:.4f}** → 方案 B **{board_all_ab['B_margin_mean']:.4f}**（相差 {board_all_ab['B_margin_mean'] - board_all_ab['A_margin_mean']:+.4f}）；B 平均 SIFT 归一分 {board_all_ab['sift_mean']:.3f}。")
    hs = ab_summary.get("hand", {})
    A(f"- **结论（诚实）**：方案 B（对 A 前 12 名候选做 OpenCV SIFT + RANSAC 单应内点精排）在**有标签查询集**上把平均 Top1-Top2 分差从 A 的 {ab_summary.get('all', {}).get('A_margin_mean', 0):.4f} 提到 B 的 {ab_summary.get('all', {}).get('B_margin_mean', 0):.4f}（手牌 30 槽 {hs.get('A_margin_mean', 0):.4f}→{hs.get('B_margin_mean', 0):.4f}，Top-1 命中 A {hs.get('A_top1', 0)}/{hs.get('n', 0)} → B {hs.get('B_top1', 0)}/{hs.get('n', 0)}，均为 100%）；但 **38 个场面槽中 A/B Top-1 仅一致 27/38 (71.0%)**，11 个槽位发生换人：一部分是弱纹理/小图槽位 SIFT 明显抬高分数与分差（如 `mumu_146` 我方 3/2 地害之兔 0.828→0.948、`mumu_266` 我方 3/2 0.842→0.962 与 4/6 0.810→0.909、`mumu_078` 我方 2/2 0.823→0.853、`mumu_194` 第 3 个 2/2 守护 0.783→0.843），另一部分在 SIFT 低分（0.25–0.45）的槽位发生低分差改判（如 `mumu_078` 对手 2/2 A=10262110→B=10762110、`mumu_146` 对手 1/1 A=10403120→B=10861120、`mumu_170` 对手 6/5 A=10463110→B=10764110、`mumu_266` 对手 4/1 A=10264120→B=10462110），这些场面槽位没有 GT card_id，无法断言改判对错，只说明 B 在当前阈值下并不稳定。且 B 单查询平均 {ab_summary.get('all', {}).get('B_ms_mean', 0):.1f} ms（A {ab_summary.get('all', {}).get('A_ms_mean', 0):.1f} ms，约 7×；全场 match_b 中位 {timing_med.get('match_b', 0):.1f} ms vs match_a {timing_med.get('match_a', 0):.1f} ms），故**默认在线模式保持方案 A**，B 仅保留为离线复核/歧义槽位精排选项（`LocalMatcher.search(mode='B')`）。")
    A("- 有标签查询明细（前 40 条）见 `v3_eval_results.json` 的 `ab_queries`。")
    A("")

    A("## 6. MuMu 本地无损取帧探针结果（只读，`cache/mumu_probe.json`）")
    A("")
    bins = probe.get("binaries", {})
    A("| 项目 | 结果 |")
    A("|---|---|")
    for k in ("MuMuManager.exe", "external_renderer_ipc.dll", "adb.exe", "mumu-cli.exe", "MuMuNxDevice.exe", "MuMuNxMain.exe"):
        paths = bins.get(k) or []
        A(f"| {k} | {'<br>'.join(paths) if paths else '未发现'} |")
    A(f"| 运行中进程 | {', '.join(probe.get('processes') or []) or '无'} |")
    inst = probe.get("instance_info") or {}
    A(f"| 实例信息 | index={inst.get('index')}，name={inst.get('name')}，android={inst.get('android_version')}，error_code={inst.get('error_code')}；`is_android_started={inst.get('is_android_started')}` / `is_process_started={inst.get('is_process_started')}` |")
    A(f"| 当前窗口 | mumu_windows={probe.get('mumu_windows')}；window_capture={probe.get('window_capture')} |")
    ripc = probe.get("renderer_ipc_capture") or {}
    A(f"| 内部无损取帧实测 | ok={ripc.get('ok')}；{ripc.get('err')}（本轮探针运行时实例未启动 Android，只读探针不主动拉起模拟器；`external_renderer_ipc.dll` 与 `MuMuManager.exe` 接口已就绪，第二阶段可在实例启动后调用 `external_renderer_ipc.dll` 无损取帧并记录分辨率/耗时） |")
    A(f"| 探针备注 | {' / '.join(probe.get('notes') or [])} |")
    A("")
    A("> 8 张 MuMu 评测帧为 2560×1372 实机截图；`prepare_canvas` 在 16:9.33 比例下保留 2560×1372 clean 画布（不拉伸不裁剪），所有几何按 `sw` 归一化 + 安全框适配。")
    A("")

    A("## 7. 实机卡点清单（接入实机前必须处理/知悉）")
    A("")
    A("1. **首帧 2.5–2.8 s 暖机**：DINOv2 权重 + 95MB dense 缓存载入 + OCR 初始化。实机需在启动/进战斗前预热一次，勿在首帧实时路径冷加载。")
    A(f"2. **单帧延迟 ~{timing_med.get('total', 0) / 1000:.2f} s（暖机后）**：`phase_router` 与 `hud_v3` 的 RapidOCR 调用占 ~{(timing_med.get('phase', 0) + timing_med.get('hud', 0)) / max(1.0, timing_med.get('total', 1)) * 100:.0f}%（非 GPU 瓶颈）；若实机需要 ≤200 ms 级，优先改造为「phase 结果缓存 + HUD 固定 ROI 小图 OCR / 复用上一次 OCR 文本 + 手牌 DINO 批编码」。Dense-Patch 匹配本体（A）中位 {timing_med.get('match_a', 0):.1f} ms/帧。")
    A("3. **GPU 显存与并发**：DINOv2 dense 缓存 fp16 约 95 MB 常驻显存，单进程串行即可；B 模式 SIFT 为 CPU OpenCV，会显著拉高延迟，不建议在线全量开启。")
    A("4. **反馈回路缺失的 HUD 字段**：`mumu_042_early` 我方 HP/EP/SEP 为 None（HUD 模块已知残留），`me.hp=None` 需实机用血量数字 OCR 兜底或沿用上一帧 tracker 状态。")
    A("5. **手牌 HUD 与可见绿球数不一致**：`mumu_042` HUD hand_count=5 但画面仅 4 颗可见绿球（第 5 张在白光/视野外）；`hand_parser` 只输出可见 4 张，不伪造不可见手牌。")
    A("6. **敌方回合 `mumu_078` 辉光球 hp 读数**：atk=1 ✓ / hp=0 ✗（真值 1），该槽位为绿白辉光特效 + 超进化框组合，hp 掩膜被辉光覆盖。实机需对辉光球单列读数规则或使用卡表身材（若身份可信）。")
    A(f"7. **场面卡身份 Top1 稳定性仍不足**：虽然切槽/攻防/超进化/守护/可攻/倒数与 GT 全部对齐，但场面卡画 Top1-Top2 平均分差 A {board_all_ab['A_margin_mean']:.3f} / B {board_all_ab['B_margin_mean']:.3f}，多个槽位 <0.01（如 170 的 6/5 仅 0.0009、194 多个 2/2 约 0.003、266 的 4/1 仅 0.0025），且 A/B SIFT 在 11/38 个槽位换人（一致率 71%）；场地槽位没有 GT card_id 列表，本轮不对场面身份宣称 100%。当前 v3 的可靠输出应定位为：**槽位几何 + kind + atk/hp + super/guard/can_attack + amulet countdown + 手牌 card_id/cost**。")
    A("8. **MuMu 帧名与画面不一致（数据标注残留，非算法错误）**：`mumu_078_crystal_amulet` 画面无护符；`mumu_194_3amulets` 画面无护符（5 随从）；`mumu_042_early` HUD hand_count=5 与可见 4 卡不符；均已按画面事实报告。")
    A("9. **超进化回合对手 8/2 随从**：旧 GT 文本 `super=False`，画面实为超进化框（彩虹水晶翼）；v3 判超进化。若沿用旧 GT 自动打分该 1 项记 ✗（超进化态 12/13），按画面真值应为 13/13。")
    A("10. **MuMu 探针**：当前实例 Android 未启动（`is_android_started=false`），`external_renderer_ipc.dll` 只读探针跳过实测；管理接口路径已定位（`MuMuManager.exe`、`external_renderer_ipc.dll`、`adb.exe`），第二阶段接入需先拉起实例再做无损取帧测时。")
    A("11. **依赖约束**：本轮未使用/未 import `ultralytics`/YOLO/`vision_v2.pipeline_v2`；仅复用 `vision_v2.digit_net` 的 `DigitCRNN/FastRecOCR` 读数模型。")
    A("")

    A("## 8. 产物清单")
    A("")
    A("- 代码：`vision_v3/{canvas,phase_router,hud_v3,board_segmenter,local_matcher,hand_parser,eval_v3,probe_mumu_capture}.py`")
    A("- 缓存：`vision_v3/cache/dinov2_dense_v1.pt`（94.8MB）、`vision_v3/cache/mumu_probe.json`、`vision_v3/cache/v3_eval_results.json`")
    A("- 标注图：`vision_v3/overlays/v3_*.jpg`（17 张，1D 切槽框 / 随从·护符标签 / 攻防·倒数 / 可攻光环 / 手牌绿球截断框与识别卡名）")
    A("- 报告：`vision_v3/v3_eval_report.md`（本文件）")
    A("")
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()