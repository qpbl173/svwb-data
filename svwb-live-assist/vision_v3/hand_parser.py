# -*- coding: utf-8 -*-
"""模块 4：绿费用球硬锚定手牌解析（0 YOLO）+ 修正版三路融合。

流程：
1) 底部手牌带 sy∈[0.74,0.96] 亮绿费用圆球连通域（HSV 绿掩膜 + 形状/面积/填充率门控）
   → 按圆度/面积排序得费用球中心 (gx,gy) → 换算卡牌框（绿球占卡宽 30%，位于左上 0.17/0.165 处）；
   → 与左下 hand_count 交叉核验：漏检造成空隙过大时按等距插值/边缘延拓补锚（需局部绿/白证据）。
2) 重叠截断：第 i 张有效右边界 vis_x1 = min(x0 + std_card_w, next_x0 + 0.03*std_card_w)，
   最右卡完整宽度；从物理上消灭串框。
3) 三路融合（严禁 nnorm==0 白嫖）：
   - 顶部卡名条（费用球右侧紧邻，FastRecOCR kind="hand_name"，可见宽 >=44px）读出 >=2 汉字时：
     对白名单/候选池全部候选统一计算 score = 0.45*visual_norm + 0.45*name_norm + cost_adj；
     无关卡 name_norm=0 被自然拉开；前缀强命中 (>=0.75) +0.35 / 非命中 -0.25；
   - 卡名条 <2 汉字：退化为 visual_norm + cost_adj；
   - 费用球 DigitCRNN+FastRec 双通道，conf>=0.65 时一致 +0.12 / 不一致 -0.14；
   - 40 张卡组上限约束（deck_ids 白名单或按 card_id 去重/计数上限 3 张）。
"""
from __future__ import annotations

import difflib
import functools
import os
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.dirname(V3_DIR)
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from vision_v3.hud_v3 import _crnn, _fastrec, _parse_int  # noqa: E402
from vision_v3.local_matcher import (  # noqa: E402
    LocalMatcher, crop_rect, encode_dense, get_matcher,
)

# ------------- 几何常量（相对 clean 像素） -------------
HAND_BAND_Y0 = 0.74
ORB_AREA_MIN_FRAC = 0.00005     # 相对 W^2
ORB_ASPECT = (0.72, 1.38)
ORB_FILL_MIN = 0.52
ORB_DIAM_RATIO = 0.30           # 绿球直径 / 标准卡宽
ORB_OFF_X = 0.17                # 绿球中心 / 卡宽（距卡左）
ORB_OFF_Y = 0.165               # 绿球中心 / 卡高（距卡顶）
CARD_ASPECT = 0.771             # 模板宽高比 530/687
VIS_OVERLAP = 0.03              # vis_x1 越过下一卡左边缘的比例
NAME_Y = (0.10, 0.245)          # 卡名条纵向区间（相对卡高）
NAME_X0 = 0.22                  # 卡名条起点（相对卡宽）
NAME_MIN_VIS_W_PX = 44.0        # 卡名条可见宽度门槛
COST_RECT = (0.02, 0.02, 0.32, 0.31)
ART_X0 = 0.18
ART_Y = (0.28, 0.95)

# ------------- 融合参数 -------------
VIS_LO, VIS_HI = 0.40, 0.90     # DINO dense 融合分归一化区间
NAME_LO, NAME_HI = 0.25, 0.90
W_VIS, W_NAME = 0.45, 0.45
COST_AGREE, COST_DISAGREE = 0.12, -0.14
COST_CONF_MIN = 0.65
PREFIX_HIT, PREFIX_MISS = 0.35, -0.25
PREFIX_THR = 0.75


# ---------------------------------------------------------------------------
# 1) 绿费用球检测 + 锚点补全
# ---------------------------------------------------------------------------
# 费用球本体：暖翠绿 H∈[38,64], S>=115, V>=120（与卡牌外围偏青绿可打出光环 H∈[70,92] 彻底分离）
ORB_HSV_LO = (38, 115, 120)
ORB_HSV_HI = (64, 255, 255)


def _band_mask_green(clean: np.ndarray, sh: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """费用球专属暖翠绿掩膜：收窄色相剥离青绿光环/草地，先椭圆开运算断细桥，再闭运算补数字空洞。"""
    hsv = cv2.cvtColor(clean, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, ORB_HSV_LO, ORB_HSV_HI)
    h_full = float(sh if sh is not None else clean.shape[0])
    ko = max(3, int(round(h_full / 300.0))) | 1
    kc = max(3, int(round(h_full / 200.0))) | 1
    if ko > 3:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    else:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    return m, 0


def _orb_center_digit_ok(clean: np.ndarray, gx: float, gy: float, w: float, h: float,
                         min_frac: float = 0.06) -> bool:
    """费用球中心数字高亮校验：真实费用球中心 [0.22..0.78] 必有亮白/浅黄数字笔画。
    纯绿草地/牌库卡背纹路没有该高亮数字，用于滤除右下假球。"""
    H, W = clean.shape[:2]
    if w < 4 or h < 4:
        return False
    rx0 = max(0, int(round(gx - 0.5 * w + 0.22 * w)))
    rx1 = min(W, int(round(gx - 0.5 * w + 0.78 * w)))
    ry0 = max(0, int(round(gy - 0.5 * h + 0.22 * h)))
    ry1 = min(H, int(round(gy - 0.5 * h + 0.78 * h)))
    if rx1 - rx0 < 2 or ry1 - ry0 < 2:
        return False
    crop = clean[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2HSV)
    vv = hsv[:, :, 2].astype(int); ss = hsv[:, :, 1].astype(int)
    frac = float(((vv >= 195) & (ss <= 95)).mean())
    return frac >= float(min_frac)


def _split_orb_blob(sub_mask: np.ndarray, x: int, y: int, y0: int, d_exp: float,
                    sw: float, med_y: Optional[float], ox: float = 0.0) -> List[dict]:
    """大绿块二次拆分兜底：距离变换提取独立费用球中心（仅在横向粘连球串上触发）。"""
    hh, ww = sub_mask.shape[:2]
    if hh < 4 or ww < 4:
        return []
    dt = cv2.distanceTransform(sub_mask.astype(np.uint8), cv2.DIST_L2, 5)
    if dt.size == 0 or float(dt.max()) < max(2.0, 0.26 * d_exp):
        return []
    k = max(3, int(round(0.45 * d_exp)) | 1)
    mx = cv2.dilate(dt, np.ones((k, k), np.uint8))
    thr = max(2.0, 0.28 * d_exp)
    ys, xs = np.where((dt >= mx - 1e-6) & (dt >= thr))
    if len(xs) == 0:
        return []
    peaks: List[Tuple[float, float, float]] = []
    for px, py in sorted(zip(xs.tolist(), ys.tolist()), key=lambda p: p[0]):
        # 圆形占比校验：局部掩膜密度不足的草地/长条背景不生成球锚点
        r = max(2.0, 0.34 * d_exp)
        xa, xb = max(0, int(round(px - r))), min(ww, int(round(px + r)) + 1)
        ya, yb = max(0, int(round(py - r))), min(hh, int(round(py + r)) + 1)
        if xb <= xa or yb <= ya:
            continue
        gx_loc = x + px; gy_loc = y0 + y + py
        if med_y is not None and abs(gy_loc - med_y) > 0.75 * d_exp:
            continue
        sub = sub_mask[ya:yb, xa:xb]
        yy, xx = np.mgrid[ya:yb, xa:xb]
        circ = ((xx - px) ** 2 + (yy - py) ** 2) <= (r * r)
        if circ.sum() == 0:
            continue
        if float(sub[circ].mean()) < 0.45:
            continue
        peaks.append((float(gx_loc), float(gy_loc), float(dt[int(py), int(px)])))
    # 非极大值抑制：同一球只保留距离变换响应最大的峰
    peaks.sort(key=lambda p: -p[2])
    keep: List[Tuple[float, float, float]] = []
    min_sep = 0.65 * d_exp
    for gx, gy, dv in peaks:
        if all(abs(gx - q[0]) >= min_sep for q in keep):
            keep.append((gx, gy, dv))
    if len(keep) < 2:
        return []
    out = []
    for gx, gy, _dv in sorted(keep, key=lambda p: p[0]):
        if not (ox + 0.04 * sw <= gx <= ox + 0.98 * sw):
            continue
        out.append({"gx": float(gx), "gy": float(gy), "w": float(d_exp), "h": float(d_exp),
                    "a": 0.68 * d_exp * d_exp, "src": "orb_split"})
    return out


def detect_cost_orbs(clean: np.ndarray, ctx, hud_hand_count: Optional[int] = None) -> Tuple[List[dict], float]:
    """检测底部亮绿费用球，返回 (anchors, d_med)。anchor: {gx,gy,d,src,area,box}（像素坐标）。"""
    H, W = clean.shape[:2]
    y0 = int(HAND_BAND_Y0 * H)
    band = clean[y0:, :]
    M, _ = _band_mask_green(band, sh=getattr(ctx, "sh", H))
    n, labels, st, _ct = cv2.connectedComponentsWithStats((M > 0).astype(np.uint8), 8)
    cc: List[dict] = []
    sw, sh = float(getattr(ctx, "sw", W)), float(getattr(ctx, "sh", H))
    ox = float(getattr(ctx, "ox", 0.0))
    area_min = ORB_AREA_MIN_FRAC * sw * sh
    w_min, w_max = max(8.0, 0.0073 * sw), 0.05 * sw
    h_min, h_max = max(8.0, 0.013 * sh), 0.08 * sh

    def _normal_orb(x: int, y: int, w: int, hh: int, a: int) -> bool:
        ar = w / max(1, hh)
        fill = a / max(1, w * hh)
        return (a >= area_min and ORB_ASPECT[0] <= ar <= ORB_ASPECT[1]
                and fill >= ORB_FILL_MIN and w_min <= w <= w_max
                and h_min <= hh <= h_max and y < 0.21 * H)

    raw: List[Tuple[int, int, int, int, int, int]] = []
    for i in range(1, n):
        x, y, w, hh, a = [int(t) for t in st[i]]
        if a < 0.35 * area_min or y >= 0.21 * H:
            continue
        raw.append((i, x, y, w, hh, a))
    normal_widths = [float(max(w, hh)) for (_i, _x, _y, w, hh, a) in raw if _normal_orb(_x, _y, w, hh, a)]
    if normal_widths:
        d_exp = float(np.median(normal_widths))
        med_y = float(np.median([y0 + y + h * 0.5 for (_i, _x, y, _w, h, _a) in raw
                                 if _normal_orb(_x, y, _w, h, _a)]))
    else:
        hs = [float(hh) for (_i, _x, _y, _w, hh, _a) in raw if h_min <= hh <= h_max]
        d_exp = float(np.median(hs)) if hs else max(8.0, 0.02 * sw)
        med_y = None
    for i, x, y, w, hh, a in raw:
        if _normal_orb(x, y, w, hh, a):
            gx_c = float(x + w / 2); gy_c = float(y0 + y + hh / 2)
            # 球心数字高亮校验：纯绿草地/牌库卡背连通域无亮白数字，直接剔除
            if not _orb_center_digit_ok(clean, gx_c, gy_c, float(w), float(hh)):
                continue
            cc.append({"gx": gx_c, "gy": gy_c, "w": float(w), "h": float(hh),
                       "a": float(a), "src": "orb_cc"})
            continue
        # 大绿块二次拆分兜底：横向粘连球串（宽度 > 1.6*d_exp，高度接近单球）用距离变换找回独立球心
        if w > 1.6 * d_exp and hh <= 1.8 * d_exp and hh >= 0.45 * d_exp and w >= 1.7 * hh:
            sub = (labels[y:y + hh, x:x + w] == i).astype(np.uint8)
            for cand in _split_orb_blob(sub, x, y, y0, d_exp, sw, med_y, ox):
                if _orb_center_digit_ok(clean, cand["gx"], cand["gy"], float(cand["w"]), float(cand["h"])):
                    cc.append(cand)
    cc.sort(key=lambda c: c["gx"])
    out: List[dict] = []
    for c in cc:
        if (out and abs(c["gx"] - out[-1]["gx"]) < 0.55 * max(c["w"], out[-1]["w"])
                and abs(c["gy"] - out[-1]["gy"]) < 0.04 * H):
            if c["a"] > out[-1]["a"]:
                out[-1] = c
        else:
            out.append(c)
    if len(out) >= 3:
        med = float(np.median([c["a"] for c in out]))
        out = [c for c in out if 0.35 * med <= c["a"] <= 2.2 * med]
    # 尺寸一致性：绿球直径取中位（修宽高差 1~2px）
    d_med = float(np.median([max(c["w"], c["h"]) for c in out])) if out else 0.0256 * W
    for c in out:
        c["d"] = d_med
    # 展开态：右侧牌库卡堆及草坪区（gx_n > 0.885，位于右下 PP 栏正下方）必定不是手牌，直接过滤
    if out and d_med / max(1.0, sw) >= 0.0205:
        out = [c for c in out
               if not (((c["gx"] - ox) / max(1.0, sw) > 0.885) and (c["gy"] / max(1.0, H) > 0.70))]

    # gy 弧线一致性：剔除偏离主手牌弧线过远、且横向孤立（间隙 > 2.2*pitch）的边缘噪点
    if len(out) >= 3:
        gxs_sorted = sorted(c["gx"] for c in out)
        diffs = [b - a for a, b in zip(gxs_sorted, gxs_sorted[1:]) if b - a > 1.0]
        if diffs:
            pitch = float(np.median(diffs))
            med_gy = float(np.median([c["gy"] for c in out]))
            gy_tol = max(0.22 * d_med, 0.015 * H)
            kept_arc = []
            for c in out:
                gap = min(abs(c["gx"] - o["gx"]) for o in out if o is not c)
                if gap > 2.2 * pitch and abs(c["gy"] - med_gy) > gy_tol:
                    continue
                kept_arc.append(c)
            if len(kept_arc) >= 2:
                out = kept_arc

    # 与 hand_count 交叉核验：空隙过大 / 边缘漏检时等距补锚
    hc = int(hud_hand_count) if hud_hand_count else 0
    cap = min(max(hc, len(out)), 10) if hc > 0 else len(out)

    def _ev(gx: float, gy: float) -> bool:
        r = 0.45 * d_med
        xa, xb = max(0, int(gx - r)), min(W, int(gx + r))
        ya, yb = max(0, int(gy - r)), min(H, int(gy + r))
        p = clean[ya:yb, xa:xb]
        if p.size == 0:
            return False
        hsv2 = cv2.cvtColor(p, cv2.COLOR_RGB2HSV)
        hh2 = hsv2[:, :, 0].astype(int); ss2 = hsv2[:, :, 1].astype(int); vv2 = hsv2[:, :, 2].astype(int)
        # 仅在局部暖翠绿占比达标时才允许补锚，防止在空背景/亮色场地上凭空多补手牌
        g120 = float(((hh2 >= 38) & (hh2 <= 64) & (ss2 >= 115) & (vv2 >= 120)).mean())
        if g120 >= 0.30:
            return True
        # 兼容被强烈白光洗白的真实费用球（mumu_042 第4张：球体 H≈51/S≈53/V≈250）：
        # 仅在 HUD 明确要求补足手牌数、且局部为暖绿染色的高亮白球时才放行
        if cap > len(out):
            b = float(((vv2 >= 190) & (ss2 <= 90)).mean())
            h_med = float(np.median(hh2)); s_med = float(np.median(ss2))
            if b >= 0.60 and 38 <= h_med <= 64 and s_med >= 35:
                return True
        return False
    guard = 0
    while len(out) < cap and guard < 4 and len(out) >= 2:
        guard += 1
        p = float(np.median(np.diff([c["gx"] for c in out])))
        if p < 8:
            break
        done = False
        for i in range(len(out) - 1):
            dx = out[i + 1]["gx"] - out[i]["gx"]
            if dx > 1.5 * p:
                k = max(1, int(round(dx / p)) - 1)
                gx = out[i]["gx"] + dx / (k + 1)
                gy = 0.5 * (out[i]["gy"] + out[i + 1]["gy"])
                if _ev(gx, gy):
                    out.insert(i + 1, {"gx": gx, "gy": gy, "d": d_med, "w": d_med, "h": d_med,
                                       "a": 0.65 * d_med * d_med, "src": "orb_interp"})
                    done = True
                    break
        if done:
            continue
        added = False
        for gx, gy, tag in ((out[-1]["gx"] + p, out[-1]["gy"], "orb_ext_r"),
                            (out[0]["gx"] - p, out[0]["gy"], "orb_ext_l")):
            if ox + 0.10 * sw <= gx <= ox + 0.94 * sw and _ev(gx, gy):
                out.append({"gx": gx, "gy": gy, "d": d_med, "w": d_med, "h": d_med,
                            "a": 0.5 * d_med * d_med, "src": tag})
                out.sort(key=lambda c: c["gx"])
                added = True
                break
        if not added:
            break
    out.sort(key=lambda c: c["gx"])
    # 补锚（等距外推/插值）的初始 gy 往往偏上（相邻手牌高度不齐）；
    # 用局部绿掩膜连通域质心做一次微调，否则费用球裁剪错位导致 3 误读 5。
    for a in out:
        if a.get("src") == "orb_cc":
            continue
        rg = 0.75 * d_med
        xa, xb = max(0, int(a["gx"] - rg)), min(W, int(a["gx"] + rg))
        ya, yb = max(0, int(a["gy"] - rg)), min(H, int(a["gy"] + rg))
        sub = clean[ya:yb, xa:xb]
        if sub.size == 0:
            continue
        hsv3 = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
        m3 = (((hsv3[:, :, 0].astype(int) >= 38) & (hsv3[:, :, 0].astype(int) <= 64)
               & (hsv3[:, :, 1].astype(int) >= 50) & (hsv3[:, :, 2].astype(int) >= 110)).astype(np.uint8))
        n3, _l3, st3, ct3 = cv2.connectedComponentsWithStats(m3, 8)
        best = None
        for j in range(1, n3):
            ar = int(st3[j, cv2.CC_STAT_AREA])
            if ar >= 0.25 * np.pi * (0.5 * d_med) ** 2 and st3[j, cv2.CC_STAT_WIDTH] <= 1.4 * d_med \
                    and st3[j, cv2.CC_STAT_HEIGHT] <= 1.4 * d_med:
                if best is None or ar > best[0]:
                    best = (ar, j)
        if best is not None and best[0] <= 2.2 * np.pi * (0.5 * d_med) ** 2:
            cx, cy = float(ct3[best[1]][0]) + xa, float(ct3[best[1]][1]) + ya
            if abs(cx - a["gx"]) <= 0.55 * d_med and abs(cy - a["gy"]) <= 0.55 * d_med:
                a["gx"], a["gy"] = cx, cy
                a["refined"] = True
    out.sort(key=lambda c: c["gx"])
    return out, d_med


def build_hand_boxes(clean: np.ndarray, anchors: Sequence[dict]) -> List[dict]:
    """由绿球锚点重建每张手牌的卡框/可见右边界/费用/卡名/插画裁剪框（像素）。"""
    H, W = clean.shape[:2]
    geo: List[dict] = []
    for i, a in enumerate(anchors):
        d = float(a.get("d") or max(a["w"], a["h"]))
        bw = d / ORB_DIAM_RATIO
        bh = bw / CARD_ASPECT
        x0 = a["gx"] - ORB_OFF_X * bw
        y0 = a["gy"] - ORB_OFF_Y * bh
        x1 = x0 + bw
        y1 = y0 + bh
        geo.append({"i": i, "gx": a["gx"], "gy": a["gy"], "d": d, "bw": bw, "bh": bh,
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1, "orb_src": a.get("src", "orb")})
    for i, g in enumerate(geo):
        if i + 1 < len(geo):
            next_x0 = geo[i + 1]["x0"]
            vis_x1 = min(g["x1"], next_x0 + VIS_OVERLAP * g["bw"])
        else:
            vis_x1 = g["x1"]
        g["vis_x1"] = max(g["x0"] + 0.20 * g["bw"], vis_x1)
        g["vis_w"] = g["vis_x1"] - g["x0"]
        g["expose"] = g["vis_w"] / max(1.0, g["bw"])
        bw, bh = g["bw"], g["bh"]
        x0, y0 = g["x0"], g["y0"]
        # 像素裁剪（clamp）
        def _cr(xa: float, ya: float, xb: float, yb: float) -> List[int]:
            return [int(round(max(0, min(W, xa)))), int(round(max(0, min(H, ya)))),
                    int(round(max(0, min(W, xb)))), int(round(max(0, min(H, yb))))]
        g["box"] = _cr(x0, y0, g["x1"], g["y1"])
        g["box_vis"] = _cr(x0, y0, g["vis_x1"], g["y1"])
        g["cost_rect"] = _cr(x0 + COST_RECT[0] * bw, y0 + COST_RECT[1] * bh,
                             x0 + COST_RECT[2] * bw, y0 + COST_RECT[3] * bh)
        nx0 = max(x0 + NAME_X0 * bw, x0 + 0.20 * g["vis_w"])
        g["name_rect"] = _cr(nx0, y0 + NAME_Y[0] * bh, g["vis_x1"], y0 + NAME_Y[1] * bh)
        g["art_rect"] = _cr(x0 + ART_X0 * bw, y0 + ART_Y[0] * bh, g["vis_x1"], y0 + ART_Y[1] * bh)
        g["name_vis_w_px"] = float(g["vis_x1"] - nx0)
    return geo


def _crop_px(clean: np.ndarray, r: Sequence[int]) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in r]
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros((4, 4, 3), dtype=np.uint8)
    return np.ascontiguousarray(clean[y0:y1, x0:x1])


# ---------------------------------------------------------------------------
# 2) OCR：费用 + 卡名条
# ---------------------------------------------------------------------------
def _ocr_costs(cost_crops: Sequence[np.ndarray]) -> List[dict]:
    """费用球数字：FastRec(kind=atk) 为主（小绿球上最稳，实测 4 误读 1/0 时 atk 通道全对），
    DigitCRNN 与 FastRec(kind=stat) 为辅。"""
    n = len(cost_crops)
    out = [{"cost": None, "conf": 0.0, "src": None, "crnn": ("", 0.0), "fast": ("", 0.0), "fast_atk": ("", 0.0)}
           for _ in range(n)]
    if n == 0:
        return out
    try:
        cr = _crnn().predict_batch(list(cost_crops))
    except Exception:  # noqa: BLE001
        cr = [("", 0.0)] * n
    try:
        fa = _fastrec().predict_batch(list(cost_crops), kinds=["both"] * n)
    except Exception:  # noqa: BLE001
        fa = [("", 0.0)] * n
    try:
        fa2 = _fastrec().predict_batch(list(cost_crops), kinds=["atk"] * n)
    except Exception:  # noqa: BLE001
        fa2 = [("", 0.0)] * n

    def _v(t: str) -> Optional[int]:
        v = _parse_int(t)
        return v if (v is not None and 0 <= v <= 12) else None

    for i in range(n):
        ct, cc = str(cr[i][0]), float(cr[i][1])
        ft, fc = str(fa[i][0]), float(fa[i][1])
        at, ac = str(fa2[i][0]), float(fa2[i][1])
        va, vf, vc = _v(at), _v(ft), _v(ct)
        out[i]["crnn"] = (ct, round(cc, 3)); out[i]["fast"] = (ft, round(fc, 3)); out[i]["fast_atk"] = (at, round(ac, 3))
        # 冲突裁决（实测三类）：
        # 1) CRNN 高置信非 0/1 数字（如 5 .999）可信，FastRec(atk) 会把 5 误读 3 → 优先 CRNN；
        # 2) CRNN 读成 0/1 时不可靠（4 误读 1/0，置信 0.90–0.98）→ 用 FastRec(atk) 的 4；
        # 3) 其余以 FastRec(atk)（置信≥0.30）为主，CRNN/FastRec(stat) 兜底。
        crnn_strong = vc is not None and cc >= 0.90 and vc not in (0, 1)
        atk_strong = va is not None and ac >= 0.30
        if crnn_strong:
            out[i].update(cost=vc, conf=cc, src="crnn")
        elif atk_strong:
            out[i].update(cost=va, conf=ac, src="fast_atk")
        elif vc is not None and cc >= 0.50:
            out[i].update(cost=vc, conf=cc, src="crnn")
        elif vf is not None and fc >= 0.30:
            out[i].update(cost=vf, conf=fc, src="fast")
        elif va is not None:
            out[i].update(cost=va, conf=ac, src="fast_atk_weak")
        elif vc is not None:
            out[i].update(cost=vc, conf=cc, src="crnn_weak")
        elif vf is not None:
            out[i].update(cost=vf, conf=fc, src="fast_weak")
    return out


def _ocr_names(name_crops: Sequence[np.ndarray], vis_widths: Sequence[float]) -> List[dict]:
    n = len(name_crops)
    out = [{"text": "", "conf": 0.0, "skipped": False} for _ in range(n)]
    idxs = []
    for i in range(n):
        c = name_crops[i]
        if c is None or c.size == 0 or c.shape[0] < 4 or c.shape[1] < 6 or vis_widths[i] < NAME_MIN_VIS_W_PX:
            out[i]["skipped"] = True
            continue
        idxs.append(i)
    if not idxs:
        return out
    try:
        res = _fastrec().predict_batch([name_crops[i] for i in idxs], kinds=["hand_name"] * len(idxs))
    except Exception:  # noqa: BLE001
        res = [("", 0.0)] * len(idxs)
    for j, i in enumerate(idxs):
        t, c = res[j]
        out[i] = {"text": str(t or "").strip(), "conf": round(float(c), 3), "skipped": False}
    return out


# ---------------------------------------------------------------------------
# 3) 三路融合
# ---------------------------------------------------------------------------
_PUNCT_RE = re.compile(r"[\s·・•《》〈〉()（）\[\]【】\-—–…\.\*,，。:：;/、'\"“”‘’!?！？]")


def norm_name(s: str) -> str:
    return _PUNCT_RE.sub("", str(s or ""))


def _n_han(s: str) -> int:
    return sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")


@functools.lru_cache(maxsize=200000)
def _name_match_cached(text_norm: str, cand_name_raw: str) -> float:
    nm = norm_name(cand_name_raw)
    if not nm:
        return 0.0
    variants = [nm]
    parts = re.split(r"[·・]", str(cand_name_raw))
    if len(parts) >= 2:
        main = norm_name(parts[0])
        if main and main != nm:
            variants.append(main)
    best = 0.0
    for v in variants:
        r_full = difflib.SequenceMatcher(None, text_norm, v).ratio()
        head = v[:min(len(v), len(text_norm) + 1)]
        r_head = difflib.SequenceMatcher(None, text_norm, head).ratio()
        r = max(r_full, r_head)
        if len(text_norm) >= 2 and (v.startswith(text_norm) or text_norm in v):
            r = max(r, 0.92)
        elif len(text_norm) >= 2 and len(v) > 2 and v.startswith(text_norm[:-1]):
            r = max(r, 0.80)
        best = max(best, r)
    return float(best)


def name_match_score(text_norm: str, cand_name_raw: str) -> float:
    """OCR 文本归一化串 vs 候选卡名（原样）的相似度 0..1（支持前缀/别名主体）。
    带 LRU 缓存与零公共字符快速剪枝：无任何公共字符时 SequenceMatcher 比值必为 0。"""
    if not text_norm or not cand_name_raw:
        return 0.0
    nm = norm_name(cand_name_raw)
    if not nm:
        return 0.0
    # 轻量剪枝：无公共字符（忽略大小写）不可能产生正向匹配分
    if not (set(text_norm.lower()) & set(nm.lower())):
        return 0.0
    return _name_match_cached(text_norm, cand_name_raw)


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def fuse_hand_slot(vis_map: Dict[int, float], ocr_text: str, cost: Optional[int], cost_conf: float,
                   card_meta: Dict[int, dict], candidate_ids: Iterable[int], topk: int = 8) -> List[dict]:
    """单槽三路融合：返回 topk 列表（按 score 降序）。"""
    cand = [int(c) for c in candidate_ids]
    t = norm_name(ocr_text)
    n_han = _n_han(t)
    name_scores: Dict[int, float] = {}
    prefix_hits: set = set()
    if n_han >= 2:
        for cid in cand:
            nm = str((card_meta.get(cid) or {}).get("name") or "")
            ns = name_match_score(t, nm)
            name_scores[cid] = ns
            if ns >= PREFIX_THR:
                prefix_hits.add(cid)

    scored: List[Tuple[float, int, float, float]] = []
    for cid in cand:
        vs = float(vis_map.get(cid, 0.0))
        vnorm = _clip01((vs - VIS_LO) / (VIS_HI - VIS_LO))
        if n_han >= 2:
            ns = name_scores.get(cid, 0.0)
            nnorm = _clip01((ns - NAME_LO) / (NAME_HI - NAME_LO)) if ns > 0 else 0.0
            comp = W_VIS * vnorm + W_NAME * nnorm
        else:
            nnorm = 0.0
            comp = vnorm
        meta = card_meta.get(cid) or {}
        if cost is not None and cost_conf >= COST_CONF_MIN and meta.get("cost") is not None:
            try:
                comp += COST_AGREE if int(meta["cost"]) == int(cost) else COST_DISAGREE
            except Exception:  # noqa: BLE001
                pass
        if prefix_hits:
            comp += PREFIX_HIT if cid in prefix_hits else PREFIX_MISS
        scored.append((comp, cid, vnorm, nnorm))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out: List[dict] = []
    for comp, cid, vnorm, nnorm in scored[:max(1, topk)]:
        m = card_meta.get(cid) or {}
        out.append({"card_id": int(cid), "name": str(m.get("name") or ""),
                    "score": round(float(comp), 4), "visual_norm": round(vnorm, 4),
                    "name_norm": round(nnorm, 4), "cost": m.get("cost"), "card_type": m.get("card_type"),
                    "class_id": m.get("class_id"), "is_evolved": False})
    return out


def filter_hand_slots(slots: Sequence[dict], hud_hand_count: Optional[int] = None) -> List[dict]:
    """手牌槽位硬拒识 + 按有效 HUD 手牌数裁剪多余低分边缘槽位。
    1) 综合分 <0.22 或 (visual_norm<0.08 且 name_norm<0.15) 的纯背景幻觉槽位直接丢弃；
    2) 剩余槽位数超过合法 hud_hand_count(1..10) 时，优先移除最右端 score<0.40 的槽位，
       否则按综合分由低到高（同分右端优先）剔除，并重排 index。"""
    kept: List[dict] = []
    for s in slots:
        top = (s.get("topk") or [])
        best = top[0] if top and isinstance(top[0], dict) else {}
        score = float(s.get("score") if s.get("score") is not None else 0.0)
        vnorm = float(best.get("visual_norm") or 0.0)
        nnorm = float(best.get("name_norm") or 0.0)
        if score < 0.22 or (vnorm < 0.08 and nnorm < 0.15):
            continue
        kept.append(s)
    try:
        hc = int(hud_hand_count) if hud_hand_count is not None else 0
    except Exception:  # noqa: BLE001
        hc = 0
    if 1 <= hc <= 10:
        while len(kept) > hc:
            low_right = [i for i, s in enumerate(kept) if float(s.get("score") or 0.0) < 0.40]
            if low_right:
                pick = max(low_right)
            else:
                pick = min(range(len(kept)),
                           key=lambda i: (float(kept[i].get("score") or 0.0), -i))
            kept.pop(pick)
    for j, s in enumerate(kept):
        s["index"] = j
    return kept


# ---------------------------------------------------------------------------
# 4) 主入口
# ---------------------------------------------------------------------------
def parse_hand(clean: np.ndarray, ctx, hud: Optional[dict] = None, class_id: Optional[int] = None,
               deck_ids: Optional[Sequence[int]] = None, matcher: Optional[LocalMatcher] = None,
               topk: int = 8, use_ocr: bool = True) -> dict:
    """绿球锚定手牌解析。返回 {"n", "slots":[...], "cost_orbs":[...], "ms", "pool", "deck_mode"}。"""
    t0 = time.perf_counter()
    m = matcher or get_matcher()
    meta = m.meta
    hud_hand_count = None
    if hud:
        try:
            hud_hand_count = (hud.get("me") or {}).get("hand_count")
        except Exception:  # noqa: BLE001
            hud_hand_count = None
    anchors, d_med = detect_cost_orbs(clean, ctx, hud_hand_count)
    geo = build_hand_boxes(clean, anchors)

    # 候选池：主卡组白名单（40 张上限）或 职业+中立全池
    deck_mode = False
    if deck_ids:
        seen, dl = set(), []
        for c in deck_ids:
            c = int(c)
            if c in meta and c not in seen:
                seen.add(c); dl.append(c)
            if len(dl) >= 40:
                break
        # 自动并入同职业及中立衍生物（is_token == True），避免 40 张白名单遗漏 token 卡
        for cid_t, mt in m.meta.items():
            if not mt.get("is_token"):
                continue
            cl = int(mt.get("class_id") or 0)
            if class_id is None or cl in (0, int(class_id)):
                cid_t = int(cid_t)
                if cid_t not in seen:
                    seen.add(cid_t)
                    dl.append(cid_t)
        cand_ids = dl
        deck_mode = True
    else:
        idx = m.pool_template_idx(kind="hand", class_id=class_id, candidate_ids=None)
        seen = set()
        cand_ids = []
        for ti in idx.tolist():
            cid = int(m.card_id[ti])
            if cid not in seen:
                seen.add(cid); cand_ids.append(cid)

    slots: List[dict] = []
    for g in geo:
        cost_crop = _crop_px(clean, g["cost_rect"])
        name_crop = _crop_px(clean, g["name_rect"])
        art_crop = _crop_px(clean, g["art_rect"])
        slots.append({"index": g["i"], "geo": g, "cost_crop": cost_crop, "name_crop": name_crop,
                      "art_crop": art_crop, "orb": {"gx": round(g["gx"], 1), "gy": round(g["gy"], 1),
                                                    "d": round(g["d"], 1), "src": g["orb_src"]}})

    # --- OCR 批量 ---
    costs = _ocr_costs([s["cost_crop"] for s in slots]) if (use_ocr and slots) else \
        [{"cost": None, "conf": 0.0, "src": None, "crnn": ("", 0.0), "fast": ("", 0.0), "fast_atk": ("", 0.0)} for _ in slots]
    names = _ocr_names([s["name_crop"] for s in slots], [s["geo"]["name_vis_w_px"] for s in slots]) \
        if (use_ocr and slots) else [{"text": "", "conf": 0.0, "skipped": True} for _ in slots]

    # --- 视觉 Dense-Patch 批量编码 ---
    vis_maps: List[Dict[int, float]] = []
    if slots:
        patches, cls, _dev = encode_dense([s["art_crop"] for s in slots], device=m.device, batch_size=max(1, len(slots)))
        for i in range(len(slots)):
            vis_maps.append(m.score_map(patches[i], cls[i], kind="hand", class_id=class_id,
                                        candidate_ids=(cand_ids if deck_mode else None)))
    else:
        patches = None

    # --- 逐槽融合 ---
    out_slots: List[dict] = []
    for i, s in enumerate(slots):
        g = s["geo"]
        c = costs[i]; nm = names[i]
        eff_cost_conf = c["conf"] if c["src"] != "fast_atk" else max(float(c["conf"]), 0.75)
        top = fuse_hand_slot(vis_maps[i], nm["text"], c["cost"], eff_cost_conf, meta, cand_ids, topk=topk)
        best = top[0] if top else None
        out_slots.append({
            "index": i,
            "orb": s["orb"],
            "box": g["box"], "box_vis": g["box_vis"], "vis_x1": round(g["vis_x1"], 1),
            "name_rect": g["name_rect"], "cost_rect": g["cost_rect"], "art_rect": g["art_rect"],
            "vis_w": round(g["vis_w"], 1), "expose": round(g["expose"], 3),
            "bw": round(g["bw"], 1), "bh": round(g["bh"], 1),
            "cost": c["cost"], "cost_conf": c["conf"], "cost_src": c["src"],
            "cost_crnn": c["crnn"], "cost_fast": c["fast"], "cost_fast_atk": c["fast_atk"],
            "name_ocr": nm["text"], "name_conf": nm["conf"], "name_skipped": nm["skipped"],
            "visual_top": sorted(((cid, round(sc, 4)) for cid, sc in vis_maps[i].items()),
                                 key=lambda x: -x[1])[:5] if i < len(vis_maps) else [],
            "card_id": best["card_id"] if best else None,
            "name": best["name"] if best else None,
            "score": best["score"] if best else None,
            "topk": top,
            "alternatives": top[1:topk],
        })
    out_slots = filter_hand_slots(out_slots, hud_hand_count)
    ms = (time.perf_counter() - t0) * 1000.0
    sw_h = float(getattr(ctx, "sw", 1.0) or 1.0)
    geo_ex = [float(g.get("expose") or 0.0) for g in geo]
    geo_bw = [float(g.get("bw") or 0.0) for g in geo]
    # 收起态手牌：卡宽明显偏小（d_med/sw≈0.017 vs 展开态≈0.026）或仅露极窄左缘
    compact = bool(
        (d_med > 0 and (float(d_med) / sw_h < 0.0205 or (geo_bw and float(np.median(geo_bw)) / sw_h < 0.068)))
        or (geo_ex and float(np.median(geo_ex)) < 0.35)
    )
    return {"n": len(out_slots), "slots": out_slots, "d_med": round(d_med, 1), "hud_hand_count": hud_hand_count,
            "compact": compact, "deck_mode": deck_mode, "n_pool": len(cand_ids), "ms": round(ms, 2)}


def draw_hand_overlay(clean: np.ndarray, hand: dict) -> np.ndarray:
    """在 clean 上画：绿球锚点、卡框、可见截断框（品红）、卡名条（蓝）、识别结果文本。"""
    vis = clean.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for s in hand.get("slots", []):
        g = s.get("_geo") or None
        x0, y0, x1, y1 = [int(v) for v in s["box_vis"]]
        cv2.rectangle(vis, (x0, y0), (x1, min(vis.shape[0] - 1, y1)), (255, 0, 220), 2)
        gx, gy = int(round(s["orb"]["gx"])), int(round(s["orb"]["gy"]))
        cv2.circle(vis, (gx, gy), int(round(s["orb"]["d"] * 0.5)), (0, 255, 0), 2)
        nr = s.get("name_rect")
        if nr:
            nx0, ny0, nx1, ny1 = [int(v) for v in nr]
            cv2.rectangle(vis, (nx0, ny0), (nx1, ny1), (0, 140, 255), 1)
        lab = f"#{s['index']} c={s['cost']} {s.get('name') or '?'} ({s.get('score')})"
        ty = max(12, y0 - 4)
        cv2.putText(vis, lab, (x0, ty), font, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# CLI 自测
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    from vision_v3.canvas import prepare_canvas
    from vision_v3.hud_v3 import extract_hud

    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="*", default=None)
    ap.add_argument("--class-id", type=int, default=None)
    ap.add_argument("--deck", default=None, help="逗号分隔 card_id 白名单")
    args = ap.parse_args()
    src = os.path.join(LIVE_DIR, "samples", "eval_frames")
    files = args.frames or ["初期回合.png", "终盘.png", "超进化回合.png", "宽屏对战界面.png", "窄屏界面.png",
                            "mumu_042_early.png", "mumu_078_crystal_amulet.png", "mumu_146_evolve_newunit.png",
                            "mumu_170_hand8.png", "mumu_194_3amulets.png", "mumu_266_pp0_enemy.png"]
    deck = [int(x) for x in args.deck.split(",")] if args.deck else None
    for fn in files:
        p = fn if os.path.isabs(fn) else os.path.join(src, fn)
        if not os.path.exists(p):
            continue
        bgr = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        clean, ctx = prepare_canvas(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        try:
            hud = extract_hud(clean, ctx)
        except Exception:  # noqa: BLE001
            hud = None
        hand = parse_hand(clean, ctx, hud=hud, class_id=args.class_id, deck_ids=deck)
        print(f"== {fn} n={hand['n']} hud_hand={hand['hud_hand_count']} pool={hand['n_pool']} {hand['ms']:.1f}ms")
        for s in hand["slots"]:
            print(f"  #{s['index']} orb=({s['orb']['gx']:.0f},{s['orb']['gy']:.0f},{s['orb']['src']}) cost={s['cost']}({s['cost_src']}:{s['cost_conf']}) "
                  f"name_ocr={s['name_ocr']!r}({s['name_conf']}) -> {s['card_id']} {s['name']} score={s['score']} "
                  f"| top3={[(t['card_id'], t['name'], t['score']) for t in s['topk'][:3]]}")