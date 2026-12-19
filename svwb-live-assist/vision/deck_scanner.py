# -*- coding: utf-8 -*-
"""游戏内「牌组预览 / 编辑牌组」页面视觉解析器（支持任意宽高比窗口与未合并同名卡）。

流程：
1. prepare_canvas() 自动去黑边并严格等比缩放到内切 16:9 = 1280x720 基准；
2. 顶部 OCR 提取职业、8 档费用曲线（≤1..8+）、类型统计（随从/法术/护符）与总张数（40/40）；
3. 下方卡牌网格区通过绿色费用圆球（HSV 亮绿圆斑）聚类定位行与每张卡格，并补全缺失位；
4. 单卡格三信号融合：卡画 NCC（CardIndex，覆盖 887 基础+异画）+ 卡名条批量 OCR + 费用圆球数字；
5. 右上角 ×1/×2/×3 徽章识别，并按 card_id 自动合并同名基础/闪卡/异画卡（单卡上限 3）；
6. 与顶部页面统计逐项交叉校验，输出 diffs 与中文摘要。
"""
from __future__ import annotations

import os
import re
import time
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import hud_reader as hud
from . import roi_config as roi
from .card_index import ART_CROP, CardIndex
from .ocr_digits import OCRDigits

CLASS_NAMES_7: Dict[int, str] = {
    1: "精灵",
    2: "皇家护卫",
    3: "巫师",
    4: "龙族",
    5: "梦魇",
    6: "主教",
    7: "超越者",
}

CURVE_LABELS = ("≤1", "2", "3", "4", "5", "6", "7", "8+")
TYPE_NAMES = ("随从", "法术", "护符")


def _card_meta_map() -> Dict[int, dict]:
    import advisor
    return advisor.CARD_META


def _safe_crop_px(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    H, W = img.shape[:2]
    xa = max(0, min(W - 2, int(x0)))
    ya = max(0, min(H - 2, int(y0)))
    xb = max(xa + 2, min(W, int(x1)))
    yb = max(ya + 2, min(H, int(y1)))
    return np.ascontiguousarray(img[ya:yb, xa:xb])


def _read_top_stats(proc: np.ndarray, ctx: roi.LayoutContext, ocr: OCRDigits) -> dict:
    """识别卡组预览页顶部：职业、8 档费用曲线、随从/法术/护符统计、页面总张数。"""
    W, H = float(ctx.W), float(ctx.H)
    ox, oy, sw, sh = ctx.ox, ctx.oy, ctx.sw, ctx.sh

    # 1) 左上职业名（全幅放宽到 full x ∈ [0.04, 0.30]，兼容 21:9 左移与 4:3/16:9）
    r_cls = [
        0.04,
        max(0.0, (oy + 0.03 * sh) / H),
        0.26,
        min(1.0, (0.20 * sh) / H),
    ]
    # 2) 费用曲线 8 档数字条（只裁柱顶数字区域提高召回）
    r_curve_num = [
        max(0.0, (ox + 0.365 * sw) / W),
        max(0.0, (oy + 0.065 * sh) / H),
        min(1.0, (0.205 * sw) / W),
        min(1.0, (0.065 * sh) / H),
    ]
    # 3) 费用曲线下方 <1..8> 标签条 + 类型统计 + 40/40（x 从 0.545*sw 起避开曲线最右柱数字）
    r_types = [
        max(0.0, (ox + 0.545 * sw) / W),
        max(0.0, (oy + 0.060 * sh) / H),
        min(1.0, (0.205 * sw) / W),
        min(1.0, (0.210 * sh) / H),
    ]
    c_cls = roi.crop_norm(proc, r_cls)
    c_num = roi.crop_norm(proc, r_curve_num)
    c_typ = roi.crop_norm(proc, r_types)

    t_cls = ocr.recognize_crop(c_cls, upscale=2)
    t_num = ocr.recognize_crop(c_num, upscale=4)
    t_typ = ocr.recognize_crop(c_typ, upscale=3)

    # ---- 解析职业 ----
    class_id: Optional[int] = None
    cls_text = " ".join(str(t.get("text") or "") for t in t_cls)
    for cid, cname in CLASS_NAMES_7.items():
        if cname in cls_text:
            class_id = cid
            break
    if class_id is None:
        # 容错常见单字/错别字（如「超越者」/「皇室」/「妖精」等）
        aliases = {1: ("精灵",), 2: ("皇家",), 3: ("巫师",), 4: ("龙族",), 5: ("梦魇",), 6: ("主教",), 7: ("超越",)}
        for cid, kws in aliases.items():
            if any(k in cls_text for k in kws):
                class_id = cid
                break

    # ---- 解析 8 档费用曲线 ----
    cost_curve: Optional[List[Optional[int]]] = None
    if c_num.size > 0 and t_num:
        nw = float(c_num.shape[1] * 4)
        bins: List[Optional[int]] = [None] * 8
        # 8 根柱子从左到右等距分布（实测柱中心约在 0.075..0.925）
        bin_centers = [0.075 + i * (0.850 / 7.0) for i in range(8)]
        cand_nums: List[Tuple[float, int]] = []
        for t in t_num:
            txt = unicodedata.normalize("NFKC", str(t.get("text") or "")).strip()
            bx = t["box"]
            cx_n = ((bx[0] + bx[2]) * 0.5) / max(1.0, nw)
            for d in re.findall(r"\d+", txt):
                v = int(d)
                if 0 <= v <= 40:
                    cand_nums.append((cx_n, v))
        for cx_n, v in cand_nums:
            bi = min(range(8), key=lambda i: abs(bin_centers[i] - cx_n))
            if bins[bi] is None:
                bins[bi] = v
        if sum(1 for x in bins if x is not None) >= 5:
            cost_curve = bins

    # ---- 解析类型统计与总张数（40/40）----
    type_counts: Dict[str, Optional[int]] = {k: None for k in TYPE_NAMES}
    page_total: Optional[int] = None
    if c_typ.size > 0 and t_typ:
        th = float(c_typ.shape[0] * 3)
        lbl_items: Dict[str, Tuple[float, float]] = {}
        num_items: List[Tuple[float, float, int]] = []
        for t in t_typ:
            txt = unicodedata.normalize("NFKC", str(t.get("text") or "")).strip()
            bx = t["box"]
            cx_t = (bx[0] + bx[2]) * 0.5
            cy_t = (bx[1] + bx[3]) * 0.5
            m_tot = re.search(r"(\d{1,2})\s*[/／]\s*40", txt)
            if m_tot:
                page_total = int(m_tot.group(1))
            for k in TYPE_NAMES:
                if k in txt:
                    lbl_items[k] = (cx_t, cy_t)
            # 纯数字或不含斜杠/类型名的短数字 token
            if "/" not in txt and "／" not in txt:
                ds = re.findall(r"\d+", txt)
                if len(ds) == 1 and 0 <= int(ds[0]) <= 40:
                    num_items.append((cx_t, cy_t, int(ds[0])))
        for k, (lx, ly) in lbl_items.items():
            best_v: Optional[int] = None
            best_dy = 0.08 * th
            for nx, ny, val in num_items:
                if nx <= lx:
                    continue
                dy = abs(ny - ly)
                if dy < best_dy:
                    best_dy = dy
                    best_v = val
            if best_v is not None:
                type_counts[k] = best_v

    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES_7.get(class_id) if class_id else None,
        "cost_curve": cost_curve,
        "type_counts": type_counts,
        "page_total": page_total,
        "raw_text": {
            "class": cls_text,
            "curve": [t.get("text") for t in t_num],
            "types": [t.get("text") for t in t_typ],
        },
    }


def _detect_card_slots(proc: np.ndarray, ctx: roi.LayoutContext) -> Tuple[List[dict], dict]:
    """通过左上绿色费用圆球聚类检测卡牌网格，并补全缺失卡格与计算裁剪尺寸。"""
    H, W = proc.shape[:2]
    ox, oy, sw, sh = ctx.ox, ctx.oy, ctx.sw, ctx.sh
    hsv = cv2.cvtColor(proc[:, :, :3], cv2.COLOR_RGB2HSV)
    green = ((hsv[:, :, 0] >= 34) & (hsv[:, :, 0] <= 84) & (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 95)).astype(np.uint8)
    # 全幅横向 [0.005, 0.995] + 纵向 [0.28, 0.925]（避开底部导航栏 y ∈ [0.925, 0.99]）
    x_lo = int(round(0.005 * W))
    x_hi = int(round(0.995 * W))
    y_lo = int(max(round(0.28 * H), oy + 0.26 * sh))
    y_hi = int(min(round(0.925 * H), oy + 0.925 * sh))
    green[:, :x_lo] = 0
    green[:, x_hi:] = 0
    green[:y_lo, :] = 0
    green[y_hi:, :] = 0

    num, _lbl, stats, centroids = cv2.connectedComponentsWithStats(green)
    min_sz = max(10, int(round(0.020 * sh)))
    max_sz = max(min_sz + 8, int(round(0.068 * sh)))
    min_area = max(60, int(round(0.00028 * sh * sh)))

    raw_orbs: List[dict] = []
    for i in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[i])
        if min_sz <= w <= max_sz and min_sz <= h <= max_sz and area >= min_area:
            ratio = w / float(max(1, h))
            if 0.60 <= ratio <= 1.60:
                raw_orbs.append({
                    "cx": float(centroids[i][0]),
                    "cy": float(centroids[i][1]),
                    "ow": float(w),
                    "oh": float(h),
                })

    # 按 y 聚类成行
    row_tol = max(18.0, 0.08 * sh)
    raw_orbs.sort(key=lambda o: o["cy"])
    rows: List[List[dict]] = []
    for o in raw_orbs:
        placed = False
        for r in rows:
            ry = float(np.mean([p["cy"] for p in r]))
            if abs(o["cy"] - ry) < row_tol:
                r.append(o)
                placed = True
                break
        if not placed:
            rows.append([o])
    # 过滤单点孤立噪声行（若存在 >=2 颗圆球的主行）
    multi_rows = [r for r in rows if len(r) >= 2]
    if multi_rows:
        rows = multi_rows
    for r in rows:
        r.sort(key=lambda o: o["cx"])

    # 过滤掉偏离该行真实费用球水平线过远的插画内绿斑，再按 y 与网格重整
    refined_rows: List[List[dict]] = []
    y_line_tol = max(8.0, 0.025 * sh)
    for r in rows:
        ry_med = float(np.median([o["cy"] for o in r]))
        kept = [o for o in r if abs(o["cy"] - ry_med) <= y_line_tol]
        if kept:
            refined_rows.append(kept)
    rows = refined_rows

    # 计算相邻列距 dx（同卡格间距）与卡片宽高
    dxs: List[float] = []
    ows: List[float] = []
    ohs: List[float] = []
    for r in rows:
        for o in r:
            ows.append(o["ow"])
            ohs.append(o["oh"])
        for a, b in zip(r, r[1:]):
            d = b["cx"] - a["cx"]
            if 0.14 * sh <= d <= 0.30 * sh:
                dxs.append(d)

    dx = float(np.median(dxs)) if dxs else (0.207 * sh)
    ow_med = float(np.median(ows)) if ows else (0.042 * sh)
    oh_med = float(np.median(ohs)) if ohs else (0.042 * sh)
    cw = max(0.14 * sh, min(0.24 * sh, 0.913 * dx))
    ch = cw * (343.0 / 265.0)

    # 行内缺球补全（局部遮挡/漏检时按 dx 插值）
    filled_orbs: List[dict] = []
    if rows:
        for ri, r in enumerate(rows):
            ry = float(np.median([o["cy"] for o in r]))
            # 同行内去重过近误检：优先保留更靠近整行中线 ry 的圆球
            clean: List[dict] = []
            for o in r:
                if clean and abs(o["cx"] - clean[-1]["cx"]) < 0.55 * dx:
                    if abs(o["cy"] - ry) < abs(clean[-1]["cy"] - ry):
                        clean[-1] = o
                    continue
                clean.append(o)
            for idx_o, o in enumerate(clean):
                filled_orbs.append(o)
                if idx_o + 1 < len(clean):
                    gap = clean[idx_o + 1]["cx"] - o["cx"]
                    steps = int(round(gap / dx))
                    if 2 <= steps <= 5:
                        for k in range(1, steps):
                            nx = o["cx"] + k * (gap / float(steps))
                            filled_orbs.append({
                                "cx": nx, "cy": ry, "ow": ow_med, "oh": oh_med, "interpolated": True,
                            })
        # 检查是否还缺少行尾（比如第二行右边某张被遮挡）——仅当纹理方差足够才补
        max_cols = max(len(r) for r in rows) if rows else 0
        if len(rows) >= 2 and max_cols >= 4:
            row0_xs = [o["cx"] for o in rows[0]]
            for ri, r in enumerate(rows):
                ry = float(np.median([o["cy"] for o in r]))
                # 若第 ri 行缺失第 0 列或中间列，按行0对齐检查纹理方差
                for col_x in row0_xs:
                    if any(abs(o["cx"] - col_x) < 0.45 * dx for o in filled_orbs if abs(o["cy"] - ry) < row_tol):
                        continue
                    # 仅补中间空位或行尾有卡图的空位
                    x0_t = int(round(col_x - 0.10 * cw))
                    y0_t = int(round(ry - 0.08 * ch))
                    patch = _safe_crop_px(proc, x0_t + 0.18 * cw, y0_t + 0.28 * ch, x0_t + 0.82 * cw, y0_t + 0.78 * ch)
                    if patch.size > 0 and float(patch.std()) > 26.0:
                        filled_orbs.append({
                            "cx": col_x, "cy": ry, "ow": ow_med, "oh": oh_med, "interpolated": True,
                        })
    else:
        # 完全未检测到绿球时的 2x9 标准布局兜底（按纹理方差过滤末尾空位）
        cw = 0.188 * sh
        ch = cw * (343.0 / 265.0)
        dx = cw / 0.913
        ow_med = oh_med = 0.042 * sh
        row_ys = [oy + 0.385 * sh, oy + 0.673 * sh]
        start_x = ox + 0.009 * sw
        for ry in row_ys:
            for ci in range(9):
                ocx = start_x + ci * dx
                if ocx + 0.85 * cw > W:
                    continue
                x0_t = int(round(ocx - 0.10 * cw))
                y0_t = int(round(ry - 0.08 * ch))
                patch = _safe_crop_px(proc, x0_t + 0.18 * cw, y0_t + 0.28 * ch, x0_t + 0.82 * cw, y0_t + 0.78 * ch)
                if patch.size > 0 and float(patch.std()) > 22.0:
                    filled_orbs.append({"cx": ocx, "cy": ry, "ow": ow_med, "oh": oh_med, "interpolated": True})

    filled_orbs.sort(key=lambda o: (round(o["cy"] / max(20.0, 0.09 * sh)), o["cx"]))
    slots: List[dict] = []
    for idx, o in enumerate(filled_orbs):
        ocx, ocy = o["cx"], o["cy"]
        ow, oh = o["ow"], o["oh"]
        x0 = ocx - 0.10 * cw
        y0 = ocy - 0.08 * ch
        slots.append({
            "slot_index": idx,
            "ocx": ocx,
            "ocy": ocy,
            "ow": ow,
            "oh": oh,
            "x0": x0,
            "y0": y0,
            "cw": cw,
            "ch": ch,
            "interpolated": bool(o.get("interpolated", False)),
        })
    geom_info = {
        "rows": len(rows),
        "dx": round(dx, 2),
        "cw": round(cw, 2),
        "ch": round(ch, 2),
        "raw_orbs": len(raw_orbs),
        "total_slots": len(slots),
    }
    return slots, geom_info


def _parse_badge_count(texts: Sequence[str]) -> int:
    for raw in texts:
        s = unicodedata.normalize("NFKC", str(raw or "")).strip()
        m = re.search(r"[×xX\*]?\s*([123])\b", s)
        if m:
            return int(m.group(1))
        ds = re.findall(r"[123]", s)
        if ds:
            return int(ds[-1])
    return 1


def _parse_cost_int(texts: Sequence[str]) -> Optional[int]:
    for raw in texts:
        s = unicodedata.normalize("NFKC", str(raw or "")).strip()
        for d in re.findall(r"\d+", s):
            v = int(d)
            if 0 <= v <= 15:
                return v
    return None


def _score_slots(
    art_res: Sequence[dict],
    name_texts: Sequence[str],
    slot_costs: Sequence[Optional[int]],
    cand_ids: Sequence[int],
    meta_map: Dict[int, dict],
) -> List[dict]:
    """三信号融合打分（卡画 NCC + 卡名条 OCR + 费用圆球数字）。"""
    out: List[dict] = []
    for i in range(len(name_texts)):
        art_map: Dict[int, float] = {}
        for m in (art_res[i].get("matches") or []):
            cid = int(m["card_id"])
            art_map[cid] = max(art_map.get(cid, 0.0), float(m["score"]))

        ocr_map: Dict[int, float] = {}
        txt = name_texts[i]
        if txt:
            for m in hud.fuzzy_match_card(txt, candidate_ids=cand_ids, topk=5):
                cid = int(m["card_id"])
                ocr_map[cid] = max(ocr_map.get(cid, 0.0), float(m["score"]))

        scost = slot_costs[i]
        union_cids = set(art_map.keys()) | set(ocr_map.keys())
        ranked: List[dict] = []
        for cid in union_cids:
            m = meta_map.get(cid)
            if not m:
                continue
            art_s = art_map.get(cid, 0.0)
            ocr_s = ocr_map.get(cid, 0.0)
            ccost = m.get("cost")
            cost_bonus = 0.0
            if scost is not None and ccost is not None:
                cost_bonus = 0.12 if int(ccost) == int(scost) else -0.10
            fused = 0.58 * art_s + 0.42 * ocr_s + cost_bonus
            if ocr_s >= 0.85:
                fused = max(fused, 0.65 * ocr_s + 0.35 * art_s + cost_bonus)
            ranked.append({
                "card_id": cid,
                "name": m["name"],
                "cost": int(ccost or 0),
                "class_id": int(m["class_id"]),
                "card_type": m["card_type"],
                "score": round(float(fused), 4),
                "art_score": round(float(art_s), 4),
                "ocr_score": round(float(ocr_s), 4),
                "cost_match": (scost is not None and ccost is not None and int(ccost) == int(scost)),
            })
        ranked.sort(key=lambda d: (-d["score"], -d["ocr_score"], -d["art_score"], d["card_id"]))
        best = ranked[0] if ranked else None
        out.append({"best": best, "ranked": ranked[:3]})
    return out


def _cross_validate(
    cards: Sequence[dict],
    top_stats: dict,
    meta_map: Dict[int, dict],
) -> dict:
    """将合并后的卡表统计与顶部页面 OCR 统计交叉校验。"""
    total_count = sum(int(c["count"]) for c in cards)
    actual_curve = [0] * 8
    actual_types = {k: 0 for k in TYPE_NAMES}
    for c in cards:
        cnt = int(c["count"])
        cost = int(c.get("cost", 0))
        b = 0 if cost <= 1 else (7 if cost >= 8 else cost - 1)
        actual_curve[b] += cnt
        tp = str(c.get("card_type") or "")
        if tp in actual_types:
            actual_types[tp] += cnt

    diffs: List[str] = []
    page_total = top_stats.get("page_total")
    if total_count != 40:
        diffs.append(f"总张数：{total_count}/40（差 {total_count - 40:+d} 张）")
    elif page_total is not None and page_total != total_count:
        diffs.append(f"总张数：识别 {total_count} 张，页面显示 {page_total}/40")

    page_curve = top_stats.get("cost_curve")
    if isinstance(page_curve, list) and len(page_curve) == 8:
        for i, want in enumerate(page_curve):
            if want is not None and int(want) != actual_curve[i]:
                diffs.append(f"{CURVE_LABELS[i]} 费：识别 {actual_curve[i]} 张，页面曲线 {want} 张（差 {actual_curve[i] - int(want):+d}）")

    page_types = top_stats.get("type_counts") or {}
    for tp in TYPE_NAMES:
        want = page_types.get(tp)
        if want is not None and int(want) != actual_types[tp]:
            diffs.append(f"{tp}：识别 {actual_types[tp]} 张，页面统计 {want} 张（差 {actual_types[tp] - int(want):+d}）")

    valid = (total_count == 40) and (len(diffs) == 0)
    if valid:
        summary = "校验通过：40/40 张卡表与顶部费用曲线及类型统计完全一致"
    elif total_count == 40 and diffs:
        summary = "已凑齐 40/40 张，但与顶部 OCR 存在差异：" + "；".join(diffs)
    else:
        summary = f"当前识别 {total_count}/40 张：" + ("；".join(diffs) if diffs else "请核对漏识/数量徽章")

    return {
        "valid": valid,
        "total_count": total_count,
        "page_total": page_total,
        "actual_curve": actual_curve,
        "page_curve": page_curve,
        "actual_types": actual_types,
        "page_types": page_types,
        "diffs": diffs,
        "summary": summary,
    }


def scan_deck_image(
    frame_rgb: np.ndarray,
    card_index: Optional[CardIndex] = None,
    ocr: Optional[OCRDigits] = None,
    cfg: Optional[dict] = None,
) -> dict:
    """解析游戏内牌组预览截图，返回职业、合并后卡表、逐格明细、交叉校验与叠加框。"""
    t0 = time.perf_counter()
    if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.ndim != 3:
        raise ValueError("图像为空或格式错误")
    frame_rgb = np.ascontiguousarray(frame_rgb[:, :, :3])
    cfg = cfg or roi.load_roi_config()
    idx = card_index or CardIndex()
    ocr_eng = ocr or OCRDigits()
    meta_map = _card_meta_map()

    proc, ctx = roi.prepare_canvas(frame_rgb, cfg)
    H, W = ctx.H, ctx.W

    # 1) 顶部统计 OCR
    top_stats = _read_top_stats(proc, ctx, ocr_eng)

    # 2) 卡牌网格自适应定位
    slots, geom_info = _detect_card_slots(proc, ctx)
    if not slots:
        return {
            "ok": False,
            "error": "未在画面下方检测到卡组网格，请确认截图为游戏内「编辑牌组 / 牌组预览」页面",
            "class_id": top_stats.get("class_id") or 6,
            "class_name": top_stats.get("class_name") or "主教",
            "cards": [],
            "card_ids": [],
            "total_count": 0,
            "raw_slots": [],
            "validation": _cross_validate([], top_stats, meta_map),
            "overlay_boxes": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "layout": {"W": W, "H": H, "safe_box": [round(ctx.ox, 1), round(ctx.oy, 1), round(ctx.sw, 1), round(ctx.sh, 1)]},
        }

    # 3) 批量裁剪四类局部图：插画、卡名条、费用球、数量徽章
    art_crops, name_crops, cost_crops_raw, cost_crops_wmask, badge_crops = [], [], [], [], []
    for sl in slots:
        x0, y0, cw, ch = sl["x0"], sl["y0"], sl["cw"], sl["ch"]
        ocx, ocy, ow, oh = sl["ocx"], sl["ocy"], sl["ow"], sl["oh"]
        art_crops.append(_safe_crop_px(
            proc,
            x0 + ART_CROP[0] * cw, y0 + ART_CROP[1] * ch,
            x0 + ART_CROP[2] * cw, y0 + ART_CROP[3] * ch,
        ))
        name_crops.append(_safe_crop_px(
            proc,
            ocx + 0.13 * cw, ocy - 0.08 * ch,
            ocx + 0.88 * cw, ocy + 0.06 * ch,
        ))
        c_orb = _safe_crop_px(proc, ocx - 0.58 * ow, ocy - 0.58 * oh, ocx + 0.58 * ow, ocy + 0.58 * oh)
        cost_crops_raw.append(c_orb)
        hsv_c = cv2.cvtColor(c_orb, cv2.COLOR_RGB2HSV)
        wmask = ((hsv_c[:, :, 2] > 165) & (hsv_c[:, :, 1] < 110)).astype(np.uint8) * 255
        cost_crops_wmask.append(cv2.cvtColor(wmask, cv2.COLOR_GRAY2RGB))

        b_crop = _safe_crop_px(proc, ocx + 0.54 * cw, ocy - 0.22 * ch, ocx + 0.92 * cw, ocy - 0.03 * ch)
        badge_crops.append(b_crop)

    # 批量 OCR（卡名条、费用、徽章）
    name_toks = ocr_eng.recognize_montage(name_crops, upscale=3, cols=3, pad=10)
    name_texts = [" ".join(str(t.get("text") or "") for t in toks).strip() for toks in name_toks]

    cost_toks_raw = ocr_eng.recognize_montage(cost_crops_raw, upscale=5, cols=6, pad=12)
    cost_toks_wm = ocr_eng.recognize_montage(cost_crops_wmask, upscale=5, cols=6, pad=12)
    slot_costs: List[Optional[int]] = []
    for tr, tw in zip(cost_toks_raw, cost_toks_wm):
        v = _parse_cost_int([str(t.get("text") or "") for t in tr])
        if v is None:
            v = _parse_cost_int([str(t.get("text") or "") for t in tw])
        slot_costs.append(v)

    badge_toks = ocr_eng.recognize_montage(badge_crops, upscale=4, cols=6, pad=10)
    slot_counts = [_parse_badge_count([str(t.get("text") or "") for t in toks]) for toks in badge_toks]

    # 4) 职业缩池（只保留可收集卡，排除衍生物）
    collectible_all = [cid for cid, m in meta_map.items() if not m.get("is_token")]
    detected_cls = top_stats.get("class_id")
    if detected_cls in CLASS_NAMES_7:
        cand_ids = [cid for cid in collectible_all if int(meta_map[cid]["class_id"]) in (0, int(detected_cls))]
        art_res = idx.match_crops(art_crops, candidate_ids=cand_ids, angles=(0.0,), topk=5)
        fused_slots = _score_slots(art_res, name_texts, slot_costs, cand_ids, meta_map)
        final_class_id = int(detected_cls)
    else:
        # 顶部未识别出职业：先全可收集池初扫，统计非中立得票最高职业再复扫
        art_res0 = idx.match_crops(art_crops, candidate_ids=collectible_all, angles=(0.0,), topk=5)
        fused0 = _score_slots(art_res0, name_texts, slot_costs, collectible_all, meta_map)
        cls_votes: Counter = Counter()
        for f, cnt in zip(fused0, slot_counts):
            if f["best"] and int(f["best"]["class_id"]) in CLASS_NAMES_7:
                cls_votes[int(f["best"]["class_id"])] += int(cnt)
        final_class_id = cls_votes.most_common(1)[0][0] if cls_votes else 6
        cand_ids = [cid for cid in collectible_all if int(meta_map[cid]["class_id"]) in (0, final_class_id)]
        art_res = idx.match_crops(art_crops, candidate_ids=cand_ids, angles=(0.0,), topk=5)
        fused_slots = _score_slots(art_res, name_texts, slot_costs, cand_ids, meta_map)

    # 5) 整理 raw_slots 并合并同名卡牌（普通 + 闪卡 / 异画按 card_id 累加，上限 3）
    raw_slots: List[dict] = []
    merged_counts: Counter = Counter()
    best_slot_score: Dict[int, float] = {}
    overlay_boxes: List[dict] = []

    for i, sl in enumerate(slots):
        cnt = int(max(1, min(3, slot_counts[i])))
        f = fused_slots[i]
        best = f["best"]
        cid = int(best["card_id"]) if best else 0
        cname = best["name"] if best else "未识别"
        if cid in meta_map:
            merged_counts[cid] += cnt
            best_slot_score[cid] = max(best_slot_score.get(cid, 0.0), float(best["score"]))
        raw_slots.append({
            "slot": i,
            "card_id": cid,
            "name": cname,
            "count": cnt,
            "ocr_text": name_texts[i],
            "slot_cost": slot_costs[i],
            "score": best["score"] if best else 0.0,
            "art_score": best["art_score"] if best else 0.0,
            "ocr_score": best["ocr_score"] if best else 0.0,
            "interpolated": sl["interpolated"],
            "alternatives": f["ranked"],
        })
        rx = max(0.0, sl["x0"] / float(W))
        ry = max(0.0, sl["y0"] / float(H))
        rw = min(1.0 - rx, sl["cw"] / float(W))
        rh = min(1.0 - ry, sl["ch"] / float(H))
        overlay_boxes.append({
            "key": f"deck_slot_{i}",
            "rect": [round(rx, 5), round(ry, 5), round(rw, 5), round(rh, 5)],
            "label": f"{cname} ×{cnt}",
            "kind": "card",
            "card_id": cid,
        })

    cards: List[dict] = []
    expanded_ids: List[int] = []
    for cid, total_cnt in merged_counts.items():
        capped = int(max(1, min(3, total_cnt)))
        m = meta_map[cid]
        cards.append({
            "card_id": cid,
            "name": m["name"],
            "cost": int(m.get("cost", 0)),
            "class_id": int(m.get("class_id", 0)),
            "class_name": m.get("class_name", "中立"),
            "card_type": m.get("card_type", "随从"),
            "count": capped,
            "raw_count": int(total_cnt),
            "score": round(best_slot_score.get(cid, 0.0), 4),
            "image_url": m.get("image_url") or f"/api/card_img/{cid}",
        })
    cards.sort(key=lambda c: (c["cost"], c["class_id"], c["card_id"]))
    for c in cards:
        expanded_ids.extend([c["card_id"]] * c["count"])

    validation = _cross_validate(cards, top_stats, meta_map)
    return {
        "ok": True,
        "class_id": final_class_id,
        "class_name": CLASS_NAMES_7.get(final_class_id, "未知"),
        "cards": cards,
        "card_ids": expanded_ids,
        "total_count": sum(c["count"] for c in cards),
        "raw_slots": raw_slots,
        "top_stats": top_stats,
        "grid": geom_info,
        "validation": validation,
        "overlay_boxes": overlay_boxes,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "layout": {
            "W": W,
            "H": H,
            "safe_box": [round(ctx.ox, 1), round(ctx.oy, 1), round(ctx.sw, 1), round(ctx.sh, 1)],
        },
    }


class DeckScanner:
    """可复用牌组扫描器包装（共享已加载的 CardIndex 与 OCRDigits 实例）。"""

    def __init__(self, card_index: Optional[CardIndex] = None, ocr: Optional[OCRDigits] = None, cfg: Optional[dict] = None):
        self.card_index = card_index or CardIndex()
        self.ocr = ocr or OCRDigits()
        self.cfg = cfg

    def scan(self, frame_rgb: np.ndarray, cfg: Optional[dict] = None) -> dict:
        return scan_deck_image(frame_rgb, card_index=self.card_index, ocr=self.ocr, cfg=cfg or self.cfg)
