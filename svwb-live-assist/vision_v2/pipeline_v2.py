# -*- coding: utf-8 -*-
"""模块 4：全 GPU 视觉推理流水线 VisionPipelineV2（YOLO-n + DINOv2 + 微型数字 CRNN）。

与旧 `vision.pipeline.VisionPipeline` 返回契约完全一致：parse_frame(...) -> (raw, overlay_boxes, meta_out)。

流程：
  Step 1  YOLO-n（models_v2/svwb_yolo.pt）在原图 letterbox 640 检测 14 类实体（不拉伸、不写死 ROI）。
  Step 2  若未检出 end_turn_mine / end_turn_enemy（且几乎无战斗实体）：回落旧轻量 match_intro / mulligan 检测。
  Step 3  战斗帧：
          · end_turn_mine / end_turn_enemy → my_turn；
          · me_unit_can_attack / me_unit_rush_only / me_unit → can_attack / leader_attack；
          · 随从/护符/手牌裁剪批量送入 CardEmbedder（DINOv2：center_zoom / full / left_half）；
          · hp_shield / pp_box / 攻防徽章 / stats_bar / 手牌费用球批量送入 DigitCRNN。
  防抖：FrameDebouncerV2 分域独立 2 帧防抖（turn_meta / me_pp / me_stats / opp_stats / me_board / opp_board / me_hand），
        随从签名含实时攻防与攻击态；手牌跨帧锁定（CrossFrameHandLock）抑制遮挡抖动。
"""
from __future__ import annotations

import copy as _copy
import difflib
import json
import os
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.dirname(V2_DIR)
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from vision import roi_config as v1_roi  # 仅用于非战斗帧回落（复用 v1 配置加载 / 结果契约）
from vision_v2.detector import CLASS_NAMES, EntityDetector, YOLO_WEIGHTS
from vision_v2.card_embedder import CardEmbedder, CACHE_PATH as EMB_CACHE_PATH

CLS = {name: i for i, name in enumerate(CLASS_NAMES)}

# ---------------------------------------------------------------------------
# 可调几何参数（均相对 YOLO 检测框 xyxy 的归一化比例）
# ---------------------------------------------------------------------------
GEOM: Dict[str, Any] = {
    "hp_crop": (0.10, 0.10, 0.90, 0.88),          # hp_shield 框内数字区域
    "pp_num_crop": (0.48, 0.02, 0.96, 0.66),      # pp_box 框内 X/Y 数字区域（去掉左侧「能量点」与下方能量球）
    "pp_max_crop": (0.74, 0.14, 0.96, 0.65),      # pp_box 右侧上限数字子区（避开 '/'）
    "pp_orb_band": (0.05, 0.60, 0.97, 0.98),      # pp_box 内能量球亮灭区
    "unit_art_crop": (0.12, 0.02, 0.88, 0.78),    # 随从椭圆插画区
    "unit_art_crop_super": (0.20, 0.09, 0.80, 0.76),  # 超进化大体型：向内收紧取中央角色肖像区（避开外圈巨型水晶翼稀释 DINO 特征）
    # 随从攻/血徽章：检测框只包椭圆插画，徽章在椭圆下沿外侧 → 先按 expand 外扩再裁左右徽章
    "unit_badge_expand": (0.20, 0.56, 0.20, 0.04),  # (左扩, 顶部起点, 右扩, 底部外扩) 相对框宽/高
    "unit_atk_rel": (0.00, 0.40),                 # 外扩矩形内的左徽章横向占比
    "unit_hp_rel": (0.60, 1.00),                  # 外扩矩形内的右徽章横向占比
    "amulet_crop": (0.03, 0.03, 0.97, 0.95),
    "hand_cost_crop": (0.02, 0.02, 0.32, 0.31),   # 手牌左上绿球费用（紧凑裁剪避开攻防剑盾）
    "hand_art_crop": (0.24, 0.28, 0.96, 0.95),    # 手牌框内卡面插画区（避开左上费用与左下攻防，匹配 left_half）
    # 手牌顶部中文卡名条（仅裁文字行，避开上方边框装饰）：纵向 11.5%–23.5%；手牌框宽 < min_bw 时字高不足 10px 不送 OCR
    "hand_name_y": (0.115, 0.235),
    "hand_name_min_bw": 110.0,
    "stats_cells": 3,
    "stats_cell_x": ((0.19, 0.34), (0.45, 0.65), (0.78, 0.96)),  # 统计条 3 格独立数字横向区间（避开左侧图标）
    "stats_digit_y": (0.02, 0.98),
    "board_band_y": (0.16, 0.82),                 # 场面板检测框中心落在此纵向带内（排除顶部标题/对手头像/手牌区）
    "board_nms_iou": 0.25,                        # 场面板跨类去重 IoU 阈值（0.40 时会放过同一随从的错位重复框）
    "board_row_split_y": 0.45,                    # 场面板行归属：中心 y < split → 对手排(上)，>= split → 我方排(下)
    "end_conf_min": 0.45,
    "orb_unlock_min_pp": 3,                       # 我方最大 PP < 该值时 EP/SEP 未解锁（第 1~2 回合），亮金属菱形占位不计入剩余点数
}


def _trim_stats_bar(rgb: np.ndarray, box: Sequence[float]) -> Tuple[float, float, float, float]:
    """裁剪 stats_bar 外围冗余背景/金边（解决宽屏/窄屏下 YOLO 框偏高/偏宽导致三格错位问题）。"""
    crop = _crop_rel(rgb, box, (0.0, 0.0, 1.0, 1.0))
    ch, cw = crop.shape[:2]
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if ch < 10 or cw < 30:
        return (x0, y0, x1, y1)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    bright = hsv[:, :, 2] > 160
    rows = np.where(bright.sum(axis=1) >= max(2, cw * 0.02))[0]
    if len(rows) < 4:
        return (x0, y0, x1, y1)
    span = max(8, int(rows[-1] - rows[0]))
    ry0 = max(0, int(rows[0]) - max(2, int(0.18 * span)))
    ry1 = min(ch, int(rows[-1]) + max(2, int(0.18 * span)))
    cols = np.where(bright[ry0:ry1, :].sum(axis=0) >= 2)[0]
    rx0, rx1 = 0.0, float(cw)
    if len(cols) >= 10:
        b_w = (float(cols[-1]) - float(cols[0])) / 0.80
        est_x0 = float(cols[0]) - 0.075 * b_w
        est_x1 = est_x0 + b_w
        if est_x0 > 0.03 * cw:
            rx0 = max(0.0, est_x0)
        if est_x1 < cw - 0.03 * cw:
            rx1 = min(float(cw), est_x1)
    return (x0 + rx0, y0 + float(ry0), x0 + rx1, y0 + float(ry1))


def _infer_orb_boxes_from_shield(
    hp_box: Sequence[float],
    side: str,
    hand_expanded: bool = True,
) -> Dict[str, Tuple[float, float, float, float]]:
    """以真实 hp_shield 框 (sx0, sy0, sx1, sy1) 为锚点，按固定几何比例推导同侧 EP/SEP 球像素框。"""
    sx0, sy0, sx1, sy1 = float(hp_box[0]), float(hp_box[1]), float(hp_box[2]), float(hp_box[3])
    sw, sh = max(4.0, sx1 - sx0), max(4.0, sy1 - sy0)
    scx = 0.5 * (sx0 + sx1)
    u = 0.5 * (sw + sh / 1.24)
    w_orb = 1.82 * u
    h_orb = 1.40 * u
    if side == "me":
        y_pip = sy0 + (0.56 * u if hand_expanded else -0.14 * u)
        mid_evo = scx - 4.43 * u
        mid_sep = scx - 1.20 * u
    else:
        y_pip = sy0 + 1.83 * u
        mid_evo = scx - 4.12 * u
        mid_sep = scx - 0.62 * u
    out: Dict[str, Tuple[float, float, float, float]] = {}
    for k, mid_x in (("evo", mid_evo), ("super_evo", mid_sep)):
        ox0 = mid_x - 0.51 * w_orb
        oy0 = y_pip - 0.72 * h_orb
        out[k] = (ox0, oy0, ox0 + w_orb, oy0 + h_orb)
    return out


def _orb_pip_profile(rgb: np.ndarray, orb_box: Sequence[float], cfg: Optional[dict] = None) -> dict:
    """单个进化球（EP/SEP）内两枚菱形 pip 的亮灭画像。

    实机球内是半透明圆徽 + 下沿两枚 12~26 px 的小菱形，且球框由血盾按几何比例推得，存在 ±10 px 抖动，
    直接按固定归一化格子采样会采到背景/边框。这里改为：
      1) 以标称位置为初值，用「双菱形描边」边缘模板在球框附近做归一化互相关精修 pip 中心（2x 下采样提速）；
      2) 在每个 pip 中心按内芯菱形掩码取 V=max(R,G,B) 均值；
      3) V 均值 >= lit_v（默认 100）记为亮（亮金属菱形 / 鲜艳宝石菱形均可，未亮/已用尽的深蓝黑菱形 V≈68）。
    """
    H, W = rgb.shape[:2]
    bx0, by0, bx1, by1 = [float(v) for v in orb_box]
    bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)
    p = (cfg or {}).get("orb_pips_v2") or {}
    lx = float(p.get("lx", 0.37)); rx = float(p.get("rx", 0.61)); y_r = float(p.get("y", 0.765))
    nominal = [(bx0 + lx * bw, by0 + y_r * bh), (bx0 + rx * bw, by0 + y_r * bh)]
    half_w = float(p.get("half_w", 0.050)); half_h = float(p.get("half_h", 0.070))
    lit_v = float(p.get("lit_v", 100.0))
    tpl_min = float(p.get("tpl_min", 0.15))
    centers = list(nominal)
    score = 0.0
    # --- 1) 模板精修 pip 中心 ---
    mx, my = 0.22 * bw, 0.20 * bh
    ex0 = int(max(0, np.floor(bx0 - mx))); ey0 = int(max(0, np.floor(by0 - my)))
    ex1 = int(min(W, np.ceil(bx1 + mx))); ey1 = int(min(H, np.ceil(by1 + my)))
    tw, th = int(round(bw)), int(round(bh))
    if ex1 - ex0 >= 14 and ey1 - ey0 >= 12 and tw >= 12 and th >= 10:
        crop = rgb[ey0:ey1, ex0:ex1]
        gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        edges = cv2.Canny(gray, 35, 100)
        a_t = max(2.0, tw * float(p.get("tpl_half_w", 0.095)))
        b_t = max(2.0, th * float(p.get("tpl_half_h", 0.130)))
        dx_t = tw * float(p.get("tpl_dx", 0.125)); dy_t = th * float(p.get("tpl_dy", 0.765))
        tpl = np.zeros((th, tw), dtype=np.uint8)
        t_centers = []
        for s in (-1.0, 1.0):
            cx = tw * 0.5 + s * dx_t
            pts = np.array([[cx, dy_t - b_t], [cx + a_t, dy_t], [cx, dy_t + b_t], [cx - a_t, dy_t]], dtype=np.int32)
            cv2.polylines(tpl, [pts], True, 255, 2, cv2.LINE_AA)
            t_centers.append((cx, dy_t))
        ew, eh = edges.shape[1], edges.shape[0]
        dw, dh = max(8, ew // 2), max(8, eh // 2)
        tw2, th2 = max(6, tw // 2), max(6, th // 2)
        if dw >= tw2 and dh >= th2:
            e_s = cv2.resize(edges, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            t_s = cv2.resize(tpl, (tw2, th2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            res = cv2.matchTemplate(e_s, t_s, cv2.TM_CCORR_NORMED)
            _, score, _, mloc = cv2.minMaxLoc(res)
            score = float(score)
            if score >= tpl_min:
                sx = ew / float(dw); sy = eh / float(dh)
                tx = ex0 + mloc[0] * sx; ty = ey0 + mloc[1] * sy
                centers = [(tx + c[0], ty + c[1]) for c in t_centers]
    # --- 2) 内芯 V 采样 ---
    hw = max(2, int(round(half_w * bw))); hh = max(2, int(round(half_h * bh)))
    yy, xx = np.mgrid[-hh:hh + 1, -hw:hw + 1]
    m = (np.abs(xx) / float(hw) + np.abs(yy) / float(hh)) <= 1.0
    offs_y = yy[m]; offs_x = xx[m]
    vs: List[float] = []
    for (cx, cy) in centers:
        ix = int(round(cx)); iy = int(round(cy))
        ys = np.clip(iy + offs_y, 0, H - 1); xs = np.clip(ix + offs_x, 0, W - 1)
        pix = rgb[ys, xs]
        v = np.maximum(np.maximum(pix[:, 0], pix[:, 1]), pix[:, 2]).astype(np.float32)
        vs.append(float(v.mean()))
    lit = int(sum(1 for v in vs if v >= lit_v))
    return {"count": lit, "v": [round(v, 1) for v in vs], "score": round(score, 3),
            "centers": [[round(c[0], 1), round(c[1], 1)] for c in centers], "tpl": bool(score >= tpl_min)}


def _count_lit_orb_pips(rgb: np.ndarray, orb_box: Sequence[float], cfg: Optional[dict] = None) -> int:
    """统计单个进化球内亮起菱形数量 (0..2)：模板精修 pip 中心 + 内芯 V 亮度阈值。"""
    try:
        return int(_orb_pip_profile(rgb, orb_box, cfg).get("count", 0))
    except Exception:
        return 0


def _crop_unit_badge(rgb: np.ndarray, box: Sequence[float], side: str) -> np.ndarray:
    """随从攻/血徽章裁剪：检测框仅覆盖椭圆插画，先外扩到徽章区域再取左/右徽章。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    l, t0, r, b = GEOM["unit_badge_expand"]
    ex0 = max(0.0, x0 - l * bw)
    ex1 = min(float(W), x1 + r * bw)
    ey0 = max(0.0, y0 + t0 * bh)
    ey1 = min(float(H), y1 + b * bh)
    rx0, rx1 = GEOM["unit_atk_rel"] if side == "atk" else GEOM["unit_hp_rel"]
    return _crop_rel(rgb, (ex0, ey0, ex1, ey1), (rx0, 0.0, rx1, 1.0))


def _iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0); ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1])) + max(1.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / max(1e-6, ua)


def _filter_board_dets(dets: List[dict], H: int, W: int, nms_iou: float) -> List[dict]:
    """场面板检测过滤：纵向带内 + 跨类贪心 NMS（抑制随从/护符/头像区的重复框）。"""
    lo, hi = GEOM["board_band_y"]
    keep: List[dict] = []
    for d in sorted(dets, key=lambda x: -x["conf"]):
        cy = _box_center(d["box"])[1]
        if cy < lo * H or cy > hi * H:
            continue
        bw = d["box"][2] - d["box"][0]; bh = d["box"][3] - d["box"][1]
        if bw < 0.02 * W or bh < 0.04 * H:
            continue
        if any(_iou_xyxy(d["box"], k["box"]) > nms_iou for k in keep):
            continue
        keep.append(d)
    return keep


# ---------------------------------------------------------------------------
# 场面几何精校层（< 2 ms）：红血盾水平线锚定 + 水晶翼超进化判别 + 精确外框/徽章 + 护符翻转 + 可攻光环
# 所有常数均相对 16:9 safe_box（sw/sh），对 16:9 / 宽屏 / 窄屏统一成立。
# ---------------------------------------------------------------------------
BOARD_GEO: Dict[str, Any] = {
    # 1) 红血盾水平带（safe_box 归一化 sy）：实机 我方 ry≈0.628、对手 ry≈0.392（全站位同排共线）
    "shield_band_y": {"me": (0.58, 0.68), "opp": (0.34, 0.43)},
    "shield_band_x": (0.14, 0.86),
    "shield_min_area_frac": 0.0008,      # 连通域面积 >= 0.0008 * sw * sh
    "shield_aspect": (0.55, 1.65),       # w/h 纵横比（双位数 "11" 盾 w≈105/95=1.38 仍通过）
    "shield_min_fill": 0.35,             # 连通域填充率：真红盾 0.388~0.70；橙色漩涡护符 0.315、橙色双剑护符 0.208 被剔除
    "shield_row_tol": 0.025,             # 行一致性：偏离同排盾牌中位 sy 超过 0.025 的卡画红斑剔除
    # 2) 超进化水晶翼判别（相对普通椭圆外侧的左右肩部窗口，cx=rx-0.039sw / cy=ry）
    "wing_y": (-0.17, -0.05),
    "wing_l": (-0.072, -0.049),
    "wing_r": (0.049, 0.072),
    "wing_min_bright": 0.38,             # min(左,右) 亮水晶像素占比（V>180 & S<130）阈值：超进化 0.57~0.68，普通<=0.25
    "wing_min_v": 175.0,                 # 双肩平均亮度 V 阈值（拒掉亮但偏灰的护符/卡画）
    # 3) 精确外框与攻防徽章几何（相对红血盾中心 (rx, ry)）
    # 攻徽章实测（三张战斗图 13 个红血盾全量扫描）：蓝剑攻徽章中心恒为 rx - 0.076*sw（普通/超进化同级），
    # 扫描 dx=0.070~0.092 中 0.076 唯一命中 13/13（0.078→12/13，0.092（旧猜）仅 3/13）
    "unit_off": {"normal": {"cx": 0.039, "w": 0.096, "h": 0.204, "atk_dx": 0.076},
                 "super": {"cx": 0.046, "w": 0.136, "h": 0.225, "atk_dx": 0.076}},
    "unit_bottom_dy": 0.037,             # 外框底边 = ry + 0.037 * sh（普通/超进化底边共线）
    # 徽章数字裁剪框（与旧 _crop_unit_badge 落在普通随从上的尺寸保持一致：0.0538sw × 0.098sh）
    "badge_half_w": 0.0269,
    "badge_half_h": 0.049,
    # 双位数血量兜底触发门限：红盾外接框纵横比 >= 1.15（实测 "11" 盾 1.38；单数字盾 0.79–1.07，超进化回合 opp 的 "2" 盾 1.30 仅多跑 1 个 job，不影响结果）
    "hp_bbox_min_aspect": 1.15,
    # 4) 护符翻转：YOLO unit 框左下角「蓝剑攻徽章」蓝/绿高饱和占比（真随从 0.41~0.55，护符 <=0.05）
    "atk_badge_box_rel": (0.00, 0.75, 0.32, 1.00),
    "atk_badge_min": 0.20,
    # 5) 可攻击 / 可打脸光环（只采样环带，绝不扫卡内卡画与守护盾——守护盾是大片亮黄绿色会污染 yg）
    #    · 框内周缘带（内缩 aura_ring_shrink → 框边，中央卡画/守护盾掏空）：yg_ring 可攻；teal_ring 可攻且可打脸
    #    · 框外光环带（外扩 aura_outer_band=(8%,16%)）：teal_outer 可攻且可打脸（超进化水晶翼/可打脸光环）
    #    阈值实机校准（5 张战斗图 7 个我方随从）：yg_ring 可攻 0.07–0.29 / 不可攻(0/5) 0.016；
    #    teal_ring 超进化随从 0.035–0.064 / 其余 <=0.005；teal_outer 真打脸光环 0.20（终盘 8/9 夹在两只超进化之间）
    #    或与 teal_ring 联合；0/5 无环随从 teal_outer 仅 0.065（相邻超进化翼/背景亮蓝泄漏），故外环 teal 门限取 0.10。
    "aura_yg_h": (18, 60), "aura_yg_s": 120, "aura_yg_v": 160,
    "aura_teal_h": (76, 104), "aura_teal_s": 140, "aura_teal_v": 150,
    "aura_ring_shrink": 0.26,        # 框内周缘带：内缩 26% 后只留框边一圈（挖掉中央卡画 + 守护盾）
    "aura_ring_yg_min": 0.05,        # 周缘带亮黄绿环 → 可攻击（仅解场）
    "aura_ring_teal_min": 0.03,      # 周缘带青绿 → 可攻击且可打脸
    "aura_outer_band": (0.08, 0.16), # 框外光环带：精确外框向外 8%–16%（卡内一律不扫）
    "aura_outer_teal_min": 0.10,     # 外环带青绿 → 可攻击且可打脸（直接 leader_attack=True，不再被 yg 否定）
    "aura_outer_yg_min": 0.05,       # 外环带亮黄绿 → 可攻击（仅解场）
}


def _safe_canvas(H: int, W: int) -> Tuple[float, float, float, float]:
    """16:9 safe_box：返回 (ox, oy, sw, sh)。16:9 画面即 (0, 0, W, H)；宽/窄屏取居中最大 16:9 区域。"""
    sw = min(float(W), H * 16.0 / 9.0)
    sh = min(float(H), W * 9.0 / 16.0)
    return (W - sw) * 0.5, (H - sh) * 0.5, sw, sh


def _detect_board_hp_shields(rgb: np.ndarray, ctx: Tuple[float, float, float, float], side: str) -> List[dict]:
    """红血盾水平线检测：返回同排真实随从红血盾中心（像素 cx/cy + safe 归一化 rx/ry）。

    流程：HSV 红掩码(H<=10|H>=168, S>120, V>95) → 椭圆闭运算填补中间白/绿数字空洞 →
    连通域 → 面积 / 纵横比 / 填充率筛选 → 同行中位 sy 一致性过滤（剔除卡画红斑/火焰护符）。
    注：曾试 2× 下采样（~0.25 ms/侧）但会把橙色漩涡护符卡画红斑合并成假红盾（超进化回合对手排多出 1 个假随从），已回退全分辨率。
    """
    ox, oy, sw, sh = ctx
    H, W = rgb.shape[:2]
    y0n, y1n = BOARD_GEO["shield_band_y"][side]
    x0n, x1n = BOARD_GEO["shield_band_x"]
    px0 = max(0, int(round(ox + x0n * sw))); px1 = min(W, int(round(ox + x1n * sw)))
    py0 = max(0, int(round(oy + y0n * sh))); py1 = min(H, int(round(oy + y1n * sh)))
    if px1 - px0 < 8 or py1 - py0 < 8:
        return []
    band = np.ascontiguousarray(rgb[py0:py1, px0:px1])
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    # HSV 红掩码 H<=10 | H>=168, S>120, V>95（cv2.inRange SIMD，较 numpy 布尔运算快 ~40%）
    mask = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 121, 96), (10, 255, 255)),
        cv2.inRange(hsv, (168, 121, 96), (179, 255, 255)),
    )
    k = max(3, int(round(sh / 120.0)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, _labels, stats, _cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = float(BOARD_GEO["shield_min_area_frac"]) * sw * sh
    ar_lo, ar_hi = BOARD_GEO["shield_aspect"]
    min_fill = float(BOARD_GEO["shield_min_fill"])
    cands: List[dict] = []
    for i in range(1, n):
        bx, by, bw, bh, area = [int(t) for t in stats[i]]
        if area < min_area or bw < 3 or bh < 3:
            continue
        ar = bw / float(bh)
        if ar < ar_lo or ar > ar_hi:
            continue
        fill = area / float(bw * bh)
        if fill < min_fill:
            continue
        cx = px0 + bx + bw * 0.5
        cy = py0 + by + bh * 0.5
        cands.append({
            "cx": float(cx), "cy": float(cy), "rx": (cx - ox) / sw, "ry": (cy - oy) / sh,
            "box": [float(px0 + bx), float(py0 + by), float(px0 + bx + bw), float(py0 + by + bh)],
            "area_frac": round(area / (sw * sh), 5), "fill": round(fill, 3), "aspect": round(ar, 2),
        })
    if len(cands) >= 2:
        med = float(np.median([c["cy"] for c in cands]))
        cands = [c for c in cands if abs(c["cy"] - med) <= float(BOARD_GEO["shield_row_tol"]) * sh]
    elif len(cands) == 1:
        # 单个候选也需落在水平带中线附近（带高 0.10sh → 容差 0.025sh）
        mid = 0.5 * (py0 + py1)
        cands = [c for c in cands if abs(c["cy"] - mid) <= 0.05 * sh]
    cands.sort(key=lambda c: c["cx"])
    return cands


def _detect_super_evolved_wings(rgb: np.ndarray, cx: float, cy: float, sw: float, sh: float) -> dict:
    """超进化大体型水晶翼判别：检测随从上半身左右肩窗口内的亮水晶像素占比。

    cx/cy = 普通椭圆卡心（rx - 0.039*sw, ry）；左窗 [cx-0.072sw, cx-0.049sw]、右窗 [cx+0.049sw, cx+0.072sw]，
    纵向 [cy-0.17sh, cy-0.05sh]。亮水晶 = HSV(V > 180 & S < 130)。
    判据：min(L, R) >= 0.38 且 双肩平均 V >= 175（实测超进化 0.57~0.68 / 普通与守护 <= 0.25 / 橙色护符 0.35@V172）。
    """
    H, W = rgb.shape[:2]
    wy0, wy1 = BOARD_GEO["wing_y"]
    y0 = int(round(cy + wy0 * sh)); y1 = int(round(cy + wy1 * sh))
    y0 = max(0, min(H - 1, y0)); y1 = max(y0 + 1, min(H, y1))
    res: Dict[str, float] = {}
    for tag, key in (("L", "wing_l"), ("R", "wing_r")):
        wx0, wx1 = BOARD_GEO[key]
        x0 = int(round(cx + wx0 * sw)); x1 = int(round(cx + wx1 * sw))
        x0 = max(0, min(W - 1, x0)); x1 = max(x0 + 1, min(W, x1))
        patch = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        if patch.size == 0:
            res[tag + "_b"] = 0.0; res[tag + "_v"] = 0.0
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        s = hsv[:, :, 1].astype(np.int16)
        v = hsv[:, :, 2].astype(np.int16)
        bright = (v > 180) & (s < 130)
        res[tag + "_b"] = float(bright.mean())
        res[tag + "_v"] = float(v.mean())
    avg_v = 0.5 * (res["L_v"] + res["R_v"])
    min_b = min(res["L_b"], res["R_b"])
    is_super = (min_b >= float(BOARD_GEO["wing_min_bright"])) and (avg_v >= float(BOARD_GEO["wing_min_v"]))
    return {"is_super": bool(is_super), "L": round(res["L_b"], 3), "R": round(res["R_b"], 3), "V": round(avg_v, 1)}


def _unit_attack_aura(rgb: np.ndarray, box: Sequence[float]) -> dict:
    """可攻击 / 可打脸光环核验（只采样环带，卡内卡画与守护盾一律挖空不扫）。

    两层环带（相对精确外框 box）：
      1) 框内周缘带：内缩 26% 后只留框边一圈（中央卡画 + 守护盾整个掏空）
           yg_ring   >= 0.05 → 可攻击（仅解场）
           teal_ring >= 0.03 → 可攻击且可打脸
      2) 框外光环带：精确外框向外 8%–16%
           teal_outer >= 0.10 → 可攻击且可打脸（直接 leader_attack=True，不再写 `and not glow_y`：
                                卡内守护盾的大片亮黄绿不再能否定外圈青绿可打脸光环）
           yg_outer   >= 0.05 → 可攻击（仅解场）
    返回的 yg / teal 为两层环带的代表值（取大者），供 debug overlay 记录。
    """
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return {"can_attack": False, "leader_attack": False, "yg": 0.0, "teal": 0.0}

    a_out, b_out = BOARD_GEO["aura_outer_band"]          # 框外光环带 (0.08, 0.16)
    shrink = float(BOARD_GEO["aura_ring_shrink"])         # 框内周缘带：内缩 26%
    # 一次裁剪覆盖「框外光环带外扩 b_out」的包络，HSV 只算一次
    cx0 = max(0, int(round(x0 - b_out * w))); cy0 = max(0, int(round(y0 - b_out * h)))
    cx1 = min(W, int(round(x1 + b_out * w))); cy1 = min(H, int(round(y1 + b_out * h)))
    if cx1 - cx0 < 8 or cy1 - cy0 < 8:
        return {"can_attack": False, "leader_attack": False, "yg": 0.0, "teal": 0.0}
    crop = np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1])
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    yh0, yh1 = BOARD_GEO["aura_yg_h"]
    th0, th1 = BOARD_GEO["aura_teal_h"]
    m_yg = cv2.inRange(hsv, (yh0, BOARD_GEO["aura_yg_s"], BOARD_GEO["aura_yg_v"]), (yh1, 255, 255)) > 0
    m_teal = cv2.inRange(hsv, (th0, BOARD_GEO["aura_teal_s"], BOARD_GEO["aura_teal_v"]), (th1, 255, 255)) > 0

    ch, cw = crop.shape[:2]

    def _rect(rx0: float, ry0: float, rx1: float, ry1: float) -> np.ndarray:
        m = np.zeros((ch, cw), bool)
        ix0 = max(0, int(round(rx0 - cx0))); iy0 = max(0, int(round(ry0 - cy0)))
        ix1 = min(cw, int(round(rx1 - cx0))); iy1 = min(ch, int(round(ry1 - cy0)))
        if ix1 > ix0 and iy1 > iy0:
            m[iy0:iy1, ix0:ix1] = True
        return m

    def _frac(mask: np.ndarray, region: np.ndarray) -> float:
        n = int(region.sum())
        return float((mask & region).sum()) / n if n > 0 else 0.0

    # 框内周缘带：原框 − 内缩 26% 的核心块
    ring_region = _rect(x0, y0, x1, y1) & ~_rect(x0 + shrink * w, y0 + shrink * h, x1 - shrink * w, y1 - shrink * h)
    yg_ring = _frac(m_yg, ring_region)
    teal_ring = _frac(m_teal, ring_region)
    # 框外光环带：外扩 16% 框 − 外扩 8% 框（卡内像素不在内层框里，天然被排除）
    outer_region = _rect(x0 - b_out * w, y0 - b_out * h, x1 + b_out * w, y1 + b_out * h) & \
        ~_rect(x0 - a_out * w, y0 - a_out * h, x1 + a_out * w, y1 + a_out * h)
    yg_outer = _frac(m_yg, outer_region)
    teal_outer = _frac(m_teal, outer_region)

    glow_y = (yg_ring >= float(BOARD_GEO["aura_ring_yg_min"])) or (yg_outer >= float(BOARD_GEO["aura_outer_yg_min"]))
    glow_t = (teal_ring >= float(BOARD_GEO["aura_ring_teal_min"])) or (teal_outer >= float(BOARD_GEO["aura_outer_teal_min"]))
    return {"can_attack": bool(glow_y or glow_t), "leader_attack": bool(glow_t),
            "yg": round(max(yg_ring, yg_outer), 3), "teal": round(max(teal_ring, teal_outer), 3),
            "yg_ring": round(yg_ring, 3), "teal_ring": round(teal_ring, 3),
            "yg_outer": round(yg_outer, 3), "teal_outer": round(teal_outer, 3)}


def _unit_atk_badge_frac(rgb: np.ndarray, box: Sequence[float]) -> Tuple[float, float]:
    """YOLO 随从框左下角「蓝剑攻徽章」区域的高饱和蓝/绿像素占比（护符翻转辅助判据）。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    w, h = x1 - x0, y1 - y0
    fx0, fy0, fx1, fy1 = BOARD_GEO["atk_badge_box_rel"]
    rx0 = max(0, int(round(x0 + fx0 * w))); rx1 = min(W, int(round(x0 + fx1 * w)))
    ry0 = max(0, int(round(y0 + fy0 * h))); ry1 = min(H, int(round(y0 + fy1 * h)))
    if rx1 - rx0 < 4 or ry1 - ry0 < 4:
        return 0.0, 0.0
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[ry0:ry1, rx0:rx1]), cv2.COLOR_RGB2HSV)
    hh = hsv[:, :, 0].astype(np.int16); ss = hsv[:, :, 1].astype(np.int16); vv = hsv[:, :, 2].astype(np.int16)
    blue = float(((hh >= 95) & (hh <= 130) & (ss >= 120) & (vv >= 120)).mean())
    green = float(((hh >= 45) & (hh <= 90) & (ss >= 110) & (vv >= 120)).mean())
    return blue, green


def _crop_unit_badge_at(rgb: np.ndarray, cx: float, cy: float, sw: float, sh: float) -> np.ndarray:
    """按精确徽章中心裁剪攻/血数字（尺寸与旧 _crop_unit_badge 落在普通随从框上一致）。"""
    H, W = rgb.shape[:2]
    hw = float(BOARD_GEO["badge_half_w"]) * sw
    hh = float(BOARD_GEO["badge_half_h"]) * sh
    x0 = int(round(max(0.0, min(float(W) - 1, cx - hw))))
    x1 = int(round(max(0.0, min(float(W), cx + hw))))
    y0 = int(round(max(0.0, min(float(H) - 1, cy - hh))))
    y1 = int(round(max(0.0, min(float(H), cy + hh))))
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    return np.ascontiguousarray(rgb[y0:y1, x0:x1])


def _crop_shield_box(rgb: np.ndarray, sbox: Sequence[float], pad: int = 2) -> np.ndarray:
    """按红血盾连通域外接框（±pad）裁剪：供 DigitCRNN 读双位数血量（如 "11"：RapidOCR 读空，CRNN 整盾框 0.98）。"""
    H, W = rgb.shape[:2]
    if not sbox or len(sbox) < 4:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    x0 = max(0, int(round(sbox[0])) - pad); y0 = max(0, int(round(sbox[1])) - pad)
    x1 = min(W, int(round(sbox[2])) + pad); y1 = min(H, int(round(sbox[3])) + pad)
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    return np.ascontiguousarray(rgb[y0:y1, x0:x1])


def _refine_board_side(rgb: np.ndarray, ctx: Tuple[float, float, float, float], side: str,
                       unit_dets: List[dict], amulet_dets: List[dict]) -> Tuple[List[dict], List[dict], List[dict]]:
    """单侧场面几何精校：红血盾锚定重建随从外框/徽章 + 水晶翼超进化 + 护符翻转 + 可攻光环。

    返回 (units, amulets, debug_items)。units 内每个 dict 带：box（精确外框）、name/conf（融合的 YOLO 语义）、
    _super / _wing / _atk_center / _hp_center / _shield / _aura（仅 me_unit 类）。
    """
    ox, oy, sw, sh = ctx
    shields = _detect_board_hp_shields(rgb, ctx, side)
    geo_dbg: List[dict] = []
    if not shields:
        # 无红血盾：不做几何重建，仅对 YOLO unit 做「无红盾 + 无蓝剑徽章 → 护符」翻转
        out_u: List[dict] = []
        out_a: List[dict] = list(amulet_dets)
        for d in unit_dets:
            blue, green = _unit_atk_badge_frac(rgb, d["box"])
            if blue < float(BOARD_GEO["atk_badge_min"]) and green < float(BOARD_GEO["atk_badge_min"]):
                nd = dict(d); nd["name"] = f"{side}_amulet"; nd["_flipped"] = True
                out_a.append(nd)
                geo_dbg.append({"event": "flip_no_shield", "from": d.get("name"), "blue": round(blue, 3)})
            else:
                out_u.append(dict(d))
        out_u.sort(key=lambda t: _box_center(t["box"])[0])
        out_a.sort(key=lambda t: _box_center(t["box"])[0])
        return out_u, out_a, geo_dbg

    off = BOARD_GEO["unit_off"]
    # ---- 1) 每个红血盾 → 水晶翼判超进化 → 精确外框 ----
    geo_units: List[dict] = []
    for s in shields:
        rx, ry = s["cx"], s["cy"]
        wing = _detect_super_evolved_wings(rgb, rx - off["normal"]["cx"] * sw, ry, sw, sh)
        is_super = bool(wing["is_super"])
        g = off["super"] if is_super else off["normal"]
        cw, chh = g["w"] * sw, g["h"] * sh
        cx = rx - g["cx"] * sw
        bottom = ry + float(BOARD_GEO["unit_bottom_dy"]) * sh
        gbox = [cx - 0.5 * cw, bottom - chh, cx + 0.5 * cw, bottom]
        geo_units.append({"shield": s, "super": is_super, "wing": wing, "box": gbox, "cx": cx,
                          "atk_center": (rx - g["atk_dx"] * sw, ry), "hp_center": (rx, ry)})

    # ---- 2) YOLO unit 框就近归属到红血盾（距离阈值 0.06sw；同盾多个 YOLO 框取最高 conf）----
    assigned: Dict[int, List[int]] = {}
    for i, d in enumerate(unit_dets):
        dcx = _box_center(d["box"])[0]
        j = min(range(len(geo_units)), key=lambda k: abs(geo_units[k]["cx"] - dcx))
        if abs(geo_units[j]["cx"] - dcx) <= 0.06 * sw:
            assigned.setdefault(j, []).append(i)
    matched_idx = set()
    out_units: List[dict] = []
    for j, gu in enumerate(geo_units):
        cand = assigned.get(j) or []
        best_i = max(cand, key=lambda i: float(unit_dets[i].get("conf", 0.0))) if cand else -1
        if best_i >= 0:
            matched_idx.add(best_i)
        src = unit_dets[best_i] if best_i >= 0 else None
        nd: Dict[str, Any] = {
            "name": src["name"] if src else f"{side}_unit",
            "conf": float(src.get("conf", 0.0)) if src else 0.0,
            "box": [float(v) for v in gu["box"]],
            "_geo": True, "_super": bool(gu["super"]), "_wing": gu["wing"],
            "_atk_center": gu["atk_center"], "_hp_center": gu["hp_center"],
            "_shield": {"rx": round(gu["shield"]["rx"], 4), "ry": round(gu["shield"]["ry"], 4)},
            "_shield_box": [float(v) for v in gu["shield"].get("box", [])],
            "_n_yolo": len(cand),
        }
        if side == "me" and nd["name"] == "me_unit":
            nd["_aura"] = _unit_attack_aura(rgb, nd["box"])
        out_units.append(nd)
        geo_dbg.append({"event": "match" if src else "create", "rx": round(gu["shield"]["rx"], 4),
                        "super": bool(gu["super"]), "wing": gu["wing"],
                        "yolo": (src.get("name") if src else None), "conf": nd["conf"],
                        "n_yolo": len(cand), "box": [round(v, 1) for v in nd["box"]],
                        "aura": nd.get("_aura")})

    # ---- 3) 未命中红血盾的 YOLO unit 框：无蓝/绿攻徽章 → 翻转为护符；有徽章 → 保留 YOLO 框兜底 ----
    out_amulets: List[dict] = list(amulet_dets)
    for i, d in enumerate(unit_dets):
        if i in matched_idx:
            continue
        blue, green = _unit_atk_badge_frac(rgb, d["box"])
        if blue < float(BOARD_GEO["atk_badge_min"]) and green < float(BOARD_GEO["atk_badge_min"]):
            nd = dict(d); nd["name"] = f"{side}_amulet"; nd["_flipped"] = True
            out_amulets.append(nd)
            geo_dbg.append({"event": "flip", "from": d.get("name"), "conf": float(d.get("conf", 0.0)),
                            "cxs": round((_box_center(d["box"])[0] - ox) / sw, 3), "blue": round(blue, 3)})
        else:
            nd = dict(d); nd["_geo_fallback"] = True
            out_units.append(nd)
            geo_dbg.append({"event": "keep_no_shield", "name": d.get("name"), "blue": round(blue, 3)})
    out_units.sort(key=lambda t: _box_center(t["box"])[0])
    out_amulets.sort(key=lambda t: _box_center(t["box"])[0])
    return out_units, out_amulets, geo_dbg


def _crop_rel(rgb: np.ndarray, box: Sequence[float], rel: Sequence[float]) -> np.ndarray:
    """按检测框内相对比例 rel=(x0,y0,x1,y1)（0..1）裁剪。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    cx0 = int(round(max(0.0, min(float(W) - 1, x0 + rel[0] * bw))))
    cy0 = int(round(max(0.0, min(float(H) - 1, y0 + rel[1] * bh))))
    cx1 = int(round(max(0.0, min(float(W), x0 + rel[2] * bw))))
    cy1 = int(round(max(0.0, min(float(H), y0 + rel[3] * bh))))
    if cx1 <= cx0 + 1 or cy1 <= cy0 + 1:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    c = rgb[cy0:cy1, cx0:cx1]
    return np.ascontiguousarray(c)


def _crop_abs(rgb: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """按像素绝对坐标 (x0,y0,x1,y1) 裁剪（自动裁边到画面内）。"""
    H, W = rgb.shape[:2]
    ax0 = int(round(max(0.0, min(float(W) - 1, x0))))
    ay0 = int(round(max(0.0, min(float(H) - 1, y0))))
    ax1 = int(round(max(0.0, min(float(W), x1))))
    ay1 = int(round(max(0.0, min(float(H), y1))))
    if ax1 <= ax0 + 1 or ay1 <= ay0 + 1:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    return np.ascontiguousarray(rgb[ay0:ay1, ax0:ax1])


def _pure_int(text: str, lo: int, hi: int) -> Optional[int]:
    """仅接受「纯数字」文本（去空格后 1–2 位数字）；含字母/符号一律视为噪声。"""
    t = str(text or "").strip().replace(" ", "")
    if not t or not t.isdigit() or len(t) > 2:
        return None
    v = int(t)
    if v < lo or v > hi:
        return None
    return v


def _pick_unit_stat(cands: Sequence[Tuple[Optional[int], float, str]],
                    cap: int) -> Tuple[Optional[int], Optional[str]]:
    """随从攻/防读数防噪点筛选。

    - 按优先级（强 FastRec → 弱 FastRec → DigitCRNN）取第一个 `v <= cap` 的读数；
    - `cap = 进化后卡表基础值 + 8`：超过 cap 的读数（如 2/1 的奇迹独角兔读成 15/21、3/24）只有
      在两路（不同来源）给出同一数值且最高置信 >= 0.88 时才保留，否则判为背景噪点丢弃。
    """
    for v, c, s in cands:
        if v is not None and v <= cap:
            return v, s
    for v, c, s in cands:
        if v is None:
            continue
        agree = any((v2 == v and s2 != s) for v2, _c2, s2 in cands if v2 is not None)
        maxc = max((c2 for v2, c2, _s2 in cands if v2 is not None), default=0.0)
        if agree and maxc >= 0.88:
            return v, s
    return None, None


_NAME_ROWS_CACHE: Dict[Tuple[int, ...], List[Tuple[int, str, str]]] = {}


def _cand_name_rows(meta_map: Dict[int, dict], cand_list: Sequence[int],
                    norm_fn) -> List[Tuple[int, str, str]]:
    """候选池的归一化卡名索引（模块级缓存，避免每帧重算 200+ 张卡名）。"""
    key = tuple(int(c) for c in cand_list)
    rows = _NAME_ROWS_CACHE.get(key)
    if rows is None:
        rows = []
        for cid in key:
            nm_raw = str((meta_map.get(cid) or {}).get("name") or "")
            nm = norm_fn(nm_raw)
            if nm:
                rows.append((cid, nm_raw, nm))
        if len(_NAME_ROWS_CACHE) >= 8:
            _NAME_ROWS_CACHE.clear()
        _NAME_ROWS_CACHE[key] = rows
    return rows


def _prefilter_name_candidates(t: str, rows: Sequence[Tuple[int, str, str]],
                               limit: int = 64) -> List[int]:
    """按「不同汉字重合数 + 首字相同加权」粗筛候选，把 difflib 模糊匹配的面缩到 ≤64 张。

    无卡组先验时手牌候选池 ≈207 张、8 张手牌逐张全池 difflib 需 ~18 ms/帧；粗筛后 ~2–3 ms/帧，
    且 `ov == 0`（与 OCR 文本零字符重合，fuzzy 分必 ≈0）的卡被排除不影响融合结果。
    """
    if not t:
        return []
    t_chars = set(t)
    t_first = t[:1]
    scored: List[Tuple[float, int]] = []
    for cid, nm_raw, nm in rows:
        ov = 0
        for ch in t_chars:
            if ch in nm:
                ov += 1
        if ov <= 0:
            continue
        k = float(ov)
        if nm[:1] == t_first:
            k += 0.5
        if nm_raw.split("·", 1)[0][:1] == t_first:
            k += 0.25
        scored.append((k, cid))
    if len(scored) > limit:
        scored.sort(key=lambda x: (-x[0], x[1]))
        scored = scored[:limit]
    return [cid for _k, cid in scored]


# 护符右下角倒数/土片徽章（相对护符框）：校准为 (0.74, 0.56, 1.06, 1.04) 以排除左下罗盘星装饰
AMULET_CD_RECT = (0.74, 0.56, 1.06, 1.04)


def _amulet_countdown_crop(rgb: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """裁护符右下角倒数/土片徽章；再做白字掩膜（V>200 & S<50）紧框贴到数字本身上（含 12px 背景边）。

    实测（三张实机战斗图 5 个护符）：紧框后 DigitCRNN 5/5 全中且置信 ≥0.999；直接用大框时
    圆形徽章/大字会被读错（如 1→5、11→311）。
    """
    c = _crop_rel(rgb, box, AMULET_CD_RECT)
    try:
        if c.shape[0] >= 8 and c.shape[1] >= 8:
            hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
            m = ((hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 50)).astype(np.uint8)
            num, _lbl, stats, _cents = cv2.connectedComponentsWithStats(m, 8)
            boxes = []
            h0 = float(c.shape[0])
            for i in range(1, num):
                x, y, w, h, a = stats[i]
                if a >= 22 and h >= 0.28 * h0:
                    boxes.append((int(x), int(y), int(x + w), int(y + h)))
            if boxes:
                pad = 12
                x0 = max(0, min(b[0] for b in boxes) - pad)
                y0 = max(0, min(b[1] for b in boxes) - pad)
                x1 = min(c.shape[1], max(b[2] for b in boxes) + pad)
                y1 = min(c.shape[0], max(b[3] for b in boxes) + pad)
                if x1 - x0 >= 6 and y1 - y0 >= 6:
                    return np.ascontiguousarray(c[y0:y1, x0:x1])
    except Exception:  # noqa: BLE001
        pass
    return c


def _box_norm(box: Sequence[float], W: int, H: int) -> List[float]:
    x0, y0, x1, y1 = box
    return [round(max(0.0, x0) / W, 5), round(max(0.0, y0) / H, 5),
            round(max(1.0, x1 - x0) / W, 5), round(max(1.0, y1 - y0) / H, 5)]


def _box_center(box: Sequence[float]) -> Tuple[float, float]:
    return (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5


def _card_meta_map() -> Dict[int, dict]:
    try:
        import advisor
        return advisor.CARD_META
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# 防抖状态机（分域独立 2 帧；me_pp 独立域；随从签名含攻防/攻击态）
# ---------------------------------------------------------------------------
_DEBOUNCE_DOMAINS_V2 = ("turn_meta", "me_pp", "me_stats", "opp_stats", "me_board", "opp_board", "me_hand")
_ME_STATS_KEYS = ("hp", "evo", "super_evo", "hand_count", "deck_count", "graveyard_count", "shadows")
_OPP_STATS_KEYS = ("hp", "evo", "super_evo", "hand_count", "deck_count", "graveyard_count", "shadows", "class_id")


class FrameDebouncerV2:
    """分域独立 2 帧防抖（7 域）：turn_meta / me_pp / me_stats / opp_stats / me_board / opp_board / me_hand。"""

    def __init__(self):
        self.stable_raw: Optional[dict] = None
        self.accepted = 0
        self.rejected = 0
        self._domains: Dict[str, dict] = {}
        self.reset()

    @staticmethod
    def _board_sig(board: Any) -> Optional[str]:
        if board is None:
            return None
        rows = []
        for x in board:
            if not isinstance(x, dict):
                rows.append([0])
                continue
            rows.append([
                int(x.get("card", 0)), bool(x.get("evolved", False)), bool(x.get("super_evolved", False)),
                str(x.get("kind", "")), int(x.get("atk", -1) if x.get("atk") is not None else -1),
                int(x.get("hp", -1) if x.get("hp") is not None else -1),
                (None if x.get("can_attack") is None else bool(x.get("can_attack"))),
                (None if x.get("leader_attack") is None else bool(x.get("leader_attack"))),
                (None if x.get("countdown") is None else int(x.get("countdown") or 0)),
            ])
        return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _extract_domains(raw: dict) -> Dict[str, Tuple[Optional[str], Any]]:
        me = raw.get("me") if isinstance(raw.get("me"), dict) else {}
        opp = raw.get("opp") if isinstance(raw.get("opp"), dict) else {}
        tmeta: Dict[str, Any] = {}
        for k in ("turn", "my_turn", "first"):
            if raw.get(k) is not None:
                tmeta[k] = raw[k]
        if me.get("extra_pp_available") is not None:
            tmeta["extra_pp_available"] = bool(me["extra_pp_available"])
        tmeta_sig = json.dumps(tmeta, sort_keys=True, separators=(",", ":")) if tmeta else None

        me_pp = {k: me[k] for k in ("pp", "max_pp") if me.get(k) is not None}
        me_pp_sig = json.dumps(me_pp, sort_keys=True, separators=(",", ":")) if me_pp else None

        mstats = {k: me[k] for k in _ME_STATS_KEYS if me.get(k) is not None}
        mstats_sig = json.dumps(mstats, sort_keys=True, separators=(",", ":")) if mstats else None

        ostats = {k: opp[k] for k in _OPP_STATS_KEYS if opp.get(k) is not None}
        ostats_sig = json.dumps(ostats, sort_keys=True, separators=(",", ":")) if ostats else None

        mb_val = list(me["board"]) if me.get("board") is not None else None
        mb_sig = FrameDebouncerV2._board_sig(mb_val)
        ob_val = list(opp["board"]) if opp.get("board") is not None else None
        ob_sig = FrameDebouncerV2._board_sig(ob_val)

        mh_raw = me.get("hand")
        if mh_raw is not None:
            mh_ids = [int(x) if x is not None else None for x in mh_raw]
            mh_sig: Optional[str] = json.dumps(mh_ids, separators=(",", ":"))
            mh_val: Any = {
                "hand": mh_ids,
                "hand_confidence": list(me.get("hand_confidence") or []),
                "hand_alternatives": list(me.get("hand_alternatives") or []),
                "hand_ocr": list(me.get("hand_ocr") or []),
                "hand_costs": list(me.get("hand_costs") or []),
            }
        else:
            mh_sig = None
            mh_val = None
        return {
            "turn_meta": (tmeta_sig, tmeta if tmeta_sig is not None else None),
            "me_pp": (me_pp_sig, me_pp if me_pp_sig is not None else None),
            "me_stats": (mstats_sig, mstats if mstats_sig is not None else None),
            "opp_stats": (ostats_sig, ostats if ostats_sig is not None else None),
            "me_board": (mb_sig, mb_val),
            "opp_board": (ob_sig, ob_val),
            "me_hand": (mh_sig, mh_val),
        }

    @staticmethod
    def signature(raw: dict) -> str:
        if not isinstance(raw, dict):
            return ""
        ext = FrameDebouncerV2._extract_domains(raw)
        return json.dumps({k: v[0] for k, v in ext.items()}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def reset(self):
        self.stable_raw = None
        self._domains = {d: {"stable_sig": None, "stable_val": None, "pending_sig": None, "awaiting_confirm": False}
                         for d in _DEBOUNCE_DOMAINS_V2}

    def invalidate(self):
        if self.stable_raw is None and not any(st["awaiting_confirm"] for st in self._domains.values()):
            self.reset()
            return
        self.stable_raw = None
        for st in self._domains.values():
            st["stable_sig"] = None
            st["stable_val"] = None
            st["pending_sig"] = None
            st["awaiting_confirm"] = True

    @staticmethod
    def _apply_domain_to_raw(target: dict, domain: str, val: Any):
        if val is None:
            return
        me = target.setdefault("me", {})
        opp = target.setdefault("opp", {})
        if domain == "turn_meta":
            for k in ("turn", "my_turn", "first"):
                if k in val:
                    target[k] = val[k]
            if "extra_pp_available" in val:
                me["extra_pp_available"] = bool(val["extra_pp_available"])
        elif domain == "me_pp":
            for k, v in val.items():
                me[k] = v
        elif domain == "me_stats":
            for k, v in val.items():
                me[k] = v
        elif domain == "opp_stats":
            for k, v in val.items():
                opp[k] = v
        elif domain == "me_board":
            me["board"] = list(val)
        elif domain == "opp_board":
            opp["board"] = list(val)
        elif domain == "me_hand":
            me["hand"] = list(val["hand"])
            me["hand_confidence"] = list(val["hand_confidence"])
            me["hand_alternatives"] = list(val["hand_alternatives"])
            me["hand_ocr"] = list(val["hand_ocr"])
            if "hand_costs" in val:
                me["hand_costs"] = list(val["hand_costs"])

    def update(self, raw: dict) -> Tuple[dict, bool, bool]:
        if not isinstance(raw, dict):
            return self.stable_raw or {}, False, False
        extracted = self._extract_domains(raw)
        committed: List[str] = []
        any_pending = False
        for d in _DEBOUNCE_DOMAINS_V2:
            sig, val = extracted[d]
            if sig is None:
                continue
            st = self._domains[d]
            if st["awaiting_confirm"]:
                if st["pending_sig"] == sig:
                    st["stable_sig"], st["stable_val"] = sig, val
                    st["pending_sig"] = None
                    st["awaiting_confirm"] = False
                    committed.append(d)
                else:
                    st["pending_sig"] = sig
                    any_pending = True
                continue
            if st["stable_sig"] is None:
                st["stable_sig"], st["stable_val"] = sig, val
                st["pending_sig"] = None
                committed.append(d)
            elif sig == st["stable_sig"]:
                st["stable_val"] = val
                st["pending_sig"] = None
            elif st["pending_sig"] == sig:
                st["stable_sig"], st["stable_val"] = sig, val
                st["pending_sig"] = None
                committed.append(d)
            else:
                st["pending_sig"] = sig
                any_pending = True
        if committed:
            base = _copy.deepcopy(self.stable_raw) if isinstance(self.stable_raw, dict) else {"phase": raw.get("phase", "battle"), "me": {}, "opp": {}}
            base.setdefault("me", {})
            base.setdefault("opp", {})
            committed_patch: Dict[str, Any] = {"phase": raw.get("phase", "battle"), "me": {}, "opp": {}}
            for k in ("confidence", "opp_turn_signal"):
                if raw.get(k) is not None:
                    committed_patch[k] = raw[k]
                    base[k] = raw[k]
            for d in committed:
                val = self._domains[d]["stable_val"]
                self._apply_domain_to_raw(base, d, val)
                self._apply_domain_to_raw(committed_patch, d, val)
            if not committed_patch["me"]:
                committed_patch.pop("me", None)
            if not committed_patch["opp"]:
                committed_patch.pop("opp", None)
            self.stable_raw = base
            self.accepted += 1
            return committed_patch, True, any_pending
        if any_pending:
            self.rejected += 1
        return self.stable_raw or raw, False, any_pending


# ---------------------------------------------------------------------------
# 颜色/几何启发式
# ---------------------------------------------------------------------------
def _lit_orb_count(rgb: np.ndarray, box: Sequence[float]) -> Optional[int]:
    """统计 pp_box 底部一排绿色能量球的亮起数量（用于"能量球全暗判 pp=0"校验）。"""
    crop = _crop_rel(rgb, box, GEOM["pp_orb_band"])
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 8:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int16)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = (h >= 34) & (h <= 90) & (s > 90) & (v > 120)
    col_frac = green.mean(axis=0)
    # 10 个槽位，按列投影切段统计亮球数
    w = col_frac.shape[0]
    slots = 10
    lit = 0
    for i in range(slots):
        a = int(i * w / slots); b = int((i + 1) * w / slots)
        if b <= a:
            continue
        if float(col_frac[a:b].mean()) > 0.07:
            lit += 1
    return int(lit)


def _extra_pp_available(rgb: np.ndarray, box: Sequence[float]) -> bool:
    """「能量点+1」按钮可用性：可用=按钮上半整块亮橙（V 高）；不可用=橙条下有深色冷却条
    「N回合后可再次使用」→ 检测框上半平均亮度明显偏低。"""
    crop = _crop_rel(rgb, box, (0.08, 0.60, 0.92, 0.90))
    if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 8:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    mean_v = float(hsv[:, :, 2].mean())
    return bool(mean_v > 165.0)


def _classify_orb_color(rgb: np.ndarray, box: Sequence[float]) -> str:
    """亮起进化球颜色：purple=超进化(SEP)，gold=进化(EP)。"""
    crop = _crop_rel(rgb, box, (0.10, 0.10, 0.90, 0.90))
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return "gold"
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int16)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vivid = (s > 70) & (v > 110)
    if vivid.sum() == 0:
        return "gold"
    purple = ((h >= 120) & (h <= 165) & vivid).sum()
    gold = ((h >= 8) & (h <= 38) & vivid).sum()
    return "purple" if purple > gold else "gold"


def _is_super_evolved_ring(rgb: np.ndarray, box: Sequence[float]) -> bool:
    """随从边框是否为超进化彩虹紫边：统计框左右/上边缘带内高饱和紫/粉/青像素占比。"""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    bw, bh = x1 - x0, y1 - y0
    if bw < 12 or bh < 12:
        return False
    pad = max(2, int(bw * 0.06))
    strips = [
        rgb[max(0, y0):max(0, y0 + bh), max(0, x0):min(W, x0 + bw)],
    ]
    ok = False
    # 只看插画区外圈：左右两侧各 8% 宽度 + 顶部 8% 高度
    regions = [
        (x0, y0, x0 + max(2, int(bw * 0.09)), y0 + int(bh * 0.78)),
        (x1 - max(2, int(bw * 0.09)), y0, x1, y0 + int(bh * 0.78)),
        (x0, y0, x1, y0 + max(2, int(bh * 0.07))),
    ]
    tot = 0
    hits = 0
    for (ax0, ay0, ax1, ay1) in regions:
        ax0 = max(0, min(W - 1, ax0)); ax1 = max(0, min(W, ax1))
        ay0 = max(0, min(H - 1, ay0)); ay1 = max(0, min(H, ay1))
        if ax1 <= ax0 or ay1 <= ay0:
            continue
        patch = hsv = None
        patch = rgb[ay0:ay1, ax0:ax1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).astype(np.int16)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        vivid = (s > 90) & (v > 130)
        purple = ((h >= 122) & (h <= 168) & vivid) | ((h >= 80) & (h <= 98) & vivid & False)
        tot += int(vivid.size)
        hits += int(purple.sum())
    if tot == 0:
        return False
    return (hits / float(tot)) > 0.16


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------
class VisionPipelineV2:
    def __init__(self, cfg: Optional[dict] = None, detector: Optional[EntityDetector] = None,
                 embedder: Optional[CardEmbedder] = None, digits: Optional[Any] = None,
                 device: Optional[str] = None, conf: float = 0.25):
        self.cfg = cfg or v1_roi.load_roi_config()
        self._v1 = None  # 延迟初始化旧流水线（仅非战斗帧回落使用）
        self._detector = detector
        self._embedder = embedder
        self._digits = digits
        self._fast_rec = None
        self._device = device
        self.conf = float(conf)
        self._card_meta = _card_meta_map()
        self._hand_lock: Dict[str, Any] = {"ids": None, "n": 0, "turn": None, "hits": 0}
        self._last_board_details: Dict[str, Any] = {}
        self._frame_cache: Optional[dict] = None

    # ---- 懒加载器 ----
    @property
    def detector(self) -> EntityDetector:
        if self._detector is None:
            self._detector = EntityDetector(weights=YOLO_WEIGHTS, device=0 if self._cuda() else "cpu", conf=self.conf)
        return self._detector

    @property
    def embedder(self) -> CardEmbedder:
        if self._embedder is None:
            self._embedder = CardEmbedder(cache_path=EMB_CACHE_PATH, device="cuda" if self._cuda() else "cpu")
        return self._embedder

    @property
    def digits(self):
        if self._digits is None:
            from vision_v2.digit_net import DigitCRNN
            self._digits = DigitCRNN(device="cuda" if self._cuda() else "cpu")
        return self._digits

    @property
    def fast_rec(self):
        if self._fast_rec is None:
            from vision_v2.digit_net import FastRecOCR
            self._fast_rec = FastRecOCR()
        return self._fast_rec

    @property
    def ocr(self):
        # 兼容 server.py 里 DeckScanner(card_index=pipe.card_index, ocr=pipe.ocr)
        return self._get_v1().ocr

    @property
    def card_index(self):
        return self._get_v1().card_index

    @staticmethod
    def _cuda() -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _get_v1(self):
        if self._v1 is None:
            from vision.pipeline import VisionPipeline
            self._v1 = VisionPipeline(cfg=self.cfg)
        return self._v1

    def clear_cache(self):
        self._frame_cache = None

    def update_roi(self, cfg: dict):
        self.cfg = cfg
        self.clear_cache()
        if self._v1 is not None:
            self._v1.cfg = cfg

    def reset_state(self):
        self._hand_lock = {"ids": None, "n": 0, "turn": None, "hits": 0}
        self.clear_cache()

    # ---- 候选池 ----
    def _pool_unit(self, deck_ids: Optional[Sequence[int]], my_cls: int) -> List[int]:
        emb = self.embedder
        unit_cls_ids = set(emb.candidate_card_ids(pool="unit", my_class=my_cls))
        if deck_ids:
            dl = {int(c) for c in deck_ids if int(c) in unit_cls_ids}
            tok = {c for c in unit_cls_ids if bool(self._card_meta.get(c, {}).get("is_token"))}
            cand = sorted(dl | tok)
            if cand:
                return cand
        return sorted(unit_cls_ids)

    @staticmethod
    def _is_crystallize_meta(meta: Optional[dict]) -> bool:
        """卡牌是否可结晶为护符（CARD_META[cid]['play_modes'] 中存在 crystallize / 产出护符 的模式）。"""
        if not isinstance(meta, dict):
            return False
        for pm in (meta.get("play_modes") or []):
            if not isinstance(pm, dict):
                continue
            if str(pm.get("mode_type") or "").lower() == "crystallize":
                return True
            if str(pm.get("resulting_card_type") or "") == "护符":
                return True
        return False

    def _pool_amulet(self, deck_ids: Optional[Sequence[int]], my_cls: int) -> List[int]:
        emb = self.embedder
        amu_cls_ids = set(emb.candidate_card_ids(pool="amulet", my_class=my_cls))
        # 结晶随从纳入护符候选池（如 奇迹独角兔 10962120 结晶后以护符形态在场）
        cryst_cls = {c for c, m in self._card_meta.items()
                     if self._is_crystallize_meta(m) and int(c) in emb.cid_to_rows}
        if deck_ids:
            dl = {int(c) for c in deck_ids if int(c) in amu_cls_ids}
            tok = {c for c in amu_cls_ids if bool(self._card_meta.get(c, {}).get("is_token"))}
            cryst = {int(c) for c in deck_ids if int(c) in cryst_cls}
            cand = sorted(dl | tok | cryst)
            if cand:
                return cand
            return sorted(cryst_cls | amu_cls_ids) if cryst_cls else sorted(amu_cls_ids)
        if my_cls in (1, 2, 3, 4, 5, 6, 7):
            cryst_cls = {c for c in cryst_cls if int(self._card_meta.get(c, {}).get("class_id") or 0) in (0, int(my_cls))}
        return sorted(amu_cls_ids | cryst_cls)

    def _pool_hand(self, deck_ids: Optional[Sequence[int]], my_cls: int) -> Optional[List[int]]:
        emb = self.embedder
        if deck_ids:
            dl = [int(c) for c in deck_ids if int(c) in emb.cid_to_rows]
            if dl:
                # 主卡组 + 本职业/中立衍生物（token）
                tok = [c for c in emb.all_card_ids
                       if bool(self._card_meta.get(c, {}).get("is_token"))
                       and int(self._card_meta.get(c, {}).get("class_id") or 0) in (0, my_cls)]
                return sorted(set(dl) | set(tok))
        return emb.candidate_card_ids(pool="class_neutral", my_class=my_cls, card_type="")

    def _fuse_hand_candidates(self, lh_matches: List[List[dict]], full_matches: Dict[int, List[dict]],
                              name_texts: Sequence[str], costs: Sequence[Optional[int]],
                              cost_confs: Sequence[float], cand_hand: Sequence[int],
                              topk: int = 8) -> List[List[dict]]:
        """手牌三路融合打分：DINOv2 余弦（0.45） + 顶部卡名条前缀模糊（0.45） + 费用一致 ±0.12/−0.14。

        - 卡名条识别出 ≥ 2 个汉字且某候选前缀分 ≥ 0.75 → 强锁定该候选（+0.35 / 非命中 −0.25）；
        - 卡名条为空/被特效挡住 → 自动退化为 DINOv2 + 费用融合，不丢召回。
        """
        try:
            from vision.hud_reader import fuzzy_match_card, _norm_name
        except Exception:  # noqa: BLE001
            fuzzy_match_card = None
            _norm_name = lambda s: re.sub(r"[\s·・《》〈〉()（）\-—…\.\*,，。:：;/]", "", str(s or ""))
        out: List[List[dict]] = []
        n = len(lh_matches)
        cand_list = [int(c) for c in (cand_hand or [])]
        name_rows = _cand_name_rows(self._card_meta, cand_list, _norm_name) if cand_list else []
        for i in range(n):
            dino: Dict[int, float] = {}
            row_meta: Dict[int, dict] = {}
            for r in list(lh_matches[i] or []) + list(full_matches.get(i) or []):
                cid = int(r.get("card_id") or 0)
                if cid <= 0:
                    continue
                sc = float(r.get("score", 0.0))
                if cid not in dino or sc > dino[cid]:
                    dino[cid] = sc
                    row_meta[cid] = r
            text = str(name_texts[i]) if i < len(name_texts) else ""
            name_sc: Dict[int, float] = {}
            prefix_hit: set = set()
            t = _norm_name(text)
            n_han = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
            if n_han >= 1 and cand_list and fuzzy_match_card is not None:
                try:
                    # 大池（无卡组先验 ≈207 张）先按字符重合度粗筛到 ≤64 张再做 difflib 模糊匹配（结果等价、省 ~15 ms/帧）
                    short_ids = _prefilter_name_candidates(t, name_rows) if name_rows else cand_list
                    rows = fuzzy_match_card(text, candidate_ids=short_ids, topk=16) if short_ids else []
                except Exception:  # noqa: BLE001
                    rows = []
                for r in rows:
                    cid = int(r.get("card_id") or 0)
                    if cid <= 0:
                        continue
                    name_sc[cid] = max(name_sc.get(cid, 0.0), float(r.get("score", 0.0)))
                    if cid not in row_meta:
                        row_meta[cid] = r
                    nm_raw = str((self._card_meta.get(cid) or {}).get("name") or "")
                    nm = _norm_name(nm_raw)
                    if not nm:
                        continue
                    head = nm[: min(len(nm), len(t) + 1)]
                    pr = max(difflib.SequenceMatcher(None, t, head).ratio(),
                             difflib.SequenceMatcher(None, t, nm).ratio())
                    if "·" in nm_raw:
                        main = _norm_name(nm_raw.split("·", 1)[0])
                        if main:
                            pr = max(pr, difflib.SequenceMatcher(None, t, main).ratio())
                    if n_han >= 2 and pr >= 0.75:
                        prefix_hit.add(cid)
            cval = costs[i] if i < len(costs) else None
            cconf = float(cost_confs[i]) if i < len(cost_confs) else 0.0
            scored: List[Tuple[float, int]] = []
            for cid in set(dino.keys()) | set(name_sc.keys()):
                dnorm = max(0.0, min(1.0, (dino.get(cid, 0.0) - 0.30) / 0.55))
                nsc = name_sc.get(cid, 0.0)
                nnorm = max(0.0, min(1.0, (nsc - 0.25) / 0.65)) if nsc > 0 else 0.0
                comp = (0.45 * dnorm + 0.45 * nnorm) / 0.90 if nnorm > 0 else dnorm
                meta = self._card_meta.get(cid) or {}
                if cval is not None and cconf >= 0.65 and meta.get("cost") is not None:
                    comp += 0.12 if int(meta["cost"]) == int(cval) else -0.14
                if prefix_hit:
                    comp += 0.35 if cid in prefix_hit else -0.25
                scored.append((comp, cid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            res: List[dict] = []
            for comp, cid in scored[: max(1, topk)]:
                row = row_meta.get(cid) or {}
                res.append({
                    "card_id": int(cid),
                    "name": (self._card_meta.get(cid) or {}).get("name", row.get("name", "")),
                    "score": round(max(0.0, min(1.0, float(comp))), 4),
                    "is_evolved": bool(row.get("is_evolved", False)),
                    "variant_type": str(row.get("variant_type", "base")),
                })
            out.append(res)
        return out

    # ---- 主入口 ----
    def parse_frame(
        self,
        frame_rgb: np.ndarray,
        state: Optional[dict] = None,
        deck_ids: Optional[Sequence[int]] = None,
        opp_class_id: Optional[int] = None,
        use_ocr: bool = True,
        debug: bool = False,
        use_cache: bool = True,
    ) -> Tuple[dict, List[dict], dict]:
        t_all = time.perf_counter()
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.ndim != 3:
            raise ValueError("图像为空或格式错误")
        frame = np.ascontiguousarray(frame_rgb[:, :, :3])
        H, W = frame.shape[:2]
        state = state or {}
        me_cls = int((state.get("me") or {}).get("class_id") or 0)
        deck_ids = [int(c) for c in (deck_ids or (state.get("me") or {}).get("deck_list") or []) if int(c) in self._card_meta]
        if me_cls not in (1, 2, 3, 4, 5, 6, 7) and deck_ids:
            for cid in deck_ids:
                m = self._card_meta.get(cid)
                if m and m.get("class_id") in (1, 2, 3, 4, 5, 6, 7):
                    me_cls = int(m["class_id"])
                    break

        opp_cls = int(opp_class_id if opp_class_id is not None else ((state.get("opp") or {}).get("class_id") or 0))
        if opp_cls not in (1, 2, 3, 4, 5, 6, 7):
            opp_cls = 0

        # ---------- Step 1: YOLO ----------
        t = time.perf_counter()
        dets = self.detector.detect(frame, conf=self.conf)
        yolo_ms = (time.perf_counter() - t) * 1000.0
        by_cls: Dict[str, List[dict]] = {n: [] for n in CLASS_NAMES}
        for d in dets:
            if d["name"] in by_cls:
                by_cls[d["name"]].append(d)

        # 场面板检测过滤（纵向带 + 跨类联合 NMS 去重）：抑制对手头像 / 牌背 / 同体重复框
        nms_iou = float(GEOM["board_nms_iou"])
        me_board_raw = _filter_board_dets(
            by_cls["me_unit"] + by_cls["me_unit_can_attack"] + by_cls["me_unit_rush_only"] + by_cls["me_amulet"],
            H, W, nms_iou,
        )
        opp_board_raw = _filter_board_dets(by_cls["opp_unit"] + by_cls["opp_amulet"], H, W, nms_iou)
        for _k in ("me_unit", "me_unit_can_attack", "me_unit_rush_only", "me_amulet"):
            by_cls[_k] = [d for d in me_board_raw if d["name"] == _k]
        for _k in ("opp_unit", "opp_amulet"):
            by_cls[_k] = [d for d in opp_board_raw if d["name"] == _k]

        # 行归属纠偏：上下两排战场行以画面中线 board_row_split_y 为界（上=对手排，下=我方排）。
        # YOLO 偶尔把下排高亮/彩虹框随从判成 opp_unit，或把上排随从判成 me_unit —— 按中心 y 归位，杜绝跨边错放。
        split_y = float(GEOM["board_row_split_y"]) * H
        me_row_fix: List[dict] = []
        opp_row_fix: List[dict] = []
        for _k in ("me_unit", "me_unit_can_attack", "me_unit_rush_only", "me_amulet"):
            for d in by_cls[_k]:
                if _box_center(d["box"])[1] < split_y:  # 我方框却在上排 → 归对手排
                    nd = dict(d)
                    nd["name"] = "opp_amulet" if _k == "me_amulet" else "opp_unit"
                    opp_row_fix.append(nd)
                    d["_moved"] = True
            by_cls[_k] = [d for d in by_cls[_k] if not d.get("_moved")]
        for _k in ("opp_unit", "opp_amulet"):
            for d in by_cls[_k]:
                if _box_center(d["box"])[1] >= split_y:  # 对手框却在下排 → 归我方排
                    nd = dict(d)
                    nd["name"] = "me_amulet" if _k == "opp_amulet" else ("me_unit_can_attack" if _k == "opp_unit" and d.get("conf", 0) >= GEOM["end_conf_min"] else "me_unit")
                    me_row_fix.append(nd)
                    d["_moved"] = True
            by_cls[_k] = [d for d in by_cls[_k] if not d.get("_moved")]
        for nd in opp_row_fix:
            by_cls[nd["name"]].append(nd)
        for nd in me_row_fix:
            by_cls[nd["name"]].append(nd)

        end_conf = max((d["conf"] for d in by_cls["end_turn_mine"] + by_cls["end_turn_enemy"]), default=0.0)
        has_end_btn = end_conf >= float(GEOM["end_conf_min"])
        has_hud_anchor = (len(by_cls["hp_shield"]) >= 1) or (len(by_cls["pp_box"]) + len(by_cls["stats_bar"]) >= 2)
        # 战斗帧准入收紧：必须同时检出高置信结束回合按钮(>=0.45) 且 至少 1 个血盾或至少 2 个 pp_box/stats_bar
        is_battle = has_end_btn and has_hud_anchor

        # ---------- Step 2: 回落 intro / mulligan ----------
        if not is_battle:
            t_fb = time.perf_counter()
            try:
                v1 = self._get_v1()
                raw, boxes, meta = v1.parse_frame(frame, state=state, deck_ids=deck_ids, opp_class_id=opp_class_id,
                                                  use_ocr=use_ocr, debug=debug, use_cache=use_cache)
                meta = dict(meta)
                meta.update({
                    "engine": "v2", "fallback": "v1_phase", "yolo_ms": round(yolo_ms, 2), "dinov2_ms": 0.0,
                    "digit_ms": 0.0, "v2_dets": len(dets), "yolo_end_btn": False,
                    "v2_elapsed_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
                    "fallback_ms": round((time.perf_counter() - t_fb) * 1000.0, 1),
                })
                return raw, boxes, meta
            except Exception as exc:  # noqa: BLE001
                # 旧引擎异常时返回空战斗帧，不抛识别异常
                raw_empty = {"phase": "battle", "turn": None, "my_turn": None, "first": None, "me": {}, "opp": {},
                             "confidence": 0.0}
                return raw_empty, [], {"engine": "v2", "phase": "battle", "yolo_ms": round(yolo_ms, 2),
                                       "elapsed_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
                                       "error": f"fallback_v1_failed: {exc}"}

        # ---------- Step 3: 战斗帧 ----------
        t_dig = 0.0
        t_emb = 0.0
        raw: Dict[str, Any] = {"phase": "battle"}
        boxes: List[dict] = []
        me: Dict[str, Any] = {}
        opp: Dict[str, Any] = {}

        # --- 3.1 结束回合按钮 → my_turn ---
        my_turn: Optional[bool] = None
        if by_cls["end_turn_mine"] or by_cls["end_turn_enemy"]:
            c_mine = max((d["conf"] for d in by_cls["end_turn_mine"]), default=0.0)
            c_enemy = max((d["conf"] for d in by_cls["end_turn_enemy"]), default=0.0)
            if c_mine >= c_enemy and c_mine >= GEOM["end_conf_min"]:
                my_turn = True
            elif c_enemy > c_mine and c_enemy >= GEOM["end_conf_min"]:
                my_turn = False
            else:
                my_turn = None

        # --- 3.2 收集所有数字裁剪 ---
        digit_jobs: List[dict] = []  # 送 DigitCRNN（GPU ~2ms：hp_shield 主用 + cost 主用 + 其余兜底）
        rec_jobs: List[dict] = []    # 送 FastRecOCR（RapidOCR Rec-Only：pp / 随从攻防 / 统计条）

        def add_digit(kind: str, crop: np.ndarray, **kw):
            job = {"kind": kind, "crop": crop}
            job.update(kw)
            digit_jobs.append(job)

        def add_rec(kind: str, crop: np.ndarray, **kw):
            job = {"kind": kind, "crop": crop}
            job.update(kw)
            rec_jobs.append(job)

        # hp_shield
        hp_mine = sorted([d for d in by_cls["hp_shield"] if _box_center(d["box"])[1] >= 0.45 * H], key=lambda d: -d["conf"])
        hp_opp = sorted([d for d in by_cls["hp_shield"] if _box_center(d["box"])[1] < 0.45 * H], key=lambda d: -d["conf"])
        hp_me_box = hp_mine[0]["box"] if hp_mine else None
        hp_opp_box = hp_opp[0]["box"] if hp_opp else None
        hp_crops: Dict[str, np.ndarray] = {}
        if hp_me_box:
            hp_crops["me"] = _crop_rel(frame, hp_me_box, GEOM["hp_crop"])
            add_digit("hp", hp_crops["me"], side="me")
        if hp_opp_box:
            hp_crops["opp"] = _crop_rel(frame, hp_opp_box, GEOM["hp_crop"])
            add_digit("hp", hp_crops["opp"], side="opp")

        # pp_box（主用 FastRecOCR，同时送 DigitCRNN 兜底；保留能量球亮起数做 pp=0 校验）
        pp_mine = sorted([d for d in by_cls["pp_box"] if _box_center(d["box"])[1] >= 0.45 * H], key=lambda d: -d["conf"])
        pp_opp = sorted([d for d in by_cls["pp_box"] if _box_center(d["box"])[1] < 0.45 * H], key=lambda d: -d["conf"])
        pp_me_box = pp_mine[0]["box"] if pp_mine else None
        pp_opp_box = pp_opp[0]["box"] if pp_opp else None
        pp_orbs: Dict[str, Optional[int]] = {"me": None, "opp": None}
        for side, pb in (("me", pp_me_box), ("opp", pp_opp_box)):
            if not pb:
                continue
            orbs_lit = _lit_orb_count(frame, pb) if side == "me" else None
            pp_orbs[side] = orbs_lit
            c_pp = _crop_rel(frame, pb, GEOM["pp_num_crop"])
            c_mx = _crop_rel(frame, pb, GEOM["pp_max_crop"])
            add_digit("pp", c_pp, side=side, orbs_lit=orbs_lit)
            add_rec("pp", c_pp, side=side, orbs_lit=orbs_lit)
            add_rec("pp_max", c_mx, side=side)

        # stats_bar（先裁掉宽/窄屏外围冗余边，再按 3 格独立切分送 FastRecOCR + DigitCRNN 互验）
        stats_mine = sorted([d for d in by_cls["stats_bar"] if _box_center(d["box"])[0] < 0.5 * W], key=lambda d: -d["conf"])
        stats_opp = sorted([d for d in by_cls["stats_bar"] if _box_center(d["box"])[0] >= 0.5 * W], key=lambda d: -d["conf"])
        stats_me_box = stats_mine[0]["box"] if stats_mine else None
        stats_opp_box = stats_opp[0]["box"] if stats_opp else None
        for side, sb in (("me", stats_me_box), ("opp", stats_opp_box)):
            if not sb:
                continue
            sb_trim = _trim_stats_bar(frame, sb)
            sy0, sy1 = GEOM["stats_digit_y"]
            for ci, (cx0, cx1) in enumerate(GEOM["stats_cell_x"]):
                cc = _crop_rel(frame, sb_trim, (cx0, sy0, cx1, sy1))
                add_digit("stat", cc, side=side, cell=ci)
                add_rec("stat", cc, side=side, cell=ci)

        # --- 3.3 随从 / 护符：先过 <2ms 场面几何精校层（红血盾锚定 + 水晶翼超进化 + 护符翻转 + 可攻光环）---
        t_geo = time.perf_counter()
        ctx = _safe_canvas(H, W)
        me_unit_dets, me_amulet_dets, geo_dbg_me = _refine_board_side(
            frame, ctx, "me",
            sorted(by_cls["me_unit"] + by_cls["me_unit_can_attack"] + by_cls["me_unit_rush_only"], key=lambda d: _box_center(d["box"])[0]),
            sorted(by_cls["me_amulet"], key=lambda d: _box_center(d["box"])[0]),
        )
        opp_unit_dets, opp_amulet_dets, geo_dbg_opp = _refine_board_side(
            frame, ctx, "opp",
            sorted(by_cls["opp_unit"], key=lambda d: _box_center(d["box"])[0]),
            sorted(by_cls["opp_amulet"], key=lambda d: _box_center(d["box"])[0]),
        )
        geo_ms = (time.perf_counter() - t_geo) * 1000.0

        # 攻防徽章数字裁剪（主用 FastRecOCR，DigitCRNN 兜底）：几何精校随从按精确徽章中心裁，兜底框沿用旧裁剪
        for d in me_unit_dets + opp_unit_dets:
            if d.get("_atk_center") is not None and d.get("_hp_center") is not None:
                ca = _crop_unit_badge_at(frame, d["_atk_center"][0], d["_atk_center"][1], ctx[2], ctx[3])
                ch = _crop_unit_badge_at(frame, d["_hp_center"][0], d["_hp_center"][1], ctx[2], ctx[3])
            else:
                ca = _crop_unit_badge(frame, d["box"], "atk")
                ch = _crop_unit_badge(frame, d["box"], "hp")
            add_digit("atk", ca, det=d)
            add_digit("hp", ch, det=d)
            add_rec("atk", ca, det=d)
            add_rec("hp_unit", ch, det=d)
            # 双位数血量兜底（如 "11"）：RapidOCR 对双位血字读空/误读，DigitCRNN 在红盾外接框上可稳定读出
            # 仅当红盾外接框明显偏宽（纵横比 >= 1.15，双位数字才会把红盾拉宽）才追加该 CRNN job（每帧 0–1 个，避免多余批开销）
            sbox = d.get("_shield_box")
            if sbox and len(sbox) >= 4 and (sbox[2] - sbox[0]) >= float(BOARD_GEO["hp_bbox_min_aspect"]) * max(1.0, (sbox[3] - sbox[1])):
                add_digit("hp_bbox", _crop_shield_box(frame, sbox), det=d)

        # 护符右下角倒数 / 土片层数徽章（含结晶随从护符）：与本帧数字/OCR 一并批处理（几乎零额外耗时）
        for d in me_amulet_dets + opp_amulet_dets:
            cd_crop = _amulet_countdown_crop(frame, d["box"])
            add_digit("amulet_cd", cd_crop, det=d)
            add_rec("amulet_cd", cd_crop, det=d)

        # --- 3.4 手牌：费用球 + 顶部卡名条（邻卡动态截断，杜绝把右侧卡的卡名/插画裁进来）---
        hand_dets = sorted(by_cls["hand_card"], key=lambda d: d["box"][0])
        hand_geo: List[dict] = []
        for i, d in enumerate(hand_dets):
            x0, y0, x1, y1 = d["box"]
            bw = max(1.0, float(x1 - x0)); bh = max(1.0, float(y1 - y0))
            if i + 1 < len(hand_dets):
                vis_x1 = min(float(x1), float(hand_dets[i + 1]["box"][0]) + 0.04 * bw)
            else:
                vis_x1 = float(x1)
            vis_x1 = max(min(float(x1), x0 + 0.20 * bw), vis_x1)
            vis_w = max(1.0, vis_x1 - x0)
            hand_geo.append({"bw": bw, "bh": bh, "vis_x1": vis_x1, "vis_w": vis_w, "expose": vis_w / bw})
            add_digit("cost", _crop_rel(frame, d["box"], GEOM["hand_cost_crop"]), det=d)
            if bw >= float(GEOM["hand_name_min_bw"]):
                ny = GEOM["hand_name_y"]
                nx0 = max(x0 + 0.22 * bw, x0 + 0.20 * vis_w)
                add_rec("hand_name", _crop_abs(frame, nx0, y0 + ny[0] * bh, vis_x1, y0 + ny[1] * bh), det=d)

        # --- 3.5 批量数字识别（DigitCRNN + FastRecOCR Rec-Only）---
        digit_results: List[Tuple[str, float]] = []
        if digit_jobs:
            t = time.perf_counter()
            try:
                digit_results = self.digits.predict_batch([j["crop"] for j in digit_jobs])
            except Exception:
                digit_results = [("", 0.0)] * len(digit_jobs)
            t_dig += (time.perf_counter() - t) * 1000.0

        from vision_v2.digit_net import parse_int, parse_pp
        res_by_job: Dict[int, Tuple[str, float]] = {i: digit_results[i] for i in range(len(digit_jobs))}
        hp_val = {"me": None, "opp": None}
        hp_conf = {"me": 0.0, "opp": 0.0}
        pp_crnn = {"me": (None, None), "opp": (None, None)}
        pp_crnn_txt = {"me": "", "opp": ""}
        stat_crnn = {"me": [None, None, None], "opp": [None, None, None]}
        stat_crnn_conf = {"me": [0.0, 0.0, 0.0], "opp": [0.0, 0.0, 0.0]}
        atk_crnn: Dict[int, Tuple[str, float]] = {}
        hp_unit_crnn: Dict[int, Tuple[str, float]] = {}
        hp_bbox_crnn: Dict[int, Tuple[str, float]] = {}
        cost_res: Dict[int, Tuple[str, float]] = {}
        amulet_cd_crnn: Dict[int, Tuple[str, float]] = {}
        amulet_cd_rec: Dict[int, Tuple[str, float]] = {}
        hand_name_res: Dict[int, Tuple[str, float]] = {}

        for i, job in enumerate(digit_jobs):
            text, conf = res_by_job.get(i, ("", 0.0))
            k = job["kind"]
            if k == "hp" and job.get("side") in ("me", "opp") and "det" not in job:
                v = parse_int(text, lo=0, hi=99)
                if v is not None and conf >= 0.45:
                    hp_val[job["side"]] = v
                    hp_conf[job["side"]] = conf
                if v is None or conf < 0.75:
                    add_rec("hp", hp_crops[job["side"]], side=job["side"])
            elif k == "hp" and "det" in job:
                hp_unit_crnn[id(job["det"])] = (text, conf)
            elif k == "hp_bbox" and "det" in job:
                hp_bbox_crnn[id(job["det"])] = (text, conf)
            elif k == "pp":
                pp_crnn[job["side"]] = parse_pp(text, orbs_lit=job.get("orbs_lit"))
                pp_crnn_txt[job["side"]] = text
            elif k == "stat":
                v = parse_int(text, lo=0, hi=99)
                stat_crnn[job["side"]][job["cell"]] = v
                stat_crnn_conf[job["side"]][job["cell"]] = conf
            elif k == "atk":
                atk_crnn[id(job["det"])] = (text, conf)
            elif k == "cost":
                cost_res[id(job["det"])] = (text, conf)
                # 费用球 DigitCRNN 置信 < 0.80 的槽位（窄屏小绿球常读错）补跑一路 FastRecOCR 复核
                if conf < 0.80:
                    add_rec("cost", job["crop"], det=job["det"])
            elif k == "amulet_cd" and "det" in job:
                amulet_cd_crnn[id(job["det"])] = (text, conf)

        rec_results: List[Tuple[str, float]] = []
        if rec_jobs:
            t = time.perf_counter()
            try:
                rec_results = self.fast_rec.predict_batch(
                    [j["crop"] for j in rec_jobs],
                    kinds=[j["kind"] for j in rec_jobs],
                )
            except Exception:
                rec_results = [("", 0.0)] * len(rec_jobs)
            t_dig += (time.perf_counter() - t) * 1000.0

        pp_rec_raw = {"me": ("", 0.0), "opp": ("", 0.0)}
        pp_max_rec = {"me": (None, 0.0), "opp": (None, 0.0)}
        stats_val = {"me": list(stat_crnn["me"]), "opp": list(stat_crnn["opp"])}
        stat_conf = {"me": list(stat_crnn_conf["me"]), "opp": list(stat_crnn_conf["opp"])}
        atk_res: Dict[int, Tuple[str, float]] = dict(atk_crnn)
        hp_unit_res: Dict[int, Tuple[str, float]] = dict(hp_unit_crnn)
        atk_src_fast: Dict[int, bool] = {}
        hp_src_fast: Dict[int, bool] = {}
        # 随从攻防 FastRec：>=0.55 强采信；0.15~0.55 仅作「受控弱候选」（须通过 卡表身材+8 的合理性门，见 _mk_unit_item）
        atk_fast_weak: Dict[int, Tuple[str, float]] = {}
        hp_fast_weak: Dict[int, Tuple[str, float]] = {}

        for i, job in enumerate(rec_jobs):
            text, conf = rec_results[i] if i < len(rec_results) else ("", 0.0)
            k = job["kind"]
            if k == "hp":
                v = parse_int(text, lo=0, hi=99)
                side = job["side"]
                if v is not None and (hp_val[side] is None or conf >= 0.30):
                    hp_val[side] = v
                    hp_conf[side] = max(hp_conf[side], conf)
            elif k == "pp":
                pp_rec_raw[job["side"]] = (text, conf)
            elif k == "pp_max":
                v = parse_int(text, lo=1, hi=10)
                if v is not None:
                    pp_max_rec[job["side"]] = (v, conf)
            elif k == "stat":
                side, ci = job["side"], job["cell"]
                v = parse_int(text, lo=0, hi=99)
                # 统计条优先采信 FastRecOCR（避免宽/窄屏字形误差）；若仅读出明显偏大噪点而 CRNN 高置信时保留 CRNN
                if v is not None and conf >= 0.15:
                    if ci == 0 and v >= 10 and stat_crnn[side][ci] is not None and stat_crnn[side][ci] <= 9 and stat_crnn_conf[side][ci] >= 0.90:
                        pass
                    elif v >= 45 and stat_crnn[side][ci] is not None and stat_crnn[side][ci] < 45 and stat_crnn_conf[side][ci] >= 0.95:
                        pass
                    else:
                        stats_val[side][ci] = v
                        stat_conf[side][ci] = conf
            elif k == "atk":
                # 采信门槛 0.12 → 0.55（仅纯数字）：>=0.55 直接强采信；0.15~0.55 仅存弱候选（后面还要过 卡表+8 合理性门）
                v = _pure_int(text, 0, 99)
                if v is not None and conf >= 0.55:
                    atk_res[id(job["det"])] = (str(v), conf)
                    atk_src_fast[id(job["det"])] = True
                elif v is not None and conf >= 0.15:
                    atk_fast_weak[id(job["det"])] = (str(v), conf)
            elif k == "hp_unit":
                v = _pure_int(text, 0, 99)
                if v is not None and conf >= 0.55:
                    hp_unit_res[id(job["det"])] = (str(v), conf)
                    hp_src_fast[id(job["det"])] = True
                elif v is not None and conf >= 0.15:
                    hp_fast_weak[id(job["det"])] = (str(v), conf)
            elif k == "amulet_cd" and "det" in job:
                amulet_cd_rec[id(job["det"])] = (text, conf)
            elif k == "hand_name" and "det" in job:
                hand_name_res[id(job["det"])] = (text, conf)
            elif k == "cost" and "det" in job:
                v = _pure_int(text, 0, 12)
                det_id = id(job["det"])
                if v is not None and conf >= 0.55:
                    _old_t, old_c = cost_res.get(det_id, ("", 0.0))
                    # FastRec 复核仅在「原 CRNN 置信低」或「FastRec 置信更高」时覆盖
                    if old_c < 0.80 and (conf >= old_c or old_c < 0.30):
                        cost_res[det_id] = (str(v), conf)

        # PP 汇总融合：FastRecOCR 主解析 + pp_max 子区补充 + DigitCRNN 兜底 + orbs_lit==0 强约束
        pp_val = {"me": (None, None), "opp": (None, None)}
        pp_text = {"me": "", "opp": ""}
        for side in ("me", "opp"):
            r_txt, r_conf = pp_rec_raw[side]
            orbs_lit = pp_orbs[side]
            cur, mx = parse_pp(r_txt, orbs_lit=orbs_lit)
            c_cur, c_mx = pp_crnn[side]
            mx_sub, mx_sub_conf = pp_max_rec[side]
            if cur is None and c_cur is not None:
                cur = c_cur
            if mx is None:
                if mx_sub is not None and mx_sub_conf >= 0.25:
                    mx = mx_sub
                elif c_mx is not None:
                    mx = c_mx
            elif ("/" not in r_txt) and (mx_sub is not None and mx_sub_conf >= 0.35):
                # 无 '/' 时（例如 "0 710" 或 "1"），优先采信高置信右半上限子区，其次 CRNN 显式 X/Y
                if mx_sub_conf >= 0.45 and (orbs_lit == 0 or side == "opp"):
                    mx = mx_sub
                elif c_mx is not None and "/" in pp_crnn_txt[side]:
                    mx = c_mx
                elif orbs_lit == 0 or side == "opp":
                    mx = mx_sub
            if orbs_lit is not None and orbs_lit <= 0:
                cur = 0
            if cur is not None and mx is not None and cur > mx and mx > 0:
                cur = mx
            pp_val[side] = (cur, mx)
            pp_text[side] = f"{r_txt}|{pp_crnn_txt[side]}"

        # --- 3.6 DINOv2 批量卡画检索 ---
        emb = self.embedder
        t = time.perf_counter()
        # 严格锁定候选池（按职业 + 卡牌类型，禁止跨职业错认）
        pool_me_units = self._pool_unit(deck_ids, me_cls)
        pool_opp_units = self._pool_unit(None, opp_cls)
        pool_me_amulets = self._pool_amulet(deck_ids, me_cls)
        pool_opp_amulets = self._pool_amulet(None, opp_cls)
        pool_hand = self._pool_hand(deck_ids, me_cls)

        unit_crops = [
            _crop_rel(frame, d["box"], GEOM["unit_art_crop_super"] if d.get("_super") else GEOM["unit_art_crop"])
            for d in me_unit_dets + opp_unit_dets
        ]
        amulet_crops = [_crop_rel(frame, d["box"], GEOM["amulet_crop"]) for d in me_amulet_dets + opp_amulet_dets]

        # 手牌：插画裁剪严格限定在 [x0 + 0.18*bw, vis_x1]（vis_x1=右侧邻卡遮挡边界），绝不把右卡的插画裁进来
        hand_crops: List[np.ndarray] = []
        hand_costs: List[Optional[int]] = []
        hand_cost_confs: List[float] = []
        hand_name_txts: List[str] = []
        hand_name_confs: List[float] = []
        hand_expose: List[float] = []
        if hand_dets:
            h_rect = GEOM["hand_art_crop"]
            for i, d in enumerate(hand_dets):
                g = hand_geo[i]
                x0, y0, x1, y1 = d["box"]
                bw, bh = g["bw"], g["bh"]
                ax0 = x0 + 0.18 * bw
                ax1 = max(ax0 + 0.06 * bw, g["vis_x1"])
                ax1 = min(float(x1), ax1)
                hand_crops.append(_crop_abs(frame, ax0, y0 + h_rect[1] * bh, ax1, y0 + h_rect[3] * bh))
                hand_expose.append(float(g["expose"]))
                ct, cc = cost_res.get(id(d), ("", 0.0))
                cv = parse_int(ct, lo=0, hi=12) if cc >= 0.45 else None
                hand_costs.append(cv)
                hand_cost_confs.append(float(cc))
                nt, nc = hand_name_res.get(id(d), ("", 0.0))
                hand_name_txts.append(str(nt or ""))
                hand_name_confs.append(float(nc or 0.0))

        me_unit_matches: List[List[dict]] = []
        opp_unit_matches: List[List[dict]] = []
        me_amulet_matches: List[List[dict]] = []
        opp_amulet_matches: List[List[dict]] = []
        hand_matches: List[List[dict]] = []
        hand_lh_matches: List[List[dict]] = []
        hand_full_matches: Dict[int, List[dict]] = {}
        cand_hand: List[int] = []
        try:
            # 三类裁剪（随从 / 护符 / 手牌）合并为 1 次 DINOv2 前向：embed_batch 每次调用有 ~6–7 ms 固定开销，
            # 3 次 → 1 次可省 ~13 ms（终盘/超进化回合 digit 之外的最大单项）；embedding 视图无关（match_feats 时再按视角取池）
            n_u, n_a, n_h = len(unit_crops), len(amulet_crops), len(hand_crops)
            feats_all = emb.embed_batch(unit_crops + amulet_crops + hand_crops) if (n_u + n_a + n_h) > 0 else None
            if feats_all is not None and n_u > 0:
                n_me = len(me_unit_dets)
                feats_u = feats_all[:n_u]
                if n_me > 0:
                    me_unit_matches = emb.match_feats(feats_u[:n_me], view="center_zoom", candidate_ids=pool_me_units, topk=3)
                if len(opp_unit_dets) > 0:
                    opp_unit_matches = emb.match_feats(feats_u[n_me:], view="center_zoom", candidate_ids=pool_opp_units, topk=3)
            if feats_all is not None and n_a > 0:
                n_ma = len(me_amulet_dets)
                feats_a = feats_all[n_u:n_u + n_a]
                if n_ma > 0:
                    me_amulet_matches = emb.match_feats(feats_a[:n_ma], view="full", candidate_ids=pool_me_amulets, topk=3)
                if len(opp_amulet_dets) > 0:
                    opp_amulet_matches = emb.match_feats(feats_a[n_ma:], view="full", candidate_ids=pool_opp_amulets, topk=3)
            if feats_all is not None and n_h > 0:
                # 手牌全部一次前向；按露出宽度自适应视角：露出 < 0.72*bw 用 left_half，否则 full 与 left_half 取高分
                feats_h = feats_all[n_u + n_a:]
                cand_hand = list(pool_hand if pool_hand else emb.all_card_ids)
                hand_lh_matches = emb.match_feats(feats_h, view="left_half", candidate_ids=cand_hand,
                                                  topk=12, base_only=True)
                full_idx = [i for i, ex in enumerate(hand_expose) if ex >= 0.72]
                if full_idx:
                    fm_list = emb.match_feats(feats_h[full_idx], view="full", candidate_ids=cand_hand,
                                              topk=12, base_only=True)
                    for j, hi in enumerate(full_idx):
                        hand_full_matches[hi] = fm_list[j] if j < len(fm_list) else []
        except Exception as exc:  # noqa: BLE001
            raw["_v2_error"] = f"embedder: {exc}"
        t_emb += (time.perf_counter() - t) * 1000.0

        # 手牌三路融合定案：DINOv2 0.45 / 顶部卡名条前缀模糊 0.45（≥2 汉字且前缀分 ≥0.75 强锁定）/ 费用 ±0.12/−0.14
        t_fuse0 = time.perf_counter()
        if hand_dets:
            try:
                hand_matches = self._fuse_hand_candidates(
                    hand_lh_matches, hand_full_matches, hand_name_txts, hand_costs, hand_cost_confs, cand_hand,
                )
            except Exception as exc:  # noqa: BLE001
                raw["_v2_error"] = f"hand_fuse: {exc}"
                hand_matches = hand_lh_matches
        fuse_ms = (time.perf_counter() - t_fuse0) * 1000.0

        # --- 3.7 进化球（EP / SEP：基于真实 hp_shield 锚定 + HSV 亮菱判定，<1ms）---
        evo_cnt = {"me": 0, "opp": 0}
        sep_cnt = {"me": 0, "opp": 0}
        inferred_orb_boxes: List[Tuple[str, str, Tuple[float, float, float, float], int]] = []
        # 未解锁门槛：第 1~2 回合（我方最大 PP <= 2）EP/SEP 尚未解锁，球下两枚菱形只是亮金属占位，不代表可用点数
        _pp_me_max_orb = pp_val["me"][1]
        _orb_lock_gate = (_pp_me_max_orb is not None and _pp_me_max_orb < int(GEOM["orb_unlock_min_pp"]))
        orb_pip_debug: Dict[str, dict] = {}
        for side, hp_b in (("me", hp_me_box), ("opp", hp_opp_box)):
            if not hp_b:
                continue
            if side == "me":
                sx0, _, sx1, _ = hp_b
                sw = max(4.0, sx1 - sx0)
                hand_exp = any(
                    d["box"][0] < sx0 - 0.5 * sw and (d["box"][3] - d["box"][1]) > 0.14 * H
                    for d in hand_dets
                )
            else:
                hand_exp = True
            orb_boxes = _infer_orb_boxes_from_shield(hp_b, side=side, hand_expanded=hand_exp)
            ep_prof = _orb_pip_profile(frame, orb_boxes["evo"], cfg=self.cfg)
            sep_prof = _orb_pip_profile(frame, orb_boxes["super_evo"], cfg=self.cfg)
            ep_lit = int(ep_prof.get("count", 0))
            sep_lit = int(sep_prof.get("count", 0))
            if _orb_lock_gate:
                ep_lit, sep_lit = 0, 0
            evo_cnt[side] = int(ep_lit)
            sep_cnt[side] = int(sep_lit)
            orb_pip_debug[side] = {"evo": ep_prof, "sep": sep_prof, "gate": bool(_orb_lock_gate)}
            inferred_orb_boxes.append((side, "evo", orb_boxes["evo"], ep_lit))
            inferred_orb_boxes.append((side, "super_evo", orb_boxes["super_evo"], sep_lit))

        # --- 3.8 组装 raw ---
        def _mk_unit_item(idx: int, d: dict, side: str, matches: List[dict]) -> dict:
            bx = d["box"]
            top = matches[0] if matches else None
            cid = int(top["card_id"]) if top else 0
            meta = self._card_meta.get(cid, {})
            is_evo = bool(top.get("is_evolved", False)) if top else False
            vtype = str(top.get("variant_type", "base")) if top else "base"
            # 超进化态来自几何层「水晶翼判别」（_detect_super_evolved_wings）；判定为超进化即同步置 evolved=True
            super_evo = bool(d.get("_super", False))
            if super_evo:
                is_evo = True
            det_id = id(d)
            # 卡表进化后身材（超进化 +3/+3、普通进化 +2/+2），用于离谱攻防拦截与回落
            has_meta = bool(meta)
            base_atk = int(meta.get("attack") or 0) if has_meta else 0
            base_hp = int(meta.get("health") or 1) if has_meta else 1
            if has_meta:
                if super_evo:
                    base_atk += 3
                    base_hp += 3
                elif is_evo:
                    base_atk += 2
                    base_hp += 2

            def _pick_stat(cands: List[Tuple[Optional[int], float, str]], cap: int) -> Tuple[Optional[int], Optional[str]]:
                return _pick_unit_stat(cands, cap)

            af_txt, af_c = atk_res.get(det_id, ("", 0.0))
            ac_txt, ac_c = atk_crnn.get(det_id, ("", 0.0))
            atk_cands: List[Tuple[Optional[int], float, str]] = []
            if atk_src_fast.get(det_id):
                atk_cands.append((_pure_int(af_txt, 0, 99), float(af_c), "fastrec"))
            aw_txt, aw_c = atk_fast_weak.get(det_id, ("", 0.0))
            if aw_txt:
                # 弱候选：受 _pick_stat 的 cap=进化后卡表+8 约束（离谱身材直接拦掉）；采信来源标 fastrec_weak
                atk_cands.append((_pure_int(aw_txt, 0, 99), float(aw_c), "fastrec_weak"))
            if ac_c >= 0.45:
                atk_cands.append((_pure_int(ac_txt, 0, 99), float(ac_c), "crnn"))
            atk, atk_src_v = _pick_stat(atk_cands, base_atk + 8 if has_meta else 99)
            if atk is None:
                atk = base_atk if has_meta else 0
                atk_src = "meta"
            else:
                atk_src = atk_src_v or "meta"

            hf_txt, hf_c = hp_unit_res.get(det_id, ("", 0.0))
            hp_cands: List[Tuple[Optional[int], float, str]] = []
            if hp_src_fast.get(det_id):
                hp_cands.append((_pure_int(hf_txt, 0, 99), float(hf_c), "fastrec"))
            hw_txt, hw_c = hp_fast_weak.get(det_id, ("", 0.0))
            if hw_txt:
                hp_cands.append((_pure_int(hw_txt, 0, 99), float(hw_c), "fastrec_weak"))
            hb_txt, hb_c = hp_bbox_crnn.get(det_id, ("", 0.0))
            if hb_c >= 0.45:
                hp_cands.append((parse_int(hb_txt, lo=0, hi=99), float(hb_c), "crnn_bbox"))
            hc_txt, hc_c = hp_unit_crnn.get(det_id, ("", 0.0))
            if hc_c >= 0.45:
                hp_cands.append((_pure_int(hc_txt, 0, 99), float(hc_c), "crnn"))
            hp, hp_src_v = _pick_stat(hp_cands, base_hp + 8 if has_meta else 99)
            if hp is None:
                hp = base_hp if has_meta else 1
                hp_src = "meta"
            else:
                hp_src = hp_src_v or "meta"
            conf = float(top.get("score", 0.0)) if top else 0.0
            item: Dict[str, Any] = {
                "slot": idx,
                "card": cid,
                "kind": "unit",
                "confidence": round(min(0.99, max(0.05, conf)), 3),
                "score": round(conf, 4),
                "center": [round(_box_center(bx)[0] / W, 4), round(_box_center(bx)[1] / H, 4)],
                "variant_type": vtype,
                "is_evolved": is_evo,
                "evolved": bool(is_evo),
                "super_evolved": bool(super_evo),
                "low_confidence": bool(top is None or conf < 0.40),
                "atk": int(atk),
                "hp": int(hp),
                "max_hp": int(meta.get("health") or hp),
                "atk_src": atk_src, "hp_src": hp_src,
                "summoned_this_turn": False,
                "attacked": False,
                "kw": [],  # 与 v1 契约一致：keywords 由引擎按 card_id 自带，不传中文关键词给 live_position
                "rect": _box_norm(bx, W, H),
                "alternatives": [
                    {"card_id": int(r["card_id"]), "name": r.get("name", ""), "score": r.get("score", 0.0),
                     "confidence": r.get("score", 0.0), "is_evolved": bool(r.get("is_evolved", False)),
                     "variant_type": r.get("variant_type", "base")}
                    for r in (matches or [])
                ],
            }
            if side == "me":
                cls_name = d["name"]
                aura = d.get("_aura")
                if aura is not None and cls_name == "me_unit":
                    # 精确外框上的可攻光环二次核验（补建随从 / YOLO 仅给 me_unit 的随从）
                    item["can_attack"] = bool(aura.get("can_attack"))
                    item["leader_attack"] = bool(aura.get("leader_attack"))
                elif cls_name == "me_unit_can_attack":
                    item["can_attack"] = True
                    item["leader_attack"] = True
                elif cls_name == "me_unit_rush_only":
                    item["can_attack"] = True
                    item["leader_attack"] = False
                else:
                    item["can_attack"] = False
                    item["leader_attack"] = False
                item["attacks_remaining"] = 1 if item["can_attack"] else 0
            return item

        def _mk_amulet_item(idx: int, d: dict, side: str, matches: List[dict]) -> dict:
            bx = d["box"]
            top = matches[0] if matches else None
            cid = int(top["card_id"]) if top else 0
            meta = self._card_meta.get(cid, {})
            is_evo = bool(top.get("is_evolved", False)) if top else False
            conf = float(top.get("score", 0.0)) if top else 0.0
            # 护符实时倒数 / 土片层数：FastRecOCR + DigitCRNN 双路，仅采信置信 >=0.50 的合法整数 0..20；
            # 未读到时回落卡表 countdown → 结晶模式（play_modes.crystallize.countdown）
            cd: Optional[int] = None
            cd_src = "meta"
            _dt = id(d)
            _cand_cd: List[Tuple[float, int, str]] = []
            _rt, _rc = amulet_cd_rec.get(_dt, ("", 0.0))
            if _rc >= 0.50:
                _v = _pure_int(_rt, 0, 20)
                if _v is not None:
                    _cand_cd.append((float(_rc), _v, "fastrec"))
            _ct, _cc = amulet_cd_crnn.get(_dt, ("", 0.0))
            if _cc >= 0.50:
                _v = _pure_int(_ct, 0, 20)
                if _v is not None:
                    _cand_cd.append((float(_cc), _v, "crnn"))
            if _cand_cd:
                _cand_cd.sort(key=lambda t: -t[0])
                cd = int(_cand_cd[0][1])
                cd_src = _cand_cd[0][2]
            if cd is None:
                cd = meta.get("countdown")
                if cd is None:
                    for _pm in (meta.get("play_modes") or []):
                        if isinstance(_pm, dict) and (str(_pm.get("mode_type") or "").lower() == "crystallize"
                                                      or str(_pm.get("resulting_card_type") or "") == "护符"):
                            if _pm.get("countdown") is not None:
                                cd = _pm.get("countdown")
                                break
            return {
                "slot": idx, "card": cid, "kind": "amulet",
                "confidence": round(min(0.99, max(0.05, conf)), 3), "score": round(conf, 4),
                "center": [round(_box_center(bx)[0] / W, 4), round(_box_center(bx)[1] / H, 4)],
                "variant_type": str(top.get("variant_type", "base")) if top else "base",
                "is_evolved": is_evo, "evolved": bool(is_evo), "super_evolved": False,
                "low_confidence": bool(top is None or conf < 0.40),
                "countdown": cd, "countdown_src": cd_src, "activated": False,
                "rect": _box_norm(bx, W, H),
                "alternatives": [
                    {"card_id": int(r["card_id"]), "name": r.get("name", ""), "score": r.get("score", 0.0),
                     "confidence": r.get("score", 0.0), "is_evolved": bool(r.get("is_evolved", False)),
                     "variant_type": r.get("variant_type", "base")}
                    for r in (matches or [])
                ],
            }

        # 场面板（按 x 排序，槽位从 0 计）
        me_board: List[dict] = []
        board_dets_me = sorted(
            [(d, "unit") for d in me_unit_dets] + [(d, "amulet") for d in me_amulet_dets],
            key=lambda t: _box_center(t[0]["box"])[0])
        u_ptr = 0
        a_ptr = 0
        # 为每个检测分配匹配结果
        me_unit_by_id = {id(d): (me_unit_matches[i] if i < len(me_unit_matches) else []) for i, d in enumerate(me_unit_dets)}
        opp_unit_by_id = {id(d): (opp_unit_matches[i] if i < len(opp_unit_matches) else []) for i, d in enumerate(opp_unit_dets)}
        me_amu_by_id = {id(d): (me_amulet_matches[i] if i < len(me_amulet_matches) else []) for i, d in enumerate(me_amulet_dets)}
        opp_amu_by_id = {id(d): (opp_amulet_matches[i] if i < len(opp_amulet_matches) else []) for i, d in enumerate(opp_amulet_dets)}
        for slot, (d, kind) in enumerate(board_dets_me):
            if kind == "unit":
                item = _mk_unit_item(slot, d, "me", me_unit_by_id.get(id(d), []))
            else:
                item = _mk_amulet_item(slot, d, "me", me_amu_by_id.get(id(d), []))
            me_board.append(item)

        opp_board: List[dict] = []
        board_dets_opp = sorted(
            [(d, "unit") for d in opp_unit_dets] + [(d, "amulet") for d in opp_amulet_dets],
            key=lambda t: _box_center(t[0]["box"])[0])
        for slot, (d, kind) in enumerate(board_dets_opp):
            if kind == "unit":
                item = _mk_unit_item(slot, d, "opp", opp_unit_by_id.get(id(d), []))
            else:
                item = _mk_amulet_item(slot, d, "opp", opp_amu_by_id.get(id(d), []))
            opp_board.append(item)

        # 手牌
        hand_ids: List[int] = []
        hand_conf: List[float] = []
        hand_alts: List[List[dict]] = []
        hand_ocr: List[dict] = []
        for i, d in enumerate(hand_dets):
            rr = hand_matches[i] if i < len(hand_matches) else []
            top = rr[0] if rr else None
            cid = int(top["card_id"]) if top else 0
            score = float(top.get("score", 0.0)) if top else 0.0
            # 三路融合分已归一化到 0..1 置信度（卡名缺失时退化为 DINO + 费用）
            conf = round(min(0.99, max(0.0, score)), 3) if top else 0.0
            conf = max(0.0, min(1.0, conf))
            bx = d["box"]
            hand_ids.append(cid)
            hand_conf.append(conf)
            hand_alts.append([{"card_id": int(r["card_id"]), "name": r.get("name", ""), "score": r.get("score", 0.0),
                               "confidence": round(max(0.0, min(1.0, float(r.get("score", 0.0)))), 3)}
                              for r in rr])
            hand_ocr.append({
                "x": round(_box_center(bx)[0] / W, 4), "y": round(bx[1] / H + 0.03, 4),
                "ocr_text": (hand_name_txts[i] if i < len(hand_name_txts) and hand_name_txts[i] else (top.get("name", "") if top else "")),
                "name_ocr_text": (hand_name_txts[i] if i < len(hand_name_txts) else ""),
                "name_ocr_conf": round(float(hand_name_confs[i]) if i < len(hand_name_confs) else 0.0, 3),
                "ocr_score": round(score, 4),
                "orb_cost": hand_costs[i] if i < len(hand_costs) else None,
                "cost_conf": round(float(hand_cost_confs[i]) if i < len(hand_cost_confs) else 0.0, 3),
                "art_rect": _box_norm(bx, W, H),
                "card_id": cid, "name": (top.get("name", "") if top else ""),
                "score": round(score, 4), "confidence": conf,
                "is_evolved": bool(top.get("is_evolved", False)) if top else False,
                "alternatives": hand_alts[-1],
            })

        # 跨帧手牌锁定：同回合内若本帧手牌明显缩水（遮挡/抖动）且是上次锁定的子集 → 沿用锁定结果
        hand_sig = tuple(hand_ids)
        lock = self._hand_lock
        if hand_ids and lock.get("ids") and len(hand_ids) < len(lock["ids"]) and lock.get("turn") == my_turn:
            subset = set(x for x in hand_ids if x) <= set(lock["ids"])
            if subset and lock.get("hits", 0) < 4 and len(lock["ids"]) - len(hand_ids) <= 3:
                # 判定为抖动：沿用锁定
                hand_ids = list(lock["ids"])
                hand_ocr = list(lock.get("hand_ocr") or hand_ocr)
                hand_conf = list(lock.get("hand_confidence") or hand_conf)
                hand_alts = list(lock.get("hand_alternatives") or hand_alts)
                hand_costs = list(lock.get("hand_costs") or hand_costs)
                self._hand_lock["hits"] = lock.get("hits", 0) + 1
            else:
                self._hand_lock = {"ids": hand_ids, "hand_ocr": hand_ocr, "hand_confidence": hand_conf,
                                   "hand_alternatives": hand_alts, "hand_costs": hand_costs,
                                   "turn": my_turn, "hits": 0}
        else:
            if hand_ids:
                self._hand_lock = {"ids": hand_ids, "hand_ocr": hand_ocr, "hand_confidence": hand_conf,
                                   "hand_alternatives": hand_alts, "hand_costs": hand_costs,
                                   "turn": my_turn, "hits": 0}

        # 额外能量点按钮
        extra_present = False
        extra_avail: Optional[bool] = None
        if by_cls["extra_pp_btn"]:
            eb = sorted(by_cls["extra_pp_btn"], key=lambda d: -d["conf"])[0]
            extra_present = True
            extra_avail = _extra_pp_available(frame, eb["box"])

        first: Optional[int] = None
        if extra_present:
            first = 1
        elif my_turn is not None:
            first = 0

        pp_me_cur, pp_me_max = pp_val["me"]
        pp_opp_cur, pp_opp_max = pp_val["opp"]
        # 若 pp 数字全失败但 orb 数有效，用 orb 数回填
        if pp_me_cur is None and pp_me_box is not None:
            lit = _lit_orb_count(frame, pp_me_box)
            if lit is not None:
                pp_me_cur = lit
        if pp_opp_cur is None and pp_opp_box is not None:
            lit = _lit_orb_count(frame, pp_opp_box)
            if lit is not None:
                pp_opp_cur = lit
        if pp_me_max is None and pp_me_cur is not None and pp_me_cur > 0 and my_turn:
            pp_me_max = pp_me_cur

        turn: Optional[int] = None
        if first is not None and my_turn is not None and pp_me_max is not None and pp_me_max > 0:
            turn = int((2 * pp_me_max - (1 if my_turn else 2)) + first)

        me.update({
            "extra_pp_available": extra_avail,
            "hp": hp_val["me"],
            "pp": pp_me_cur,
            "max_pp": pp_me_max,
            "hand_count": stats_val["me"][0],
            "deck_count": stats_val["me"][1],
            "graveyard_count": stats_val["me"][2],
            "evo": min(2, evo_cnt["me"]),
            "super_evo": min(2, sep_cnt["me"]),
            "hand": hand_ids,
            "hand_confidence": hand_conf,
            "hand_alternatives": hand_alts,
            "hand_costs": hand_costs,
            "hand_ocr": hand_ocr,
            "board": me_board,
        })
        opp.update({
            "hp": hp_val["opp"],
            "pp": pp_opp_cur,
            "max_pp": pp_opp_max,
            "hand_count": stats_val["opp"][0],
            "deck_count": stats_val["opp"][1],
            "graveyard_count": stats_val["opp"][2],
            "evo": min(2, evo_cnt["opp"]),
            "super_evo": min(2, sep_cnt["opp"]),
            "board": opp_board,
        })
        raw.update({"me": me, "opp": opp, "my_turn": my_turn, "first": first, "turn": turn, "confidence": 0.9,
                    "opp_turn_signal": bool(my_turn is False)})

        # --- 3.9 overlay_boxes（与 v1 同结构：rect=[x,y,w,h] 归一化 + kind + label）---
        def add_box(key: str, label: str, rect: Sequence[float], kind: str, **extra):
            b = {"key": key, "label": label, "rect": [round(float(v), 5) for v in rect], "kind": kind}
            b.update(extra)
            boxes.append(b)

        if hp_me_box:
            add_box("me_hp", f"我方体力 {me.get('hp')}", _box_norm(hp_me_box, W, H), "turn")
        if pp_me_box:
            add_box("me_pp", f"我方 PP {me.get('pp')}/{me.get('max_pp')}", _box_norm(pp_me_box, W, H), "turn")
        if hp_opp_box:
            add_box("opp_hp", f"对手体力 {opp.get('hp')}", _box_norm(hp_opp_box, W, H), "turn")
        if pp_opp_box:
            add_box("opp_pp", f"对手 PP {opp.get('pp')}/{opp.get('max_pp')}", _box_norm(pp_opp_box, W, H), "turn")
        if stats_me_box:
            add_box("me_stats", f"我方 手牌{me.get('hand_count')} 牌库{me.get('deck_count')} 墓地{me.get('graveyard_count')}",
                    _box_norm(stats_me_box, W, H), "turn")
        if stats_opp_box:
            add_box("opp_stats", f"对手 手牌{opp.get('hand_count')} 牌库{opp.get('deck_count')} 墓地{opp.get('graveyard_count')}",
                    _box_norm(stats_opp_box, W, H), "turn")
        for nm, lst in (("me_unit", me_board), ("opp_unit", opp_board)):
            for it in lst:
                if it.get("kind") == "unit":
                    col = it["atk_src"] + "/" + it["hp_src"]
                    lbl = f"{it.get('card')} {it.get('atk')}/{it.get('hp')}" + (" 进化" if it.get("evolved") else "") + \
                          (" 超进化" if it.get("super_evolved") else "") + (f" [{col}]" if not (it["atk_src"] == "crnn" == it["hp_src"]) else "")
                    if nm == "me_unit":
                        lbl += " 可攻" if it.get("leader_attack") else (" 仅解场" if it.get("can_attack") else " 不可攻")
                else:
                    lbl = f"{it.get('card')} 护符"
                add_box(f"{nm}_{it['slot']}", lbl, it.get("rect") or [0, 0, 0.01, 0.01], "card")
        for i, h in enumerate(hand_ocr):
            add_box(f"me_hand_{i}", f"{h.get('name', '')} 费{h.get('orb_cost')}", h.get("art_rect") or [0, 0, 0.01, 0.01], "card")
        if by_cls["end_turn_mine"]:
            add_box("turn_btn", "我方回合（结束回合）", _box_norm(by_cls["end_turn_mine"][0]["box"], W, H), "turn")
        elif by_cls["end_turn_enemy"]:
            add_box("turn_btn", "敌方回合", _box_norm(by_cls["end_turn_enemy"][0]["box"], W, H), "turn")
        if extra_present and by_cls["extra_pp_btn"]:
            add_box("me_extra_pp", f"额外能量点 {'可用' if extra_avail else '冷却中'}", _box_norm(by_cls["extra_pp_btn"][0]["box"], W, H), "turn")
        for i, (side, kind_o, obox, lit_cnt) in enumerate(inferred_orb_boxes):
            add_box(f"{side}_{kind_o}", f"{'我方' if side == 'me' else '对手'} {'EP' if kind_o == 'evo' else 'SEP'} {lit_cnt}",
                    _box_norm(obox, W, H), "turn")

        elapsed = (time.perf_counter() - t_all) * 1000.0
        meta_out: Dict[str, Any] = {
            "engine": "v2",
            "phase": "battle",
            "yolo_ms": round(yolo_ms, 2),
            "dinov2_ms": round(t_emb, 2),
            "digit_ms": round(t_dig, 2),
            "geo_ms": round(geo_ms, 2),
            "fuse_ms": round(fuse_ms, 2),
            "elapsed_ms": round(elapsed, 1),
            "v2_dets": len(dets),
            "det_counts": {k: len(v) for k, v in by_cls.items() if v},
            "geo_counts": {"me_unit": len(me_unit_dets), "me_amulet": len(me_amulet_dets),
                           "opp_unit": len(opp_unit_dets), "opp_amulet": len(opp_amulet_dets)},
            "board_geo": {"me": geo_dbg_me, "opp": geo_dbg_opp},
            "n_unit_crops": len(unit_crops), "n_amulet_crops": len(amulet_crops), "n_hand_crops": len(hand_crops),
            "n_digit_crops": len(digit_jobs),
            "n_rec_crops": len(rec_jobs),
            "hand_name_texts": [{"text": (hand_name_txts[i] if i < len(hand_name_txts) else ""),
                                 "conf": round(float(hand_name_confs[i]) if i < len(hand_name_confs) else 0.0, 3),
                                 "expose": round(float(hand_expose[i]) if i < len(hand_expose) else 1.0, 3)}
                                for i in range(len(hand_dets))],
            "pp_text": pp_text,
            "hp_conf": hp_conf,
            "stat_conf": stat_conf,
            "orb_counts": {"evo": evo_cnt, "sep": sep_cnt},
            "orb_pips": orb_pip_debug,
            "image_size": [W, H],
            "cache_hit": None,
        }
        if debug:
            meta_out["debug"] = {"dets": dets, "digit_results": [{"kind": j["kind"], "text": digit_results[i][0],
                                                                  "conf": digit_results[i][1]} for i, j in enumerate(digit_jobs)]}
        return raw, boxes, meta_out