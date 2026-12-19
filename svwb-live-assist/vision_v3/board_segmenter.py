"""Vision v3 — 模块 2：无训练 1D 轨道场面切槽器（零 YOLO、零权重）。

输入：`clean_rgb`（canvas.py 输出的纯净 16:9 安全画布）+ `ctx`（+ 可选 my_turn）。
输出：双侧（`opp` / `me`）槽位列表，每个槽位：
  - kind: "unit" | "amulet"
  - box: [x0, y0, x1, y1]（clean 像素坐标）
  - unit: atk/hp（tight-crop 数字徽章：FastRec 双通道 + DigitCRNN 兜底）、super_evolved、
          evolved_glow（圆球进化光团）、can_attack、leader_attack、guarded
  - amulet: countdown（右下角倒数/土片徽章 OCR）

策略（无训练、确定性）：
  1. 随从硬锚定：红血盾连通域（HP 盾）→ rx/ry 中心；蓝剑攻徽章兜底被流光洗白的随从；
  2. 水晶翼超进化判别（以超进化中心 rx-0.046sw 采样双肩亮水晶占比 + 平均亮度）；
  3. 1D 轨道格点生长切槽：以硬锚点盒心为种子，按「相邻盒心距 = (w1+w2)/2 + 间隙」向左右
     逐槽生长；每步在期望位置 ±0.025sw 窗口内用存在性门控（金框 + 高亮 + 边缘 + 饱和）
     或圆形辉光球（146 金圈 / 078 绿球）判定；同格点不重叠约束（min_sep = 半宽和 + 0.014）
     杜绝同一张卡切出多份；无锚点排布用 [0.5, 0.42, 0.58, ...] 种子覆盖；
  4. 数值读取：徽章数字用 tight-crop（亮字掩膜紧框）后 FastRec 双通道主读 + CRNN 兜底；
     护符倒数用白字紧框 + FastRec/CRNN（conf≥0.50、纯整数 0..20，FastRec 优先）。
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vision_v3.canvas import CanvasCtx  # noqa: E402
from vision_v3.hud_v3 import _crnn, _fastrec, _parse_int, detect_turn_button  # noqa: E402

# ---------------------------------------------------------------------------
# 几何 / 阈值常量（实机 17 帧校准）
# ---------------------------------------------------------------------------
GEO: Dict[str, Any] = {
    "shield_band_y": {"opp": (0.345, 0.445), "me": (0.585, 0.680)},
    "shield_band_x": (0.14, 0.86),
    "row_ry": {"opp": 0.394, "me": 0.629},
    "row_tol": 0.025,
    "track_y": {"opp": (0.19, 0.43), "me": (0.43, 0.67)},
    "track_x": (0.14, 0.86),
    "unit_bottom_dy": 0.037,
    "unit_off": {
        "normal": {"cx": 0.039, "w": 0.096, "h": 0.204, "atk_dx": 0.076},
        "super": {"cx": 0.046, "w": 0.136, "h": 0.225, "atk_dx": 0.076},
    },
    "badge_half_w": 0.0269,
    "badge_half_h": 0.049,
    # 超进化水晶翼（以超进化中心 rx-0.046sw 采样；普通卡双肩至多一侧亮）
    "wing_shift": 0.046,
    "wing_y": (-0.17, -0.05),
    "wing_l": (-0.072, -0.049),
    "wing_r": (0.049, 0.072),
    "wing_min_bright": 0.28,
    "wing_min_v": 120.0,
    # 可攻击光环（黄绿 X 剑 Hough 直线 + 青衣外环带）
    "aura_mask_h": (15, 65), "aura_mask_s": 20, "aura_mask_v": 185,
    "aura_hough_min_lines": 3, "aura_hough_min_len": 66.0,
    "aura_hough_alt_lines": 2, "aura_hough_alt_len": 85.0,
    "aura_teal_outer_min": 0.040,
    # 护符右下角倒数/土片徽章（相对护符框，右侧/底部放宽以覆盖跨框大数字）
    "amulet_cd_rect": (0.72, 0.52, 1.20, 1.10),
    "cd_fast_min_conf": 0.50,
    "cd_crnn_min_conf": 0.50,
    "cd_max": 20,
    # 槽位间距先验
    "slot_gap": 0.0175,
    "slot_w": 0.096,
    "slot_h": 0.204,
    "slot_min_extra": 0.014,
    "slot_search_range": 0.025,
    "slot_search_step": 0.005,
    "slot_x_range": (0.15, 0.85),
    "max_slots": 5,
    # 无锚点槽位存在性门控
    "presence_min_gold": 0.035,
    "presence_min_bright": 0.16,
    "presence_min_edge": 0.75,
    "presence_min_sat": 0.10,
    # 圆球进化辉光（146 金圈 / 078 绿球）：大面积平滑高亮团
    "orb_min_bright": 0.55,
    "orb_max_edge": 0.95,
    "orb_min_edge": 0.20,
    # 守护盾：亮黄绿六边形大盾（H 28..55）核心占比 + 环带占比
    "guard_core_min": 0.15,
    "guard_ring_min": 0.10,
}

_LIME = dict(h0=28, h1=55, s=110, v=160)   # 黄绿（光盾/光环主色）
_TEAL = dict(h0=76, h1=104, s=140, v=150)  # 青（ZJ1 超进化可攻光环外沿）


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _crop_norm(clean: np.ndarray, ctx: CanvasCtx, x0n: float, y0n: float, x1n: float, y1n: float) -> np.ndarray:
    H, W = clean.shape[:2]
    x0 = max(0, int(round(ctx.ox + x0n * ctx.sw)))
    x1 = min(W, int(round(ctx.ox + x1n * ctx.sw)))
    y0 = max(0, int(round(ctx.oy + y0n * ctx.sh)))
    y1 = min(H, int(round(ctx.oy + y1n * ctx.sh)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((2, 2, 3), dtype=np.uint8)
    return np.ascontiguousarray(clean[y0:y1, x0:x1])


def _box_from_cx(cx_n: float, y1_n: float, w_n: float, h_n: float) -> List[float]:
    return [cx_n - w_n * 0.5, y1_n - h_n, cx_n + w_n * 0.5, y1_n]


def _norm_box_to_px(boxn: Sequence[float], ctx: CanvasCtx, clean: np.ndarray) -> List[float]:
    H, W = clean.shape[:2]
    x0 = max(0.0, min(float(W), ctx.ox + boxn[0] * ctx.sw))
    y0 = max(0.0, min(float(H), ctx.oy + boxn[1] * ctx.sh))
    x1 = max(0.0, min(float(W), ctx.ox + boxn[2] * ctx.sw))
    y1 = max(0.0, min(float(H), ctx.oy + boxn[3] * ctx.sh))
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


def _box_crop(clean: np.ndarray, box: Sequence[float]) -> np.ndarray:
    H, W = clean.shape[:2]
    x0 = max(0, int(round(box[0]))); y0 = max(0, int(round(box[1])))
    x1 = min(W, int(round(box[2]))); y1 = min(H, int(round(box[3])))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((2, 2, 3), dtype=np.uint8)
    return np.ascontiguousarray(clean[y0:y1, x0:x1])


# ---------------------------------------------------------------------------
# 1) 随从硬锚定：红血盾
# ---------------------------------------------------------------------------
def _digit_pixel_mask(hsv: np.ndarray) -> np.ndarray:
    """徽章内部亮白/亮绿数字像素（用于受限填实被粗体 Buff 数字掏空的盾/剑连通域）。"""
    hh = hsv[:, :, 0].astype(int); ss = hsv[:, :, 1].astype(int); vv = hsv[:, :, 2].astype(int)
    m = ((vv >= 145) & (ss <= 110)) | ((hh >= 30) & (hh <= 95) & (ss >= 65) & (vv >= 120))
    return (m.astype(np.uint8)) * 255


def _absorb_digit_pixels(mask_u8: np.ndarray, hsv: np.ndarray, sw: float, sh: float,
                         close_k: int = 3, env_frac: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """受限数字填实：先以小核闭运算封住红/蓝环上的细缝，再对闭合轮廓的孔洞填实，
    仅当孔洞内含亮白/亮绿数字像素且填充面积相对红/蓝像素不过分膨胀时才吸收，
    避免把大片守护盾黄绿光晕或橙色火焰护符误并入徽章连通域。返回 (merged, keep, ring)。"""
    digit = _digit_pixel_mask(hsv)
    if not digit.any() or not mask_u8.any():
        return mask_u8, np.zeros_like(mask_u8), mask_u8
    ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(close_k) | 1), max(3, int(close_k) | 1)))
    ring = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, ell)
    contours, _hier = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = np.zeros_like(mask_u8)
    min_area = max(16.0, 0.000015 * float(sw) * float(sh))
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aw, ah = w / float(sw), h / float(sh)
        if not (0.014 <= aw <= 0.085 and 0.030 <= ah <= 0.115):
            continue
        car = float(cv2.contourArea(cnt))
        if car < min_area:
            continue
        local = np.zeros((h, w), np.uint8)
        shifted = (cnt.reshape(-1, 2) - np.array([x, y])).astype(np.int32)
        cv2.drawContours(local, [shifted], -1, 255, -1)
        region = local > 0
        filled_area = int(region.sum())
        red_count = int(np.count_nonzero(mask_u8[y:y + h, x:x + w] & local))
        if red_count <= 0 or filled_area > 2.8 * red_count:
            continue
        dig_count = int(np.count_nonzero(digit[y:y + h, x:x + w] & local))
        if dig_count < max(4, int(0.02 * filled_area)):
            continue
        keep[y:y + h, x:x + w][region] = 255
    if keep.any():
        merged = cv2.bitwise_or(mask_u8, keep)
        merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, ell)
        return merged, keep, ring
    return mask_u8, keep, ring


def detect_hp_shields(clean: np.ndarray, ctx: CanvasCtx, side: str) -> List[dict]:
    """红血盾连通域（HP 盾）检测，返回按 rx 升序的锚点列表。
    两路合并：旧严格深红掩膜（保证 17 帧实机零退化）+ 放宽色相并做受限数字填实的
    第二路（召回亮绿 Buff 8/8/守护光晕掏空的红盾；外围红环纯度校验排除橙色火焰护符）。"""
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    y0n, y1n = GEO["shield_band_y"][side]
    px0 = max(0, int(round(ctx.ox + GEO["shield_band_x"][0] * sw)))
    px1 = min(W, int(round(ctx.ox + GEO["shield_band_x"][1] * sw)))
    py0 = max(0, int(round(ctx.oy + y0n * sh)))
    py1 = min(H, int(round(ctx.oy + y1n * sh)))
    if px1 - px0 < 16 or py1 - py0 < 16:
        return []
    band = np.ascontiguousarray(clean[py0:py1, px0:px1])
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    ko = max(3, round(sh / 200)) | 1
    kc = max(3, round(sh / 110)) | 1
    ell_ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
    ell_kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))

    # 路径 A：旧严格深红掩膜（原样保留，确保既有 17 帧基准零退化）
    m_strict = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 130, 115), (8, 255, 255)),
        cv2.inRange(hsv, (170, 130, 115), (179, 255, 255)),
    )
    m_strict = cv2.morphologyEx(m_strict, cv2.MORPH_OPEN, ell_ko)
    m_strict = cv2.morphologyEx(m_strict, cv2.MORPH_CLOSE, ell_kc)

    # 路径 B：放宽红掩膜 H<=12|H>=166, S>=105, V>=95 + 亮白/亮绿数字受限填实 + 闭运算
    hh_full = hsv[:, :, 0].astype(int); ss_full = hsv[:, :, 1].astype(int); vv_full = hsv[:, :, 2].astype(int)
    m_rel = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 105, 95), (12, 255, 255)),
        cv2.inRange(hsv, (166, 105, 95), (179, 255, 255)),
    )
    m_rel = cv2.morphologyEx(m_rel, cv2.MORPH_OPEN, ell_ko)
    m_rel, _dig_keep, m_rel_base = _absorb_digit_pixels(m_rel, hsv, sw, sh, close_k=kc)
    m_rel = cv2.morphologyEx(m_rel, cv2.MORPH_CLOSE, ell_kc)
    # 外围明确深红/正红核（用于排除橙色火焰护符仅边缘落入放宽色相区）
    core_red = (((hh_full <= 8) | (hh_full >= 170)) & (ss_full >= 130) & (vv_full >= 115))

    rowc = ctx.oy + GEO["row_ry"][side] * sh

    def _scan(mask: np.ndarray, require_core: bool, core_base: Optional[np.ndarray] = None) -> List[dict]:
        n, _lab, st, _ct = cv2.connectedComponentsWithStats(mask, 8)
        got: List[dict] = []
        for i in range(1, n):
            bx, by, bw, bh, area = [int(t) for t in st[i]]
            aw, ah = bw / sw, bh / sh
            af = area / float(sw * sh)
            fill = area / float(max(1, bw * bh))
            if not (0.024 <= aw <= 0.060 and 0.048 <= ah <= 0.085 and 0.00035 <= af <= 0.0024 and fill >= 0.45):
                continue
            cy = float(py0 + by + bh * 0.5)
            if abs(cy - rowc) > GEO["row_tol"] * sh:
                continue
            sub = hsv[by:by + bh, bx:bx + bw]
            inn = sub[int(bh * 0.15):int(bh * 0.88), int(bw * 0.18):int(bw * 0.82)]
            if inn.size == 0:
                continue
            hh = inn[:, :, 0].astype(int); ss = inn[:, :, 1].astype(int); vv = inn[:, :, 2].astype(int)
            nonred = ~(((hh <= 10) | (hh >= 165)) & (ss >= 120))
            v150 = float(((vv >= 150) & nonred).mean())
            if v150 < 0.08:
                continue
            if require_core:
                base_src = core_base if core_base is not None else mask
                comp = base_src[by:by + bh, bx:bx + bw] > 0
                core_f = float((core_red[by:by + bh, bx:bx + bw] & comp).sum()) / float(max(1, comp.sum()))
                if core_f < 0.40:
                    continue
            cx = px0 + bx + bw * 0.5
            got.append({
                "rx": (cx - ctx.ox) / sw, "ry": (cy - ctx.oy) / sh,
                "cx": float(cx), "cy": float(cy),
                "box": [float(px0 + bx), float(py0 + by), float(px0 + bx + bw), float(py0 + by + bh)],
                "area_frac": round(af, 5), "fill": round(fill, 2), "v150": round(v150, 2), "src": "hp_shield",
            })
        return got

    strict = _scan(m_strict, require_core=False)
    relaxed = _scan(m_rel, require_core=True, core_base=m_rel_base)
    out = list(strict)
    for a in relaxed:
        if any(abs(a["rx"] - b["rx"]) < 0.035 for b in out):
            continue
        out.append(a)
    out.sort(key=lambda d: d["rx"])
    return out


# ---------------------------------------------------------------------------
# 2) 蓝剑攻徽章兜底锚点
# ---------------------------------------------------------------------------
def _blue_atk_blobs(clean: np.ndarray, ctx: CanvasCtx, side: str) -> List[dict]:
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    y0n, y1n = GEO["shield_band_y"][side]
    px0 = max(0, int(round(ctx.ox + GEO["shield_band_x"][0] * sw)))
    px1 = min(W, int(round(ctx.ox + GEO["shield_band_x"][1] * sw)))
    py0 = max(0, int(round(ctx.oy + y0n * sh)))
    py1 = min(H, int(round(ctx.oy + y1n * sh)))
    if px1 - px0 < 16 or py1 - py0 < 16:
        return []
    band = np.ascontiguousarray(clean[py0:py1, px0:px1])
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    ko = max(3, round(sh / 300)) | 1
    ell_ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
    ell_kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko + 2, ko + 2))

    # 路径 A：旧严格蓝掩膜（原样保留）
    m_strict = cv2.inRange(hsv, (95, 120, 110), (130, 255, 255))
    m_strict = cv2.morphologyEx(m_strict, cv2.MORPH_OPEN, ell_ko)
    m_strict = cv2.morphologyEx(m_strict, cv2.MORPH_CLOSE, ell_kc)

    # 路径 B：放宽蓝 H∈[88,135], S>=95, V>=95 + 亮白/亮绿数字受限填实
    m_rel = cv2.inRange(hsv, (88, 95, 95), (135, 255, 255))
    m_rel = cv2.morphologyEx(m_rel, cv2.MORPH_OPEN, ell_ko)
    m_rel, _dig_keep, _base = _absorb_digit_pixels(m_rel, hsv, sw, sh, close_k=ko + 2)
    m_rel = cv2.morphologyEx(m_rel, cv2.MORPH_CLOSE, ell_kc)

    rowc = ctx.oy + GEO["row_ry"][side] * sh

    def _scan(mask: np.ndarray) -> List[dict]:
        n, _lab, st, _ct = cv2.connectedComponentsWithStats(mask, 8)
        got: List[dict] = []
        for i in range(1, n):
            bx, by, bw, bh, area = [int(t) for t in st[i]]
            aw, ah = bw / sw, bh / sh
            af = area / float(sw * sh)
            fill = area / float(max(1, bw * bh))
            if not (0.020 <= aw <= 0.052 and 0.038 <= ah <= 0.082 and 0.00030 <= af <= 0.0025 and fill >= 0.30):
                continue
            cy = float(py0 + by + bh * 0.5)
            if abs(cy - rowc) > 0.032 * sh:
                continue
            sub_hsv = hsv[by:by + bh, bx:bx + bw]
            inn = sub_hsv[int(bh * 0.18):int(bh * 0.84), int(bw * 0.18):int(bw * 0.82)]
            if inn.size == 0:
                continue
            vv = inn[:, :, 2].astype(int); ss = inn[:, :, 1].astype(int); hh = inn[:, :, 0].astype(int)
            num_px = ((vv >= 185) & ((ss <= 110) | ((hh >= 30) & (hh <= 95)))) | ((vv >= 150) & (hh >= 30) & (hh <= 95) & (ss >= 90))
            num_frac = float(num_px.mean())
            if num_frac < 0.06:
                continue
            cx = px0 + bx + bw * 0.5
            got.append({"ax": (cx - ctx.ox) / sw, "ay": (cy - ctx.oy) / sh,
                        "box": [float(px0 + bx), float(py0 + by), float(px0 + bx + bw), float(py0 + by + bh)],
                        "num_frac": round(num_frac, 2), "fill": round(fill, 2)})
        return got

    out = _scan(m_strict)
    for b in _scan(m_rel):
        if any(abs(b["ax"] - o["ax"]) < 0.030 for o in out):
            continue
        out.append(b)
    out.sort(key=lambda d: d["ax"])
    return out


def fallback_atk_anchors(clean: np.ndarray, ctx: CanvasCtx, side: str,
                         hp_anchors: Sequence[dict]) -> List[dict]:
    """红血盾缺失时，用蓝剑攻徽章反推随从锚点（rx = ax + 0.076sw, ry = ay），卡框存在性门控。"""
    blobs = _blue_atk_blobs(clean, ctx, side)
    if not blobs:
        return []
    row_y1 = GEO["row_ry"][side] + GEO["unit_bottom_dy"]
    have_rx = [a["rx"] for a in hp_anchors]
    out: List[dict] = []
    for b in blobs:
        rx = b["ax"] + GEO["unit_off"]["normal"]["atk_dx"]
        ry = b["ay"]
        if not (0.16 < rx < 0.84):
            continue
        if any(abs(rx - h) < 0.055 for h in have_rx):
            continue
        if any(abs(rx - o["rx"]) < 0.055 for o in out):
            continue
        cx = rx - GEO["unit_off"]["normal"]["cx"]
        boxn = _box_from_cx(cx, row_y1, GEO["unit_off"]["normal"]["w"], GEO["unit_off"]["normal"]["h"])
        met = slot_presence(clean, ctx, boxn)
        if met["bright"] >= 0.34 and met["edge"] >= 0.55 and met["sat"] >= 0.15:
            out.append({
                "rx": rx, "ry": ry, "cx": float(ctx.ox + cx * ctx.sw),
                "cy": float(ctx.oy + ry * ctx.sh), "box": None,
                "area_frac": 0.0, "fill": 0.0, "v150": 0.0, "src": "atk_badge",
                "presence": met, "atk_blob": b,
            })
    out.sort(key=lambda d: d["rx"])
    return out


# ---------------------------------------------------------------------------
# 3) 超进化判别 / 可攻击光环 / 守护盾 / 圆球辉光
# ---------------------------------------------------------------------------
def detect_super_evolved(clean: np.ndarray, ctx: CanvasCtx, rx: float, ry: float) -> dict:
    """水晶翼亮像素占比判别（超进化中心 rx-0.046sw；双肩同时亮且均亮才成立）。"""
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    cx = rx - GEO["wing_shift"]
    cy = ry
    wy0, wy1 = GEO["wing_y"]
    y0 = int(round(ctx.oy + (cy + wy0) * sh)); y1 = int(round(ctx.oy + (cy + wy1) * sh))
    y0 = max(0, min(H - 1, y0)); y1 = max(y0 + 1, min(H, y1))
    vals: Dict[str, float] = {}
    for tag, key in (("L", "wing_l"), ("R", "wing_r")):
        wx0, wx1 = GEO[key]
        x0 = int(round(ctx.ox + (cx + wx0) * sw)); x1 = int(round(ctx.ox + (cx + wx1) * sw))
        x0 = max(0, min(W - 1, x0)); x1 = max(x0 + 1, min(W, x1))
        patch = np.ascontiguousarray(clean[y0:y1, x0:x1])
        if patch.size == 0:
            vals[tag + "_b"] = 0.0; vals[tag + "_v"] = 0.0
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        s = hsv[:, :, 1].astype(np.int16); v = hsv[:, :, 2].astype(np.int16)
        bright = (v > 180) & (s < 130)
        vals[tag + "_b"] = float(bright.mean()); vals[tag + "_v"] = float(v.mean())
    avg_v = 0.5 * (vals["L_v"] + vals["R_v"])
    min_b = min(vals["L_b"], vals["R_b"])
    is_super = (min_b >= GEO["wing_min_bright"]) and (avg_v >= GEO["wing_min_v"])
    return {"is_super": bool(is_super), "L": round(vals["L_b"], 3), "R": round(vals["R_b"], 3), "V": round(avg_v, 1)}


def _teal_outer_frac(clean: np.ndarray, ctx: CanvasCtx, boxn: Sequence[float]) -> float:
    """框外 0.18 倍宽/高环带内的青光占比（ZJ1 超进化可攻光环外沿）。"""
    H, W = clean.shape[:2]
    b = _norm_box_to_px(boxn, ctx, clean)
    x0, y0, x1, y1 = b
    w, h = x1 - x0, y1 - y0
    ex = 0.18
    crop = _box_crop(clean, [x0 - ex * w, y0 - ex * h, x1 + ex * w, y1 + ex * h])
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (_TEAL["h0"], _TEAL["s"], _TEAL["v"]), (_TEAL["h1"], 255, 255)) > 0
    ix0 = int(round(x0 - (x0 - ex * w))); iy0 = int(round(y0 - (y0 - ex * h)))
    iw, ih = int(round(w)), int(round(h))
    outer = m.copy()
    outer[max(0, iy0):iy0 + ih, max(0, ix0):ix0 + iw] = False
    return float(outer.mean()) if outer.size else 0.0


def unit_attack_aura(clean: np.ndarray, ctx: CanvasCtx, boxn: Sequence[float],
                     my_turn: Optional[bool]) -> dict:
    """可攻击 / 可打脸光环：窄边环带双色对比（亮黄突进环 vs 青绿主战者环）+ 黄绿 X 剑 Hough。
    只采样紧贴卡框自身边界的顶拱与左右极窄外缘（外扩 0.05w，避开底部徽章），不再向外扩
    0.18w 吃进邻卡青绿光晕；非我方回合强制 False。"""
    empty = {"can_attack": False, "leader_attack": False, "rush_only_aura": False,
             "sword_lines": 0, "sword_len": 0.0, "teal_outer": 0.0,
             "yellow_ring": 0.0, "teal_ring": 0.0}
    if my_turn is False:
        return empty
    c = _crop_norm(clean, ctx, *boxn)
    if c.size == 0:
        return empty
    x0, y0, x1, y1 = [float(v) for v in boxn[:4]]
    w, h = x1 - x0, y1 - y0
    # 顶拱外缘（远离左右邻卡与中间守护盾）+ 左右极窄外缘（仅外扩 0.05w，避开底部攻/血徽章）
    top_c = _crop_norm(clean, ctx, x0 + 0.12 * w, y0 - 0.08 * h, x1 - 0.12 * w, y0 + 0.06 * h)
    left_c = _crop_norm(clean, ctx, x0 - 0.05 * w, y0 + 0.06 * h, x0, y0 + 0.72 * h)
    right_c = _crop_norm(clean, ctx, x1, y0 + 0.06 * h, x1 + 0.05 * w, y0 + 0.72 * h)

    def _counts(region: np.ndarray, strict_side: bool = False) -> Tuple[int, int, int]:
        if region.size == 0:
            return 0, 0, 0
        hsv_r = cv2.cvtColor(np.ascontiguousarray(region), cv2.COLOR_RGB2HSV)
        hr = hsv_r[:, :, 0].astype(int); sr = hsv_r[:, :, 1].astype(int); vr = hsv_r[:, :, 2].astype(int)
        ny = int(((hr >= 18) & (hr <= 42) & (sr >= 135) & (vr >= 185)).sum())
        # 顶拱用规格青绿掩膜；左右窄边额外收紧低饱和蓝灰背景/邻卡反光（防 104~106 色相背景污染）
        if strict_side:
            nt = int(((hr >= 68) & (hr <= 104) & (sr >= 150) & (vr >= 150)).sum())
        else:
            nt = int(((hr >= 68) & (hr <= 106) & (sr >= 110) & (vr >= 150)).sum())
        return ny, nt, int(hr.size)

    y_px = t_px = tot_px = 0
    for reg, strict in ((top_c, False), (left_c, True), (right_c, True)):
        ny, nt, nn = _counts(reg, strict_side=strict)
        y_px += ny; t_px += nt; tot_px += nn
    yellow_ring = float(y_px) / float(tot_px) if tot_px > 0 else 0.0
    teal_ring = float(t_px) / float(tot_px) if tot_px > 0 else 0.0

    # 黄绿 X 剑 Hough 斜线（仅作无明确双色环时的兜底）
    W, H = 144, 288
    c2 = cv2.resize(c, (W, H), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(c2, cv2.COLOR_RGB2HSV)
    Hh = hsv[:, :, 0].astype(int); S = hsv[:, :, 1].astype(int); V = hsv[:, :, 2].astype(int)
    mh0, mh1 = GEO["aura_mask_h"]
    ym = ((((Hh >= mh0) & (Hh <= mh1) & (S >= GEO["aura_mask_s"]) & (V >= GEO["aura_mask_v"]))
           | ((V >= 225) & (S <= 90))).astype(np.uint8)) * 255
    roi = ym[28:230, 8:136]
    ed = cv2.Canny(roi, 40, 120)
    lines = cv2.HoughLinesP(ed, 1, np.pi / 180, threshold=30, minLineLength=55, maxLineGap=8)
    n45 = 0
    bestlen = 0.0
    if lines is not None:
        for l in lines.reshape(-1, 4):
            x1_, y1_, x2_, y2_ = [int(v) for v in l]
            ang = abs(float(np.degrees(np.arctan2(y2_ - y1_, x2_ - x1_))))
            if (55 <= ang <= 78) or (102 <= ang <= 125):
                n45 += 1
                bestlen = max(bestlen, float(np.hypot(x2_ - x1_, y2_ - y1_)))
    sword = ((n45 >= GEO["aura_hough_min_lines"]) and (bestlen >= GEO["aura_hough_min_len"])) \
        or ((n45 >= GEO["aura_hough_alt_lines"]) and (bestlen >= GEO["aura_hough_alt_len"]))

    # 仲裁：顶拱/窄边亮黄突进环优先（防两侧邻卡青绿串光）；青绿自身占优才可打脸
    yellow_dom = (yellow_ring >= 0.06) and (yellow_ring > teal_ring * 1.35)
    teal_dom = (teal_ring >= 0.06) and (teal_ring >= yellow_ring)
    if yellow_dom:
        can_attack, leader_attack, rush_only = True, False, True
    elif teal_dom:
        can_attack, leader_attack, rush_only = True, True, False
    elif sword:
        can_attack, leader_attack, rush_only = True, False, True
    else:
        can_attack, leader_attack, rush_only = False, False, False
    return {"can_attack": bool(can_attack), "leader_attack": bool(leader_attack),
            "rush_only_aura": bool(rush_only),
            "sword_lines": int(n45), "sword_len": round(bestlen, 1),
            "teal_outer": round(teal_ring, 3),
            "yellow_ring": round(yellow_ring, 3), "teal_ring": round(teal_ring, 3)}


def _lime_fracs(clean: np.ndarray, ctx: CanvasCtx, boxn: Sequence[float]) -> Dict[str, float]:
    c = _crop_norm(clean, ctx, *boxn)
    if c.size == 0:
        return {"core": 0.0, "ring": 0.0}
    h, w = c.shape[:2]
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    Hh = hsv[:, :, 0].astype(int); S = hsv[:, :, 1].astype(int); V = hsv[:, :, 2].astype(int)
    m = (Hh >= _LIME["h0"]) & (Hh <= _LIME["h1"]) & (S >= _LIME["s"]) & (V >= _LIME["v"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1); v = yy / max(1, h - 1)
    d = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    ring = d <= 0.14
    core = (u > 0.15) & (u < 0.85) & (v > 0.12) & (v < 0.75)
    return {"core": round(float(m[core].mean()), 3), "ring": round(float(m[ring].mean()), 3)}


def _glow_metrics(clean: np.ndarray, box_px: Sequence[float]) -> dict:
    c = _box_crop(clean, box_px)
    if c.size == 0:
        return {"bright": 0.0}
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    bright = (hsv[:, :, 2] >= 175).mean()
    return {"bright": round(float(bright), 3)}


# ---------------------------------------------------------------------------
# 4) 存在性门控 / 辉光球 / 1D 能量
# ---------------------------------------------------------------------------
def slot_presence(clean: np.ndarray, ctx: CanvasCtx, boxn: Sequence[float]) -> dict:
    """卡框存在性指标（金框占比 / 高亮占比 / 边缘密度 / 高饱和占比）。"""
    c = _crop_norm(clean, ctx, *boxn)
    if c.size == 0:
        return {"gold": 0.0, "bright": 0.0, "sat": 0.0, "edge": 0.0}
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    hh = hsv[:, :, 0]; ss = hsv[:, :, 1]; vv = hsv[:, :, 2]
    gold = float(((hh >= 12) & (hh <= 38) & (ss >= 85) & (vv >= 140)).mean())
    bright = float((vv >= 180).mean())
    sat = float(((ss >= 110) & (vv >= 90)).mean())
    gray = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edge = float(cv2.mean(cv2.magnitude(gx, gy))[0] / 100.0)
    return {"gold": round(gold, 3), "bright": round(bright, 3), "sat": round(sat, 3), "edge": round(edge, 2)}


def _slot_badge_fracs(clean: np.ndarray, ctx: CanvasCtx, boxn: Sequence[float]) -> Tuple[float, float]:
    """左下攻徽章区蓝剑占比 + 右下血盾区正红占比（无锚点槽位二次核验用轻门槛）。"""
    c = _crop_norm(clean, ctx, *boxn)
    if c.size == 0 or c.shape[0] < 8 or c.shape[1] < 8:
        return 0.0, 0.0
    h, w = c.shape[:2]
    y0, y1 = int(h * 0.60), int(h * 0.99)
    left = c[y0:y1, 0:max(2, int(w * 0.36))]
    right = c[y0:y1, min(w - 2, int(w * 0.68)):w]
    if left.size == 0 or right.size == 0:
        return 0.0, 0.0
    hl = cv2.cvtColor(np.ascontiguousarray(left), cv2.COLOR_RGB2HSV)
    hr = cv2.cvtColor(np.ascontiguousarray(right), cv2.COLOR_RGB2HSV)
    hh_l = hl[:, :, 0].astype(int); ss_l = hl[:, :, 1].astype(int); vv_l = hl[:, :, 2].astype(int)
    blue = float(((hh_l >= 88) & (hh_l <= 135) & (ss_l >= 95) & (vv_l >= 95)).mean())
    hh_r = hr[:, :, 0].astype(int); ss_r = hr[:, :, 1].astype(int); vv_r = hr[:, :, 2].astype(int)
    red = float((((hh_r <= 9) | (hh_r >= 168)) & (ss_r >= 120) & (vv_r >= 100)).mean())
    return blue, red


def _estimate_board_bg(clean: np.ndarray, ctx: CanvasCtx, side: str,
                       units: Optional[Sequence[dict]] = None) -> dict:
    """采样同排外侧纯棋盘区，估算背景中位 Lab、亮占比与基础边缘密度 bg_edge。
    避开满场 5 卡区域（sx∈[0.16,0.84]），仅采两侧外缘纯棋盘；某侧被边界/UI 遮挡或与
    已检出硬锚点重叠则跳过，bg_edge 取两侧有效采样块中的较小值。"""
    y1n = GEO["row_ry"][side] + GEO["unit_bottom_dy"]
    y0n = y1n - GEO["slot_h"]

    def _overlaps_units(xa: float, xb: float) -> bool:
        for u in (units or []):
            bn = u.get("box_n")
            if bn and len(bn) >= 4:
                # box_n 为归一化 xyxy 坐标 [x0, y0, x1, y1]
                ux0, ux1 = float(bn[0]), float(bn[2])
            else:
                ucx = float(u.get("cx_n", 0.0)); uw = float(u.get("w_n", 0.0))
                ux0, ux1 = ucx - uw * 0.5, ucx + uw * 0.5
            if xb > ux0 and xa < ux1:
                return True
        return False

    def _collect(regions, reject_busy: bool = False) -> List[dict]:
        got: List[dict] = []
        for xa, xb in regions:
            if _overlaps_units(xa, xb):
                continue
            p = _crop_norm(clean, ctx, xa, y0n, xb, y1n)
            exp_w = max(4, int(round((xb - xa) * ctx.sw)))
            exp_h = max(4, int(round((y1n - y0n) * ctx.sh)))
            if p.size == 0 or p.shape[0] < max(4, int(0.6 * exp_h)) or p.shape[1] < max(4, int(0.6 * exp_w)):
                continue
            # 边界/黑边/纯色 UI 遮挡判定
            if float(p.mean()) < 6.0:
                continue
            gray = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
            gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            edge_i = float(cv2.mean(cv2.magnitude(gx, gy))[0])
            # 外侧采样块若被右侧 PP/按钮等 UI 或立体装饰占据，其平均梯度会显著偏高，跳过
            if reject_busy and edge_i > 42.0:
                continue
            got.append({"patch": p, "edge": edge_i})
        return got

    valid: List[dict] = _collect(((0.05, 0.135), (0.865, 0.95)), reject_busy=True)
    if not valid:
        # 外侧均被 UI/装饰遮挡时退回靠近棋盘的内侧空边（满场时外侧纯棋盘正常可用，不会走到这里）
        valid = _collect(((0.155, 0.205), (0.795, 0.845)), reject_busy=False)
    if not valid:
        return {"lab": [0.0, 0.0, 0.0], "bright": 0.0, "edge": 1.0, "v_med": 0.0}
    c = np.concatenate([v["patch"] for v in valid], axis=1) if len(valid) > 1 else valid[0]["patch"]
    lab = cv2.cvtColor(c[::2, ::2], cv2.COLOR_RGB2LAB)
    med = np.median(lab.reshape(-1, 3), axis=0).astype(float)
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    vv = hsv[:, :, 2]
    bright = float((vv >= 180).mean())
    edge = float(min(v["edge"] for v in valid))
    return {"lab": [round(float(x), 2) for x in med], "bright": round(bright, 3),
            "edge": round(edge, 2), "v_med": round(float(np.median(vv)), 1)}


def _presence_gate_metrics(clean: np.ndarray, ctx: CanvasCtx, boxn: Sequence[float], bg: dict) -> dict:
    """框内相对同排背景的中位 Lab 色差 + 四周闭合边框梯度（竖直左右 / 水平上下）。"""
    c = _crop_norm(clean, ctx, *boxn)
    if c.size == 0 or c.shape[0] < 6 or c.shape[1] < 6:
        return {"lab_diff": 0.0, "v": 0.0, "h": 0.0}
    cs = c[::2, ::2]
    lab = cv2.cvtColor(cs, cv2.COLOR_RGB2LAB)
    med = np.median(lab.reshape(-1, 3), axis=0).astype(float)
    lab_diff = float(np.linalg.norm(med - np.array(bg.get("lab") or [0, 0, 0], dtype=float)))
    gray = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    hh, ww = gray.shape[:2]
    bw = max(2, int(round(0.10 * ww))); bh = max(2, int(round(0.10 * hh)))
    colx = gx.mean(axis=0); rowy = gy.mean(axis=1)
    v_grad = float(min(colx[:bw].max(), colx[-bw:].max()))
    h_grad = float(min(rowy[:bh].max(), rowy[-bh:].max()))
    return {"lab_diff": round(lab_diff, 1), "v": round(v_grad, 1), "h": round(h_grad, 1)}


def _presence_pass(met: dict, clean: Optional[np.ndarray] = None, ctx: Optional[CanvasCtx] = None,
                   boxn: Optional[Sequence[float]] = None, bg: Optional[dict] = None) -> bool:
    base = False
    if met["gold"] >= GEO["presence_min_gold"] and met["edge"] >= GEO["presence_min_edge"] \
            and met["bright"] >= GEO["presence_min_bright"] and met["sat"] >= GEO["presence_min_sat"]:
        base = True
    elif met["bright"] >= 0.42 and met["edge"] >= 1.00 and met["sat"] >= 0.40:
        base = True
    if not base:
        return False
    if clean is None or ctx is None or boxn is None or not bg:
        return True
    # 浅色/亮色棋盘同排背景 Lab 色差 + 闭合边框梯度门控（地砖/沙地纹理不具备闭合卡框）
    if "gate_lab_diff" in met:
        lab_diff, v_grad, h_grad = met["gate_lab_diff"], met["gate_v"], met["gate_h"]
    else:
        gm = _presence_gate_metrics(clean, ctx, boxn, bg)
        lab_diff, v_grad, h_grad = gm["lab_diff"], gm["v"], gm["h"]
    bg_edge = max(1.0, float(bg.get("edge") or 1.0))
    glow_core = (float(met.get("sat") or 0.0) >= 0.35) and (float(met.get("edge") or 0.0) >= 0.90)
    # 护符发光/倒数强证据分支：高饱和橙/紫/金卡画核心 + 明显竖直边框梯度时，
    # 允许 lab_diff 门限从 28 放宽至 20，召回绿草黄沙棋盘上外圈火焰虚化的护符；
    # 空沙地/白大理石地板 sat/edge 均不达标，不会引入空场误报。
    if glow_core and v_grad >= 48.0:
        if lab_diff < 20.0:
            return False
        if h_grad < max(40.0, 1.40 * bg_edge):
            return False
        return True
    if lab_diff < 28.0:
        return False
    if v_grad < max(52.0, 1.85 * bg_edge):
        return False
    if h_grad < max(40.0, 1.40 * bg_edge):
        return False
    return True


def _orb_pass(clean: np.ndarray, ctx: CanvasCtx, boxn: Sequence[float], met: dict,
              bg: Optional[dict] = None, allow_orb: bool = False) -> bool:
    """圆球进化辉光球（146 金圈 / 078 绿白球）：仅在真实红盾/蓝剑锚点紧邻格点生长且显著高于同排背景时触发。"""
    if not allow_orb:
        return False
    if not (GEO["orb_min_bright"] <= met["bright"] and GEO["orb_min_edge"] <= met["edge"] <= GEO["orb_max_edge"]):
        return False
    c = _crop_norm(clean, ctx, *boxn)
    if c.size == 0:
        return False
    if bg is not None:
        lift = float(met["bright"]) - float(bg.get("bright") or 0.0)
        lab = cv2.cvtColor(c, cv2.COLOR_RGB2LAB)
        med = np.median(lab.reshape(-1, 3), axis=0).astype(float)
        lab_diff = float(np.linalg.norm(med - np.array(bg.get("lab") or [0, 0, 0], dtype=float)))
        if lift < 0.12 or lab_diff < 30.0:
            return False
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    hh = hsv[:, :, 0].astype(int); ss = hsv[:, :, 1].astype(int); vv = hsv[:, :, 2].astype(int)
    warm = ((hh >= 12) & (hh <= 100) & (vv >= 150)) | ((ss <= 60) & (vv >= 180))
    return float(warm.mean()) >= 0.72


def _col_energy(clean: np.ndarray, ctx: CanvasCtx, side: str) -> Tuple[np.ndarray, np.ndarray]:
    sw, sh = ctx.sw, ctx.sh
    y0n, y1n = GEO["track_y"][side]
    x0n, x1n = GEO["track_x"]
    band = _crop_norm(clean, ctx, x0n, y0n, x1n, y1n)
    if band.size == 0 or band.shape[0] < 8:
        return np.zeros(2, np.float32), np.zeros(2, np.float32)
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    hh = hsv[:, :, 0].astype(int); ss = hsv[:, :, 1].astype(int); vv = hsv[:, :, 2].astype(int)
    gold = ((hh >= 12) & (hh <= 38) & (ss >= 85) & (vv >= 140)).astype(np.float32)
    bright = (vv >= 175).astype(np.float32)
    gray = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), max(2.0, 0.010 * sw)))
    tex = np.clip(hp / 40.0, 0.0, 1.0).astype(np.float32)
    col = 0.50 * gold.mean(axis=0) + 0.30 * bright.mean(axis=0) + 0.35 * tex.mean(axis=0)
    k = max(5, int(round(0.010 * sw)) | 1)
    sm = cv2.GaussianBlur(col.reshape(1, -1).astype(np.float32), (k, 1), 0).ravel()
    xs = (np.arange(len(sm), dtype=np.float32) + 0.5) / max(1, len(sm))
    xs = xs * (x1n - x0n) + x0n
    return xs, sm


# ---------------------------------------------------------------------------
# 5) 徽章数值 OCR
# ---------------------------------------------------------------------------
def _crop_center(clean: np.ndarray, ctx: CanvasCtx, cxn: float, cyn: float, hwn: float, hhn: float) -> np.ndarray:
    return _crop_norm(clean, ctx, cxn - hwn, cyn - hhn, cxn + hwn, cyn + hhn)


def _tight_digit(c: np.ndarray, pad: int = 8) -> np.ndarray:
    """徽章 crop 内提取亮数字掩膜 CC 的紧外接框（白/亮绿数字 + 浅黄 buff 大字）。"""
    if c.size == 0 or c.shape[0] < 8 or c.shape[1] < 8:
        return c
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0].astype(int); s = hsv[:, :, 1].astype(int); v = hsv[:, :, 2].astype(int)
    m = (((v >= 165) & (s <= 110)) | ((h >= 30) & (h <= 95) & (v >= 140) & (s >= 70))).astype(np.uint8)
    n, _l, st, _ct = cv2.connectedComponentsWithStats(m, 8)
    boxes = []
    h0 = float(c.shape[0])
    for i in range(1, n):
        x, y, w, hh, a = [int(t) for t in st[i]]
        if a >= 20 and hh >= 0.20 * h0:
            boxes.append((x, y, x + w, y + hh))
    if not boxes:
        return c
    bx0 = max(0, min(b[0] for b in boxes) - pad)
    by0 = max(0, min(b[1] for b in boxes) - pad)
    bx1 = min(c.shape[1], max(b[2] for b in boxes) + pad)
    by1 = min(c.shape[0], max(b[3] for b in boxes) + pad)
    if bx1 - bx0 < 6 or by1 - by0 < 6:
        return c
    return np.ascontiguousarray(c[by0:by1, bx0:bx1])


def _alt_tight(c: np.ndarray, pad: int = 8) -> np.ndarray:
    """高亮白字掩膜紧框（V>=190），专供辉光球随从的备选 OCR 通道。"""
    if c.size == 0 or c.shape[0] < 8 or c.shape[1] < 8:
        return c
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
    m = (hsv[:, :, 2] >= 190).astype(np.uint8)
    n, _l, st, _ct = cv2.connectedComponentsWithStats(m, 8)
    boxes = []
    h0 = float(c.shape[0])
    for i in range(1, n):
        x, y, ww, hh, a = [int(t) for t in st[i]]
        if a >= 20 and hh >= 0.25 * h0:
            boxes.append((x, y, x + ww, y + hh))
    if not boxes:
        return c
    bx0 = max(0, min(b[0] for b in boxes) - pad); by0 = max(0, min(b[1] for b in boxes) - pad)
    bx1 = min(c.shape[1], max(b[2] for b in boxes) + pad); by1 = min(c.shape[0], max(b[3] for b in boxes) + pad)
    if bx1 - bx0 < 6 or by1 - by0 < 6:
        return c
    return np.ascontiguousarray(c[by0:by1, bx0:bx1])


def _crop_amulet_cd(clean: np.ndarray, box_px: Sequence[float]) -> Tuple[np.ndarray, Optional[List[float]]]:
    """护符右下角倒数徽章裁剪 + 浅色字紧框（扩框掩膜：V>=175,S<=125 且排除橙红底）。"""
    H, W = clean.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box_px]
    w, h = x1 - x0, y1 - y0
    fx0, fy0, fx1, fy1 = GEO["amulet_cd_rect"]
    rx0 = max(0, int(round(x0 + fx0 * w))); rx1 = min(W, int(round(x0 + fx1 * w)))
    ry0 = max(0, int(round(y0 + fy0 * h))); ry1 = min(H, int(round(y0 + fy1 * h)))
    if rx1 - rx0 < 4 or ry1 - ry0 < 4:
        return np.zeros((8, 8, 3), dtype=np.uint8), None
    c = np.ascontiguousarray(clean[ry0:ry1, rx0:rx1])
    try:
        hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
        hh = hsv[:, :, 0].astype(int); ss = hsv[:, :, 1].astype(int); vv = hsv[:, :, 2].astype(int)
        m = ((vv >= 175) & (ss <= 125) & ~((hh >= 10) & (hh <= 45) & (ss >= 70))).astype(np.uint8)
        n, _l, st, _c = cv2.connectedComponentsWithStats(m, 8)
        boxes = []
        h0 = float(c.shape[0])
        for i in range(1, n):
            x, y, ww, hh_, a = st[i]
            if a >= 20 and hh_ >= 0.28 * h0:
                boxes.append((int(x), int(y), int(x + ww), int(y + hh_)))
        if boxes:
            pad = 10
            bx0 = max(0, min(b[0] for b in boxes) - pad)
            by0 = max(0, min(b[1] for b in boxes) - pad)
            bx1 = min(c.shape[1], max(b[2] for b in boxes) + pad)
            by1 = min(c.shape[0], max(b[3] for b in boxes) + pad)
            if bx1 - bx0 >= 6 and by1 - by0 >= 6:
                return np.ascontiguousarray(c[by0:by1, bx0:bx1]), [rx0 + bx0, ry0 + by0, rx0 + bx1, ry0 + by1]
    except Exception:  # noqa: BLE001
        pass
    return c, [rx0, ry0, rx1, ry1]


def _ocr_digits_batch(crops: Sequence[np.ndarray], kinds: Sequence[str]) -> List[dict]:
    """批量数字 OCR：DigitCRNN + FastRecOCR(kind) + FastRecOCR(kind=atk 读数通道)。
    先跑 kind=atk 的快速整数读数；已得到高置信纯整数的格子无需再跑其余通道（倒数以该路优先）。"""
    n = len(crops)
    res: List[dict] = [{"crnn": None, "fast": None, "fast_atk": None} for _ in range(n)]
    if n == 0:
        return res
    pending = list(range(n))
    if list(kinds) != ["atk"] * n:
        try:
            fa = _fastrec().predict_batch(list(crops), kinds=["atk"] * n)
        except Exception:  # noqa: BLE001
            fa = None
        rest: List[int] = []
        for i in range(n):
            if fa and i < len(fa):
                t, c = fa[i]
                res[i]["fast_atk"] = (str(t), round(float(c), 3))
                s = str(t).strip().replace("。", ".").replace(",", ".")
                if s.endswith("."):
                    s = s[:-1]
                if s.isdigit() and 0 <= int(s) <= GEO["cd_max"] and float(c) >= 0.25:
                    continue
            rest.append(i)
        pending = rest
        kinds = list(kinds)
    if not pending:
        return res
    p_crops = [crops[i] for i in pending]
    p_kinds = [kinds[i] for i in pending]
    try:
        cr = _crnn().predict_batch(list(p_crops))
    except Exception:  # noqa: BLE001
        cr = None
    if cr:
        for j, i in enumerate(pending[:len(cr)]):
            t, c = cr[j]
            res[i]["crnn"] = (str(t), round(float(c), 3))
    try:
        fr = _fastrec().predict_batch(list(p_crops), kinds=p_kinds)
    except Exception:  # noqa: BLE001
        fr = None
    if fr:
        for j, i in enumerate(pending[:len(fr)]):
            t, c = fr[j]
            res[i]["fast"] = (str(t), round(float(c), 3))
    return res


def _valid_digit(txt: str, conf: float, lo: float = 0.0) -> Optional[int]:
    if conf < lo:
        return None
    t = str(txt or "").strip().replace("。", ".").replace(",", ".")
    if t.endswith("."):
        t = t[:-1]
    v = _parse_int(t)
    if v is None or not (0 <= v <= 99):
        return None
    return v


def _pick_stat(f1: Optional[Tuple[str, float]], f2: Optional[Tuple[str, float]],
               cr: Optional[Tuple[str, float]], f3: Optional[Tuple[str, float]] = None,
               c1_min: float = 0.04) -> Tuple[Optional[int], Optional[str], Optional[float]]:
    """三路融合：
       f1 = FastRec tight（kind=atk/hp_unit）；f2 = FastRec tight 3x（kind=pp，仅攻）；
       cr = CRNN tight；f3 = 血盾 bbox FastRec（或辉光球高亮备选通道）。
       规则：f1 有效且 f2 有效冲突 → conf 高者胜；
             f1 与 f3 冲突、且 CRNN == f3 → 取 f3（共识纠正）；
             f1 无效 → f3 → CRNN → f2 兜底。c1_min 默认 0.04（辉光球弱 conf 读数）。
    """
    a = f1 or ("", 0.0); b = f2 or ("", 0.0); c = cr or ("", 0.0); d = f3 or ("", 0.0)
    va = _valid_digit(a[0], a[1], c1_min); vb = _valid_digit(b[0], b[1], c1_min)
    vc = _valid_digit(c[0], c[1], 0.0); vd = _valid_digit(d[0], d[1], 0.10)
    if va is not None:
        if vd is not None and vc is not None and va != vd and vc == vd:
            return vd, "fast_box+crnn", d[1]
        if vb is not None and vb != va and b[1] > a[1]:
            return vb, "fast_pp", b[1]
        return va, "fast", a[1]
    if vd is not None:
        return vd, "fast_box", d[1]
    if vc is not None:
        return vc, "crnn_tight", c[1]
    if vb is not None:
        return vb, "fast_pp", b[1]
    return None, None, None


def _pick_cd(ocr: dict) -> Tuple[Optional[int], Optional[str], Optional[float]]:
    """护符倒数：FastRec(kind=atk 纯整数, conf≥0.25) → FastRec(amulet_cd, conf≥0.50)
    → CRNN(conf≥0.50) → 弱兜底。纯整数 = 仅数字字符。"""
    def _pure_int(t: str) -> Optional[int]:
        s = str(t or "").strip().replace("。", ".").replace(",", ".")
        if s.endswith("."):
            s = s[:-1]
        if not s.isdigit():
            return None
        v = int(s)
        return v if 0 <= v <= GEO["cd_max"] else None

    fa = ocr.get("fast_atk") or ("", 0.0)
    fr = ocr.get("fast") or ("", 0.0)
    cr = ocr.get("crnn") or ("", 0.0)
    va = _pure_int(fa[0])
    if va is not None and fa[1] >= 0.25:
        return va, "fast_atk", fa[1]
    vf = _pure_int(fr[0])
    if vf is not None and fr[1] >= GEO["cd_fast_min_conf"]:
        return vf, "fastrec", fr[1]
    vc = _pure_int(cr[0])
    if vc is not None and cr[1] >= GEO["cd_crnn_min_conf"]:
        return vc, "crnn", cr[1]
    if vf is not None and fr[1] >= 0.30:
        return vf, "fastrec_weak", fr[1]
    if va is not None and fa[1] >= 0.15:
        return va, "fast_atk_weak", fa[1]
    return None, None, None


# ---------------------------------------------------------------------------
# 6) 主入口：双侧场面切槽 + 判别 + 读数
# ---------------------------------------------------------------------------
def _unit_record(clean: np.ndarray, ctx: CanvasCtx, side: str, a: dict, wing: dict,
                 super_evo: bool, evolved_glow: bool, my_turn: Optional[bool]) -> dict:
    ry_row = GEO["row_ry"][side]
    y1_row = ry_row + GEO["unit_bottom_dy"]
    off = GEO["unit_off"]["super" if super_evo else "normal"]
    rx, ry = a["rx"], a["ry"]
    cx = rx - off["cx"]
    boxn = _box_from_cx(cx, y1_row, off["w"], off["h"])
    box_px = _norm_box_to_px(boxn, ctx, clean)
    aura = unit_attack_aura(clean, ctx, boxn, my_turn) if side == "me" else {
        "can_attack": False, "leader_attack": False, "rush_only_aura": False,
        "sword_lines": 0, "sword_len": 0.0, "teal_outer": 0.0,
        "yellow_ring": 0.0, "teal_ring": 0.0}
    lime = _lime_fracs(clean, ctx, boxn)
    guarded = bool(lime["core"] >= GEO["guard_core_min"]
                   and lime["ring"] >= GEO["guard_ring_min"])
    glow = _glow_metrics(clean, box_px)
    return {
        "side": side, "kind": "unit", "box": box_px, "box_n": [round(v, 5) for v in boxn],
        "cx": round((box_px[0] + box_px[2]) * 0.5, 1), "cy": round((box_px[1] + box_px[3]) * 0.5, 1),
        "cx_n": round(cx, 4), "rx": round(rx, 4), "ry": round(ry, 4), "w_n": off["w"], "h_n": off["h"],
        "src": a["src"], "shield_box": a.get("box"),
        "super_evolved": bool(super_evo), "evolved_glow": bool(evolved_glow), "wing": wing,
        "can_attack": bool(aura["can_attack"]), "leader_attack": bool(aura["leader_attack"]), "aura": aura,
        "rush_only_aura": bool(aura.get("rush_only_aura", False)),
        "guarded": guarded, "lime": lime, "glow_bright": glow["bright"],
        "atk": None, "hp": None, "atk_src": None, "hp_src": None, "atk_conf": None, "hp_conf": None,
        "ocr": {}, "_anchor": a,
    }


def segment_side(clean: np.ndarray, ctx: CanvasCtx, side: str, my_turn: Optional[bool] = None) -> List[dict]:
    sw, sh = ctx.sw, ctx.sh
    ry_row = GEO["row_ry"][side]
    y1_row = ry_row + GEO["unit_bottom_dy"]

    # --- 6.1 随从硬锚点（红血盾 + 蓝徽章兜底）---
    hp_anchors = detect_hp_shields(clean, ctx, side)
    fb_anchors = fallback_atk_anchors(clean, ctx, side, hp_anchors)
    anchors = sorted(hp_anchors + fb_anchors, key=lambda a: a["rx"])

    units: List[dict] = []
    for a in anchors:
        rx, ry = a["rx"], a["ry"]
        wing = detect_super_evolved(clean, ctx, rx, ry)
        super_evo = bool(wing["is_super"])
        units.append(_unit_record(clean, ctx, side, a, wing, super_evo, False, my_turn))

    # --- 6.2 格点生长：以锚点盒心为种子 + 无锚点种子，左右逐槽生长 ---
    bg = _estimate_board_bg(clean, ctx, side, units)
    slots_geom: List[dict] = [
        {"cx": u["cx_n"], "w": u["w_n"], "kind": "unit", "unit": u, "is_hard_anchor": True} for u in units
    ]
    eval_cache: Dict[Tuple[float, bool], Optional[dict]] = {}

    def _eval_at(cx: float, allow_orb: bool = False) -> Optional[dict]:
        if not (GEO["slot_x_range"][0] <= cx <= GEO["slot_x_range"][1]):
            return None
        ck = (round(float(cx), 4), bool(allow_orb))
        if ck in eval_cache:
            return eval_cache[ck]
        nom = _box_from_cx(cx, y1_row, GEO["slot_w"], GEO["slot_h"])
        met = slot_presence(clean, ctx, nom)
        ev = None
        if _presence_pass(met, clean, ctx, nom, bg):
            ev = {"cx": cx, "cls": "amulet", "met": met, "score": 1.2 * met["gold"] + 0.5 * met["bright"] + 0.3 * met["edge"]}
        elif _orb_pass(clean, ctx, nom, met, bg, allow_orb):
            ev = {"cx": cx, "cls": "orb", "met": met, "score": 1.0 * met["bright"] + 0.2 * met["edge"]}
        eval_cache[ck] = ev
        return ev

    def _conflict(cx: float, w: float) -> bool:
        for s in slots_geom:
            need = 0.5 * (s["w"] + w) + GEO["slot_min_extra"]
            if abs(cx - s["cx"]) < need:
                return True
        return False

    def _unit_from_cx(cx: float, src_tag: str = "unanchored_unit", wing_override: Optional[dict] = None) -> dict:
        orb_anchor = {"rx": cx + GEO["unit_off"]["normal"]["cx"], "ry": ry_row,
                      "cx": float(ctx.ox + cx * sw), "cy": float(ctx.oy + ry_row * sh),
                      "box": None, "src": src_tag}
        wing = wing_override if wing_override is not None else detect_super_evolved(clean, ctx, orb_anchor["rx"], orb_anchor["ry"])
        u = _unit_record(clean, ctx, side, orb_anchor, wing, bool(wing["is_super"]), src_tag != "glow_orb", my_turn)
        units.append(u)
        return u

    def _maybe_promote_unit(cx: float, met: dict, src_tag: str) -> Optional[dict]:
        """无锚点切出的卡框二次核验：左下蓝剑 + 右下红盾同时出现则纠正为 unit 而非护符。"""
        boxn_chk = _box_from_cx(cx, y1_row, GEO["slot_w"], GEO["slot_h"])
        blue, red = _slot_badge_fracs(clean, ctx, boxn_chk)
        if blue >= 0.06 and red >= 0.06:
            u = _unit_from_cx(cx, src_tag=src_tag)
            u["presence"] = met
            return u
        return None

    def _extend_once(seed_cx: float, seed_w: float, direction: int, allow_orb: bool = False) -> Optional[dict]:
        if len(slots_geom) >= GEO["max_slots"]:
            return None
        w_next = GEO["slot_w"]
        expect = seed_cx + direction * (0.5 * (seed_w + w_next) + GEO["slot_gap"])
        best = None
        best_key = None
        offs = np.arange(-GEO["slot_search_range"], GEO["slot_search_range"] + 1e-9, GEO["slot_search_step"])
        for off in offs:
            cx = float(expect + off)
            if _conflict(cx, w_next):
                continue
            ev = _eval_at(cx, allow_orb=allow_orb)
            if ev is None:
                continue
            # 优先得分高，其次离期望近
            key = (ev["score"], -abs(float(off)))
            if best_key is None or key > best_key:
                best_key = key
                best = ev
        if best is None:
            return None
        cx = float(expect) if best["cls"] == "orb" else best["cx"]
        rec = {"cx": cx, "w": w_next, "kind": best["cls"], "slot": None, "is_hard_anchor": False}
        if best["cls"] == "amulet":
            boxn = _box_from_cx(cx, y1_row, w_next, GEO["slot_h"])
            u_prom = _maybe_promote_unit(cx, best["met"], "unanchored_unit")
            if u_prom is not None:
                rec["kind"] = "unit"
                rec["slot"] = u_prom
            else:
                box_px = _norm_box_to_px(boxn, ctx, clean)
                am = {
                    "side": side, "kind": "amulet", "box": box_px, "box_n": [round(v, 5) for v in boxn],
                    "cx": round((box_px[0] + box_px[2]) * 0.5, 1), "cy": round((box_px[1] + box_px[3]) * 0.5, 1),
                    "cx_n": round(cx, 4), "w_n": w_next, "h_n": GEO["slot_h"],
                    "presence": best["met"], "countdown": None, "countdown_src": None, "countdown_conf": None,
                    "ocr": {},
                }
                rec["slot"] = am
        else:  # orb unit
            u = _unit_from_cx(cx, src_tag="glow_orb",
                              wing_override={"is_super": False, "L": 0.0, "R": 0.0, "V": 0.0})
            u["presence"] = best["met"]
            rec["slot"] = u
        slots_geom.append(rec)
        return rec

    def _grow_from(seed_slot: dict) -> None:
        for direction in (-1, 1):
            cur = seed_slot
            while len(slots_geom) < GEO["max_slots"]:
                # 仅允许真实红盾/蓝剑锚点的紧邻格点通过 _orb_pass 生长出辉光球随从
                nxt = _extend_once(cur["cx"], cur["w"], direction,
                                   allow_orb=bool(cur.get("is_hard_anchor", False)))
                if nxt is None:
                    break
                cur = nxt

    # 锚点优先（按 x 排序逐个生长）
    anchors_seed = sorted(list(slots_geom), key=lambda s: s["cx"])
    for s in anchors_seed:
        _grow_from(s)
    # 无锚点/仍有空隙：从预备种子尝试（禁止 _orb_pass，避免空场亮色地板生成假随从）
    if len(slots_geom) < GEO["max_slots"]:
        for seed in (0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74, 0.30, 0.70):
            if len(slots_geom) >= GEO["max_slots"]:
                break
            if any(abs(seed - s["cx"]) < 0.5 * (s["w"] + GEO["slot_w"]) + GEO["slot_min_extra"] for s in slots_geom):
                continue
            ev = _eval_at(seed, allow_orb=False)
            if ev is None or ev["cls"] != "amulet":
                continue
            cx = ev["cx"]
            rec = {"cx": cx, "w": GEO["slot_w"], "kind": ev["cls"], "slot": None, "is_hard_anchor": False}
            if ev["cls"] == "amulet":
                boxn = _box_from_cx(cx, y1_row, GEO["slot_w"], GEO["slot_h"])
                u_prom = _maybe_promote_unit(cx, ev["met"], "unanchored_unit")
                if u_prom is not None:
                    rec["kind"] = "unit"
                    rec["slot"] = u_prom
                else:
                    box_px = _norm_box_to_px(boxn, ctx, clean)
                    am = {
                        "side": side, "kind": "amulet", "box": box_px, "box_n": [round(v, 5) for v in boxn],
                        "cx": round((box_px[0] + box_px[2]) * 0.5, 1), "cy": round((box_px[1] + box_px[3]) * 0.5, 1),
                        "cx_n": round(cx, 4), "w_n": GEO["slot_w"], "h_n": GEO["slot_h"],
                        "presence": ev["met"], "countdown": None, "countdown_src": None, "countdown_conf": None,
                        "ocr": {},
                    }
                    rec["slot"] = am
            slots_geom.append(rec)
            _grow_from(rec)

    amulets: List[dict] = [s["slot"] for s in slots_geom if s["kind"] == "amulet"]
    slots = sorted(units + amulets, key=lambda s: s["cx_n"])

    # --- 6.3 批量数值 OCR：随从 tight-crop 双通道 ---
    unit_slots = [s for s in slots if s["kind"] == "unit"]
    atk_raw: List[np.ndarray] = []
    hp_raw: List[np.ndarray] = []
    atk_tight: List[np.ndarray] = []
    hp_tight: List[np.ndarray] = []
    hp_box_crops: List[np.ndarray] = []
    hp_has_box: List[bool] = []
    hw, hh = GEO["badge_half_w"], GEO["badge_half_h"]
    H, W = clean.shape[:2]
    for u in unit_slots:
        rx, ry = u["rx"], u["ry"]
        ac = _crop_center(clean, ctx, rx - GEO["unit_off"]["normal"]["atk_dx"], ry, hw, hh)
        atk_raw.append(ac)
        atk_tight.append(_tight_digit(ac, pad=8))
        sb = u.get("shield_box")
        if sb:
            hc = _crop_center(clean, ctx, rx, ry, hw, hh)
            x0 = max(0, int(round(sb[0])) - 2); y0 = max(0, int(round(sb[1])) - 2)
            x1 = min(W, int(round(sb[2])) + 2); y1 = min(H, int(round(sb[3])) + 2)
            boxc = np.ascontiguousarray(clean[y0:y1, x0:x1])
            hp_raw.append(boxc)
            hp_tight.append(_tight_digit(hc, pad=8))
            hp_box_crops.append(boxc)
            hp_has_box.append(True)
        else:
            hc = _crop_center(clean, ctx, rx, ry, hw, hh)
            hp_raw.append(hc)
            hp_tight.append(_tight_digit(hc, pad=8))
            hp_box_crops.append(hc)
            hp_has_box.append(False)

    n_u = len(unit_slots)
    if n_u:
        # narrow 组（atk/hp_unit/hp）合并为一次识别调用，减少 2 次 ONNX rec 启动开销；kind 保持各自预处理
        narrow = _fastrec().predict_batch(
            atk_tight + hp_tight + hp_box_crops,
            kinds=["atk"] * n_u + ["hp_unit"] * n_u + ["hp"] * n_u)
        atk_f1 = narrow[:n_u]
        hp_f1 = narrow[n_u:2 * n_u]
        hp_fb = narrow[2 * n_u:]
        crnn_all = _crnn().predict_batch(atk_tight + hp_tight)
    else:
        atk_f1, atk_f2, hp_f1, hp_fb, crnn_all = [], [], [], [], []
    atk_cr = crnn_all[:n_u]
    hp_cr = crnn_all[n_u:]
    # FastRec(kind=pp) 二次读数：仅在一号通道无效或与 CRNN 冲突时才需要，避免每侧多一次 ONNX rec 调用
    atk_f2 = [("", 0.0)] * n_u
    pp_idx: List[int] = []
    for i in range(n_u):
        va = _valid_digit(str(atk_f1[i][0]), float(atk_f1[i][1]), 0.04)
        vc = _valid_digit(str(atk_cr[i][0]), float(atk_cr[i][1]), 0.0)
        if va is None or vc is None or va != vc:
            pp_idx.append(i)
    if pp_idx:
        pp_res = _fastrec().predict_batch([atk_tight[i] for i in pp_idx], kinds=["pp"] * len(pp_idx))
        for j, i in enumerate(pp_idx):
            atk_f2[i] = pp_res[j]
    # 辉光球备选通道：高亮掩膜(V>=190)紧框 + FastRec(atk)
    orb_idx = [i for i, u in enumerate(unit_slots) if u.get("src") == "glow_orb"]
    alt_res = []
    alt_crops = [_alt_tight(atk_raw[i], pad=8) for i in orb_idx]
    if alt_crops:
        alt_res = _fastrec().predict_batch(alt_crops, kinds=["atk"] * len(orb_idx))
    atk_alt_map: Dict[int, Tuple[str, float]] = {}
    for j, i in enumerate(orb_idx):
        t, c = alt_res[j]
        atk_alt_map[i] = (str(t), round(float(c), 3))

    def _fmt(t):
        return (str(t[0]), round(float(t[1]), 3))

    for i, u in enumerate(unit_slots):
        af1 = _fmt(atk_f1[i]); af2 = _fmt(atk_f2[i]); acr = _fmt(atk_cr[i])
        hf1 = _fmt(hp_f1[i]); hfb = _fmt(hp_fb[i]) if hp_has_box[i] else None; hcr = _fmt(hp_cr[i])
        afb = atk_alt_map.get(i)
        va, sa, ca = _pick_stat(af1, af2, acr, afb)
        vh, sh_, ch = _pick_stat(hf1, None, hcr, hfb)
        u["atk"], u["atk_src"], u["atk_conf"] = va, sa, ca
        u["hp"], u["hp_src"], u["hp_conf"] = vh, sh_, ch
        u["ocr"] = {
            "atk": {"fast_tight": af1, "fast_pp": af2, "crnn_tight": acr, "fast_alt": afb},
            "hp": {"fast_tight": hf1, "fast_box": hfb, "crnn_tight": hcr},
        }

    # 4.5 偏移抢救：主通道全无效时，在 ±0.004/±0.002 里找首个可信 FastRec 读数（超进化光环会偏色导致主裁剪无字）
    for i, u in enumerate(unit_slots):
        _sus_atk = (u["atk_src"] == "crnn_tight" and (u["atk"] or 0) >= 10)
        if u["atk"] is None or _sus_atk:
            found = False
            for drx in (-0.004, 0.004, -0.002, 0.002):
                ac2 = _crop_center(clean, ctx, u["rx"] - GEO["unit_off"]["normal"]["atk_dx"] + drx, u["ry"], hw, hh)
                for src_tag, c2 in (("fast_tight_off", _tight_digit(ac2, pad=8)), ("fast_raw_off", ac2)):
                    t2, c2_ = _fastrec().predict_batch([c2], kinds=["atk"])[0]
                    v2 = _valid_digit(str(t2), float(c2_), 0.25)
                    if v2 is not None:
                        u["atk"], u["atk_src"], u["atk_conf"] = v2, src_tag, round(float(c2_), 3)
                        u["ocr"]["atk"][src_tag] = (str(t2), round(float(c2_), 3), drx)
                        found = True
                        break
                if found:
                    break
        if u["hp"] is None:
            found = False
            for drx in (-0.004, 0.004, -0.002, 0.002):
                hc2 = _crop_center(clean, ctx, u["rx"] + drx, u["ry"], hw, hh)
                for src_tag, c2 in (("fast_tight_off", _tight_digit(hc2, pad=8)), ("fast_raw_off", hc2)):
                    t2, c2_ = _fastrec().predict_batch([c2], kinds=["hp_unit"])[0]
                    v2 = _valid_digit(str(t2), float(c2_), 0.25)
                    if v2 is not None:
                        u["hp"], u["hp_src"], u["hp_conf"] = v2, src_tag, round(float(c2_), 3)
                        u["ocr"]["hp"][src_tag] = (str(t2), round(float(c2_), 3), drx)
                        found = True
                        break
                if found:
                    break

    # 护符倒数
    am_list = [s for s in slots if s["kind"] == "amulet"]
    cd_crops: List[np.ndarray] = []
    cd_boxes: List[Optional[List[float]]] = []
    for am in am_list:
        c, cb = _crop_amulet_cd(clean, am["box"])
        cd_crops.append(c); cd_boxes.append(cb)
    cd_ocr = _ocr_digits_batch(cd_crops, ["amulet_cd"] * len(cd_crops)) if cd_crops else []
    for am, oc, cb in zip(am_list, cd_ocr, cd_boxes):
        v, src, conf = _pick_cd(oc)
        am["countdown"], am["countdown_src"], am["countdown_conf"] = v, src, conf
        am["ocr"] = {"countdown": oc}
        am["countdown_crop_box"] = cb
    return slots


def segment_board(clean_rgb: np.ndarray, ctx: CanvasCtx, my_turn: Optional[bool] = None) -> dict:
    """双侧场面切槽 + 判别 + 读数。返回 {"opp": [...], "me": [...], "meta": {...}, "my_turn": ...}。"""
    if my_turn is None:
        try:
            button = detect_turn_button(clean_rgb, ctx)
            my_turn = bool(button.get("my_turn")) if button else None
        except Exception:  # noqa: BLE001
            my_turn = None
    opp = segment_side(clean_rgb, ctx, "opp", my_turn)
    me = segment_side(clean_rgb, ctx, "me", my_turn)
    meta = {
        "n_opp": len(opp), "n_me": len(me),
        "n_opp_units": sum(1 for s in opp if s["kind"] == "unit"),
        "n_opp_amulets": sum(1 for s in opp if s["kind"] == "amulet"),
        "n_me_units": sum(1 for s in me if s["kind"] == "unit"),
        "n_me_amulets": sum(1 for s in me if s["kind"] == "amulet"),
        "my_turn": my_turn,
    }
    return {"opp": opp, "me": me, "meta": meta, "my_turn": my_turn}


# ---------------------------------------------------------------------------
# 7) Overlay 绘制
# ---------------------------------------------------------------------------
_COL_UNIT = (0, 255, 80)
_COL_AMULET = (255, 180, 0)
_COL_SUPER = (255, 60, 220)
_COL_ATTACK = (255, 230, 0)


def draw_board_overlay(clean: np.ndarray, board: dict) -> np.ndarray:
    vis = clean.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for side in ("opp", "me"):
        for s in board.get(side, []):
            x0, y0, x1, y1 = [int(round(v)) for v in s["box"]]
            if s["kind"] == "unit":
                col = _COL_SUPER if s["super_evolved"] else _COL_UNIT
                cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
                if s.get("can_attack"):
                    cv2.rectangle(vis, (x0 - 5, y0 - 5), (x1 + 5, y1 + 5), _COL_ATTACK, 1)
                tag = "UNIT" + ("*SE" if s["super_evolved"] else "") + ("+GLOW" if s.get("evolved_glow") else "") \
                    + ("+GUARD" if s.get("guarded") else "") + ("+ATK" if s.get("can_attack") else "")
                txt = f"{tag} {s.get('atk')}/{s.get('hp')}"
                cv2.putText(vis, txt, (x0, max(14, y0 - 6)), font, 0.45, col, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(vis, (x0, y0), (x1, y1), _COL_AMULET, 2)
                txt = f"AMULET cd={s.get('countdown')}"
                cv2.putText(vis, txt, (x0, max(14, y0 - 6)), font, 0.45, _COL_AMULET, 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# 自测入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    from vision_v3.canvas import prepare_canvas

    src = os.path.join(_ROOT, "samples", "eval_frames")
    files = ["初期回合.png", "终盘.png", "超进化回合.png", "宽屏对战界面.png", "窄屏界面.png",
             "mumu_042_early.png", "mumu_078_crystal_amulet.png", "mumu_146_evolve_newunit.png",
             "mumu_170_hand8.png", "mumu_194_3amulets.png", "mumu_266_pp0_enemy.png"]
    for fn in files:
        p = os.path.join(src, fn)
        if not os.path.exists(p):
            continue
        bgr = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        clean, ctx = prepare_canvas(rgb)
        t0 = time.perf_counter()
        board = segment_board(clean, ctx)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"== {fn}  ({ms:.1f} ms) my_turn={board['my_turn']} meta={board['meta']}")
        for side in ("opp", "me"):
            for s in board[side]:
                if s["kind"] == "unit":
                    print(f"   {side} UNIT  cx={s['cx_n']:.3f} src={s['src']} se={s['super_evolved']} glow={s['evolved_glow']} "
                          f"guard={s['guarded']}{s['lime']} atk={s['atk']}({s['atk_src']}:{s['atk_conf']}) "
                          f"hp={s['hp']}({s['hp_src']}:{s['hp_conf']}) can_atk={s['can_attack']} lead={s['leader_attack']} "
                          f"aura={s['aura']} wing={s['wing']}")
                else:
                    print(f"   {side} AMULET cx={s['cx_n']:.3f} box={s['box_n']} pres={s['presence']} "
                          f"cd={s['countdown']}({s['countdown_src']}:{s['countdown_conf']}) ocr={s['ocr']}")