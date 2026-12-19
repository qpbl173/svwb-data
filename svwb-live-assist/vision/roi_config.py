# -*- coding: utf-8 -*-
"""ROI 配置：1280x720 归一化坐标定义与 roi_config.json 读写。

所有子区域坐标都相对于「有效游戏画面」（game_area 裁剪并缩放到 1280x720 后的帧），
取值 0..1。2026-12 依据 4 张实机截图（换牌界面 / 初期回合 / 超进化回合 / 终盘）重新标定：

- HUD 右侧：上方绿色能量点框 = 对手 PP，圆形按钮 = 结束回合，下方绿色能量点框 = 我方 PP，
  下方橙色按钮 = 额外能量点（后手专属，可据此判断先后手）。
- HUD 左上/右下：红色盾牌 = 对手/我方主战者体力（主战者超进化时盾牌位置会移动，
  pipeline 用模板匹配动态定位，这里的 me_hp/opp_hp 仅为回退框）。
- HUD 顶右/底左统计条：手牌 / 牌库 / 墓地三组数字。
- 进化球：双方各 2 个圆球（左=EP 金色，右=SEP 紫色），已解禁时球内无数字，
  下方两枚菱形亮起数量即剩余点数（初始化前显示解禁回合数，菱形不亮）。
- 场面：卡牌按实际 N 张居中排布，固定间距 0.117W，5 个可能中心槽位；
  me/opp 行中心 y 分别约 0.553 / 0.317（卡面插画匹配窗口约 0.080W x 0.150H）。
- 手牌：底部扇形排布，常规状态居中；主战者特写（超进化回合）时手牌整体右移，
  因此手牌识别改为底部名称条 OCR，不依赖固定槽位。
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

LIVE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROI_CONFIG_PATH = os.path.join(LIVE_DIR, "roi_config.json")

BASE_W = 1280
BASE_H = 720

# 场面卡牌排布几何（1280x720 归一化；依据 4 张实机截图标定）
#   spacing: N>=2 时相邻卡牌中心横向间距（W 归一化）
#   art_w/art_h: 用于插画匹配的采样窗口尺寸（约等于实机牌面可见插画区）
BOARD_GEOM: Dict[str, float] = {
    "cx": 0.500,
    "opp_y": 0.317,
    "me_y": 0.553,
    "spacing": 0.117,
    "art_w": 0.080,
    "art_h": 0.150,
    "tile_w": 0.0965,
    "tile_h": 0.204,
    "max_slots": 5,
}

# 默认 ROI（以 1280x720 游戏画面为基准，归一化 0..1）
DEFAULT_ROI: Dict = {
    "version": 2,
    "auto_trim_bars": True,
    "aspect_mode": "auto",  # "auto" | "edge" | "safe16x9"
    "game_area": {"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0},
    # 子区域组统一偏移（归一化坐标），可在 ROI 校准模式微调
    "offsets": {
        "turn": {"dx": 0.0, "dy": 0.0},
        "me": {"dx": 0.0, "dy": 0.0},
        "opp": {"dx": 0.0, "dy": 0.0},
        "board": {"dx": 0.0, "dy": 0.0},
        "hand": {"dx": 0.0, "dy": 0.0},
    },
    # 基础区域 [x, y, w, h]（按实机 16:9 界面校准）
    "regions": {
        # 右侧：结束回合圆钮；与回合文字/我方回合判定共用
        "turn": [0.840, 0.355, 0.140, 0.230],
        "end_turn": [0.840, 0.355, 0.140, 0.230],
        # 我方（P0）
        "me_hp": [0.565, 0.690, 0.085, 0.105],        # 回退框（实际由盾牌模板匹配动态定位）
        "me_pp": [0.842, 0.585, 0.150, 0.075],        # 下方绿色能量点框（含 "X/Y" 文本）
        "me_evo": [0.395, 0.675, 0.085, 0.095],       # 金色 EP 球
        "me_super_evo": [0.525, 0.675, 0.085, 0.095],  # 紫色 SEP 球
        "me_extra_pp": [0.848, 0.688, 0.150, 0.075],  # 橙色「能量点+1」后手按钮
        "me_hand_count": [0.020, 0.922, 0.048, 0.060],
        "me_deck_count": [0.084, 0.922, 0.046, 0.060],
        "me_graveyard_count": [0.132, 0.922, 0.050, 0.060],
        "me_shadows": [0.155, 0.922, 0.035, 0.045],   # 实机 HUD 无「墓地灵魂值」，保留占位
        # 对手（P1）
        "opp_hp": [0.558, 0.028, 0.085, 0.105],       # 回退框（实际由盾牌模板匹配动态定位）
        "opp_pp": [0.842, 0.250, 0.150, 0.080],       # 上方绿色能量点框
        "opp_evo": [0.395, 0.105, 0.085, 0.095],
        "opp_super_evo": [0.525, 0.105, 0.085, 0.095],
        "opp_hand_count": [0.847, 0.034, 0.042, 0.055],
        "opp_deck_count": [0.892, 0.034, 0.044, 0.055],
        "opp_graveyard_count": [0.944, 0.034, 0.044, 0.055],
        "opp_shadows": [0.920, 0.900, 0.040, 0.040],
        # 场面搜索带（用于叠加框展示与合成测试；实际检测按居中动态布局）
        "me_board": [0.205, 0.405, 0.590, 0.280],
        "opp_board": [0.205, 0.160, 0.590, 0.280],
        # 顶部 / 底部统计条整体 (OCR 分窗解析)
        "me_stats_bar": [0.014, 0.918, 0.175, 0.075],
        "opp_stats_bar": [0.830, 0.030, 0.165, 0.060],
        # 底部手牌名称条带（OCR 读卡名；覆盖常规居中与超进化特写右移）
        "hand_strip": [0.100, 0.740, 0.895, 0.240],
    },
    # 己方手牌扇形排布参数（常规居中状态，供 ROI 校准/叠加展示用）
    "hand_fan": {
        "cx": 0.500,
        "bottom": 0.995,
        "card_w": 0.104,
        "card_h": 0.220,
        "spacing": 0.080,
        "arc": 0.020,
    },
    "board_slots": 5,
    "board_geom": dict(BOARD_GEOM),
    # 进化球菱形采样参数（相对单个球 ROI 的归一化位置/尺寸/阈值）
    "orb_pips": {
        "y": 0.72,
        "lx": 0.40,
        "rx": 0.62,
        "half_w": 0.035,
        "half_h": 0.05,
        "vivid_s": 130,
        "vivid_v": 150,
        "vivid_min": 0.15,
    },
    # v2 流水线专用（模板精修 pip 中心 + 内芯 V 亮度阈值）；与 v1 的 orb_pips 隔离，避免互相干扰
    "orb_pips_v2": {
        "y": 0.765,
        "lx": 0.37,
        "rx": 0.61,
        "half_w": 0.05,
        "half_h": 0.07,
        "lit_v": 100,
        "tpl_half_w": 0.095,
        "tpl_half_h": 0.13,
        "tpl_dx": 0.125,
        "tpl_dy": 0.765,
        "tpl_min": 0.15,
    },
    # 手牌名称条 OCR（3 倍放大）
    "hand_ocr": {
        "upscale": 3,
        "y_min": 0.765,
        "y_max": 0.930,
        "x_min": 0.10,
        "x_max": 0.995,
    },
}

# 每个区域归属的偏移组
REGION_GROUPS: Dict[str, str] = {
    "turn": "turn",
    "end_turn": "turn",
    "me_hp": "me",
    "me_pp": "me",
    "me_evo": "me",
    "me_super_evo": "me",
    "me_extra_pp": "me",
    "me_hand_count": "me",
    "me_deck_count": "me",
    "me_graveyard_count": "me",
    "me_shadows": "me",
    "opp_hp": "opp",
    "opp_pp": "opp",
    "opp_evo": "opp",
    "opp_super_evo": "opp",
    "opp_hand_count": "opp",
    "opp_deck_count": "opp",
    "opp_graveyard_count": "opp",
    "opp_shadows": "opp",
    "me_board": "board",
    "opp_board": "board",
    "me_stats_bar": "me",
    "opp_stats_bar": "opp",
    "hand_strip": "hand",
}

OFFSET_LABELS_ZH = {
    "turn": "回合 / 按钮",
    "me": "我方数值区",
    "opp": "对手数值区",
    "board": "场面区",
    "hand": "手牌区",
}

# 5 类锚点类型（用于任意宽高比自适应投影）
REGION_ANCHORS: Dict[str, str] = {
    "me_board": "center",
    "opp_board": "center",
    "me_hp": "center",
    "opp_hp": "center",
    "me_evo": "bottom_center",
    "me_super_evo": "bottom_center",
    "opp_evo": "top_center",
    "opp_super_evo": "top_center",
    "turn": "mid_right",
    "end_turn": "mid_right",
    "opp_pp": "mid_right",
    "me_pp": "mid_right",
    "me_extra_pp": "mid_right",
    "opp_hand_count": "top_right",
    "opp_deck_count": "top_right",
    "opp_graveyard_count": "top_right",
    "opp_stats_bar": "top_right",
    "opp_shadows": "bottom_right",
    "me_hand_count": "bottom_left",
    "me_deck_count": "bottom_left",
    "me_graveyard_count": "bottom_left",
    "me_shadows": "bottom_left",
    "me_stats_bar": "bottom_left",
    "hand_strip": "bottom_center",
}


@dataclass
class LayoutContext:
    """等比缩放后画布与内切 16:9 核心区上下文。"""
    W: int
    H: int
    ox: float
    oy: float
    sw: float
    sh: float
    dock_mode: str = "safe16x9"
    crop_box_px: Tuple[int, int, int, int] = (0, 0, 0, 0)


def default_roi() -> Dict:
    return copy.deepcopy(DEFAULT_ROI)


def _clamp(v, lo, hi) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = lo
    if v != v:  # NaN
        v = lo
    return max(lo, min(hi, v))


def _merge(base: Dict, incoming: Optional[Dict]) -> Dict:
    """将用户/磁盘配置合并进默认配置，缺失字段自动补全并裁剪到合法范围。"""
    out = copy.deepcopy(base)
    if not isinstance(incoming, dict):
        return out
    ga = incoming.get("game_area")
    if isinstance(ga, dict):
        x0 = _clamp(ga.get("x0", out["game_area"]["x0"]), 0.0, 0.98)
        y0 = _clamp(ga.get("y0", out["game_area"]["y0"]), 0.0, 0.98)
        x1 = _clamp(ga.get("x1", out["game_area"]["x1"]), x0 + 0.02, 1.0)
        y1 = _clamp(ga.get("y1", out["game_area"]["y1"]), y0 + 0.02, 1.0)
        out["game_area"] = {"x0": round(x0, 4), "y0": round(y0, 4), "x1": round(x1, 4), "y1": round(y1, 4)}
    offs = incoming.get("offsets")
    if isinstance(offs, dict):
        for g in out["offsets"]:
            item = offs.get(g)
            if isinstance(item, dict):
                out["offsets"][g] = {
                    "dx": round(_clamp(item.get("dx", 0.0), -0.25, 0.25), 4),
                    "dy": round(_clamp(item.get("dy", 0.0), -0.25, 0.25), 4),
                }
    regs = incoming.get("regions")
    if isinstance(regs, dict):
        for name, base_rect in out["regions"].items():
            rect = regs.get(name)
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                continue
            x, y, w, h = (_clamp(v, 0.0, 1.0) for v in rect)
            w = max(0.006, min(w, 1.0 - x))
            h = max(0.006, min(h, 1.0 - y))
            out["regions"][name] = [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]
    # 允许用户配置里新增的自定义键（如手工加区域），仍裁剪到合法范围
    if isinstance(regs, dict):
        for name, rect in regs.items():
            if name in out["regions"]:
                continue
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                continue
            x, y, w, h = (_clamp(v, 0.0, 1.0) for v in rect)
            w = max(0.006, min(w, 1.0 - x))
            h = max(0.006, min(h, 1.0 - y))
            out["regions"][str(name)] = [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]
    fan = incoming.get("hand_fan")
    if isinstance(fan, dict):
        for k, (lo, hi) in {
            "cx": (0.1, 0.9), "bottom": (0.4, 1.0), "card_w": (0.02, 0.25),
            "card_h": (0.05, 0.5), "spacing": (0.01, 0.15), "arc": (0.0, 0.12),
        }.items():
            if k in fan:
                out["hand_fan"][k] = round(_clamp(fan[k], lo, hi), 4)
    bs = incoming.get("board_slots")
    if isinstance(bs, (int, float)):
        out["board_slots"] = int(_clamp(bs, 1, 7))
    bg = incoming.get("board_geom")
    if isinstance(bg, dict):
        for k, (lo, hi) in {
            "cx": (0.2, 0.8), "opp_y": (0.1, 0.6), "me_y": (0.3, 0.85),
            "spacing": (0.05, 0.2), "art_w": (0.04, 0.16), "art_h": (0.08, 0.25),
            "tile_w": (0.04, 0.16), "tile_h": (0.08, 0.3), "max_slots": (1, 7),
        }.items():
            if k in bg:
                out["board_geom"][k] = round(_clamp(bg[k], lo, hi), 4)
    for sub in ("orb_pips", "orb_pips_v2", "hand_ocr"):
        src = incoming.get(sub)
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, (int, float)):
                    out[sub][k] = round(_clamp(v, 0.0, 20.0), 4) if k in ("upscale", "y_min", "y_max", "x_min", "x_max") else float(v)
    if "auto_trim_bars" in incoming:
        out["auto_trim_bars"] = bool(incoming.get("auto_trim_bars", True))
    if incoming.get("aspect_mode") in ("auto", "edge", "safe16x9"):
        out["aspect_mode"] = str(incoming["aspect_mode"])
    out["version"] = 2
    return out


def load_roi_config(path: str = ROI_CONFIG_PATH) -> Dict:
    if not os.path.exists(path):
        return default_roi()
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return _merge(DEFAULT_ROI, raw)
    except Exception:
        return default_roi()


def save_roi_config(cfg: Dict, path: str = ROI_CONFIG_PATH) -> Dict:
    merged = _merge(DEFAULT_ROI, cfg)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return merged


def reset_roi_config(path: str = ROI_CONFIG_PATH) -> Dict:
    cfg = default_roi()
    return save_roi_config(cfg, path)


def prepare_canvas(frame_rgb: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, LayoutContext]:
    """自动去黑边 + 严禁拉伸等比缩放到内切 16:9 = 1280x720 基准。"""
    crop, (x0, y0, x1, y1) = crop_game_area(frame_rgb, cfg)
    if crop.size == 0:
        raise ValueError("ROI 有效游戏区域为空，请检查 game_area 配置")
    ga = cfg.get("game_area") or {}
    is_default_ga = (
        abs(float(ga.get("x0", 0.0))) < 1e-4
        and abs(float(ga.get("y0", 0.0))) < 1e-4
        and abs(1.0 - float(ga.get("x1", 1.0))) < 1e-4
        and abs(1.0 - float(ga.get("y1", 1.0))) < 1e-4
    )
    if is_default_ga and cfg.get("auto_trim_bars", True):
        ch0, cw0 = crop.shape[:2]
        gray = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_RGB2GRAY)
        row_mean = gray.mean(axis=1)
        row_std = gray.std(axis=1)
        col_mean = gray.mean(axis=0)
        col_std = gray.std(axis=0)

        def _count_bar(means, stds, limit: int, reverse: bool = False) -> int:
            n = 0
            rng = range(len(means) - 1, max(-1, len(means) - 1 - limit), -1) if reverse else range(min(limit, len(means)))
            for idx in rng:
                if means[idx] < 14.0 and stds[idx] < 6.0:
                    n += 1
                else:
                    break
            return n

        top = _count_bar(row_mean, row_std, ch0 // 3, False)
        bottom = _count_bar(row_mean, row_std, ch0 // 3, True)
        left = _count_bar(col_mean, col_std, cw0 // 3, False)
        right = _count_bar(col_mean, col_std, cw0 // 3, True)
        # 若顶部未检出纯黑边，再检测模拟器/系统窗口顶部标题栏（18~56px 中央横向低方差 + 清晰水平分界线）
        if top == 0 and ch0 >= 240 and cw0 >= 320:
            mid_g = gray[:min(60, ch0 // 4), int(0.25 * cw0):int(0.75 * cw0)]
            if mid_g.shape[0] >= 22 and mid_g.shape[1] >= 40:
                m_mean = mid_g.mean(axis=1)
                m_std = mid_g.std(axis=1)
                row_diff = np.abs(
                    gray[1:mid_g.shape[0]].astype(np.float32) - gray[:mid_g.shape[0] - 1].astype(np.float32)
                ).mean(axis=1)
                # 允许第 0~2 行存在窗口描边，从第 3 行起检查连续低方差水平条带
                base_m = float(np.median(m_mean[4:16])) if mid_g.shape[0] >= 16 else float(m_mean[4])
                flat_end = 0
                for yi in range(3, min(56, mid_g.shape[0] - 2)):
                    if m_std[yi] < 4.5 and abs(float(m_mean[yi]) - base_m) < 16.0:
                        flat_end = yi + 1
                    elif flat_end >= 18:
                        break
                    else:
                        flat_end = 0
                if 18 <= flat_end <= 56:
                    # 在 flat_end 附近找锐利水平分界线（如 MuMu 标题栏下沿 diff >= 12）
                    lo_p = max(16, flat_end - 3)
                    hi_p = min(len(row_diff), flat_end + 3)
                    pk_rel = int(np.argmax(row_diff[lo_p:hi_p]))
                    pk_y = lo_p + pk_rel
                    if float(row_diff[pk_y]) >= 12.0:
                        top = pk_y + 1
        new_w = cw0 - left - right
        new_h = ch0 - top - bottom
        if (top + bottom + left + right) > 0 and new_w >= int(0.5 * cw0) and new_h >= int(0.5 * ch0):
            crop = crop[top:ch0 - bottom, left:cw0 - right]
            x0 += left
            y0 += top
            x1 -= right
            y1 -= bottom

    ch, cw = crop.shape[:2]
    s = min(cw / float(BASE_W), ch / float(BASE_H))
    if s <= 0:
        s = 1.0
    W = max(16, int(round(cw / s)))
    H = max(16, int(round(ch / s)))
    if max(W, H) > 2240:
        k = 2240.0 / float(max(W, H))
        W = max(16, int(round(W * k)))
        H = max(16, int(round(H * k)))
    proc = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA if cw > W else cv2.INTER_LINEAR)
    sw = float(min(W, int(round(H * 16.0 / 9.0))))
    sh = float(min(H, int(round(W * 9.0 / 16.0))))
    ox = (W - sw) / 2.0
    oy = (H - sh) / 2.0
    aspect_err = abs((W / float(H)) - (16.0 / 9.0)) / (16.0 / 9.0)
    amode = str(cfg.get("aspect_mode", "auto"))
    if aspect_err < 0.025 or amode == "safe16x9":
        dock_mode = "safe16x9"
    else:
        dock_mode = "edge"
    ctx = LayoutContext(
        W=W, H=H, ox=ox, oy=oy, sw=sw, sh=sh,
        dock_mode=dock_mode, crop_box_px=(int(x0), int(y0), int(x1), int(y1)),
    )
    return proc, ctx


def project_rect(
    base_rect_16x9: Sequence[float],
    anchor: str,
    ctx: LayoutContext,
    dock_mode: Optional[str] = None,
) -> List[float]:
    """将 16:9 基准归一化矩形按锚点类型投影到当前 (W, H) 画布的归一化坐标。"""
    x, y, w, h = (float(v) for v in base_rect_16x9)
    mode = dock_mode or ctx.dock_mode
    W, H = float(ctx.W), float(ctx.H)
    ox, oy, sw, sh = float(ctx.ox), float(ctx.oy), float(ctx.sw), float(ctx.sh)
    pw = w * sw
    ph = h * sh
    if mode == "safe16x9" or anchor == "center":
        px = ox + x * sw
        py = oy + y * sh
    elif anchor == "mid_right":
        px = W - (1.0 - x) * sw
        py = oy + y * sh
    elif anchor == "top_right":
        px = W - (1.0 - x) * sw
        py = y * sh
    elif anchor == "bottom_left":
        px = x * sw
        py = H - (1.0 - y) * sh
    elif anchor == "bottom_right":
        px = W - (1.0 - x) * sw
        py = H - (1.0 - y) * sh
    elif anchor == "bottom_center":
        py = H - (1.0 - y) * sh
        px = ox + x * sw
    elif anchor == "top_center":
        py = y * sh
        px = ox + x * sw
    else:
        px = ox + x * sw
        py = oy + y * sh

    nx = _clamp(px / W, 0.0, 0.995)
    ny = _clamp(py / H, 0.0, 0.995)
    nw = max(0.005, min(pw / W, 1.0 - nx))
    nh = max(0.005, min(ph / H, 1.0 - ny))
    return [round(nx, 5), round(ny, 5), round(nw, 5), round(nh, 5)]


def region_rect(cfg: Dict, name: str, ctx: Optional[LayoutContext] = None) -> List[float]:
    """返回附加组偏移（及可选多比例投影）后的归一化区域 [x, y, w, h]。"""
    x, y, w, h = cfg["regions"][name]
    group = REGION_GROUPS.get(name, "turn")
    off = cfg.get("offsets", {}).get(group, {"dx": 0.0, "dy": 0.0})
    nx = _clamp(x + off.get("dx", 0.0), 0.0, 0.995)
    ny = _clamp(y + off.get("dy", 0.0), 0.0, 0.995)
    w = min(w, 1.0 - nx)
    h = min(h, 1.0 - ny)
    base = [round(nx, 5), round(ny, 5), round(w, 5), round(h, 5)]
    if ctx is None:
        return base
    anchor = REGION_ANCHORS.get(name, "center")
    return project_rect(base, anchor, ctx)


def effective_regions(cfg: Dict) -> Dict[str, List[float]]:
    """全部基础区域 + 偏移后的归一化矩形。"""
    out = {name: region_rect(cfg, name) for name in cfg["regions"]}
    for prefix, group in (("me", "board"), ("opp", "board")):
        for i, rect in enumerate(board_slots(cfg, prefix)):
            out[f"{prefix}_board_{i}"] = rect
    for i, rect in enumerate(hand_slots(cfg, 9)):
        out[f"hand_{i}"] = [rect["x"], rect["y"], rect["w"], rect["h"]]
    return out


def board_geom(cfg: Dict, side: str, ctx: Optional[LayoutContext] = None) -> Dict[str, float]:
    g = dict(BOARD_GEOM)
    g.update(cfg.get("board_geom") or {})
    off = (cfg.get("offsets") or {}).get("board") or {"dx": 0.0, "dy": 0.0}
    cx_16 = float(g["cx"]) + float(off.get("dx", 0.0))
    cy_16 = (float(g["me_y"]) if side == "me" else float(g["opp_y"])) + float(off.get("dy", 0.0))
    if ctx is None:
        g["cx"] = cx_16
        g["cy"] = cy_16
        return g
    sx_r = ctx.sw / float(ctx.W)
    sy_r = ctx.sh / float(ctx.H)
    g["cx"] = (ctx.ox + cx_16 * ctx.sw) / float(ctx.W)
    g["cy"] = (ctx.oy + cy_16 * ctx.sh) / float(ctx.H)
    g["spacing"] = float(g["spacing"]) * sx_r
    g["art_w"] = float(g["art_w"]) * sx_r
    g["art_h"] = float(g["art_h"]) * sy_r
    g["tile_w"] = float(g["tile_w"]) * sx_r
    g["tile_h"] = float(g["tile_h"]) * sy_r
    return g


def board_layout_centers(cfg: Dict, side: str, n: int, ctx: Optional[LayoutContext] = None) -> List[List[float]]:
    """实机居中动态排布：返回 n 张牌时每张牌的插画中心与采样尺寸。

    返回 [[cx, cy, art_w, art_h], ...]（归一化，已含 board 组偏移与比例投影）。
    """
    n = int(max(0, min(5, int(n))))
    if n <= 0:
        return []
    g = board_geom(cfg, side, ctx=ctx)
    cx, cy = float(g["cx"]), float(g["cy"])
    spacing = float(g["spacing"])
    aw, ah = float(g["art_w"]), float(g["art_h"])
    if n == 1:
        xs = [cx]
    else:
        xs = [cx + (i - (n - 1) / 2.0) * spacing for i in range(n)]
    return [[round(x, 5), round(cy, 5), round(aw, 5), round(ah, 5)] for x in xs]


def board_tile_rect(cfg: Dict, side: str, n: int, index: int, ctx: Optional[LayoutContext] = None) -> List[float]:
    """第 index 张场面牌的近似整牌外框（用于叠加可视化）。"""
    cs = board_layout_centers(cfg, side, n, ctx=ctx)
    if index < 0 or index >= len(cs):
        return [0.0, 0.0, 0.01, 0.01]
    g = board_geom(cfg, side, ctx=ctx)
    c = cs[index]
    tw, th = float(g["tile_w"]), float(g["tile_h"])
    x = _clamp(c[0] - tw / 2.0, 0.0, 1.0 - tw)
    y = _clamp(c[1] - th / 2.0, 0.0, 1.0 - th)
    return [round(x, 5), round(y, 5), round(tw, 5), round(th, 5)]


def board_slots(cfg: Dict, side: str) -> List[List[float]]:
    """5 个场面展示槽位（ROI 校准界面与兼容旧调用）。"""
    name = "me_board" if side == "me" else "opp_board"
    x, y, w, h = cfg["regions"][name]
    off = cfg["offsets"]["board"]
    x = _clamp(x + off["dx"], 0.0, 0.98)
    y = _clamp(y + off["dy"], 0.0, 0.98)
    n = int(cfg.get("board_slots", 5))
    gap = 0.004
    sw = (w - gap * (n - 1)) / n
    out = []
    for i in range(n):
        sx = x + i * (sw + gap)
        out.append([round(max(0.0, sx), 5), round(max(0.0, y), 5),
                    round(max(0.005, min(sw, 1.0 - sx)), 5), round(max(0.005, min(h, 1.0 - y)), 5)])
    return out


def hand_slots(cfg: Dict, count: int) -> List[Dict]:
    """按手牌数动态生成扇形手牌槽位（归一化，相对有效游戏画面）。

    返回 [{x, y, w, h, angle_deg, index}]；angle_deg 为展示用角度（负=向左倾斜）。
    """
    count = int(max(0, min(9, count)))
    if count <= 0:
        return []
    fan = cfg["hand_fan"]
    off = cfg["offsets"]["hand"]
    cx = fan["cx"] + off["dx"]
    bottom = fan["bottom"] + off["dy"]
    cw, ch = fan["card_w"], fan["card_h"]
    spacing = fan["spacing"]
    # 手牌很多时自动收窄间距，避免左右溢出
    total_w = spacing * (count - 1) + cw
    max_w = 0.92
    if total_w > max_w:
        spacing = max(0.012, (max_w - cw) / max(1, count - 1))
    mid = (count - 1) / 2.0
    out = []
    for i in range(count):
        rel = (i - mid) / max(1.0, mid) if count > 1 else 0.0
        x = cx + (i - mid) * spacing - cw / 2.0
        # 两侧略低，形成扇形；中间牌略高
        y = bottom - ch + fan["arc"] * (abs(rel) ** 1.6)
        angle = -9.0 * rel if count > 2 else 0.0
        out.append({
            "x": round(_clamp(x, 0.0, 1.0 - cw), 5),
            "y": round(_clamp(y, 0.0, 1.0 - ch), 5),
            "w": round(cw, 5),
            "h": round(ch, 5),
            "angle_deg": round(angle, 2),
            "index": i,
        })
    return out


def crop_norm(frame, rect: List[float]):
    """按归一化矩形裁剪图像（frame: HxWx3 numpy）。返回裁剪后的数组（可能为空）。"""
    H, W = frame.shape[:2]
    x, y, w, h = rect
    x0 = int(max(0, min(W - 1, round(x * W))))
    y0 = int(max(0, min(H - 1, round(y * H))))
    x1 = int(max(x0 + 1, min(W, round((x + w) * W))))
    y1 = int(max(y0 + 1, min(H, round((y + h) * H))))
    return frame[y0:y1, x0:x1]


def crop_game_area(frame, cfg: Dict):
    """裁剪有效游戏区（game_area 归一化坐标）并返回图像与裁剪偏移。"""
    H, W = frame.shape[:2]
    ga = cfg["game_area"]
    x0 = int(max(0, min(W - 1, round(ga["x0"] * W))))
    y0 = int(max(0, min(H - 1, round(ga["y0"] * H))))
    x1 = int(max(x0 + 1, min(W, round(ga["x1"] * W))))
    y1 = int(max(y0 + 1, min(H, round(ga["y1"] * H))))
    return frame[y0:y1, x0:x1], (x0, y0, x1, y1)


def rect_to_pixels(rect: List[float], width: int, height: int) -> Tuple[int, int, int, int]:
    x, y, w, h = rect
    x0 = int(max(0, min(width - 1, round(x * width))))
    y0 = int(max(0, min(height - 1, round(y * height))))
    x1 = int(max(x0 + 1, min(width, round((x + w) * width))))
    y1 = int(max(y0 + 1, min(height, round((y + h) * height))))
    return x0, y0, x1, y1
