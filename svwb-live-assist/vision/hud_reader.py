# -*- coding: utf-8 -*-
"""实机 HUD 专项识别：按 4 张实机截图校准后的 ROI / 预处理 / 解析逻辑。

覆盖：
- 体力盾牌：模板匹配动态定位（主战者超进化时盾牌位置会移动）+ 盾内数字 OCR（原图→4x/5x cubic / 灰度 CLAHE）
- 能量点（PP）：绿色框内「能量点 X /Y」当前值/上限分离 OCR
- 统计条：顶右（对手）/底左（我方）手牌数、牌库数、墓地数（整条 OCR + 单字段子框回退）
- 进化点 / 超进化点：球内下方左右两枚菱形亮起数量（黄=EP / 紫=SEP；未解禁时仅显示回合数字，菱形不亮）
- 额外能量点（后手专属橙色按钮）：判断先后手与是否可用
- 结束回合按钮：判断我方回合 / 对手回合
- 手牌名称条 OCR + 卡名模糊匹配（Top-3 候补），兼容手牌右移布局
- 换牌界面（mulligan）检测与 4 张起手牌名称识别
"""
from __future__ import annotations

import difflib
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ocr_digits import OCRDigits

LIVE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIELD_TEMPLATE_PATH = os.path.join(LIVE_DIR, "vision", "templates", "hp_shield.png")

_SHIELD_TPL_CACHE: Optional[np.ndarray] = None
_NAME_INDEX_CACHE: Optional[List[Tuple[int, str, str]]] = None

MULLIGAN_KEYWORDS = ("交换", "保留", "重新抽牌", "起手", "行动顺序", "请将想要交换")
MULLIGAN_CUES = ("交换", "保留", "行动顺序", "请将想要交换")
HAND_HUD_WORDS = (
    "能量点", "结束回合", "回合后可再次使用", "您的行动顺序", "正在选择卡牌",
    "对手", "我方", "牌库", "墓地", "手牌", "先手", "后手",
)


def _crop(rgb: np.ndarray, rect: Sequence[float]) -> np.ndarray:
    H, W = rgb.shape[:2]
    x, y, w, h = rect
    x0 = int(max(0, min(W - 1, round(x * W))))
    y0 = int(max(0, min(H - 1, round(y * H))))
    x1 = int(max(x0 + 1, min(W, round((x + w) * W))))
    y1 = int(max(y0 + 1, min(H, round((y + h) * H))))
    return rgb[y0:y1, x0:x1]


def _shift_rect(rect: Sequence[float], dx: float = 0.0, dy: float = 0.0,
                dw: float = 0.0, dh: float = 0.0) -> List[float]:
    x, y, w, h = rect
    return [x + dx, y + dy, max(0.004, w + dw), max(0.004, h + dh)]


def _upscale(crop: np.ndarray, scale: int) -> np.ndarray:
    return cv2.resize(crop, (max(4, crop.shape[1] * scale), max(4, crop.shape[0] * scale)),
                      interpolation=cv2.INTER_CUBIC)


def _gray_clahe(crop: np.ndarray, scale: int = 5) -> np.ndarray:
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(g)
    g = cv2.resize(g, (max(4, g.shape[1] * scale), max(4, g.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def _ocr_variants(ocr: OCRDigits, crop: np.ndarray, scales: Sequence[int] = (4, 5)) -> List[List[dict]]:
    """多预处理 OCR 变体（cubic 放大 + 灰度 CLAHE），全部走 OCRDigits.recognize_scaled。"""
    outs: List[List[dict]] = []
    for sc in scales:
        try:
            outs.append(ocr.recognize_scaled(crop, scale=int(sc), mode="cubic"))
        except Exception:
            outs.append([])
    try:
        outs.append(ocr.recognize_scaled(crop, scale=5, mode="gray"))
    except Exception:
        outs.append([])
    return outs


def _text_of(toks: Sequence[dict]) -> str:
    return " ".join(str(t.get("text") or "") for t in toks)


def _ascii_digits(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    return "".join(ch for ch in s if ch.isdigit())


def _all_ints(toks: Sequence[dict], lo: int = 0, hi: int = 99) -> List[int]:
    out: List[int] = []
    for t in toks:
        s = unicodedata.normalize("NFKC", str(t.get("text") or ""))
        for d in re.findall(r"\d+", s):
            v = int(d)
            if lo <= v <= hi:
                out.append(v)
    return out


# ---------------------------------------------------------------------------
# 体力盾牌
# ---------------------------------------------------------------------------
def _shield_tpl() -> Optional[np.ndarray]:
    global _SHIELD_TPL_CACHE
    if _SHIELD_TPL_CACHE is None:
        if not os.path.exists(SHIELD_TEMPLATE_PATH):
            return None
        _SHIELD_TPL_CACHE = cv2.imread(SHIELD_TEMPLATE_PATH, cv2.IMREAD_COLOR)
    return _SHIELD_TPL_CACHE


def locate_hp_shield(rgb_bgr_or_rgb: np.ndarray, side: str, is_bgr: bool = False,
                     template: Optional[np.ndarray] = None) -> Optional[Tuple[int, int, int, int]]:
    """模板匹配定位体力盾牌，返回 (x0,y0,x1,y1) 像素框（含盾牌外框）。"""
    tpl = template if template is not None else _shield_tpl()
    if tpl is None or rgb_bgr_or_rgb is None:
        return None
    H, W = rgb_bgr_or_rgb.shape[:2]
    img = rgb_bgr_or_rgb if is_bgr else cv2.cvtColor(rgb_bgr_or_rgb, cv2.COLOR_RGB2BGR)
    # 盾牌实际随内切 16:9 高度 sh 等比缩放（而非直接按 W/1280，避免 21:9 宽屏错误放大）
    sh_est = float(min(H, W * 9.0 / 16.0))
    sc_base = max(0.3, sh_est / 720.0)
    tw, th = tpl.shape[1], tpl.shape[0]
    sw_est = float(min(W, H * 16.0 / 9.0))
    ox_est = (W - sw_est) * 0.5
    # 搜索区：居中主战者区（含超进化特写下移及 4:3 窄屏上下扩展范围）
    x0n = int(max(0, ox_est + 0.43 * sw_est))
    x1n = int(min(W, ox_est + 0.78 * sw_est))
    if side == "opp":
        y0n, y1n = 0, int(0.36 * H)
    else:
        y0n, y1n = int(0.55 * H), int(0.94 * H)
    zone = img[y0n:y1n, x0n:x1n]
    if zone.shape[0] <= th or zone.shape[1] <= tw:
        return None
    # 多尺度（采集分辨率可能不同；以 720 基准高度缩放）
    best = (-1.0, 0, 0, tw, th)
    scales = sorted({round(float(s), 3) for s in (sc_base, 1.0)}) if abs(sc_base - 1.0) > 0.02 else [1.0]
    for sc in scales:
        t = tpl if abs(sc - 1.0) < 1e-3 else cv2.resize(tpl, (max(8, int(round(tw * sc))), max(8, int(round(th * sc)))))
        if zone.shape[0] <= t.shape[0] or zone.shape[1] <= t.shape[1]:
            continue
        res = cv2.matchTemplate(zone, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (float(mx), loc[0], loc[1], t.shape[1], t.shape[0])
    if best[0] < 0.30:
        return None
    score, lx, ly, tw2, th2 = best
    x0 = x0n + lx
    y0 = y0n + ly
    return x0, y0, x0 + tw2, y0 + th2


def read_hp_value(proc_rgb: np.ndarray, ocr: OCRDigits, side: str, cfg: dict,
                  allow_static_fallback: bool = True, ctx: Any = None) -> Tuple[Optional[int], dict]:
    """读取主战者体力；优先盾牌模板定位 + 内部 OCR，失败再回退到静态 ROI。

    返回 (hp, info)；info 记录定位来源与 OCR 原始候选，供校准报告使用。
    """
    info: Dict[str, Any] = {"source": None, "score": None, "raw": []}
    loc = locate_hp_shield(proc_rgb, side)
    if loc is not None:
        x0, y0, x1, y1 = loc
        w, h = x1 - x0, y1 - y0
        inner = proc_rgb[y0 + int(0.12 * h): y0 + int(0.86 * h), x0 + int(0.14 * w): x0 + int(0.86 * w)]
        for toks in _ocr_variants(ocr, inner, (4, 5)):
            txt = _text_of(toks)
            nums = _all_ints(toks, 0, 99)
            info["raw"].append({"text": txt, "ints": nums})
            cand = [n for n in nums if 0 <= n <= 99]
            if cand:
                info["source"] = "shield_template"
                info["score"] = loc
                return int(cand[0]), info
    if allow_static_fallback:
        rect = _region(proc_rgb, cfg, f"{side}_hp", ctx=ctx)
        crop = _crop(proc_rgb, rect)
        for sc in (4, 5):
            toks = ocr.recognize_crop(_upscale(crop, sc), upscale=1)
            nums = _all_ints(toks, 0, 99)
            info["raw"].append({"text": _text_of(toks), "ints": nums, "fallback": True})
            if nums:
                info["source"] = "static_roi"
                return int(nums[0]), info
    return None, info


# ---------------------------------------------------------------------------
# ROI 辅助（延迟 import 避免循环）
# ---------------------------------------------------------------------------
def _region(proc_rgb: np.ndarray, cfg: dict, name: str, ctx: Any = None) -> List[float]:
    from . import roi_config as roi
    try:
        return roi.region_rect(cfg, name, ctx=ctx)
    except Exception:
        return list(cfg["regions"].get(name, [0, 0, 0.01, 0.01]))


# ---------------------------------------------------------------------------
# 能量点（PP）
# ---------------------------------------------------------------------------
def _pp_cur_from_tokens(toks: Sequence[dict]) -> Optional[int]:
    for t in toks:
        s = unicodedata.normalize("NFKC", str(t.get("text") or "")).replace(" ", "")
        if not s or "能量" in s or s == "点":
            continue
        for d in re.findall(r"\d+", s):
            if len(d) > 2:
                continue  # 跳过下方 10 颗能量点圆点被误识为 "0000" 的噪点
            v = int(d)
            if 0 <= v <= 10:
                return v
    return None


def _pp_max_from_tokens(toks: Sequence[dict]) -> Optional[int]:
    for t in toks:
        s = unicodedata.normalize("NFKC", str(t.get("text") or "")).replace(" ", "")
        if not s or "能量" in s or s == "点":
            continue
        digits = _ascii_digits(s)
        if not digits or len(digits) > 2:
            continue
        halved = "/" in s or "／" in s
        if halved:
            v = int(digits)
            if 1 <= v <= 10:
                return v
        elif len(digits) == 2 and digits[0] == "1" and s.startswith("1"):
            # 「/7」被误识为「17」：保留末位
            v = int(digits[-1])
            if 1 <= v <= 10:
                return v
        elif 1 <= int(digits) <= 10:
            return int(digits)
    return None


def read_pp_value(proc_rgb: np.ndarray, ocr: OCRDigits, cfg: dict, side: str, ctx: Any = None) -> Tuple[Optional[int], Optional[int], dict]:
    """读取能量点框内的「当前/上限」；先尝试 3x 整框正则，未命中再切左右分框。"""
    info: Dict[str, Any] = {"raw": [], "source": None}
    rect = _region(proc_rgb, cfg, f"{side}_pp", ctx=ctx)
    x, y, w, h = rect
    cur_rect = [x + w * (0.040 / 0.150), y + 0.005 * (h / 0.075), w * (0.060 / 0.150), h * 0.88]
    max_rect = [x + w * (0.090 / 0.150), y + 0.005 * (h / 0.075), w * (0.060 / 0.150), h * 0.88]
    pp: Optional[int] = None
    max_pp: Optional[int] = None

    crop = _crop(proc_rgb, rect)
    for sc in (3, 4):
        toks = ocr.recognize_crop(_upscale(crop, sc), upscale=1)
        joined = _text_of(toks)
        info["raw"].append({"full": joined, "scale": sc})
        norm = unicodedata.normalize("NFKC", joined)
        m = re.search(r"(\d+)\s*/\s*(\d+)", norm)
        if m:
            pp, max_pp = int(m.group(1)), int(m.group(2))
            info["source"] = "full"
            break
    if pp is None or max_pp is None:
        crop_cur = _crop(proc_rgb, cur_rect)
        for sc in (5, 4):
            toks = ocr.recognize_crop(_upscale(crop_cur, sc), upscale=1)
            info["raw"].append({"cur": _text_of(toks)})
            pp_v = _pp_cur_from_tokens(toks)
            if pp_v is not None:
                pp = pp_v
                info["source"] = "split"
                break
        crop_m = _crop(proc_rgb, max_rect)
        for sc in (5, 4):
            toks = ocr.recognize_crop(_upscale(crop_m, sc), upscale=1)
            info["raw"].append({"max": _text_of(toks)})
            mp_v = _pp_max_from_tokens(toks)
            if mp_v is not None:
                max_pp = mp_v
                break
    if pp is not None and max_pp is not None and pp > max_pp:
        # 偶发把「/」当数字：保留合法上限
        pp = min(pp, max_pp)
    if max_pp is not None and not (1 <= max_pp <= 10):
        max_pp = None
    if pp is not None and not (0 <= pp <= 10):
        pp = None
    return pp, max_pp, info


# ---------------------------------------------------------------------------
# 统计条（手牌数 / 牌库数 / 墓地数）
# ---------------------------------------------------------------------------
def _parse_stats_tokens(toks: Sequence[dict], bar: Sequence[float], side: str,
                        proc_w: int, scale: float, is_norm_box: bool = False) -> List[dict]:
    bx, bw = float(bar[0]), float(bar[2])
    min_nx0 = (bx + 0.020 * bw) if side == "opp" else (bx + 0.006 * max(1.0, bw / 0.175))
    dedup_dx = 0.065 * bw
    mapped = []
    for t in toks:
        bx0, _by0, bx1, _by1 = t["box"]
        text = str(t.get("text") or "")
        low = text.lower()
        if "ver" in low or "id" in low:
            continue
        norm_t = unicodedata.normalize("NFKC", text).strip()
        # 墓地图标+数字偶被识成「1 鱼12」，其中前导数字紧贴 CJK+数字 实为图标误认，合为单一末尾数字
        norm_t = re.sub(r"(\d+)\s+([^\d\s]+\d+)", r"\1\2", norm_t)
        parts = [p for p in norm_t.split() if p]
        if not parts:
            continue
        nx0_box = (bx + bx0 * bw) if is_norm_box else (bx + (bx0 / scale) / proc_w)
        nx1_box = (bx + bx1 * bw) if is_norm_box else (bx + (bx1 / scale) / proc_w)
        # 按空白分片；每片内部取最后一段数字（过滤「1鱼12」「4鱼9」等图标误认前缀数字），仍保留「24  9」双数拆分
        groups: List[str] = []
        for p in parts:
            sub_g = re.findall(r"\d+", p)
            if sub_g:
                groups.append(sub_g[-1])
        if not groups:
            continue
        ng = len(groups)
        for gi, digs in enumerate(groups):
            if len(digs) >= 4:
                continue
            frac = gi / float(max(1, ng))
            nx0 = nx0_box + frac * max(0.0, nx1_box - nx0_box)
            if nx0 < min_nx0:
                continue
            nx1 = nx0_box + ((gi + 1) / float(max(1, ng))) * max(0.0, nx1_box - nx0_box)
            mapped.append({"x0": nx0, "x1": nx1, "text": text, "digits": digs,
                           "score": float(t.get("score", 0))})
    mapped.sort(key=lambda m: m["x0"])
    dedup: List[dict] = []
    for m in mapped:
        if dedup and abs(m["x0"] - dedup[-1]["x0"]) < dedup_dx:
            if (m["score"], len(m["digits"])) > (dedup[-1]["score"], len(dedup[-1]["digits"])):
                dedup[-1] = m
            continue
        dedup.append(m)
    return dedup


def read_stats_bar(proc_rgb: np.ndarray, ocr: OCRDigits, cfg: dict, side: str, ctx: Any = None) -> Tuple[Dict[str, Optional[int]], dict]:
    """读取统计条三项数字。返回 ({hand_count, deck_count, graveyard_count}, info)。"""
    info: Dict[str, Any] = {"raw": [], "source": []}
    out: Dict[str, Optional[int]] = {"hand_count": None, "deck_count": None, "graveyard_count": None}
    keys = ("hand_count", "deck_count", "graveyard_count")
    if side == "me":
        bar = _region(proc_rgb, cfg, "me_stats_bar", ctx=ctx)
    else:
        bar = _region(proc_rgb, cfg, "opp_stats_bar", ctx=ctx)
    # 1) 整条 OCR（先跑 5x cubic；命中 3 个数字即短路，否则补跑灰度 CLAHE；opp 失败时向下容错窗口标题栏偏移）
    bars_to_try = [bar]
    if side == "opp":
        sh_r = (ctx.sh / float(ctx.H)) if ctx is not None else 1.0
        bars_to_try.append([bar[0], min(0.92, bar[1] + 0.025 * sh_r), bar[2], min(0.14, bar[3] * 1.45)])
    best_tokens: List[dict] = []
    for bi, b_cur in enumerate(bars_to_try):
        crop_bar = _crop(proc_rgb, b_cur)
        for mode in ("cubic", "gray"):
            toks = ocr.recognize_crop(_upscale(crop_bar, 5), upscale=1) if mode == "cubic" else ocr.recognize_crop(_gray_clahe(crop_bar, 5), upscale=1)
            info["raw"].append({"bar": f"{mode}_{bi}", "tokens": [(t.get("text"), round(float(t.get("score", 0)), 2)) for t in toks]})
            dedup = _parse_stats_tokens(toks, b_cur, side, proc_rgb.shape[1], 5.0, is_norm_box=False)
            if len(dedup) >= 3:
                best_tokens = dedup
                break
        if len(best_tokens) >= 3:
            break
    if len(best_tokens) >= 3:
        for ki, k in enumerate(keys):
            m = best_tokens[ki]
            digs = m["digits"]
            if ki == 0:
                out[k] = int(digs[-1])
            else:
                out[k] = int(digs[-2:]) if len(digs) > 2 else int(digs)
            info["source"].append(("bar", k))
    # 2) 缺失项用单字段子框回退（cubic 4x）
    for ki, k in enumerate(keys):
        if out[k] is not None:
            continue
        rect = _region(proc_rgb, cfg, f"{side}_{k}", ctx=ctx)
        crop = _crop(proc_rgb, rect)
        for sc in (5, 4):
            toks = ocr.recognize_crop(_upscale(crop, sc), upscale=1)
            txt = _text_of(toks)
            info["raw"].append({"sub": k, "scale": sc, "text": txt})
            if "ver" in txt.lower() or "id" in txt.lower():
                continue
            digits = _ascii_digits(txt)
            if digits and len(digits) < 4:
                if k == "hand_count":
                    out[k] = int(digits[-1])
                else:
                    out[k] = int(digits[-2:]) if len(digits) > 2 else int(digits)
                info["source"].append(("sub", k))
                break
    return out, info


def read_hud_batch(proc_rgb: np.ndarray, ocr: OCRDigits, cfg: dict, ctx: Any = None) -> dict:
    """用单次拼图 OCR 批量读取双方体力/PP/统计条与额外能量点，缺失项再按原逻辑单独回退，兼顾速度与 100% 精度。"""
    crops: List[np.ndarray] = []
    hp_locs: Dict[str, Optional[Tuple[int, int, int, int]]] = {}
    for side in ("me", "opp"):
        loc = locate_hp_shield(proc_rgb, side)
        hp_locs[side] = loc
        if loc is not None:
            x0, y0, x1, y1 = loc
            w, h = x1 - x0, y1 - y0
            crops.append(proc_rgb[y0 + int(0.12 * h): y0 + int(0.86 * h), x0 + int(0.14 * w): x0 + int(0.86 * w)])
        else:
            crops.append(_crop(proc_rgb, _region(proc_rgb, cfg, f"{side}_hp", ctx=ctx)))
    for side in ("me", "opp"):
        x, y, w, h = _region(proc_rgb, cfg, f"{side}_pp", ctx=ctx)
        crops.append(_crop(proc_rgb, [x + w * (0.040 / 0.150), y + 0.005 * (h / 0.075), w * (0.060 / 0.150), h * 0.88]))
        crops.append(_crop(proc_rgb, [x + w * (0.090 / 0.150), y + 0.005 * (h / 0.075), w * (0.060 / 0.150), h * 0.88]))
    stats_bars: Dict[str, List[float]] = {}
    for side in ("me", "opp"):
        bar = _region(proc_rgb, cfg, f"{side}_stats_bar", ctx=ctx)
        stats_bars[side] = bar
        crops.append(_crop(proc_rgb, bar))
    extra_crop = _crop(proc_rgb, _region(proc_rgb, cfg, "me_extra_pp", ctx=ctx))
    hsv_ex = cv2.cvtColor(extra_crop, cv2.COLOR_RGB2HSV).astype(np.int32) if extra_crop.size else None
    orange_frac = float(((hsv_ex[:, :, 0] >= 5) & (hsv_ex[:, :, 0] <= 35) & (hsv_ex[:, :, 1] > 110) & (hsv_ex[:, :, 2] > 130)).mean()) if hsv_ex is not None and extra_crop.size else 0.0
    need_extra_ocr = (orange_frac >= 0.06) or (extra_crop.size > 0 and float(extra_crop.std()) >= 18.0)
    if need_extra_ocr:
        crops.append(extra_crop)

    toks_list = ocr.recognize_montage(crops, upscale=4, cols=2, pad=12)
    out: Dict[str, Any] = {"me": {}, "opp": {}, "info": {}, "hp_locs": hp_locs}

    # 1) HP
    for idx_s, side in enumerate(("me", "opp")):
        toks = toks_list[idx_s]
        nums = _all_ints(toks, 0, 99)
        if nums:
            out[side]["hp"] = int(nums[0])
            out["info"][f"{side}_hp"] = {"source": "montage_shield" if hp_locs[side] else "montage_roi",
                                         "raw": [{"text": _text_of(toks), "ints": nums}]}
        else:
            hp, info_hp = read_hp_value(proc_rgb, ocr, side, cfg, ctx=ctx)
            out[side]["hp"] = hp
            out["info"][f"{side}_hp"] = {"source": info_hp.get("source"), "raw": info_hp.get("raw", [])[:2]}

    # 2) PP
    for idx_s, side in enumerate(("me", "opp")):
        t_cur = toks_list[2 + idx_s * 2]
        t_max = toks_list[3 + idx_s * 2]
        pp = _pp_cur_from_tokens(t_cur)
        max_pp = _pp_max_from_tokens(t_max)
        if pp is not None and max_pp is not None and pp > max_pp:
            pp = min(pp, max_pp)
        if pp is not None and max_pp is not None:
            out[side]["pp"] = pp
            out[side]["max_pp"] = max_pp
            out["info"][f"{side}_pp"] = {"source": "montage", "raw": [{"cur": _text_of(t_cur)}, {"max": _text_of(t_max)}]}
        else:
            pp2, max_pp2, info_pp = read_pp_value(proc_rgb, ocr, cfg, side, ctx=ctx)
            out[side]["pp"] = pp2
            out[side]["max_pp"] = max_pp2
            out["info"][f"{side}_pp"] = info_pp

    # 3) Stats bar (hand / deck / graveyard)
    for idx_s, side in enumerate(("me", "opp")):
        toks = toks_list[6 + idx_s]
        bar = stats_bars[side]
        dedup = _parse_stats_tokens(toks, bar, side, proc_rgb.shape[1], 1.0, is_norm_box=True)
        if len(dedup) >= 3:
            keys = ("hand_count", "deck_count", "graveyard_count")
            stats_d: Dict[str, Optional[int]] = {}
            for ki, k in enumerate(keys):
                digs = dedup[ki]["digits"]
                stats_d[k] = int(digs[-1]) if ki == 0 else (int(digs[-2:]) if len(digs) > 2 else int(digs))
            out[side].update(stats_d)
            out["info"][f"{side}_stats"] = {"source": ["montage"], "raw": [[t.get("text") for t in toks]]}
        else:
            stats_d, info_stats = read_stats_bar(proc_rgb, ocr, cfg, side, ctx=ctx)
            out[side].update(stats_d)
            out["info"][f"{side}_stats"] = {"source": info_stats.get("source"), "raw": info_stats.get("raw", [])[:3]}

    # 4) Extra PP
    if not need_extra_ocr:
        out["extra_pp"] = (False, None, {"orange_frac": round(orange_frac, 3), "raw": []})
    else:
        t_ex = toks_list[8]
        joined = _text_of(t_ex)
        present = ("能量点+1" in joined) or ("能量点" in joined and "回合后" in joined) or (orange_frac > 0.35)
        avail: Optional[bool] = None
        if present:
            if "回合后" in joined or "再次使用" in joined or "再次使用" in joined.replace(" ", ""):
                avail = False
            elif "能量点+1" in joined or "能量点" in joined or orange_frac > 0.35:
                avail = True
        if present and avail is not None:
            out["extra_pp"] = (True, avail, {"orange_frac": round(orange_frac, 3), "raw": [{"montage": joined}]})
        else:
            out["extra_pp"] = read_extra_pp(proc_rgb, ocr, cfg, ctx=ctx)
    return out


# ---------------------------------------------------------------------------
# 进化点 / 超进化点（菱形亮点计数）
# ---------------------------------------------------------------------------
def read_orb_points(proc_rgb: np.ndarray, cfg: dict, ctx: Any = None,
                    hp_locs: Optional[Dict[str, Optional[Tuple[int, int, int, int]]]] = None) -> Tuple[Dict[str, Dict[str, int]], dict]:
    """读取双方 EP / SEP 剩余点数（已解禁时统计亮起的菱形数量，未解禁全灭=0）。"""
    H, W = proc_rgb.shape[:2]
    p = cfg.get("orb_pips") or {}
    y_r = float(p.get("y", 0.72))
    lx, rx = float(p.get("lx", 0.40)), float(p.get("rx", 0.62))
    hw, hh = float(p.get("half_w", 0.035)), float(p.get("half_h", 0.05))
    vivid_s, vivid_v = float(p.get("vivid_s", 130)), float(p.get("vivid_v", 150))
    vivid_min = float(p.get("vivid_min", 0.15))
    res: Dict[str, Dict[str, int]] = {"me": {}, "opp": {}}
    detail: Dict[str, Any] = {}
    for side in ("me", "opp"):
        loc = (hp_locs or {}).get(side)
        for field, reg in (("evo", "evo"), ("super_evo", "super_evo")):
            rect = _region(proc_rgb, cfg, f"{side}_{reg}", ctx=ctx)
            # 4:3 等竖向扩高窗口下，若检测到真实盾牌偏离 safe_box，同步校准进化球纵坐标，避免背景光干扰
            if ctx is not None and ctx.oy > 20 and loc is not None:
                sy0_norm = loc[1] / float(H)
                sh_r = ctx.sh / float(H)
                if side == "opp" and abs(sy0_norm - rect[1]) > 0.08:
                    rect = [rect[0], max(0.0, sy0_norm + 0.055 * sh_r), rect[2], rect[3]]
                elif side == "me" and abs(sy0_norm - rect[1]) > 0.12:
                    rect = [rect[0], min(1.0 - rect[3], max(0.0, sy0_norm - 0.08 * sh_r)), rect[2], rect[3]]
            x, y, w, h = rect
            crop = _crop(proc_rgb, rect)
            ch, cw = crop.shape[:2]
            if ch < 8 or cw < 8:
                res[side][field] = 0
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
            lit = 0
            fracs = []
            for rx_pos in (lx, rx):
                px0 = int(max(0, (rx_pos - hw) * cw))
                px1 = int(min(cw, (rx_pos + hw) * cw))
                py0 = int(max(0, (y_r - hh) * ch))
                py1 = int(min(ch, (y_r + hh) * ch))
                cell = hsv[py0:py1, px0:px1]
                if cell.size == 0:
                    fracs.append(0.0)
                    continue
                mask = (cell[:, :, 1] > vivid_s) & (cell[:, :, 2] > vivid_v)
                frac = float(mask.mean())
                fracs.append(round(frac, 3))
                if frac > vivid_min:
                    lit += 1
            res[side][field] = int(lit)
            detail[f"{side}_{field}"] = fracs
    detail["pips"] = res
    return res, detail


# ---------------------------------------------------------------------------
# 额外能量点 / 结束回合
# ---------------------------------------------------------------------------
def read_extra_pp(proc_rgb: np.ndarray, ocr: OCRDigits, cfg: dict, ctx: Any = None) -> Tuple[Optional[bool], Optional[bool], dict]:
    """检测后手专属橙色「能量点+1」按钮。

    返回 (present, available, info)：
      present=False → 先手玩家（无额外能量点按钮）；True → 后手；
      available：按钮文字含「回合后可再次使用」=False，否则 True。
    """
    info: Dict[str, Any] = {"raw": []}
    rect = _region(proc_rgb, cfg, "me_extra_pp", ctx=ctx)
    crop = _crop(proc_rgb, rect)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    orange_frac = float(((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 35) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 130)).mean()) if crop.size else 0.0
    info["orange_frac"] = round(orange_frac, 3)
    if orange_frac < 0.06:
        # 按钮区几乎无橙色，无需 OCR（仍走合成测试的文本兜底仅当文字区域非纯背景？合成测试画灰色「能量点+1」无橙色，仅在极暗背景才需要）
        # 仅当像素方差很小（纯背景）时跳过；有文字轮廓时照常 OCR
        if crop.size == 0 or float(crop.std()) < 18.0:
            return False, None, info
    texts = []
    available: Optional[bool] = None
    present = orange_frac > 0.35
    for sc in (3, 2):
        try:
            toks = ocr.recognize_crop(_upscale(crop, sc), upscale=1)
        except Exception:
            toks = []
        txt = _text_of(toks)
        texts.append(txt)
        info["raw"].append({"scale": sc, "text": txt})
        joined = " ".join(texts)
        present = ("能量点+1" in joined) or ("能量点" in joined and "回合后" in joined) or (orange_frac > 0.35)
        if not present:
            continue
        if "回合后" in joined or "再次使用" in joined or "再次使用" in joined.replace(" ", ""):
            available = False
            break
        if "能量点+1" in joined:
            available = True
            break
    if not present:
        return False, None, info
    if available is None and ("能量点" in " ".join(texts) or orange_frac > 0.35):
        available = True
    return True, available, info


def read_end_turn_state(proc_rgb: np.ndarray, ocr: OCRDigits, cfg: dict, ctx: Any = None) -> Tuple[Optional[bool], dict]:
    """判断是否我方回合：结束回合圆钮区域出现「结束 / 回合」或亮蓝圆心 → True；否则 False/None。"""
    info: Dict[str, Any] = {"raw": []}
    rect = _region(proc_rgb, cfg, "end_turn", ctx=ctx)
    crop = _crop(proc_rgb, rect)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.int32)
    blue = float(((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 130) & (hsv[:, :, 2] > 150)).mean()) if crop.size else 0.0
    info["blue_frac"] = round(blue, 3)
    if blue > 0.20:
        return True, info
    texts = []
    for sc in (2,):
        try:
            toks = ocr.recognize_crop(_upscale(crop, sc), upscale=1)
        except Exception:
            toks = []
        t = _text_of(toks)
        texts.append(t)
        info["raw"].append(t)
    joined = " ".join(texts)
    if "结束" in joined or "回合" in joined:
        return True, info
    return None, info


# ---------------------------------------------------------------------------
# 卡名模糊匹配 / 手牌 OCR / 换牌界面
# ---------------------------------------------------------------------------
def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or ""))
    return re.sub(r"[\s·・《》〈〉()（）\-—…\.\*,，。:：;/]", "", s)


def card_name_index() -> List[Tuple[int, str, str]]:
    global _NAME_INDEX_CACHE
    if _NAME_INDEX_CACHE is None:
        import advisor
        rows = []
        for cid, meta in advisor.CARD_META.items():
            nm = str(meta.get("name") or "")
            rows.append((int(cid), nm, _norm_name(nm)))
        _NAME_INDEX_CACHE = rows
    return _NAME_INDEX_CACHE


def fuzzy_match_card(
    text: str,
    candidate_ids: Optional[Sequence[int]] = None,
    topk: int = 3,
    priority_ids: Optional[Sequence[int]] = None,
) -> List[dict]:
    """模糊匹配 OCR 卡名到卡表（中文/全角归一化 + 最长公共子序列 + 前缀/包含加权 + 卡组先验加权）。"""
    t = _norm_name(text)
    if len(t) < 2:
        return []
    rows = card_name_index()
    if candidate_ids:
        cs = {int(x) for x in candidate_ids}
        sub = [r for r in rows if r[0] in cs]
        if sub:
            rows = sub
    pset = {int(x) for x in priority_ids} if priority_ids else set()
    out = []
    for cid, nm, n2 in rows:
        if not n2:
            continue
        r = difflib.SequenceMatcher(None, t, n2).ratio()
        # 截断前缀专用加权：7-9 张手牌叠加时只露出左半段 2-5 个汉字，按等长前缀比较避免被长卡名分母拉低
        if len(t) <= 6 and len(n2) > len(t) + 1:
            head_n2 = n2[: min(len(n2), len(t) + 1)]
            r_head = difflib.SequenceMatcher(None, t, head_n2).ratio()
            r = max(r, 0.96 * r_head)
        if "·" in nm:
            head = _norm_name(nm.split("·", 1)[0])
            if head and len(t) <= len(head) + 1:
                rh = difflib.SequenceMatcher(None, t, head).ratio()
                r = max(r, 0.92 * rh)
        m = 0
        for a, b in zip(t, n2):
            if a == b:
                m += 1
            else:
                break
        prefix = m / max(1, min(len(t), len(n2)))
        pw = 0.22 if len(t) <= 5 else 0.15
        contain = 0.5 if (len(t) >= 3 and (t in n2 or n2 in t)) else 0.0
        prio = 0.08 if cid in pset else 0.0
        score = r + pw * prefix + 0.12 * contain + prio
        out.append((score, cid, nm))
    out.sort(key=lambda x: (-x[0], x[1]))
    res = []
    for sc, cid, nm in out[: max(1, topk)]:
        res.append({
            "card_id": int(cid),
            "name": nm,
            "score": round(float(sc), 3),
            "confidence": round(float(max(0.0, min(1.0, (sc - 0.25) / 0.65))), 3),
        })
    return res


def _detect_hand_cost_orbs(crop_rgb: np.ndarray, sh: float) -> List[dict]:
    """在 hand_strip 区域按亮度+绿色连通域提取各手牌左上角费用圆球（从左到右）。"""
    if crop_rgb is None or crop_rgb.size == 0:
        return []
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    green = ((hsv[:, :, 0] >= 34) & (hsv[:, :, 0] <= 84) & (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 95)).astype(np.uint8)
    num, _lbl, stats, cents = cv2.connectedComponentsWithStats(green)
    min_sz = max(14, int(round(0.025 * sh)))
    max_sz = max(min_sz + 10, int(round(0.068 * sh)))
    min_area = max(150, int(round(0.00035 * sh * sh)))
    orbs: List[dict] = []
    for i in range(1, num):
        ox, oy, ow, oh, area = (int(v) for v in stats[i])
        fill = area / float(max(1, ow * oh))
        ratio = ow / float(max(1, oh))
        if min_sz <= ow <= max_sz and min_sz <= oh <= max_sz and area >= min_area and 0.76 <= ratio <= 1.30 and fill >= 0.50:
            orbs.append({
                "ox": ox, "oy": oy, "ow": ow, "oh": oh,
                "cx": float(cents[i][0]), "cy": float(cents[i][1]),
            })
    orbs.sort(key=lambda o: o["ox"])
    if orbs:
        med_ow = float(np.median([o["ow"] for o in orbs]))
        med_cy = float(np.median([o["cy"] for o in orbs]))
        orbs = [o for o in orbs if 0.68 * med_ow <= o["ow"] <= 1.42 * med_ow and abs(o["cy"] - med_cy) <= 0.11 * sh]
    return orbs


def read_hand_cards(proc_rgb: np.ndarray, ocr: OCRDigits, cfg: dict,
                    candidate_ids: Optional[Sequence[int]] = None,
                    hand_count: Optional[int] = None,
                    priority_ids: Optional[Sequence[int]] = None,
                    ctx: Any = None,
                    card_meta_map: Optional[Dict[int, dict]] = None) -> Tuple[List[int], List[dict], dict]:
    """底部手牌费用球锚定 + 名称条紧凑 OCR + 卡名模糊匹配（从左到右）。

    返回 (hand_ids, per_card_matches, info)。
    """
    info: Dict[str, Any] = {"raw": [], "tokens": [], "orbs": 0}
    if hand_count is not None and int(hand_count) == 0:
        info["expected_hand_count"] = 0
        info["matched_count"] = 0
        return [], [], info
    rect = _region(proc_rgb, cfg, "hand_strip", ctx=ctx)
    crop = _crop(proc_rgb, rect)
    hocr = cfg.get("hand_ocr") or {}
    sc = min(2, max(1, int(hocr.get("upscale", 2))))
    rx_rect, ry = float(rect[0]), float(rect[1])
    if ctx is not None:
        hx, hy, hw, hh = rect
        ymin = hy + 0.10 * hh
        ymax = hy + 0.80 * hh
        xmin = hx
        xmax = hx + hw
        dedup_x = 0.03 * (ctx.sw / float(ctx.W))
        sh_px = float(ctx.sh)
        sw_px = float(ctx.sw)
    else:
        ymin = float(hocr.get("y_min", 0.765))
        ymax = float(hocr.get("y_max", 0.930))
        xmin = float(hocr.get("x_min", 0.10))
        xmax = float(hocr.get("x_max", 0.995))
        dedup_x = 0.03
        sh_px = float(proc_rgb.shape[0])
        sw_px = float(proc_rgb.shape[1])
    H, W = proc_rgb.shape[:2]
    ch_crop, cw_crop = crop.shape[:2]

    # 1) 绿色费用球锚定 + 10ms 批量费用数字直读
    orbs = _detect_hand_cost_orbs(crop, sh_px) if (cw_crop >= 40 and ch_crop >= 40) else []
    info["orbs"] = len(orbs)
    if orbs:
        orb_crops = [crop[o["oy"]:o["oy"] + o["oh"], o["ox"]:o["ox"] + o["ow"]] for o in orbs]
        rec_costs = ocr.recognize_text_batch(orb_crops, target_h=48)
        for o, (txt_c, sc_c) in zip(orbs, rec_costs):
            digs = _ascii_digits(txt_c)
            val = int(digs) if (digs and len(digs) <= 2 and sc_c >= 0.20) else None
            o["cost"] = val if (val is not None and 0 <= val <= 15) else None
            o["cost_score"] = round(float(sc_c), 3)
            o["x_norm"] = rx_rect + o["cx"] / float(W)
            o["nx0_norm"] = rx_rect + (o["ox"] + 0.75 * o["ow"]) / float(W)

    # 若检测到费用球，仅裁包含费用球与卡名条的紧凑横条，避开底部攻防数字
    y_band_off = 0
    work_crop = crop
    if len(orbs) >= 2:
        yb0 = max(0, min(o["oy"] for o in orbs) - 10)
        yb1 = min(ch_crop, max(o["oy"] + o["oh"] for o in orbs) + 8)
        if yb1 - yb0 >= 24:
            work_crop = crop[yb0:yb1, :]
            y_band_off = yb0

    def _extract_names(toks_in: Sequence[dict], x_off_px: int = 0, y_off_px: int = 0) -> Tuple[List[dict], List[dict]]:
        raw_toks, out_names = [], []
        for t in toks_in:
            try:
                bx0, by0, bx1, by1 = t["box"]
                nx0 = rx_rect + ((bx0 + x_off_px) / sc) / W
                nx1 = rx_rect + ((bx1 + x_off_px) / sc) / W
                cy = ry + (y_band_off + ((by0 + by1) / 2.0 + y_off_px) / sc) / H
            except Exception:
                continue
            text = str(t.get("text") or "").strip()
            raw_toks.append({"text": text, "x": round((nx0 + nx1) / 2, 4), "y": round(cy, 4), "score": t.get("score")})
            if len(_ascii_digits(text)) >= len(text.replace(" ", "")):
                continue
            cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
            if cjk < 2:
                continue
            if any(w in text for w in HAND_HUD_WORDS):
                continue
            if not (ymin <= cy <= ymax and xmin <= nx0 <= xmax):
                continue
            out_names.append({"text": text, "nx0": nx0, "x": (nx0 + nx1) / 2.0, "y": cy, "ocr_score": float(t.get("score") or 0)})
        out_names.sort(key=lambda d: d["x"])
        dedup_n = []
        for n in out_names:
            if dedup_n and abs(n["x"] - dedup_n[-1]["x"]) < dedup_x:
                if n["ocr_score"] > dedup_n[-1]["ocr_score"]:
                    dedup_n[-1] = n
                continue
            dedup_n.append(n)
        return raw_toks, dedup_n

    best_toks_info: List[dict] = []
    dedup: List[dict] = []
    wc_h, wc_w = work_crop.shape[:2]
    scaled_w, scaled_h = wc_w * sc, wc_h * sc
    split_chunks = 3 if (scaled_w > 2400 and wc_w >= 80) else (2 if (scaled_w / max(1, scaled_h) > 5.0 or scaled_w > 1700) and wc_w >= 40 else 1)

    for mode in ("cubic", "gray"):
        # 取消无条件双跑 gray：仅第一遍不足 2 张有效名且实际手牌 >= 2 时才兜底
        if mode == "gray" and not (len(dedup) < 2 and (hand_count is None or int(hand_count) >= 2)):
            break
        try:
            base_in = _upscale(work_crop, sc) if mode == "cubic" else _gray_clahe(work_crop, sc)
            bh, bw = base_in.shape[:2]
            if split_chunks == 1:
                toks = ocr.recognize_crop(base_in, upscale=1)
                raw_t, cur_names = _extract_names(toks)
            elif split_chunks == 2:
                half_w = int(0.56 * bw)
                pad_h = 20
                right_start = max(0, bw - half_w)
                bot_pad = max(16, 360 - (2 * bh + pad_h))
                stack = np.vstack([
                    base_in[:, :half_w],
                    np.zeros((pad_h, half_w, 3), dtype=np.uint8),
                    base_in[:, right_start:],
                    np.zeros((bot_pad, half_w, 3), dtype=np.uint8),
                ])
                toks = ocr.recognize_crop(stack, upscale=1)
                top_toks = [t for t in toks if (t["box"][1] + t["box"][3]) * 0.5 < bh + pad_h * 0.5]
                bot_toks = [t for t in toks if (t["box"][1] + t["box"][3]) * 0.5 >= bh + pad_h * 0.5]
                raw1, n1 = _extract_names(top_toks, x_off_px=0, y_off_px=0)
                raw2, n2 = _extract_names(bot_toks, x_off_px=right_start, y_off_px=-(bh + pad_h))
                raw_t = raw1 + raw2
                merged = sorted(n1 + n2, key=lambda d: d["x"])
                cur_names = []
                for n in merged:
                    if cur_names and abs(n["x"] - cur_names[-1]["x"]) < dedup_x:
                        if n["ocr_score"] > cur_names[-1]["ocr_score"]:
                            cur_names[-1] = n
                        continue
                    cur_names.append(n)
            else:
                chunk_w = int(0.42 * bw)
                step_x = max(1, (bw - chunk_w) // 2)
                starts = [0, step_x, max(0, bw - chunk_w)]
                pad_h = 20
                bot_pad = max(16, 380 - (3 * bh + 2 * pad_h))
                stack = np.vstack([
                    base_in[:, starts[0]:starts[0] + chunk_w],
                    np.zeros((pad_h, chunk_w, 3), dtype=np.uint8),
                    base_in[:, starts[1]:starts[1] + chunk_w],
                    np.zeros((pad_h, chunk_w, 3), dtype=np.uint8),
                    base_in[:, starts[2]:starts[2] + chunk_w],
                    np.zeros((bot_pad, chunk_w, 3), dtype=np.uint8),
                ])
                toks = ocr.recognize_crop(stack, upscale=1)
                raw_t = []
                merged = []
                for ci, sx in enumerate(starts):
                    y_base = ci * (bh + pad_h)
                    sub_toks = [t for t in toks if y_base - pad_h * 0.5 <= (t["box"][1] + t["box"][3]) * 0.5 < y_base + bh + pad_h * 0.5]
                    r_sub, n_sub = _extract_names(sub_toks, x_off_px=sx, y_off_px=-y_base)
                    raw_t.extend(r_sub)
                    merged.extend(n_sub)
                merged.sort(key=lambda d: d["x"])
                cur_names = []
                for n in merged:
                    if cur_names and abs(n["x"] - cur_names[-1]["x"]) < dedup_x:
                        if n["ocr_score"] > cur_names[-1]["ocr_score"]:
                            cur_names[-1] = n
                        continue
                    cur_names.append(n)
        except Exception:
            toks = []
            raw_t, cur_names = [], []
        info["raw"].append({"mode": mode, "n": len(toks)})
        if len(cur_names) > len(dedup) or (not best_toks_info and raw_t):
            best_toks_info = raw_t
            dedup = cur_names

    # 2) 将识别出的卡名绑定到费用球锚点，并对未命中名称条的费用球补做局部卡名识别
    orb_matches: Dict[int, dict] = {}
    unpaired_names: List[dict] = []
    if orbs:
        for n in dedup:
            # 卡名始终紧贴在所属费用球右方
            cands_o = [
                (abs(n["nx0"] - o["nx0_norm"]), oi)
                for oi, o in enumerate(orbs)
                if o["x_norm"] - 0.015 * (sw_px / W) <= n["nx0"]
            ]
            best_o = min(cands_o, key=lambda z: z[0]) if cands_o else None
            if best_o and best_o[0] < 0.075 * (sw_px / W):
                oi = best_o[1]
                prev = orb_matches.get(oi)
                if prev is None or n["ocr_score"] > prev["ocr_score"]:
                    orb_matches[oi] = n
            else:
                unpaired_names.append(n)

        missing_indices = [oi for oi in range(len(orbs)) if oi not in orb_matches]
        if missing_indices:
            local_crops = []
            for oi in missing_indices:
                o = orbs[oi]
                ox, oy, ow, oh = o["ox"], o["oy"], o["ow"], o["oh"]
                nx0 = ox + int(0.88 * ow)
                dx_next = (orbs[oi + 1]["ox"] - ox) if oi + 1 < len(orbs) else int(4.4 * ow)
                nx1 = min(cw_crop, ox + max(int(2.2 * ow), int(dx_next * 0.96)))
                ny0 = max(0, oy + int(0.05 * oh))
                ny1 = min(ch_crop, oy + int(0.85 * oh))
                local_crops.append(crop[ny0:ny1, nx0:nx1])
            local_res = ocr.recognize_text_batch(local_crops, target_h=48)
            for oi, (ltxt, lsc) in zip(missing_indices, local_res):
                cjk = sum(1 for ch in ltxt if "\u4e00" <= ch <= "\u9fff")
                if cjk >= 2 and not any(w in ltxt for w in HAND_HUD_WORDS):
                    o = orbs[oi]
                    orb_matches[oi] = {
                        "text": ltxt,
                        "nx0": o["nx0_norm"],
                        "x": o["x_norm"] + 0.03 * (sw_px / W),
                        "y": ry + o["cy"] / float(H),
                        "ocr_score": float(lsc),
                    }

    # 汇总有序槽位（费用球锚定优先；若无费用球则按横条检测顺序）
    slot_entries: List[Tuple[Optional[dict], dict]] = []
    if orbs and len(orb_matches) >= max(1, len(orbs) - 1):
        for oi, o in enumerate(orbs):
            nm = orb_matches.get(oi)
            if nm is not None:
                slot_entries.append((o, nm))
        # 仅当已绑定槽位数不足实际 hand_count / 球数时，才补入距离足够远的孤立文本，避免切块残片造出幽灵手牌
        cap_n = int(hand_count) if hand_count is not None else len(orbs)
        if len(slot_entries) < cap_n:
            for n in unpaired_names:
                if len(slot_entries) >= cap_n:
                    break
                if not any(abs(n["x"] - ex[1]["x"]) < max(dedup_x, 0.055 * (sw_px / W)) for ex in slot_entries):
                    slot_entries.append((None, n))
        slot_entries.sort(key=lambda z: z[1]["x"])
    else:
        for n in dedup:
            bound = None
            for oi, m_n in orb_matches.items():
                if m_n is n:
                    bound = orbs[oi]
                    break
            slot_entries.append((bound, n))

    # lazy import card_meta if not passed explicitly
    meta_map = card_meta_map
    if meta_map is None:
        try:
            import advisor
            meta_map = advisor.CARD_META
        except Exception:
            meta_map = {}

    info["tokens"] = best_toks_info
    hand_ids: List[int] = []
    per_card: List[dict] = []
    for oi_idx, (orb_info, n) in enumerate(slot_entries):
        slot_cost = orb_info.get("cost") if orb_info else None
        cand_pool = list(candidate_ids) if candidate_ids else None
        used_cands = cand_pool
        if slot_cost is not None and cand_pool and meta_map:
            cost_cands = [cid for cid in cand_pool if int((meta_map.get(int(cid)) or {}).get("cost", -1)) == int(slot_cost)]
            if cost_cands:
                used_cands = cost_cands
        matches = fuzzy_match_card(n["text"], candidate_ids=used_cands, topk=3, priority_ids=priority_ids)
        # 减费兜底通道：同费池最高分过低时放宽回全候选池重搜
        if used_cands is not cand_pool and (not matches or matches[0]["score"] < 0.45):
            full_matches = fuzzy_match_card(n["text"], candidate_ids=cand_pool, topk=3, priority_ids=priority_ids)
            if full_matches and (not matches or full_matches[0]["score"] > matches[0]["score"] + 0.08):
                matches = full_matches
                used_cands = cand_pool
        if not matches:
            continue
        top = matches[0]
        art_rect = None
        if orb_info is not None:
            ax0 = rx_rect + max(0, orb_info["ox"] + int(0.10 * orb_info["ow"])) / float(W)
            aw = min(0.080 * (sw_px / W), max(0.042 * (sw_px / W), 3.0 * orb_info["ow"] / float(W)))
            ax1 = min(1.0, ax0 + aw)
            ay0 = ry + max(0, orb_info["oy"] + int(0.15 * orb_info["oh"])) / float(H)
            ay1 = min(1.0, ay0 + 0.145 * (sh_px / H))
            art_rect = [round(ax0, 5), round(ay0, 5), round(ax1 - ax0, 5), round(ay1 - ay0, 5)]
        hand_ids.append(int(top["card_id"]))
        per_card.append({
            "x": round(n["x"], 4),
            "y": round(n["y"], 4),
            "ocr_text": n["text"],
            "ocr_score": round(n["ocr_score"], 3),
            "orb_cost": slot_cost,
            "art_rect": art_rect,
            "used_cands": used_cands if (used_cands and len(used_cands) <= 20) else None,
            "card_id": top["card_id"],
            "name": top["name"],
            "score": top["score"],
            "confidence": top["confidence"],
            "alternatives": matches,
        })
    if hand_count is not None:
        info["expected_hand_count"] = int(hand_count)
    info["matched_count"] = len(hand_ids)
    return hand_ids, per_card, info


def detect_mulligan(ocr_tokens: Sequence[dict]) -> bool:
    """根据全帧 OCR 文本判断是否处于换牌（mulligan）界面。"""
    joined = " ".join(str(t.get("text") or "") for t in ocr_tokens)
    if "重新抽牌" in joined or "请将想要交换" in joined:
        return True
    hits = sum(1 for k in MULLIGAN_CUES if k in joined)
    return hits >= 2 or ("交换" in joined and "保留" in joined)


CLASS_NAME_7: Dict[int, str] = {
    1: "精灵", 2: "皇家护卫", 3: "巫师", 4: "龙族", 5: "梦魇", 6: "主教", 7: "超越者",
}

CLASS_OCR_ALIASES: Tuple[Tuple[int, Tuple[str, ...]], ...] = (
    (1, ("精灵", "精录", "妖精", "精靈")),
    (2, ("皇家护卫", "皇家", "皇室", "皇家護衛")),
    (3, ("巫师", "巫币", "法师", "巫師")),
    (4, ("龙族", "龍族")),
    (5, ("梦魇", "梦魔", "梦靥", "梦鹰", "梦魘", "夢魘", "死灵", "吸血鬼")),
    (6, ("主教", "主数", "主较")),
    (7, ("超越者", "超越", "超脱", "复仇者", "復仇者")),
)


def match_class_name(text: str) -> Optional[int]:
    """将 OCR 职业名文本（含常见形近字，如 梦魇→梦魔）映射为职业 ID 1..7。"""
    t = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not t or len(t) > 10:
        return None
    if t in ("龙", "龍") and len(t) <= 2:
        return 4
    for cid, kws in CLASS_OCR_ALIASES:
        for kw in kws:
            if kw in t:
                return cid
    return None


def detect_match_intro(ocr_tokens: Sequence[dict], ctx: Any = None) -> Optional[dict]:
    """识别开场对阵双方职业铭牌页面（左=我方，右=对手），兼容 16:9 / 21:9 / 4:3。"""
    if not ocr_tokens or detect_mulligan(ocr_tokens):
        return None
    joined = " ".join(str(t.get("text") or "") for t in ocr_tokens)
    if any(k in joined for k in ("结束", "能量点", "回合后可再次使用")):
        return None

    W = float(ctx.W) if ctx is not None else 1.0
    H = float(ctx.H) if ctx is not None else 1.0
    ox = float(ctx.ox) if ctx is not None else 0.0
    oy = float(ctx.oy) if ctx is not None else 0.0
    sw = float(ctx.sw) if ctx is not None else 1.0
    sh = float(ctx.sh) if ctx is not None else 1.0

    mapped: List[dict] = []
    for t in ocr_tokens:
        bx = t.get("box")
        if not bx or len(bx) < 4:
            continue
        cx = (bx[0] + bx[2]) * 0.5
        cy = (bx[1] + bx[3]) * 0.5
        sx = (cx * W - ox) / max(1e-6, sw) if ctx is not None else cx
        sy = (cy * H - oy) / max(1e-6, sh) if ctx is not None else cy
        txt = str(t.get("text") or "").strip()
        sc = float(t.get("score") or 0.0)
        mapped.append({
            "text": txt, "score": sc, "box": list(bx),
            "sx": sx, "sy": sy,
            "cid": match_class_name(txt),
        })

    left_cands = [
        m for m in mapped
        if m["cid"] in CLASS_NAME_7 and (-0.15 <= m["sx"] <= 0.42) and (0.55 <= m["sy"] <= 0.78)
    ]
    right_cands = [
        m for m in mapped
        if m["cid"] in CLASS_NAME_7 and (0.58 <= m["sx"] <= 1.15) and (0.55 <= m["sy"] <= 0.78)
    ]
    if not left_cands or not right_cands:
        return None

    left = max(left_cands, key=lambda m: m["score"])
    right = max(right_cands, key=lambda m: m["score"])
    if abs(left["sy"] - right["sy"]) >= 0.08:
        return None

    def _pick_leader(anchor: dict) -> str:
        lo_y = anchor["sy"] + 0.02
        hi_y = anchor["sy"] + 0.12
        subs = [
            m for m in mapped
            if m is not anchor and lo_y <= m["sy"] <= hi_y
            and abs(m["sx"] - anchor["sx"]) <= 0.22
            and not match_class_name(m["text"])
            and "ver" not in m["text"].lower() and "id " not in m["text"].lower()
            and m["text"]
        ]
        if not subs:
            return ""
        subs.sort(key=lambda m: (abs(m["sy"] - (anchor["sy"] + 0.045)), abs(m["sx"] - anchor["sx"]), -m["score"]))
        return subs[0]["text"]

    my_cid = int(left["cid"])
    opp_cid = int(right["cid"])
    my_name = CLASS_NAME_7[my_cid]
    opp_name = CLASS_NAME_7[opp_cid]
    my_leader = _pick_leader(left)
    opp_leader = _pick_leader(right)
    return {
        "phase": "match_intro",
        "my_class_id": my_cid,
        "my_class_name": my_name,
        "opp_class_id": opp_cid,
        "opp_class_name": opp_name,
        "my_leader": my_leader,
        "opp_leader": opp_leader,
        "my_box": [max(0.0, left["box"][0] - 0.015), max(0.0, left["box"][1] - 0.01),
                   min(1.0, left["box"][2] - left["box"][0] + 0.03), min(1.0, left["box"][3] - left["box"][1] + 0.06)],
        "opp_box": [max(0.0, right["box"][0] - 0.015), max(0.0, right["box"][1] - 0.01),
                    min(1.0, right["box"][2] - right["box"][0] + 0.03), min(1.0, right["box"][3] - right["box"][1] + 0.06)],
        "hint": f"开场对阵：我方「{my_name}」 vs 对手「{opp_name}」，已自动切换对手职业",
    }


def read_mulligan(proc_rgb: np.ndarray, ocr: OCRDigits, ocr_tokens: Sequence[dict],
                  cfg: dict, priority_ids: Optional[Sequence[int]] = None) -> dict:
    """换牌界面：提取 4 张起手牌名称（OCR 名称条 + 模糊匹配），以及先/后手。

    返回 {"phase": "mulligan", "cards": [...], "first": 0/1/None, "hint": "..."}。
    """
    out: Dict[str, Any] = {"phase": "mulligan", "cards": [], "first": None, "tokens": []}
    joined = " ".join(str(t.get("text") or "") for t in ocr_tokens)
    if "后手" in joined:
        out["first"] = 1
    elif "先手" in joined:
        out["first"] = 0
    # 收集文字 token，按 y 行再按 x 排序；过滤说明性文字，仅保留卡名候选
    ignore = ("交换", "保留", "决定", "对手", "正在选择", "请将", "您的行动", "行动顺序", "先手", "后手", "拖动", "上方")
    cand = []
    for t in ocr_tokens:
        txt = str(t.get("text") or "").strip()
        if not txt or any(k in txt for k in ignore):
            continue
        cjk = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
        if cjk < 2:
            continue
        b = t.get("box") or [0, 0, 0, 0]
        # box 为归一化坐标
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        # 名称条位于上下两排卡牌内部；限制区域，排除 HUD 文字
        if 0.05 <= cy <= 0.92 and 0.08 <= cx <= 0.95:
            cand.append({"text": txt, "x": cx, "y": cy, "score": t.get("score", 0)})
    # 同一张卡可能有重复 token（如名称+说明），按空间聚类：x 差 <0.04 且 y 差 <0.03 合并保留最长
    cand.sort(key=lambda d: (round(d["y"] / 0.05), d["x"]))
    clusters: List[dict] = []
    for c in cand:
        hit = None
        for cl in clusters:
            if abs(cl["x"] - c["x"]) < 0.05 and abs(cl["y"] - c["y"]) < 0.04:
                hit = cl
                break
        if hit is None:
            clusters.append(dict(c))
        else:
            if len(c["text"]) > len(hit["text"]):
                hit.update(c)
    clusters.sort(key=lambda d: (round(d["y"] / 0.2), d["x"]))
    cards = []
    for cl in clusters[:4]:
        ms = fuzzy_match_card(cl["text"], topk=3, priority_ids=priority_ids)
        if ms:
            cards.append({
                "ocr_text": cl["text"],
                "x": round(cl["x"], 4),
                "y": round(cl["y"], 4),
                "card_id": ms[0]["card_id"],
                "name": ms[0]["name"],
                "score": ms[0]["score"],
                "confidence": ms[0]["confidence"],
                "alternatives": ms,
            })
    out["cards"] = cards
    out["hint"] = f"当前处于起手换牌阶段（已识别 {len(cards)} 张起手牌）"
    return out


def enforce_hand_deck_limits(
    hand_items: List[dict],
    deck_list: Optional[Sequence[int]],
    meta_map: Optional[Dict[int, dict]] = None,
) -> List[dict]:
    """40 张卡组张数上限约束：同一可收集卡在手牌的出现数不能超过卡组携带上限。

    保留高置信度前 N 个槽位；溢出低置信槽位按 alternatives 顺延替换为首个合法且未超上限的候选。
    """
    if not hand_items or not deck_list:
        return hand_items
    if meta_map is None:
        try:
            import advisor
            meta_map = advisor.CARD_META
        except Exception:
            meta_map = {}
    deck_counts: Dict[int, int] = {}
    total_coll = 0
    for c in deck_list:
        try:
            cid = int(c)
        except Exception:
            continue
        m = meta_map.get(cid)
        if m and not m.get("is_token"):
            deck_counts[cid] = deck_counts.get(cid, 0) + 1
            total_coll += 1
    if total_coll < 30:
        return hand_items

    # 仅约束可收集非衍生物主卡（衍生物允许不受 40 张携带表限制）
    cur_counts: Dict[int, int] = {}
    by_cid: Dict[int, List[int]] = {}
    for idx, item in enumerate(hand_items):
        cid = int(item.get("card_id") or 0)
        cur_counts[cid] = cur_counts.get(cid, 0) + 1
        by_cid.setdefault(cid, []).append(idx)

    # 超限槽位按置信度升序处理（高置信保留，低置信顺延替换）
    overflow_indices: List[int] = []
    for cid, idxs in by_cid.items():
        m = meta_map.get(cid)
        if not m or m.get("is_token"):
            continue
        cap = int(deck_counts.get(cid, 0))
        if len(idxs) > cap:
            ranked = sorted(idxs, key=lambda i: (-float(hand_items[i].get("confidence", 0.0)), -float(hand_items[i].get("score", 0.0)), i))
            overflow_indices.extend(ranked[cap:])

    for idx in sorted(overflow_indices):
        item = hand_items[idx]
        old_cid = int(item.get("card_id") or 0)
        alts = list(item.get("alternatives") or [])
        chosen = None
        for alt in alts:
            try:
                acid = int(alt.get("card_id") or 0)
            except Exception:
                continue
            if acid == old_cid:
                continue
            am = meta_map.get(acid)
            if not am:
                continue
            if am.get("is_token") or cur_counts.get(acid, 0) < int(deck_counts.get(acid, 0)):
                chosen = (acid, alt)
                break
        if chosen is not None:
            acid, alt = chosen
            cur_counts[old_cid] = max(0, cur_counts.get(old_cid, 1) - 1)
            cur_counts[acid] = cur_counts.get(acid, 0) + 1
            item["card_id"] = acid
            item["name"] = str(alt.get("name") or meta_map.get(acid, {}).get("name") or item.get("name") or "")
            if alt.get("score") is not None:
                item["score"] = float(alt["score"])
            if alt.get("confidence") is not None:
                item["confidence"] = float(alt["confidence"])
    return hand_items
