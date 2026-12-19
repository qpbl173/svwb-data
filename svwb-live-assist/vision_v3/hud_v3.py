"""Vision v3 — 模块 1b：HUD 精读（零 YOLO）。

锚定策略（全部在 clean 画布像素坐标下，单位 sw/sh 来自 CanvasCtx）：
  · 回合按钮：右侧圆钮（蓝=我方回合 / 红=敌方回合）——颜色连通域 + 圆形度过滤。
  · 额外能量点按钮：按钮下方橙色条 + RapidOCR 文案（含「回合后」→ 冷却中）。
  · HP 盾：上下两条 clean 锚定带内的红色圆盾（open→close 断开背景粘连 + 白字亮度占比校验），
           DigitCRNN 主读 / FastRecOCR 兜底；被技能闪光遮挡时允许为 None。
  · PP 框：以回合按钮圆心为锚，上（opp）/下（me）各一框，RapidOCR（3× 放大）读「cur / max」，
          数字解析复用 vision_v2.digit_net.parse_pp 的语义（无斜杠不臆断 cur）。
  · 统计条（手牌/牌库/墓地）：右上（opp）/左下（me）ROI 内白色连通域聚类成格，
          每格 FastRecOCR 读数字（图标格无数字自动丢弃），取最左 3 个有效数字。
  · EP/SEP：移植 v2 的「血盾锚定 + 菱形 pip 亮度」纯函数逻辑，max_pp<3 时强制 0。

对外主入口：
  extract_hud(clean_rgb, ctx, button=None) -> dict
  detect_turn_button(clean_rgb, ctx) -> dict | None
"""
from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vision_v3.canvas import CanvasCtx  # noqa: E402

# ---------------------------------------------------------------------------
# OCR 单例（懒加载；DigitCRNN / FastRecOCR 复用 vision_v2.digit_net 的权重，不触 YOLO）
# ---------------------------------------------------------------------------
_CRNN = None
_FASTREC = None
_RAPID = None


def _crnn():
    global _CRNN
    if _CRNN is None:
        from vision_v2.digit_net import DigitCRNN
        dev = "cuda"
        try:
            import torch
            if not torch.cuda.is_available():
                dev = "cpu"
        except Exception:  # noqa: BLE001
            dev = "cpu"
        _CRNN = DigitCRNN(device=dev)
    return _CRNN


def _fastrec():
    global _FASTREC
    if _FASTREC is None:
        from vision_v2.digit_net import FastRecOCR
        _FASTREC = FastRecOCR()
    return _FASTREC


def _rapid():
    global _RAPID
    if _RAPID is None:
        from rapidocr_onnxruntime import RapidOCR
        try:
            _RAPID = RapidOCR(use_angle_cls=False, intra_op_num_threads=min(8, os.cpu_count() or 4))
        except TypeError:
            _RAPID = RapidOCR(use_angle_cls=False)
    return _RAPID


def _parse_int(text: Optional[str]) -> Optional[int]:
    m = re.search(r"\d+", str(text or ""))
    return int(m.group(0)) if m else None


def _norm_digits(txt: str) -> str:
    out = []
    for ch in str(txt or ""):
        if ch.isdigit() and not ch.isascii():
            out.append(str(ord(ch) - ord("０")))
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# 1) 回合按钮
# ---------------------------------------------------------------------------
def detect_turn_button(clean: np.ndarray, ctx: CanvasCtx) -> Optional[dict]:
    """右侧圆钮检测。返回 {my_turn, color, cx, cy, w, h, score}；未检出返回 None。"""
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    x0 = max(0, int(W - 0.21 * sw)); x1 = W
    y0 = int(0.28 * H); y1 = int(0.75 * H)
    roi = np.ascontiguousarray(clean[y0:y1, x0:x1])
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    masks = {
        "blue": cv2.inRange(hsv, (92, 110, 120), (124, 255, 255)),
        "red": cv2.bitwise_or(cv2.inRange(hsv, (0, 105, 70), (10, 255, 255)),
                              cv2.inRange(hsv, (168, 105, 70), (179, 255, 255))),
    }
    k = max(3, int(round(0.006 * sw))) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    best = None
    for color, m in masks.items():
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
        n, _lbl, stats, _c = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            bx, by, bw, bh, area = [int(t) for t in stats[i]]
            af = area / float(sw * sw)
            if af < 0.0025 or af > 0.030:
                continue
            ar = bw / max(1, bh)
            if not (0.65 <= ar <= 1.50):
                continue
            fill = area / float(max(1, bw * bh))
            if fill < 0.35:
                continue
            cx = x0 + bx + bw * 0.5
            cy = y0 + by + bh * 0.5
            # 按钮贴右缘：圆心必须在右侧 0.22sw 以内
            if W - cx > 0.24 * sw:
                continue
            score = area + 0.0 * color.__len__()
            if best is None or score > best["score"]:
                best = {"my_turn": color == "blue", "color": color, "cx": float(cx), "cy": float(cy),
                        "w": int(bw), "h": int(bh), "score": float(score),
                        "box": [float(x0 + bx), float(y0 + by), float(x0 + bx + bw), float(y0 + by + bh)]}
    return best


# ---------------------------------------------------------------------------
# 2) HP 盾（clean 锚定带）
# ---------------------------------------------------------------------------
def _red_open_close(band: np.ndarray, sh: float) -> np.ndarray:
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 125, 105), (9, 255, 255)),
                          cv2.inRange(hsv, (167, 125, 105), (179, 255, 255)))
    k1 = max(3, int(round(sh / 220.0))) | 1
    k2 = max(5, int(round(sh / 120.0))) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    return mask


def _bright_nonred_frac(hsv_sub: np.ndarray, box: Tuple[int, int, int, int]) -> float:
    bx, by, bw, bh = box
    inn = hsv_sub[by:by + bh, bx:bx + bw]
    if inn.size == 0:
        return 0.0
    v = inn[:, :, 2].astype(np.int32); s = inn[:, :, 1].astype(np.int32); h = inn[:, :, 0].astype(np.int32)
    isred = ((h <= 10) | (h >= 165)) & (s >= 120)
    return float(((v >= 150) & (~isred)).mean())


def find_hp_shield(clean: np.ndarray, ctx: CanvasCtx, side: str) -> Optional[dict]:
    """HP 红盾候选（clean 锚定：opp 贴顶 [0,0.17sh]；me 贴底 [H-0.42sh, H-0.03sh]）。"""
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    if side == "opp":
        py0 = 0; py1 = min(H, int(round(0.17 * sh)))
    else:
        py0 = max(0, int(round(H - 0.42 * sh))); py1 = max(py0 + 8, int(round(H - 0.03 * sh)))
    px0 = max(0, int(round(ctx.ox + 0.48 * sw))); px1 = min(W, int(round(ctx.ox + 0.72 * sw)))
    if px1 - px0 < 8 or py1 - py0 < 8:
        return None
    band = np.ascontiguousarray(clean[py0:py1, px0:px1])
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    mask = _red_open_close(band, sh)
    n, _lbl, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
    cands = []
    for i in range(1, n):
        bx, by, bw, bh, area = [int(t) for t in stats[i]]
        aw, ah = bw / sw, bh / sh
        af = area / float(sw * sh)
        fill = area / float(max(1, bw * bh))
        if not (0.020 <= aw <= 0.090 and 0.036 <= ah <= 0.125):
            continue
        if af < 0.0005 or fill < 0.33:
            continue
        v150 = _bright_nonred_frac(hsv, (bx, by, bw, bh))
        if v150 < 0.10:
            continue
        x_n = (px0 + bx + bw * 0.5 - ctx.ox) / sw
        y_clean = py0 + by + bh * 0.5
        if side == "opp":
            if not (0.03 <= y_clean / sh <= 0.14):
                continue
            score = abs(x_n - 0.59) + 0.5 * abs(ah - 0.074)
        else:
            if ah < 0.040 or aw > 0.072:
                continue
            dist_bottom = (H - y_clean) / sh
            if not (0.15 <= dist_bottom <= 0.34):
                continue
            score = abs(dist_bottom - 0.26)
        cands.append({"score": float(score), "box": [float(px0 + bx), float(py0 + by),
                                                     float(px0 + bx + bw), float(py0 + by + bh)],
                      "cx_n": round(float(x_n), 4), "cy_n": round(float((y_clean - ctx.oy) / sh), 4),
                      "w": int(bw), "h": int(bh), "fill": round(float(fill), 3), "v150": round(float(v150), 3)})
    if not cands:
        return None
    cands.sort(key=lambda c: c["score"])
    return cands[0]


def read_hp(clean: np.ndarray, ctx: CanvasCtx, side: str) -> Optional[dict]:
    """HP 盾 + 读数（DigitCRNN 主，FastRecOCR 兜底）。"""
    sh = find_hp_shield(clean, ctx, side)
    if sh is None:
        return None
    H, W = clean.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in sh["box"]]
    crop = np.ascontiguousarray(clean[max(0, y0 - 2):min(H, y1 + 2), max(0, x0 - 2):min(W, x1 + 2)])
    try:
        cr = _crnn().predict_batch([crop])[0]
    except Exception:  # noqa: BLE001
        cr = None
    fr = None
    try:
        fr = _fastrec().predict_batch([crop], kinds=["hp"])[0]
    except Exception:  # noqa: BLE001
        fr = None
    val = None
    src = None
    if cr and cr[0] and cr[1] >= 0.80:
        val = _parse_int(cr[0]); src = "crnn"
    if val is None and fr and fr[0]:
        val = _parse_int(fr[0]); src = "fastrec"
    if val is None and cr and cr[0]:
        val = _parse_int(cr[0]); src = "crnn_lowconf"
    if val is not None and not (0 <= val <= 40):
        val = None
    sh.update({"num": val, "num_src": src,
               "ocr": {"crnn": [cr[0], round(float(cr[1]), 3)] if cr else None,
                       "fastrec": [fr[0], round(float(fr[1]), 3)] if fr else None},
               "crop_box": [x0, y0, x1, y1]})
    return sh


# ---------------------------------------------------------------------------
# 3) PP 框（回合按钮锚定 + RapidOCR 3× 放大）
# ---------------------------------------------------------------------------
def _pp_box_roi(clean: np.ndarray, ctx: CanvasCtx, btn: dict, side: str) -> Tuple[int, int, int, int]:
    H, W = clean.shape[:2]
    sw = ctx.sw
    cx, cy = btn["cx"], btn["cy"]
    x0 = max(0, int(round(cx - 0.150 * sw))); x1 = min(W, int(round(cx + 0.072 * sw)))
    if side == "opp":
        y0 = max(0, int(round(cy - 0.128 * sw))); y1 = min(H, int(round(cy - 0.050 * sw)))
    else:
        y0 = max(0, int(round(cy + 0.050 * sw))); y1 = min(H, int(round(cy + 0.128 * sw)))
    return x0, y0, x1, y1


def _parse_pp_text(texts: Sequence[str]) -> Tuple[Optional[int], Optional[int]]:
    """合并 OCR 文本 → (cur, max)。"""
    joined = "".join(_norm_digits(t) for t in texts)
    joined = joined.replace("能量点", "").replace("能量", "").replace("点", "")
    joined = re.sub(r"[^0-9/／]", "", joined).replace("／", "/")
    cur: Optional[int] = None
    mx: Optional[int] = None
    if "/" in joined:
        left, right = joined.split("/", 1)
        ld = re.sub(r"\D", "", left); rd = re.sub(r"\D", "", right)
        if ld.isdigit() and ld != "":
            cur = int(ld)
        if rd.isdigit() and rd != "":
            mx = int(rd)
        # 截断修复：如 "10 /1"（尾部被切）→ cur=10, max=1 且 max 是 cur 的前缀 → max=cur
        if cur is not None and mx is not None and cur > mx > 0 and str(cur).startswith(str(mx)):
            mx = cur
    else:
        digs = re.sub(r"\D", "", joined)
        if len(digs) == 4 and digs[:2] == "10" and 1 <= int(digs[2:]) <= 10:
            # 斜杠被吞：如 "1010" → 10/10
            cur, mx = 10, int(digs[2:])
        elif len(digs) == 3 and digs == "010":
            cur, mx = 0, 10
        elif len(digs) == 3 and digs[1] == "1" and digs[2] == "0":
            cur, mx = int(digs[0]), 10
        elif len(digs) == 3:
            # "017" / "014"（斜杠被读成 1）或 "679"（斜杠被读成 7）→ a/b
            a, b = int(digs[0]), int(digs[2])
            if 0 <= a <= 10 and 1 <= b <= 10 and a <= b:
                cur, mx = a, b
        elif len(digs) == 2 and digs[0] == digs[1] and int(digs[0]) <= 10:
            # 斜杠被 OCR 吞掉且两侧同数字（如窄屏 "1/1" 读成 "点11"）
            cur = mx = int(digs[0])
        elif len(digs) == 2 and digs[0] == "1" and digs[1] in "123456789":
            # "1/7" 被读成 "17"（max 不可能为 11..19）
            cur, mx = 1, int(digs[1])
        elif len(digs) == 2 and digs[0] == "1":
            # "／9" 被读成 "19"
            b = int(digs[1])
            if 1 <= b <= 10:
                mx = b
        elif len(digs) == 2 and digs[0] == "0" and digs[1] != "0":
            # "0/6" 斜杠被吞读成 "06"
            cur, mx = 0, int(digs[1])
        elif len(digs) == 1:
            cur = int(digs)
        elif len(digs) == 2:
            mx = int(digs)
    if cur is not None:
        cur = max(0, min(10, cur))
    if mx is not None:
        mx = max(0, min(10, mx))
    if cur is not None and mx is not None and mx > 0 and cur > mx:
        cur = mx
    return cur, mx


def _fast_rec_line(crop_rgb: np.ndarray, scale: float = 2.0) -> Tuple[str, float]:
    """FastRec 快速行识别：裁好精确文本行后只跑识别器（跳过 ~150ms 检测器，约 3~5ms）。
    与 RapidOCR 文字识别同一 PP-OCR rec 模型，作为常规 RapidOCR 的快速替身。"""
    if crop_rgb is None or crop_rgb.size == 0:
        return "", 0.0
    try:
        rec = getattr(_rapid(), "text_recognizer", None)
        if rec is None:
            return "", 0.0
        c = cv2.resize(crop_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else crop_rgb
        out = rec([cv2.cvtColor(c, cv2.COLOR_RGB2BGR)])
        items = out[0] if isinstance(out, tuple) else out
        if items:
            txt, conf = items[0][0], items[0][1]
            return str(txt), float(conf)
    except Exception:  # noqa: BLE001
        pass
    return "", 0.0


def _fast_rec_lines(crops_rgb: List[np.ndarray], scale: float = 2.0) -> List[Tuple[str, float]]:
    """FastRec 批量行识别：一次 recognizer 前向识别多条文本行（跳过检测器）。"""
    n = len(crops_rgb)
    res: List[Tuple[str, float]] = [("", 0.0) for _ in range(n)]
    if n == 0:
        return res
    try:
        rec = getattr(_rapid(), "text_recognizer", None)
        if rec is None:
            return res
        imgs = []
        for c in crops_rgb:
            if c is None or c.size == 0:
                imgs.append(np.zeros((16, 64, 3), dtype=np.uint8))
                continue
            cc = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else c
            imgs.append(cv2.cvtColor(cc, cv2.COLOR_RGB2BGR))
        out = rec(imgs)
        items = out[0] if isinstance(out, tuple) else out
        for i in range(min(n, len(items or []))):
            it = items[i]
            if not it:
                continue
            if isinstance(it, (list, tuple)) and len(it) >= 2 and isinstance(it[0], str):
                res[i] = (str(it[0]), float(it[1]))
            elif isinstance(it, (list, tuple)) and isinstance(it[0], (list, tuple)) and len(it[0]) >= 2:
                res[i] = (str(it[0][0]), float(it[0][1]))
    except Exception:  # noqa: BLE001
        pass
    return res


def _pp_orb_lit(sub: np.ndarray) -> Optional[int]:
    """统计 PP 面板底部亮绿能量球数量（亮绿圆连通域，<1ms）。"""
    h, w = sub.shape[:2]
    if h < 12 or w < 24:
        return None
    band = np.ascontiguousarray(sub[int(h * 0.64):int(h * 0.995), int(w * 0.30):int(w * 0.995)])
    if band.size == 0:
        return None
    hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
    hh = hsv[:, :, 0].astype(np.int32); ss = hsv[:, :, 1].astype(np.int32); vv = hsv[:, :, 2].astype(np.int32)
    m = ((hh >= 35) & (hh <= 92) & (ss >= 80) & (vv >= 150)).astype(np.uint8)
    n, _l, st, _c = cv2.connectedComponentsWithStats(m, 8)
    bh, bw = band.shape[:2]
    cnt = 0
    for i in range(1, n):
        bx, by, ww, hhh, a = [int(t) for t in st[i]]
        if ww < 0.025 * bw or hhh < 0.12 * bh:
            continue
        if not (0.45 <= ww / max(1, hhh) <= 2.2):
            continue
        if a < 0.0006 * bw * bh:
            continue
        cnt += 1
    return int(min(10, cnt))


def _rapid_full_pp(sub: np.ndarray) -> List[str]:
    """常规 RapidOCR 整框（3×）兜底：只在 FastRec 行识别 + CRNN 两路均失败时调用一次。"""
    texts: List[str] = []
    if sub.size == 0:
        return texts
    sm = cv2.resize(sub, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    try:
        res, _ = _rapid()(cv2.cvtColor(sm, cv2.COLOR_RGB2BGR))
    except Exception:  # noqa: BLE001
        res = None
    items = []
    for r in (res or []):
        try:
            items.append((float(r[0][0][0]), str(r[1])))
        except Exception:  # noqa: BLE001
            continue
    items.sort(key=lambda t: t[0])
    return [t for _bx, t in items]


def read_pp(clean: np.ndarray, ctx: CanvasCtx, btn: dict, side: str,
            my_turn: Optional[bool] = None) -> dict:
    """PP 读数：精确数值子区 FastRec 行识别（~4ms）+ DigitCRNN 双路融合 + 亮绿能量球校验；
    仅当两路都解析失败时回退一次常规 RapidOCR 整框（~170ms）。"""
    x0, y0, x1, y1 = _pp_box_roi(clean, ctx, btn, side)
    sub = np.ascontiguousarray(clean[y0:y1, x0:x1])
    texts: List[str] = []
    cur: Optional[int] = None
    mx: Optional[int] = None
    fast_line: Tuple[str, float] = ("", 0.0)
    crnn_out: Tuple[str, float] = ("", 0.0)
    used_fast = False
    if sub.size > 0 and sub.shape[0] >= 16 and sub.shape[1] >= 32:
        h, w = sub.shape[:2]
        # 1) FastRec 文本行双带识别（各 ~4ms）：A 带对斜杠稳定、B 带补全单侧被裁掉的 "1/1"
        bands = ((0.34, 0.78), (0.30, 0.82))
        band_crops = [np.ascontiguousarray(sub[int(h * ry0):int(h * ry1), int(w * 0.34):int(w * 1.0)])
                      for ry0, ry1 in bands]
        fast_lines: List[dict] = []
        # 先只跑 A 带（多数帧即可同时读出 cur/max，省一次 ONNX rec ~4-7ms）；
        # 仅当 A 带缺 cur/max 时才补跑 B 带（补单侧 "1/1" 等被裁字列），两带结果合并择优。
        t_a = _fast_rec_lines([band_crops[0]], scale=2.0)[0]
        res_list = [t_a]
        p_a = _parse_pp_text([t_a[0]]) if (t_a[0] and t_a[1] >= 0.20) else (None, None)
        need_b = not (p_a[0] is not None and p_a[1] is not None)
        if need_b:
            res_list.append(_fast_rec_lines([band_crops[1]], scale=2.0)[0])
        for j in range(len(res_list)):
            ry0, ry1 = bands[j]
            t = res_list[j]
            p = _parse_pp_text([t[0]]) if (t[0] and t[1] >= 0.20) else (None, None)
            fast_lines.append({"band": [ry0, ry1], "text": t[0], "conf": round(float(t[1]), 3),
                               "cur": p[0], "max": p[1]})
            if t[0] and t[1] >= 0.20:
                texts.append(t[0])
        complete = [(i, (fl["cur"], fl["max"])) for i, fl in enumerate(fast_lines)
                    if fl["cur"] is not None and fl["max"] is not None]
        if complete:
            i_best, (cur, mx) = max(complete, key=lambda ip: (ip[1][1], ip[1][0]))
            fast_line = (fast_lines[i_best]["text"], float(fast_lines[i_best]["conf"]))
        else:
            for fl in fast_lines:
                if cur is None and fl["cur"] is not None:
                    cur = fl["cur"]
                if mx is None and fl["max"] is not None:
                    mx = fl["max"]
            t0 = fast_lines[0]
            fast_line = (t0["text"], float(t0["conf"]))
        used_fast = cur is not None or mx is not None
        # 2) DigitCRNN 数值子区兜底/互验
        num = np.ascontiguousarray(sub[int(h * 0.16):int(h * 0.86), int(w * 0.64):int(w * 0.995)])
        try:
            cr = _crnn().predict_batch([num])[0]
            crnn_out = (str(cr[0]), float(cr[1]))
        except Exception:  # noqa: BLE001
            crnn_out = ("", 0.0)
        if crnn_out[0] and crnn_out[1] >= 0.70:
            c2, m2 = _parse_pp_text([crnn_out[0]])
            texts.append("[C]" + crnn_out[0])
            if cur is None and c2 is not None:
                cur = c2
            if mx is None and m2 is not None:
                mx = m2
        # 3) 亮绿能量球校验：全暗且我方行动 → cur 必为 0；cur 缺失时用亮球数兜底
        orbs = _pp_orb_lit(sub)
        if orbs is not None:
            if orbs == 0 and side == "me" and my_turn is True and cur is not None and cur > 0:
                cur = 0
            elif cur is None and orbs > 0 and (side == "me" and my_turn is True):
                cur = orbs
        # 4) 两路均失败（缺任一值）→ 常规 RapidOCR 整框回退一次
        if cur is None or mx is None:
            t_full = _rapid_full_pp(sub)
            if t_full:
                texts.extend(t_full)
                c3, m3 = _parse_pp_text(t_full)
                if mx is None and m3 is not None:
                    mx = m3
                if cur is None and c3 is not None:
                    cur = c3
            # 极少数非行动方灰字 max 漏读 → 只对右侧数值条做一次（仍失败不应触发更多检测）
            if mx is None:
                right = np.ascontiguousarray(sub[:, int(sub.shape[1] * 0.64):])
                t2, conf2 = _fast_rec_line(right, scale=2.0)
                if t2 and conf2 >= 0.20:
                    texts.append("[R]" + t2)
                    _c4, m4 = _parse_pp_text([t2])
                    if m4 is not None:
                        mx = m4
        if mx is not None and cur is not None and mx > 0 and cur > mx:
            cur = mx
    return {"cur": cur, "max": mx, "texts": texts, "box": [x0, y0, x1, y1],
            "fast_line": [fast_line[0], round(fast_line[1], 3)], "fast_lines": fast_lines,
            "crnn": [crnn_out[0], round(crnn_out[1], 3)], "fast_used": used_fast}


# ---------------------------------------------------------------------------
# 4) 额外能量点按钮（橙色条 OCR → 是否可用）
# ---------------------------------------------------------------------------
def read_extra_pp(clean: np.ndarray, ctx: CanvasCtx, btn: dict) -> dict:
    """额外能量点按钮：先做 <1ms 橙色区域/冷却暗条检测；有按钮时裁精确文案条走
    FastRec 行识别（~4ms）+ 暗条亮度占比判断可用状态，不再每帧 2.5× 整框检测。"""
    H, W = clean.shape[:2]
    sw = ctx.sw
    cx, cy = btn["cx"], btn["cy"]
    x0 = max(0, int(round(cx - 0.145 * sw))); x1 = min(W, int(round(cx + 0.060 * sw)))
    y0 = min(H - 1, max(0, int(round(cy + 0.118 * sw)))); y1 = min(H, int(round(cy + 0.250 * sw)))
    sub = np.ascontiguousarray(clean[y0:y1, x0:x1])
    texts: List[str] = []
    orange = False
    dark_ratio = 0.0
    if sub.size > 0 and sub.shape[0] >= 12 and sub.shape[1] >= 24:
        h, w = sub.shape[:2]
        hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
        om = cv2.inRange(hsv, (6, 120, 130), (26, 255, 255))
        n, _lbl, stats, _c = cv2.connectedComponentsWithStats(om, 8)
        for i in range(1, n):
            bw, bh, area = int(stats[i][2]), int(stats[i][3]), int(stats[i][4])
            if bw >= 0.05 * sw and bh >= 0.012 * sw and area >= 0.0006 * sw * sw:
                orange = True
                break
        # 冷却暗条：按钮下半文案带（x 0.40~0.99, y 0.28~0.46）低亮度像素占比
        band = sub[int(h * 0.28):min(h, int(h * 0.46)), int(w * 0.40):int(w * 0.99)]
        if band.size > 0:
            vv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)[:, :, 2].astype(np.int32)
            dark_ratio = float((vv < 115).mean())
        # 精确文案条：含「能量点+1」与可选「N回合后可再次使用」
        line = np.ascontiguousarray(sub[int(h * 0.10):min(h, int(h * 0.44)), int(w * 0.44):int(w * 0.995)])
        txt, conf = _fast_rec_line(line, scale=2.0)
        if txt and conf >= 0.10:
            texts.append(txt)
    joined = "".join(texts).replace("＋", "+")
    has_plus = ("+1" in joined) or ("能量点" in joined) or ("能量" in joined)
    cooling = any(k in joined for k in ("使用", "使", "回合", "再次"))
    if not texts:
        # 识别失败时只按亮度占比兜底：冷却暗条显著（下带大面积暗）视为冷却
        cooling = bool(dark_ratio >= 0.22)
    present = bool(has_plus or orange)
    available: Optional[bool] = bool(present and not cooling) if present else None
    return {"present": present, "available": available,
            "orange": bool(orange), "cooling_text": bool(cooling), "dark_ratio": round(float(dark_ratio), 3),
            "texts": texts, "box": [x0, y0, x1, y1]}


# ---------------------------------------------------------------------------
# 5) 统计条（手牌 / 牌库 / 墓地）
# ---------------------------------------------------------------------------
def _stats_roi(clean: np.ndarray, ctx: CanvasCtx, side: str) -> Tuple[int, int, int, int]:
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    if side == "opp":
        x0 = max(0, int(round(W - 0.27 * sw))); x1 = W
        y0 = 0; y1 = min(H, int(round(0.125 * sh)))
    else:
        x0 = 0; x1 = min(W, int(round(0.27 * sw)))
        y0 = max(0, int(round(H - 0.125 * sh))); y1 = H
    return x0, y0, x1, y1


def _stats_prepare(clean: np.ndarray, ctx: CanvasCtx, side: str):
    """统计条裁剪预处理：返回 (base_result_or_None, crops, meta, sw)。"""
    H, W = clean.shape[:2]
    sw, sh = ctx.sw, ctx.sh
    x0, y0, x1, y1 = _stats_roi(clean, ctx, side)
    roi = np.ascontiguousarray(clean[y0:y1, x0:x1])
    RH, RW = roi.shape[:2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0].astype(np.int32); s = hsv[:, :, 1].astype(np.int32); v = hsv[:, :, 2].astype(np.int32)
    mask = ((v > 172) & (s < 235)).astype(np.uint8)
    # 保留黄色手牌数（高饱和亮黄数字），不因其 S>200 被漏掉；图标靠面积/宽度特征在下方剔除
    gold = ((h >= 12) & (h <= 30) & (s >= 110) & (v >= 195)).astype(np.uint8)
    n, _lbl, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
    comps: List[List[int]] = []
    y_lo = int(round(0.012 * sh)) * 0.85
    y_hi = int(round(0.055 * sh))
    icon_area_min = 0.000135 * sw * sh
    icon_w_min = 0.0095 * sw
    for i in range(1, n):
        bx, by, bw, bh, area = [int(t) for t in stats[i]]
        if bh < y_lo or bh > y_hi or area < 8:
            continue
        if bw < 0.0032 * sw:  # 图标边缘碎片/噪点（保留窄屏 0/8 等被拆成 ~5px 的竖笔画）
            continue
        if bw > 0.018 * sw:  # 水印条等宽块
            continue
        # 剔除卡牌/牌库/墓碑小图标块（面积与宽度均显著大于数字笔画），防止与数字粘连或独占一格
        if area >= icon_area_min and bw >= icon_w_min:
            continue
        gy = y0 + by + bh * 0.5
        if side == "me":
            keep = (H - 0.085 * sh <= gy <= H - 0.025 * sh)
        else:
            keep = (0.015 * sh <= gy <= 0.085 * sh)
        if keep:
            comps.append([bx, by, bw, bh])
    if not comps:
        return ({"hand": None, "deck": None, "graveyard": None,
                 "hand_count": None, "deck_count": None, "graveyard_count": None, "cells": []}, [], [], sw)
    ys = np.array([0.5 * (c[1] + c[3]) for c in comps])
    k = max(3, int(round(0.008 * sh)))
    bins = np.round(ys / k).astype(int)
    vals, counts = np.unique(bins, return_counts=True)
    yb = vals[int(np.argmax(counts))]
    row = [c for c in comps if abs(0.5 * (c[1] + c[3]) - yb * k) <= 0.011 * sh]
    row.sort(key=lambda c: c[0])
    # 收紧横向聚类间距：数字间缝隙（约 1–5px）合并为多位数，图标与数字间（约 10px+）彻底切开
    gap = max(2.0, 0.0042 * sw)
    groups: List[List[List[int]]] = [[row[0]]]
    for c in row[1:]:
        if c[0] - (groups[-1][-1][0] + groups[-1][-1][2]) <= gap:
            groups[-1].append(c)
        else:
            groups.append([c])
    crops: List[np.ndarray] = []
    meta: List[dict] = []
    for g in groups:
        gx0 = min(c[0] for c in g); gy0 = min(c[1] for c in g)
        gx1 = max(c[0] + c[2] for c in g); gy1 = max(c[1] + c[3] for c in g)
        # 仍出现宽合并格（>0.024*sw，疑似图标+数字）：裁掉最左侧图标子区，仅保留右侧纯数字区送识别
        gw_raw = gx1 - gx0
        if gw_raw > 0.024 * sw:
            cut = gx0 + int(round(0.42 * gw_raw))
            if gx1 - cut >= max(6, int(round(0.006 * sw))):
                gx0 = cut
        goldflag = False
        gw = gx1 - gx0
        if gw < 0.020 * sw and gx1 + 4 < RW:
            ih = max(8, gy1 - gy0)
            wx0 = gx1; wx1 = min(RW, int(gx1 + 0.035 * sw))
            wy0 = max(0, int(round(gy0 - 0.15 * ih))); wy1 = min(RH, int(round(gy1 + 0.15 * ih)))
            sub = np.ascontiguousarray(gold[wy0:wy1, wx0:wx1])
            if sub.size:
                nn, _ll, ss, _cc = cv2.connectedComponentsWithStats(sub, 8)
                best = None
                for j in range(1, nn):
                    bx, by, bw, bh, area = [int(t) for t in ss[j]]
                    if bh < 0.70 * ih or bh > 1.6 * ih or bw < 0.004 * sw or area < 20:
                        continue
                    if best is None or area > best[4]:
                        best = (bx + wx0, by + wy0, bw, bh, area)
                if best is not None:
                    gx1 = max(gx1, best[0] + best[2])
                    gy0 = min(gy0, best[1]); gy1 = max(gy1, best[1] + best[3])
                    goldflag = True
        mh = max(8, gy1 - gy0)
        p = max(3, int(round(0.25 * mh)))
        cx0 = max(0, gx0 - p); cy0 = max(0, gy0 - p); cx1 = min(RW, gx1 + p); cy1 = min(RH, gy1 + p)
        crops.append(np.ascontiguousarray(roi[cy0:cy1, cx0:cx1]))
        meta.append({"x": x0 + gx0, "y": y0 + gy0, "w": gx1 - gx0, "h": gy1 - gy0, "gold": goldflag})
    return (None, crops, meta, sw)


def _stat_digits(txt: str) -> str:
    """统计条文本清洗：含 '/' 时取最右侧数字段（如 8/33→33、8/0→0、6/6→6），绝不删 '/' 拼三位大数。"""
    s = _norm_digits(str(txt or "")).replace("／", "/")
    if "/" in s:
        for part in reversed(s.split("/")):
            d = re.sub(r"\D", "", part)
            if d:
                return d
        return ""
    return re.sub(r"\D", "", s)


def _stats_finish(base, crops, meta, sw, recs, crs) -> dict:
    if base is not None:
        return base
    LIMITS = ((0, 10), (0, 40), (0, 60))  # 手牌 / 牌库 / 墓地物理上限
    cells: List[dict] = []
    for m, rr, cc in zip(meta, recs, crs):
        fr_txt = rr[0] if rr else ""; fr_conf = float(rr[1]) if rr else 0.0
        cr_txt = cc[0] if cc else ""; cr_conf = float(cc[1]) if cc else 0.0
        fr_d = _stat_digits(fr_txt)
        cr_d = _stat_digits(cr_txt)
        m2 = dict(m)
        m2["fastrec"] = [fr_txt, round(fr_conf, 3)]
        m2["crnn"] = [cr_txt, round(cr_conf, 3)]
        valid = (fr_conf >= 0.15) and bool(fr_d or cr_d or m["w"] >= 0.020 * sw)
        m2["val"] = None; m2["src"] = None; m2["valid"] = valid
        cells.append(m2)
    # 按 x 顺序将有效格依次对齐 手牌 / 牌库 / 墓地 三槽，逐槽做物理上限校验，
    # 超限读数丢弃或改采 FastRec 合理值
    valid_cells = [c for c in cells if c.get("valid")]
    valid_cells.sort(key=lambda c: c["x"])
    vals3: List[Optional[int]] = []
    for c in valid_cells:
        if len(vals3) >= 3:
            break
        lo, hi = LIMITS[len(vals3)]
        fr_txt = c["fastrec"][0]; fr_conf = float(c["fastrec"][1])
        cr_txt = c["crnn"][0]; cr_conf = float(c["crnn"][1])
        fr_d = _stat_digits(fr_txt)
        cr_d = _stat_digits(cr_txt)
        fr_v = int(fr_d) if fr_d else None
        cr_v = int(cr_d) if cr_d else None

        def _ok(v):
            return v is not None and lo <= int(v) <= hi

        val: Optional[int] = None; src: Optional[str] = None
        # 图标剥离后的纯数字格：FastRec(stat) 优先（多次实测比 CRNN 更稳），超限/无效再回退 CRNN 右侧数字
        if fr_conf >= 0.15 and _ok(fr_v):
            val, src = int(fr_v), "fastrec"
        elif cr_conf >= 0.50 and _ok(cr_v):
            val, src = int(cr_v), "crnn"
        elif cr_conf >= 0.30 and _ok(cr_v):
            val, src = int(cr_v), "crnn_low"
        elif _ok(fr_v):
            val, src = int(fr_v), "fastrec_low"
        if val is None:
            # 超物理上限或无效读数：丢弃该格（不占槽），不拼入三位大数
            c["val"] = None; c["src"] = None
            continue
        c["val"] = val; c["src"] = src
        vals3.append(val)
    while len(vals3) < 3:
        vals3.append(None)
    return {"hand": vals3[0], "deck": vals3[1], "graveyard": vals3[2],
            "hand_count": vals3[0], "deck_count": vals3[1], "graveyard_count": vals3[2],
            "cells": cells}


def read_stats_batch(clean: np.ndarray, ctx: CanvasCtx, sides=("opp", "me")) -> Dict[str, dict]:
    """双侧统计条合并批量 OCR（一次 FastRec + 一次 DigitCRNN，减少 ONNX/CUDA 启动开销）。"""
    prepared = {s: _stats_prepare(clean, ctx, s) for s in sides}
    all_crops: List[np.ndarray] = []
    spans: Dict[str, Tuple[int, int]] = {}
    for s in sides:
        base, crops, meta, sw = prepared[s]
        a = len(all_crops)
        all_crops.extend(crops)
        spans[s] = (a, len(all_crops))
    if all_crops:
        try:
            recs_all = _fastrec().predict_batch(all_crops, kinds=["stat"] * len(all_crops))
        except Exception:  # noqa: BLE001
            recs_all = [("", 0.0)] * len(all_crops)
        try:
            crs_all = _crnn().predict_batch(all_crops)
        except Exception:  # noqa: BLE001
            crs_all = [("", 0.0)] * len(all_crops)
    else:
        recs_all, crs_all = [], []
    out: Dict[str, dict] = {}
    for s in sides:
        base, crops, meta, sw = prepared[s]
        a, b = spans[s]
        out[s] = _stats_finish(base, crops, meta, sw, recs_all[a:b], crs_all[a:b])
    return out


def read_stats(clean: np.ndarray, ctx: CanvasCtx, side: str) -> dict:
    """统计条三格数字 (手牌 / 牌库 / 墓地)（单侧兼容入口）。"""
    return read_stats_batch(clean, ctx, sides=(side,))[side]


# ---------------------------------------------------------------------------
# 6) EP / SEP 进化球（移植自 vision_v2.pipeline_v2 的纯函数逻辑）
# ---------------------------------------------------------------------------
_ORB_K = 1.25
_ORB_ANCHOR_Y = {"me": 0.718, "opp": 0.141}


def _inflate_box(box: Sequence[float], k: float) -> Tuple[float, float, float, float]:
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    hw, hh = 0.5 * (box[2] - box[0]) * k, 0.5 * (box[3] - box[1]) * k
    return (cx - hw, cy - hh, cx + hw, cy + hh)

def _infer_orb_boxes_from_shield(hp_box: Sequence[float], side: str) -> Dict[str, Tuple[float, float, float, float]]:
    sx0, sy0, sx1, sy1 = [float(v) for v in hp_box[:4]]
    sw_, sh_ = max(4.0, sx1 - sx0), max(4.0, sy1 - sy0)
    scx = 0.5 * (sx0 + sx1)
    u = 0.5 * (sw_ + sh_ / 1.24)
    w_orb = 1.82 * u
    h_orb = 1.40 * u
    if side == "me":
        y_pip = sy0 + 0.56 * u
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


def _orb_pip_count(rgb: np.ndarray, orb_box: Sequence[float]) -> int:
    """进化球内两枚菱形 pip 的亮起数 (0..2)。与 v2 `_orb_pip_profile` 同逻辑（默认参数）。"""
    H, W = rgb.shape[:2]
    bx0, by0, bx1, by1 = [float(v) for v in orb_box]
    bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)
    lx, rx, y_r = 0.37, 0.61, 0.765
    nominal = [(bx0 + lx * bw, by0 + y_r * bh), (bx0 + rx * bw, by0 + y_r * bh)]
    half_w, half_h, lit_v, tpl_min = 0.050, 0.070, 100.0, 0.15
    centers = list(nominal); score = 0.0
    mx, my = 0.22 * bw, 0.20 * bh
    ex0 = int(max(0, np.floor(bx0 - mx))); ey0 = int(max(0, np.floor(by0 - my)))
    ex1 = int(min(W, np.ceil(bx1 + mx))); ey1 = int(min(H, np.ceil(by1 + my)))
    tw, th = int(round(bw)), int(round(bh))
    if ex1 - ex0 >= 14 and ey1 - ey0 >= 12 and tw >= 12 and th >= 10:
        crop = rgb[ey0:ey1, ex0:ex1]
        gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (3, 3), 0)
        edges = cv2.Canny(gray, 35, 100)
        a_t = max(2.0, tw * 0.095); b_t = max(2.0, th * 0.130)
        dx_t = tw * 0.125; dy_t = th * 0.765
        tpl = np.zeros((th, tw), dtype=np.uint8)
        t_centers = []
        for sgn in (-1.0, 1.0):
            cx = tw * 0.5 + sgn * dx_t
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
            if score >= tpl_min:
                sx = ew / float(dw); sy = eh / float(dh)
                tx = ex0 + mloc[0] * sx; ty = ey0 + mloc[1] * sy
                centers = [(tx + c[0], ty + c[1]) for c in t_centers]
    hw = max(2, int(round(half_w * bw))); hh = max(2, int(round(half_h * bh)))
    yy, xx = np.mgrid[-hh:hh + 1, -hw:hw + 1]
    m = (np.abs(xx) / float(hw) + np.abs(yy) / float(hh)) <= 1.0
    offs_y = yy[m]; offs_x = xx[m]
    vs = []
    for (cx, cy) in centers:
        ix = int(round(cx)); iy = int(round(cy))
        ys = np.clip(iy + offs_y, 0, H - 1); xs = np.clip(ix + offs_x, 0, W - 1)
        pix = rgb[ys, xs]
        v = np.maximum(np.maximum(pix[:, 0], pix[:, 1]), pix[:, 2]).astype(np.float32)
        vs.append(float(v.mean()))
    return int(sum(1 for v in vs if v >= lit_v))


def read_evo(clean: np.ndarray, ctx: CanvasCtx, hp_shield: Optional[dict], max_pp: Optional[int]) -> dict:
    """EP / SEP 亮起 pip 数。max_pp<3 → 未解锁 (0,0)。

    HP 盾红连通域 bbox 比 v2 YOLO 框小 → 以中心膨胀 _ORB_K=1.25 再套 v2 球盒公式；
    球盒纵向再对齐到固定行锚点（me 0.718sh / opp 0.141sh）：超进化帧 me HP 盾整体
    下移 ~0.06sh，但两枚进化球仍留在原行，不能用盾框 y 直接推。
    """
    if hp_shield is None:
        return {"evo": None, "super_evo": None, "note": "no_hp_shield"}
    if max_pp is not None and max_pp < 3:
        return {"evo": 0, "super_evo": 0, "note": "locked_max_pp<3"}
    side = hp_shield.get("side", "me")
    orb = _infer_orb_boxes_from_shield(_inflate_box(hp_shield["box"], _ORB_K), side)
    H = float(clean.shape[0])
    anchor = (H - (1.0 - _ORB_ANCHOR_Y.get(side, 0.718)) * ctx.sh) if side == "me" \
        else (_ORB_ANCHOR_Y.get(side, 0.141) * ctx.sh)
    out: Dict[str, int] = {}
    boxes: Dict[str, List[float]] = {}
    for key in ("evo", "super_evo"):
        x0, y0, x1, y1 = orb[key]
        dy = anchor - 0.5 * (y0 + y1)
        bb = (x0, y0 + dy, x1, y1 + dy)
        out[key] = int(_orb_pip_count(clean, bb))
        boxes[key] = [round(float(t), 1) for t in bb]
    return {"evo": out["evo"], "super_evo": out["super_evo"], "note": "ok", "boxes": boxes}


# ---------------------------------------------------------------------------
# 7) 总入口
# ---------------------------------------------------------------------------
def extract_hud(clean: np.ndarray, ctx: CanvasCtx, button: Optional[dict] = None) -> dict:
    """读取整帧 HUD。要求 clean 已在 canvas.prepare_canvas 净化。"""
    H, W = clean.shape[:2]
    if button is None:
        button = detect_turn_button(clean, ctx)
    if button is None:
        return {"ok": False, "reason": "no_turn_button"}
    my_turn = bool(button["my_turn"])

    # HP
    hp_opp = read_hp(clean, ctx, "opp")
    hp_me = read_hp(clean, ctx, "me")
    if hp_me is not None:
        hp_me["side"] = "me"
    if hp_opp is not None:
        hp_opp["side"] = "opp"

    # PP
    pp_opp = read_pp(clean, ctx, button, "opp", my_turn=my_turn)
    pp_me = read_pp(clean, ctx, button, "me", my_turn=my_turn)
    # 非行动方 cur 恒为 0（实机规则：行动结束后能量清零）
    if not my_turn and pp_me["cur"] is None:
        pp_me["cur"] = 0
    if my_turn and pp_opp["cur"] is None:
        pp_opp["cur"] = 0

    # 额外能量点按钮 → first（存在按钮即后手=1）
    extra = read_extra_pp(clean, ctx, button)
    first = 1 if extra["present"] else 0

    # 统计条（双侧合并一次 FastRec + 一次 CRNN，~13ms）
    st_batch = read_stats_batch(clean, ctx, ("opp", "me"))
    st_opp, st_me = st_batch["opp"], st_batch["me"]

    # EP / SEP
    evo_me = read_evo(clean, ctx, hp_me, pp_me["max"])
    evo_opp = read_evo(clean, ctx, hp_opp, pp_opp["max"])

    # turn 推导（v2 口径）
    turn = None
    if pp_me["max"] is not None and pp_me["max"] > 0:
        turn = int(2 * pp_me["max"] - (1 if my_turn else 2) + first)

    me = {
        "hp": hp_me["num"] if hp_me else None,
        "hp_box": hp_me["crop_box"] if hp_me else None,
        "pp": pp_me["cur"], "max_pp": pp_me["max"], "pp_raw": pp_me["texts"],
        "evo": evo_me["evo"], "super_evo": evo_me["super_evo"], "evo_note": evo_me["note"],
        "hand_count": st_me["hand"], "deck_count": st_me["deck"], "graveyard_count": st_me["graveyard"],
        "extra_pp_available": extra["available"], "extra_pp_texts": extra["texts"],
    }
    opp = {
        "hp": hp_opp["num"] if hp_opp else None,
        "hp_box": hp_opp["crop_box"] if hp_opp else None,
        "pp": pp_opp["cur"], "max_pp": pp_opp["max"], "pp_raw": pp_opp["texts"],
        "evo": evo_opp["evo"], "super_evo": evo_opp["super_evo"], "evo_note": evo_opp["note"],
        "hand_count": st_opp["hand"], "deck_count": st_opp["deck"], "graveyard_count": st_opp["graveyard"],
    }
    return {
        "ok": True,
        "phase": "battle",
        "my_turn": my_turn,
        "first": first,
        "turn": turn,
        "me": me,
        "opp": opp,
        "button": button,
        "extra_box": extra["box"],
        "pp_boxes": {"opp": pp_opp["box"], "me": pp_me["box"]},
        "debug": {
            "hp_me": hp_me, "hp_opp": hp_opp,
            "pp_opp": pp_opp, "pp_me": pp_me,
            "extra": extra, "stats_me": st_me, "stats_opp": st_opp,
        },
    }


# ---------------------------------------------------------------------------
# overlay 绘制
# ---------------------------------------------------------------------------
def draw_hud_overlay(clean: np.ndarray, hud: dict) -> np.ndarray:
    """在 clean 画布上画 HUD 读数标注（返回 BGR 拷贝，供 eval_v3 存 overlays）。"""
    img = cv2.cvtColor(clean, cv2.COLOR_RGB2BGR)
    if not hud or not hud.get("ok"):
        cv2.putText(img, "HUD: no turn button", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return img

    def put(org, text, color=(0, 255, 255), sc=0.9, th=2):
        cv2.putText(img, text, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(img, text, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, sc, color, th, cv2.LINE_AA)

    me, opp = hud["me"], hud["opp"]
    btn = hud.get("button") or {}
    if btn.get("box"):
        b = [int(v) for v in btn["box"]]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 255, 255), 2)
        put((b[0] - 230, b[1] - 12), f"{'MY' if hud['my_turn'] else 'ENEMY'} turn T{hud.get('turn')} first={hud.get('first')}", (0, 255, 255), 0.8)
    for side, d in (("me", me), ("opp", opp)):
        if d.get("hp_box"):
            b = [int(v) for v in d["hp_box"]]
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 128, 255), 2)
            put((b[0] - 60, b[1] - 8), f"{side} HP={d.get('hp')}", (0, 200, 255), 0.8)
        for key in ("pp_boxes",):
            pass
    for side, pb in (hud.get("pp_boxes") or {}).items():
        if pb:
            cv2.rectangle(img, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (255, 128, 0), 1)
    eb = hud.get("extra_box")
    if eb:
        cv2.rectangle(img, (int(eb[0]), int(eb[1])), (int(eb[2]), int(eb[3])), (0, 165, 255), 1)
        put((eb[0], eb[3] + 22), f"extra_pp={'AVAIL' if me.get('extra_pp_available') else 'COOL/None'}", (0, 165, 255), 0.75)
    # 文字摘要（右上角 / 左下角）
    lines_me = [f"ME  hp={me['hp']} pp={me['pp']}/{me['max_pp']} evo={me['evo']}/{me['super_evo']}",
                f"    hand={me['hand_count']} deck={me['deck_count']} grave={me['graveyard_count']} extra={me['extra_pp_available']}"]
    lines_op = [f"OPP hp={opp['hp']} pp={opp['pp']}/{opp['max_pp']} evo={opp['evo']}/{opp['super_evo']}",
                f"    hand={opp['hand_count']} deck={opp['deck_count']} grave={opp['graveyard_count']}"]
    for i, t in enumerate(lines_me):
        put((24, img.shape[0] - 100 + i * 32), t, (0, 255, 120), 0.85)
    for i, t in enumerate(lines_op):
        put((img.shape[1] - 560, 40 + i * 32), t, (80, 200, 255), 0.85)
    return img


if __name__ == "__main__":
    import time
    from vision_v3.canvas import prepare_canvas
    src = os.path.join(_ROOT, "samples", "eval_frames")
    names = ["初期回合.png", "终盘.png", "超进化回合.png", "宽屏对战界面.png", "窄屏界面.png",
             "mumu_042_early.png", "mumu_078_crystal_amulet.png", "mumu_146_evolve_newunit.png",
             "mumu_170_hand8.png", "mumu_194_3amulets.png", "mumu_266_pp0_enemy.png"]
    for fn in names:
        bgr = cv2.imdecode(np.fromfile(os.path.join(src, fn), dtype=np.uint8), cv2.IMREAD_COLOR)
        clean, ctx = prepare_canvas(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        t0 = time.time()
        hud = extract_hud(clean, ctx)
        dt = (time.time() - t0) * 1000
        if not hud.get("ok"):
            print(fn, "FAILED", hud); continue
        me, opp = hud["me"], hud["opp"]
        print(f"{fn[:22]:24s} {dt:6.0f}ms turn={hud['turn']} my={hud['my_turn']} first={hud['first']} | "
              f"ME hp={me['hp']} pp={me['pp']}/{me['max_pp']} evo={me['evo']}/{me['super_evo']} hand={me['hand_count']} deck={me['deck_count']} grave={me['graveyard_count']} extra={me['extra_pp_available']} | "
              f"OPP hp={opp['hp']} pp={opp['pp']}/{opp['max_pp']} evo={opp['evo']}/{opp['super_evo']} hand={opp['hand_count']} deck={opp['deck_count']} grave={opp['graveyard_count']}")