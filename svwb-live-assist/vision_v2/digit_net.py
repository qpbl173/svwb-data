# -*- coding: utf-8 -*-
"""模块 2：微型数字 CRNN 识别网（vision_v2）。

结构：纯 PyTorch 轻量 CNN（5 层 Conv+BN+ReLU+Pool，高度 32→1）+ 双向 GRU(96) + Linear，
输出 12 类词表：blank, 0..9, '/'。参数量 < 0.8M；输入高度 32、宽按比例缩放并 pad 到 128。

推理接口：
    DigitCRNN.predict_batch(crops_rgb) -> List[Tuple[str, float]]
    FastRecOCR.predict_batch(crops_rgb, kinds=...) -> List[Tuple[str, float]]
    辅助解析：parse_int(text)、parse_pp(text, orbs_lit=None)

覆盖 5 种数字样式：hp_shield（红盾金边体力）、pp（能量点 X/Y）、unit_stat（随从蓝剑攻/红盾血）、
stats_bar（统计条小数字）、hand_cost（手牌绿球费用）。
"""
from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

V2_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.dirname(V2_DIR)
MODELS_DIR = os.path.join(LIVE_DIR, "models_v2")
CKPT_PATH = os.path.join(MODELS_DIR, "digit_crnn.pt")

VOCAB = ["", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "/"]
CHAR2IDX = {c: i for i, c in enumerate(VOCAB)}
NUM_CLASSES = len(VOCAB)  # 12
BLANK = 0
IN_H = 32
IN_W = 128
STYLES = ("hp_shield", "pp", "unit_atk", "unit_hp", "stats_bar", "hand_cost")


class DigitCRNNNet(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, hidden: int = 96):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x128 -> 16x64
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # -> 8x32
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # -> 4x16
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # -> 2x16
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # -> 1x16
        )
        self.rnn = nn.GRU(128, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,3,32,128]
        f = self.features(x)          # [B,128,1,T]
        f = f.squeeze(2).permute(0, 2, 1)  # [B,T,128]
        y, _ = self.rnn(f)            # [B,T,192]
        return self.fc(y)             # [B,T,C]

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def preprocess_digit_crops(crops_rgb: Sequence[np.ndarray], h: int = IN_H, w: int = IN_W) -> torch.Tensor:
    """RGB 裁剪 → 保持宽高比缩放到高 32、右/下 pad 到 128；返回 float32 [B,3,32,128]，值域 [-1,1]。"""
    n = len(crops_rgb)
    arr = np.zeros((n, h, w, 3), dtype=np.float32)
    for i, c in enumerate(crops_rgb):
        if c is None or not hasattr(c, "shape") or c.size == 0:
            continue
        if c.ndim == 2:
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
        elif c.shape[2] == 4:
            c = c[:, :, :3]
        ch, cw = c.shape[:2]
        if ch < 2 or cw < 2:
            continue
        scale = min(h / float(ch), w / float(cw))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        nw = min(nw, w)
        nh = min(nh, h)
        r = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        # 居中贴入（黑底 padding）
        ox = (w - nw) // 2
        oy = (h - nh) // 2
        arr[i, oy:oy + nh, ox:ox + nw] = r.astype(np.float32)
    arr = arr * (1.0 / 127.5) - 1.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def ctc_greedy_decode(logits: torch.Tensor) -> List[Tuple[str, float]]:
    """logits [B,T,C] → 贪心解码 [(text, mean_prob)]。"""
    probs = torch.softmax(logits.float(), dim=2)
    best_p, best_i = probs.max(dim=2)
    best_i = best_i.cpu().tolist()
    best_p = best_p.cpu().tolist()
    out: List[Tuple[str, float]] = []
    for b in range(len(best_i)):
        seq = best_i[b]
        pr = best_p[b]
        chars = []
        confs = []
        prev = -1
        for idx, p in zip(seq, pr):
            if idx != prev and idx != BLANK:
                chars.append(VOCAB[idx])
                confs.append(float(p))
            prev = idx
        text = "".join(chars)
        conf = float(np.mean(confs)) if confs else 0.0
        out.append((text, round(conf, 4)))
    return out


class DigitCRNN:
    """数字 CRNN 推理封装（GPU 批处理）。"""

    def __init__(self, ckpt_path: str = CKPT_PATH, device: Optional[str] = None):
        self.ckpt_path = ckpt_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"数字 CRNN 权重不存在：{ckpt_path}（先运行 python -m vision_v2.train_digits）")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        self.net = DigitCRNNNet(num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
                                hidden=int(cfg.get("hidden", 96)))
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.net.load_state_dict(state)
        self.net.eval().to(self.device)
        if str(self.device).startswith("cuda"):
            self.net = self.net.half()
        self.meta = {k: v for k, v in (ckpt.items() if isinstance(ckpt, dict) else []) if k != "state_dict"}

    def predict_batch(self, crops_rgb: Sequence[np.ndarray], batch_size: int = 64) -> List[Tuple[str, float]]:
        n = len(crops_rgb)
        if n == 0:
            return []
        outs: List[Tuple[str, float]] = []
        for s in range(0, n, batch_size):
            chunk = crops_rgb[s:s + batch_size]
            x = preprocess_digit_crops(chunk).to(self.device)
            if str(self.device).startswith("cuda"):
                x = x.half()
            with torch.inference_mode():
                logits = self.net(x)
            outs.extend(ctc_greedy_decode(logits))
        return outs

    def predict_one(self, crop_rgb: np.ndarray) -> Tuple[str, float]:
        r = self.predict_batch([crop_rgb])
        return r[0] if r else ("", 0.0)


# ---------------------------------------------------------------------------
# FastRecOCR：RapidOCR Rec-Only（纯识别头，跳过 Det + Cls，15-25 ms 批推理）
# ---------------------------------------------------------------------------
def enhance_crop_for_rec(crop_rgb: np.ndarray, kind: str = "stat") -> np.ndarray:
    """针对 RapidOCR text_recognizer 的轻量前景/插值预处理（保留抗锯齿，不做破坏性二值化）。"""
    if crop_rgb is None or not hasattr(crop_rgb, "shape") or crop_rgb.size == 0:
        return np.zeros((48, 64, 3), dtype=np.uint8)
    rgb = crop_rgb if crop_rgb.ndim == 3 else cv2.cvtColor(crop_rgb, cv2.COLOR_GRAY2RGB)
    rgb = np.ascontiguousarray(rgb[:, :, :3])
    h, w = rgb.shape[:2]
    if h < 3 or w < 3:
        return np.zeros((48, 64, 3), dtype=np.uint8)

    if kind in ("atk", "hp_unit", "unit"):
        # 随从蓝剑/红盾：剥离外圈金边尖角，2x 放大，对 Buff 亮绿字做亮度提纯，保留白字与受伤红字描边
        inner = rgb[int(0.14 * h):max(int(0.14 * h) + 2, int(0.88 * h)),
                    int(0.16 * w):max(int(0.16 * w) + 2, int(0.84 * w))]
        if inner.size == 0 or inner.shape[0] < 3 or inner.shape[1] < 3:
            inner = rgb
        up = cv2.resize(inner, (max(12, inner.shape[1] * 2), max(12, inner.shape[0] * 2)),
                        interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(up, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        is_green = (hue >= 32) & (hue <= 90) & (sat > 90) & (val > 115)
        if float(is_green.mean()) > 0.04:
            g_w = (np.clip((sat - 70.0) / 80.0, 0.0, 1.0)
                   * np.clip((val - 100.0) / 80.0, 0.0, 1.0)
                   * ((hue >= 30) & (hue <= 92)).astype(np.float32))
            out = np.clip(up.astype(np.float32) * 0.35 + g_w[:, :, None] * 180.0, 0.0, 255.0).astype(np.uint8)
            return out
        return up

    if kind == "hand_name":
        # 手牌顶部中文卡名条：不做预放大（_prep_bgr 直接按目标高度等比缩放，实测 48×160 命中率与 48×220 相同，单张 ~2.3ms）
        return rgb

    if kind in ("pp", "pp_max"):
        # PP 数值框：3x 立方插值放大（保留 '/' 细斜线），不压窄
        return cv2.resize(rgb, (max(12, w * 3), max(12, h * 3)), interpolation=cv2.INTER_CUBIC)

    # stat / hp / amulet_cd：3x 放大（Padding 在统一 resize_to_rec 中完成，减少一次 copyMakeBorder）
    return cv2.resize(rgb, (max(12, w * 3), max(12, h * 3)), interpolation=cv2.INTER_CUBIC)


class FastRecOCR:
    """RapidOCR Rec-Only 批量识别器：直接调用 internal text_recognizer，完全跳过 Det 与 Cls。"""

    def __init__(self, intra_threads: Optional[int] = None, batch_num: int = 32):
        self._rec = None
        self._intra_threads = intra_threads or min(8, os.cpu_count() or 4)
        self._batch_num = int(batch_num)

    def _get_rec(self):
        if self._rec is None:
            from rapidocr_onnxruntime import RapidOCR
            try:
                eng = RapidOCR(use_angle_cls=False, intra_op_num_threads=self._intra_threads)
            except TypeError:
                eng = RapidOCR(use_angle_cls=False)
            rec = getattr(eng, "text_recognizer", None)
            if rec is None:
                raise RuntimeError("RapidOCR 缺少 text_recognizer 接口")
            if hasattr(rec, "rec_batch_num"):
                rec.rec_batch_num = self._batch_num
            self._rec = rec
            # 轻预热
            try:
                self._rec([np.zeros((48, 64, 3), dtype=np.uint8)])
            except Exception:
                pass
        return self._rec

    @staticmethod
    def _prep_bgr(rgb: np.ndarray, target_h: int = 48, max_w: int = 76, pad: int = 6) -> np.ndarray:
        h, w = rgb.shape[:2]
        inner_h = max(16, target_h - 2 * pad)
        tw = max(16, min(max_w - 2 * pad, int(round(w * (inner_h / float(max(1, h)))))))
        sm = cv2.resize(rgb, (tw, inner_h), interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(sm, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return cv2.cvtColor(padded, cv2.COLOR_RGB2BGR)

    def predict_batch(
        self,
        crops_rgb: Sequence[np.ndarray],
        kinds: Optional[Sequence[str]] = None,
        target_h: int = 48,
    ) -> List[Tuple[str, float]]:
        n = len(crops_rgb)
        out: List[Tuple[str, float]] = [("", 0.0) for _ in range(n)]
        if n == 0:
            return out
        rec = self._get_rec()
        # 按宽度上限分组（pp 宽字块 max_w=128；中文卡名条 max_w=384；单/双数字窄框 max_w=76），
        # 避免 1 个宽框把整批 pad 宽拖慢 3 倍
        groups: Dict[str, Tuple[List[int], List[np.ndarray]]] = {
            "pp": ([], []), "name": ([], []), "narrow": ([], []),
        }
        group_cfg = {"pp": (128, 4), "name": (160, 4), "narrow": (76, 6)}
        for i, raw_c in enumerate(crops_rgb):
            if raw_c is None or not hasattr(raw_c, "shape") or raw_c.size == 0 or raw_c.shape[0] < 3 or raw_c.shape[1] < 3:
                continue
            k = kinds[i] if (kinds is not None and i < len(kinds)) else "stat"
            enh = enhance_crop_for_rec(raw_c, kind=k)
            g = "pp" if k == "pp" else ("name" if k == "hand_name" else "narrow")
            mw, pd = group_cfg[g]
            groups[g][0].append(i)
            groups[g][1].append(self._prep_bgr(enh, target_h=target_h, max_w=mw, pad=pd))

        for g in ("pp", "name", "narrow"):
            idxs, imgs = groups[g]
            if not imgs:
                continue
            res, _ = rec(imgs)
            for idx, r in zip(idxs, res or []):
                try:
                    out[idx] = (str(r[0]).strip(), round(float(r[1]), 4))
                except Exception:
                    continue
        return out


# ---------------------------------------------------------------------------
# 解析辅助
# ---------------------------------------------------------------------------
_FIX_MAP = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "l": "1", "I": "1", "|": "1",
                          "S": "5", "B": "8", "g": "9", "Z": "2", "z": "2", "\\": "/"})


def _clean_digits(text: str) -> str:
    t = str(text or "").strip().translate(_FIX_MAP)
    t = t.replace(" ", "")
    return "".join(ch for ch in t if ch.isdigit())


def parse_int(text: str, default: Optional[int] = None, lo: Optional[int] = None,
              hi: Optional[int] = None) -> Optional[int]:
    """把 CRNN 文本解析为整数（仅取数字字符）。"""
    t = str(text or "").strip().translate(_FIX_MAP).replace(" ", "")
    m = re.search(r"\d+", t)
    if not m:
        if default is not None:
            return default
        return None
    v = int(m.group(0))
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def parse_pp(text: str, orbs_lit: Optional[int] = None, max_pp_default: Optional[int] = None) -> Tuple[Optional[int], Optional[int]]:
    """解析能量点 "X/Y"。

    边界收紧：
    - cur 仅当**明确有 `/` 且斜杠左侧是数字**时才取解析值；无斜杠的孤立单数字串绝不臆断赋给 cur
      （如 "/6" → (None, 6)，绝不误判成 6/6；"3" → cur 保持 None，仅作 max 候选）。
    - orbs_lit 作为 cur 的辅助约束/兜底：cur 缺失（None）时用 orbs_lit 兜底；orbs_lit == 0 时强制 cur = 0。
    - 返回 (pp, max_pp)；无法解析的项为 None。
    """
    t_raw = str(text or "").strip().translate(_FIX_MAP)
    t = re.sub(r"[^0-9/]", "", t_raw)
    cur: Optional[int] = None
    mx: Optional[int] = None
    if "/" in t:
        left, right = t.split("/", 1)
        if left != "" and left.isdigit():
            cur = int(left)
        right_digits = re.sub(r"\D", "", right)
        if right_digits != "":
            mx = int(right_digits)
    elif re.fullmatch(r"0\d{1,2}", t) and 1 <= int(t[1:]) <= 10:
        # "03" -> 0/3，"010" -> 0/10（SVWB 中 PP 不存在 0 开头的两位数）
        cur = 0
        mx = int(t[1:])
    elif re.match(r"^(\d{1,2})\s*[._:\-\s]\s*(\d{1,2})$", t_raw):
        m_pair = re.match(r"^(\d{1,2})\s*[._:\-\s]\s*(\d{1,2})$", t_raw)
        if m_pair:
            a, b = int(m_pair.group(1)), int(m_pair.group(2))
            if 0 <= a <= 10 and 1 <= b <= 10 and a <= b:
                cur, mx = a, b
    elif t.isdigit():
        # 无斜杠：孤立数字串无法区分 X/Y，不臆断 cur；只把它当作 max 候选（0..10 合法范围）
        v = int(t)
        if len(t) <= 2 and 0 <= v <= 10:
            mx = v
    if cur is not None:
        cur = max(0, min(10, cur))
    if mx is not None:
        mx = max(0, min(10, mx))
    if orbs_lit is not None:
        o = max(0, min(10, int(orbs_lit)))
        if o <= 0:
            cur = 0  # 能量球全暗 → pp 必为 0（忽略误读的 cur）
        elif cur is None:
            cur = o  # cur 缺失（含 "/6" 场景）→ 用亮球数兜底，而不是把 max 当 cur
    if cur is not None and mx is not None and cur > mx and mx > 0:
        cur = mx
    return cur, mx


if __name__ == "__main__":
    net = DigitCRNNNet()
    print("params:", net.count_params())