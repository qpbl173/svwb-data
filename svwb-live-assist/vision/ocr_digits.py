# -*- coding: utf-8 -*-
"""数字 OCR：基于 rapidocr-onnxruntime 识别画面中的 HP / PP / EP / 手牌数 / 牌库数 / 墓地数 / 攻防 / 倒数等。

识别失败一律返回 None（不抛异常），由调用方回落至追踪器上一帧状态或供用户手动修正。
"""
from __future__ import annotations

import os
import re
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_INT_RE = re.compile(r"\d+")


def extract_ints(text: str) -> List[int]:
    if not text:
        return []
    return [int(x) for x in _INT_RE.findall(str(text))]


class OCRDigits:
    """RapidOCR 封装。首次实际识别时才初始化模型，避免服务启动等待过久。"""

    def __init__(self):
        self._engine = None
        self._crop_engine = None
        self._lock = threading.Lock()
        self._init_error: Optional[str] = None

    def _get_engine(self, crop_mode: bool = False):
        attr = "_crop_engine" if crop_mode else "_engine"
        if getattr(self, attr) is None:
            with self._lock:
                if getattr(self, attr) is None:
                    try:
                        from rapidocr_onnxruntime import RapidOCR
                        n_thr = min(8, os.cpu_count() or 4)
                        base_kw = {"use_angle_cls": False}
                        if crop_mode:
                            # 小区域单数字检测：默认 box_thresh 过高会漏掉单个“2”“5”，降低阈值提高召回
                            base_kw.update({"text_score": 0.30, "box_thresh": 0.20, "unclip_ratio": 2.0})
                        try:
                            eng = RapidOCR(intra_op_num_threads=n_thr, **base_kw)
                        except TypeError:
                            try:
                                eng = RapidOCR(**base_kw)
                            except TypeError:
                                eng = RapidOCR()
                        setattr(self, attr, eng)
                    except Exception as exc:  # noqa: BLE001
                        self._init_error = f"OCR 初始化失败：{exc}"
                        raise
        return getattr(self, attr)

    @property
    def available(self) -> bool:
        try:
            self._get_engine()
            return True
        except Exception:
            return False

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    @staticmethod
    def _normalize_result(res) -> List[dict]:
        out: List[dict] = []
        if not res:
            return out
        for item in res:
            try:
                box, text, score = item[0], item[1], item[2]
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                out.append({
                    "text": str(text).strip(),
                    "score": round(float(score), 4),
                    "box": [min(xs), min(ys), max(xs), max(ys)],  # 像素 x0,y0,x1,y1
                    "ints": extract_ints(str(text)),
                })
            except Exception:
                continue
        return out

    def recognize(self, frame_rgb: np.ndarray, max_side: int = 1600) -> List[dict]:
        """识别整帧文字，返回 [{text, score, box:[x0,y0,x1,y1], ints}]；失败返回 []。"""
        if frame_rgb is None or getattr(frame_rgb, "size", 0) == 0:
            return []
        try:
            img = frame_rgb
            h, w = img.shape[:2]
            if max(h, w) > max_side:
                s = max_side / float(max(h, w))
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            engine = self._get_engine()
            # RapidOCR 接受 RGB / BGR ndarray；内部按图像处理，数值识别对通道顺序不敏感
            res, _elapse = engine(img)
            return self._normalize_result(res)
        except Exception:
            return []

    def recognize_crop(self, crop_rgb: np.ndarray, upscale: int = 2) -> List[dict]:
        """识别单块小区域（自动放大 2 倍提升小字号数字召回）。"""
        if crop_rgb is None or getattr(crop_rgb, "size", 0) == 0 or crop_rgb.shape[0] < 4 or crop_rgb.shape[1] < 4:
            return []
        try:
            h, w = crop_rgb.shape[:2]
            if upscale > 1:
                crop_rgb = cv2.resize(crop_rgb, (w * upscale, h * upscale), interpolation=cv2.INTER_CUBIC)
            engine = self._get_engine(crop_mode=True)
            res, _elapse = engine(crop_rgb)
            return self._normalize_result(res)
        except Exception:
            return []

    def recognize_montage(self, crops_rgb: Sequence[np.ndarray], upscale: int = 3, cols: int = 2,
                          pad: int = 10) -> List[List[dict]]:
        """把多块小 ROI 拼成一张大图只做一次 OCR，返回与 crops_rgb 等长的识别结果列表。

        用于整帧 OCR 漏掉的小字号数字（EP/SEP/手牌数/墓地数等），比逐块调用 OCR 更快。
        失败时各块返回空列表，不抛异常。
        """
        n = len(crops_rgb)
        out: List[List[dict]] = [[] for _ in range(n)]
        if n == 0:
            return out
        try:
            tiles: List[Tuple[np.ndarray, int, int, int, int, int]] = []
            for i, c in enumerate(crops_rgb):
                if c is None or getattr(c, "size", 0) == 0 or c.shape[0] < 3 or c.shape[1] < 3:
                    continue
                h, w = c.shape[:2]
                big = cv2.resize(c, (max(4, w * upscale), max(4, h * upscale)), interpolation=cv2.INTER_CUBIC)
                tiles.append((big, i, 0, 0, big.shape[1], big.shape[0]))
            if not tiles:
                return out
            cols = max(1, int(cols))
            rows = (len(tiles) + cols - 1) // cols
            cell_w = max(t[4] for t in tiles) + pad * 2
            cell_h = max(t[5] for t in tiles) + pad * 2
            canvas = np.full((rows * cell_h, cols * cell_w, 3), 12, dtype=np.uint8)
            placed = []
            for k, (big, orig_i, _x, _y, bw, bh) in enumerate(tiles):
                r, cidx = divmod(k, cols)
                ox = cidx * cell_w + (cell_w - bw) // 2
                oy = r * cell_h + (cell_h - bh) // 2
                canvas[oy:oy + bh, ox:ox + bw] = big
                placed.append((orig_i, ox, oy, ox + bw, oy + bh))
            engine = self._get_engine(crop_mode=True)
            res, _elapse = engine(canvas)
            dets = self._normalize_result(res)
            for d in dets:
                bx0, by0, bx1, by1 = d["box"]
                cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                for orig_i, ox0, oy0, ox1, oy1 in placed:
                    if ox0 <= cx <= ox1 and oy0 <= cy <= oy1:
                        nd = dict(d)
                        nd["box"] = [(bx0 - ox0) / max(1, ox1 - ox0), (by0 - oy0) / max(1, oy1 - oy0),
                                     (bx1 - ox0) / max(1, ox1 - ox0), (by1 - oy0) / max(1, oy1 - oy0)]
                        out[orig_i].append(nd)
                        break
            for lst in out:
                lst.sort(key=lambda d: d["box"][0])
            return out
        except Exception:
            return out

    def recognize_text_batch(self, crops_rgb: Sequence[np.ndarray], target_h: int = 48) -> List[Tuple[str, float]]:
        """跳过检测阶段，直接批量调用 text_recognizer 识别已裁剪的紧凑单行字块（~5–15ms）。"""
        n = len(crops_rgb)
        out: List[Tuple[str, float]] = [("", 0.0) for _ in range(n)]
        if n == 0:
            return out
        try:
            engine = self._get_engine(crop_mode=False)
            rec = getattr(engine, "text_recognizer", None)
            if rec is None:
                # 兼容极老版本无直调识别器的回退
                toks_list = self.recognize_montage(crops_rgb, upscale=3, cols=min(4, max(1, n)))
                for i, ts in enumerate(toks_list):
                    if ts:
                        out[i] = (" ".join(t["text"] for t in ts), float(max(t.get("score", 0.0) for t in ts)))
                return out
            imgs: List[np.ndarray] = []
            valid_idx: List[int] = []
            for idx, c in enumerate(crops_rgb):
                if c is None or getattr(c, "size", 0) == 0 or c.shape[0] < 3 or c.shape[1] < 3:
                    continue
                rgb = c if c.ndim == 3 else cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
                rgb = np.ascontiguousarray(rgb[:, :, :3])
                ch, cw = rgb.shape[:2]
                if target_h > 0:
                    tw = max(target_h, int(round(cw * (target_h / float(max(1, ch)))))) if cw > ch else target_h
                    bgr = cv2.cvtColor(cv2.resize(rgb, (tw, target_h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
                else:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                imgs.append(bgr)
                valid_idx.append(idx)
            if not imgs:
                return out
            res, _ = rec(imgs)
            for idx, r in zip(valid_idx, res or []):
                try:
                    out[idx] = (str(r[0]).strip(), float(r[1]))
                except Exception:
                    continue
            return out
        except Exception:
            return out

    def read_int(self, frame_rgb: np.ndarray, rect: Sequence[float], index: int = 0, upscale: int = 2) -> Optional[int]:
        """从图像归一化矩形区域中读取整数；失败返回 None。index 用于 PP "5/7" 这类多数字文本。"""
        try:
            h, w = frame_rgb.shape[:2]
            x, y, rw, rh = rect
            x0 = int(max(0, min(w - 1, round(x * w))))
            y0 = int(max(0, min(h - 1, round(y * h))))
            x1 = int(max(x0 + 1, min(w, round((x + rw) * w))))
            y1 = int(max(y0 + 1, min(h, round((y + rh) * h))))
            crop = frame_rgb[y0:y1, x0:x1]
            items = self.recognize_crop(crop, upscale=upscale)
            nums: List[int] = []
            for it in items:
                nums.extend(it["ints"])
            if not nums:
                return None
            if index < 0:
                index = len(nums) + index
            if 0 <= index < len(nums):
                return int(nums[index])
            return None
        except Exception:
            return None

    def recognize_scaled(self, crop_rgb: np.ndarray, scale: int = 4, mode: str = "cubic") -> List[dict]:
        """实机 HUD 小字段 OCR：放大拼接预处理后再识别（不修改原图）。

        mode:
          - cubic     : 4~5 倍 INTER_CUBIC 放大（默认，对艺术数字/斜杠召回最好）
          - gray      : 灰度 + CLAHE(2.5) + 5 倍放大（低对比/金色描边数字补充）
          - white     : 高亮低饱和白字掩膜（能量点/盾牌数字补充）
        失败返回 []。
        """
        if crop_rgb is None or getattr(crop_rgb, "size", 0) == 0 or crop_rgb.shape[0] < 3 or crop_rgb.shape[1] < 3:
            return []
        try:
            c = crop_rgb
            if c.ndim == 2:
                c = cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
            c = np.ascontiguousarray(c[:, :, :3])
            if mode == "gray":
                g = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
                g = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(g)
                g = cv2.resize(g, (max(4, g.shape[1] * scale), max(4, g.shape[0] * scale)),
                               interpolation=cv2.INTER_CUBIC)
                c = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
            elif mode == "white":
                hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
                m = ((hsv[:, :, 2] > 160) & (hsv[:, :, 1] < 120)).astype(np.uint8) * 255
                m = cv2.bitwise_not(m)
                m = cv2.resize(m, (max(4, m.shape[1] * scale), max(4, m.shape[0] * scale)),
                               interpolation=cv2.INTER_CUBIC)
                c = cv2.cvtColor(m, cv2.COLOR_GRAY2RGB)
            else:
                c = cv2.resize(c, (max(4, c.shape[1] * scale), max(4, c.shape[0] * scale)),
                               interpolation=cv2.INTER_CUBIC)
            return self.recognize_crop(c, upscale=1)
        except Exception:
            return []

    def read_pair(self, frame_rgb: np.ndarray, rect: Sequence[float]) -> Tuple[Optional[int], Optional[int]]:
        """读取 "当前/最大" 这类数值对（如 PP 5/7），失败返回 (None, None)。"""
        try:
            h, w = frame_rgb.shape[:2]
            x, y, rw, rh = rect
            x0 = int(max(0, min(w - 1, round(x * w))))
            y0 = int(max(0, min(h - 1, round(y * h))))
            x1 = int(max(x0 + 1, min(w, round((x + rw) * w))))
            y1 = int(max(y0 + 1, min(h, round((y + rh) * h))))
            items = self.recognize_crop(frame_rgb[y0:y1, x0:x1], upscale=2)
            for it in items:
                txt = it["text"]
                m = re.search(r"(\d+)\s*[/／]\s*(\d+)", txt)
                if m:
                    return int(m.group(1)), int(m.group(2))
                nums = it["ints"]
                if len(nums) >= 2:
                    return int(nums[0]), int(nums[1])
            # 回退：两段文字各一个数字
            all_nums = [n for it in items for n in it["ints"]]
            if len(all_nums) >= 2:
                return int(all_nums[0]), int(all_nums[1])
            return None, None
        except Exception:
            return None, None


def tokens_in_rect(dets: Sequence[dict], rect: Sequence[float], min_overlap: float = 0.35) -> List[dict]:
    """筛选中心点/主要面积落在给定归一化矩形内的 OCR 结果。"""
    x, y, w, h = rect
    x0, y0, x1, y1 = x, y, x + w, y + h
    out = []
    for d in dets:
        bx0, by0, bx1, by1 = d["box"]
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        # 以中心点落在矩形内为准（OCR 文本可能略超出小 ROI）
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            out.append(d)
    return out


def tokens_to_ints(dets: Sequence[dict]) -> List[int]:
    nums: List[int] = []
    for d in dets:
        nums.extend(int(x) for x in d.get("ints", []))
    return nums
