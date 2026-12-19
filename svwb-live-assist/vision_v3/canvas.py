"""模块 0：画布净化（去标题栏/黑边/留白）+ 精确 16:9 safe_box。

设计要点:
  * 不拉伸、不裁剪游戏内容；仅裁掉窗口标题栏/纯黑边/纯色留白。
  * safe_box 是 clean_rgb 内最大的居中等比 16:9 区域 (ox, oy, sw, sh)：
      - 16:9（误差 3% 内）: 铺满 clean
      - 宽屏 (>16:9, 如 21:9 / MuMu 2560x1372): 高度铺满，水平居中 (dock_mode='wide')
      - 窄屏 (<16:9, 如 4:3): 宽度铺满，垂直居中 (dock_mode='tall')
  * HUD 元素按“边缘停靠”锚定（左/右贴 safe_box 左右边，上/下贴 clean 上下边），
    场面双排轨道用 safe_box 的 sy∈[0.19,0.43] / [0.43,0.67]、sx∈[0.14,0.86]。
  * 所有坐标单位均为像素；不修改输入数组。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import cv2
import numpy as np

TARGET_AR = 16.0 / 9.0


@dataclass
class CanvasCtx:
    W: int                 # clean 宽
    H: int                 # clean 高
    ox: float              # safe_box 左上 x（clean 像素）
    oy: float
    sw: float              # safe_box 宽（= UI 缩放基准）
    sh: float
    dock_mode: str         # safe16x9 | wide | tall
    title_bar_px: int      # 被裁掉的上边缘高度（原始像素）
    border_px: Tuple[int, int, int, int]  # 额外裁掉 (left, top, right, bottom)（黑边）
    orig_w: int
    orig_h: int

    # ---- 归一化坐标换算 ----
    def sbox(self) -> Tuple[int, int, int, int]:
        return int(round(self.ox)), int(round(self.oy)), int(round(self.sw)), int(round(self.sh))

    def px(self, sx: float, sy: float) -> Tuple[float, float]:
        return self.ox + sx * self.sw, self.oy + sy * self.sh

    def sx_to_px(self, sx: float) -> float:
        return self.ox + sx * self.sw

    def sy_to_px(self, sy: float) -> float:
        return self.oy + sy * self.sh

    def rect(self, sx0: float, sy0: float, sx1: float, sy1: float) -> Tuple[int, int, int, int]:
        x0, y0 = self.px(sx0, sy0)
        x1, y1 = self.px(sx1, sy1)
        x0 = max(0, min(self.W, int(round(x0))))
        x1 = max(0, min(self.W, int(round(x1))))
        y0 = max(0, min(self.H, int(round(y0))))
        y1 = max(0, min(self.H, int(round(y1))))
        return x0, y0, x1, y1

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["safe_box"] = [round(self.ox, 2), round(self.oy, 2), round(self.sw, 2), round(self.sh, 2)]
        d["border_px"] = list(self.border_px)
        return d


# ---------------------------------------------------------------------------
# 边缘净化
# ---------------------------------------------------------------------------
def _row_stats(gray: np.ndarray):
    return gray.mean(axis=1), gray.std(axis=1)


def detect_title_bar(rgb: np.ndarray) -> int:
    """检测顶部窗口标题栏/纯色条高度（像素）。没有则返回 0。

    兼容两种标题栏：
      * 亮色（Windows 经典白色标题栏，约 243 均值，含标题文字行 std 稍高）
      * 暗色（纯黑/深灰，约 20 均值、std 很小）
    """
    H, W = rgb.shape[:2]
    if H < 80:
        return 0
    lim = min(90, H // 4)
    if lim <= 14:
        return 0
    # 仅顶部 lim 行且按列 1/4 抽样计算行均值/标准差：标题栏判定结果不变，std 开销从 ~13ms 降到 ~2ms
    gray_head = cv2.cvtColor(rgb[:lim], cv2.COLOR_RGB2GRAY)[:, ::4]
    rm = gray_head.mean(axis=1)
    rs = gray_head.std(axis=1)
    rm_full = np.zeros(lim, dtype=rm.dtype); rs_full = np.zeros(lim, dtype=rs.dtype)
    rm_full[:len(rm)] = rm; rs_full[:len(rs)] = rs
    rm, rs = rm_full, rs_full

    # --- 亮色标题栏 ---
    head = rm[2:min(12, lim)]
    if head.size and float(np.mean(head > 200)) >= 0.8:
        # 从 11 行起，找第一段连续 3 行均值 < 175 的内容起始
        for y in range(11, lim - 2):
            if rm[y] < 175 and rm[y + 1] < 175 and rm[y + 2] < 175:
                # 标题栏内部到 y 之前应保持亮（允许文字行）
                if float(np.mean(rm[2:y] > 185)) >= 0.75:
                    return int(y)
    # --- 暗色标题栏 ---
    if head.size and float(np.mean((rm[2:min(12, lim)] < 24) & (rs[2:min(12, lim)] < 10))) >= 0.8:
        for y in range(10, lim - 2):
            seg = rs[y:y + 3]
            if float(np.max(seg)) > 14 or float(np.max(rm[y:y + 3])) > 40:
                if float(np.mean((rm[2:y] < 30))) >= 0.8:
                    return int(y)
    return 0


def detect_black_borders(rgb: np.ndarray) -> Tuple[int, int, int, int]:
    """检测纯黑留边 (left, top, right, bottom)。游戏画面内也有黑底，故要求极暗且极平。"""
    H, W = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lim_x = max(1, int(W * 0.08))
    lim_y = max(1, int(H * 0.08))

    def _is_black_line(vals: np.ndarray) -> bool:
        return vals.size > 0 and float(vals.mean()) < 14 and float(vals.std()) < 7

    left = 0
    while left < lim_x and _is_black_line(gray[:, left]):
        left += 1
    right = 0
    while right < lim_x and _is_black_line(gray[:, W - 1 - right]):
        right += 1
    top = 0
    while top < lim_y and _is_black_line(gray[top, :]):
        top += 1
    bottom = 0
    while bottom < lim_y and _is_black_line(gray[H - 1 - bottom, :]):
        bottom += 1
    # 防呆：最多各裁 8%，且不能把整幅图裁没
    return left, top, right, bottom


# ---------------------------------------------------------------------------
# safe_box
# ---------------------------------------------------------------------------
def compute_safe_box(W: int, H: int) -> Tuple[float, float, float, float, str]:
    ar = W / float(H)
    if abs(ar - TARGET_AR) / TARGET_AR <= 0.03:
        return 0.0, 0.0, float(W), float(H), "safe16x9"
    if ar > TARGET_AR:  # 宽屏：高铺满，水平居中
        sh = float(H)
        sw = sh * TARGET_AR
        ox = (W - sw) / 2.0
        return ox, 0.0, sw, sh, "wide"
    # 窄屏：宽铺满，垂直居中
    sw = float(W)
    sh = sw / TARGET_AR
    oy = (H - sh) / 2.0
    return 0.0, oy, sw, sh, "tall"


def prepare_canvas(img_rgb: np.ndarray, trim_borders: bool = True) -> Tuple[np.ndarray, CanvasCtx]:
    """输入 RGB uint8 全帧画面，返回 (clean_rgb, CanvasCtx)。

    clean_rgb 为原图去掉标题栏/黑边后的视图（不缩放、不改色）。
    """
    if img_rgb is None or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("prepare_canvas expects RGB uint8 HxWx3")
    if img_rgb.dtype != np.uint8:
        img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)
    orig_h, orig_w = img_rgb.shape[:2]
    tb = detect_title_bar(img_rgb)
    view = img_rgb[tb:] if tb > 0 else img_rgb

    bl = bt = br = bb = 0
    if trim_borders:
        bl, bt, br, bb = detect_black_borders(view)
        # 顶部黑边不应与标题栏重复裁切；若顶边是游戏暗场（std 不低）不会误判
        view = view[bt:view.shape[0] - bb, bl:view.shape[1] - br]

    H, W = view.shape[:2]
    ox, oy, sw, sh, mode = compute_safe_box(W, H)
    ctx = CanvasCtx(
        W=W, H=H, ox=ox, oy=oy, sw=sw, sh=sh, dock_mode=mode,
        title_bar_px=tb, border_px=(bl, bt, br, bb), orig_w=orig_w, orig_h=orig_h,
    )
    return view, ctx


# ---------------------------------------------------------------------------
# 评测/可视化小工具
# ---------------------------------------------------------------------------
def to_bgr(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def draw_safe_box(rgb: np.ndarray, ctx: CanvasCtx, color=(0, 255, 255)) -> np.ndarray:
    out = rgb.copy()
    x0 = int(round(ctx.ox)); y0 = int(round(ctx.oy))
    x1 = int(round(ctx.ox + ctx.sw)); y1 = int(round(ctx.oy + ctx.sh))
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), color, 2)
    return out


if __name__ == "__main__":
    import os, sys, glob
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples", "eval_frames")
    for p in sorted(glob.glob(os.path.join(src, "*.png"))):
        bgr = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        clean, ctx = prepare_canvas(rgb)
        print(os.path.basename(p), ctx.to_dict())