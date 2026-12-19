"""vision_v3 —— 推倒重做的实机视觉内核（0 YOLO / 0 人工标注 / 1D 轨道切槽 + 局部特征匹配）。

模块划分:
  canvas.py           画布净化 + 16:9 safe_box（本文件）
  probe_mumu_capture.py MuMu 窗口捕获探针（无窗口句柄也能裁剪）
  phase_router.py     mulligan / match_intro / battle / non_battle 路由
  hud_v3.py           HUD 精读（HP/PP/EP/SEP/统计条/额外能量点）
  board_segmenter.py  1D 轨道切槽 + 随从/护符判别 + 攻防/倒数读数
  local_matcher.py    DINOv2 Dense-Patch 局部块匹配（A/B 方案）
  hand_parser.py      绿球锚定手牌解析 + 三路融合
  eval_v3.py          17 帧全真机评测 + 叠加图 + 报告
"""

__version__ = "3.0.0"