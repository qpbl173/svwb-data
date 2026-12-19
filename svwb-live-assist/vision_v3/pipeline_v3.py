# -*- coding: utf-8 -*-
"""Vision v3 统一管线：zero-YOLO / zero-ultralytics。

对外契约与 vision_v2.pipeline_v2.VisionPipelineV2 / vision.pipeline.VisionPipeline 对齐：
    parse_frame(frame_rgb, state=None, deck_ids=None, opp_class_id=None,
                use_ocr=True, debug=False, use_cache=True) -> (raw, boxes, meta)

特性：
- 启动预热 warmup()：加载 DINOv2 Dense-Patch 模板索引、RapidOCR、DigitCRNN/FastRecOCR；
- 4 区域缩略图帧差缓存：静止画面直接复用上一次识别结果（< 20 ms）；
- mulligan 阶段：绿球锚定 4 个起手卡槽 + LocalMatcher（主卡组白名单）+ 顶部卡名 OCR 三路融合；
- 随从异常读数过滤：超出卡表进化后数值 +8 且无「FastRec+CRNN 双路高置信一致」→ 回落卡表；
  场中实体 hp == 0 → 回落卡表或上一帧有效值；
- 懒加载 .ocr / .card_index 属性以兼容 server.DeckScanner。
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_v3.canvas import CanvasCtx, prepare_canvas  # noqa: E402
from vision_v3.phase_router import CLASS_ALIASES, MULLIGAN_KEYS, _ocr_items, route_phase  # noqa: E402
from vision_v3.hud_v3 import _parse_int, extract_hud  # noqa: E402
from vision_v3.board_segmenter import segment_board  # noqa: E402
from vision_v3.local_matcher import (  # noqa: E402
    LocalMatcher, encode_dense, get_matcher, match_board, QUERY_RECTS,
)
from vision_v3.hand_parser import (  # noqa: E402
    _ocr_costs, fuse_hand_slot, parse_hand,
)

try:
    from advisor import CARD_META as _ADV_CARD_META
except Exception:  # noqa: BLE001
    _ADV_CARD_META = {}

CLASS_NAME = {0: "中立", 1: "精灵", 2: "皇家护卫", 3: "巫师", 4: "龙族", 5: "梦魇", 6: "主教", 7: "超越者"}
VALID_CLASS = (1, 2, 3, 4, 5, 6, 7)


def _box_norm(box: Sequence[float], W: int, H: int) -> List[float]:
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    return [round(max(0.0, min(1.0, x0 / W)), 5), round(max(0.0, min(1.0, y0 / H)), 5),
            round(max(0.0, min(1.0, (x1 - x0) / W)), 5), round(max(0.0, min(1.0, (y1 - y0) / H)), 5)]


def _add_box(boxes: List[dict], key: str, label: str, rect: Sequence[float], kind: str, **extra):
    b = {"key": key, "label": label, "rect": [round(float(v), 5) for v in rect], "kind": kind}
    b.update(extra)
    boxes.append(b)


# ---------------------------------------------------------------------------
# Vision v3 防抖器：复用 v2 分域状态机，补齐 v3 新增字段透传与守护态签名
# ---------------------------------------------------------------------------
from vision_v2.pipeline_v2 import FrameDebouncerV2 as _FrameDebouncerV2  # noqa: E402


class FrameDebouncerV3(_FrameDebouncerV2):
    """在 v2 分域 2 帧防抖基础上：
    - me_hand 域透传 hand_compact / hand_d_med（收起态手牌锁在线上生效）；
    - me_board / opp_board 签名纳入 guarded，守护状态变化及时触发提交。"""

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
                bool(x.get("guarded", False)),
            ])
        return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _extract_domains(raw: dict) -> Dict[str, Tuple[Optional[str], Any]]:
        ext = _FrameDebouncerV2._extract_domains(raw)
        me = raw.get("me") if isinstance(raw.get("me"), dict) else {}
        # 随从签名：用 v3 签名（含 guarded）重算棋盘域
        mb_val = ext.get("me_board", (None, None))[1]
        ob_val = ext.get("opp_board", (None, None))[1]
        if mb_val is not None:
            ext["me_board"] = (FrameDebouncerV3._board_sig(mb_val), mb_val)
        if ob_val is not None:
            ext["opp_board"] = (FrameDebouncerV3._board_sig(ob_val), ob_val)
        # me_hand 域：完整透传 compact / d_med，并将 compact 纳入签名以便切换时提交
        mh_sig, mh_val = ext.get("me_hand", (None, None))
        if mh_val is not None:
            mh_val = dict(mh_val)
            mh_val["hand_compact"] = bool(me.get("hand_compact"))
            mh_val["hand_d_med"] = me.get("hand_d_med")
            mh_sig = json.dumps([mh_val.get("hand") or [], mh_val["hand_compact"]],
                                separators=(",", ":"))
            ext["me_hand"] = (mh_sig, mh_val)
        return ext

    @staticmethod
    def signature(raw: dict) -> str:
        if not isinstance(raw, dict):
            return ""
        ext = FrameDebouncerV3._extract_domains(raw)
        return json.dumps({k: v[0] for k, v in ext.items()}, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"))

    @staticmethod
    def _apply_domain_to_raw(target: dict, domain: str, val: Any):
        _FrameDebouncerV2._apply_domain_to_raw(target, domain, val)
        if domain == "me_hand" and isinstance(val, dict):
            me = target.setdefault("me", {})
            if "hand_compact" in val:
                me["hand_compact"] = bool(val.get("hand_compact"))
            if "hand_d_med" in val:
                me["hand_d_med"] = val.get("hand_d_med")


class VisionPipelineV3:
    """v3 零 YOLO 视觉管线（与 v1/v2 parse_frame 契约一致）。"""

    def __init__(self, cfg: Optional[dict] = None, matcher: Optional[LocalMatcher] = None,
                 warmup: bool = True):
        self.cfg = cfg or {}
        self._matcher = matcher
        self._ocr = None
        self._card_index = None
        self._frame_cache: Optional[dict] = None
        self._last_board_hp: Dict[Tuple[str, float, int], int] = {}
        self._warmed = False
        if warmup:
            self.warmup()

    # ------------------------------------------------------------------
    # 兼容属性 / 生命周期
    # ------------------------------------------------------------------
    @property
    def matcher(self) -> LocalMatcher:
        if self._matcher is None:
            self._matcher = get_matcher()
        return self._matcher

    @property
    def ocr(self):
        """懒加载兼容 server.DeckScanner(card_index=pipe.card_index, ocr=pipe.ocr)。"""
        if self._ocr is None:
            from vision.ocr_digits import OCRDigits
            self._ocr = OCRDigits()
        return self._ocr

    @property
    def card_index(self):
        if self._card_index is None:
            from vision.card_index import CardIndex
            self._card_index = CardIndex()
        return self._card_index

    def warmup(self) -> dict:
        """服务启动预热：模板索引 + DINOv2 编码 + RapidOCR + DigitCRNN/FastRecOCR。"""
        t0 = time.perf_counter()
        m = self.matcher
        try:
            from vision_v3.hud_v3 import _rapid, _crnn, _fastrec
            _rapid()
            _crnn()
            _fastrec()
        except Exception:  # noqa: BLE001
            pass
        try:
            dummy = np.zeros((224, 224, 3), dtype=np.uint8)
            encode_dense([dummy], device=m.device, batch_size=1)
        except Exception:  # noqa: BLE001
            pass
        self._warmed = True
        return {"ok": True, "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "n_templates": int(len(m.card_id)), "device": m.device}

    def clear_cache(self):
        self._frame_cache = None

    def reset_state(self):
        self._frame_cache = None
        self._last_board_hp = {}

    def update_roi(self, cfg: dict):
        self.cfg = cfg or {}
        self.clear_cache()

    # ------------------------------------------------------------------
    # 4 区域缩略图帧差缓存
    # ------------------------------------------------------------------
    @staticmethod
    def _region_thumbs(frame_rgb: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        """把整帧灰度缩到 160×90，并划分 4 个区域（上 HUD / 对手场面 / 我方场面 / 下 HUD+手牌）。"""
        H, W = frame_rgb.shape[:2]
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        # 4 区域：按 160×90 缩略图坐标切分，覆盖 HUD 与双侧场面
        r0 = small[0:16, 0:160].copy()        # 顶部 HUD / 回合钮 / 对手 HP
        r1 = small[16:45, 0:160].copy()       # 对手场面 + 对手 PP（含最右侧数值/回合钮区）
        r2 = small[45:74, 0:160].copy()       # 我方场面 + 我方 HP/PP
        r3 = small[74:90, 0:160].copy()       # 手牌 + 统计条
        return [r0, r1, r2, r3], (H, W)

    @staticmethod
    def _thumbs_same(prev, cur) -> bool:
        if prev is None or cur is None or len(prev) != len(cur):
            return False
        for a, b in zip(prev, cur):
            if a.shape != b.shape:
                return False
            d = np.abs(b.astype(np.int16) - a.astype(np.int16))
            if int(d.max()) <= 12:
                continue
            # 仅极少量像素有微小压缩噪声判为静止；任何一处显著变化（含小数字变化）即失效
            if not ((float((d > 8).mean()) <= 0.0005) and (int(d.max()) <= 40)):
                return False
        return True

    # ------------------------------------------------------------------
    # mulligan：绿球锚定 4 卡 + LocalMatcher 白名单 + 顶部卡名 OCR
    # ------------------------------------------------------------------
    @staticmethod
    def _mulligan_orbs(clean: np.ndarray, ctx: CanvasCtx) -> List[dict]:
        H, W = clean.shape[:2]
        hsv = cv2.cvtColor(clean, cv2.COLOR_RGB2HSV)
        # 与 hand_parser 一致的暖翠绿费用球色域，避免绿草地背景透绿粘连费用球
        mask = cv2.inRange(hsv, (38, 115, 120), (64, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        n, _l, st, _c = cv2.connectedComponentsWithStats(mask, 8)
        sw, sh = ctx.sw, ctx.sh
        out: List[dict] = []
        for i in range(1, n):
            x, y, w, h, a = [int(v) for v in st[i]]
            af = a / float(sw * sh)
            if af < 0.0006 or af > 0.002:
                continue
            ar = w / max(1.0, h)
            if not (0.75 <= ar <= 1.25):
                continue
            if a / float(max(1, w * h)) < 0.55:
                continue
            wf, hf = w / sw, h / sh
            if not (0.020 <= wf <= 0.035 and 0.036 <= hf <= 0.060):
                continue
            cx = (x + w * 0.5 - ctx.ox) / sw
            cy = (y + h * 0.5 - ctx.oy) / sh
            if not (0.03 <= cx <= 0.85 and 0.08 <= cy <= 0.78):
                continue
            out.append({"cx": float(cx), "cy": float(cy), "w": w, "h": h,
                        "px": (int(x), int(y), int(x + w), int(y + h))})
        out.sort(key=lambda o: (0 if o["cy"] < 0.4 else 1, o["cx"]))
        return out

    def _read_mulligan(self, clean: np.ndarray, ctx: CanvasCtx, ph: dict,
                       deck_ids: Optional[Sequence[int]], class_id: Optional[int],
                       matcher: LocalMatcher) -> dict:
        items = ph.get("_ocr_items") or _ocr_items(clean)
        joined = "".join(str(it.get("text") or "") for it in items)
        first = ph.get("first")
        if first is None:
            if "后手" in joined:
                first = 1
            elif "先手" in joined:
                first = 0
        orbs = self._mulligan_orbs(clean, ctx)
        H, W = clean.shape[:2]
        sw, sh = ctx.sw, ctx.sh
        # 候选白名单：主卡组 + 同职业/中立衍生物；无主卡组时用职业+中立全池（未进化）
        if deck_ids:
            idx = matcher.pool_template_idx(kind="hand", class_id=class_id, candidate_ids=deck_ids)
        else:
            idx = matcher.pool_template_idx(kind="hand", class_id=class_id, candidate_ids=None)
        # 白名单外的同职业/中立全池兜底候选（OCR 卡名在白名单中完全对不上时启用）
        full_ids: List[int] = []
        if deck_ids:
            fidx = matcher.pool_template_idx(kind="hand", class_id=class_id, candidate_ids=None)
            seen_f = set()
            for ti in fidx.tolist():
                cid = int(matcher.card_id[ti])
                if cid not in seen_f:
                    seen_f.add(cid); full_ids.append(cid)
        seen, cand_ids = set(), []
        for ti in idx.tolist():
            cid = int(matcher.card_id[ti])
            if cid not in seen:
                seen.add(cid); cand_ids.append(cid)
        # 过滤 OCR token：卡名条候选（有 CJK 且不含 UI 关键词）
        name_tokens = []
        for it in items:
            txt = str(it.get("text") or "").strip()
            if not txt or any(k in txt for k in MULLIGAN_KEYS + ("对手", "行动顺序", "先手", "后手", "决定", "选择")):
                continue
            if sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff") < 2:
                continue
            name_tokens.append(it)
        cards: List[dict] = []
        arts: List[np.ndarray] = []
        geos: List[dict] = []
        for o in orbs:
            rx0, ry0, rx1, ry1 = o["cx"] + 0.010, o["cy"] + 0.030, o["cx"] + 0.120, o["cy"] + 0.240
            px0 = int(round(ctx.ox + rx0 * sw)); px1 = int(round(ctx.ox + rx1 * sw))
            py0 = int(round(ctx.oy + ry0 * sh)); py1 = int(round(ctx.oy + ry1 * sh))
            px0, px1 = max(0, min(W, px0)), max(0, min(W, px1))
            py0, py1 = max(0, min(H, py0)), max(0, min(H, py1))
            if px1 - px0 < 8 or py1 - py0 < 8:
                continue
            art = np.ascontiguousarray(clean[py0:py1, px0:px1])
            # 顶部卡名条 OCR token：中心约在 (orb.cx + 0.060, orb.cy)
            best_tok, best_d = None, 1e9
            for it in name_tokens:
                dx = float(it["cx"]) - (o["cx"] + 0.060)
                dy = float(it["cy"]) - o["cy"]
                if abs(dx) <= 0.075 and abs(dy) <= 0.032:
                    d = dx * dx + 4.0 * dy * dy
                    if d < best_d:
                        best_d, best_tok = d, it
            arts.append(art)
            geos.append({"orb": o, "art_box": [px0, py0, px1, py1],
                         "ocr_text": str(best_tok["text"]) if best_tok else "",
                         "ocr_conf": float(best_tok.get("conf") or 0.0) if best_tok else 0.0})
        vis_maps: List[Dict[int, float]] = []
        arts_p, cls_p = [], []
        if arts:
            patches, cls, _dev = encode_dense(arts, device=matcher.device, batch_size=max(1, len(arts)))
            arts_p, cls_p = patches, cls
            for i in range(len(arts)):
                vis_maps.append(matcher.score_map(patches[i], cls[i], kind="hand", class_id=class_id,
                                                  candidate_ids=(cand_ids if deck_ids else None)))
        for i, g in enumerate(geos):
            top = fuse_hand_slot(vis_maps[i], g["ocr_text"], None, 0.0, matcher.meta, cand_ids, topk=5)
            best = top[0] if top else None
            # 白名单不含该卡（例如换牌帧卡组先验与画面不符）：OCR 卡名有 >=2 汉字且在白名单无相似项 →
            # 用同职业+中立全池复算，仅当卡名/视觉分明显更优才替换，避免白名单先验误伤真实起手牌。
            if deck_ids and full_ids and best is not None and g["ocr_text"]:
                n_han = sum(1 for ch in g["ocr_text"] if "\u4e00" <= ch <= "\u9fff")
                if n_han >= 2 and float(best.get("name_norm") or 0.0) < 0.30:
                    vis_full = matcher.score_map(arts_p[i], cls_p[i], kind="hand", class_id=class_id,
                                                 candidate_ids=None)
                    top_f = fuse_hand_slot(vis_full, g["ocr_text"], None, 0.0, matcher.meta, full_ids, topk=5)
                    if top_f and (float(top_f[0].get("name_norm") or 0.0) > float(best.get("name_norm") or 0.0) + 0.25
                                  or float(top_f[0].get("score") or 0.0) > float(best.get("score") or 0.0) + 0.20):
                        top, best = top_f, top_f[0]
            if best is None:
                continue
            o = g["orb"]
            cx_full = (ctx.ox + (o["cx"] + 0.060) * sw) / float(W)
            cy_full = (ctx.oy + (o["cy"] + 0.110) * sh) / float(H)
            cards.append({
                "ocr_text": g["ocr_text"], "x": round(cx_full, 4), "y": round(cy_full, 4),
                "card_id": int(best["card_id"]), "name": best["name"],
                "score": float(best["score"]), "confidence": float(best["score"]),
                "visual_norm": best.get("visual_norm"), "name_norm": best.get("name_norm"),
                "art_rect": [round(g["art_box"][0] / W, 5), round(g["art_box"][1] / H, 5),
                             round((g["art_box"][2] - g["art_box"][0]) / W, 5),
                             round((g["art_box"][3] - g["art_box"][1]) / H, 5)],
                "alternatives": top[1:5],
            })
        # 若绿球锚定不足 4 张，用 OCR token 名称直接兜底补齐
        if len(cards) < 4:
            used = {c["card_id"] for c in cards}
            for it in name_tokens:
                if len(cards) >= 4:
                    break
                txt = str(it["text"])
                top = fuse_hand_slot({}, txt, None, 0.0, matcher.meta, cand_ids, topk=3)
                if not top:
                    continue
                best = top[0]
                if int(best["card_id"]) in used:
                    continue
                used.add(int(best["card_id"]))
                cards.append({"ocr_text": txt, "x": round(float(it["cx"]), 4), "y": round(float(it["cy"]), 4),
                              "card_id": int(best["card_id"]), "name": best["name"],
                              "score": float(best["score"]), "confidence": float(best["score"]),
                              "alternatives": top[1:3]})
        first_txt = "后手" if first == 1 else ("先手" if first == 0 else "")
        return {"phase": "mulligan", "cards": cards[:4], "first": first,
                "hint": f"起手换牌阶段（{first_txt or '先后手未知'}），已识别 {len(cards[:4])} 张起手牌"}

    # ------------------------------------------------------------------
    # 战斗帧组装
    # ------------------------------------------------------------------
    @staticmethod
    def _dual_agree(slot: dict, key: str, val: Optional[int]) -> bool:
        """检查 FastRec 与 CRNN 是否双路高置信一致（>=0.70 且解析值相同）。"""
        if val is None:
            return False
        oc = ((slot.get("ocr") or {}).get(key) or {})
        fast_ok, crnn_ok = False, False
        for k, v in oc.items():
            if not isinstance(v, (tuple, list)) or len(v) < 2:
                continue
            try:
                txt, conf = str(v[0]), float(v[1])
            except Exception:  # noqa: BLE001
                continue
            if k.startswith("crnn"):
                pv = _parse_int(txt)
                if conf >= 0.70 and pv == val:
                    crnn_ok = True
            elif k.startswith("fast"):
                pv = _parse_int(txt)
                if conf >= 0.70 and pv == val:
                    fast_ok = True
        return bool(fast_ok and crnn_ok)

    def _mk_unit_item(self, slot: dict, idx: int, side: str, matches: List[dict],
                      matcher: LocalMatcher, hp_cur: Optional[Dict[Tuple[str, float, int], int]] = None) -> dict:
        W = float(slot.get("_W") or 1.0); H = float(slot.get("_H") or 1.0)
        top = matches[0] if matches else None
        cid = int(top["card_id"]) if top else 0
        meta = (matcher.meta.get(cid) or {}) if cid else {}
        bx = slot.get("box") or [0, 0, 1, 1]
        super_evo = bool(slot.get("super_evolved"))
        is_evo = bool(slot.get("evolved_glow")) or super_evo or bool(top and top.get("is_evolved"))
        if super_evo:
            is_evo = True
        vtype = str(top.get("variant_type", "base")) if top else "base"
        has_meta = bool(meta)
        base_atk = int(meta.get("attack") or 0) if has_meta else 0
        base_hp = int(meta.get("health") or 1) if has_meta else 1
        exp_atk = base_atk + (3 if super_evo else (2 if is_evo else 0)) if has_meta else 0
        exp_hp = base_hp + (3 if super_evo else (2 if is_evo else 0)) if has_meta else 1
        atk = slot.get("atk"); hp = slot.get("hp")
        atk_src = str(slot.get("atk_src") or "none"); hp_src = str(slot.get("hp_src") or "none")
        cx_n = float(slot.get("cx_n", 0.0))
        hp_key = (side, round(cx_n, 1), cid)
        # 异常数值过滤：超出卡表进化后数值 +8 且未达双路高置信一致 → 回落卡表值
        if has_meta and atk is not None and int(atk) > exp_atk + 8 and not self._dual_agree(slot, "atk", int(atk)):
            atk, atk_src = exp_atk, "meta_fallback"
        if atk is None or (isinstance(atk, int) and atk < 0):
            atk = exp_atk if has_meta else 0
            atk_src = "meta_fallback" if has_meta else atk_src
        # hp == 0 / 异常：回落上一帧有效值或卡表（Key 含侧别+横向槽位+卡 ID，防同名随从串血）
        prev_hp = self._last_board_hp.get(hp_key) if cid else None
        hp_bad = (hp is None) or (isinstance(hp, int) and hp <= 0)
        if hp_bad:
            if prev_hp is not None and prev_hp > 0:
                hp, hp_src = int(prev_hp), "prev_frame"
            elif has_meta:
                hp, hp_src = int(exp_hp), "meta_fallback"
            else:
                hp, hp_src = 1, hp_src
        elif has_meta and int(hp) > exp_hp + 8 and not self._dual_agree(slot, "hp", int(hp)):
            hp, hp_src = int(exp_hp), "meta_fallback"
        if cid and isinstance(hp, int) and hp > 0:
            if hp_cur is not None:
                hp_cur[hp_key] = int(hp)
            else:
                self._last_board_hp[hp_key] = int(hp)
        conf = float(top.get("score", 0.0)) if top else 0.0
        cy_n = 0.5 * ((slot.get("box_n") or [0, 0, 0, 1])[1] + (slot.get("box_n") or [0, 0, 0, 1])[3])
        item: Dict[str, Any] = {
            "slot": idx, "card": cid, "card_id": cid, "kind": "unit",
            "confidence": round(min(0.99, max(0.05, conf)), 3), "score": round(conf, 4),
            "center": [round(cx_n, 4), round(cy_n, 4)], "cx_n": round(cx_n, 4),
            "variant_type": vtype, "is_evolved": bool(is_evo), "evolved": bool(is_evo),
            "super_evolved": bool(super_evo),
            "low_confidence": bool(top is None or conf < 0.40),
            "atk": int(atk), "hp": int(hp), "max_hp": int(meta.get("health") or (exp_hp if has_meta else hp)),
            "atk_src": atk_src, "hp_src": hp_src,
            "guarded": bool(slot.get("guarded")),
            "summoned_this_turn": False, "attacked": False, "kw": [],
            "rect": _box_norm(bx, int(W), int(H)),
            "alternatives": [{"card_id": int(r["card_id"]), "name": r.get("name", ""),
                              "score": r.get("score", 0.0), "confidence": r.get("score", 0.0),
                              "is_evolved": bool(r.get("is_evolved", False)),
                              "variant_type": r.get("variant_type", "base")} for r in (matches or [])],
        }
        if side == "me":
            item["can_attack"] = bool(slot.get("can_attack"))
            item["leader_attack"] = bool(slot.get("leader_attack"))
            item["vis_rush_only"] = bool((slot.get("aura") or {}).get("rush_only_aura")
                                         if slot.get("aura") else slot.get("rush_only_aura", False))
            item["attacks_remaining"] = 1 if item["can_attack"] else 0
        return item

    def _mk_amulet_item(self, slot: dict, idx: int, matches: List[dict], matcher: LocalMatcher) -> dict:
        W = float(slot.get("_W") or 1.0); H = float(slot.get("_H") or 1.0)
        top = matches[0] if matches else None
        cid = int(top["card_id"]) if top else 0
        meta = (matcher.meta.get(cid) or {}) if cid else {}
        conf = float(top.get("score", 0.0)) if top else 0.0
        cd = slot.get("countdown")
        cd_src = "ocr" if cd is not None else "meta"
        if cd is None:
            cd = meta.get("countdown")
            if cd is None:
                for pm in (meta.get("play_modes") or []):
                    if isinstance(pm, dict) and (str(pm.get("mode_type") or "").lower() == "crystallize"
                                                  or str(pm.get("resulting_card_type") or "") == "护符"):
                        if pm.get("countdown") is not None:
                            cd = pm.get("countdown"); break
        bx = slot.get("box") or [0, 0, 1, 1]
        cx_n = float(slot.get("cx_n", 0.0))
        cy_n = 0.5 * ((slot.get("box_n") or [0, 0, 0, 1])[1] + (slot.get("box_n") or [0, 0, 0, 1])[3])
        return {
            "slot": idx, "card": cid, "card_id": cid, "kind": "amulet",
            "confidence": round(min(0.99, max(0.05, conf)), 3), "score": round(conf, 4),
            "center": [round(cx_n, 4), round(cy_n, 4)], "cx_n": round(cx_n, 4),
            "variant_type": str(top.get("variant_type", "base")) if top else "base",
            "is_evolved": bool(top.get("is_evolved", False)) if top else False,
            "evolved": bool(top.get("is_evolved", False)) if top else False,
            "super_evolved": False,
            "low_confidence": bool(top is None or conf < 0.40),
            "countdown": cd, "countdown_src": cd_src, "activated": False,
            "rect": _box_norm(bx, int(W), int(H)),
            "alternatives": [{"card_id": int(r["card_id"]), "name": r.get("name", ""),
                              "score": r.get("score", 0.0), "confidence": r.get("score", 0.0),
                              "is_evolved": bool(r.get("is_evolved", False)),
                              "variant_type": r.get("variant_type", "base")} for r in (matches or [])],
        }

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def parse_frame(self, frame_rgb: np.ndarray, state: Optional[dict] = None,
                    deck_ids: Optional[Sequence[int]] = None, opp_class_id: Optional[int] = None,
                    use_ocr: bool = True, debug: bool = False,
                    use_cache: bool = True) -> Tuple[dict, List[dict], dict]:
        t_all = time.perf_counter()
        if frame_rgb is None or not hasattr(frame_rgb, "shape") or frame_rgb.ndim != 3:
            raise ValueError("图像为空或格式错误")
        frame = np.ascontiguousarray(frame_rgb[:, :, :3])
        H0, W0 = frame.shape[:2]
        state = state or {}
        m = self.matcher
        meta_all = getattr(m, "meta", {}) or _ADV_CARD_META

        me_cls = int((state.get("me") or {}).get("class_id") or 0)
        deck_list = [int(c) for c in (deck_ids or (state.get("me") or {}).get("deck_list") or []) if int(c) in meta_all]
        if me_cls not in VALID_CLASS and deck_list:
            for cid in deck_list:
                cm = meta_all.get(cid)
                if cm and cm.get("class_id") in VALID_CLASS:
                    me_cls = int(cm["class_id"]); break
        opp_cls = int(opp_class_id if opp_class_id is not None else ((state.get("opp") or {}).get("class_id") or 0))
        if opp_cls not in VALID_CLASS:
            opp_cls = 0

        # ---- 4 区域缩略图帧差缓存 ----
        cache_key = (H0, W0, tuple(deck_list), me_cls, opp_cls, bool(use_ocr))
        thumbs, shape_hw = self._region_thumbs(frame)
        if use_cache and not debug and self._frame_cache is not None:
            fc = self._frame_cache
            if fc.get("key") == cache_key and fc.get("shape") == shape_hw and self._thumbs_same(fc["thumbs"], thumbs):
                elapsed = (time.perf_counter() - t_all) * 1000.0
                raw_c = copy.deepcopy(fc["raw"])
                boxes_c = copy.deepcopy(fc["boxes"])
                meta_c = copy.deepcopy(fc["meta"])
                meta_c["cache_hit"] = True
                meta_c["elapsed_ms"] = round(elapsed, 2)
                meta_c["timing_ms"] = {"cache": round(elapsed, 2), "total": round(elapsed, 2)}
                return raw_c, boxes_c, meta_c

        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        clean, ctx = prepare_canvas(frame)
        timings["canvas"] = round((time.perf_counter() - t0) * 1000.0, 2)
        H, W = clean.shape[:2]

        t0 = time.perf_counter()
        ph = route_phase(clean, ctx, return_items=True)
        items_for_mulligan = ph.pop("_ocr_items", None)
        timings["phase"] = round((time.perf_counter() - t0) * 1000.0, 2)
        phase = str(ph.get("phase") or "non_battle")
        boxes: List[dict] = []
        debug_info: Dict[str, Any] = {"phase_route": {k: v for k, v in ph.items() if k != "button"}}
        bl, bt, _br, _bb = ctx.border_px
        meta_out: Dict[str, Any] = {
            "engine": "v3", "phase": phase, "image_size": [int(W), int(H)],
            "orig_size": [int(W0), int(H0)], "dock_mode": ctx.dock_mode,
            "safe_box": [round(ctx.ox, 1), round(ctx.oy, 1), round(ctx.sw, 1), round(ctx.sh, 1)],
            "crop_norm": [round(bl / float(W0), 6),
                          round((ctx.title_bar_px + bt) / float(H0), 6),
                          round(W / float(W0), 6),
                          round(H / float(H0), 6)],
            "cache_hit": None,
        }

        if phase == "mulligan":
            if items_for_mulligan is not None:
                ph["_ocr_items"] = items_for_mulligan
            t0 = time.perf_counter()
            mull = self._read_mulligan(clean, ctx, ph, deck_list or None, me_cls if me_cls in VALID_CLASS else None, m)
            timings["mulligan"] = round((time.perf_counter() - t0) * 1000.0, 2)
            raw: Dict[str, Any] = {
                "phase": "mulligan", "turn": None, "my_turn": None, "first": mull.get("first"),
                "mulligan": mull, "me": {}, "opp": {}, "opp_turn_signal": False,
                "confidence": 0.9,
            }
            _add_box(boxes, "mulligan", mull["hint"], [0.18, 0.56, 0.64, 0.10], "phase")
            for c in mull.get("cards") or []:
                _add_box(boxes, "mulligan_card", f"起手：{c['name']} {int(round(float(c['confidence']) * 100))}%",
                         [max(0.0, float(c["x"]) - 0.07), max(0.0, float(c["y"]) - 0.05), 0.14, 0.10],
                         "card", card_id=int(c["card_id"]))

        elif phase == "match_intro":
            my_c = ph.get("my_class_id"); opp_c = ph.get("opp_class_id")
            my_box = [0.26, 0.62, 0.18, 0.10]
            opp_box = [0.58, 0.62, 0.18, 0.10]
            intro = {
                "my_class_id": my_c, "opp_class_id": opp_c,
                "my_class_name": CLASS_NAME.get(int(my_c or 0), ""),
                "opp_class_name": CLASS_NAME.get(int(opp_c or 0), ""),
                "my_leader": "", "opp_leader": "",
                "my_box": my_box, "opp_box": opp_box,
                "hint": f"已识别开场对阵：我方 {CLASS_NAME.get(int(my_c or 0), '?')} vs 对手 {CLASS_NAME.get(int(opp_c or 0), '?')}",
            }
            raw = {
                "phase": "match_intro", "turn": None, "my_turn": None, "first": None,
                "match_intro": intro,
                "me": {"class_id": my_c}, "opp": {"class_id": opp_c},
                "opp_turn_signal": False, "confidence": 0.92,
            }
            _add_box(boxes, "intro_my_class", f"我方：{intro['my_class_name']}", my_box, "card", class_id=my_c)
            _add_box(boxes, "intro_opp_class", f"对手：{intro['opp_class_name']}", opp_box, "turn", class_id=opp_c)

        elif phase == "battle":
            t0 = time.perf_counter()
            hud = extract_hud(clean, ctx, ph.get("button"))
            timings["hud"] = round((time.perf_counter() - t0) * 1000.0, 2)
            my_turn = bool(hud.get("my_turn")) if hud.get("ok") else bool(ph.get("my_turn"))
            t0 = time.perf_counter()
            board = segment_board(clean, ctx, my_turn)
            timings["board"] = round((time.perf_counter() - t0) * 1000.0, 2)
            t0 = time.perf_counter()
            match_board(clean, ctx, board,
                        class_ids={"opp": opp_cls if opp_cls in VALID_CLASS else None,
                                   "me": me_cls if me_cls in VALID_CLASS else None},
                        candidate_ids={"me": deck_list or None, "opp": None},
                        mode="A", matcher=m)
            timings["match_a"] = round((time.perf_counter() - t0) * 1000.0, 2)
            t0 = time.perf_counter()
            hand = parse_hand(clean, ctx, hud, class_id=me_cls if me_cls in VALID_CLASS else None,
                              deck_ids=(deck_list or None), matcher=m, use_ocr=bool(use_ocr))
            timings["hand"] = round((time.perf_counter() - t0) * 1000.0, 2)
            # 组装场面条目（异常数值过滤 + slot 索引）
            me_board: List[dict] = []
            opp_board: List[dict] = []
            frame_board_hp: Dict[Tuple[str, float, int], int] = {}
            for side, out_list in (("me", me_board), ("opp", opp_board)):
                slots_sorted = sorted(board.get(side) or [], key=lambda s: float(s.get("cx_n", 0.0)))
                for idx, s in enumerate(slots_sorted):
                    s["_W"] = W; s["_H"] = H
                    mt = (s.get("match") or {})
                    # 保留 local_matcher.topk[0] 的完整字段（is_evolved / variant_type / card_type 等）
                    matches = list(mt.get("topk") or [])
                    kind_s = s.get("kind")
                    src_s = str(s.get("src") or "")
                    score_s = float(mt.get("score") or 0.0)
                    # 场面硬拒识闸门：有红血盾/蓝剑硬锚定的随从仅滤 <0.30；
                    # 无硬锚定槽位（护符 / glow_orb）rejected 或低分直接丢弃，实读 countdown 的护符放宽至 0.45
                    if kind_s == "unit" and src_s in ("hp_shield", "atk_badge"):
                        if score_s < 0.30:
                            continue
                    else:
                        cd_real = s.get("countdown") is not None
                        min_sc = 0.45 if (kind_s == "amulet" and cd_real) else 0.50
                        if bool(mt.get("rejected")) or score_s < min_sc:
                            continue
                    if kind_s == "unit":
                        out_list.append(self._mk_unit_item(s, idx, side, matches, m, hp_cur=frame_board_hp))
                    else:
                        out_list.append(self._mk_amulet_item(s, idx, matches, m))
            # 仅保留本帧仍在场实体血量快照：离场自动清除，避免陈旧残留污染后续同名新卡
            self._last_board_hp = frame_board_hp
            # 手牌
            slots_h = hand.get("slots") or []
            hand_ids = [int(s.get("card_id") or 0) for s in slots_h]
            hand_conf = [round(float(s.get("score") or 0.0), 3) for s in slots_h]
            hand_costs = [s.get("cost") for s in slots_h]
            hand_alts = [[{"card_id": int(a["card_id"]), "name": a.get("name", ""), "score": a.get("score", 0.0),
                           "confidence": round(float(a.get("score") or 0.0), 3)} for a in (s.get("topk") or [])]
                         for s in slots_h]
            hand_ocr: List[dict] = []
            for s in slots_h:
                art = s.get("art_rect") or s.get("box") or [0, 0, 1, 1]
                hand_ocr.append({
                    "x": round((art[0] + art[2] * 0.5) / float(W), 4), "y": round(art[1] / float(H) + 0.03, 4),
                    "ocr_text": s.get("name") or "", "name_ocr_text": s.get("name_ocr") or "",
                    "name_ocr_conf": round(float(s.get("name_conf") or 0.0), 3),
                    "orb_cost": s.get("cost"), "cost_conf": round(float(s.get("cost_conf") or 0.0), 3),
                    "art_rect": _box_norm(art, int(W), int(H)) if len(art) == 4 and art[2] > art[0] else [0, 0, 0.01, 0.01],
                    "card_id": int(s.get("card_id") or 0), "name": s.get("name") or "",
                    "score": round(float(s.get("score") or 0.0), 4),
                    "confidence": round(float(s.get("score") or 0.0), 3),
                    "is_evolved": False,
                    "alternatives": hand_alts[len(hand_ocr)] if len(hand_ocr) < len(hand_alts) else [],
                })
            use_hud = hud if hud.get("ok") else {"me": {}, "opp": {}, "my_turn": my_turn, "first": None, "turn": None}
            me_h = dict(use_hud.get("me") or {})
            op_h = dict(use_hud.get("opp") or {})
            first = use_hud.get("first")
            pp_me_max = me_h.get("max_pp")
            turn = use_hud.get("turn")
            if turn is None and first is not None and pp_me_max is not None and pp_me_max > 0:
                turn = int(2 * int(pp_me_max) - (1 if my_turn else 2) + int(first))
            me = {
                "class_id": me_cls if me_cls in VALID_CLASS else None,
                "extra_pp_available": me_h.get("extra_pp_available"),
                "hp": me_h.get("hp"), "pp": me_h.get("pp"), "max_pp": pp_me_max,
                "hand_count": me_h.get("hand_count"), "deck_count": me_h.get("deck_count"),
                "graveyard_count": me_h.get("graveyard_count"),
                "evo": me_h.get("evo"), "super_evo": me_h.get("super_evo"),
                "hand": hand_ids, "hand_confidence": hand_conf, "hand_alternatives": hand_alts,
                "hand_costs": hand_costs, "hand_ocr": hand_ocr, "board": me_board,
                "hand_compact": bool(hand.get("compact")), "hand_d_med": hand.get("d_med"),
            }
            opp = {
                "class_id": opp_cls if opp_cls in VALID_CLASS else None,
                "hp": op_h.get("hp"), "pp": op_h.get("pp"), "max_pp": op_h.get("max_pp"),
                "hand_count": op_h.get("hand_count"), "deck_count": op_h.get("deck_count"),
                "graveyard_count": op_h.get("graveyard_count"),
                "evo": op_h.get("evo"), "super_evo": op_h.get("super_evo"),
                "board": opp_board,
            }
            raw = {"phase": "battle", "turn": turn, "my_turn": my_turn, "first": first,
                   "me": me, "opp": opp, "confidence": 0.9,
                   "opp_turn_signal": bool(my_turn is False)}
            # overlay boxes
            for side, hh in (("me", me_h), ("opp", op_h)):
                hb = hh.get("hp_box")
                if hb:
                    _add_box(boxes, f"{side}_hp", f"{'我方' if side == 'me' else '对手'}体力 {hh.get('hp')}",
                             _box_norm(hb, W, H), "turn")
                if hud.get("ok"):
                    pb = (hud.get("pp_boxes") or {}).get(side)
                    if pb:
                        _add_box(boxes, f"{side}_pp", f"{'我方' if side == 'me' else '对手'} PP {hh.get('pp')}/{hh.get('max_pp')}",
                                 _box_norm(pb, W, H), "turn")
            btn = ph.get("button") or (hud.get("button") if hud.get("ok") else None)
            if btn and btn.get("box"):
                _add_box(boxes, "turn_btn", "我方回合（结束回合）" if my_turn else "敌方回合",
                         _box_norm(btn["box"], W, H), "turn")
            for nm, lst in (("me_unit", me_board), ("opp_unit", opp_board)):
                for it in lst:
                    if it["kind"] == "unit":
                        lbl = f"{it.get('card')} {it.get('atk')}/{it.get('hp')}" + (" 进化" if it.get("evolved") else "") + \
                              (" 超进化" if it.get("super_evolved") else "")
                        if nm == "me_unit":
                            lbl += " 可攻" if it.get("leader_attack") else (" 仅解场" if it.get("can_attack") else " 不可攻")
                    else:
                        lbl = f"{it.get('card')} 护符 cd={it.get('countdown')}"
                    _add_box(boxes, f"{nm}_{it['slot']}", lbl, it.get("rect") or [0, 0, 0.01, 0.01], "card",
                             card_id=int(it.get("card") or 0))
            for i, hinfo in enumerate(hand_ocr):
                _add_box(boxes, f"me_hand_{i}", f"{hinfo.get('name', '')} 费{hinfo.get('orb_cost')}",
                         hinfo.get("art_rect") or [0, 0, 0.01, 0.01], "card", card_id=int(hinfo.get("card_id") or 0))
            meta_out["hud"] = {"my_turn": my_turn, "first": first, "turn": turn}
            meta_out["board_meta"] = board.get("meta")
            meta_out["board_counts"] = {"opp": len(opp_board), "me": len(me_board)}
            debug_info["hud"] = hud.get("debug") if hud.get("ok") else None
            debug_info["hand"] = hand

        else:
            raw = {"phase": "non_battle", "turn": None, "my_turn": None, "first": None,
                   "me": {}, "opp": {}, "opp_turn_signal": False, "confidence": 0.8}

        timings["total"] = round((time.perf_counter() - t_all) * 1000.0, 2)
        meta_out["elapsed_ms"] = timings["total"]
        meta_out["timing_ms"] = timings
        # 兼容前端顶层耗时字段：OCR（hud+hand+board）与匹配（match_a）
        meta_out["ocr_ms"] = round(float(timings.get("hud", 0.0)) + float(timings.get("hand", 0.0))
                                   + float(timings.get("board", 0.0)), 2)
        meta_out["match_ms"] = round(float(timings.get("match_a", 0.0)), 2)
        meta_out["signals"] = ph.get("signals") or []
        if debug:
            meta_out["debug"] = debug_info
        # 写缓存（不缓存 debug 模式）
        if use_cache and not debug:
            self._frame_cache = {"key": cache_key, "shape": shape_hw, "thumbs": thumbs,
                                 "raw": copy.deepcopy(raw), "boxes": copy.deepcopy(boxes),
                                 "meta": copy.deepcopy(meta_out)}
        return raw, boxes, meta_out