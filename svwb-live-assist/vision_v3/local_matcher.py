# -*- coding: utf-8 -*-
"""模块 3：DINOv2 Dense-Patch 局部块匹配器（0 人工标注、0 YOLO）。

方案 A：DINOv2-Small(vit_small_patch14_dinov2.lvd142m, 本地 safetensors, fp16)
  - 模板 1,985 张（cards+tokens+evo_cards+alt_cards）的纯插画区 → forward_features
    patch token [16,16,384] → 2×2 平均池化 [8,8,384]=64 块 + CLS[384]，均 L2 归一化；
    离线缓存 vision_v3/cache/dinov2_dense_v1.pt（fp16，约 98 MB）。
  - 查询裁图同网格提 P=64 块，与候选池模板做 [P,P] 相似度矩阵，每查询块取模板 ±1 格
    邻域最大值（抗裁剪偏移）→ Top-50%（32 块）截尾均值 local_trimmed，
    与 CLS 全局余弦融合：score = 0.75*local_trimmed + 0.25*global_cls。
  - 职业+中立 / 主卡组先验 候选池；随从/护符分池（护符含可结晶随从）；攻防吻合 +0.06；
    最低分拒识门限。
方案 B：Dense-Patch 粗排 Top-K（K=12 张卡）→ OpenCV SIFT 局部关键点内点精排
  （ratio 0.75 + RANSAC 单应内点，最终 score_b = score_a + 0.12*sift_norm）。

命令行：
  python -m vision_v3.local_matcher build       # 离线建库
  python -m vision_v3.local_matcher selfcheck   # 基本自检
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

V3_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.dirname(V3_DIR)
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

ASSETS_DIR = os.environ.get("SVWB_ASSETS_DIR", os.path.join(os.path.dirname(LIVE_DIR), "模拟前端素材"))
CACHE_PATH = os.path.join(V3_DIR, "cache", "dinov2_dense_v1.pt")
TIMM_WEIGHT_PATH = os.path.join(LIVE_DIR, "models_v2", "timm", "vit_small_patch14_dinov2.lvd142m.safetensors")
MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
INPUT_SIZE = 224
GRID = 8
PATCH_DIM = 384
N_PATCH = GRID * GRID

# 模板纯插画区（避开顶部卡名条与底部攻防盾）
TPL_ART_RECT = (0.08, 0.24, 0.92, 0.89)
# 查询裁剪框（相对卡牌/随从框归一化 xyxy）
QUERY_RECTS: Dict[str, Tuple[float, float, float, float]] = {
    "normal": (0.08, 0.24, 0.92, 0.89),
    "super": (0.20, 0.09, 0.80, 0.76),
    "hand": (0.14, 0.25, 0.97, 0.90),
    "amulet": (0.08, 0.24, 0.92, 0.89),
}
REJECT_MIN_DEFAULT = 0.40
SIFT_TOPK = 12
SIFT_WEIGHT = 0.12

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_MODEL_CACHE: Dict[str, Any] = {}
_MATCHER_CACHE: Dict[str, "LocalMatcher"] = {}


# ---------------------------------------------------------------------------
# 基础 IO / 模板收集
# ---------------------------------------------------------------------------
def imread_rgb(path: str) -> Optional[np.ndarray]:
    """兼容中文路径与 RGBA 的读图，返回 RGB uint8。"""
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        im = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    except Exception:  # noqa: BLE001
        return None
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    elif im.shape[2] == 4:
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        rgb = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
        im = (rgb * a + 255.0 * (1.0 - a)).astype(np.uint8)
    else:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(im)


def crop_rect(img: np.ndarray, rect: Sequence[float]) -> np.ndarray:
    """按归一化 xyxy 框裁剪；越界钳制，保证非空。"""
    if img is None or img.size == 0:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    x0 = int(round(max(0.0, min(1.0, float(rect[0]))) * w))
    y0 = int(round(max(0.0, min(1.0, float(rect[1]))) * h))
    x1 = int(round(max(0.0, min(1.0, float(rect[2]))) * w))
    y1 = int(round(max(0.0, min(1.0, float(rect[3]))) * h))
    x0 = min(x0, w - 1); y0 = min(y0, h - 1)
    x1 = max(x1, x0 + 1); y1 = max(y1, y0 + 1)
    out = img[y0:y1, x0:x1]
    if out.size == 0:
        out = np.zeros((8, 8, 3), dtype=np.uint8)
    return np.ascontiguousarray(out)


def _parse_card_id(fname: str) -> int:
    m = re.search(r"_(\d{5,})", os.path.basename(fname))
    return int(m.group(1)) if m else 0


def collect_templates(assets_dir: str = ASSETS_DIR) -> List[dict]:
    """收集 1,985 模板变体（与 v2 口径一致：cards+tokens+evo_cards+alt_cards）。"""
    tpls: List[dict] = []
    base_meta = []
    mp = os.path.join(assets_dir, "cards_metadata.json")
    if os.path.exists(mp):
        base_meta = json.load(open(mp, encoding="utf-8"))
    seen = set()
    for rec in base_meta:
        rel = str(rec.get("image_file") or "").replace("/", os.sep)
        cid = int(rec.get("card_id") or 0) or _parse_card_id(rel)
        variants = [os.path.join(assets_dir, rel)]
        if rec.get("is_token"):
            variants = [os.path.join(assets_dir, "tokens", os.path.basename(rel)), os.path.join(assets_dir, rel)]
        for fp in variants:
            if os.path.exists(fp) and os.path.normcase(fp) not in seen:
                seen.add(os.path.normcase(fp))
                tpls.append({"file": fp, "card_id": cid, "is_evolved": False,
                             "variant_type": "base", "variant_key": "base", "name": rec.get("name", "")})
                break
    for sub in ("cards", "tokens"):
        d = os.path.join(assets_dir, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".png"):
                continue
            fp = os.path.join(d, fn)
            if os.path.normcase(fp) in seen:
                continue
            seen.add(os.path.normcase(fp))
            tpls.append({"file": fp, "card_id": _parse_card_id(fn), "is_evolved": False,
                         "variant_type": "base", "variant_key": "base", "name": fn.rsplit("_", 1)[0]})
    ap = os.path.join(assets_dir, "alt_cards_metadata.json")
    if os.path.exists(ap):
        am = json.load(open(ap, encoding="utf-8"))
        for v in am.get("variants") or []:
            rel = str(v.get("image_file") or "").replace("/", os.sep)
            fp = os.path.join(assets_dir, rel)
            if not os.path.exists(fp) or os.path.normcase(fp) in seen:
                continue
            seen.add(os.path.normcase(fp))
            vtype = str(v.get("variant_type") or "base")
            tpls.append({"file": fp, "card_id": int(v.get("card_id") or _parse_card_id(rel)),
                         "is_evolved": bool(v.get("is_evolved", vtype.endswith("evo"))),
                         "variant_type": vtype, "variant_key": str(v.get("variant_key") or vtype),
                         "name": v.get("name", "")})
    for sub, vtype, evo in (("evo_cards", "evo", True), ("alt_cards", "alt_base", False)):
        d = os.path.join(assets_dir, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".png"):
                continue
            fp = os.path.join(d, fn)
            if os.path.normcase(fp) in seen:
                continue
            seen.add(os.path.normcase(fp))
            tpls.append({"file": fp, "card_id": _parse_card_id(fn),
                         "is_evolved": evo or ("_evo" in fn.lower()), "variant_type": vtype,
                         "variant_key": vtype, "name": fn.split("_")[0]})
    return tpls


def card_meta_map() -> Dict[int, dict]:
    try:
        import advisor
        return advisor.CARD_META
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------------------
# DINOv2 骨干
# ---------------------------------------------------------------------------
def _get_model(device: Optional[str] = None):
    import torch
    import timm

    if "model" in _MODEL_CACHE:
        return _MODEL_CACHE["model"]
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, img_size=518, dynamic_img_size=True)
    if not os.path.exists(TIMM_WEIGHT_PATH):
        raise FileNotFoundError(f"本地 DINOv2 权重缺失: {TIMM_WEIGHT_PATH}")
    from safetensors.torch import load_file
    sd = load_file(TIMM_WEIGHT_PATH)
    model.load_state_dict(sd, strict=False)
    model.eval().to(dev)
    if dev == "cuda":
        model = model.half()
    _MODEL_CACHE["model"] = (model, dev)
    return model, dev


def _pack_crops(crops_rgb: Sequence[np.ndarray]) -> "Any":
    """uint8 RGB crops → [B,224,224,3] uint8 CPU tensor。"""
    import torch
    n = len(crops_rgb)
    arr = np.empty((n, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    for i, c in enumerate(crops_rgb):
        if c is None or not hasattr(c, "shape") or c.size == 0:
            arr[i] = 0
            continue
        if c.ndim == 2:
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2RGB)
        elif c.shape[2] == 4:
            c = c[:, :, :3]
        if c.shape[0] != INPUT_SIZE or c.shape[1] != INPUT_SIZE:
            c = cv2.resize(c, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        arr[i] = c
    return torch.from_numpy(arr)


def _norm_on_dev(x_u8, dev: str):
    x = x_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
    mean = _MEAN.reshape(1, 3, 1, 1).astype(np.float32)
    std = _STD.reshape(1, 3, 1, 1).astype(np.float32)
    import torch
    x = (x - torch.from_numpy(mean).to(dev)) / torch.from_numpy(std).to(dev)
    return x.half() if str(dev).startswith("cuda") else x


def encode_dense(crops_rgb: Sequence[np.ndarray], device: Optional[str] = None,
                 batch_size: int = 64, verbose: bool = False):
    """批量提 Dense-Patch 特征。返回 (patches [B,64,384] fp16/fp32 已归一化, cls [B,384], dev)。"""
    import torch
    import torch.nn.functional as F

    model, dev = _get_model(device)
    if len(crops_rgb) == 0:
        return (torch.zeros((0, N_PATCH, PATCH_DIM), device=dev),
                torch.zeros((0, PATCH_DIM), device=dev), dev)
    p_out: List[Any] = []
    c_out: List[Any] = []
    t0 = time.perf_counter()
    for s in range(0, len(crops_rgb), batch_size):
        chunk = crops_rgb[s:s + batch_size]
        x = _norm_on_dev(_pack_crops(chunk), dev)
        with torch.inference_mode():
            tok = model.forward_features(x)  # [B, 1+256, 384]
        b = tok.shape[0]
        n_side = int(round((tok.shape[1] - 1) ** 0.5))  # 16
        cls = tok[:, 0, :].float()
        patches = tok[:, 1:, :].float().reshape(b, n_side, n_side, PATCH_DIM).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(patches, (GRID, GRID))  # [B,384,8,8]
        pooled = pooled.flatten(2).transpose(1, 2)  # [B,64,384]
        pooled = F.normalize(pooled, dim=-1)
        cls = F.normalize(cls, dim=-1)
        p_out.append(pooled.half() if dev == "cuda" else pooled)
        c_out.append(cls.half() if dev == "cuda" else cls)
        if verbose and (s // batch_size) % 10 == 0:
            print(f"[local_matcher] encode {min(s+batch_size, len(crops_rgb))}/{len(crops_rgb)} "
                  f"({time.perf_counter()-t0:.1f}s)", flush=True)
    return torch.cat(p_out, 0), torch.cat(c_out, 0), dev


# ---------------------------------------------------------------------------
# 建库
# ---------------------------------------------------------------------------
def build_dense_index(cache_path: str = CACHE_PATH, force: bool = False, verbose: bool = True) -> dict:
    """离线建库：1,985 模板 → patches[1985,64,384] fp16 + cls[1985,384] fp16。"""
    import torch
    if os.path.exists(cache_path) and not force:
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    t0 = time.perf_counter()
    tpls = collect_templates()
    meta = card_meta_map()
    crops = []
    for t in tpls:
        im = imread_rgb(t["file"])
        if im is None:
            crops.append(np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8))
        else:
            crops.append(crop_rect(im, TPL_ART_RECT))
    if verbose:
        print(f"[local_matcher] 模板 {len(tpls)} 张，开始提取 Dense-Patch…", flush=True)
    patches, cls, dev = encode_dense(crops, batch_size=48, verbose=verbose)
    patches = patches.cpu().half().contiguous()
    cls = cls.cpu().half().contiguous()
    names, card_types, class_ids, costs, attacks, healths = [], [], [], [], [], []
    for t in tpls:
        m = meta.get(int(t["card_id"])) or {}
        names.append(str(m.get("name") or t.get("name") or ""))
        card_types.append(str(m.get("card_type") or ""))
        class_ids.append(int(m.get("class_id") or 0))
        costs.append(m.get("cost"))
        attacks.append(m.get("attack"))
        healths.append(m.get("health"))
    payload = {
        "version": 1,
        "model": MODEL_NAME,
        "input_size": INPUT_SIZE,
        "grid": GRID,
        "dim": PATCH_DIM,
        "tpl_art_rect": list(TPL_ART_RECT),
        "patches": patches,
        "cls": cls,
        "card_id": torch.tensor([int(t["card_id"]) for t in tpls], dtype=torch.int64),
        "is_evolved": torch.tensor([bool(t["is_evolved"]) for t in tpls], dtype=torch.bool),
        "variant_type": [str(t["variant_type"]) for t in tpls],
        "variant_key": [str(t["variant_key"]) for t in tpls],
        "name": names,
        "card_type": card_types,
        "class_id": torch.tensor(class_ids, dtype=torch.int64),
        "cost": costs,
        "attack": attacks,
        "health": healths,
        "file": [os.path.relpath(t["file"], ASSETS_DIR) for t in tpls],
        "src_name": [str(t.get("name") or "") for t in tpls],
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, cache_path)
    if verbose:
        mb = os.path.getsize(cache_path) / (1024 * 1024)
        print(f"[local_matcher] 建库完成 {len(tpls)} 模板 patches={tuple(patches.shape)} {patches.dtype} "
              f"cls={tuple(cls.shape)} 缓存 {mb:.1f} MB，用时 {time.perf_counter()-t0:.1f}s -> {cache_path}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# 匹配器
# ---------------------------------------------------------------------------
class LocalMatcher:
    """DINOv2 Dense-Patch 截尾局部块匹配（A）+ SIFT 精排（B）。"""

    def __init__(self, cache_path: str = CACHE_PATH, device: Optional[str] = None, verbose: bool = False):
        import torch
        self.cache_path = cache_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not os.path.exists(cache_path):
            build_dense_index(cache_path, verbose=True)
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.data = data
        self.meta = card_meta_map()
        self.patches = data["patches"].to(self.device)  # fp16 [N,64,384]
        self.cls = data["cls"].to(self.device)  # fp16 [N,384]
        self.card_id = data["card_id"].cpu().numpy().astype(np.int64)
        self.tpl_is_evo = data["is_evolved"].cpu().numpy().astype(bool)
        self.tpl_vtype = list(data["variant_type"])
        self.tpl_name = list(data["name"])
        self.tpl_ctype = list(data["card_type"])
        self.tpl_class = data["class_id"].cpu().numpy().astype(np.int64)
        self.tpl_cost = list(data["cost"])
        self.tpl_atk = list(data.get("attack") or [None] * len(self.card_id))
        self.tpl_hp = list(data.get("health") or [None] * len(self.card_id))
        self.tpl_file = list(data["file"])
        self.tpl_src_name = list(data.get("src_name") or self.tpl_name)
        self.tpl_is_token = np.array(
            [bool((self.meta.get(int(c)) or {}).get("is_token")) for c in self.card_id.tolist()], dtype=bool)
        self.dense_pool_kernel = max(1, int(os.environ.get("SVWB_V3_DENSE_POOL", "3")) | 1)
        self._pool_cache: Dict[Any, np.ndarray] = {}
        self._sift = cv2.SIFT_create(nfeatures=400) if hasattr(cv2, "SIFT_create") else None
        self._sift_tpl: Dict[int, Tuple[Any, Optional[np.ndarray]]] = {}
        self._bf = cv2.BFMatcher(cv2.NORM_L2) if self._sift is not None else None
        if verbose:
            n = len(self.card_id)
            print(f"[local_matcher] loaded {n} templates on {self.device}; "
                  f"cards={len(set(self.card_id.tolist()))}", flush=True)

    # ---- 候选池 ----
    def crystallizable_ids(self) -> set:
        out = set()
        for cid, m in self.meta.items():
            for pm in (m.get("play_modes") or []):
                s = json.dumps(pm, ensure_ascii=False)
                if "crystallize" in s.lower() or pm.get("resulting_card_type") == "护符":
                    out.add(int(cid)); break
        return out

    def pool_template_idx(self, kind: str = "unit", class_id: Optional[int] = None,
                          candidate_ids: Optional[Iterable[int]] = None) -> np.ndarray:
        """返回候选模板下标数组。
        kind: 'unit'（随从）| 'amulet'（护符 ∪ 可结晶随从）| 'spell' | 'all'
        class_id: None=不限职业；否则 {0(中立), class_id}
        candidate_ids: 主卡组先验/白名单（与 kind/class 取交集）
        """
        key = (kind, class_id, None if candidate_ids is None else tuple(sorted(set(int(c) for c in candidate_ids))))
        if key in self._pool_cache:
            return self._pool_cache[key]
        ids_set = None
        if candidate_ids is not None:
            ids_set = set(int(c) for c in candidate_ids)
            # 主卡组/白名单自动并入同职业及中立衍生物（is_token == True）
            for cid_m, m in self.meta.items():
                if not m.get("is_token"):
                    continue
                cl = int(m.get("class_id") or 0)
                if class_id is None or cl in (0, int(class_id)):
                    ids_set.add(int(cid_m))
        cry = self.crystallizable_ids() if kind == "amulet" else set()
        mask = np.zeros(len(self.card_id), dtype=bool)
        for i, cid in enumerate(self.card_id.tolist()):
            if ids_set is not None and cid not in ids_set:
                continue
            if class_id is not None and int(self.tpl_class[i]) not in (0, int(class_id)):
                continue
            ct = self.tpl_ctype[i]
            if kind == "unit":
                ok = (ct == "随从")
                if ids_set is not None and ct == "":
                    ok = True
            elif kind == "amulet":
                ok = (ct == "护符") or (cid in cry)
            elif kind == "spell":
                ok = (ct == "法术")
            elif kind == "hand":
                # 手牌池：仅未进化卡面；随从/法术/护符全类型（职业+中立，或主卡组白名单+衍生物）
                ok = ((ct in ("随从", "法术", "护符")) or (ids_set is not None and ct == "")) \
                    and (not bool(self.tpl_is_evo[i]))
            else:
                ok = True
            if ok:
                mask[i] = True
        idx = np.nonzero(mask)[0]
        self._pool_cache[key] = idx
        return idx

    # ---- 查询编码 ----
    def _encode_query(self, crop_rgb: np.ndarray):
        patches, cls, _ = encode_dense([crop_rgb], device=self.device, batch_size=1)
        return patches[0], cls[0]  # [64,384], [384]

    def score_map(self, q_patch, q_cls, kind: str = "hand", class_id: Optional[int] = None,
                  candidate_ids: Optional[Iterable[int]] = None) -> Dict[int, float]:
        """对已编码查询块 q_patch[64,384]/q_cls[384] 返回候选池内每张 card_id 的最高变体分。"""
        idx = self.pool_template_idx(kind=kind, class_id=class_id, candidate_ids=candidate_ids)
        if len(idx) == 0:
            return {}
        sc = self._dense_scores(q_patch, q_cls, idx)
        out: Dict[int, float] = {}
        for j, ti in enumerate(idx.tolist()):
            cid = int(self.card_id[ti])
            s = float(sc[j])
            if cid not in out or s > out[cid]:
                out[cid] = s
        return out

    def card_info(self, cid: int) -> dict:
        """从模板元数据取某 card_id 的基本信息（取任一变体）。"""
        pos = np.nonzero(self.card_id == int(cid))[0]
        if len(pos) == 0:
            return {}
        ti = int(pos[0])
        return {"card_id": int(cid), "name": self.tpl_name[ti], "card_type": self.tpl_ctype[ti],
                "class_id": int(self.tpl_class[ti]), "cost": self.tpl_cost[ti],
                "atk": self.tpl_atk[ti], "hp": self.tpl_hp[ti],
                "is_evolved": bool(self.tpl_is_evo[ti])}

    def _dense_scores(self, q_patch, q_cls, idx: np.ndarray):
        """返回 A 方案融合分 [M] float32（CPU numpy）。"""
        import torch
        import torch.nn.functional as F

        if len(idx) == 0:
            return np.zeros((0,), dtype=np.float32)
        idx_t = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        T = self.patches.index_select(0, idx_t).float()  # [M,64,384]
        # sim[m,q,k] = sum_d q[q,d]*T[m,k,d]
        sim = torch.einsum("qd,mkd->mqk", q_patch.float(), T)  # [M,64,64]
        M = sim.shape[0]
        sim = sim.reshape(M * N_PATCH, 1, GRID, GRID)
        # 每个查询块仅在模板对应网格位置 ±1 邻域（3×3，或可选 5×5）取最大值
        pk = int(self.dense_pool_kernel)
        nb = F.max_pool2d(sim, kernel_size=pk, stride=1, padding=pk // 2)  # [M*64,1,8,8]
        # 空间对角线：查询块 q 只与模板同位置块（邻域池化后）比对，避免全局 .max 丢失空间约束
        nb = torch.diagonal(nb.reshape(M, N_PATCH, N_PATCH), dim1=1, dim2=2)  # [M,64]
        k = max(1, N_PATCH // 2)
        local_trim = nb.topk(k, dim=1).values.mean(dim=1)  # [M]
        glob = (q_cls.float().unsqueeze(0) * self.cls.index_select(0, idx_t).float()).sum(dim=1)
        score = 0.75 * local_trim + 0.25 * glob
        return score.detach().float().cpu().numpy()

    # ---- SIFT 精排（方案 B）----
    def _sift_descs(self, crop_rgb: np.ndarray):
        if self._sift is None:
            return None, None
        g = crop_rect(crop_rgb, (0, 0, 1, 1))
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
        if g.shape[0] != INPUT_SIZE or g.shape[1] != INPUT_SIZE:
            g = cv2.resize(g, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        kp, d = self._sift.detectAndCompute(g, None)
        return kp, d

    def _sift_tpl_descs(self, ti: int):
        if ti in self._sift_tpl:
            return self._sift_tpl[ti]
        fp = os.path.join(ASSETS_DIR, self.tpl_file[ti])
        im = imread_rgb(fp)
        if im is None:
            self._sift_tpl[ti] = (None, None)
        else:
            c = crop_rect(im, TPL_ART_RECT)
            self._sift_tpl[ti] = self._sift_descs(c)
        return self._sift_tpl[ti]

    def _sift_sim(self, q_kp, q_d, ti: int) -> Tuple[float, int, int]:
        """返回 (sift_norm 0..1, good, inliers)。"""
        if q_d is None or self._sift is None:
            return 0.0, 0, 0
        tkp, td = self._sift_tpl_descs(ti)
        if td is None or len(tkp) < 2 or len(q_kp) < 2:
            return 0.0, 0, 0
        try:
            knn = self._bf.knnMatch(q_d, td, k=2)
        except cv2.error:
            return 0.0, 0, 0
        good = [m for m, n in (p for p in knn if len(p) >= 2) if m.distance < 0.75 * n.distance]
        ng = len(good)
        inl = 0
        if ng >= 4:
            try:
                src = np.float32([q_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst = np.float32([tkp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                if mask is not None:
                    inl = int(mask.sum())
            except cv2.error:
                inl = 0
        sift_norm = float(min(1.0, (inl if inl >= 4 else ng) / 20.0))
        return sift_norm, ng, inl

    # ---- 主检索 ----
    def _stats_match(self, ti: int, a: int, h: int, super_evo: bool = False) -> bool:
        """攻防软加分：基础值 / 进化(+2/+2) / 超进化(+3/+3) 三种口径均命中 +0.06。"""
        ia, ih = self.tpl_atk[ti], self.tpl_hp[ti]
        if ia is None or ih is None:
            return False
        try:
            ia, ih = int(ia), int(ih)
        except Exception:  # noqa: BLE001
            return False
        cands = {(int(a), int(h)), (int(a) - 2, int(h) - 2), (int(a) - 3, int(h) - 3)}
        return (ia, ih) in cands

    def _search_from_query(self, crop_rgb: np.ndarray, q_patch, q_cls,
                           kind: str = "unit", class_id: Optional[int] = None,
                           candidate_ids: Optional[Iterable[int]] = None, topk: int = 5,
                           super_evo: bool = False, stats: Optional[Tuple[Optional[int], Optional[int]]] = None,
                           mode: str = "A", reject_min: float = REJECT_MIN_DEFAULT,
                           sift_topk: int = SIFT_TOPK) -> dict:
        """对已编码的 Dense-Patch 查询块执行分池检索（供 search 与 match_board 批量复用）。"""
        t0 = time.perf_counter()
        idx = self.pool_template_idx(kind=kind, class_id=class_id, candidate_ids=candidate_ids)
        if len(idx) == 0:
            return {"topk": [], "card_id": None, "name": None, "score": None, "score_a": None,
                    "rejected": True, "margin": 0.0, "ms": 0.0}
        sc = self._dense_scores(q_patch, q_cls, idx).astype(np.float64)
        # 攻防软加分（随从：基础 / 进化 +2/+2 / 超进化 +3/+3）
        if kind == "unit" and stats:
            a, h = stats
            if a is not None and h is not None:
                for j, ti in enumerate(idx.tolist()):
                    if self._stats_match(ti, int(a), int(h), super_evo=super_evo):
                        sc[j] += 0.06
        # 职业软先验：已知职业时同职业卡 +0.03（中立不额外加分）；
        # 未知职业时对中立卡轻微 -0.03，避免 0.02 级别的视觉噪声让中立卡盖过同攻防职业卡
        if kind in ("unit", "amulet"):
            if class_id not in (None, 0):
                for j, ti in enumerate(idx.tolist()):
                    if int(self.tpl_class[ti]) == int(class_id):
                        sc[j] += 0.03
            else:
                for j, ti in enumerate(idx.tolist()):
                    if int(self.tpl_class[ti]) == 0:
                        sc[j] -= 0.03
        # 按 card_id 聚合取最高变体
        best_v: Dict[int, Tuple[float, int]] = {}
        for j, ti in enumerate(idx.tolist()):
            cid = int(self.card_id[ti])
            s = float(sc[j])
            if cid not in best_v or s > best_v[cid][0]:
                best_v[cid] = (s, ti)
        ranked = sorted(best_v.items(), key=lambda kv: kv[1][0], reverse=True)
        # 方案 B：取 A 前 sift_topk 张卡做 SIFT 精排
        sift_norm_map: Dict[int, Tuple[float, int, int]] = {}
        if mode.upper() == "B" and ranked and self._sift is not None:
            q_kp, q_d = self._sift_descs(crop_rgb)
            for cid, (s, ti) in ranked[:sift_topk]:
                sn, ng, inl = self._sift_sim(q_kp, q_d, ti)
                sift_norm_map[cid] = (sn, ng, inl)
            ranked = sorted(ranked, key=lambda kv: kv[1][0] + SIFT_WEIGHT * sift_norm_map.get(kv[0], (0.0, 0, 0))[0],
                            reverse=True)
        top = []
        for cid, (s, ti) in ranked[:max(1, topk)]:
            sn, ng, inl = sift_norm_map.get(cid, (0.0, 0, 0))
            top.append({
                "card_id": cid, "name": self.tpl_name[ti], "score": round(s + SIFT_WEIGHT * sn, 4),
                "score_a": round(s, 4), "sift": round(sn, 3), "sift_good": int(ng), "sift_inliers": int(inl),
                "is_evolved": bool(self.tpl_is_evo[ti]), "variant_type": self.tpl_vtype[ti],
                "card_type": self.tpl_ctype[ti], "class_id": int(self.tpl_class[ti]),
                "cost": self.tpl_cost[ti], "atk": self.tpl_atk[ti], "hp": self.tpl_hp[ti],
            })
        best = top[0] if top else None
        margin = 0.0
        if len(top) >= 2:
            margin = float(top[0]["score"] - top[1]["score"])
        rejected = bool(best is None or best["score"] < reject_min)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "topk": top, "card_id": best["card_id"] if best else None,
            "name": best["name"] if best else None, "score": best["score"] if best else None,
            "score_a": best["score_a"] if best else None, "sift": best["sift"] if best else None,
            "margin": round(margin, 4), "rejected": rejected, "n_candidates": int(len(best_v)),
            "mode": mode.upper(), "ms": round(ms, 2),
        }

    def search(self, crop_rgb: np.ndarray, kind: str = "unit", class_id: Optional[int] = None,
               candidate_ids: Optional[Iterable[int]] = None, topk: int = 5,
               super_evo: bool = False, stats: Optional[Tuple[Optional[int], Optional[int]]] = None,
               mode: str = "A", reject_min: float = REJECT_MIN_DEFAULT,
               sift_topk: int = SIFT_TOPK) -> dict:
        """在候选池内检索单张查询裁图（RGB uint8，任意尺寸）。
        返回 {"topk":[{card_id,name,score,score_a,sift,is_evolved,variant_type,card_type,class_id,cost}],
              "card_id", "name", "score", "score_a", "rejected", "margin", "ms"}。
        """
        q_patch, q_cls = self._encode_query(crop_rgb)
        return self._search_from_query(crop_rgb, q_patch, q_cls, kind=kind, class_id=class_id,
                                       candidate_ids=candidate_ids, topk=topk, super_evo=super_evo,
                                       stats=stats, mode=mode, reject_min=reject_min, sift_topk=sift_topk)

    def match_crop(self, clean: np.ndarray, box_px: Sequence[float], rect: Sequence[float],
                   **kwargs) -> dict:
        """按像素框 + 归一化插画区裁图后检索。"""
        x0, y0, x1, y1 = [float(v) for v in box_px]
        c = crop_rect(clean, (x0 / clean.shape[1], y0 / clean.shape[0],
                              x1 / clean.shape[1], y1 / clean.shape[0]))
        art = crop_rect(c, rect)
        return self.search(art, **kwargs)


def _board_crop(clean: np.ndarray, box_px: Sequence[float]) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in box_px]
    h, w = clean.shape[:2]
    return crop_rect(clean, (x0 / w, y0 / h, x1 / w, y1 / h))


def match_board(clean: np.ndarray, ctx, board: dict, class_ids: Optional[Dict[str, Optional[int]]] = None,
                candidate_ids: Optional[Dict[str, Optional[Iterable[int]]]] = None,
                mode: str = "A", topk: int = 5, reject_min: float = REJECT_MIN_DEFAULT,
                matcher: Optional[LocalMatcher] = None) -> dict:
    """对 segment_board 结果的每个槽位做卡画检索，就地把结果写到 slot["match"]。
    class_ids: {"opp": class_id|None, "me": class_id|None}；candidate_ids 同理（每侧白名单）。
    返回 {side: [match dict,...]} 按槽位顺序。
    """
    m = matcher or get_matcher()
    class_ids = class_ids or {}
    candidate_ids = candidate_ids or {}
    items: List[dict] = []
    for side in ("opp", "me"):
        cid_side = class_ids.get(side)
        cand_side = candidate_ids.get(side)
        for s in board.get(side, []):
            crop = _board_crop(clean, s["box"])
            if s["kind"] == "unit":
                rect = QUERY_RECTS["super"] if s.get("super_evolved") else QUERY_RECTS["normal"]
                art = crop_rect(crop, rect)
                stats = (s.get("atk"), s.get("hp")) if (s.get("atk_src") or "").startswith("fast") else None
                kind = "unit"
            else:
                art = crop_rect(crop, QUERY_RECTS["amulet"])
                stats = None
                kind = "amulet"
            items.append({"side": side, "slot": s, "art": art, "kind": kind, "stats": stats,
                          "class_id": cid_side, "candidate_ids": cand_side,
                          "super_evo": bool(s.get("super_evolved"))})
    out: Dict[str, List[dict]] = {"opp": [], "me": []}
    if not items:
        return out
    # 全场裁图单次批量 encode_dense，再分池检索（避免逐槽重复前向）
    patches, cls, _dev = encode_dense([it["art"] for it in items], device=m.device,
                                      batch_size=max(1, len(items)))
    for i, it in enumerate(items):
        r = m._search_from_query(
            it["art"], patches[i], cls[i], kind=it["kind"], class_id=it["class_id"],
            candidate_ids=it["candidate_ids"], topk=topk, super_evo=it["super_evo"],
            stats=it["stats"], mode=mode, reject_min=reject_min)
        it["slot"]["match"] = r
        out[it["side"]].append(r)
    return out


def get_matcher(verbose: bool = False) -> LocalMatcher:
    key = "default"
    if key not in _MATCHER_CACHE:
        _MATCHER_CACHE[key] = LocalMatcher(verbose=verbose)
    return _MATCHER_CACHE[key]


# ---------------------------------------------------------------------------
# CLI / 自检
# ---------------------------------------------------------------------------
def _selfcheck():
    t0 = time.perf_counter()
    m = get_matcher(verbose=True)
    print(f"[selfcheck] load {time.perf_counter()-t0:.2f}s")
    # 模板自匹配 sanity：取一张模板插画裁图，应找回自己 card_id
    tpls = collect_templates()
    for pick in ("希望的光彩·莉迪耶尔", "不屈的剑斗士", "一尾狐"):
        cand = [t for t in tpls if pick in os.path.basename(t["file"])]
        if not cand:
            continue
        t = cand[0]
        im = imread_rgb(t["file"])
        art = crop_rect(im, TPL_ART_RECT)
        r = m.search(art, kind="unit" if "狐" not in pick else "unit", topk=3, mode="A")
        print(f"[selfcheck] {pick} expect {t['card_id']} -> top={[(x['name'], x['card_id'], x['score']) for x in r['topk']]} "
              f"ms={r['ms']} margin={r['margin']}")
        r2 = m.search(art, kind="unit", topk=3, mode="B")
        print(f"             mode B -> top={[(x['name'], x['card_id'], x['score'], x['sift']) for x in r2['topk']]} ms={r2['ms']}")
    # 速度：随机 batch 搜索
    art = np.zeros((224, 224, 3), dtype=np.uint8)
    for _ in range(3):
        r = m.search(art, kind="unit", class_id=3, topk=3, mode="A")
        print(f"[selfcheck] pool class3 unit n={r['n_candidates']} ms={r['ms']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true")
    sub.add_parser("selfcheck")
    args = ap.parse_args()
    if args.cmd == "build":
        build_dense_index(force=args.force, verbose=True)
    elif args.cmd == "selfcheck":
        _selfcheck()
    else:
        ap.print_help()