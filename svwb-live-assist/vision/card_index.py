# -*- coding: utf-8 -*-
"""卡面插画索引：基础图（982）+ 进化图（694）+ 异画图（309）全量多变体索引。

- 基础卡图：`模拟前端素材/cards`（887 张）+ `tokens`（95 张）
- 变体卡图：`模拟前端素材/alt_cards_metadata.json`（只读）
  * evo（694 张，is_evolved=True）
  * alt_base（167 张，is_evolved=False）
  * alt_evo（142 张，is_evolved=True）
- 元数据：`svwb-v6/data/official_cards_chs.json`（只读）
- 缓存：
  * cache/card_art_index.pt（INDEX_VERSION=4，归一化缩略图张量 + HSV 颜色直方图）
  * cache/card_sift_v2.npz（SIFT_CACHE_VERSION=2，全量多变体 SIFT 特征库）
- 匹配：PyTorch GPU 批量 NCC + HSV 直方图、SIFT + RANSAC 实机牌面识别。
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

LIVE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ASSETS_DIR = os.environ.get("SVWB_ASSETS_DIR", os.path.join(os.path.dirname(LIVE_DIR), "模拟前端素材"))
DEFAULT_OFFICIAL_JSON = os.environ.get("SVWB_OFFICIAL_CARDS_JSON", os.path.join(os.path.dirname(LIVE_DIR), "svwb-v6", "data", "official_cards_chs.json"))
DEFAULT_CACHE_PATH = os.path.join(LIVE_DIR, "cache", "card_art_index.pt")

# 相对卡面原图的纯插画中心区 [x0, y0, x1, y1]（去除了顶部卡名条、四周边框与底部攻防角标）
ART_CROP = (0.18, 0.275, 0.82, 0.790)
INDEX_VERSION = 4
DEFAULT_ANGLE_LIST = (-12.0, -6.0, 0.0, 6.0, 12.0)

# SIFT 实机牌面特征库参数
SIFT_CACHE_VERSION = 2
SIFT_CARD_SIZE = (265, 343)
SIFT_NFEATURES = 400
SIFT_QUERY_NFEATURES = 350


def scan_card_images(assets_dir: str = DEFAULT_ASSETS_DIR) -> Dict[int, str]:
    """扫描 cards/ 与 tokens/ 目录，返回 {card_id: 基础卡图绝对路径}。"""
    out: Dict[int, str] = {}
    for sub in ("cards", "tokens"):
        d = os.path.join(assets_dir, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            try:
                cid = int(os.path.splitext(fn)[0].rsplit("_", 1)[-1])
            except ValueError:
                continue
            out.setdefault(cid, os.path.join(d, fn))
    return out


def scan_card_templates(
    assets_dir: str = DEFAULT_ASSETS_DIR,
    base_images: Optional[Dict[int, str]] = None,
    alt_meta_path: Optional[str] = None,
) -> List[Tuple[int, str, bool, str]]:
    """扫描全部基础卡图与进化/异画变体，返回 [(card_id, variant_type, is_evolved, image_path), ...]。

    前 N 条（N=len(base_images)）按 card_id 升序排列全部基础卡图，确保行号与 card_ids 一一对应；
    随后追加 alt_cards_metadata.json 中磁盘真实存在的 evo / alt_base / alt_evo 变体。
    """
    if base_images is None:
        base_images = scan_card_images(assets_dir)
    templates: List[Tuple[int, str, bool, str]] = []
    seen_paths = set()
    for cid in sorted(base_images.keys()):
        p = os.path.abspath(base_images[cid])
        templates.append((int(cid), "base", False, p))
        seen_paths.add(os.path.normcase(p))

    meta_file = alt_meta_path or os.path.join(assets_dir, "alt_cards_metadata.json")
    if os.path.exists(meta_file):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            variants = raw.get("variants") if isinstance(raw, dict) else []
        except Exception:
            variants = []
        extra: List[Tuple[int, str, bool, str]] = []
        for v in variants or []:
            if not isinstance(v, dict):
                continue
            try:
                cid = int(v["card_id"])
            except Exception:
                continue
            rel = str(v.get("image_file") or "").strip()
            if not rel:
                continue
            p = os.path.abspath(os.path.join(assets_dir, rel.replace("/", os.sep)))
            if not os.path.exists(p):
                continue
            np_norm = os.path.normcase(p)
            if np_norm in seen_paths:
                continue
            seen_paths.add(np_norm)
            vtype = str(v.get("variant_type") or "alt_base")
            is_evo = bool(v.get("is_evolved", False))
            extra.append((cid, vtype, is_evo, p))
        extra.sort(key=lambda t: (t[0], t[1], os.path.basename(t[3])))
        templates.extend(extra)
    return templates


def _art_crop_rgb(img_rgb: np.ndarray, crop_box: Sequence[float] = ART_CROP) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    x0, y0, x1, y1 = crop_box
    px0 = int(round(x0 * w)); px1 = int(round(x1 * w))
    py0 = int(round(y0 * h)); py1 = int(round(y1 * h))
    px0 = max(0, min(w - 2, px0)); px1 = max(px0 + 1, min(w, px1))
    py0 = max(0, min(h - 2, py0)); py1 = max(py0 + 1, min(h, py1))
    return img_rgb[py0:py1, px0:px1]


def _hsv_hist(rgb_small: np.ndarray) -> np.ndarray:
    """24 维 HSV 颜色直方图：H 16 bin + S 8 bin，L1 归一化。"""
    hsv = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).reshape(-1)
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).reshape(-1)
    v = np.concatenate([hist_h, hist_s]).astype(np.float32)
    s = float(v.sum())
    if s > 1e-8:
        v /= s
    return v


def _norm_vec(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32).reshape(-1)
    x = x - float(x.mean())
    n = float(np.linalg.norm(x))
    if n < 1e-8:
        return np.zeros_like(x)
    return x / n


def _rotated_queries(crop_rgb: np.ndarray, size: int, angles: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """把一张裁剪图做多角度旋转，返回 (归一化向量 [A,D], 直方图 [24])。

    0° 时不中心裁剪（保持与模板同一尺度）；旋转角按角度自适应收缩边缘，去除黑角。
    """
    work = 80
    base = cv2.resize(crop_rgb, (work, work), interpolation=cv2.INTER_AREA)
    vecs = []
    for ang in angles:
        if abs(ang) < 1e-6:
            rot = base
        else:
            M = cv2.getRotationMatrix2D((work / 2.0, work / 2.0), float(ang), 1.0)
            rot = cv2.warpAffine(base, M, (work, work), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            # 仅对旋转后的图收缩边缘，避免黑角/边界污染
            m = int(round(work * min(0.12, 0.05 + abs(np.sin(np.radians(float(ang)))) * 0.45)))
            if m > 0:
                rot = rot[m:work - m, m:work - m]
        rot = cv2.resize(rot, (size, size), interpolation=cv2.INTER_AREA)
        vecs.append(_norm_vec(rot.astype(np.float32) / 255.0))
    hist = _hsv_hist(cv2.resize(base, (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(vecs, axis=0), hist


class CardIndex:
    """卡面插画匹配索引（PyTorch GPU 批量 NCC + HSV 直方图 + SIFT 多变体特征库）。"""

    def __init__(
        self,
        assets_dir: str = DEFAULT_ASSETS_DIR,
        official_json: str = DEFAULT_OFFICIAL_JSON,
        cache_path: str = DEFAULT_CACHE_PATH,
        thumb_size: int = 48,
        device: Optional[torch.device] = None,
        angles: Sequence[float] = DEFAULT_ANGLE_LIST,
    ):
        self.assets_dir = assets_dir
        self.cache_path = cache_path
        self.thumb_size = int(thumb_size)
        self.angles = tuple(float(a) for a in angles)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
            except Exception:
                pass
        self.images = scan_card_images(assets_dir)
        self.templates = scan_card_templates(assets_dir, base_images=self.images)
        self.template_card_ids: List[int] = [int(t[0]) for t in self.templates]
        self.template_variants: List[str] = [str(t[1]) for t in self.templates]
        self.template_is_evolved: List[bool] = [bool(t[2]) for t in self.templates]
        self.template_paths: List[str] = [str(t[3]) for t in self.templates]
        self.card_id_to_template_rows: Dict[int, List[int]] = {}
        for ti, cid in enumerate(self.template_card_ids):
            self.card_id_to_template_rows.setdefault(cid, []).append(ti)

        self._subset_cache: Dict[Tuple[int, ...], torch.Tensor] = {}
        self._sift_cand_cache: Dict[Tuple[int, ...], torch.Tensor] = {}
        self.index = None
        self.card_ids: List[int] = []
        self.card_id_to_row: Dict[int, int] = {}
        self.built_at = 0.0
        self.cache_hit = False
        self._load_or_build(official_json)

    # ---------- 构建 / 缓存 ----------
    def _load_or_build(self, official_json: str) -> None:
        cache = None
        if os.path.exists(self.cache_path):
            try:
                cache = torch.load(self.cache_path, map_location="cpu", weights_only=False)
                ids = [int(x) for x in cache.get("card_ids", [])]
                t_cids = [int(x) for x in cache.get("template_card_ids", [])]
                t_vars = [str(x) for x in cache.get("template_variants", [])]
                t_evos = [bool(x) for x in cache.get("template_is_evolved", [])]
                if (
                    cache.get("version") != INDEX_VERSION
                    or int(cache.get("thumb_size", 0)) != self.thumb_size
                    or tuple(cache.get("art_crop", ())) != tuple(ART_CROP)
                    or ids != sorted(self.images.keys())
                    or t_cids != self.template_card_ids
                    or t_vars != self.template_variants
                    or t_evos != self.template_is_evolved
                ):
                    cache = None
            except Exception:
                cache = None
        if cache is not None:
            self.cache_hit = True
            self._install_cache(cache)
            return
        cache = self._build_cache(official_json)
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        tmp = self.cache_path + ".tmp"
        torch.save(cache, tmp)
        os.replace(tmp, self.cache_path)
        self._install_cache(cache)

    def _install_cache(self, cache: dict) -> None:
        self.card_ids = [int(x) for x in cache["card_ids"]]
        self.card_id_to_row = {cid: i for i, cid in enumerate(self.card_ids)}
        self.thumbs = cache["thumbs"].to(self.device, dtype=torch.float32)
        self.hists = cache["hists"].to(self.device, dtype=torch.float32)
        self.index = cache.get("index")
        self.built_at = float(cache.get("built_at", 0.0))
        self._subset_cache.clear()

    def _build_cache(self, official_json: str) -> dict:
        t0 = time.time()
        ids = sorted(self.images.keys())
        n_tpl = len(self.templates)
        size = self.thumb_size
        thumbs = np.zeros((n_tpl, size * size * 3), dtype=np.float32)
        hists = np.zeros((n_tpl, 24), dtype=np.float32)
        meta = {}
        if os.path.exists(official_json):
            try:
                raw = json.load(open(official_json, "r", encoding="utf-8"))
                raw = raw.get("cards", raw) if isinstance(raw, dict) else {}
                if isinstance(raw, dict):
                    meta = raw
            except Exception:
                meta = {}
        names, tokens = [], []
        for ti, (cid, _vtype, _is_evo, img_path) in enumerate(self.templates):
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"))
            art = _art_crop_rgb(rgb)
            small = cv2.resize(art, (size, size), interpolation=cv2.INTER_AREA)
            thumbs[ti] = _norm_vec(small.astype(np.float32) / 255.0)
            hists[ti] = _hsv_hist(small)
            off = meta.get(str(cid), {}) if isinstance(meta, dict) else {}
            names.append(str(off.get("name") or ""))
            tokens.append(bool(off.get("is_token", False)))
        return {
            "version": INDEX_VERSION,
            "thumb_size": size,
            "art_crop": tuple(ART_CROP),
            "angles": self.angles,
            "card_ids": ids,
            "template_card_ids": list(self.template_card_ids),
            "template_variants": list(self.template_variants),
            "template_is_evolved": list(self.template_is_evolved),
            "thumbs": torch.from_numpy(thumbs).to(torch.float16),
            "hists": torch.from_numpy(hists).to(torch.float16),
            "names": names,
            "is_token": tokens,
            "built_at": t0,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # ---------- 候选子集 ----------
    def subset_indices(self, candidate_ids: Optional[Iterable[int]]) -> torch.Tensor:
        """返回候选基础 card_id 对应的全部模板行索引（含 base / evo / alt_base / alt_evo）。"""
        if candidate_ids is None:
            return torch.arange(len(self.template_card_ids), device=self.device, dtype=torch.long)
        cids = tuple(sorted({int(c) for c in candidate_ids if int(c) in self.card_id_to_template_rows}))
        if not cids:
            return torch.arange(len(self.template_card_ids), device=self.device, dtype=torch.long)
        if cids not in self._subset_cache:
            rows: List[int] = []
            for c in cids:
                rows.extend(self.card_id_to_template_rows[c])
            if len(self._subset_cache) > 64:
                self._subset_cache.clear()
            self._subset_cache[cids] = torch.tensor(rows, device=self.device, dtype=torch.long)
        return self._subset_cache[cids]

    # ---------- 单张 / 批量匹配 ----------
    def match_crops(
        self,
        crops_rgb: Sequence[np.ndarray],
        candidate_ids: Optional[Iterable[int]] = None,
        topk: int = 3,
        hist_weight: float = 0.14,
        angles: Optional[Sequence[float]] = None,
    ) -> List[dict]:
        """批量匹配若干裁剪图（RGB uint8）。按基础 card_id 聚合各变体最高分并返回 Top-K 候选。

        crops_rgb 中为空/过小（<8px）的项返回 {"matches": [], "best": None}。
        """
        n = len(crops_rgb)
        if n == 0:
            return []
        size = self.thumb_size
        angs = tuple(angles) if angles is not None else self.angles
        idx_rows = self.subset_indices(candidate_ids)
        valid_idx: List[int] = []
        q_vecs: List[np.ndarray] = []
        q_hist: List[np.ndarray] = []
        for i, crop in enumerate(crops_rgb):
            if crop is None or not hasattr(crop, "shape") or crop.ndim != 3 or crop.shape[0] < 8 or crop.shape[1] < 8:
                continue
            vecs, hist = _rotated_queries(crop, size, angs)
            valid_idx.append(i)
            q_vecs.append(vecs)
            q_hist.append(hist)
        out: List[dict] = [{"matches": [], "best": None} for _ in range(n)]
        if not valid_idx:
            return out
        A = len(angs)
        qb = torch.from_numpy(np.stack(q_vecs, axis=0)).to(self.device)        # [B,A,D]
        hb = torch.from_numpy(np.stack(q_hist, axis=0)).to(self.device)        # [B,24]
        B = qb.shape[0]
        cand_thumb = self.thumbs.index_select(0, idx_rows)                     # [C,D]
        cand_hist = self.hists.index_select(0, idx_rows)
        with torch.inference_mode():
            # [B*A,D] @ [D,C] -> [B,A,C]，取多角度最大值
            ncc = torch.matmul(qb.reshape(B * A, -1), cand_thumb.t()).reshape(B, A, -1).max(dim=1).values
            hsim = torch.matmul(hb, cand_hist.t())
            score = (1.0 - float(hist_weight)) * ncc + float(hist_weight) * hsim
            # 同一张卡可能有多个变体进入前排，多取若干候选再按 card_id 聚合并取 Top-K
            k_raw = int(max(1, min(score.shape[1], max(topk * 6, topk + 16))))
            top_scores, top_rows = torch.topk(score, k=k_raw, dim=1, largest=True, sorted=True)
            top_ncc = torch.gather(ncc, 1, top_rows)
            top_hsim = torch.gather(hsim, 1, top_rows)
        cols = idx_rows.cpu().numpy()
        ts = top_scores.float().cpu().numpy()
        tr = top_rows.cpu().numpy()
        tn = top_ncc.float().cpu().numpy()
        th = top_hsim.float().cpu().numpy()
        t_cids = self.template_card_ids
        t_vars = self.template_variants
        t_evos = self.template_is_evolved
        k_out = max(1, int(topk))
        for j, orig_i in enumerate(valid_idx):
            matches = []
            seen_cids = set()
            for r in range(k_raw):
                ti = int(cols[int(tr[j, r])])
                cid = t_cids[ti]
                if cid in seen_cids:
                    continue
                seen_cids.add(cid)
                matches.append({
                    "card_id": cid,
                    "score": round(float(ts[j, r]), 4),
                    "ncc": round(float(tn[j, r]), 4),
                    "hist": round(float(th[j, r]), 4),
                    "variant_type": t_vars[ti],
                    "is_evolved": t_evos[ti],
                })
                if len(matches) >= k_out:
                    break
            out[orig_i] = {"matches": matches, "best": matches[0] if matches else None}
        return out

    def match_one(self, crop_rgb: np.ndarray, candidate_ids: Optional[Iterable[int]] = None, topk: int = 3, **kw) -> dict:
        return self.match_crops([crop_rgb], candidate_ids=candidate_ids, topk=topk, **kw)[0]

    def warmup(self) -> float:
        """预热一次前向（不改变匹配结果），返回毫秒耗时。"""
        dummy = np.zeros((24, 24, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        self.match_crops([dummy], candidate_ids=self.card_ids[:8], topk=1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    # ---------- SIFT 特征库：实机场面/换牌整牌定位与识别 ----------
    # 实机牌面采用「按角色重点裁剪的立绘窗口」渲染，与完整卡图的固定比例裁剪不同，
    # 使用 SIFT 局部特征对缩放/裁剪/轻度遮挡更鲁棒，并可经 RANSAC 仿射反推实机牌面中心。
    def _sift_cache_file(self) -> str:
        return os.path.join(os.path.dirname(self.cache_path), "card_sift_v2.npz")

    def _load_or_build_sift_bank(self) -> dict:
        if getattr(self, "_sift_bank", None) is not None:
            return self._sift_bank
        path = self._sift_cache_file()
        t_cids = list(self.template_card_ids)
        t_vars = list(self.template_variants)
        t_evos = list(self.template_is_evolved)
        data = None
        if os.path.exists(path):
            try:
                z = np.load(path)
                if (
                    int(z["version"]) == SIFT_CACHE_VERSION
                    and [int(x) for x in z["ids"]] == t_cids
                    and [str(x) for x in z["variants"]] == t_vars
                    and [bool(x) for x in z["is_evolved"]] == t_evos
                    and tuple(int(x) for x in z["size"]) == SIFT_CARD_SIZE
                    and int(z["nfeatures"]) == SIFT_NFEATURES
                ):
                    data = {
                        "ids": t_cids,
                        "variants": t_vars,
                        "is_evolved": t_evos,
                        "desc": z["desc"],
                        "pts": z["pts"],
                        "owner": z["owner"],
                    }
            except Exception:
                data = None
        if data is None:
            sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES)
            t0 = time.time()
            descs, pts_list, owners = [], [], []
            w_t, h_t = SIFT_CARD_SIZE
            for ti, img_path in enumerate(self.template_paths):
                if not img_path or not os.path.exists(img_path):
                    continue
                with Image.open(img_path) as im:
                    g = np.asarray(im.convert("L").resize((w_t, h_t), Image.BILINEAR))
                kp, des = sift.detectAndCompute(g, None)
                if des is None or len(kp) == 0:
                    continue
                descs.append(des.astype(np.float16))
                pts_list.append(np.asarray([k.pt for k in kp], dtype=np.float16))
                owners.append(np.full(len(kp), ti, dtype=np.int32))
            if descs:
                D = np.concatenate(descs, axis=0)
                P = np.concatenate(pts_list, axis=0)
                O = np.concatenate(owners, axis=0)
            else:
                D = np.zeros((0, 128), np.float16)
                P = np.zeros((0, 2), np.float16)
                O = np.zeros((0,), np.int32)
            data = {
                "ids": t_cids,
                "variants": t_vars,
                "is_evolved": t_evos,
                "desc": D,
                "pts": P,
                "owner": O,
            }
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.savez(
                    path,
                    version=np.array(SIFT_CACHE_VERSION),
                    ids=np.array(t_cids, dtype=np.int64),
                    variants=np.array(t_vars),
                    is_evolved=np.array(t_evos, dtype=np.bool_),
                    size=np.array(SIFT_CARD_SIZE),
                    nfeatures=np.array(SIFT_NFEATURES),
                    desc=D,
                    pts=P,
                    owner=O,
                )
            except Exception:
                pass
            try:
                self.sift_built_at = time.time() - t0
            except Exception:
                pass
        desc = data["desc"].astype(np.float32)
        norms = np.linalg.norm(desc, axis=1, keepdims=True) + 1e-6
        norm = (desc / norms).astype(np.float16)
        owner_np = data["owner"].astype(np.int64)
        # 预建每个模板行 ti 在特征库中的切片范围 [start, end)，加速 RANSAC 阶段
        n_tpl = len(t_cids)
        starts = np.zeros(n_tpl, dtype=np.int64)
        ends = np.zeros(n_tpl, dtype=np.int64)
        if len(owner_np) > 0:
            # owner_np 按 ti 非递减排列；若意外非单调则走 searchsorted 回退
            if np.all(owner_np[1:] >= owner_np[:-1]):
                for ti in range(n_tpl):
                    s = int(np.searchsorted(owner_np, ti, side="left"))
                    e = int(np.searchsorted(owner_np, ti, side="right"))
                    starts[ti] = s
                    ends[ti] = e
            else:
                starts.fill(-1)
        bank = {
            "ids": t_cids,
            "variants": t_vars,
            "is_evolved": t_evos,
            "desc": data["desc"],
            "norm": norm,
            "pts": data["pts"].astype(np.float32),
            "owner": owner_np,
            "starts": starts,
            "ends": ends,
        }
        dev = getattr(self, "device", torch.device("cpu"))
        bank["norm_t"] = torch.from_numpy(norm.astype(np.float16)).to(dev)
        bank["owner_t"] = torch.from_numpy(owner_np).to(dev)
        bank["tpl_cid_t"] = torch.tensor(t_cids, device=dev, dtype=torch.int64)
        bank["dev"] = dev
        self._sift_bank = bank
        self._sift_cand_cache.clear()
        self._sift = cv2.SIFT_create(nfeatures=SIFT_QUERY_NFEATURES)
        return bank

    def _sift_cand_rows(self, bank: dict, candidate_ids: Optional[Iterable[int]]) -> Optional[torch.Tensor]:
        """将基础卡池 candidate_ids 展开为包含全变体的 SIFT 描述子行索引（切片前过滤）。"""
        if candidate_ids is None:
            return None
        cids = tuple(sorted({int(x) for x in candidate_ids if int(x) in self.card_id_to_template_rows}))
        if not cids:
            return None
        if cids not in self._sift_cand_cache:
            starts = bank["starts"]
            ends = bank["ends"]
            owner_np = bank["owner"]
            if len(starts) > 0 and starts[0] >= 0:
                chunks = []
                for c in cids:
                    for ti in self.card_id_to_template_rows[c]:
                        s, e = int(starts[ti]), int(ends[ti])
                        if e > s:
                            chunks.append(np.arange(s, e, dtype=np.int64))
                rows = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.int64)
            else:
                ti_set = set()
                for c in cids:
                    ti_set.update(self.card_id_to_template_rows[c])
                mask = np.isin(owner_np, list(ti_set))
                rows = np.nonzero(mask)[0].astype(np.int64)
            if len(self._sift_cand_cache) > 64:
                self._sift_cand_cache.clear()
            self._sift_cand_cache[cids] = torch.from_numpy(rows).to(bank["dev"], dtype=torch.long)
        return self._sift_cand_cache[cids]

    def identify_tiles(self, crops_rgb: Sequence[np.ndarray], topk: int = 3,
                       candidate_ids: Optional[Iterable[int]] = None) -> List[dict]:
        """用 SIFT + RANSAC 识别若干实机牌面裁剪图。

        每项返回:
          {
            "matches": [{card_id, inliers, votes, scale, center_px:[x,y], is_evolved, variant_type}...],
            "best": matches[0] or None
          }
        同一 card_id 若有多个变体（base/evo/alt_base/alt_evo）得票，RANSAC 后按最高 inliers 选最优变体。
        """
        n = len(crops_rgb)
        out: List[dict] = [{"matches": [], "best": None} for _ in range(n)]
        if n == 0:
            return out
        bank = self._load_or_build_sift_bank()
        dev = bank["dev"]
        norm_t = bank["norm_t"]
        owner_t = bank["owner_t"]
        tpl_cid_t = bank["tpl_cid_t"]
        t_cids = bank["ids"]
        t_vars = bank["variants"]
        t_evos = bank["is_evolved"]
        starts = bank["starts"]
        ends = bank["ends"]

        cand_rows = self._sift_cand_rows(bank, candidate_ids)
        if cand_rows is not None and cand_rows.numel() >= 2:
            sub_norm = norm_t.index_select(0, cand_rows)
            sub_owner = owner_t.index_select(0, cand_rows)
        else:
            sub_norm = norm_t
            sub_owner = owner_t

        if sub_norm.shape[0] < 2:
            return out

        sift = self._sift
        desc_all = bank["desc"]
        pts_all = bank["pts"]
        use_fp16_mm = (dev.type == "cuda")

        for qi, crop in enumerate(crops_rgb):
            if crop is None or not hasattr(crop, "shape") or crop.ndim != 3 or crop.shape[0] < 24 or crop.shape[1] < 24:
                continue
            gray = cv2.cvtColor(np.ascontiguousarray(crop[:, :, :3]), cv2.COLOR_RGB2GRAY)
            kp, des = sift.detectAndCompute(gray, None)
            if des is None or len(kp) < 4:
                continue
            q = des.astype(np.float32)
            q /= (np.linalg.norm(q, axis=1, keepdims=True) + 1e-6)
            q_t = torch.from_numpy(q.astype(np.float16)).to(dev)
            with torch.inference_mode():
                if use_fp16_mm:
                    sim = q_t @ sub_norm.t()
                else:
                    sim = q_t.float() @ sub_norm.float().t()
                k_top = min(6, int(sim.shape[1]))
                vals, idx = sim.topk(k_top, dim=1)
                vals_f = vals.float()
                top_ti = sub_owner[idx]
                top_cid = tpl_cid_t[top_ti]
                # 仅以「不同基础 card_id 的最高相似度」作 Lowe 比值分母，避免同卡多变体相互压制
                diff_mask = top_cid != top_cid[:, :1]
                has_other = diff_mask.any(dim=1)
                other_vals = vals_f.masked_fill(~diff_mask, -1.0).max(dim=1).values
                fallback = vals_f[:, -1].abs() * 0.85 if k_top >= 2 else vals_f[:, 0].abs() * 0.85
                denom = torch.where(has_other, other_vals.abs(), fallback) + 1e-6
                ratio = vals_f[:, 0] / denom
                good = ratio > 1.06
                owners_q = top_ti[:, 0].cpu().numpy()
                good_np = good.cpu().numpy()
            votes: Dict[int, int] = {}
            for ow in owners_q[good_np]:
                ti_w = int(ow)
                votes[ti_w] = votes.get(ti_w, 0) + 1
            if not votes:
                continue
            top_owners = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[: max(topk * 2 + 4, 8)]
            qpts = np.asarray([k.pt for k in kp], dtype=np.float32)
            raw_matches: List[dict] = []
            for ti, vcnt in top_owners:
                ti = int(ti)
                if len(starts) > 0 and starts[0] >= 0:
                    s, e = int(starts[ti]), int(ends[ti])
                    cdesc = desc_all[s:e].astype(np.float32)
                    cpts = pts_all[s:e]
                else:
                    sub_mask = bank["owner"] == ti
                    cdesc = desc_all[sub_mask].astype(np.float32)
                    cpts = pts_all[sub_mask]
                if len(cdesc) < 3:
                    continue
                cn = cdesc / (np.linalg.norm(cdesc, axis=1, keepdims=True) + 1e-6)
                simc = (q @ cn.T)
                bi = simc.argmax(axis=1)
                bv = simc.max(axis=1)
                m = bv > 0.72
                inl = 0
                scale = 0.0
                center = None
                if int(m.sum()) >= 3:
                    Minv, inliers = cv2.estimateAffinePartial2D(
                        qpts[m], cpts[bi[m]], method=cv2.RANSAC, ransacReprojThreshold=6.0
                    )
                    if Minv is not None and inliers is not None:
                        sc_est = float(np.hypot(Minv[0, 0], Minv[1, 0]))
                        if 0.45 <= sc_est <= 2.5:
                            inl = int(inliers.sum())
                            scale = sc_est
                            # Minv 映射 query_crop → card_template，其逆映射牌面中心回裁剪图
                            try:
                                Mi = cv2.invertAffineTransform(Minv)
                                ccenter = np.array([SIFT_CARD_SIZE[0] / 2.0, SIFT_CARD_SIZE[1] / 2.0, 1.0], dtype=np.float32)
                                cp = Mi @ ccenter
                                center = [round(float(cp[0]), 1), round(float(cp[1]), 1)]
                            except Exception:
                                center = None
                if inl < 3 and vcnt < 4:
                    continue
                raw_matches.append({
                    "card_id": int(t_cids[ti]),
                    "inliers": int(inl),
                    "votes": int(vcnt),
                    "scale": round(scale, 3),
                    "center_px": center,
                    "is_evolved": bool(t_evos[ti]),
                    "variant_type": str(t_vars[ti]),
                })
            if not raw_matches:
                continue
            # 同一张基础卡多个变体（如 base 与 evo）均命中时，按最高 (inliers, votes) 选最优变体
            best_by_cid: Dict[int, dict] = {}
            for rm in raw_matches:
                cid = rm["card_id"]
                prev = best_by_cid.get(cid)
                if prev is None or (rm["inliers"], rm["votes"]) > (prev["inliers"], prev["votes"]):
                    best_by_cid[cid] = rm
            matches = sorted(best_by_cid.values(), key=lambda d: (-d["inliers"], -d["votes"], d["card_id"]))
            out[qi] = {"matches": matches[:topk], "best": matches[0]}
        return out

    def get_art_crop(self, card_id: int, out_size: Optional[int] = None,
                     image_path: Optional[str] = None) -> Optional[np.ndarray]:
        """读取某张卡原图（或指定变体路径）并裁剪插画中心区（供测试 / 数据增强 / 调试）。"""
        p = image_path or self.images.get(int(card_id))
        if not p or not os.path.exists(p):
            return None
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"))
        art = _art_crop_rgb(rgb)
        if out_size:
            art = cv2.resize(art, (int(out_size), int(out_size)), interpolation=cv2.INTER_AREA)
        return art


def augment_art_crop(art_rgb: np.ndarray, angle_deg: float, jitter: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
                     brightness: float = 1.0) -> np.ndarray:
    """对插画裁剪图做合成增强（旋转 ±angle + 轻微平移/缩放 + 亮度抖动），用于自检。"""
    h, w = art_rgb.shape[:2]
    dx, dy, scale, _ = jitter
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), float(scale))
    M[0, 2] += dx * w
    M[1, 2] += dy * h
    rot = cv2.warpAffine(art_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(rot.astype(np.float32) * float(brightness), 0, 255).astype(np.uint8)
    return out
