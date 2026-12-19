# -*- coding: utf-8 -*-
"""svwb-live-assist 端到端离线自检脚本。

覆盖：
1. 卡面插画索引：982 张全量索引 + 随机 20 张合成增强（裁剪/旋转 ±10°/亮度）缩池 Top-1 ≥95% + GPU 批量 <30ms
2. advisor：真实兔子教中盘 LiveSpec -> swb_core.live_position -> Teacher.analyze -> Top-3 候补 + 贝叶斯形态
3. 服务接口：bootstrap / session/setup / vision/frame（2 帧防抖）/ state/override / advice/analyze / roi / card_img
4. 红线：svwb-v6 目录相对基线无任何新建/改动文件
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import os
import random
import shutil
import statistics
import time
import traceback
from collections import Counter

LIVE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)
os.chdir(LIVE_DIR)

import cv2
import numpy as np
import torch
from PIL import Image

PASS = []
FAIL = []


def check(cond: bool, msg: str):
    if cond:
        PASS.append(msg)
        print(f"[PASS] {msg}", flush=True)
    else:
        FAIL.append(msg)
        print(f"[FAIL] {msg}", flush=True)
        raise AssertionError(msg)


def has_chinese(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in str(text or ""))


def section(title: str):
    print(f"\n========== {title} ==========", flush=True)


# ---------------------------------------------------------------------------
# 1. 卡面索引自检
# ---------------------------------------------------------------------------
def test_card_index():
    section("1. 卡面插画索引与缩池匹配")
    from vision.card_index import CardIndex, augment_art_crop

    t0 = time.time()
    idx = CardIndex()
    print(f"索引卡牌：{len(idx.card_ids)} 张；图片：{len(idx.images)} 张；缓存命中：{idx.cache_hit}；加载/构建耗时 {time.time() - t0:.2f}s", flush=True)
    check(len(idx.card_ids) == 982 and len(idx.images) == 982, "卡面索引覆盖全部 982 张（887 可收集 + 95 衍生物）")
    check(os.path.exists(idx.cache_path), f"索引缓存已生成：{idx.cache_path} ({os.path.getsize(idx.cache_path) / 1048576:.1f} MB)")
    cache = torch.load(idx.cache_path, map_location="cpu", weights_only=False)
    check(tuple(cache["thumbs"].shape)[1] == 48 * 48 * 3 and tuple(cache["hists"].shape)[1] == 24,
          "缓存包含归一化缩略图张量 + HSV 颜色直方图")

    rng = random.Random(20261217)
    pool = rng.sample(idx.card_ids, 20)  # 20 卡卡组缩池
    crops, truth, aug_desc = [], [], []
    for cid in pool:
        art = idx.get_art_crop(cid)
        ang = rng.choice([-10, -7, -4, 4, 7, 10])
        scale = rng.uniform(0.92, 1.06)
        dx, dy = rng.uniform(-0.035, 0.035), rng.uniform(-0.035, 0.035)
        bright = rng.uniform(0.86, 1.14)
        crops.append(augment_art_crop(art, ang, (dx, dy, scale, 0), bright))
        truth.append(cid)
        aug_desc.append((ang, round(bright, 2)))

    # 预热 GPU 与前向
    for _ in range(3):
        idx.match_crops(crops, candidate_ids=pool, topk=3)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    res = None
    for _ in range(5):
        t = time.perf_counter()
        res = idx.match_crops(crops, candidate_ids=pool, topk=3)
        if idx.device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000.0)
    top1 = sum(1 for r, c in zip(res, truth) if r["best"] and int(r["best"]["card_id"]) == c)
    acc = top1 / len(truth) * 100.0
    med_ms = statistics.median(times)
    print(f"20 张合成增强（±10° 旋转 + 平移/缩放 + 亮度抖动 {aug_desc[:5]}…）缩池 Top-1：{top1}/20 = {acc:.1f}%", flush=True)
    print(f"批量匹配耗时（20 张 × 5 角度，设备 {idx.device}）：中位数 {med_ms:.2f} ms；5 次={[round(x, 2) for x in times]}", flush=True)
    check(top1 >= 19, f"缩池 Top-1 匹配率 {acc:.1f}% ≥ 95%")
    check(med_ms < 30.0, f"单次 GPU 批量匹配中位耗时 {med_ms:.2f} ms < 30 ms")

    # 1.2 多变体回归：982 基础卡 + 1,003 进化/异画变体 = 1,985 模板；随机 10 张 evo + 10 张 alt 做 NCC & SIFT 验证
    n_tpl = len(idx.template_card_ids)
    n_var = sum(1 for v in idx.template_variants if v != "base")
    check(n_tpl == 1985 and n_var == 1003,
          f"CardIndex 成功加载 982 基础图 + 1,003 变体图（总模板数 {n_tpl}）")
    evo_rows = [i for i, v in enumerate(idx.template_variants) if v == "evo"]
    alt_rows = [i for i, v in enumerate(idx.template_variants) if v in ("alt_base", "alt_evo")]
    check(len(evo_rows) == 694 and len(alt_rows) == 309,
          f"变体分布核对：evo={len(evo_rows)} / alt={len(alt_rows)}")
    pick_evo = rng.sample(evo_rows, 10)
    pick_alt = rng.sample(alt_rows, 10)
    test_rows = pick_evo + pick_alt
    ncc_crops, sift_tiles, exp_cids, exp_evos, exp_vtypes = [], [], [], [], []
    for ti in test_rows:
        cid = idx.template_card_ids[ti]
        is_evo = idx.template_is_evolved[ti]
        vtype = idx.template_variants[ti]
        p = idx.template_paths[ti]
        art = idx.get_art_crop(cid, image_path=p)
        ncc_crops.append(augment_art_crop(art, rng.choice([-6, 0, 6]), (0.0, 0.0, 1.0, 0), 1.0))
        with Image.open(p) as im:
            rgb_full = np.asarray(im.convert("RGB"))
        h_f, w_f = rgb_full.shape[:2]
        # 模拟实机立绘窗口：截取插画中上部并缩放到约 150x132
        tile_crop = cv2.resize(
            rgb_full[int(0.18 * h_f):int(0.76 * h_f), int(0.10 * w_f):int(0.90 * w_f)],
            (150, 132), interpolation=cv2.INTER_AREA,
        )
        sift_tiles.append(tile_crop)
        exp_cids.append(cid)
        exp_evos.append(is_evo)
        exp_vtypes.append(vtype)

    ncc_res = idx.match_crops(ncc_crops, candidate_ids=None, topk=3)
    sift_res = idx.identify_tiles(sift_tiles, topk=3, candidate_ids=None)
    ncc_hits = sum(1 for r, c in zip(ncc_res, exp_cids) if r["best"] and int(r["best"]["card_id"]) == c)
    ncc_evo_ok = sum(1 for r, c, ev in zip(ncc_res[:10], exp_cids[:10], exp_evos[:10])
                     if r["best"] and int(r["best"]["card_id"]) == c and bool(r["best"].get("is_evolved")) is ev)
    sift_hits = sum(1 for r, c in zip(sift_res, exp_cids) if r["best"] and int(r["best"]["card_id"]) == c)
    sift_evo_ok = sum(1 for r, c, ev in zip(sift_res[:10], exp_cids[:10], exp_evos[:10])
                      if r["best"] and int(r["best"]["card_id"]) == c and bool(r["best"].get("is_evolved")) is ev)
    check(ncc_hits == 20 and ncc_evo_ok == 10,
          f"NCC 随机 10 evo + 10 alt 全量检索：card_id 命中 {ncc_hits}/20，evo is_evolved=True {ncc_evo_ok}/10")
    check(sift_hits == 20 and sift_evo_ok == 10,
          f"SIFT 随机 10 evo + 10 alt 全量检索：card_id 命中 {sift_hits}/20，evo is_evolved=True {sift_evo_ok}/10")

    return {"accuracy": round(acc, 1), "top1": top1, "batch_ms_median": round(med_ms, 2),
            "batch_ms_all": [round(x, 2) for x in times], "templates": n_tpl, "sift_var_hits": sift_hits}


# ---------------------------------------------------------------------------
# 2. advisor 真实兔子教中盘 LiveSpec 自检
# ---------------------------------------------------------------------------
def _live_side_board(spec_board):
    out = []
    for b in spec_board:
        if b.get("kind") == "unit":
            out.append({
                "kind": "unit", "card": int(b["card"]), "atk": int(b.get("atk", 0)),
                "hp": int(b.get("hp", 1)), "max_hp": int(b.get("max_hp") or b.get("hp") or 1),
                "attacked": bool(b.get("attacked", False)), "summoned_this_turn": bool(b.get("summoned_this_turn", False)),
                "evolved": bool(b.get("evolved", False)), "super_evolved": bool(b.get("super_evolved", False)),
                "kw": list(b.get("kw") or []),
            })
        else:
            out.append({"kind": "amulet", "card": int(b["card"]), "countdown": b.get("countdown"), "activated": bool(b.get("activated", False))})
    return out


def real_rabbit_midgame_state():
    """用真实引擎跑一局兔子教镜像并推进到中盘，再用 live_view 取真实公开视角盘面。"""
    import advisor
    import swb_core
    decks = advisor.load_decks()
    deck = next(d for d in decks if d["archetype"] == "兔子教")
    ids = [int(x) for x in deck["card_ids"]]
    g = swb_core.new_game(ids, 6, ids, 6, 42, 0)
    rng = random.Random(7)
    for _ in range(40):
        if g.terminated or g.truncated:
            break
        g.step(rng.choice([int(x) for x in g.legal_actions()]))
    check((not g.terminated) and int(g.turn) >= 6, f"真实兔子教镜像已推进至中盘（第 {int(g.turn)} 回合，未终局）")
    spec = json.loads(swb_core.live_view(g, 0, 999))
    state = {
        "turn": int(spec["turn"]), "first": int(spec["first"]), "seed": 20261217,
        "me": {
            "class_id": int(spec["me"]["class_id"]), "hp": int(spec["me"]["hp"]), "max_hp": 20,
            "pp": int(spec["me"]["pp"]), "max_pp": int(spec["me"]["max_pp"]),
            "evo": int(spec["me"]["evo"]), "super_evo": int(spec["me"]["super_evo"]),
            "turns_started": int(spec["me"]["turns_started"]), "shadows": 0,
            "hand": [int(x) for x in spec["me"]["hand"]],
            "deck": [int(x) for x in spec["me"]["deck"]],
            "deck_list": [int(x) for x in spec["me"]["deck_list"]],
            "deck_count": len(spec["me"]["deck"]),
            "graveyard": [int(x) for x in spec["me"]["graveyard"]],
            "played": [int(x) for x in spec["me"]["played"]],
            "board": _live_side_board(spec["me"]["board"]),
        },
        "opp": {
            "class_id": int(spec["opp"]["class_id"]), "hp": int(spec["opp"]["hp"]), "max_hp": 20,
            "pp": int(spec["opp"]["pp"]), "max_pp": int(spec["opp"]["max_pp"]),
            "evo": int(spec["opp"]["evo"]), "super_evo": int(spec["opp"]["super_evo"]),
            "turns_started": int(spec["opp"]["turns_started"]), "shadows": 0,
            "hand": [], "hand_count": int(spec["opp"].get("hand_hidden", 0)),
            "deck_count": int(spec["opp"]["deck_count"]),
            "revealed": [int(x) for x in spec["opp"]["revealed"]],
            "graveyard": [int(x) for x in spec["opp"]["graveyard"]],
            "played": [int(x) for x in spec["opp"]["played"]],
            "board": _live_side_board(spec["opp"]["board"]),
        },
    }
    return state, deck


def test_advisor():
    section("2. advisor：真实兔子教中盘 LiveSpec 推演")
    import advisor
    from tracker import LiveTracker

    state, deck = real_rabbit_midgame_state()
    tr = LiveTracker()
    snap = tr.reset(deck["id"], opp_class_id=6, first=0, model_id="v8_lapin_s2")
    merged = tr.apply_override({
        "turn": state["turn"], "first": state["first"],
        "me": {k: state["me"][k] for k in ("hp", "pp", "max_pp", "evo", "super_evo", "hand", "board", "graveyard", "played", "deck_count")},
        "opp": {k: state["opp"][k] for k in ("class_id", "hp", "pp", "max_pp", "evo", "super_evo", "hand_count", "deck_count", "graveyard", "played", "board", "revealed")},
    })
    extra = {"draw_probs": tr.draw_probabilities(8), "opp_public": list(tr.opp_public)}
    t0 = time.time()
    res = advisor.analyze(merged["state"], "v8_lapin_s2", extra=extra)
    wall = (time.time() - t0) * 1000.0
    steps = res["best"]["steps"]
    cands = res["candidates"]
    print(f"主推荐胜率 {res['best']['win_pct']}% ｜ 推荐路线：" + " → ".join(s["desc_zh"] for s in steps), flush=True)
    print(f"PIMC {res['pimc_ms']} ms ｜ 总 {res['elapsed_ms']} ms ｜ 实际墙钟 {wall:.0f} ms ｜ 斩杀={res['lethal']['triggered']} ｜ 对手形态={res['opp_belief']}", flush=True)
    for c in cands:
        print(f"  路线#{c['rank']} {c['label']} 胜率 {c['win_pct']}% Δ{c['delta_pct']:+.1f}%：" + " → ".join(s["desc_zh"] for s in c["steps"]), flush=True)
    check(res.get("ok") is True and len(steps) >= 1, "Teacher.analyze 返回有效主路线")
    check(all(has_chinese(s["desc_zh"]) for s in steps), f"主路线 {len(steps)} 步均为中文动作描述")
    check(len(cands) == 3, f"生成 Top-3 完整回合路线（实际 {len(cands)} 条，含主推荐）")
    check(all(len(c["steps"]) >= 1 and all(has_chinese(s["desc_zh"]) for s in c["steps"]) for c in cands), "候补路线均带完整中文步骤")
    check(len(res["opp_belief"]) >= 1, f"贝叶斯对手形态推断正常：{res['opp_belief'][:3]}")
    check(len(tr.draw_probabilities(8)) >= 1, "己方剩余牌库关键牌下一抽概率已计算")
    # 优雅降级
    err_msgs = []
    for bad in ({"me": {"class_id": 0}, "opp": {"class_id": 6}}, {"me": {"class_id": 6, "hand": [], "board": []}, "opp": {"class_id": 6}}):
        try:
            advisor.analyze(bad, "v8_lapin_s2")
        except advisor.AdvisorError as exc:
            err_msgs.append(str(exc))
    check(len(err_msgs) == 2 and all(has_chinese(m) for m in err_msgs), f"缺项盘面优雅降级为中文提示：{err_msgs}")
    return res


# ---------------------------------------------------------------------------
# 3. 合成测试画面 + HTTP 接口自检
# ---------------------------------------------------------------------------
def _px(rect, W, H):
    from vision import roi_config as roi
    x0, y0, x1, y1 = roi.rect_to_pixels(list(rect), W, H)
    return x0, y0, x1 - x0, y1 - y0


def make_synthetic_frame(cfg, me_cards, opp_cards, texts, hand_cards=None):
    """生成 1280x720 合成战斗截图（按实机新布局：居中动态场面 + 各 HUD 数值区）。"""
    import advisor
    from vision import roi_config as roi

    W, H = 1280, 720
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3), np.float32)
    img[:, :, 0] = 20 + xx / W * 22
    img[:, :, 1] = 35 + yy / H * 30
    img[:, :, 2] = 55 + yy / H * 45
    img = img.astype(np.uint8).copy()

    def put(text, rect, scale=0.85, color=(245, 248, 255), thick=2):
        x, y, w, h = _px(rect, W, H)
        cv2.putText(img, str(text), (x + 4, y + int(h * 0.78)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    def paste(cid, rect, fit=0.96, cx_off=0.0, cy_off=0.0):
        x, y, w, h = _px(rect, W, H)
        im = Image.open(advisor.IMAGE_INDEX[int(cid)]).convert("RGB")
        sc = min(w * fit / im.width, h * fit / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        arr = np.asarray(im.resize((nw, nh), Image.LANCZOS))
        px0, py0 = x + (w - nw) // 2 + int(cx_off), y + (h - nh) // 2 + int(cy_off)
        px0 = max(0, min(W - nw, px0)); py0 = max(0, min(H - nh, py0))
        img[py0:py0 + nh, px0:px0 + nw] = arr

    # 场面：居中动态排布（N 张牌），整卡贴到布局中心
    for side, cards in (("me", me_cards), ("opp", opp_cards)):
        centers = roi.board_layout_centers(cfg, side, len(cards))
        for cid, s in zip(cards, centers):
            tile = [s[0] - 0.050, s[1] - 0.112, 0.100, 0.224]
            paste(cid, tile, fit=0.98)
    # 能量点框：当前值 + "/上限"（分列绘制）
    for key, val in (("me_pp", texts.get("me_pp")), ("opp_pp", texts.get("opp_pp"))):
        if not val or "/" not in str(val):
            continue
        cur, mx = str(val).split("/", 1)
        x, y, w, h = cfg["regions"][key]
        put(cur, [x + 0.29 * w, y + 0.05 * h, 0.22 * w, 0.62 * h], scale=0.62)
        put("/" + mx, [x + 0.55 * w, y + 0.05 * h, 0.40 * w, 0.62 * h], scale=0.62)
    # 统计条三项数字
    for side, prefix in (("me", "me"), ("opp", "opp")):
        for field, key in (("hand_count", f"{prefix}_hand_count"), ("deck_count", f"{prefix}_deck_count"),
                           ("graveyard_count", f"{prefix}_graveyard_count")):
            val = texts.get(key)
            if val is not None:
                put(val, cfg["regions"][key], scale=0.55)
    # 体力盾牌回退框（无盾牌图形时 pipeline 走静态 ROI 回退）
    for key in ("me_hp", "opp_hp"):
        val = texts.get(key)
        if val is not None:
            x, y, w, h = cfg["regions"][key]
            cv2.rectangle(img, (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H)), (120, 30, 30), -1)
            put(val, cfg["regions"][key], scale=0.75, color=(255, 240, 180))
    # 结束回合按钮 / 额外能量点按钮
    put("结束回合", cfg["regions"]["end_turn"], scale=0.55)
    put("能量点+1", cfg["regions"]["me_extra_pp"], scale=0.45, color=(40, 40, 40), thick=1)
    return img


def test_server():
    section("3. FastAPI 接口与视觉流水线（TestClient）")
    import advisor
    from fastapi.testclient import TestClient
    import server
    from vision import roi_config as roi

    check(os.path.abspath(server.__file__).lower() == os.path.join(LIVE_DIR, "server.py").lower(),
          f"加载的是独立目录 server.py（{server.__file__}）")
    client = TestClient(server.app)
    orig_roi = client.get("/api/roi").json()["config"]
    default_cfg = roi.default_roi()

    # 3.1 bootstrap
    r = client.get("/api/bootstrap")
    check(r.status_code == 200, "GET /api/bootstrap -> 200")
    boot = r.json()
    check(boot["card_count"] == 982 and len(boot["cards"]) == 982, f"/api/bootstrap 返回全量简体中文卡表 {boot['card_count']} 张（含拼音字段）")
    sample_c = boot["cards"]["10962120"]
    check(sample_c["name"] == "奇迹独角兔" and sample_c["py"] and "py_short" in sample_c, f"卡表含中文名与拼音检索字段（{sample_c['name']} / {sample_c['py']} / {sample_c['py_short']}）")
    check({m["id"] for m in boot["models"]} == {"v8_lapin_s2", "v8_long_6h"}, "模型列表包含 v8_lapin_s2 与 v8_long_6h")
    check(len(boot["decks"]) >= 100, f"卡组列表已合并自组 / v8 训练卡池 / 内置卡组（{len(boot['decks'])} 套）")
    check(boot.get("default_deck_id") == "arena_bishop_13" and any(d["id"] == "arena_bishop_13" for d in boot["decks"]),
          f"v8 训练卡池 arena_bishop_13 已接入并设为默认卡组（default_deck_id={boot.get('default_deck_id')}）")
    check([p["id"] for p in boot.get("search_profiles", [])] == ["standard", "deep", "ultra"],
          f"/api/bootstrap 返回三档搜索配置：{[p['label'] for p in boot.get('search_profiles', [])]}")
    check(len(boot.get("emblems", [])) >= 10 and all(has_chinese(e["label"]) for e in boot["emblems"]),
          f"/api/bootstrap 提供中文纹章附加效果清单（{len(boot['emblems'])} 个）")

    # 3.2 card image
    r = client.get("/api/card_img/10962120")
    check(r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"), "GET /api/card_img/{card_id} 返回真实卡图")
    check(client.get("/api/card_img/1").status_code == 404, "未知卡图返回 404 中文错误")

    # 3.3 ROI：使用默认配置跑合成画面测试，结束后恢复用户配置
    r = client.post("/api/roi", json={"config": default_cfg})
    check(r.status_code == 200, "POST /api/roi 保存默认 ROI 成功")
    cfg = r.json()["config"]
    check(cfg["hand_fan"]["cx"] == default_cfg["hand_fan"]["cx"] and len(cfg["regions"]) >= 20, "ROI 配置结构完整（game_area / offsets / regions / hand_fan）")

    # 3.4 session setup
    rabbit = next(d for d in boot["decks"] if d["archetype"] == "兔子教")
    r = client.post("/api/session/setup", json={"deck_id": rabbit["id"], "opp_class_id": 6, "first": 0, "model_id": "v8_lapin_s2"})
    check(r.status_code == 200, f"POST /api/session/setup 选定我方卡组「{rabbit['name']}」")
    st = r.json()["state"]
    check(len(st["me"]["deck_list"]) == 40 and st["me"]["deck_count"] == 40 and st["opp"]["class_id"] == 6, "开局追踪器初始化：40 张初始牌库 / 对手职业=主教")
    r = client.post("/api/advice/analyze", json={})
    check(r.status_code == 400 and has_chinese(r.json().get("detail", "")), f"空盘面分析优雅返回 400 中文提示：{r.json().get('detail')}")

    # 3.5 合成测试图（兔子教真实卡牌）: 2 张我方场面 + 3 张对手场面，无手牌
    deck_ids = [int(x) for x in advisor.get_deck_by_id(rabbit["id"])["card_ids"]]
    uniq_followers = [c for c in dict.fromkeys(deck_ids) if advisor.CARD_META[c]["card_type"] == "随从"]
    me_cards, opp_cards = uniq_followers[:2], uniq_followers[2:5]
    texts = {
        "turn": "MY TURN 5",
        "me_hp": "20", "me_pp": "5/7", "me_evo": "2", "me_super_evo": "2",
        "me_hand_count": "0", "me_deck_count": "35", "me_graveyard_count": "2", "me_shadows": "0",
        "opp_hp": "18", "opp_pp": "4/6", "opp_evo": "2", "opp_super_evo": "2",
        "opp_hand_count": "5", "opp_deck_count": "33", "opp_graveyard_count": "4", "opp_shadows": "1",
    }
    frame = make_synthetic_frame(cfg, me_cards, opp_cards, texts)
    ok_png, png = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    check(ok_png, "合成测试截图生成成功")

    def post_frame(img, auto=False):
        ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return client.post("/api/vision/frame", files={"file": ("synthetic.png", buf.tobytes(), "image/png")},
                           data={"auto_analyze": "true" if auto else "false", "use_ocr": "true"})

    r = post_frame(frame, auto=False)
    check(r.status_code == 200, "POST /api/vision/frame 首次上传合成截图 -> 200")
    fr = r.json()
    check(fr["accepted"] is True and fr["merged"] is True, "首帧直接接受并写入追踪器")
    parsed = fr["parsed_state"]
    me_b = [x["card"] for x in parsed["me"]["board"] if x]
    op_b = [x["card"] for x in parsed["opp"]["board"] if x]
    check(me_b == me_cards, f"我方场面 5 格插画匹配正确：{me_b} == {me_cards}")
    check(op_b == opp_cards, f"对手场面 5 格插画匹配正确：{op_b} == {opp_cards}")
    check(parsed["me"]["hp"] == 20 and parsed["me"]["pp"] == 5 and parsed["me"]["max_pp"] == 7 and parsed["me"]["hand_count"] == 0,
          f"己方 OCR 数值正确：HP={parsed['me']['hp']} PP={parsed['me']['pp']}/{parsed['me']['max_pp']} 手牌={parsed['me']['hand_count']}")
    check(parsed["opp"]["hp"] == 18 and parsed["opp"]["pp"] == 4 and parsed["opp"]["max_pp"] == 6 and parsed["opp"]["deck_count"] == 33,
          f"对手 OCR 数值正确：HP={parsed['opp']['hp']} PP={parsed['opp']['pp']}/{parsed['opp']['max_pp']} 牌库={parsed['opp']['deck_count']}")
    check(len(fr["overlay_boxes"]) >= 20 and all("rect" in b and "label" in b for b in fr["overlay_boxes"]), f"overlay_boxes 返回 {len(fr['overlay_boxes'])} 个归一化识别框")
    check(fr["tracker"]["deck_remaining"] == 35 and len(fr["tracker"]["draw_probs"]) >= 1, "视觉帧返回追踪器：剩余牌库 35 / 40 与下一抽概率")
    r2 = post_frame(frame, auto=False)
    check(r2.status_code == 200 and r2.json()["accepted"] is False and r2.json()["pending_change"] is False, "相同第二帧：防抖判定未变化（accepted=False）")

    # 2 帧防抖：改体力 20 -> 19，第一帧只挂起，第二帧才提交
    texts2 = dict(texts); texts2["me_hp"] = "19"
    frame2 = make_synthetic_frame(cfg, me_cards, opp_cards, texts2)
    r3 = post_frame(frame2, auto=False)
    j3 = r3.json()
    check(r3.status_code == 200 and j3["accepted"] is False and j3["pending_change"] is True and j3["state"]["me"]["hp"] == 20,
          "画面变化第 1 帧：2 帧防抖挂起，不覆盖当前盘面（HP 仍为 20）")
    r4 = post_frame(frame2, auto=False)
    j4 = r4.json()
    check(r4.status_code == 200 and j4["accepted"] is True and j4["state"]["me"]["hp"] == 19, "画面变化第 2 帧：连续一致后提交（HP=19）")

    # 3.6 立即分析（基于刚识别的真实盘面）
    r = client.post("/api/advice/analyze", json={"model_id": "v8_lapin_s2"})
    check(r.status_code == 200, "POST /api/advice/analyze（v8_lapin_s2）基于识别盘面 -> 200")
    adv = r.json()
    print(f"  接口分析：胜率 {adv['best']['win_pct']}% ｜ PIMC {adv['pimc_ms']} ms ｜ 路线：" + " → ".join(s["desc_zh"] for s in adv["best"]["steps"]), flush=True)
    check(adv["ok"] and len(adv["best"]["steps"]) >= 1 and all(has_chinese(s["desc_zh"]) for s in adv["best"]["steps"]), "接口主推荐动作为中文完整路线")
    check(len(adv["candidates"]) == 3, f"接口 Top-3 候补方案完整（{len(adv['candidates'])} 条）")
    check(len(adv["opp_belief"]) >= 2 and len(adv["draw_probs"]) >= 1, "接口返回对手形态后验与关键牌下一抽概率")
    for key in ("lethal", "warnings", "opp_belief", "draw_probs", "candidates", "best", "elapsed_ms", "pimc_ms", "model_id"):
        check(key in adv, f"分析响应包含字段 {key}")

    # 3.7 手动修正 + 重算（含纹章附加效果）
    hand_cards = uniq_followers[5:8]
    emblem_id = "zoe_dazzling_hope" if any(e["id"] == "zoe_dazzling_hope" for e in boot["emblems"]) else boot["emblems"][0]["id"]
    r = client.post("/api/state/override", json={
        "patch": {
            "turn": 6, "first": 0, "model_id": "v8_lapin_s2",
            "me": {"hp": 17, "pp": 6, "max_pp": 7, "hand": hand_cards, "emblems": [{"id": emblem_id}],
                   "cards_played_this_turn": 2, "shadows": 5, "extra_pp_available": True, "board": [
                {"card": me_cards[0], "slot": 0, "atk": 4, "hp": 5, "max_hp": 5},
                {"card": me_cards[1], "slot": 1, "atk": 3, "hp": 3, "max_hp": 3},
            ]},
            "opp": {"hp": 15, "class_id": 6, "hand_count": 5, "deck_count": 32, "board": [
                {"card": opp_cards[0], "slot": 0, "atk": 3, "hp": 4, "max_hp": 4},
                {"card": opp_cards[1], "slot": 1, "atk": 2, "hp": 2, "max_hp": 2},
                {"card": opp_cards[2], "slot": 2, "atk": 2, "hp": 3, "max_hp": 3},
            ]},
        },
        "analyze": True,
    })
    check(r.status_code == 200, "POST /api/state/override 手动修正手牌 / 场面 / 体力并重算 -> 200")
    ov = r.json()
    check(ov["state"]["me"]["hp"] == 17 and ov["state"]["me"]["hand"] == hand_cards and ov["state"]["me"]["pp"] == 6,
          "手动修正已合并到追踪器（HP=17 / PP=6 / 手牌 3 张）")
    check(ov["state"]["me"].get("cards_played_this_turn") == 2 and ov["state"]["me"].get("shadows") == 5
          and ov["state"]["me"].get("extra_pp_available") is True,
          "新增字段已暴露：本回合连击=2 / 墓地灵魂值=5 / 额外PP可用")
    check(len(ov["state"]["me"]["emblems"]) == 1 and ov["state"]["me"]["emblems"][0]["id"] == emblem_id,
          f"纹章附加效果已写入状态并传入 LiveSpec（{emblem_id}）")
    check(ov["advice"] and ov["advice"].get("ok") and len(ov["advice"]["best"]["steps"]) >= 1, "手动修正后立即返回新的中文推荐路线")
    print(f"  修正后分析：胜率 {ov['advice']['best']['win_pct']}% ｜ 路线：" + " → ".join(s["desc_zh"] for s in ov["advice"]["best"]["steps"]), flush=True)

    # 第二个模型也能正常推演
    r = client.post("/api/advice/analyze", json={"model_id": "v8_long_6h"})
    check(r.status_code == 200 and r.json().get("ok") and r.json().get("model_id") == "v8_long_6h", "切换 v8_long_6h 模型同样可推演")
    r = client.post("/api/advice/analyze", json={"model_id": "v8_lapin_s2", "depth": "deep"})
    jd = r.json()
    check(r.status_code == 200 and jd.get("ok") and jd.get("depth") == "deep", f"/api/advice/analyze 支持 depth=deep（{jd.get('depth_label')}）")
    r = client.post("/api/advice/analyze", json={"model_id": "v8_lapin_s2"})
    check(r.status_code == 200, "切回 v8_lapin_s2 正常")

    # 手动修正后：旧画面需连续两帧一致才允许覆盖，避免一次误识别冲掉修正
    r5 = post_frame(frame2, auto=False)
    j5 = r5.json()
    check(r5.status_code == 200 and j5["accepted"] is False and j5["pending_change"] is True and j5["state"]["me"]["hp"] == 17,
          "手动修正后的第 1 帧画面不覆盖修正值（仍为 HP=17，等待下一帧确认）")
    r6 = post_frame(frame2, auto=False)
    j6 = r6.json()
    check(r6.status_code == 200 and j6["accepted"] is True and j6["state"]["me"]["hp"] == 19,
          "连续第 2 帧一致后才用新画面覆盖（HP=19）")

    # 3.7b 审计缺陷回归：永久护符 countdown=None 不被写成 0；对手公开牌保留重复张数
    # 重新开一局保证对手公开牌历史为空，独立验证「同一张卡公开 2 次」
    r = client.post("/api/session/setup", json={"deck_id": rabbit["id"], "opp_class_id": 6, "first": 0, "model_id": "v8_lapin_s2"})
    check(r.status_code == 200, "重置会话用于公开牌多重集回归测试")
    perm_amulet = next(cid for cid, m in advisor.CARD_META.items()
                       if m["card_type"] == "护符" and m.get("countdown") is None and not m["is_token"])
    dup_card = uniq_followers[0]
    r = client.post("/api/state/override", json={
        "patch": {
            "me": {"board": [{"card": perm_amulet, "slot": 0, "kind": "amulet"}]},
            "opp": {"board": [{"card": dup_card, "slot": 0}, {"card": dup_card, "slot": 1}]},
        },
        "analyze": False,
    })
    jb = r.json()
    check(r.status_code == 200, "缺陷回归补丁提交成功")
    board_me = jb["state"]["me"]["board"]
    check(len(board_me) == 1 and board_me[0]["kind"] == "amulet" and board_me[0]["countdown"] is None,
          f"永久护符经 /api/state/override 后仍保持 countdown=None（{advisor.card_name(perm_amulet)}）")
    rev = jb["state"]["opp"]["revealed"]
    check(len(rev) == 2 and rev.count(dup_card) == 2,
          f"对手公开同一张卡 2 次后 revealed 长度为 2（多重集保留：{rev}）")
    pub_cards = jb["tracker"]["opp_public_cards"]
    check(len(pub_cards) == 1 and pub_cards[0]["card_id"] == dup_card and pub_cards[0]["count"] == 2,
          f"tracker_info.opp_public_cards 返回重复计数 count=2（{pub_cards[0]['name']} ×2）")
    spec_b, _ = advisor.build_live_spec(jb["state"])
    check(spec_b["opp"]["revealed"].count(dup_card) == 2, "LiveSpec 公开牌同样保留 2 张重复计数")

    # 非法修正：手牌超过 10 张 -> 400 中文
    r = client.post("/api/state/override", json={"patch": {"me": {"hand": [hand_cards[0]] * 11}}, "analyze": False})
    check(r.status_code == 400 and "10" in r.json().get("detail", ""), f"非法手牌数量返回 400：{r.json().get('detail')}")

    # 3.7c 审计 Bug 回归：先传一帧战斗图进入稳定态，紧接着传 1 帧换牌界面，不被防抖吞掉，立即返回 phase == "mulligan"
    rb_m = post_frame(frame2, auto=False)
    check(rb_m.status_code == 200 and rb_m.json()["accepted"] is True and rb_m.json()["state"]["me"]["hp"] == 19,
          "换牌回归前置：先传 1 帧战斗图进入稳定态（HP=19）")
    mull_png = os.path.join(LIVE_DIR, "samples", "换牌界面.png")
    with open(mull_png, "rb") as mf:
        rm = client.post("/api/vision/frame",
                         files={"file": ("mulligan.png", mf.read(), "image/png")},
                         data={"auto_analyze": "false", "use_ocr": "true"})
    check(rm.status_code == 200, "战斗稳定态后上传 1 帧换牌界面 -> 200")
    jm = rm.json()
    check(jm.get("phase") == "mulligan" and jm.get("accepted") is False,
          f"换牌首帧不被防抖拦截：立即返回 phase={jm.get('phase')} / accepted={jm.get('accepted')}")
    check(len((jm.get("mulligan") or {}).get("cards") or []) == 4,
          f"换牌响应完整携带 4 张起手牌（{[c['name'] for c in (jm.get('mulligan') or {}).get('cards') or []]}）")
    check(jm["state"]["me"]["hp"] == 19, "换牌首帧短路返回，未覆盖战斗追踪器盘面（HP 仍为 19）")

    # 3.8 ROI 读写与恢复
    test_cfg = json.loads(json.dumps(cfg))
    test_cfg["offsets"]["me"]["dx"] = 0.01
    r = client.post("/api/roi", json={"config": test_cfg})
    check(r.status_code == 200 and abs(r.json()["config"]["offsets"]["me"]["dx"] - 0.01) < 1e-6, "POST /api/roi 修改子区域偏移并持久化")
    r = client.post("/api/roi", json={"config": orig_roi})
    check(r.status_code == 200, "测试结束恢复原 ROI 配置")
    return adv


def test_depths():
    section("3.9 三档搜索（standard / deep / ultra）与海贼皇斩杀谜题")
    import advisor
    from tracker import LiveTracker

    state, deck = real_rabbit_midgame_state()
    tr = LiveTracker()
    tr.reset(deck["id"], opp_class_id=6, first=0, model_id="v8_lapin_s2")
    merged = tr.apply_override({
        "turn": state["turn"], "first": state["first"],
        "me": {k: state["me"][k] for k in ("hp", "pp", "max_pp", "evo", "super_evo", "hand", "board", "graveyard", "played", "deck_count")},
        "opp": {k: state["opp"][k] for k in ("class_id", "hp", "pp", "max_pp", "evo", "super_evo", "hand_count", "deck_count", "graveyard", "played", "board", "revealed")},
    })
    extra = {"draw_probs": tr.draw_probabilities(8), "opp_public": list(tr.opp_public)}
    summary = {}
    for depth in ("standard", "deep", "ultra"):
        t0 = time.perf_counter()
        res = advisor.analyze(merged["state"], "v8_lapin_s2", extra=extra, depth=depth)
        wall = (time.perf_counter() - t0) * 1000.0
        steps = res["best"]["steps"]
        cands = res["candidates"]
        print(f"[{depth}] {res['depth_label']} ｜ PIMC {res['pimc_ms']} ms ｜ 总 {res['elapsed_ms']} ms ｜ 墙钟 {wall:.0f} ms ｜ 胜率 {res['best']['win_pct']}%", flush=True)
        print(f"  主推荐：" + " → ".join(s["desc_zh"] for s in steps), flush=True)
        for c in cands[1:]:
            print(f"  候补#{c['rank']} {c['win_pct']}%：" + " → ".join(s["desc_zh"] for s in c["steps"]), flush=True)
        check(res.get("ok") is True and res.get("depth") == depth and bool(res.get("depth_label")),
              f"{depth} 档分析成功（{res.get('depth_label')}）")
        check(len(steps) >= 1 and all(has_chinese(s["desc_zh"]) for s in steps), f"{depth} 档主推荐为中文完整路线（{len(steps)} 步）")
        check(len(cands) == 3 and all(len(c["steps"]) >= 1 for c in cands[1:]),
              f"{depth} 档 Top-3 候补完整（候补步数 {[len(c['steps']) for c in cands[1:]]}）")
        summary[depth] = {
            "pimc_ms": res["pimc_ms"], "elapsed_ms": res["elapsed_ms"], "wall_ms": round(wall),
            "win_pct": res["best"]["win_pct"], "route": [s["desc_zh"] for s in steps],
            "cand_steps": [len(c["steps"]) for c in cands],
            "lethal": res["lethal"],
        }

    # 海贼皇击杀谜题：第 10 回合 10PP，对手 6 血空场 + 1 个 2/2；验证 ultra 档（50k 斩杀预算 + burst 剪枝）
    pirate = next(d for d in advisor.load_decks() if d["id"] == "community_09")
    tp = LiveTracker()
    tp.reset(pirate["id"], opp_class_id=3, first=0, model_id="v8_lapin_s2")
    snap_p = tp.apply_override({
        "turn": 10, "first": 0,
        "me": {
            "hp": 18, "max_hp": 20, "pp": 10, "max_pp": 10, "evo": 2, "super_evo": 2, "shadows": 2,
            "hand": [10924120, 10021110, 10922310, 10924120],
            "board": [
                {"card": 10021110, "slot": 0, "atk": 1, "hp": 1, "max_hp": 1, "summoned_this_turn": False, "attacked": False},
                {"card": 10824120, "slot": 1, "atk": 1, "hp": 5, "max_hp": 5, "summoned_this_turn": False, "attacked": False},
            ],
        },
        "opp": {
            "class_id": 3, "hp": 6, "max_hp": 20, "pp": 0, "max_pp": 10, "evo": 2, "super_evo": 2,
            "hand_count": 4, "deck_count": 30, "graveyard": [],
            "board": [
                {"card": 10102110, "slot": 0, "atk": 2, "hp": 2, "max_hp": 2, "summoned_this_turn": False, "attacked": False},
            ],
        },
    })
    extra_p = {"draw_probs": tp.draw_probabilities(8), "opp_public": list(tp.opp_public)}
    t0 = time.perf_counter()
    rp = advisor.analyze(snap_p["state"], "v8_lapin_s2", extra=extra_p, depth="ultra")
    wall_p = (time.perf_counter() - t0) * 1000.0
    steps_p = rp["best"]["steps"]
    print(f"[海贼皇斩杀谜题 · ultra] PIMC {rp['pimc_ms']} ms ｜ 总 {rp['elapsed_ms']} ms ｜ 墙钟 {wall_p:.0f} ms ｜ 胜率 {rp['best']['win_pct']}% ｜ 斩杀={rp['lethal']}", flush=True)
    print("  路线：" + " → ".join(s["desc_zh"] for s in steps_p), flush=True)
    check(rp.get("ok") is True and rp.get("depth") == "ultra" and len(steps_p) >= 1,
          f"ultra 档（10000 节点/50k 斩杀预算）在海贼皇斩杀谜题正常返回（{len(steps_p)} 步）")
    check(len(rp["candidates"]) >= 1 and all(has_chinese(s["desc_zh"]) for s in steps_p),
          f"海贼皇谜题返回完整中文路线（{len(rp['candidates'])} 条，无崩溃）")
    check(rp["lethal"].get("verified") is True, f"海贼皇谜题 ultra 档验证当回合必斩（{rp['lethal']}）")
    summary["pirate_ultra"] = {
        "pimc_ms": rp["pimc_ms"], "elapsed_ms": rp["elapsed_ms"], "wall_ms": round(wall_p),
        "route": [s["desc_zh"] for s in steps_p], "lethal": rp["lethal"],
    }
    return summary


def snapshot_v6():
    """记录 svwb-v6 目录全部文件（相对路径 -> [大小, mtime_ns]），用于对比自检前后的变化。"""
    v6 = os.path.join(os.path.dirname(LIVE_DIR), "svwb-v6")
    cur = {}
    for dp, dn, fn in os.walk(v6):
        dn.sort(); fn.sort()
        for f in fn:
            p = os.path.join(dp, f)
            st = os.stat(p)
            cur[os.path.relpath(p, v6).replace("\\", "/")] = [st.st_size, st.st_mtime_ns]
    return cur


def test_hand_priority_fuzzy_regression():
    section("3.12 审计 Bug 回归：手牌 OCR 主卡组先验加权 + 衍生物命中")
    import advisor
    from vision import hud_reader as hud

    wilbert_id = next(c for c, m in advisor.CARD_META.items() if m["name"] == "呜咽的圣骑士·维尔伯特")
    gil_id = next(c for c, m in advisor.CARD_META.items() if m["name"] == "涸绝的显现·吉尔内莉莎")
    coin_id = next(c for c, m in advisor.CARD_META.items() if m["name"] == "闪耀的金币")
    priority_deck = [wilbert_id, gil_id]
    tokens_all = [c for c, m in advisor.CARD_META.items() if m.get("is_token")]
    cand_pool = sorted(set(priority_deck) | set(tokens_all))

    m1 = hud.fuzzy_match_card("呜咽的圣骑", candidate_ids=cand_pool, priority_ids=priority_deck, topk=3)
    check(bool(m1) and m1[0]["card_id"] == wilbert_id,
          f"priority_ids 加权命中主卡组：「呜咽的圣骑」→ {m1[0]['name']} ({m1[0]['score']})")
    m2 = hud.fuzzy_match_card("润绝的基观", candidate_ids=cand_pool, priority_ids=priority_deck, topk=3)
    check(bool(m2) and m2[0]["card_id"] == gil_id,
          f"priority_ids 加权命中主卡组：「润绝的基观」→ {m2[0]['name']} ({m2[0]['score']})")
    m3 = hud.fuzzy_match_card("闪耀金币", candidate_ids=cand_pool, priority_ids=priority_deck, topk=3)
    check(bool(m3) and m3[0]["card_id"] == coin_id,
          f"含衍生物候选池正确命中衍生物：「闪耀金币」→ {m3[0]['name']} ({m3[0]['score']})")
    return {"wilbert": m1[0], "gilnelise": m2[0], "coin": m3[0]}


def test_v6_untouched(before: dict):
    section("4. 红线校验：自检全过程未在 svwb-v6 新建或改动任何文件")
    cur = snapshot_v6()
    new = sorted(set(cur) - set(before))
    gone = sorted(set(before) - set(cur))
    changed = sorted(k for k in set(before) & set(cur) if before[k] != cur[k])
    print(f"自检前快照 {len(before)} 个文件；自检后 {len(cur)} 个；新建 {len(new)}；删除 {len(gone)}；改动 {len(changed)}", flush=True)
    if changed:
        print("  改动文件：", changed[:10], flush=True)
    if new:
        print("  新建文件：", new[:10], flush=True)
    check(not new and not gone and not changed,
          f"svwb-v6 全部 {len(before)} 个文件大小与 mtime 在自检全过程保持完全一致（无新建/改动）")
    return {"before_count": len(before), "after_count": len(cur), "new": len(new), "changed": len(changed)}


def test_lethal_flags_regression():
    section("3.10 审计 Bug 回归：非斩杀分叉不触发 lethal.triggered")
    import advisor

    f = advisor.compute_lethal_flags(False, False, 0, True)
    check(f["triggered"] is False and f["has_lethal_signal"] is False and f["fork_lethal"] is False,
          "仅 primary_diverged 时 lethal.triggered=False / fork=False（非斩杀分叉不触发斩杀警报）")
    f2 = advisor.compute_lethal_flags(False, True, 0, False)
    check(f2["triggered"] is True and f2["fork_lethal"] is True and f2["verified"] is False,
          "存在 all_lethal（未确定性验证）时 triggered=True 且 fork=True")
    f3 = advisor.compute_lethal_flags(True, False, 0, True)
    check(f3["triggered"] is True and f3["verified"] is True,
          "确定性必斩（verified=True）时 triggered=True 且 verified=True")
    # 源码级核对：renderKPI 不再用 all_lethal/lethal_worlds/diverged 直接标红，仅依据 verified / triggered
    js = open(os.path.join(LIVE_DIR, "static", "app.js"), encoding="utf-8").read()
    check('else if (L.all_lethal || L.triggered || num(L.lethal_worlds) > 0)' not in js
          and 'else if (L.triggered) {' in js,
          "static/app.js renderKPI 仅依据 L.verified / L.triggered 标红斩杀卡")
    return {"diverged_only": f, "all_lethal": f2, "verified": f3}


def test_board_editor_no_crosstalk():
    section("3.11 审计 Bug 回归：场面编辑护符/随从不串台（Node 行为测试）")
    import subprocess
    import tempfile

    app_js = os.path.join(LIVE_DIR, "static", "app.js")
    js = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const si = src.indexOf('async function saveBoardEditor');
if (si < 0) { console.error('saveBoardEditor not found'); process.exit(2); }
let i = src.indexOf('{', si), depth = 1, j = i + 1;
while (depth > 0 && j < src.length) {
  if (src[j] === '{') depth++;
  else if (src[j] === '}') depth--;
  j++;
}
const fnSrc = src.slice(si, j);
let APP, captured, vals;
function $(id) {
  return {
    get value() { return vals[id] !== undefined ? String(vals[id]) : ''; },
    get checked() { return !!vals[id]; },
    set innerHTML(v) {},
    classList: { add() {}, remove() {} },
    setAttribute() {},
  };
}
function num(v, d) { const n = Number(v); return isFinite(n) ? n : (d || 0); }
function esc(v) { return String(v); }
function cardOf() { return {}; }
function closeBoardEditor() {}
async function applyPatch(p) { captured = p; }
eval(fnSrc);
async function run(editor, inputs) {
  APP = { boardEditor: editor, state: { me: { board: [
    { card: 10131130, slot: 0, kind: 'unit', atk: 3, hp: 3, max_hp: 3, evolved: true, super_evolved: false, summoned_this_turn: true, attacked: false, kw: ['守护'], confidence: 0.8, score: 0.5 },
    { card: 90001210, slot: 1, kind: 'amulet', countdown: 2, activated: false, confidence: 0.9, score: 0.6 },
  ] }, opp: { board: [] } } };
  captured = null;
  vals = inputs;
  await saveBoardEditor();
  return captured.me.board;
}
(async () => {
  const out = [];
  out.push(await run({ side: 'me', index: 1, isAmulet: true },
    { 'be-countdown': '', 'be-activated': true, 'be-atk': '9', 'be-hp': '9', 'be-maxhp': '9' }));
  out.push(await run({ side: 'me', index: 0, isAmulet: false },
    { 'be-atk': '5', 'be-hp': '4', 'be-maxhp': '6', 'be-evolved': false, 'be-super': true, 'be-summoned': false, 'be-attacked': true, 'be-countdown': '77' }));
  console.log(JSON.stringify(out));
})();
"""
    fd, path = tempfile.mkstemp(suffix="_editor_test.js", dir=os.path.join(LIVE_DIR, "tests"))
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(js)
        p = subprocess.run(["node", path, app_js], capture_output=True, text=True, timeout=30)
        check(p.returncode == 0, f"Node 执行 saveBoardEditor 行为测试成功（exit={p.returncode}）")
        payload = json.loads(p.stdout.strip().splitlines()[-1])
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    edit_amulet, edit_unit = payload[0], payload[1]
    # 场景 1：编辑护符（index=1）时，同排随从必须保持随从字段不变
    u, am = edit_amulet[0], edit_amulet[1]
    check(u["kind"] == "unit" and u["atk"] == 3 and u["hp"] == 3 and u["max_hp"] == 3
          and u.get("evolved") is True and u.get("kw") == ["守护"] and "countdown" not in u,
          "编辑护符时同排随从保持随从字段（atk/hp/evolved/kw 未被清空或改成护符）")
    check(am["kind"] == "amulet" and am["countdown"] is None and am["activated"] is True and "atk" not in am,
          "被编辑护符：倒数留空=永久护符(None)、activated=True、未写入 atk/hp")
    # 场景 2：编辑随从（index=0）时，同排护符必须保持 countdown=2/activated=False
    u2, am2 = edit_unit[0], edit_unit[1]
    check(u2["kind"] == "unit" and u2["atk"] == 5 and u2["hp"] == 4 and u2["max_hp"] == 6
          and u2.get("super_evolved") is True and u2.get("attacked") is True,
          "编辑随从：atk/hp/max_hp/超进化/已攻击字段写入正确")
    check(am2["kind"] == "amulet" and am2["countdown"] == 2 and am2["activated"] is False and "atk" not in am2,
          "编辑随从时同排护符保持 countdown=2 / activated=False（未被串台覆写）")
    return {"edit_amulet": edit_amulet, "edit_unit": edit_unit}


def test_arbitrary_aspect_ratios():
    section("3.12 任意比例窗口自适应（16:9 / 21:9 贴边与黑边 / 4:3 / 1500x900）与原样本回归")
    import advisor
    from vision import roi_config as roi
    from vision.pipeline import VisionPipeline

    vp = VisionPipeline()
    cfg = roi.default_roi()
    cids = sorted(cid for cid, m in advisor.CARD_META.items()
                  if (not m["is_token"]) and m["class_id"] in (0, 6))
    me_cards = cids[:2]
    opp_cards = cids[2:4]

    def build_aspect_frame(aspect_name: str, raw_w: int, raw_h: int, black_bar_16x9: bool = False):
        if black_bar_16x9:
            canvas_16x9 = make_synthetic_frame(cfg, me_cards, opp_cards, {
                "me_hp": 18, "opp_hp": 16, "me_pp": "6/7", "opp_pp": "0/6",
                "me_hand_count": 5, "me_deck_count": 29, "me_graveyard_count": 4,
                "opp_hand_count": 4, "opp_deck_count": 28, "opp_graveyard_count": 6,
            })
            inner_h = raw_h
            inner_w = round(inner_h * 16.0 / 9.0)
            resized = cv2.resize(canvas_16x9, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
            out = np.zeros((raw_h, raw_w, 3), dtype=np.uint8)
            x0 = (raw_w - inner_w) // 2
            out[:, x0:x0 + inner_w] = resized
            return out

        dummy = np.zeros((raw_h, raw_w, 3), dtype=np.uint8)
        dummy[:, :, 0] = 35
        _, ctx = roi.prepare_canvas(dummy, cfg)
        W, H = ctx.W, ctx.H
        yy, xx = np.mgrid[0:H, 0:W]
        img = np.zeros((H, W, 3), np.float32)
        img[:, :, 0] = 20 + xx / W * 22
        img[:, :, 1] = 35 + yy / H * 30
        img[:, :, 2] = 55 + yy / H * 45
        img = img.astype(np.uint8).copy()

        dock = "edge"
        def proj(key):
            return roi.project_rect(cfg["regions"][key], roi.REGION_ANCHORS.get(key, "center"), ctx, dock_mode=dock)

        def put(text, rect, scale=0.85, color=(245, 248, 255), thick=2):
            x, y, w, h = _px(rect, W, H)
            cv2.putText(img, str(text), (x + 4, y + int(h * 0.78)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

        def paste(cid, rect, fit=0.98):
            x, y, w, h = _px(rect, W, H)
            im = Image.open(advisor.IMAGE_INDEX[int(cid)]).convert("RGB")
            sc = min(w * fit / im.width, h * fit / im.height)
            nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
            arr = np.asarray(im.resize((nw, nh), Image.LANCZOS))
            px0, py0 = x + (w - nw) // 2, y + (h - nh) // 2
            px0 = max(0, min(W - nw, px0)); py0 = max(0, min(H - nh, py0))
            img[py0:py0 + nh, px0:px0 + nw] = arr

        tw_norm = 0.100 * ctx.sw / ctx.W
        th_norm = 0.224 * ctx.sh / ctx.H
        for side, cards in (("me", me_cards), ("opp", opp_cards)):
            centers = roi.board_layout_centers(cfg, side, len(cards), ctx=ctx)
            for cid, s in zip(cards, centers):
                paste(cid, [s[0] - tw_norm * 0.5, s[1] - th_norm * 0.5, tw_norm, th_norm])

        for key, val in (("me_pp", "6/7"), ("opp_pp", "0/6")):
            cur, mx = val.split("/", 1)
            x, y, w, h = proj(key)
            put(cur, [x + 0.29 * w, y + 0.05 * h, 0.22 * w, 0.62 * h], scale=0.62)
            put("/" + mx, [x + 0.55 * w, y + 0.05 * h, 0.40 * w, 0.62 * h], scale=0.62)

        for key, val in (("me_hand_count", 5), ("me_deck_count", 29), ("me_graveyard_count", 4),
                         ("opp_hand_count", 4), ("opp_deck_count", 28), ("opp_graveyard_count", 6)):
            put(val, proj(key), scale=0.55)

        for key, val in (("me_hp", 18), ("opp_hp", 16)):
            r = proj(key)
            x, y, w, h = r
            cv2.rectangle(img, (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H)), (120, 30, 30), -1)
            put(val, r, scale=0.75, color=(255, 240, 180))

        put("结束回合", proj("end_turn"), scale=0.55)
        put("能量点+1", proj("me_extra_pp"), scale=0.45, color=(40, 40, 40), thick=1)
        return cv2.resize(img, (raw_w, raw_h), interpolation=cv2.INTER_AREA)

    cases = [
        ("16:9 (1280x720)", 1280, 720, False),
        ("21:9 贴边 (2560x1080)", 2560, 1080, False),
        ("21:9 黑边 (2560x1080)", 2560, 1080, True),
        ("4:3 (1440x1080)", 1440, 1080, False),
        ("自定义 5:3 (1500x900)", 1500, 900, False),
    ]
    for label, rw, rh, bar in cases:
        vp._dock_cache.clear()
        frame = build_aspect_frame(label, rw, rh, black_bar_16x9=bar)
        st, _, meta = vp.parse_frame(frame, deck_ids=cids[:40], opp_class_id=6, use_ocr=True)
        me_got = [b["card"] for b in st["me"]["board"]]
        opp_got = [b["card"] for b in st["opp"]["board"]]
        hud_ok = (
            st["me"]["hp"] == 18 and st["opp"]["hp"] == 16
            and st["me"]["pp"] == 6 and st["me"]["max_pp"] == 7
            and st["opp"]["pp"] == 0 and st["opp"]["max_pp"] == 6
            and st["me"]["hand_count"] == 5 and st["me"]["deck_count"] == 29
            and st["opp"]["hand_count"] == 4 and st["opp"]["deck_count"] == 28
        )
        check(hud_ok, f"{label} HUD 数值 100% 命中（layout={meta.get('layout')}）")
        check(me_got == me_cards and opp_got == opp_cards,
              f"{label} 双方场面卡面 100% 命中（me={me_got}, opp={opp_got}）")

    # 回归原有 4 张 16:9 实机样本
    expected_16x9 = {
        "初期回合.png": ((18, 3, 3, 6, 33, 0, 0, 0), (20, 0, 3, 4, 33, 1, 0, 0)),
        "超进化回合.png": ((9, 0, 7, 6, 25, 7, 0, 1), (20, 0, 7, 6, 24, 9, 1, 1)),
        "终盘.png": ((19, 10, 10, 8, 21, 12, 0, 0), (9, 0, 10, 3, 19, 20, 1, 0)),
    }
    def _rgb(fn):
        arr = np.fromfile(os.path.join(LIVE_DIR, "samples", fn), dtype=np.uint8)
        return cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    for fn, (me_exp, opp_exp) in expected_16x9.items():
        st, _, _ = vp.parse_frame(_rgb(fn), opp_class_id=4, use_ocr=True)
        me_act = tuple(st["me"][k] for k in ("hp", "pp", "max_pp", "hand_count", "deck_count", "graveyard_count", "evo", "super_evo"))
        opp_act = tuple(st["opp"][k] for k in ("hp", "pp", "max_pp", "hand_count", "deck_count", "graveyard_count", "evo", "super_evo"))
        check(me_act == me_exp and opp_act == opp_exp,
              f"16:9 原样本 {fn} 双方 16 项 HUD 100% 回归通过")
    stm, _, _ = vp.parse_frame(_rgb("换牌界面.png"), use_ocr=True)
    check(stm.get("phase") == "mulligan" and len((stm.get("mulligan") or {}).get("cards") or []) == 4,
          "16:9 原样本 换牌界面.png 4 张起手牌回归通过")

    # 回归新增 3 张非 16:9 实机截图（MuMu 31px 标题栏自动裁边 + 比例自适应）
    real_non_16x9 = []
    for fn in ("宽屏对战界面.png", "宽屏换牌.png", "窄屏界面.png"):
        vp._dock_cache.clear()
        t_r = time.perf_counter()
        rst, _, rmeta = vp.parse_frame(_rgb(fn), use_ocr=True)
        dt_r = round((time.perf_counter() - t_r) * 1000.0, 1)
        cn = rmeta.get("crop_norm") or []
        cb = rmeta.get("crop_box_px") or []
        dm = (rmeta.get("layout") or {}).get("dock_mode")
        check(len(cn) == 4 and len(cb) == 4 and cb[1] == 31 and 0.0 < cn[1] < 0.05 and cn[3] < 0.98,
              f"{fn} 自动剥离标题栏：{cb}，crop_norm={cn}")
        if fn == "宽屏换牌.png":
            mc = [c["name"] for c in (rst.get("mulligan") or {}).get("cards") or []]
            check(rst.get("phase") == "mulligan" and rst.get("first") == 1
                  and mc == ["天之守护神·埃忒耳", "天司长的继承者·圣德芬", "思念的《力量》·索菲娜", "飓风天业·格里姆尼尔"],
                  f"{fn} 换牌识别 4/4 通过（first=1, cards={mc}）")
            real_non_16x9.append({"file": fn, "crop_box_px": cb, "crop_norm": cn, "dock_mode": dm, "phase": rst["phase"], "first": rst.get("first"), "cards": mc, "elapsed_ms": dt_r})
        else:
            me_exp = (20, 1, 1, 5, 35, 0, 0, 0)
            opp_exp = (20, 1, 1, 5, 35, 0, 0, 0)
            me_act = tuple(rst["me"][k] for k in ("hp", "pp", "max_pp", "hand_count", "deck_count", "graveyard_count", "evo", "super_evo"))
            opp_act = tuple(rst["opp"][k] for k in ("hp", "pp", "max_pp", "hand_count", "deck_count", "graveyard_count", "evo", "super_evo"))
            hand_names = [h.get("name") for h in (rst["me"].get("hand_ocr") or [])]
            check(dm == "edge" and me_act == me_exp and opp_act == opp_exp and rst["me"].get("extra_pp_available") is False,
                  f"{fn} 双方 16 项 HUD + 额外PP 100% 命中（dock={dm}, me={me_act}, opp={opp_act}）")
            if fn == "宽屏对战界面.png":
                check(hand_names == ["绝望的显现·玛温", "水之守护神·萨蕾法", "思念的《力量》·索菲娜", "飓风天业·格里姆尼尔", "祥和的教会"],
                      f"{fn} 手牌 5/5 全部命中：{hand_names}")
            else:
                check(all(n in hand_names for n in ("水之守护神·萨蕾法", "飓风天业·格里姆尼尔", "祥和的教会")),
                      f"{fn} 未遮挡手牌 3 张均准确命中：{hand_names}")
            real_non_16x9.append({
                "file": fn, "crop_box_px": cb, "crop_norm": cn, "dock_mode": dm, "phase": rst["phase"],
                "me": me_act, "opp": opp_act, "extra_pp": rst["me"].get("extra_pp_available"),
                "hand": hand_names, "elapsed_ms": dt_r,
            })
        print(f"  [实测] {real_non_16x9[-1]}", flush=True)

    # Bug 2 前端源码核对：drawPreview 使用 frameMeta.crop_norm 裁边对齐叠加框
    app_js_src = open(os.path.join(LIVE_DIR, "static", "app.js"), encoding="utf-8").read()
    check("frameMeta.crop_norm" in app_js_src and "isDefaultGa" in app_js_src,
          "Bug2 回归：static/app.js drawPreview 已接入 frameMeta.crop_norm 对齐自动裁边画面")
    return {"tested_aspects": len(cases), "samples_16x9": 4, "real_non_16x9": real_non_16x9}


def test_deck_scan_and_apply_api():
    section("3.13 牌组预览采集 + 同名合并 + 应用/持久化/删除全链路")
    import advisor
    from fastapi.testclient import TestClient
    import server

    client = TestClient(server.app)
    deck_sample = os.path.join(LIVE_DIR, "samples", "宽屏卡组.png")
    arr = np.fromfile(deck_sample, dtype=np.uint8)
    rgb_raw = cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def post_scan(img_rgb, name="scan.png"):
        ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        assert ok
        r = client.post("/api/deck/scan", files={"file": (name, buf.tobytes(), "image/png")})
        assert r.status_code == 200
        return r.json()

    r_wide = post_scan(rgb_raw, "宽屏卡组.png")
    by_name = {c["name"]: c["count"] for c in r_wide.get("cards", [])}
    check(r_wide.get("ok") is True and r_wide.get("class_id") == 6 and r_wide.get("total_count") == 40
          and r_wide.get("validation", {}).get("valid") is True,
          f"宽屏卡组.png 采集成功：职业={r_wide.get('class_name')}，总张数={r_wide.get('total_count')}/40，校验={r_wide.get('validation', {}).get('summary')}")
    check(by_name.get("圣洁驱魔人·珂蕾特") == 3 and by_name.get("地害驯兽师") == 2,
          f"未合并同名/闪卡自动累加正确（圣洁驱魔人·珂蕾特={by_name.get('圣洁驱魔人·珂蕾特')}，地害驯兽师={by_name.get('地害驯兽师')}）")

    # 16:9 & 4:3 黑边补齐变体同样通过
    h0, w0 = rgb_raw.shape[:2]
    for label, target_ratio in (("16:9", 16.0 / 9.0), ("4:3", 4.0 / 3.0)):
        th = round(w0 / target_ratio)
        canvas = np.zeros((th, w0, 3), dtype=np.uint8)
        y0 = (th - h0) // 2
        canvas[y0:y0 + h0, :w0] = rgb_raw
        rj = post_scan(canvas, f"deck_{label}.png")
        check(rj.get("ok") is True and rj.get("class_id") == 6 and rj.get("total_count") == 40
              and rj.get("validation", {}).get("valid") is True,
              f"卡组图 {label} 补边自适应采集 40/40 通过（耗时 {rj.get('elapsed_ms')} ms）")

    # POST /api/deck/apply -> /api/bootstrap -> DELETE /api/deck/captured/{id}
    flat_ids = []
    for c in r_wide["cards"]:
        flat_ids.extend([int(c["card_id"])] * int(c["count"]))

    # Bug 1 回归：#picker-modal 位于 #deck-modal 之后且 z-index 更高，不被采集弹窗遮挡
    idx_html = open(os.path.join(LIVE_DIR, "static", "index.html"), encoding="utf-8").read()
    style_css = open(os.path.join(LIVE_DIR, "static", "style.css"), encoding="utf-8").read()
    check(idx_html.index('id="deck-modal"') < idx_html.index('id="picker-modal"')
          and "#picker-modal { z-index: 95; }" in style_css,
          "Bug1 回归：#picker-modal 位于 #deck-modal 之后且 z-index=95 > 80")

    # Bug 3 回归：save=False, apply_now=True 仅应用到当前内存追踪器且不写盘
    r_temp = client.post("/api/deck/apply", json={
        "name": "仅应用不保存临时卡组",
        "class_id": 6,
        "card_ids": flat_ids,
        "save": False,
        "apply_now": True,
    })
    check(r_temp.status_code == 200 and r_temp.json().get("ok") is True
          and r_temp.json()["state"]["me"]["deck_count"] == 40
          and str(r_temp.json()["deck"]["id"]).startswith("temp_"),
          f"Bug3 回归：save=False, apply_now=True 返回 200 且牌库切换生效（id={r_temp.json().get('deck', {}).get('id')}）")
    boot_temp = client.get("/api/bootstrap").json()
    check(all(d["id"] != r_temp.json()["deck"]["id"] for d in boot_temp["decks"]),
          "save=False 时未写入 captured_decks.json 或卡组列表")
    r_new_temp = client.post("/api/session/new")
    check(r_new_temp.status_code == 200 and r_new_temp.json().get("ok") is True
          and r_new_temp.json()["state"]["me"]["deck_count"] == 40
          and r_new_temp.json()["state"]["deck_id"] == r_temp.json()["deck"]["id"],
          "save=False 临时卡组下紧接着调用 POST /api/session/new 返回 200 且沿用 40 张临时卡组")

    app_js_final = open(os.path.join(LIVE_DIR, "static", "app.js"), encoding="utf-8").read()
    check("deckModalOpen" in app_js_final and 'res.phase === "mulligan"' in app_js_final
          and "APP.deckScan.validation = null;" in app_js_final,
          "前端边界收口：采集弹窗暂停轮询 / 换牌提示展示 / 改牌清空旧校验文案")

    r_apply = client.post("/api/deck/apply", json={
        "name": "冒烟采集测试卡组",
        "class_id": 6,
        "card_ids": flat_ids,
        "save": True,
        "apply_now": True,
    })
    check(r_apply.status_code == 200 and r_apply.json().get("ok") is True,
          f"POST /api/deck/apply 保存并应用采集卡组成功（id={r_apply.json().get('deck', {}).get('id')}）")
    created_id = r_apply.json()["deck"]["id"]
    try:
        boot = client.get("/api/bootstrap").json()
        top_deck = boot["decks"][0]
        check(top_deck["id"] == created_id and top_deck.get("source") == "captured",
              f"/api/bootstrap 置顶返回采集卡组（source={top_deck.get('source')}，name={top_deck.get('name')}）")
        tr_info = r_apply.json().get("tracker", {})
        check(len(tr_info.get("draw_probs", [])) >= 1 and r_apply.json()["state"]["me"]["deck_count"] == 40,
              "应用后 _TRACKER 牌库已切换为 40 张新卡组并计算 draw_probs")
    finally:
        r_del = client.delete(f"/api/deck/captured/{created_id}")
        check(r_del.status_code == 200 and r_del.json().get("ok") is True,
              f"DELETE /api/deck/captured/{created_id} 清理测试卡组成功")
        boot_after = client.get("/api/bootstrap").json()
        check(all(d["id"] != created_id for d in boot_after["decks"]),
              "删除后 /api/bootstrap 已不再包含测试采集卡组")
        client.post("/api/session/setup", json={"deck_id": "arena_bishop_13", "opp_class_id": 6, "first": 0, "model_id": "v8_lapin_s2"})
    return {"class": r_wide["class_name"], "total": r_wide["total_count"], "unique_cards": len(r_wide["cards"])}


def test_mulligan_and_domain_debounce():
    section("3.14 换牌 AI 建议 + obs_v3 字节校验 + 分域防抖 + 牌库骤降噪点拦截")
    import advisor
    from fastapi.testclient import TestClient
    import server
    from tracker import LiveTracker
    from vision.pipeline import FrameDebouncer

    client = TestClient(server.app)
    r_setup = client.post("/api/session/setup", json={
        "deck_id": "arena_bishop_13", "opp_class_id": 3, "first": 0, "model_id": "v8_lapin_s2",
    })
    check(r_setup.status_code == 200 and r_setup.json()["state"]["first"] == 0,
          "换牌测试前置：初始化 arena_bishop_13 对阵巫师（初始先手 first=0）")

    # 1) obs_v3 字节级核验：phase(obs[1]==0), my_cls(obs[816]), opp_cls(obs[817])
    deck_bishop = advisor.get_deck_by_id("arena_bishop_13")
    sample_hand = deck_bishop["card_ids"][:4]
    obs_b3, _, _ = advisor.build_mulligan_obs(sample_hand, deck_bishop["card_ids"], 6, 3, first=1)
    check(int(obs_b3[1]) == 0 and int(obs_b3[816]) == 6 and int(obs_b3[817]) == 3,
          f"obs_v3 字节校验（教 vs 法）：obs[1]={obs_b3[1]}, obs[816]={obs_b3[816]}, obs[817]={obs_b3[817]}")
    c_roy = next(cid for cid, m in advisor.CARD_META.items() if m["class_id"] == 2 and not m["is_token"])
    c_night = next(cid for cid, m in advisor.CARD_META.items() if m["class_id"] == 5 and not m["is_token"])
    obs_rn, _, _ = advisor.build_mulligan_obs([c_roy] * 4, [c_roy] * 40, 2, 5, first=0)
    check(int(obs_rn[1]) == 0 and int(obs_rn[816]) == 2 and int(obs_rn[817]) == 5,
          f"obs_v3 字节校验（皇 vs 梦）：obs[1]={obs_rn[1]}, obs[816]={obs_rn[816]}, obs[817]={obs_rn[817]}")

    # 2) 两张实机换牌截图 POST /api/vision/frame 实测
    mull_reports = {}
    for fname in ("换牌界面.png", "宽屏换牌.png"):
        # 每次重置成 first=0 确认后手同步生效
        client.post("/api/session/setup", json={
            "deck_id": "arena_bishop_13", "opp_class_id": 3, "first": 0, "model_id": "v8_lapin_s2",
        })
        p = os.path.join(LIVE_DIR, "samples", fname)
        with open(p, "rb") as f:
            resp = client.post("/api/vision/frame",
                               files={"file": (fname, f.read(), "image/png")},
                               data={"auto_analyze": "true", "use_ocr": "true"})
        check(resp.status_code == 200, f"{fname} 上传 /api/vision/frame -> 200")
        j = resp.json()
        adv = j.get("advice") or {}
        best = adv.get("best") or {}
        steps = best.get("steps") or []
        check(j.get("phase") == "mulligan" and j["state"]["first"] == 1
              and j["state"]["me"]["extra_pp_available"] is True,
              f"{fname} 同步后手成功：first={j['state']['first']}，extra_pp_available={j['state']['me']['extra_pp_available']}")
        check(adv.get("ok") is True and adv.get("phase") == "mulligan"
              and len(adv.get("candidates") or []) == 3
              and len(steps) == 4
              and all(("保留" in s["desc_zh"] or "换掉" in s["desc_zh"]) for s in steps),
              f"{fname} 返回神经换牌主推荐 + Top-3 方案（耗时 {adv.get('elapsed_ms')} ms，神经前向 {adv.get('pimc_ms')} ms）")
        r_manual = client.post("/api/advice/analyze", json={"model_id": "v8_lapin_s2"})
        check(r_manual.status_code == 200 and r_manual.json().get("phase") == "mulligan",
              f"{fname} 换牌阶段手动点击「立即分析」返回 200（不再报 400）")
        mull_reports[fname] = {
            "summary": best.get("summary_zh"),
            "win_pct": best.get("win_pct"),
            "prob_pct": best.get("prob_pct"),
            "pimc_ms": adv.get("pimc_ms"),
            "elapsed_ms": adv.get("elapsed_ms"),
            "steps": [s["desc_zh"] for s in steps],
        }
        print(f"  [换牌建议] {fname} -> {best.get('summary_zh')} | 胜率 {best.get('win_pct')}% | 耗时 {adv.get('elapsed_ms')}ms (NN {adv.get('pimc_ms')}ms)", flush=True)
        for s in steps:
            print(f"    - {s['desc_zh']}", flush=True)

    # 3) 分域独立防抖测试：手牌和对手牌库剧烈抖动时，我方空场连续 2 帧立刻清空，绝不残留
    db = FrameDebouncer()
    tr = LiveTracker()
    tr.reset("arena_bishop_13", opp_class_id=3, first=1, model_id="v8_lapin_s2")
    cards = sorted(cid for cid, m in advisor.CARD_META.items() if m["class_id"] in (0, 6) and not m["is_token"])
    c0, c1, c2, c3 = cards[0], cards[1], cards[2], cards[3]

    raw1 = {
        "phase": "battle", "turn": 4, "my_turn": True, "first": 1,
        "me": {
            "hp": 20, "pp": 2, "max_pp": 2, "evo": 0, "super_evo": 0,
            "hand_count": 5, "deck_count": 35, "graveyard_count": 1, "extra_pp_available": True,
            "hand": [c0, c1], "board": [{"card": c0, "slot": 0}, {"card": c1, "slot": 1}],
        },
        "opp": {
            "hp": 20, "pp": 0, "max_pp": 2, "evo": 0, "super_evo": 0,
            "hand_count": 4, "deck_count": 35, "graveyard_count": 0, "board": [],
        },
    }
    st1, ok1, pend1 = db.update(raw1)
    check(ok1 is True and pend1 is False, "分域防抖首帧直接提交所有域")
    tr.apply_parsed(st1, source="画面识别")
    check(len(tr.state["me"]["board"]) == 2 and tr.state["opp"]["deck_count"] == 35,
          "首帧写入我方 2 随从场面 & 对手牌库 35")

    # 接下来 2 帧：me.board 变为 []，同时 me.hand 和 opp.deck_count 每帧剧烈抖动（绝不同步）
    f_empty_1 = {
        "phase": "battle", "turn": 4, "my_turn": True, "first": 1,
        "me": {
            "hp": 20, "pp": 2, "max_pp": 2, "evo": 0, "super_evo": 0,
            "hand_count": 5, "deck_count": 35, "graveyard_count": 1, "extra_pp_available": True,
            "hand": [c0, c2], "board": [],
        },
        "opp": {
            "hp": 20, "pp": 0, "max_pp": 2, "evo": 0, "super_evo": 0,
            "hand_count": 4, "deck_count": 34, "graveyard_count": 0, "board": [],
        },
    }
    f_empty_2 = {
        "phase": "battle", "turn": 4, "my_turn": True, "first": 1,
        "me": {
            "hp": 20, "pp": 2, "max_pp": 2, "evo": 0, "super_evo": 0,
            "hand_count": 5, "deck_count": 35, "graveyard_count": 1, "extra_pp_available": True,
            "hand": [c0, c3], "board": [],
        },
        "opp": {
            "hp": 20, "pp": 0, "max_pp": 2, "evo": 0, "super_evo": 0,
            "hand_count": 4, "deck_count": 33, "graveyard_count": 0, "board": [],
        },
    }
    _, ok_e1, pend_e1 = db.update(f_empty_1)
    check(ok_e1 is False and pend_e1 is True, "空场第 1 帧进入挂起")
    st_e2, ok_e2, pend_e2 = db.update(f_empty_2)
    check(ok_e2 is True and st_e2.get("me", {}).get("board") == [],
          f"即使 me.hand 与 opp.deck_count 每帧剧烈抖动，me.board 第 2 帧仍独立提交为空（pending={pend_e2}）")
    tr.apply_parsed(st_e2, source="画面识别")
    check(tr.state["me"]["board"] == [] and tr.state["me"]["hand"] == [c0, c1] and tr.state["opp"]["deck_count"] == 35,
          "写入追踪器后 me.board 立刻清空为 []，且未提交的抖动手牌/牌库保持原值不被污染")

    # 4) 牌库骤降 OCR 噪点保护测试（35 -> 5 连续两帧提交后，tracker 仍拦截保留 35）
    f_drop = json.loads(json.dumps(f_empty_2))
    f_drop["me"]["hand"] = [c0, c1]
    f_drop["opp"]["deck_count"] = 5
    db.update(f_drop)
    st_d2, ok_d2, _ = db.update(f_drop)
    check(ok_d2 is True, "防抖提交异常 opp.deck_count=5 切片用于测试 tracker 拦截")
    tr.apply_parsed(st_d2, source="画面识别")
    check(tr.state["opp"]["deck_count"] == 35,
          f"牌库骤降噪点保护生效：opp.deck_count 从 35 骤降到 5 被拦截保留 {tr.state['opp']['deck_count']}")
    tr.apply_override({"opp": {"deck_count": 5}})
    check(tr.state["opp"]["deck_count"] == 5, "手动 apply_override 仍允许修改 opp.deck_count 不受此限制")

    client.post("/api/session/setup", json={"deck_id": "arena_bishop_13", "opp_class_id": 6, "first": 0, "model_id": "v8_lapin_s2"})
    return mull_reports


def test_speed_and_overlapping_hand():
    section("3.15 视觉流水线提速对比（冷帧/静止帧）+ 重叠手牌 4 招升级回归")
    import advisor
    from tracker import LiveTracker
    from vision import hud_reader as hud
    from vision.pipeline import VisionPipeline

    vp = VisionPipeline()

    def _load(fn):
        arr = np.fromfile(os.path.join(LIVE_DIR, "samples", fn), dtype=np.uint8)
        return cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    # 预热 RapidOCR 与 SIFT
    _ = vp.parse_frame(_load("初期回合.png"), opp_class_id=4, use_cache=False)

    # 1) 4 张实机图冷帧 vs 静止复用帧耗时 + 手牌高精度回归
    bench_rows = []
    # 主教真实卡组（含初期/超进化/终盘实机截图所用全部主卡）用于测试手牌先验精度
    bishop_prior = [
        10464120, 10264120, 10564110, 10364120, 10164130, 10464110, 10404110, 10304120, 10264110,
        10204120, 10161210, 10161120, 10062210, 10863110, 10962120,
    ]
    for fn, opp_c in (("初期回合.png", 4), ("超进化回合.png", 4), ("终盘.png", 4), ("宽屏对战界面.png", 6)):
        rgb = _load(fn)
        vp.clear_cache()
        if fn == "宽屏对战界面.png":
            # 先确保该分辨率已走过 1 次 dock 探测，模拟常规战斗连续采集；同时前面 3.12 已验证冷分辨率首次探测
            _ = vp._dock_cache.setdefault((1675, 720), "edge")
        t0 = time.perf_counter()
        st1, _, m1 = vp.parse_frame(rgb, opp_class_id=opp_c, deck_ids=bishop_prior, use_cache=True)
        cold_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        t1 = time.perf_counter()
        st2, _, m2 = vp.parse_frame(rgb, opp_class_id=opp_c, deck_ids=bishop_prior, use_cache=True)
        static_ms = round((time.perf_counter() - t1) * 1000.0, 1)

        hand_names = [h.get("name") for h in (st1["me"].get("hand_ocr") or [])]
        row = {
            "file": fn,
            "cold_ms": cold_ms,
            "ocr_ms": m1.get("ocr_ms"),
            "match_ms": m1.get("match_ms"),
            "static_ms": static_ms,
            "cache_hit": m2.get("cache_hit"),
            "hand": hand_names,
        }
        bench_rows.append(row)
        print(f"  [速度/手牌] {fn:10s}: cold={cold_ms}ms (ocr={m1.get('ocr_ms')}, sift={m1.get('match_ms')}) | static={static_ms}ms ({m2.get('cache_hit')}) | hand({len(hand_names)})={hand_names}", flush=True)
        check(m2.get("cache_hit") == "full" and static_ms < 40.0,
              f"{fn} 静止帧命中脏区全复用：{static_ms} ms < 40 ms（hit={m2.get('cache_hit')}）")
        check(cold_ms < 1450.0, f"{fn} 冷帧总耗时显着提速：{cold_ms} ms < 1450 ms")

    avg_cold = sum(r["cold_ms"] for r in bench_rows) / len(bench_rows)
    check(avg_cold < 1250.0, f"4 张实机图平均冷帧耗时 {avg_cold:.1f} ms < 1250 ms（较此前 2000–3200 ms 提速 >2x）")
    check(len(bench_rows[0]["hand"]) == 6 and len(bench_rows[1]["hand"]) == 6 and len(bench_rows[2]["hand"]) == 8,
          f"重叠手牌张数完全命中：初期={len(bench_rows[0]['hand'])}/6，超进化={len(bench_rows[1]['hand'])}/6，终盘={len(bench_rows[2]['hand'])}/8")
    check(bench_rows[3]["hand"] == ["绝望的显现·玛温", "水之守护神·萨蕾法", "思念的《力量》·索菲娜", "飓风天业·格里姆尼尔", "祥和的教会"],
          f"宽屏对战界面手牌 5/5 精准无重复：{bench_rows[3]['hand']}")
    check("天司长的继承者·圣德芬" in bench_rows[2]["hand"] and "水之守护神·萨蕾法" in bench_rows[2]["hand"]
          and "土之法则·伽莱翁" in bench_rows[2]["hand"] and "涸绝的显现·吉尔内莉莎" in bench_rows[2]["hand"]
          and "呜咽的圣骑士·维尔伯特" in bench_rows[2]["hand"],
          f"终盘 8 张重叠手牌核心牌高精度命中：{bench_rows[2]['hand']}")

    # 2) fuzzy_match_card 截断前缀（3-4 字）在同费缩池下 100% 命中
    salefa_id = next(cid for cid, m in advisor.CARD_META.items() if m["name"] == "水之守护神·萨蕾法")
    sandalphon_id = next(cid for cid, m in advisor.CARD_META.items() if m["name"] == "天司长的继承者·圣德芬")
    gilnelise_id = next(cid for cid, m in advisor.CARD_META.items() if m["name"] == "涸绝的显现·吉尔内莉莎")
    cost5_pool = [cid for cid in bishop_prior if advisor.CARD_META[cid]["cost"] == 5]
    cost6_pool = [cid for cid in bishop_prior if advisor.CARD_META[cid]["cost"] == 6]
    cost3_pool = [cid for cid in bishop_prior if advisor.CARD_META[cid]["cost"] == 3]
    p1 = hud.fuzzy_match_card("水之守", candidate_ids=cost5_pool, priority_ids=bishop_prior)
    p2 = hud.fuzzy_match_card("天司长", candidate_ids=cost6_pool, priority_ids=bishop_prior)
    p3 = hud.fuzzy_match_card("涸绝的", candidate_ids=cost3_pool, priority_ids=bishop_prior)
    check(p1 and p1[0]["card_id"] == salefa_id and p2 and p2[0]["card_id"] == sandalphon_id and p3 and p3[0]["card_id"] == gilnelise_id,
          f"截断 3 字前缀同费缩池 100% Top-1 命中：{[p1[0]['name'], p2[0]['name'], p3[0]['name']]}")

    # 3) 40 张卡组上限约束单元测试：卡组只带 2 张卡 A，识别返回 3 个 A 槽位时低置信溢出槽切换为次优 B
    tr = LiveTracker()
    tr.reset("arena_bishop_13", opp_class_id=6, first=0, model_id="v8_lapin_s2")
    deck_list = list(tr.state["me"]["deck_list"])
    counts = {}
    for cid in deck_list:
        counts[cid] = counts.get(cid, 0) + 1
    card_a = next((cid for cid, n in counts.items() if n == 2), None)
    if card_a is None:
        # 若某套卡组恰好无 2 编卡，临时构造带 2 张 card_a 的 40 张卡表测试
        uniq = sorted(set(deck_list))
        card_a = uniq[0]
        card_b = uniq[1]
        deck_custom = [card_a] * 2 + [card_b] * 3 + [uniq[i % len(uniq)] for i in range(2, 37)]
        tr.reset(deck_obj={
            "id": "limit_test", "name": "limit_test", "archetype": "测试", "class_id": 6,
            "class_name": "主教", "card_ids": deck_custom[:40], "card_count": 40,
            "is_rotation": True, "format": "rotation", "is_custom": True, "source": "captured", "ladder_eligible": True,
        })
    else:
        card_b = next(cid for cid in counts if cid != card_a)

    alt_list = [
        {"card_id": card_a, "name": advisor.card_name(card_a), "score": 0.60, "confidence": 0.45},
        {"card_id": card_b, "name": advisor.card_name(card_b), "score": 0.56, "confidence": 0.41},
    ]
    tr.apply_parsed({
        "phase": "battle",
        "me": {
            "hand": [card_a, card_a, card_a],
            "hand_confidence": [0.92, 0.88, 0.42],
            "hand_alternatives": [[alt_list[0]], [alt_list[0]], alt_list],
        },
    })
    check(tr.state["me"]["hand"] == [card_a, card_a, card_b],
          f"40 张卡组上限约束生效：仅带 2 张的卡溢出低置信第 3 槽自动替换为次优候选（hand={tr.state['me']['hand']}）")

    # 4) 跨帧手牌序列锁定单元测试：左侧高置信锁定牌在下一帧降为低置信且费用不冲突时保持锁定
    card_c = next(cid for cid in counts if cid not in (card_a, card_b)) if len(counts) >= 3 else card_a
    tr.apply_parsed({
        "phase": "battle",
        "me": {
            "hand": [card_b, card_c],
            "hand_confidence": [0.89, 0.91],
            "hand_alternatives": [[], []],
            "hand_costs": [advisor.CARD_META[card_b]["cost"], advisor.CARD_META[card_c]["cost"]],
        },
    })
    # 下一帧左侧降为低置信错误候选（同费/未给冲突费用），且右侧新抽 1 张（长度 +1）
    tr.apply_parsed({
        "phase": "battle",
        "me": {
            "hand": [card_a, card_c, card_b],
            "hand_confidence": [0.38, 0.90, 0.88],
            "hand_alternatives": [[], [], []],
            "hand_costs": [advisor.CARD_META[card_b]["cost"], None, None],
        },
    })
    check(tr.state["me"]["hand"][0] == card_b and tr.state["me"]["hand_confidence"][0] >= 0.72,
          f"跨帧手牌锁定生效：左槽低置信(<0.58)且费用不冲突时保持锁定 {advisor.card_name(card_b)}（hand={tr.state['me']['hand']}）")
    return bench_rows


def test_match_intro_and_class_sync():
    section("3.16 开场对阵界面（match_intro）识别与自动切换对手职业 + 防重复重置")
    import advisor
    from fastapi.testclient import TestClient
    import server
    from tracker import LiveTracker
    from vision import hud_reader as hud, roi_config as roi

    # 1) 7 职业形近字映射单测
    for txt, exp_cid in (("精灵", 1), ("精录", 1), ("皇家护卫", 2), ("巫师", 3), ("龙", 4), ("龙族", 4), ("梦魇", 5), ("梦魔", 5), ("主教", 6), ("主较", 6), ("超越者", 7)):
        check(hud.match_class_name(txt) == exp_cid, f"职业容错映射：{txt!r} -> {exp_cid}")
    check(hud.match_class_name("这句很长的普通描述含龙字") is None, "长句含「龙」不误匹配为龙族")

    # 2) 实机 samples/开场信息.png 端到端测试：故意先设对手为巫师(3)
    client = TestClient(server.app)
    r_set = client.post("/api/session/setup", json={"deck_id": "arena_bishop_13", "opp_class_id": 3, "first": 0, "model_id": "v8_lapin_s2"})
    check(r_set.status_code == 200 and r_set.json()["state"]["opp"]["class_id"] == 3,
          "开场识别前置：故意设定对手职业=巫师(3)")

    intro_path = os.path.join(LIVE_DIR, "samples", "开场信息.png")
    with open(intro_path, "rb") as f:
        intro_bytes = f.read()

    t0 = time.perf_counter()
    r1 = client.post("/api/vision/frame", files={"file": ("开场信息.png", intro_bytes, "image/png")}, data={"auto_analyze": "true", "use_ocr": "true"})
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    check(r1.status_code == 200, f"开场信息.png POST /api/vision/frame -> 200（耗时 {dt_ms} ms）")
    j1 = r1.json()
    mi = j1.get("match_intro") or {}
    check(j1.get("phase") == "match_intro" and mi.get("my_class_id") == 6 and mi.get("opp_class_id") == 5,
          f"识别双职业成功：我方={mi.get('my_class_name')}({mi.get('my_class_id')}, {mi.get('my_leader')}) vs 对手={mi.get('opp_class_name')}({mi.get('opp_class_id')}, {mi.get('opp_leader')})")
    check(j1["state"]["opp"]["class_id"] == 5, f"后端自动重置并切换对手职业为梦魇(5)：actual={j1['state']['opp']['class_id']}")
    rev_after_intro = j1.get("revision")

    # 生成调试叠加图 logs/debug/debug_开场信息.png（避免在只保留原始样本的 samples/ 下重建临时目录）
    from PIL import ImageDraw, ImageFont
    arr = np.fromfile(intro_path, dtype=np.uint8)
    rgb = cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    proc, _ = roi.prepare_canvas(rgb, roi.load_roi_config())
    im = Image.fromarray(proc.copy())
    draw = ImageDraw.Draw(im)
    W_p, H_p = im.size
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
    for b in (j1.get("overlay_boxes") or []):
        rx, ry, rw, rh = b["rect"]
        x, y = int(round(rx * W_p)), int(round(ry * H_p))
        w, h = max(2, int(round(rw * W_p))), max(2, int(round(rh * H_p)))
        col = (70, 210, 255) if b.get("kind") == "card" else (255, 130, 160)
        draw.rectangle([x, y, x + w, y + h], outline=col, width=3)
        draw.rectangle([x, max(2, y - 22), min(W_p - 4, x + 280), max(2, y - 22) + 20], fill=(12, 18, 28))
        draw.text((x + 4, max(3, y - 21)), str(b.get("label") or ""), fill=col, font=font)
    dbg_dir = os.path.join(LIVE_DIR, "logs", "debug")
    os.makedirs(dbg_dir, exist_ok=True)
    dbg_out = os.path.join(dbg_dir, "debug_开场信息.png")
    ok_enc, enc_buf = cv2.imencode(".png", cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
    assert ok_enc
    enc_buf.tofile(dbg_out)
    check(os.path.exists(dbg_out), f"已保存开场叠加图：{dbg_out}")

    # 3) 12 秒防重复重置：紧接着再传 1 帧开场信息，revision 不递增
    r2 = client.post("/api/vision/frame", files={"file": ("开场信息.png", intro_bytes, "image/png")}, data={"auto_analyze": "true", "use_ocr": "true"})
    j2 = r2.json()
    check(r2.status_code == 200 and j2.get("phase") == "match_intro" and j2.get("revision") == rev_after_intro,
          f"12s 防重复重置生效：连续第 2 帧 revision 保持 {j2.get('revision')} == {rev_after_intro}")

    # 4) 紧接着传 1 帧 宽屏换牌.png：自动沿用刚同步的 opp_class_id=5（梦魇）完成换牌建议推演
    wmul_path = os.path.join(LIVE_DIR, "samples", "宽屏换牌.png")
    with open(wmul_path, "rb") as f:
        r3 = client.post("/api/vision/frame", files={"file": ("宽屏换牌.png", f.read(), "image/png")}, data={"auto_analyze": "true", "use_ocr": "true"})
    j3 = r3.json()
    adv3 = j3.get("advice") or {}
    check(r3.status_code == 200 and j3.get("phase") == "mulligan"
          and j3["state"]["opp"]["class_id"] == 5 and j3["state"]["first"] == 1
          and adv3.get("ok") is True and (adv3.get("obs_meta") or {}).get("opp_class") == 5,
          f"开场→换牌无缝衔接：对手职业={j3['state']['opp']['class_id']}(obs={((adv3.get('obs_meta') or {}).get('opp_class'))})，后手={j3['state']['first']}，换牌建议={((adv3.get('best') or {}).get('summary_zh'))}")

    # 5) 战斗帧额外保险测试：未确认对手职业时识别出高置信非中立对手随从 -> 自动纠偏 opp.class_id
    tr = LiveTracker()
    tr.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2", opp_class_confirmed=False)
    knight_cid = next(cid for cid, m in advisor.CARD_META.items() if m["class_id"] == 5 and not m["is_token"] and m["card_type"] == "随从")
    tr.apply_parsed({"phase": "battle", "opp": {"board": [{"card": knight_cid, "slot": 0, "confidence": 0.62}]}})
    check(tr.state["opp"]["class_id"] == 5 and tr.opp_class_confirmed is True,
          f"战斗帧额外保险纠偏成功：对手高置信梦魇卡({advisor.card_name(knight_cid)})自动将 opp.class_id 纠偏为 5")

    client.post("/api/session/setup", json={"deck_id": "arena_bishop_13", "opp_class_id": 6, "first": 0, "model_id": "v8_lapin_s2"})
    return {
        "my_class": mi.get("my_class_name"), "opp_class": mi.get("opp_class_name"),
        "my_leader": mi.get("my_leader"), "opp_leader": mi.get("opp_leader"),
        "intro_elapsed_ms": (j1.get("frame_meta") or {}).get("elapsed_ms"),
        "mulligan_summary": (adv3.get("best") or {}).get("summary_zh"),
    }


def _snapshot_dir(root: str) -> dict:
    cur = {}
    for dp, dn, fn in os.walk(root):
        dn.sort(); fn.sort()
        for f in fn:
            p = os.path.join(dp, f)
            try:
                st = os.stat(p)
            except OSError:
                continue
            cur[os.path.relpath(p, root).replace("\\", "/")] = [st.st_size, st.st_mtime_ns]
    return cur


def test_vision_v2_kernel_regressions():
    """Vision v2 全 GPU 内核回归（零泄漏实机验收配套）：
    · 保护 CUDA PyTorch 环境（torch 版本未变 + cuda 可用）
    · v2 产物存在 + server 默认启用 v2 + SVWB_VISION_ENGINE=v1 可切回
    · 3 攻地害之兔 + 《希望的光彩·莉迪耶尔》524 打 3 → 敌方 6 血必斩
    · pp=0/3 + 护符 + can_attack=False 随从 → 仅推荐「结束回合」
    · 模拟前端素材目录零改动
    """
    section("3.13 Vision v2 内核回归：环境/斩杀/禁攻/引擎切换/素材零改动")
    import advisor
    import server

    # --- 环境 ---
    torch_ver = str(torch.__version__)
    check(torch.cuda.is_available() is True, f"torch.cuda.is_available() == True（torch {torch_ver}，{torch.cuda.get_device_name(0)}）")
    check(torch_ver == "2.9.1+cu128", f"torch 版本保持 {torch_ver}（未被重装/降级）")

    # --- 产物与引擎 ---
    yolo_p = os.path.join(LIVE_DIR, "models_v2", "svwb_yolo.pt")
    digit_p = os.path.join(LIVE_DIR, "models_v2", "digit_crnn.pt")
    cache_p = os.path.join(LIVE_DIR, "vision_v2", "cache", "dinov2_cards_v1.pt")
    check(os.path.exists(yolo_p) and os.path.exists(digit_p) and os.path.exists(cache_p),
          f"v2 权重与检索库齐备：svwb_yolo.pt({os.path.getsize(yolo_p)//1024}KB) / digit_crnn.pt({os.path.getsize(digit_p)//1024}KB) / dinov2_cards_v1.pt({os.path.getsize(cache_p)//1024}KB)")
    env_forced = str(os.environ.get("SVWB_VISION_ENGINE", "") or "").strip().lower()
    if env_forced in ("v1", "1", "old"):
        check(server.VISION_ENGINE == "v1", "SVWB_VISION_ENGINE=v1 时 server 切回旧引擎")
    # 默认（未设置 env）应启用 v3（子进程独立 import server，避免本进程已被旧用例切换为 v1）
    import subprocess
    import sys as _sys
    probe_code = ("import json, server; "
                  "print(json.dumps({'engine': server.VISION_ENGINE, 'env': server.VISION_ENGINE_ENV, "
                  "'v2': server._V2Pipeline is not None, 'deb': type(server._DEBOUNCER).__name__, "
                  "'v3_weights': __import__('os').path.exists(__import__('os').path.join(server.LIVE_DIR, 'vision_v3', 'cache', 'dinov2_dense_v1.pt'))}))")
    env2 = dict(os.environ); env2.pop("SVWB_VISION_ENGINE", None)
    p2 = subprocess.run([_sys.executable, "-c", probe_code], cwd=LIVE_DIR, env=env2, capture_output=True, text=True, timeout=120)
    info2 = {}
    try:
        info2 = json.loads((p2.stdout or "").strip().splitlines()[-1])
    except Exception:
        info2 = {"err": (p2.stderr or "")[-300:]}
    check(info2.get("engine") == "v3" and info2.get("deb") == "FrameDebouncerV3" and info2.get("v3_weights") is True,
          f"未设 SVWB_VISION_ENGINE 时 server 默认启用 VisionPipelineV3 + FrameDebouncerV3（{info2}）")
    p2b = subprocess.run([_sys.executable, "-c", probe_code], cwd=LIVE_DIR,
                         env={**env2, "SVWB_VISION_ENGINE": "v2"}, capture_output=True, text=True, timeout=120)
    info2b = {}
    try:
        info2b = json.loads((p2b.stdout or "").strip().splitlines()[-1])
    except Exception:
        info2b = {"err": (p2b.stderr or "")[-300:]}
    check(info2b.get("engine") == "v2" and info2b.get("v2") is True and info2b.get("deb") == "FrameDebouncerV2",
          f"SVWB_VISION_ENGINE=v2 可切回 VisionPipelineV2 + FrameDebouncerV2（{info2b}）")
    p3 = subprocess.run([_sys.executable, "-c", probe_code], cwd=LIVE_DIR,
                        env={**env2, "SVWB_VISION_ENGINE": "v1"}, capture_output=True, text=True, timeout=120)
    info3 = {}
    try:
        info3 = json.loads((p3.stdout or "").strip().splitlines()[-1])
    except Exception:
        info3 = {"err": (p3.stderr or "")[-300:]}
    check(info3.get("engine") == "v1" and not info3.get("v2"),
          f"SVWB_VISION_ENGINE=v1 可一键切回旧引擎对比（{info3}）")

    # --- 模块级小单测：PP 解析 ---
    from vision_v2.digit_net import parse_pp
    check(parse_pp("/6")[0] is None and parse_pp("/6")[1] == 6, "parse_pp('/6') 不把 /6 误当成 6/6（cur=None, max=6）")
    check(parse_pp("0/3", orbs_lit=0) == (0, 3), "parse_pp('0/3', orbs_lit=0) -> (0, 3)")
    check(parse_pp("6/6", orbs_lit=0)[0] == 0, "能量球全暗（orbs_lit=0）时强制 pp=0 校验生效")

    # --- advisor 透传攻击态 ---
    nb = advisor._normalize_board([
        {"kind": "unit", "card": 90061140, "atk": 3, "hp": 3, "max_hp": 3, "can_attack": False, "leader_attack": False, "attacks_remaining": 1},
        {"kind": "unit", "card": 10564110, "atk": 2, "hp": 2, "can_attack": True, "leader_attack": True, "attacks_remaining": 1},
    ])
    check(nb[0]["can_attack"] is False and nb[0]["attacks_remaining"] == 0,
          "advisor._normalize_board：can_attack=False 时 attacks_remaining 强制为 0")
    check(nb[1]["can_attack"] is True and nb[1]["leader_attack"] is True and nb[1]["attacks_remaining"] == 1,
          "advisor._normalize_board：can_attack=True / leader_attack=True 正确透传")

    # --- 场景 A：3 攻地害之兔 + 524《希望的光彩·莉迪耶尔》打 3 → 敌方 6 血必斩 ---
    state_a = {
        "turn": 5, "first": 2, "seed": 20261217,
        "me": {"class_id": 6, "hp": 20, "max_hp": 20, "pp": 5, "max_pp": 5, "evo": 2, "super_evo": 2,
               "turns_started": 5, "shadows": 0, "hand": [10864120], "deck": [], "deck_list": [10564110],
               "deck_count": 30, "graveyard": [], "played": [],
               "board": [{"kind": "unit", "card": 90061140, "atk": 3, "hp": 3, "max_hp": 3, "evolved": True,
                          "super_evolved": False, "kw": [], "summoned_this_turn": False, "attacked": False,
                          "can_attack": True, "leader_attack": True, "attacks_remaining": 1}]},
        "opp": {"class_id": 6, "hp": 6, "max_hp": 20, "pp": 0, "max_pp": 5, "evo": 2, "super_evo": 2,
                "turns_started": 5, "shadows": 0, "hand_count": 4, "deck_count": 30, "revealed": [],
                "board": [], "graveyard": [], "played": []},
    }
    ra = advisor.analyze(state_a, "v8_lapin_s2")
    steps_a = " → ".join(s["desc_zh"] for s in ra["best"]["steps"])
    check(bool(ra["lethal"]["verified"]) and bool(ra["lethal"]["triggered"]),
          f"3 攻地害之兔 + 希望的光彩·莉迪耶尔(524) 打 3 → 敌方 6 血：lethal.verified=True（{ra['lethal']}）")
    check(any("地害之兔" in s["desc_zh"] and "主战者" in s["desc_zh"] for s in ra["best"]["steps"])
          and any("希望的光彩" in s["desc_zh"] for s in ra["best"]["steps"]),
          f"必斩路线为先打脸再补 3 伤：{steps_a}")

    # --- 场景 B：pp=0/3 + 护符 + can_attack=False 随从 → 仅推荐「结束回合」 ---
    state_b = {
        "turn": 3, "first": 2, "seed": 20261217,
        "me": {"class_id": 6, "hp": 20, "max_hp": 20, "pp": 0, "max_pp": 3, "evo": 2, "super_evo": 2,
               "turns_started": 3, "shadows": 0, "hand": [10264120], "deck": [], "deck_list": [10564110],
               "deck_count": 30, "graveyard": [], "played": [],
               "board": [
                   {"kind": "amulet", "card": 10161210, "countdown": 3, "activated": False},
                   {"kind": "unit", "card": 10564110, "atk": 2, "hp": 2, "max_hp": 2, "evolved": False,
                    "super_evolved": False, "kw": [], "summoned_this_turn": False, "attacked": False,
                    "can_attack": False, "leader_attack": False, "attacks_remaining": 0},
               ]},
        "opp": {"class_id": 6, "hp": 20, "max_hp": 20, "pp": 0, "max_pp": 3, "evo": 2, "super_evo": 2,
                "turns_started": 3, "shadows": 0, "hand_count": 4, "deck_count": 30, "revealed": [],
                "board": [], "graveyard": [], "played": []},
    }
    rb = advisor.analyze(state_b, "v8_lapin_s2")
    steps_b = [s["desc_zh"] for s in rb["best"]["steps"]]
    check(steps_b == ["结束回合"],
          f"pp=0/3 + 护符 + can_attack=False 随从：主推荐仅「结束回合」（实际 {steps_b}）")

    # --- 模块 4：实机样本走 VisionPipelineV2 契约冒烟（仅校验契约与引擎标记，不做精度断言） ---
    try:
        from vision_v2.pipeline_v2 import VisionPipelineV2
        p = os.path.join(LIVE_DIR, "samples", "初期回合.png")
        if os.path.exists(p):
            bgr = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            pipe = VisionPipelineV2()
            raw, boxes, meta = pipe.parse_frame(rgb, state={"me": {"class_id": 6}})
            check(isinstance(raw, dict) and "me" in raw and "opp" in raw and raw.get("phase") == "battle"
                  and isinstance(boxes, list) and meta.get("engine") == "v2" and "elapsed_ms" in meta,
                  f"VisionPipelineV2.parse_frame 契约与 v1 一致（engine={meta.get('engine')}, "
                  f"yolo={meta.get('yolo_ms')}ms/dino={meta.get('dinov2_ms')}ms/digit={meta.get('digit_ms')}ms, total={meta.get('elapsed_ms')}ms）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"VisionPipelineV2 实机样本冒烟异常：{exc}")

    # --- 红线：模拟前端素材 零改动（本回归期间） ---
    assets = os.path.join(os.path.dirname(LIVE_DIR), "模拟前端素材")
    b1 = _snapshot_dir(assets)
    time.sleep(0.05)
    b2 = _snapshot_dir(assets)
    check(b1 == b2 and len(b1) >= 1985, f"模拟前端素材 {len(b1)} 个文件快照一致（只读、零改动）")
    return {"torch": torch_ver, "lethal_a": ra["lethal"], "steps_a": steps_a, "steps_b": steps_b}


def test_v2_live_assist_bugfix_regressions():
    """Vision v2 实战 4 大识别 Bug 修复 + 对局事件日志状态机回归：
    R1 结晶随从护符（奇迹独角兔 10962120）纳入护符池 + tracker 尊重 kind="amulet" + 倒数回落
    R2 手牌三路融合（DINOv2 0.45 / 卡名条前缀 0.45 / 费用 ±0.12·−0.14）：信仰天使 vs 希望的光彩
    R3 离谱攻防噪点拦截（> 基础+8 且未双路一致/置信<0.88 → 丢弃回落卡表）
    R4 事件日志状态机：T2 登场不可攻 → T3 TURN_START 翻可攻；破符疾驰独角兔判可打脸且 advisor 推荐打脸；新登场进化解场
    R5 手动修正（apply_override）立即同步 uid 追踪基线 + snapshot 返回 event_log（≤30）
    """
    section("3.14 Vision v2 实战修复回归：结晶护符 / 手牌卡名融合 / 离谱攻防拦截 / 事件日志状态机")
    import advisor
    from tracker import LiveTracker
    from vision_v2 import pipeline_v2
    from vision_v2.pipeline_v2 import VisionPipelineV2, _pick_unit_stat, _pure_int

    # ---------- R1 结晶随从护符：_pool_amulet 纳入 10962120 ----------
    class _StubEmb:
        cid_to_rows = {10031210: 0, 10962120: 1, 11002110: 2}
        all_card_ids = [10031210, 10962120, 11002110]

        def candidate_card_ids(self, pool="amulet", my_class=6, card_type=""):
            return [10031210]

    pipe = object.__new__(VisionPipelineV2)
    pipe._embedder = _StubEmb()
    pipe._card_meta = pipeline_v2._card_meta_map()
    check(VisionPipelineV2._is_crystallize_meta(advisor.CARD_META[10962120]) is True,
          "R1 奇迹独角兔(10962120) CARD_META.play_modes 被判定为结晶护符（mode_type=crystallize / resulting=护符）")
    pool_deck = pipe._pool_amulet([10031210, 10962120, 11002110], 6)
    check(10962120 in pool_deck and 10031210 in pool_deck,
          f"R1 _pool_amulet(deck_ids) 同时包含护符与可结晶随从：{pool_deck}")
    pool_cls = pipe._pool_amulet(None, 6)
    check(10962120 in pool_cls, f"R1 _pool_amulet(None, 主教=6) 无卡组先验时也纳入结晶卡：{pool_cls}")

    tr = LiveTracker()
    tr.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
    snap = tr.apply_parsed({
        "turn": 3, "my_turn": True,
        "me": {"max_pp": 3, "pp": 0, "board": [
            {"slot": 0, "card": 10962120, "kind": "amulet", "countdown": 2, "confidence": 0.9, "score": 0.9},
        ]},
    })
    b_am = snap["state"]["me"]["board"][0]
    check(b_am.get("kind") == "amulet" and int(b_am.get("card")) == 10962120 and b_am.get("countdown") == 2,
          f"R1 tracker.apply_parsed(kind=amulet, card=10962120, countdown=2) 保持护符且倒数=2（实际 kind={b_am.get('kind')}, countdown={b_am.get('countdown')}, src={b_am.get('countdown_src')}）")
    check(any(e["type"] == "SUMMON" and "结晶护符" in e["text"] and "奇迹独角兔" in e["text"] for e in snap["event_log"]),
          f"R1 结晶护符登场写入事件日志（{snap['event_log'][-1]['text']}）")
    tr_nc = LiveTracker()
    tr_nc.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
    snap_nc = tr_nc.apply_parsed({
        "turn": 3, "my_turn": True,
        "me": {"max_pp": 3, "pp": 0, "board": [{"slot": 0, "card": 10962120, "kind": "amulet", "confidence": 0.9, "score": 0.9}]},
    })
    b_nc = snap_nc["state"]["me"]["board"][0]
    check(b_nc.get("kind") == "amulet" and b_nc.get("countdown") == 3 and b_nc.get("countdown_src") == "meta",
          f"R1 未读到倒数时回落结晶默认倒数 3（实际 countdown={b_nc.get('countdown')}, src={b_nc.get('countdown_src')}）")
    res_am = advisor.analyze(tr.state, "v8_lapin_s2")
    check(isinstance(res_am, dict) and bool((res_am.get("best") or {}).get("steps")),
          f"R1 结晶护符在场时 advisor.analyze() 正常无报错（steps={[s['desc_zh'] for s in res_am['best']['steps']]}）")

    # ---------- R2 手牌三路融合：卡名条强锁定 信仰天使·迪纳梅斯(11002110) ----------
    lh = [[
        {"card_id": 10864120, "name": "希望的光彩·莉迪耶尔", "score": 0.78, "is_evolved": False, "variant_type": "base"},
        {"card_id": 11002110, "name": "信仰天使·迪纳梅斯", "score": 0.66, "is_evolved": False, "variant_type": "base"},
    ]]
    full = {0: [{"card_id": 10864120, "name": "希望的光彩·莉迪耶尔", "score": 0.71, "is_evolved": False, "variant_type": "base"}]}
    cand_hand = [10864120, 11002110, 10564110]
    for name_txt, tag in (("信仰天使·迪纳梅斯", "完整卡名"), ("信仰天使", "两字前缀"), ("信仰天使·迪纳梅斯希望的光彩", "串框拖尾干扰")):
        fused = pipe._fuse_hand_candidates(lh, full, [name_txt], [3], [0.92], cand_hand)
        top = fused[0][0]
        check(int(top["card_id"]) == 11002110,
              f"R2 手牌三路融合（{tag}：{name_txt!r}，DINO 偏 10864120·0.78 vs 11002110·0.66）→ Top-1 = {top['card_id']} {top['name']}（score={top['score']}）")
    fused_empty = pipe._fuse_hand_candidates(lh, full, [""], [3], [0.92], cand_hand)
    check(bool(fused_empty[0]) and int(fused_empty[0][0]["card_id"]) in cand_hand,
          f"R2 卡名条为空/被特效挡住 → 平滑退化为 DINOv2+费用 融合不丢召回（Top-1={fused_empty[0][0]['card_id']} {fused_empty[0][0]['name']}）")

    # ---------- R3 离谱攻防噪点拦截（奇迹独角兔 2/1 读成 15/21、3/24）----------
    rab = advisor.CARD_META[10962120]
    cap_a, cap_h = int(rab["attack"]) + 8, int(rab["health"]) + 8
    check((int(rab["attack"]), int(rab["health"])) == (2, 1), f"R3 奇迹独角兔卡表基础身材 = 2/1（{rab['attack']}/{rab['health']}）")
    va, sa = _pick_unit_stat([(15, 0.31, "fastrec_weak"), (15, 0.42, "crnn")], cap_a)
    vh, sh = _pick_unit_stat([(21, 0.29, "fastrec_weak"), (24, 0.40, "crnn")], cap_h)
    check(va is None and vh is None,
          f"R3 低置信离谱读数 15/21（cap={cap_a}/{cap_h}，未达双路一致且置信<0.88）被判噪点丢弃 → 回落卡表 2/1（atk={va}, hp={vh}）")
    v2, s2 = _pick_unit_stat([(2, 0.22, "fastrec_weak")], cap_a)
    check(v2 == 2 and s2 == "fastrec_weak", f"R3 cap 以内的弱候选照常采信（atk=2, src={s2}）")
    v3, s3 = _pick_unit_stat([(15, 0.90, "fastrec"), (15, 0.88, "crnn")], cap_a)
    check(v3 == 15 and s3 == "fastrec", f"R3 双路同值且最高置信 >= 0.88 时保留高读数（15, src={s3}）")
    check(_pure_int("15", 0, 99) == 15 and _pure_int("2/1", 0, 99) is None and _pure_int(" 9 ", 0, 99) == 9,
          "R3 _pure_int 仅接受 1–2 位纯数字（'15'→15、'2/1'→None、' 9 '→9）")

    # ---------- R4 事件日志状态机 ----------
    tm = LiveTracker()
    tm.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
    hand0 = (tm.state["me"]["deck_list"] or [])[:3]

    def _u(cid, atk, hp, slot=0, can=False, leader=False, evo=False):
        return {"slot": slot, "card": cid, "kind": "unit", "atk": atk, "hp": hp, "max_hp": hp,
                "evolved": evo, "super_evolved": False, "confidence": 0.9, "score": 0.9,
                "can_attack": can, "leader_attack": leader, "attacks_remaining": 1 if can else 0}

    # 冷启动基线：T1 对手回合空场（之后 T2 新出现的随从才能被判定为「本回合召唤」）
    s0 = tm.apply_parsed({"turn": 1, "my_turn": False, "me": {"max_pp": 1, "pp": 0, "hand": hand0, "hand_confidence": [0.9] * len(hand0), "board": []},
                          "opp": {"hp": 20, "class_id": 3}})
    check(s0["state"]["me"]["board"] == [], "R4 冷启动首帧（T1 对手回合空场）建立追踪基线")

    # 冷启动首帧就已在场的随从（无法判断是否本回合刚登场，如 v1 旧引擎/中途接入）：不写死 summon_sick，保留引擎默认判断
    tc = LiveTracker()
    tc.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
    sc = tc.apply_parsed({"turn": 5, "my_turn": True, "me": {"max_pp": 5, "pp": 5, "hand": [], "board": [
        {"slot": 0, "card": 10161120, "kind": "unit", "atk": 2, "hp": 3, "max_hp": 3, "confidence": 0.9, "score": 0.9}]},
                          "opp": {"hp": 20, "class_id": 3}})
    bc = sc["state"]["me"]["board"][0]
    check("attack_reason" not in bc and bc.get("can_attack") is None and "can_attack" not in bc,
          f"R4 冷启动首帧在场随从不被误锁为刚登场不可攻（attack_reason={bc.get('attack_reason')}, can_attack={bc.get('can_attack')}）")

    # T2 登场无疾驰随从（圣盾祭司 2/3）→ 本回合不可攻
    s2 = tm.apply_parsed({"turn": 2, "my_turn": True, "me": {"max_pp": 2, "pp": 2, "hand": hand0, "hand_confidence": [0.9] * len(hand0),
                                                           "board": [_u(10161120, 2, 3, slot=0)]},
                          "opp": {"hp": 20, "class_id": 3}})
    b_t2 = s2["state"]["me"]["board"][0]
    check(b_t2.get("can_attack") is False and b_t2.get("leader_attack") is False and b_t2.get("attack_reason") == "summon_sick",
          f"R4 T2 登场无疾驰随从（圣盾祭司）→ can_attack=False, leader_attack=False（reason={b_t2.get('attack_reason')}）")
    check(any(e["type"] == "SUMMON" and "圣盾祭司" in e["text"] and "本回合不可攻" in e["text"] for e in s2["event_log"]),
          f"R4 SUMMON 事件：{s2['event_log'][-1]['text']}")
    # T3 回合开始（机械/视觉均未亮光环）→ TURN_START 自动翻可攻可打脸
    s3 = tm.apply_parsed({"turn": 3, "my_turn": True, "me": {"max_pp": 3, "pp": 3, "hand": hand0, "hand_confidence": [0.9] * len(hand0),
                                                          "board": [_u(10161120, 2, 3, slot=0)]},
                          "opp": {"hp": 20, "class_id": 3}})
    b_t3 = s3["state"]["me"]["board"][0]
    check(any(e["type"] == "TURN_START" and "我方回合开始" in e["text"] for e in s3["event_log"]),
          f"R4 T3 TURN_START 事件：{[e['text'] for e in s3['event_log'] if e['type'] == 'TURN_START'][-1]}")
    check(b_t3.get("can_attack") is True and b_t3.get("leader_attack") is True and b_t3.get("attack_reason") == "old_unit",
          f"R4 T3 TURN_START 后上回合存活随从自动翻为 可攻可打脸（can={b_t3.get('can_attack')}, leader={b_t3.get('leader_attack')}, reason={b_t3.get('attack_reason')}, uid={b_t3.get('uid')}）")
    check(b_t3.get("uid") == b_t2.get("uid") and b_t3.get("entered_turn") == 2,
          f"R4 跨帧实体 UID 稳定复用：{b_t2.get('uid')} → {b_t3.get('uid')}（entered_turn={b_t3.get('entered_turn')}）")
    # T3 破符登场自带【疾驰】的 奇迹独角兔（视觉光环返回 can_attack=False）→ 日志+词条判可打脸
    s3b = tm.apply_parsed({"turn": 3, "my_turn": True, "me": {"max_pp": 3, "pp": 1, "hand": hand0[:2], "hand_confidence": [0.9] * 2,
                                                           "board": [_u(10161120, 2, 3, slot=0, can=False, leader=False),
                                                                     _u(10962120, 2, 1, slot=1, can=False, leader=False)]},
                           "opp": {"hp": 18, "class_id": 3}})
    rabbit = next(b for b in s3b["state"]["me"]["board"] if int(b.get("card")) == 10962120)
    check(rabbit.get("can_attack") is True and rabbit.get("leader_attack") is True and rabbit.get("attack_reason") == "storm",
          f"R4 T3 破符登场【疾驰】奇迹独角兔（视觉 can_attack=False）→ 日志+词条判 can_attack=True, leader_attack=True（reason={rabbit.get('attack_reason')}）")
    check(any(e["type"] == "SUMMON" and "奇迹独角兔" in e["text"] and "疾驰·可打脸" in e["text"] for e in s3b["event_log"]),
          f"R4 SUMMON 事件标注疾驰：{[e['text'] for e in s3b['event_log'] if '奇迹独角兔' in e['text']][-1]}")
    adv_r = advisor.analyze(tm.state, "v8_lapin_s2")
    steps_r = [s["desc_zh"] for s in adv_r["best"]["steps"]]
    check(any("奇迹独角兔" in x and "主战者" in x for x in steps_r),
          f"R4 疾驰独角兔送入 advisor.analyze() 推荐攻击敌方主战者：{steps_r}")
    # T3 普通新登场随从（见习占星术师 10131120，2/2 无突进/疾驰）→ 本回合进化 → 仅解场
    s3c = tm.apply_parsed({"turn": 3, "my_turn": True, "me": {"max_pp": 3, "pp": 0, "hand": hand0[:2], "hand_confidence": [0.9] * 2,
                                                            "board": [_u(10161120, 2, 3, slot=0), _u(10962120, 2, 1, slot=1),
                                                                      _u(10131120, 2, 2, slot=2, can=False, leader=False, evo=False)]},
                            "opp": {"hp": 18, "class_id": 3}})
    nu = next(b for b in s3c["state"]["me"]["board"] if int(b.get("card")) == 10131120)
    check(nu.get("can_attack") is False and nu.get("attack_reason") == "summon_sick",
          f"R4 T3 新登场普通随从（见习占星术师 10131120）未进化 → 不可攻（reason={nu.get('attack_reason')}）")
    s3d = tm.apply_parsed({"turn": 3, "my_turn": True, "me": {"max_pp": 3, "pp": 0, "hand": hand0[:2], "hand_confidence": [0.9] * 2, "evo": 1,
                                                            "board": [_u(10161120, 2, 3, slot=0), _u(10962120, 2, 1, slot=1),
                                                                      _u(10131120, 4, 4, slot=2, can=False, leader=False, evo=True)]},
                            "opp": {"hp": 18, "class_id": 3}})
    nv = next(b for b in s3d["state"]["me"]["board"] if int(b.get("card")) == 10131120)
    check(nv.get("evolved_this_turn") is True and nv.get("can_attack") is True and nv.get("leader_attack") is False
          and nv.get("attack_reason") == "rush_or_evo",
          f"R4 T3 新登场随从本回合进化 → evolved_this_turn=True, can_attack=True, leader_attack=False（reason={nv.get('attack_reason')}）")
    check(any(e["type"] == "EVOLVE" and "见习占星术师" in e["text"] for e in s3d["event_log"]),
          f"R4 EVOLVE 事件：{[e['text'] for e in s3d['event_log'] if e['type'] == 'EVOLVE'][-1]}")
    check(s3d["state"]["me"].get("evolved_this_turn") is True and len(s3d["event_log"]) <= 30 and len(tm.event_log) <= 60,
          f"R4 me.evolved_this_turn=True；snapshot.event_log 限 30 条（{len(s3d['event_log'])}）/ 内部保留 ≤60（{len(tm.event_log)}）")

    # ---------- R5 手动修正同步 uid 基线 ----------
    so = tm.apply_override({"me": {"board": [
        {"slot": 0, "card": 10161120, "kind": "unit", "atk": 2, "hp": 3, "max_hp": 3, "can_attack": False, "leader_attack": False},
        {"slot": 1, "card": 10962120, "kind": "unit", "atk": 2, "hp": 1, "max_hp": 1, "can_attack": True, "leader_attack": True},
    ]}})
    uid1 = next(b.get("uid") for b in so["state"]["me"]["board"] if int(b.get("card")) == 10962120)
    tr_rabbit = next(t for t in tm._unit_tracks["me"] if t.get("card_id") == 10962120)
    check(uid1 == rabbit.get("uid") and tr_rabbit.get("can_attack") is True and tr_rabbit.get("leader_attack") is True,
          f"R5 apply_override 后立即对齐 uid 追踪基线（uid={uid1}，track can/leader={tr_rabbit.get('can_attack')}/{tr_rabbit.get('leader_attack')}）")
    # 已攻击随从：视觉光环亮→暗 + 对手掉血 → ATTACK 事件 + 本回合耗尽
    sa1 = tm.apply_parsed({"turn": 3, "my_turn": True, "me": {"max_pp": 3, "pp": 0, "hand": hand0[:2], "hand_confidence": [0.9] * 2,
                                                            "board": [_u(10962120, 2, 1, slot=0, can=True, leader=True)]},
                           "opp": {"hp": 18, "class_id": 3}})
    sa2 = tm.apply_parsed({"turn": 3, "my_turn": True, "me": {"max_pp": 3, "pp": 0, "hand": hand0[:2], "hand_confidence": [0.9] * 2,
                                                            "board": [_u(10962120, 2, 1, slot=0, can=False, leader=False)]},
                           "opp": {"hp": 16, "class_id": 3}})
    ba2 = sa2["state"]["me"]["board"][0]
    check(any(e["type"] == "ATTACK" and "奇迹独角兔" in e["text"] for e in sa2["event_log"]) and ba2.get("can_attack") is False,
          f"R5 对手掉血+光环亮→暗 → ATTACK 事件且本回合耗尽：{[e['text'] for e in sa2['event_log'] if e['type'] == 'ATTACK'][-1]}")
    return {"r1_pool": pool_deck, "r2_top": int(fused[0][0]["card_id"]), "r4_steps": steps_r,
            "event_log_sample": [e["text"] for e in sa2["event_log"][-8:]]}


def test_vision_v3_regressions(v6_before=None):
    """Vision v3 第二阶段工程化回归（6 项）：
    ① 窄屏 ctx.oy>0 构造图随从检出/数值完整；② 40 张主卡组白名单并入衍生物；
    ③ Dense-Patch 空间对角线修复；④ VisionPipelineV3 完整契约（9 GT + mulligan 4 卡 + match_intro + 缓存）；
    ⑤ tracker 物理槽位身份锁 / 状态保持 / hp=None 保护 / 攻击兜底 / 满费 TURN_START；
    ⑥ /api/capture/mumu/status 200 与只读资产/环境零变更。"""
    section("3.15 Vision v3 第二阶段回归：缺陷修复 / 槽位追踪 / pipeline / 本地帧接口")
    import advisor
    import torch
    from types import SimpleNamespace
    import torch.nn.functional as F
    from vision_v3.pipeline_v3 import VisionPipelineV3
    from vision_v3.local_matcher import get_matcher, LocalMatcher, N_PATCH, GRID
    from vision_v3.canvas import prepare_canvas
    from tracker import LiveTracker

    fdir = os.path.join(LIVE_DIR, "samples", "eval_frames")
    if not os.path.isdir(fdir):
        fdir = os.path.join(LIVE_DIR, "samples")

    def _frame_rgb(name):
        p = os.path.join(fdir, name + ".png")
        if not os.path.exists(p):
            p = os.path.join(LIVE_DIR, "samples", name + ".png")
        arr = np.fromfile(p, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    pipe = VisionPipelineV3(warmup=True)
    check(pipe.ocr is not None and pipe.card_index is not None,
          "VisionPipelineV3 懒加载 .ocr / .card_index 属性可兼容 DeckScanner")
    deck40 = list(advisor.get_deck_by_id("arena_bishop_13")["card_ids"])
    check(len(deck40) == 40, f"arena_bishop_13 主卡组为 40 张（唯一 {len(set(deck40))} 张）")

    # ---------- ① 窄屏 ctx.oy>0 构造图回归 ----------
    try:
        base = _frame_rgb("终盘")
        H, W = base.shape[:2]
        pad = int(H * 0.30)
        narrow = np.zeros((H + 2 * pad, W, 3), dtype=np.uint8)
        narrow[pad:pad + H] = base
        _cl, nctx = prepare_canvas(narrow)
        rw0, _b0, _m0 = pipe.parse_frame(base, opp_class_id=3, use_cache=False)
        rw1, _b1, _m1 = pipe.parse_frame(narrow, opp_class_id=3, use_cache=False)

        def _stat_sig(raw):
            out = {}
            for side in ("me", "opp"):
                out[side] = sorted(
                    (str(x.get("kind")), x.get("atk"), x.get("hp"), x.get("countdown"))
                    for x in ((raw.get(side) or {}).get("board") or [])
                )
            return out

        sig0, sig1 = _stat_sig(rw0), _stat_sig(rw1)
        me_units = [x for x in rw1["me"]["board"] if x.get("kind") == "unit"]
        opp_units = [x for x in rw1["opp"]["board"] if x.get("kind") == "unit"]
        opp_amulets = [x for x in rw1["opp"]["board"] if x.get("kind") == "amulet"]
        stats_complete = all(x.get("atk") is not None and x.get("hp") is not None for x in me_units + opp_units)
        check(nctx.oy > 0 and len(me_units) == 3 and len(opp_units) == 2 and len(opp_amulets) == 1
              and stats_complete and sig1 == sig0,
              f"窄屏构造图 ctx.oy={nctx.oy:.1f}>0：随从检出完整（我方 3 / 对手 2 随从+1 护符），攻防数值与原图一致且无缺失")
        # 存一张窄屏构造图供人工复核
        try:
            sp = os.path.join(LIVE_DIR, "vision_v3", "overlays", "v3_narrow_synth.png")
            okn, buf = cv2.imencode(".png", cv2.cvtColor(narrow, cv2.COLOR_RGB2BGR))
            if okn:
                buf.tofile(sp)
        except Exception:  # noqa: BLE001
            pass
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"① 窄屏构造图回归异常：{exc}")

    # ---------- ② 主卡组白名单包含衍生物回归 ----------
    try:
        matcher = get_matcher()
        pool_hand = set(int(matcher.card_id[i]) for i in matcher.pool_template_idx(
            kind="hand", class_id=6, candidate_ids=deck40).tolist())
        pool_board = set(int(matcher.card_id[i]) for i in matcher.pool_template_idx(
            kind="board", class_id=6, candidate_ids=deck40).tolist())
        check(90001210 in pool_hand and 90061140 in pool_board and 90061110 in pool_hand,
              f"传入 40 张 deck_ids：hand/board 候选池自动并入同职业+中立衍生物（池大小 hand={len(pool_hand)} / board={len(pool_board)}）")
        rw_h, _bh, _mh = pipe.parse_frame(_frame_rgb("mumu_078_crystal_amulet"),
                                          deck_ids=deck40, opp_class_id=2, use_cache=False)
        hand_ids = list((rw_h.get("me") or {}).get("hand") or [])
        check(90001210 in hand_ids,
              f"手牌「神域的物证 90001210」在 40 张白名单解析中正确识别（hand={hand_ids}）")
        rw_b, _bb, _mb = pipe.parse_frame(_frame_rgb("mumu_146_evolve_newunit"),
                                          deck_ids=deck40, opp_class_id=2, use_cache=False)
        mb_card = next((x for x in ((rw_b.get("me") or {}).get("board") or [])
                        if int(x.get("card") or 0) == 90061140), None)
        check(mb_card is not None and mb_card.get("atk") == 3 and mb_card.get("hp") == 2,
              f"场中衍生物「地害之兔 90061140」在 40 张白名单下正确识别（{mb_card.get('atk')}/{mb_card.get('hp') if mb_card else None}）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"② 衍生物白名单回归异常：{exc}")

    # ---------- ③ Dense-Patch 空间对角线修复验证 ----------
    try:
        q = torch.zeros(N_PATCH, 384)
        q[0, 0] = 1.0
        T = torch.zeros(1, N_PATCH, 384)
        T[0, N_PATCH - 1, 0] = 1.0  # 只有远端角块匹配：全局 .max 会误计，空间对角线应忽略
        stub = SimpleNamespace(patches=T.half(), cls=torch.zeros(1, 384), device="cpu", dense_pool_kernel=3)
        sc = LocalMatcher._dense_scores(stub, q, torch.zeros(384), np.array([0]))
        sim = torch.einsum("qd,mkd->mqk", q, T).reshape(GRID * GRID, 1, GRID, GRID)
        nb = F.max_pool2d(sim, kernel_size=3, stride=1, padding=1).reshape(1, N_PATCH, N_PATCH)
        diag = torch.diagonal(nb, dim1=1, dim2=2)
        global_max = sim.reshape(1, N_PATCH, N_PATCH).max(dim=2).values
        diag_score = float(0.75 * diag.topk(N_PATCH // 2, dim=1).values.mean())
        glob_score = float(0.75 * global_max.topk(N_PATCH // 2, dim=1).values.mean())
        check(abs(float(sc[0]) - diag_score) < 1e-5 and float(sc[0]) < 1e-4 and glob_score > 0.01,
              f"Dense-Patch 使用空间对角线而非全图 max(dim=2)：远角匹配被忽略（实现 {float(sc[0]):.5f} vs 对角线 {diag_score:.5f} vs 旧全局 {glob_score:.5f}）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"③ Dense-Patch 对角线回归异常：{exc}")

    # ---------- ④ VisionPipelineV3 完整契约（9 GT + mulligan 4 卡 + match_intro + 缓存） ----------
    try:
        gt_expect = {
            "初期回合": "battle", "终盘": "battle", "超进化回合": "battle",
            "宽屏对战界面": "battle", "窄屏界面": "battle",
            "换牌界面": "mulligan", "宽屏换牌": "mulligan",
            "开场信息": "match_intro", "宽屏卡组": "non_battle",
        }
        phase_ok, contract_ok, battle_seen = 0, 0, 0
        intro_classes = None
        for stem, ph_exp in gt_expect.items():
            raw, boxes, meta = pipe.parse_frame(_frame_rgb(stem), opp_class_id=3, use_cache=False)
            ph_got = raw.get("phase")
            if ph_got == ph_exp:
                phase_ok += 1
            ok = (ph_got == ph_exp and meta.get("engine") == "v3" and "elapsed_ms" in meta
                  and isinstance(boxes, list) and isinstance(raw.get("me"), dict) and isinstance(raw.get("opp"), dict))
            if ph_got == "battle":
                battle_seen += 1
                me, opp = raw["me"], raw["opp"]
                ok = ok and isinstance(me.get("hand"), list) and all(isinstance(x, int) for x in me["hand"])
                for k in ("hp", "pp", "max_pp", "evo", "super_evo", "board", "hand"):
                    ok = ok and (k in me)
                for k in ("hp", "pp", "max_pp", "board"):
                    ok = ok and (k in opp)
                for side in ("me", "opp"):
                    unit_keys = ("slot", "card", "card_id", "kind", "confidence", "score", "center",
                                 "atk", "hp", "evolved", "super_evolved")
                    if side == "me":
                        unit_keys = unit_keys + ("can_attack", "leader_attack")
                    for it in ((raw.get(side) or {}).get("board") or []):
                        if it.get("kind") == "unit":
                            ok = ok and all(k in it for k in unit_keys)
            elif ph_got == "match_intro":
                intro = raw.get("match_intro") or {}
                intro_classes = (intro.get("my_class_id"), intro.get("opp_class_id"))
                ok = ok and intro_classes == (6, 5)
            if ok:
                contract_ok += 1
        check(phase_ok == 9 and contract_ok == 9,
              f"VisionPipelineV3 9 GT 基准契约：阶段 {phase_ok}/9、完整契约 {contract_ok}/9（battle {battle_seen} 帧；match_intro 职业={intro_classes}）")

        # mulligan 4 卡全识别（传 40 张主卡组白名单；换牌界面第 4 张贞德不在 15 唯一卡白名单内，靠名称兜底）
        mull_expect = {
            "换牌界面": [10164130, 10264110, 10404110, 10164120],
            "宽屏换牌": [10264110, 10404110, 10564110, 10204120],
            "mumu_025_mulligan": [11063110, 10861110, 11001110, 10864120],
        }
        mull_ok = 0
        mull_desc = []
        for stem, exp_ids in mull_expect.items():
            raw, _bx, _mt = pipe.parse_frame(_frame_rgb(stem), deck_ids=deck40, use_cache=False)
            cards = list((raw.get("mulligan") or {}).get("cards") or [])
            ids = [int(c.get("card_id") or 0) for c in cards]
            good = raw.get("phase") == "mulligan" and ids == exp_ids
            if good:
                mull_ok += 1
            mull_desc.append(f"{stem}:{ids}")
        check(mull_ok == 3,
              f"VisionPipelineV3 mulligan 4 卡全识别（3/3 帧）：{'；'.join(mull_desc)}")

        # 4 区域缩略图帧差缓存：静止画面 < 20 ms
        pipe.clear_cache()
        base_rgb = _frame_rgb("初期回合")
        r1, _b1, m1 = pipe.parse_frame(base_rgb, opp_class_id=3, use_cache=True)
        r2, _b2, m2 = pipe.parse_frame(base_rgb, opp_class_id=3, use_cache=True)
        check(m2.get("cache_hit") is True and float(m2.get("elapsed_ms", 999)) < 20.0
              and r2.get("phase") == r1.get("phase") == "battle",
              f"VisionPipelineV3 静止帧缓存命中：cache_hit={m2.get('cache_hit')}，第二帧耗时 {float(m2.get('elapsed_ms', 0)):.2f} ms < 20 ms")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"④ VisionPipelineV3 契约回归异常：{exc}")

    # ---------- ⑤ tracker 物理槽位身份锁与状态保护 ----------
    try:
        def _u(cid, atk, hp, slot=0, cx=0.5, conf=0.9, can=False, leader=False, evo=False):
            return {"slot": slot, "card": cid, "kind": "unit", "atk": atk, "hp": hp, "max_hp": hp,
                    "evolved": evo, "super_evolved": False, "confidence": conf, "score": conf,
                    "can_attack": can, "leader_attack": leader, "attacks_remaining": 1 if can else 0,
                    "center": [cx, 0.5]}

        tm = LiveTracker()
        tm.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
        tm.apply_parsed({"turn": 1, "my_turn": False,
                         "me": {"max_pp": 1, "pp": 0, "board": []}, "opp": {"hp": 20, "class_id": 3}})
        tm.apply_parsed({"turn": 2, "my_turn": True,
                         "me": {"max_pp": 2, "pp": 2, "hp": 19, "board": [_u(10161120, 2, 3, cx=0.50)]},
                         "opp": {"hp": 20, "class_id": 3}})
        s3 = tm.apply_parsed({"turn": 3, "my_turn": True,
                              "me": {"max_pp": 3, "pp": 3, "hp": 19, "evo": 2,
                                     "board": [_u(10161120, 2, 3, cx=0.50)]},
                              "opp": {"hp": 20, "class_id": 3}})
        b3 = s3["state"]["me"]["board"][0]
        uid0 = b3.get("uid")
        check(b3.get("can_attack") is True and b3.get("leader_attack") is True and bool(uid0),
              f"⑤ 基线：T3 上回合随从可攻可打脸（uid={uid0}）")
        se = tm.apply_parsed({"turn": 3, "my_turn": True,
                              "me": {"max_pp": 3, "pp": 0, "hp": 19, "evo": 1,
                                     "board": [_u(10161120, 4, 5, cx=0.51, evo=True)]},
                              "opp": {"hp": 20, "class_id": 3}})
        be = se["state"]["me"]["board"][0]
        check(be.get("evolved_this_turn") is True and be.get("can_attack") is True and be.get("uid") == uid0,
              f"⑤ 我方随从本回合进化：evolved_this_turn=True 且可执行状态保持（can_attack={be.get('can_attack')}）")
        ev_before = len(tm.event_log)
        sf = tm.apply_parsed({"turn": 3, "my_turn": True,
                              "me": {"max_pp": 3, "pp": 0, "hp": None, "evo": 1,
                                     "board": [_u(10131120, 2, 2, cx=0.52, conf=0.95, evo=True)]},
                              "opp": {"hp": 20, "class_id": 3}})
        bf = sf["state"]["me"]["board"][0]
        new_types = [e["type"] for e in tm.event_log[ev_before:]]
        check(bf.get("card") == 10161120 and bf.get("uid") == uid0 and bf.get("observed_card") == 10131120,
              f"⑤ 物理槽位身份锁：单帧 card_id 波动 ({bf.get('observed_card')}→保持 {bf.get('card')}) 不改锁定身份")
        check("DESTROY" not in new_types and "SUMMON" not in new_types and len(sf["state"]["me"]["board"]) == 1,
              f"⑤ 单帧波动不误触发 DESTROY/SUMMON（新增事件={new_types}）")
        check(bf.get("evolved_this_turn") is True and bf.get("can_attack") is True,
              f"⑤ 波动帧不重置已进化随从可执行状态（evolved_this_turn={bf.get('evolved_this_turn')}, can_attack={bf.get('can_attack')}）")
        check(sf["state"]["me"].get("hp") == 19,
              f"⑤ 单帧 me.hp=None 不覆盖上一帧有效血量（hp={sf['state']['me'].get('hp')}）")
        # 手动编辑锁定 card_id：后续单帧高置信波动仍保持手动给定卡
        so = tm.apply_override({"me": {"board": [
            {"slot": 0, "card": 10304120, "kind": "unit", "atk": 5, "hp": 3, "max_hp": 3,
             "can_attack": True, "leader_attack": True, "center": [0.52, 0.5]}]}})
        som = tm.apply_parsed({"turn": 3, "my_turn": True,
                               "me": {"max_pp": 3, "pp": 0, "hp": 19, "evo": 1,
                                      "board": [_u(10131120, 2, 2, cx=0.52, conf=0.99, evo=True)]},
                               "opp": {"hp": 20, "class_id": 3}})
        bsm = som["state"]["me"]["board"][0]
        check(int(bsm.get("card") or 0) == 10304120 and bsm.get("card_locked") is True,
              f"⑤ 手动编辑后槽位锁定 card_id=10304120（单帧波动不覆盖，实际={bsm.get('card')}）")

        # 攻击兜底：对手掉血且我方仅余唯一可执行实体（视觉光环未变化）→ 自动递增 attacks_used
        ta = LiveTracker()
        ta.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
        ta.apply_parsed({"turn": 1, "my_turn": False,
                         "me": {"max_pp": 1, "pp": 0, "board": []}, "opp": {"hp": 20, "class_id": 3}})
        ta.apply_parsed({"turn": 2, "my_turn": True,
                         "me": {"max_pp": 2, "pp": 2, "hp": 20,
                                "board": [_u(10161120, 2, 3, cx=0.50)]},
                         "opp": {"hp": 20, "class_id": 3}})
        st3 = ta.apply_parsed({"turn": 3, "my_turn": True,
                               "me": {"max_pp": 3, "pp": 3, "hp": 20,
                                      "board": [_u(10161120, 2, 3, cx=0.50)]},
                               "opp": {"hp": 20, "class_id": 3}})
        check(st3["state"]["me"]["board"][0].get("can_attack") is True,
              "⑤ 攻击兜底前置：T3 唯一随从可攻")
        satk = ta.apply_parsed({"turn": 3, "my_turn": True,
                                "me": {"max_pp": 3, "pp": 3, "hp": 20,
                                       "board": [_u(10161120, 2, 3, cx=0.50)]},
                                "opp": {"hp": 18, "class_id": 3}})
        batk = satk["state"]["me"]["board"][0]
        check(batk.get("can_attack") is False and batk.get("attack_reason") == "used_up"
              and any(e["type"] == "ATTACK" for e in satk["event_log"]),
              f"⑤ 对手掉血+唯一可执行实体：自动递增 attacks_used → 本回合耗尽（reason={batk.get('attack_reason')}, 事件={[e['type'] for e in satk['event_log']]}）")

        # 满费（10 PP）pp 由低恢复至 max_pp 触发 TURN_START
        tp = LiveTracker()
        tp.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
        tp.apply_parsed({"turn": 10, "my_turn": True,
                         "me": {"max_pp": 10, "pp": 10, "hp": 20, "board": []},
                         "opp": {"hp": 20, "class_id": 3}})
        tp.apply_parsed({"turn": 10, "my_turn": True,
                         "me": {"max_pp": 10, "pp": 3, "hp": 20, "board": []},
                         "opp": {"hp": 20, "class_id": 3}})
        n_ts0 = sum(1 for e in tp.event_log if e["type"] == "TURN_START")
        tp.apply_parsed({"turn": 10, "my_turn": True,
                         "me": {"max_pp": 10, "pp": 10, "hp": 20, "board": []},
                         "opp": {"hp": 20, "class_id": 3}})
        n_ts1 = sum(1 for e in tp.event_log if e["type"] == "TURN_START")
        check(n_ts1 == n_ts0 + 1,
              f"⑤ 满费 10 PP 由低恢复至 max_pp 触发 TURN_START（TURN_START 事件 {n_ts0}→{n_ts1}）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑤ tracker 槽位追踪回归异常：{exc}")

    # ---------- ⑥ /api/capture/mumu/status 200 与只读资产/环境零变更 ----------
    try:
        import server
        from fastapi.testclient import TestClient
        client = TestClient(server.app)
        r = client.get("/api/capture/mumu/status")
        j = r.json() if r.status_code == 200 else {}
        check(r.status_code == 200 and j.get("ok") is True and isinstance(j.get("resolution"), list)
              and "backend" in j,
              f"GET /api/capture/mumu/status → 200（available={j.get('available')}, backend={j.get('backend')}, resolution={j.get('resolution')}）")
        tv = str(torch.__version__)
        assets = os.path.join(os.path.dirname(LIVE_DIR), "模拟前端素材")
        a1 = _snapshot_dir(assets)
        time.sleep(0.05)
        a2 = _snapshot_dir(assets)
        v6_ok = True if v6_before is None else (snapshot_v6() == v6_before)
        check(tv == "2.9.1+cu128" and a1 == a2 and len(a1) >= 1985 and v6_ok,
              f"环境/只读资产零变更：torch={tv}、模拟前端素材 {len(a1)} 文件一致、svwb-v6/ 快照一致={v6_ok}")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑥ 本地帧采集状态/只读资产回归异常：{exc}")

    # ---------- ⑦ 实机样本回归：白大理石场地（samples/示例1.png） ----------
    try:
        rw_s1, _b_s1, _m_s1 = pipe.parse_frame(_frame_rgb("示例1"), use_cache=False)
        me1, opp1 = rw_s1.get("me") or {}, rw_s1.get("opp") or {}
        me_b1 = me1.get("board") or []
        opp_b1 = opp1.get("board") or []
        am1 = opp_b1[0] if len(opp_b1) == 1 else {}
        am_name = ""
        for alt in (am1.get("alternatives") or []):
            if int(alt.get("card_id") or 0) == int(am1.get("card") or 0):
                am_name = str(alt.get("name") or "")
                break
        exp_hand1 = [10962120, 11062110, 10864120, 11001110, 11062110]
        exp_cost1 = [1, 3, 5, 2, 3]
        hud_ok1 = (
            me1.get("hp") == 20 and opp1.get("hp") == 20
            and me1.get("pp") == 1 and me1.get("max_pp") == 1
            and opp1.get("pp") == 0 and opp1.get("max_pp") == 1
            and (me1.get("hand_count"), me1.get("deck_count"), me1.get("graveyard_count")) == (5, 35, 0)
            and (opp1.get("hand_count"), opp1.get("deck_count"), opp1.get("graveyard_count")) == (4, 35, 0)
        )
        board_ok1 = (
            me_b1 == [] and len(opp_b1) == 1
            and am1.get("kind") == "amulet" and int(am1.get("card") or 0) == 10161210
            and am_name == "祥和的教会" and am1.get("countdown") == 3
        )
        hand_ok1 = list(me1.get("hand") or []) == exp_hand1 and list(me1.get("hand_costs") or []) == exp_cost1
        check(rw_s1.get("phase") == "battle" and hud_ok1 and board_ok1 and hand_ok1,
              f"⑦ 实机样本 示例1.png（白大理石）：me.board=[]、opp.board 仅护符 10161210 祥和的教会(cd=3)、"
              f"HUD 20/20HP PP 1/1&0/1 5/35/0&4/35/0、手牌 5/5 准确（{len(me1.get('hand') or [])} 张）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑦ 实机样本 示例1.png 白大理石回归异常：{exc}")

    # ---------- ⑧ 实机样本回归：绿草地+黄沙固定场地（samples/示例二.png） ----------
    try:
        rw_s2, _b_s2, _m_s2 = pipe.parse_frame(_frame_rgb("示例二"), use_cache=False)
        me2, opp2 = rw_s2.get("me") or {}, rw_s2.get("opp") or {}
        me_b2 = me2.get("board") or []
        opp_b2 = opp2.get("board") or []
        u2 = me_b2[0] if len(me_b2) == 1 else {}
        u2_name = ""
        for alt in (u2.get("alternatives") or []):
            if int(alt.get("card_id") or 0) == int(u2.get("card") or 0):
                u2_name = str(alt.get("name") or "")
                break
        hud_ok2 = (
            (me2.get("hand_count"), me2.get("deck_count"), me2.get("graveyard_count")) == (7, 33, 0)
            and (opp2.get("hand_count"), opp2.get("deck_count"), opp2.get("graveyard_count")) == (6, 31, 3)
            and me2.get("hp") == 20 and opp2.get("hp") == 20
        )
        board_ok2 = (
            len(me_b2) == 1 and u2.get("kind") == "unit" and int(u2.get("card") or 0) == 10861110
            and u2_name == "图书室的魔女·莉莉尤姆"
            and u2.get("atk") == 2 and u2.get("hp") == 1 and opp_b2 == []
        )
        hand_ids2 = list(me2.get("hand") or [])
        hand_ok2 = len(hand_ids2) == 7 and len(list(me2.get("hand_costs") or [])) == 7
        check(rw_s2.get("phase") == "battle" and hud_ok2 and board_ok2 and hand_ok2,
              f"⑧ 实机样本 示例二.png（绿草地）：me.board 仅 2/1 图书室的魔女·莉莉尤姆(10861110)、opp.board=[]、"
              f"HUD 我方 7/33/0 & 对手 6/31/3、手牌检出 {len(hand_ids2)}/7 张")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑧ 实机样本 示例二.png 绿草地回归异常：{exc}")

    # ---------- ⑨ variant_type / is_evolved 透传（samples/初期回合.png 进化随从） ----------
    try:
        from vision_v3.pipeline_v3 import FrameDebouncerV3, VisionPipelineV3 as _VP3
        s_init = os.path.join(LIVE_DIR, "samples", "初期回合.png")
        arr_init = np.fromfile(s_init, dtype=np.uint8)
        rgb_init = np.ascontiguousarray(cv2.cvtColor(cv2.imdecode(arr_init, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        rw_ev, _b_ev, _m_ev = pipe.parse_frame(rgb_init, opp_class_id=3, use_cache=False)
        ev_units = [x for x in ((rw_ev.get("opp") or {}).get("board") or []) + ((rw_ev.get("me") or {}).get("board") or [])
                    if x.get("kind") == "unit"]
        evo_hits = [x for x in ev_units if x.get("variant_type") == "evo"]
        base_hits = [x for x in ev_units if x.get("variant_type") == "base"]
        evo_propagated = (
            len(evo_hits) >= 1 and all(x.get("is_evolved") is True for x in evo_hits)
            and len(base_hits) >= 1 and all(x.get("is_evolved") is False for x in base_hits)
        )
        check(evo_propagated,
              f"⑨ VisionPipelineV3 透传进化字段：初期回合.png evo 随从 {[(x.get('card'), x.get('variant_type'), x.get('is_evolved')) for x in evo_hits]} / "
              f"base {[(x.get('card'), x.get('variant_type'), x.get('is_evolved')) for x in base_hits]}")

        # ---------- ⑩ FrameDebouncerV3：hand_compact 透传 + guarded 变更触发提交 ----------
        deb = FrameDebouncerV3()
        raw_a = {"phase": "battle", "turn": 2, "my_turn": True,
                 "me": {"pp": 2, "max_pp": 2, "hp": 20,
                        "hand": [10161120, 10864120], "hand_confidence": [0.9, 0.9],
                        "hand_alternatives": [[], []], "hand_ocr": ["", ""], "hand_costs": [2, 4],
                        "hand_compact": True, "hand_d_med": 25.0,
                        "board": [{"slot": 0, "card": 10161120, "kind": "unit", "atk": 2, "hp": 2,
                                   "evolved": False, "super_evolved": False, "guarded": False}]},
                 "opp": {"board": []}}
        raw_b = json.loads(json.dumps(raw_a))
        raw_b["me"]["board"][0]["guarded"] = True
        deb.reset()
        st1, cm1, pd1 = deb.update(raw_a)
        st1b, cm1b, pd1b = deb.update(raw_a)
        compact_ok = (cm1 and not pd1 and st1["me"].get("hand_compact") is True
                      and st1["me"].get("hand_d_med") == 25.0
                      and not cm1b and not pd1b)
        guard_sig_diff = FrameDebouncerV3.signature(raw_a) != FrameDebouncerV3.signature(raw_b)
        g1 = deb.update(raw_b)
        g2 = deb.update(raw_b)
        guard_ok = (guard_sig_diff and g1[1] is False and g1[2] is True and g2[1] is True
                    and bool(g2[0]["me"]["board"][0].get("guarded")) is True
                    and deb.stable_raw["me"].get("hand_compact") is True
                    and deb.stable_raw["me"].get("hand_d_med") == 25.0)
        check(compact_ok and guard_ok,
              f"⑩ FrameDebouncerV3：me.hand_compact={st1['me'].get('hand_compact')} / hand_d_med={st1['me'].get('hand_d_med')} 首次提交透传；"
              f"guarded 变更签名差异={guard_sig_diff}，防抖后提交={g2[1]}，最终 guarded={g2[0]['me']['board'][0].get('guarded')}，"
              f"stable 仍保持 hand_compact={deb.stable_raw['me'].get('hand_compact')}")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑨/⑩ 进化字段透传/防抖器 V3 回归异常：{exc}")

    # ---------- ⑪ POST /api/vision/frame 上传宽屏卡组.png → non_battle（不进防抖/不改状态） ----------
    try:
        import server as _srv
        from fastapi.testclient import TestClient as _TC
        from vision_v3.pipeline_v3 import FrameDebouncerV3 as _FD3
        _old_globals = (_srv.VISION_ENGINE, _srv._PIPELINE, _srv._DEBOUNCER, _srv._TRACKER,
                        dict(_srv._LAST_FRAME), _srv._LAST_PARSED)
        try:
            _tmp_tr = LiveTracker()
            _tmp_tr.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
            _rev_before = _tmp_tr.revision
            _srv.VISION_ENGINE = "v3"
            _srv._PIPELINE = pipe
            _srv._DEBOUNCER = _FD3()
            _srv._TRACKER = _tmp_tr
            _client = _TC(_srv.app)
            _wp = os.path.join(LIVE_DIR, "samples", "宽屏卡组.png")
            with open(_wp, "rb") as _f:
                _resp = _client.post("/api/vision/frame", files={"file": ("宽屏卡组.png", _f, "image/png")})
            _j = _resp.json() if _resp.status_code == 200 else {}
            _ok_nb = (
                _resp.status_code == 200 and _j.get("phase") == "non_battle"
                and _j.get("ok") is True and _j.get("accepted") is False
                and _j.get("pending_change") is False and _j.get("merged") is False
                and _tmp_tr.revision == _rev_before
                and _srv._DEBOUNCER.accepted == 0 and _srv._DEBOUNCER.rejected == 0
            )
        finally:
            (_srv.VISION_ENGINE, _srv._PIPELINE, _srv._DEBOUNCER, _srv._TRACKER,
             _srv._LAST_FRAME, _srv._LAST_PARSED) = _old_globals
        check(_ok_nb,
              f"⑪ POST /api/vision/frame 上传宽屏卡组.png → 200 phase={_j.get('phase')} accepted={_j.get('accepted')} "
              f"pending={_j.get('pending_change')} merged={_j.get('merged')}（不进防抖器/不改对局状态）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑪ /api/vision/frame non_battle 回归异常：{exc}")

    # ---------- ⑫ board_segmenter._estimate_board_bg：box_n xyxy 修复后 终盘.png 我方 bg_edge 正常 ----------
    try:
        from vision_v3 import board_segmenter as _bs
        _end_rgb = _frame_rgb("终盘")
        _end_clean, _end_ctx = prepare_canvas(_end_rgb)
        _end_me_units = _bs.segment_side(_end_clean, _end_ctx, "me", True)
        _end_bg = _bs._estimate_board_bg(_end_clean, _end_ctx, "me", _end_me_units)
        _bg_edge = float(_end_bg.get("edge", 999.0))
        check(len(_end_me_units) == 3 and _bg_edge < 45.0,
              f"⑫ board_segmenter._estimate_board_bg 终盘.png 我方排：3 随从 box_n xyxy 正确避让，bg_edge={_bg_edge} < 45（背景 lab={_end_bg.get('lab')}）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑫ board_segmenter 背景估计回归异常：{exc}")

    # ---------- ⑬ pipeline_v3 crop_norm / 兼容耗时字段 + 最右侧 PP 区变化不误命中静止缓存 ----------
    try:
        _wid_rgb = _frame_rgb("宽屏对战界面")
        _rw_wid, _bx_wid, _mt_wid = pipe.parse_frame(_wid_rgb, opp_class_id=3, use_cache=False)
        _cl_wid, _ctx_wid = prepare_canvas(_wid_rgb)
        _H0w, _W0w = _wid_rgb.shape[:2]
        _exp_crop = [
            _ctx_wid.border_px[0] / float(_W0w),
            (_ctx_wid.title_bar_px + _ctx_wid.border_px[1]) / float(_H0w),
            _ctx_wid.W / float(_W0w),
            _ctx_wid.H / float(_H0w),
        ]
        _crop = _mt_wid.get("crop_norm")
        _crop_ok = (isinstance(_crop, list) and len(_crop) == 4
                    and all(abs(float(_crop[i]) - _exp_crop[i]) < 1e-4 for i in range(4)))
        _tm_w = _mt_wid.get("timing_ms") or {}
        _ocr_exp = round(float(_tm_w.get("hud", 0.0)) + float(_tm_w.get("hand", 0.0)) + float(_tm_w.get("board", 0.0)), 2)
        _match_exp = round(float(_tm_w.get("match_a", 0.0)), 2)
        _top_timing_ok = (
            "ocr_ms" in _mt_wid and "match_ms" in _mt_wid
            and abs(float(_mt_wid.get("ocr_ms", -1)) - _ocr_exp) < 0.02
            and abs(float(_mt_wid.get("match_ms", -1)) - _match_exp) < 0.02
        )
        # 仅改最右侧 7.5%（PP 数值/回合钮区），缩略图区域 r1/r2 必须覆盖 0:160 才能检出变化
        _thumbs_a, _ = VisionPipelineV3._region_thumbs(_wid_rgb)
        _mod_rgb = _wid_rgb.copy()
        _hm, _wm = _mod_rgb.shape[:2]
        _xa, _ya, _yb = int(_wm * 0.94), int(_hm * 0.20), int(_hm * 0.80)
        _mod_rgb[_ya:_yb, _xa:_wm] = (255 - _mod_rgb[_ya:_yb, _xa:_wm]).astype(np.uint8)
        _thumbs_b, _ = VisionPipelineV3._region_thumbs(_mod_rgb)
        _same_right = VisionPipelineV3._thumbs_same(_thumbs_a, _thumbs_b)
        check(_crop_ok and _top_timing_ok and (_same_right is False),
              f"⑬ pipeline meta.crop_norm={_crop} 对齐原图裁剪；顶层 ocr_ms={_mt_wid.get('ocr_ms')}/match_ms={_mt_wid.get('match_ms')}；"
              f"最右侧 PP 区像素变化后 _thumbs_same={_same_right}（不误命中缓存）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑬ crop_norm / 最右侧 PP 缩略图缓存回归异常：{exc}")

    # ---------- ⑭ tracker guarded / 减费 hand_costs→hand_info 透传 + advisor.build_live_spec ----------
    try:
        _tq = LiveTracker()
        _tq.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
        _cost_cid = next(int(c) for c in deck40
                         if int((advisor.CARD_META.get(int(c)) or {}).get("cost", 0)) >= 2)
        _base_cost = int(advisor.CARD_META[_cost_cid]["cost"])
        _red_cost = _base_cost - 1
        _unit_cid = 10161120
        _sq = _tq.apply_parsed({
            "turn": 2, "my_turn": True,
            "me": {"max_pp": 4, "pp": 4, "hp": 20,
                   "hand": [_cost_cid], "hand_confidence": [0.95],
                   "hand_costs": [_red_cost], "hand_compact": False,
                   "board": [{"slot": 0, "card": _unit_cid, "kind": "unit", "atk": 2, "hp": 2, "max_hp": 2,
                              "evolved": False, "super_evolved": False, "guarded": True,
                              "center": [0.5, 0.5], "confidence": 0.95, "score": 0.95}]},
            "opp": {"hp": 20, "class_id": 3, "board": []},
        })
        _stq = _sq["state"]
        _bq = (_stq["me"].get("board") or [{}])[0]
        _hiq = _stq["me"].get("hand_info") or []
        _specq, _sumq = advisor.build_live_spec(_stq)
        _spec_hiq = ((_specq.get("me") or {}).get("hand_info") or [{}])[0]
        _guard_ok = bool(_bq.get("guarded")) is True
        _hand_cost_ok = (len(_hiq) == 1 and int(_hiq[0].get("cost", -1)) == _red_cost
                         and len(_spec_hiq) >= 1 and int(_spec_hiq.get("cost", -1)) == _red_cost)
        # 低置信收起态应回落卡表基础费用
        _sq_low = _tq.apply_parsed({"me": {"hand": [_cost_cid], "hand_confidence": [0.35],
                                           "hand_costs": [0], "hand_compact": True}})
        _low_cost = int(((_sq_low["state"]["me"].get("hand_info") or [{}])[0]).get("cost", -1))
        # 缺失实时费用应回落卡表基础费用
        _sq_none = _tq.apply_parsed({"me": {"hand": [_cost_cid], "hand_confidence": [0.95],
                                            "hand_costs": [None], "hand_compact": False}})
        _none_cost = int(((_sq_none["state"]["me"].get("hand_info") or [{}])[0]).get("cost", -1))
        # 手动修正不含 guarded 时保留已有 guarded 字段
        _ovq = _tq.apply_override({"me": {"board": [
            {"slot": 0, "card": _unit_cid, "kind": "unit", "atk": 2, "hp": 2, "max_hp": 2}]}})
        _ov_guard = bool(((_ovq["state"]["me"].get("board") or [{}])[0]).get("guarded"))
        check(_guard_ok and _hand_cost_ok and _low_cost == _base_cost
              and _none_cost == _base_cost and _ov_guard,
              f"⑭ tracker guarded={_bq.get('guarded')} 透传；减费 hand_costs={_red_cost}(基础 {_base_cost}) → hand_info={_hiq} → LiveSpec={_spec_hiq}；"
              f"低置信收起态回落={_low_cost}、缺失回落={_none_cost}、override 保留 guarded={_ov_guard}")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑭ tracker guarded/hand_info 回归异常：{exc}")

    # ---------- ⑮ static/app.js 前端联动修复静态校验 ----------
    try:
        _js_path = os.path.join(LIVE_DIR, "static", "app.js")
        with open(_js_path, "r", encoding="utf-8") as _jf:
            _js_src = _jf.read()
        _i_tp = _js_src.find("function togglePause")
        _i_st = _js_src.find("function stopTimer", _i_tp + 1)
        _tp_body = _js_src[_i_tp:_i_st] if (_i_tp >= 0 and _i_st > _i_tp) else ""
        _js_toggle_ok = (bool(_tp_body) and "APP.paused = !APP.paused" in _tp_body
                         and "APP.paused = false" not in _tp_body
                         and "APP.capturing = true" not in _tp_body)
        _js_nonbattle_ok = ('res.phase === "non_battle"' in _js_src
                            and '当前为非战斗画面' in _js_src)
        _js_timing_ok = ("fm.timing_ms" in _js_src and "formatVisionTiming(fm)" in _js_src
                         and "ocr_ms" in _js_src and "match_ms" in _js_src)
        _js_picker_ok = ('(pk.kind === "hand" || pk.kind === "deck") && c.is_token' not in _js_src
                         and _js_src.count('pk.kind === "deck" && c.is_token') >= 4)
        check(_js_toggle_ok and _js_nonbattle_ok and _js_timing_ok and _js_picker_ok,
              f"⑮ static/app.js：togglePause 不再写死覆盖暂停={_js_toggle_ok}、non_battle 提示={_js_nonbattle_ok}、"
              f"timing_ms 展示={_js_timing_ok}、手牌可搜索衍生物={_js_picker_ok}")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑮ static/app.js 静态回归异常：{exc}")

    # ---------- ⑯ 右侧牌库/草坪假球过滤 + 低分硬拒识/按 HUD 手牌数裁剪 ----------
    try:
        from vision_v3 import hand_parser as _hp16
        from vision_v3 import board_segmenter as _bs16
        _rgb16 = _frame_rgb("mumu_170_hand8")
        _clean16, _ctx16 = prepare_canvas(_rgb16)
        _anc16_base, _dmed16 = _hp16.detect_cost_orbs(_clean16, _ctx16, 8)
        _mod16 = _clean16.copy()
        _sw16, _sh16 = _ctx16.sw, _ctx16.sh

        def _fake_orb16(cx_n, gy_n, with_digit):
            _x = int(cx_n * _sw16); _y = int(gy_n * _sh16)
            _rx = int(max(18, _dmed16 * 0.42)); _ry = int(max(16, _dmed16 * 0.36))
            cv2.ellipse(_mod16, (_x, _y), (_rx, _ry), 0, 0, 360, (70, 170, 55), -1)
            cv2.ellipse(_mod16, (_x, _y), (int(_rx * 0.6), int(_ry * 0.6)), 0, 0, 360, (24, 55, 28), -1)
            if with_digit:
                cv2.putText(_mod16, "1", (_x - int(_rx * 0.12), _y + int(_ry * 0.35)),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (250, 252, 240), 3, cv2.LINE_AA)

        _fake_orb16(0.80, 0.82, False)
        _fake_orb16(0.93, 0.82, True)  # 牌库/草坪区假球（甚至带中心亮白数字）也必须被牌库区过滤
        _anc16, _ = _hp16.detect_cost_orbs(_mod16, _ctx16, 8)
        _max_gx16 = max((float(a["gx"]) / _sw16 for a in _anc16), default=0.0)
        _hand16 = _hp16.parse_hand(_mod16, _ctx16, hud={"me": {"hand_count": 8}},
                                   class_id=6, use_ocr=False)
        _scores16 = [float(s.get("score") or 0.0) for s in _hand16.get("slots") or []]
        _raw_slots16 = [
            {"index": 0, "score": 0.12, "topk": [{"visual_norm": 0.0, "name_norm": 0.12}]},
            {"index": 1, "score": 0.90, "topk": [{"visual_norm": 0.6, "name_norm": 0.6}]},
            {"index": 2, "score": 0.85, "topk": [{"visual_norm": 0.5, "name_norm": 0.5}]},
            {"index": 3, "score": 0.35, "topk": [{"visual_norm": 0.2, "name_norm": 0.3}]},
        ]
        _kept16 = _hp16.filter_hand_slots(_raw_slots16, 2)
        _kept_scores16 = [float(s["score"]) for s in _kept16]
        _base_n16 = len(_anc16_base)
        check(_base_n16 == 8 and _hand16.get("n") == 8 and len(_hand16.get("slots") or []) == 8
              and all(sc >= 0.22 for sc in _scores16) and _max_gx16 <= 0.885
              and _kept_scores16 == [0.9, 0.85],
              f"⑯ 展开态手牌 mumu_170_hand8 右下注入绿草/卡背假球(含亮白数字)后：真实手牌保持 "
              f"{_hand16.get('n')}/8、槽位最低分 {min(_scores16) if _scores16 else 0:.2f}>=0.22、"
              f"最右锚点 gx_n={_max_gx16:.3f}<=0.885；filter_hand_slots 硬拒识+按 HUD 裁剪后保留 {_kept_scores16}")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑯ 右侧牌库假球过滤/低分裁剪回归异常：{exc}")

    # ---------- ⑰ 亮绿字 8/8 + 守护盾随从硬锚定（红盾/蓝剑数字填实）回归 ----------
    try:
        from vision_v3 import board_segmenter as _bs17
        _rgb17 = _frame_rgb("超进化回合")
        _clean17, _ctx17 = prepare_canvas(_rgb17)
        _mod17 = _clean17.copy()
        _sw17, _sh17 = _ctx17.sw, _ctx17.sh
        _row17 = _bs17.GEO["row_ry"]["me"] * _sh17
        _rx17 = 0.5 + _bs17.GEO["unit_off"]["normal"]["cx"]
        _ax17 = _rx17 - _bs17.GEO["unit_off"]["normal"]["atk_dx"]
        _sx17 = int(round(_rx17 * _sw17)); _axp17 = int(round(_ax17 * _sw17)); _sy17 = int(round(_row17))
        for _px17, _py17, _hw17, _hh17 in (
                (_sx17, _sy17, int(0.036 * _sw17), int(0.055 * _sh17)),
                (_axp17, _sy17, int(0.033 * _sw17), int(0.055 * _sh17))):
            _mod17[_py17 - _hh17:_py17 + _hh17, _px17 - _hw17:_px17 + _hw17] = (48, 42, 38)
        # 亮黄绿守护盾光晕 + 空心正红环 + 粗体亮绿 8/8（绿字覆盖盾与剑近半面积）
        cv2.ellipse(_mod17, (_sx17, _sy17), (42, 38), 0, 0, 360, (165, 255, 45), 8)
        cv2.ellipse(_mod17, (_sx17, _sy17), (33, 30), 0, 0, 360, (225, 22, 35), 9)
        cv2.putText(_mod17, "8/8", (_sx17 - 31, _sy17 + 14), cv2.FONT_HERSHEY_DUPLEX,
                    1.15, (115, 255, 45), 7, cv2.LINE_AA)
        cv2.ellipse(_mod17, (_axp17, _sy17), (40, 34), 0, 0, 360, (150, 255, 45), 8)
        cv2.ellipse(_mod17, (_axp17, _sy17), (32, 27), 0, 0, 360, (35, 120, 235), 6)
        cv2.putText(_mod17, "8", (_axp17 - 13, _sy17 + 14), cv2.FONT_HERSHEY_DUPLEX,
                    1.2, (115, 255, 45), 7, cv2.LINE_AA)
        _sh17 = _bs17.detect_hp_shields(_mod17, _ctx17, "me")
        _bl17 = _bs17._blue_atk_blobs(_mod17, _ctx17, "me")
        _hit_sh17 = [a for a in _sh17 if abs(float(a["rx"]) - 0.539) < 0.025 and float(a.get("fill") or 0) >= 0.45]
        _hit_bl17 = [a for a in _bl17 if abs(float(a["ax"]) - 0.463) < 0.03]
        _slots17 = _bs17.segment_side(_mod17, _ctx17, "me", True)
        _u17 = [s for s in _slots17 if abs(float(s.get("cx_n", -1)) - 0.5) < 0.03]
        check(bool(_hit_sh17) and bool(_hit_bl17)
              and len(_u17) == 1 and _u17[0].get("kind") == "unit"
              and not any(s.get("kind") == "amulet" and abs(float(s.get("cx_n", -1)) - 0.5) < 0.05
                          for s in _slots17),
              f"⑰ 亮绿字 8/8 + 守护盾随从：红盾填实检出 rx={_hit_sh17[0]['rx']:.3f} fill={_hit_sh17[0].get('fill'):.2f}"
              f" / 蓝剑 ax={_hit_bl17[0]['ax']:.3f}；segment_side 槽位 .5 判为 {_u17[0].get('kind') if _u17 else None}，未被误送护符池")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑰ 绿字 Buff 8/8 随从硬锚定回归异常：{exc}")

    # ---------- ⑱ 左右青绿可攻随从夹击中间亮黄仅解场随从 + tracker 不误升权 ----------
    try:
        from vision_v3 import board_segmenter as _bs18
        _clean18, _ctx18 = prepare_canvas(np.full((1072,1918,3), (70, 72, 78), np.uint8))
        _sw18 = _ctx18.sw
        _y1_18 = _bs18.GEO["row_ry"]["me"] + _bs18.GEO["unit_bottom_dy"]

        def _box18(cx_n):
            return _bs18._box_from_cx(cx_n, _y1_18, _bs18.GEO["slot_w"], _bs18.GEO["slot_h"])

        def _hsv_rgb18(h_, s_, v_):
            _arr = np.uint8([[[h_, s_, v_]]])
            return tuple(int(x) for x in cv2.cvtColor(_arr, cv2.COLOR_HSV2RGB)[0, 0])

        _teal18 = _hsv_rgb18(86, 200, 235)
        _yel18 = _hsv_rgb18(30, 200, 250)
        _vis18 = _clean18.copy()
        for _cx18, _col18 in ((0.36, _teal18), (0.5, _yel18), (0.64, _teal18)):
            _px18 = _bs18._norm_box_to_px(_box18(_cx18), _ctx18, _vis18)
            _x0_18, _y0_18, _x1_18, _y1p_18 = [int(round(v)) for v in _px18]
            cv2.rectangle(_vis18, (_x0_18, _y0_18), (_x1_18, _y1p_18), _col18, max(4, int(0.06 * _sw18)))
        _au_mid18 = _bs18.unit_attack_aura(_vis18, _ctx18, _box18(0.5), my_turn=True)
        _au_l18 = _bs18.unit_attack_aura(_vis18, _ctx18, _box18(0.36), my_turn=True)
        _au_r18 = _bs18.unit_attack_aura(_vis18, _ctx18, _box18(0.64), my_turn=True)
        _t18 = LiveTracker()
        _t18.reset("arena_bishop_13", opp_class_id=3, first=0, model_id="v8_lapin_s2")
        _unit18 = {"slot": 0, "card": 10161120, "kind": "unit", "atk": 3, "hp": 3, "max_hp": 3,
                   "evolved": False, "super_evolved": False, "guarded": False,
                   "center": [0.5, 0.5], "confidence": 0.95, "score": 0.95,
                   "vis_can_attack": True, "vis_leader_attack": True, "vis_rush_only": True}
        _r18a = _t18.apply_parsed({"turn": 5, "my_turn": True,
                                   "me": {"max_pp": 5, "pp": 5, "hp": 20, "board": [dict(_unit18)]},
                                   "opp": {"hp": 20, "class_id": 3, "board": []}})
        _b18a = _r18a["state"]["me"]["board"][0]
        _r18b = _t18.apply_parsed({"turn": 5, "my_turn": True,
                                   "me": {"max_pp": 5, "pp": 5, "hp": 20, "board": [dict(_unit18)]},
                                   "opp": {"hp": 20, "class_id": 3, "board": []}})
        _b18b = _r18b["state"]["me"]["board"][0]
        check(_au_mid18.get("can_attack") is True and _au_mid18.get("leader_attack") is False
              and _au_mid18.get("rush_only_aura") is True
              and float(_au_mid18.get("yellow_ring") or 0) >= 0.06
              and float(_au_mid18.get("yellow_ring") or 0) > float(_au_mid18.get("teal_ring") or 0) * 1.35
              and _au_l18.get("leader_attack") is True and _au_r18.get("leader_attack") is True
              and _b18a.get("can_attack") is True and _b18a.get("leader_attack") is False
              and _b18a.get("attack_reason") == "vision_rush_only"
              and _b18b.get("can_attack") is True and _b18b.get("leader_attack") is False
              and _b18b.get("attack_reason") == "vision_rush_only",
              f"⑱ 左/右青绿夹击中间亮黄环：mid can={_au_mid18.get('can_attack')} leader={_au_mid18.get('leader_attack')} "
              f"rush_only={_au_mid18.get('rush_only_aura')} yellow={_au_mid18.get('yellow_ring')}/teal={_au_mid18.get('teal_ring')}；"
              f"两侧 leader={_au_l18.get('leader_attack')}/{_au_r18.get('leader_attack')}；tracker 两次均 leader=False reason={_b18b.get('attack_reason')}")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑱ 黄/青绿光环隔离 + tracker 不误升权回归异常：{exc}")

    # ---------- ⑲ 绿草黄沙棋盘 + 橙色火焰护符召回（示例二对照） ----------
    try:
        from vision_v3 import board_segmenter as _bs19
        from vision.card_index import CardIndex as _CI19
        _rgb19 = _frame_rgb("示例二")
        _clean19, _ctx19 = prepare_canvas(_rgb19)
        _box19 = _bs19._box_from_cx(0.5, _bs19.GEO["row_ry"]["opp"] + _bs19.GEO["unit_bottom_dy"],
                                    _bs19.GEO["slot_w"], _bs19.GEO["slot_h"])
        _px19 = _bs19._norm_box_to_px(_box19, _ctx19, _clean19)
        _x0_19, _y0_19, _x1_19, _y1_19 = [int(round(v)) for v in _px19]
        _art19 = _CI19().get_art_crop(10031210)  # 魔女的炼金炉
        _mod19 = _clean19.copy()
        if _art19 is not None:
            _mod19[_y0_19:_y1_19, _x0_19:_x1_19] = cv2.resize(_art19, (_x1_19 - _x0_19, _y1_19 - _y0_19))
            cv2.rectangle(_mod19, (_x0_19 + 3, _y0_19 + 3), (_x1_19 - 3, _y1_19 - 3),
                          (255, 170, 35), max(4, int(0.006 * _ctx19.sw)))
            cv2.putText(_mod19, "1", ((_x0_19 + _x1_19) // 2 - 8, _y0_19 + int((_y1_19 - _y0_19) * 0.28)),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 245, 210), 3, cv2.LINE_AA)
        _slots19 = _bs19.segment_side(_mod19, _ctx19, "opp", False)
        _empty19 = _bs19.segment_side(_clean19, _ctx19, "opp", False)
        _ok19 = (len(_slots19) == 1 and _slots19[0].get("kind") == "amulet"
                 and abs(float(_slots19[0].get("cx_n", -1)) - 0.5) < 0.05 and _empty19 == [])
        check(_ok19,
              f"⑲ 示例二绿草黄沙棋盘贴入魔女的炼金炉(10031210 卡画+橙焰金框)：opp 检出 "
              f"{[(s.get('kind'), round(float(s.get('cx_n', 0)), 2), s.get('countdown')) for s in _slots19]}；"
              f"空场对照={_empty19}（保持 []）")
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001
        check(False, f"⑲ 绿草黄沙棋盘橙色火焰护符召回回归异常：{exc}")
    return {"v3_ok": True}


def main():
    # 旧 ROI 合成帧用例（test_server / aspect_ratios / mulligan / speed / match_intro）验证的是 v1 契约：
# 它们用 v1 ROI 版式绘制的合成画面，因此在这套用例期间显式切回 v1 引擎；
# v2 的默认启用逻辑、防抖器与实机流水线由 test_vision_v2_kernel_regressions 单独校验（子进程检查默认值）。
    os.environ["SVWB_VISION_ENGINE"] = "v1"
    t0 = time.time()
    stats = {}
    v6_before = snapshot_v6()
    try:
        stats["card_index"] = test_card_index()
        stats["advisor"] = test_advisor()
        stats["server"] = test_server()
        stats["depths"] = test_depths()
        stats["lethal_flags"] = test_lethal_flags_regression()
        stats["editor"] = test_board_editor_no_crosstalk()
        stats["hand_priority"] = test_hand_priority_fuzzy_regression()
        stats["aspect_ratios"] = test_arbitrary_aspect_ratios()
        stats["deck_scan_apply"] = test_deck_scan_and_apply_api()
        stats["mulligan_domain_debounce"] = test_mulligan_and_domain_debounce()
        stats["speed_and_hand"] = test_speed_and_overlapping_hand()
        stats["match_intro"] = test_match_intro_and_class_sync()
        stats["vision_v2"] = test_vision_v2_kernel_regressions()
        stats["v2_bugfix_regressions"] = test_v2_live_assist_bugfix_regressions()
        stats["vision_v3"] = test_vision_v3_regressions(v6_before)
        stats["v6"] = test_v6_untouched(v6_before)
    except Exception as exc:  # noqa: BLE001
        FAIL.append(f"自检异常中断：{exc}")
        print("\n[FATAL] 自检中断：", exc, flush=True)
        traceback.print_exc()
    finally:
        tmp_frame = os.path.join(LIVE_DIR, "tests", "_smoke_synthetic_frame.png")
        if os.path.exists(tmp_frame):
            try:
                os.remove(tmp_frame)
            except OSError:
                pass
    passed = len(PASS); failed = len(FAIL)
    print("\n" + "=" * 60, flush=True)
    print(f"自检完成：PASS {passed} 项 / FAIL {failed} 项 / 总耗时 {time.time() - t0:.1f}s", flush=True)
    if failed:
        print("失败项：", FAIL, flush=True)
        sys.exit(1)
    ci = stats.get("card_index", {})
    print(f"卡面匹配：Top-1 {ci.get('top1')}/20 = {ci.get('accuracy')}% ｜ 批量耗时中位数 {ci.get('batch_ms_median')} ms（全部 {ci.get('batch_ms_all')}）", flush=True)
    bf = stats.get("v2_bugfix_regressions", {})
    if bf:
        print(f"实战修复回归：结晶护符池 {bf.get('r1_pool')} ｜ 手牌三路融合 Top-1={bf.get('r2_top')} ｜ 疾驰独角兔推荐 {bf.get('r4_steps')}", flush=True)
        print(f"事件日志流水示例：{' / '.join(bf.get('event_log_sample', [])[-6:])}", flush=True)
    print("全部自检通过 [PASS]", flush=True)


if __name__ == "__main__":
    main()
