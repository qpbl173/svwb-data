# -*- coding: utf-8 -*-
"""SVWB 实时打牌助手服务：FastAPI + Uvicorn，默认 127.0.0.1:8041（绝不占用 svwb-v6 的 8001）。"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import io
import json
import mimetypes
import os
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

LIVE_DIR = os.path.dirname(os.path.abspath(__file__))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

import advisor
from advisor import AdvisorError
from tracker import LiveTracker
from vision import roi_config as roi
from vision.deck_scanner import DeckScanner
from vision.pipeline import FrameDebouncer, VisionPipeline

# ---------------------------------------------------------------------------
# 视觉引擎切换（SVWB_VISION_ENGINE：默认 "v3"；设为 "v2" / "v1" 可切回旧引擎对比）
#   v3 需要 vision_v3/cache/dinov2_dense_v1.pt 存在；缺失时自动回退 v2（需 YOLO+CRNN）→ v1。
# ---------------------------------------------------------------------------
VISION_ENGINE_ENV = str(os.environ.get("SVWB_VISION_ENGINE", "v3") or "v3").strip().lower()


def _v3_weights_ready() -> bool:
    return os.path.exists(os.path.join(LIVE_DIR, "vision_v3", "cache", "dinov2_dense_v1.pt"))


def _v2_weights_ready() -> bool:
    return (
        os.path.exists(os.path.join(LIVE_DIR, "models_v2", "svwb_yolo.pt"))
        and os.path.exists(os.path.join(LIVE_DIR, "models_v2", "digit_crnn.pt"))
    )


def _resolve_vision_engine() -> str:
    if VISION_ENGINE_ENV in ("v1", "1", "old"):
        return "v1"
    if VISION_ENGINE_ENV in ("v2", "2"):
        return "v2" if _v2_weights_ready() else "v1"
    # 默认 v3（显式 v3 或未设置）
    if _v3_weights_ready():
        try:
            import vision_v3.pipeline_v3  # noqa: F401
            return "v3"
        except Exception:  # noqa: BLE001
            pass
    if _v2_weights_ready():
        return "v2"
    return "v1"


VISION_ENGINE = _resolve_vision_engine()
if VISION_ENGINE == "v3":
    from vision_v3.pipeline_v3 import FrameDebouncerV3 as _V2Debouncer
    _V2Pipeline = None
elif VISION_ENGINE == "v2":
    from vision_v2.pipeline_v2 import FrameDebouncerV2 as _V2Debouncer, VisionPipelineV2 as _V2Pipeline
else:
    _V2Debouncer = None
    _V2Pipeline = None

STATIC_DIR = os.path.join(LIVE_DIR, "static")
DEFAULT_PORT = 8041

app = FastAPI(title="SVWB 实时打牌助手", version="1.0.0", description="独立中文实时采集与打牌辅助系统")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# 全局状态（单会话；所有写操作串行）
# ---------------------------------------------------------------------------
_LOCK = threading.RLock()
_TRACKER = LiveTracker()
_DEBOUNCER = _V2Debouncer() if VISION_ENGINE in ("v2", "v3") and _V2Debouncer is not None else FrameDebouncer()
_PIPELINE: Optional[Any] = None
_PIPELINE_ERROR: Optional[str] = None
_LAST_FRAME: Dict[str, Any] = {}
_MUMU_LAST_RGB: Optional[np.ndarray] = None
_MUMU_LAST_AT: float = 0.0
_MUMU_LAST_BACKEND: str = ""
_MUMU_LOCK = threading.Lock()
_LAST_ADVICE: Optional[dict] = None
_LAST_PARSED: Optional[dict] = None
_LAST_MULLIGAN: Optional[dict] = None
_MULLIGAN_ADVICE_CACHE: Optional[Tuple[Tuple[Any, ...], dict]] = None
_LAST_INTRO_AT: float = 0.0
_LAST_INTRO_SIG: Optional[int] = None
_DECK_SCANNER: Optional[DeckScanner] = None


def _get_pipeline() -> Any:
    global _PIPELINE, _PIPELINE_ERROR
    if _PIPELINE is not None:
        return _PIPELINE
    try:
        cfg = roi.load_roi_config()
        if VISION_ENGINE == "v3":
            from vision_v3.pipeline_v3 import VisionPipelineV3 as _V3Pipeline
            # VisionPipelineV3.__init__ 默认 warmup=True，内部已完成预热，避免重复调用
            _PIPELINE = _V3Pipeline(cfg=cfg)
        elif VISION_ENGINE == "v2" and _V2Pipeline is not None:
            _PIPELINE = _V2Pipeline(cfg=cfg)
        else:
            _PIPELINE = VisionPipeline(cfg=cfg)
        _PIPELINE_ERROR = None
        return _PIPELINE
    except Exception as exc:  # noqa: BLE001
        _PIPELINE_ERROR = f"视觉模块初始化失败：{exc}"
        raise AdvisorError(_PIPELINE_ERROR) from exc


def _get_deck_scanner() -> DeckScanner:
    global _DECK_SCANNER
    pipe = _get_pipeline()
    if _DECK_SCANNER is None:
        _DECK_SCANNER = DeckScanner(card_index=pipe.card_index, ocr=pipe.ocr, cfg=pipe.cfg)
    else:
        _DECK_SCANNER.cfg = pipe.cfg
    return _DECK_SCANNER


def _public_decks() -> List[dict]:
    return [{
        "id": d["id"], "name": d["name"], "archetype": d["archetype"],
        "class_id": d["class_id"], "class_name": d["class_name"], "card_count": d["card_count"],
        "is_rotation": d["is_rotation"], "format": d["format"], "is_custom": d["is_custom"],
        "ladder_eligible": d["ladder_eligible"], "source": d["source"],
    } for d in advisor.load_decks()]


def _mulligan_advice_cached(hand_ids: List[int], st: dict) -> dict:
    """在已持有 _LOCK 的情况下计算（或按 key 缓存）起手换牌建议。"""
    global _LAST_ADVICE, _MULLIGAN_ADVICE_CACHE
    model_id = st.get("model_id") or advisor.DEFAULT_MODEL_ID
    deck_list = (st.get("me") or {}).get("deck_list") or []
    my_cls = int((st.get("me") or {}).get("class_id") or 6)
    opp_cls = int((st.get("opp") or {}).get("class_id") or 6)
    first_val = 1 if int(st.get("first") or 0) == 1 else 0
    cache_key = (tuple(hand_ids), first_val, model_id, str(st.get("deck_id") or ""), my_cls, opp_cls)
    if _MULLIGAN_ADVICE_CACHE and _MULLIGAN_ADVICE_CACHE[0] == cache_key:
        res = _MULLIGAN_ADVICE_CACHE[1]
    else:
        res = advisor.analyze_mulligan(hand_ids, deck_list, my_cls, opp_cls, first_val, model_id=model_id)
        _MULLIGAN_ADVICE_CACHE = (cache_key, res)
    _LAST_ADVICE = res
    return res


def _run_advice_locked(depth: Optional[str] = None) -> dict:
    """在已持有 _LOCK 的情况下运行一次分析（默认读取当前状态的 search_depth，否则 standard）。"""
    global _LAST_ADVICE
    st = _TRACKER.state
    if not st:
        raise AdvisorError("尚未开始对局，请先选择卡组并点击「新开一局」")
    me = st.get("me") or {}
    if not (me.get("hand") or []) and not (me.get("board") or []) and _LAST_MULLIGAN and _LAST_MULLIGAN.get("cards"):
        return _mulligan_advice_cached(list(_LAST_MULLIGAN["cards"]), st)
    model_id = st.get("model_id") or advisor.DEFAULT_MODEL_ID
    if depth is None:
        depth = st.get("search_depth") or advisor.DEFAULT_SEARCH_DEPTH
    if depth not in advisor.SEARCH_PROFILES:
        raise AdvisorError(f"未知搜索深度：{depth}（可选：{' / '.join(advisor.SEARCH_PROFILES)}）")
    extra = {
        "draw_probs": _TRACKER.draw_probabilities(8),
        "opp_public": list(_TRACKER.opp_public),
    }
    res = advisor.analyze(st, model_id=model_id, extra=extra, depth=depth)
    _LAST_ADVICE = res
    return res


def _init_error_response(exc: Exception, status: int = 400) -> HTTPException:
    if isinstance(exc, AdvisorError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"服务器内部错误：{exc}")


# ---------------------------------------------------------------------------
# Pydantic 请求模型
# ---------------------------------------------------------------------------
class SetupReq(BaseModel):
    deck_id: Optional[str] = None
    class_id: Optional[int] = None
    opp_class_id: int = 1
    first: int = 0
    model_id: str = advisor.DEFAULT_MODEL_ID
    depth: Optional[str] = None


class OverrideReq(BaseModel):
    patch: Dict[str, Any] = Field(default_factory=dict)
    analyze: bool = True
    depth: Optional[str] = None


class AnalyzeReq(BaseModel):
    model_id: Optional[str] = None
    patch: Optional[Dict[str, Any]] = None
    depth: Optional[str] = None


class NewRoundReq(BaseModel):
    pass


class DeckApplyReq(BaseModel):
    name: str = ""
    class_id: int
    card_ids: List[int] = Field(default_factory=list)
    archetype: Optional[str] = None
    deck_id: Optional[str] = None
    save: bool = True
    apply_now: bool = True


# ---------------------------------------------------------------------------
# 页面与静态资源
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def index_page():
    p = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(p):
        raise HTTPException(status_code=500, detail="前端页面缺失：static/index.html")
    return FileResponse(p, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------------------------------------------------------------------
# 基础数据接口
# ---------------------------------------------------------------------------
@app.get("/api/health")
def api_health():
    return {
        "ok": True,
        "service": "svwb-live-assist",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vision_ready": _PIPELINE is not None,
        "vision_engine": VISION_ENGINE,
        "vision_engine_env": VISION_ENGINE_ENV,
        "models_loaded": advisor.loaded_models(),
        "port": int(os.environ.get("SVWB_LIVE_PORT", DEFAULT_PORT)),
    }


@app.get("/api/bootstrap")
def api_bootstrap():
    try:
        decks = advisor.load_decks()
        public_decks = _public_decks()
        cards = advisor.build_public_cards_table()
        cfg = roi.load_roi_config()
        default_deck = (
            next((d for d in decks if d["id"] == "arena_bishop_13"), None)
            or next((d for d in decks if d["is_custom"]), None)
            or next((d for d in decks if d["is_rotation"]), None)
            or (decks[0] if decks else None)
        )
        return {
            "ok": True,
            "models": advisor.models_info(),
            "default_model": advisor.DEFAULT_MODEL_ID,
            "search_profiles": advisor.search_profiles_info(),
            "default_depth": advisor.DEFAULT_SEARCH_DEPTH,
            "decks": public_decks,
            "default_deck_id": default_deck["id"] if default_deck else None,
            "cards": cards,
            "card_count": len(cards),
            "emblems": advisor.emblems_info(),
            "classes": [{"id": i, "name": advisor.CLASS_CN[i]} for i in range(1, 8)],
            "roi_config": cfg,
            "roi_default": roi.default_roi(),
            "region_labels": roi.OFFSET_LABELS_ZH,
            "region_anchors": roi.REGION_ANCHORS,
            "rotation_set_ids": sorted(advisor.ROTATION_SET_IDS),
            "session_started": bool(_TRACKER.state),
            "vision_engine": VISION_ENGINE,
            "vision_engine_env": VISION_ENGINE_ENV,
            "server_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as exc:  # noqa: BLE001
        raise _init_error_response(exc)


@app.get("/api/card_img/{card_id}")
def api_card_img(card_id: int):
    path = advisor.IMAGE_INDEX.get(int(card_id))
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"卡牌 #{card_id} 没有可用卡图")
    media = mimetypes.guess_type(path)[0] or "image/png"
    return FileResponse(path, media_type=media, headers={"Cache-Control": "public, max-age=86400"})


# ---------------------------------------------------------------------------
# 对局设置 / 新开一局
# ---------------------------------------------------------------------------
@app.post("/api/session/setup")
def api_session_setup(req: SetupReq):
    global _LAST_PARSED, _LAST_ADVICE, _LAST_FRAME
    with _LOCK:
        try:
            if req.model_id not in advisor.MODEL_SPECS:
                raise AdvisorError(f"未知模型：{req.model_id}")
            if req.depth is not None and req.depth not in advisor.SEARCH_PROFILES:
                raise AdvisorError(f"未知搜索深度：{req.depth}（可选：{' / '.join(advisor.SEARCH_PROFILES)}）")
            snap = _TRACKER.reset(
                deck_id=req.deck_id, class_id=req.class_id,
                opp_class_id=req.opp_class_id, first=req.first, model_id=req.model_id,
                search_depth=req.depth,
            )
            _DEBOUNCER.reset()
            if _PIPELINE is not None:
                _PIPELINE.clear_cache()
            _LAST_PARSED = None
            _LAST_ADVICE = None
            _LAST_FRAME = {}
            globals()["_LAST_MULLIGAN"] = None
            globals()["_MULLIGAN_ADVICE_CACHE"] = None
            globals()["_LAST_INTRO_AT"] = 0.0
            globals()["_LAST_INTRO_SIG"] = None
            return {"ok": True, "state": snap["state"], "tracker": snap["tracker"], "event_log": snap.get("event_log", []), "advice": None, "revision": snap["revision"]}
        except Exception as exc:  # noqa: BLE001
            raise _init_error_response(exc)


@app.post("/api/session/new")
def api_session_new():
    """沿用当前我方卡组 / 对手职业 / 模型，清空盘面开始新的一局。"""
    global _LAST_PARSED, _LAST_ADVICE, _LAST_FRAME
    with _LOCK:
        st = _TRACKER.state
        if not st:
            raise HTTPException(status_code=400, detail="尚未选择卡组，请先调用对局设置")
        try:
            snap = _TRACKER.reset(
                deck_id=st.get("deck_id"), opp_class_id=st["opp"].get("class_id", 1),
                first=st.get("first", 0), model_id=st.get("model_id", advisor.DEFAULT_MODEL_ID),
                search_depth=st.get("search_depth"), deck_obj=_TRACKER.deck,
            )
            _DEBOUNCER.reset()
            if _PIPELINE is not None:
                _PIPELINE.clear_cache()
            _LAST_PARSED = None
            _LAST_ADVICE = None
            _LAST_FRAME = {}
            globals()["_LAST_MULLIGAN"] = None
            globals()["_MULLIGAN_ADVICE_CACHE"] = None
            globals()["_LAST_INTRO_AT"] = 0.0
            globals()["_LAST_INTRO_SIG"] = None
            return {"ok": True, "state": snap["state"], "tracker": snap["tracker"], "event_log": snap.get("event_log", []), "advice": None, "revision": snap["revision"]}
        except Exception as exc:  # noqa: BLE001
            raise _init_error_response(exc)


# ---------------------------------------------------------------------------
# 视觉帧解析
# ---------------------------------------------------------------------------
@app.post("/api/vision/frame")
async def api_vision_frame(
    file: UploadFile = File(...),
    auto_analyze: bool = Form(False),
    use_ocr: bool = Form(True),
    debug: bool = Form(False),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传的图像为空")
    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("无法解码")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        raise HTTPException(status_code=400, detail="无法解码上传的图像，请上传 JPG / PNG 截图")
    return _process_vision_rgb(rgb, auto_analyze=bool(auto_analyze), use_ocr=bool(use_ocr), debug=bool(debug))


def _process_vision_rgb(rgb: np.ndarray, auto_analyze: bool = False, use_ocr: bool = True, debug: bool = False):
    """同步处理一帧 RGB：视觉流水线 → tracker/防抖 → 自动建议（供上传帧与本地采集帧复用）。"""
    global _LAST_PARSED, _LAST_FRAME
    with _LOCK:
        if not _TRACKER.state:
            raise HTTPException(status_code=400, detail="尚未设置对局，请先调用 /api/session/setup")
        try:
            pipe = _get_pipeline()
        except AdvisorError as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        st = _TRACKER.state
        try:
            raw, boxes, frame_meta = pipe.parse_frame(
                rgb, state=st, deck_ids=st["me"].get("deck_list") or [],
                opp_class_id=st["opp"].get("class_id"), use_ocr=bool(use_ocr), debug=bool(debug),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"图像解析失败：{exc}")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"视觉识别异常：{exc}")
        # 开场对阵界面（match_intro）：不进防抖器，自动切换对手职业并重置开局，12s 内同职业干净盘面防重复重置
        if isinstance(raw, dict) and raw.get("phase") == "match_intro":
            intro = raw.get("match_intro") or {}
            opp_cls = int(intro.get("opp_class_id") or 0)
            now_ts = time.time()
            cur_st = _TRACKER.state or {}
            cur_opp_cls = int((cur_st.get("opp") or {}).get("class_id") or 0)
            is_clean = (
                (not (cur_st.get("me") or {}).get("hand"))
                and (not (cur_st.get("me") or {}).get("board"))
                and (not (cur_st.get("opp") or {}).get("board"))
                and int(cur_st.get("turn") or 1) == 1
                and (not _TRACKER.has_parsed)
            )
            skip_dup = (
                (now_ts - float(_LAST_INTRO_AT)) < 12.0
                and _LAST_INTRO_SIG == opp_cls
                and cur_opp_cls == opp_cls
                and is_clean
            )
            if not skip_dup and opp_cls in advisor.VALID_CLASS_IDS:
                _TRACKER.reset(
                    deck_id=cur_st.get("deck_id"),
                    opp_class_id=opp_cls,
                    first=0,
                    model_id=cur_st.get("model_id", advisor.DEFAULT_MODEL_ID),
                    search_depth=cur_st.get("search_depth"),
                    deck_obj=_TRACKER.deck,
                    opp_class_confirmed=True,
                )
                _DEBOUNCER.reset()
                pipe.clear_cache()
                globals()["_LAST_ADVICE"] = None
                globals()["_LAST_PARSED"] = None
                globals()["_LAST_MULLIGAN"] = None
                globals()["_MULLIGAN_ADVICE_CACHE"] = None
                globals()["_LAST_INTRO_AT"] = now_ts
                globals()["_LAST_INTRO_SIG"] = opp_cls
            snap = _TRACKER.snapshot()
            _LAST_FRAME = {
                "meta": frame_meta, "accepted": True, "pending": False, "phase": "match_intro",
                "at": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": snap["revision"],
            }
            return {
                "ok": True,
                "accepted": True,
                "pending_change": False,
                "merged": True,
                "phase": "match_intro",
                "match_intro": intro,
                "hint": intro.get("hint") or "已识别开场对阵双方职业",
                "revision": snap["revision"],
                "parsed_state": raw,
                "raw_state": raw,
                "overlay_boxes": boxes,
                "state": snap["state"],
                "tracker": snap["tracker"],
                "event_log": snap.get("event_log", []),
                "advice": None,
                "advice_error": None,
                "frame_meta": frame_meta,
                "debounce": {"accepted": _DEBOUNCER.accepted, "rejected": _DEBOUNCER.rejected},
            }
        # 换牌界面：不进入防抖器，也不写入战斗盘面（同步先后手与生成神经换牌建议）
        if isinstance(raw, dict) and raw.get("phase") == "mulligan":
            mull = raw.get("mulligan") or {}
            if mull.get("first") in (0, 1):
                f_val = int(mull["first"])
                with _TRACKER._lock:
                    _TRACKER.state["first"] = f_val
                    _TRACKER.state["me"]["extra_pp_available"] = bool(f_val == 1)
                    _TRACKER._sync_turns_started()
                    _TRACKER.revision += 1
            snap = _TRACKER.snapshot()
            hand_ids = [
                int(c["card_id"]) for c in (mull.get("cards") or [])
                if isinstance(c, dict) and c.get("card_id") is not None
            ][:4]
            globals()["_LAST_MULLIGAN"] = {"cards": hand_ids, "first": snap["state"].get("first")}
            mull_advice = None
            mull_advice_err = None
            if len(hand_ids) >= 1:
                try:
                    mull_advice = _mulligan_advice_cached(hand_ids, snap["state"])
                except Exception as exc:  # noqa: BLE001
                    mull_advice_err = str(exc)
                    mull_advice = {"ok": False, "error": str(exc)}
            _LAST_FRAME = {
                "meta": frame_meta, "accepted": False, "pending": False, "phase": "mulligan",
                "at": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": snap["revision"],
            }
            return {
                "ok": True,
                "accepted": False,
                "pending_change": False,
                "merged": False,
                "phase": "mulligan",
                "mulligan": mull,
                "hint": mull.get("hint") or "当前处于起手换牌阶段",
                "revision": snap["revision"],
                "parsed_state": raw,
                "raw_state": raw,
                "overlay_boxes": boxes,
                "state": snap["state"],
                "tracker": snap["tracker"],
                "event_log": snap.get("event_log", []),
                "advice": mull_advice,
                "advice_error": mull_advice_err,
                "frame_meta": frame_meta,
                "debounce": {"accepted": _DEBOUNCER.accepted, "rejected": _DEBOUNCER.rejected},
            }
        # 非战斗画面（卡组编辑等）：不进防抖器、不修改当前对局状态，直接返回 non_battle
        if isinstance(raw, dict) and raw.get("phase") == "non_battle":
            snap = _TRACKER.snapshot()
            _LAST_FRAME = {
                "meta": frame_meta, "accepted": False, "pending": False, "phase": "non_battle",
                "at": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": snap["revision"],
            }
            return {
                "ok": True,
                "accepted": False,
                "pending_change": False,
                "merged": False,
                "phase": "non_battle",
                "hint": "当前为非战斗画面",
                "revision": snap["revision"],
                "parsed_state": raw,
                "raw_state": raw,
                "overlay_boxes": boxes,
                "state": snap["state"],
                "tracker": snap["tracker"],
                "event_log": snap.get("event_log", []),
                "advice": None,
                "advice_error": None,
                "frame_meta": frame_meta,
                "debounce": {"accepted": _DEBOUNCER.accepted, "rejected": _DEBOUNCER.rejected},
            }
        stable, committed, pending = _DEBOUNCER.update(raw)
        snap = _TRACKER.snapshot()
        if committed:
            globals()["_LAST_MULLIGAN"] = None
            globals()["_MULLIGAN_ADVICE_CACHE"] = None
            snap = _TRACKER.apply_parsed(stable, source="画面识别")
            _LAST_PARSED = stable
        advice = None
        advice_error = None
        # 自动分析仅在已提交且非对手回合时触发，并强制使用秒出「标准」档避免采集阻塞
        if auto_analyze and committed and _TRACKER.state.get("my_turn") is not False:
            try:
                advice = _run_advice_locked(depth="standard")
            except Exception as exc:  # noqa: BLE001
                advice_error = str(exc)
                advice = {"ok": False, "error": str(exc)}
        _LAST_FRAME = {
            "meta": frame_meta, "accepted": committed, "pending": pending,
            "at": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": snap["revision"],
        }
        return {
            "ok": True,
            "accepted": committed,
            "pending_change": pending,
            "merged": committed,
            "phase": "battle",
            "revision": snap["revision"],
            "parsed_state": stable,
            "raw_state": raw,
            "overlay_boxes": boxes,
            "state": snap["state"],
            "tracker": snap["tracker"],
            "event_log": snap.get("event_log", []),
            "advice": advice,
            "advice_error": advice_error,
            "frame_meta": frame_meta,
            "debounce": {"accepted": _DEBOUNCER.accepted, "rejected": _DEBOUNCER.rejected},
        }



# ---------------------------------------------------------------------------
# 本地 MuMu 无损帧采集（vision_v3/mumu_capture.py）
# ---------------------------------------------------------------------------
@app.get("/api/capture/mumu/status")
def api_capture_mumu_status():
    try:
        from vision_v3 import mumu_capture
        return mumu_capture.status()
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": True, "available": False, "started": False, "primary_ready": False,
            "backend": "none", "fallback_ready": False, "resolution": [0, 0],
            "reason": f"采集模块不可用：{exc}", "instance": {},
        }


@app.post("/api/capture/mumu/frame")
async def api_capture_mumu_frame(
    auto_analyze: bool = Form(False),
    use_ocr: bool = Form(True),
    debug: bool = Form(False),
):
    global _MUMU_LAST_RGB, _MUMU_LAST_AT, _MUMU_LAST_BACKEND
    from starlette.concurrency import run_in_threadpool
    try:
        from vision_v3 import mumu_capture
        cap = mumu_capture.get_capture()
        rgb = await run_in_threadpool(cap.grab_rgb)
        stt = cap.status()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"本地无损帧采集不可用：{exc}")
    with _MUMU_LOCK:
        _MUMU_LAST_RGB = rgb
        _MUMU_LAST_AT = time.time()
        _MUMU_LAST_BACKEND = stt.get("backend") or ""
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    base = {
        "capture_source": "mumu", "capture_backend": stt.get("backend"),
        "capture_available": True, "preview_url": "/api/capture/mumu/preview.jpg",
        "preview_w": w, "preview_h": h, "capture_status": stt,
    }
    if not _TRACKER.state:
        return {
            "ok": True, "captured": True, "session_ready": False, **base,
            "phase": "idle", "overlay_boxes": [],
            "hint": "本地帧已采集；请先选择卡组并点击「新开一局」后再解析",
        }
    try:
        res = _process_vision_rgb(rgb, auto_analyze=bool(auto_analyze), use_ocr=bool(use_ocr), debug=bool(debug))
    except HTTPException as exc:
        if exc.status_code == 400:
            return {
                "ok": True, "captured": True, "session_ready": False, **base,
                "phase": "idle", "overlay_boxes": [], "hint": str(exc.detail),
            }
        raise
    out = dict(res)
    out.update(base)
    out["captured"] = True
    out["session_ready"] = True
    return out


@app.get("/api/capture/mumu/preview.jpg")
def api_capture_mumu_preview():
    global _MUMU_LAST_RGB, _MUMU_LAST_AT
    rgb = None
    with _MUMU_LOCK:
        if _MUMU_LAST_RGB is not None and (time.time() - _MUMU_LAST_AT) < 10.0:
            rgb = _MUMU_LAST_RGB
    if rgb is None:
        try:
            from vision_v3 import mumu_capture
            rgb = mumu_capture.grab_rgb()
            with _MUMU_LOCK:
                _MUMU_LAST_RGB = rgb
                _MUMU_LAST_AT = time.time()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"本地无损帧采集不可用：{exc}")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="预览图编码失败")
    return Response(content=enc.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store, max-age=0"})


# ---------------------------------------------------------------------------
# 手动修正 / 强制分析
# ---------------------------------------------------------------------------
@app.post("/api/state/override")
def api_state_override(req: OverrideReq):
    global _LAST_ADVICE
    with _LOCK:
        try:
            if req.depth is not None:
                if req.depth not in advisor.SEARCH_PROFILES:
                    raise AdvisorError(f"未知搜索深度：{req.depth}（可选：{' / '.join(advisor.SEARCH_PROFILES)}）")
                _TRACKER.apply_override({"search_depth": req.depth})
            snap = _TRACKER.apply_override(req.patch or {})
        except Exception as exc:  # noqa: BLE001
            raise _init_error_response(exc)
        # 手动修正后进入「待确认」：旧画面的新一轮识别需连续两帧一致，避免立刻覆盖用户修正
        _DEBOUNCER.invalidate()
        advice = None
        advice_error = None
        if req.analyze:
            try:
                advice = _run_advice_locked(depth=req.depth)
            except Exception as exc:  # noqa: BLE001
                advice_error = str(exc)
                advice = {"ok": False, "error": str(exc)}
        return {
            "ok": True, "state": snap["state"], "tracker": snap["tracker"],
            "event_log": snap.get("event_log", []),
            "advice": advice, "advice_error": advice_error, "revision": snap["revision"],
        }


@app.post("/api/advice/analyze")
def api_advice_analyze(req: AnalyzeReq = Body(default_factory=AnalyzeReq)):
    with _LOCK:
        if not _TRACKER.state:
            raise HTTPException(status_code=400, detail="尚未开始对局，请先选择卡组并点击「新开一局」")
        try:
            if req.model_id:
                if req.model_id not in advisor.MODEL_SPECS:
                    raise AdvisorError(f"未知模型：{req.model_id}")
                _TRACKER.apply_override({"model_id": req.model_id})
            if req.depth is not None:
                if req.depth not in advisor.SEARCH_PROFILES:
                    raise AdvisorError(f"未知搜索深度：{req.depth}（可选：{' / '.join(advisor.SEARCH_PROFILES)}）")
                _TRACKER.apply_override({"search_depth": req.depth})
            if req.patch:
                _TRACKER.apply_override(req.patch)
                _DEBOUNCER.invalidate()
            res = _run_advice_locked(depth=req.depth)
            res = dict(res)
            res["tracker"] = _TRACKER.tracker_info()
            return res
        except Exception as exc:  # noqa: BLE001
            raise _init_error_response(exc)


# ---------------------------------------------------------------------------
# ROI 配置
# ---------------------------------------------------------------------------
@app.get("/api/roi")
def api_get_roi():
    cfg = roi.load_roi_config()
    return {
        "ok": True, "config": cfg, "defaults": roi.default_roi(),
        "effective": roi.effective_regions(cfg), "region_labels": roi.OFFSET_LABELS_ZH,
    }


@app.post("/api/roi")
def api_set_roi(payload: Dict[str, Any] = Body(...)):
    with _LOCK:
        try:
            cfg_in = payload.get("config") if isinstance(payload.get("config"), dict) else payload
            if payload.get("reset"):
                cfg_in = roi.default_roi()
            saved = roi.save_roi_config(cfg_in)
            if _PIPELINE is not None:
                _PIPELINE.update_roi(saved)
                _DEBOUNCER.invalidate()
            return {"ok": True, "config": saved, "effective": roi.effective_regions(saved)}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"ROI 配置保存失败：{exc}")


@app.post("/api/roi/reset")
def api_reset_roi():
    with _LOCK:
        saved = roi.reset_roi_config()
        if _PIPELINE is not None:
            _PIPELINE.update_roi(saved)
            _DEBOUNCER.invalidate()
        return {"ok": True, "config": saved, "effective": roi.effective_regions(saved)}


# ---------------------------------------------------------------------------
# 卡组采集与一键应用
# ---------------------------------------------------------------------------
@app.post("/api/deck/scan")
async def api_deck_scan(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传的卡组图像为空")
    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("无法解码")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        raise HTTPException(status_code=400, detail="无法解码上传的图像，请上传 JPG / PNG 截图")
    with _LOCK:
        try:
            scanner = _get_deck_scanner()
            res = scanner.scan(rgb, cfg=_get_pipeline().cfg)
            return res
        except AdvisorError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"卡组识别异常：{exc}")


@app.post("/api/deck/apply")
def api_deck_apply(req: DeckApplyReq):
    global _LAST_PARSED, _LAST_ADVICE, _LAST_FRAME
    with _LOCK:
        try:
            if req.save:
                deck = advisor.save_captured_deck(
                    name=req.name,
                    class_id=req.class_id,
                    card_ids=req.card_ids,
                    archetype=req.archetype,
                    deck_id=req.deck_id,
                )
            else:
                ids = advisor._validate_deck_payload(req.class_id, req.card_ids)
                cls_id = int(req.class_id)
                is_rot = all(advisor.CARD_META[c]["in_rotation"] for c in ids)
                deck = {
                    "id": req.deck_id or f"temp_{int(time.time() * 1000)}",
                    "name": req.name or f"临时·{advisor.CLASS_CN[cls_id]}",
                    "archetype": req.archetype or advisor._guess_archetype(cls_id, ids),
                    "class_id": cls_id,
                    "class_name": advisor.CLASS_CN[cls_id],
                    "source": "captured",
                    "is_custom": True,
                    "ladder_eligible": True,
                    "is_rotation": is_rot,
                    "format": "rotation" if is_rot else "unlimited",
                    "card_count": 40,
                    "card_ids": ids,
                }
            snap = _TRACKER.snapshot()
            if req.apply_now:
                cur_st = _TRACKER.state or {}
                opp_cls = (cur_st.get("opp") or {}).get("class_id", 6)
                first = cur_st.get("first", 0)
                model_id = cur_st.get("model_id", advisor.DEFAULT_MODEL_ID)
                search_depth = cur_st.get("search_depth")
                snap = _TRACKER.reset(
                    deck_id=deck["id"],
                    opp_class_id=opp_cls,
                    first=first,
                    model_id=model_id,
                    search_depth=search_depth,
                    deck_obj=deck,
                )
                _DEBOUNCER.reset()
                if _PIPELINE is not None:
                    _PIPELINE.clear_cache()
                _LAST_PARSED = None
                _LAST_ADVICE = None
                _LAST_FRAME = {}
                globals()["_LAST_MULLIGAN"] = None
                globals()["_MULLIGAN_ADVICE_CACHE"] = None
                globals()["_LAST_INTRO_AT"] = 0.0
                globals()["_LAST_INTRO_SIG"] = None
            return {
                "ok": True,
                "deck": deck,
                "decks": _public_decks(),
                "state": snap["state"],
                "tracker": snap["tracker"],
                "event_log": snap.get("event_log", []),
                "revision": snap["revision"],
            }
        except Exception as exc:  # noqa: BLE001
            raise _init_error_response(exc)


@app.delete("/api/deck/captured/{deck_id}")
def api_delete_captured_deck(deck_id: str):
    with _LOCK:
        ok = advisor.delete_captured_deck(deck_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"未找到本地采集卡组：{deck_id}")
        return {"ok": True, "deleted": deck_id, "decks": _public_decks()}


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("SVWB_LIVE_PORT", DEFAULT_PORT))
    print(f"[SVWB 实时打牌助手] 启动服务：http://127.0.0.1:{port}  （模型：{', '.join(advisor.MODEL_SPECS)}）", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
