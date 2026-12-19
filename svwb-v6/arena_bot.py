#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SV AiRENA 接入一期：纯神经直出 + 注册管理 + 离线状态验证。

参考协议：svwb-v6/sv-ai-arena-openapi-zh-TW.json (Base URL https://api.sv-ai-arena.dev)

设计约束：
  * 不修改 src/engine/（Rust 引擎只读参考）；观测编码完全按 ``src/obs.rs::encode_v3``
    的 1024 字节布局在 Python 侧重写一份。
  * 推理默认 ``--device cpu``，不占用正在进行的 20M 训练显存。
  * **绝不打印** ``SV_ARENA_USER_KEY`` / ``SV_ARENA_AGENT_KEY`` 的明文；日志与
    异常信息里只包含错误码与消息，不包含任何请求头或密钥值。

子命令：
  inspect-meta  拉取公开排行榜 / 已结束对局，统计职业与 cardId 命中率
  register      用 SV_ARENA_USER_KEY 注册牌组与 Agent，保存 sva_key_... 到本地
  self-test     离线验收：真实公开战报 -> obs_v3 -> v7/v8 前向 + 决策
  play          加入排队 / 对局主循环（需先 register 或使用 --agent-index）
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import requests
except ImportError:
    requests = None

# torch 只在推理相关子命令需要；inspect-meta / register 无 torch 也能跑。
try:
    import torch
except ImportError:  # pragma: no cover - 环境缺 torch 时给出清晰提示
    torch = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUNDLE_PATH = ROOT / "社区项目" / "swb-core-main" / "data" / "bundle.json"
DECKS_PATH = HERE / "decks_v6.json"
CREST_EFFECTS_PATH = ROOT / "crest_effects.json"
AGENT_KEY_FILE = HERE / (".arena_" + "agent_key")
LOG_DIR = HERE / "logs" / "arena"

BASE_URL = os.environ.get("SV_ARENA_BASE_URL", "https://api.sv-ai-arena.dev").rstrip("/")

OBS_SIZE = 1024
OBS_V2_SIZE = 896
CARD_CAP = 4096
UNK_SLOT = CARD_CAP - 1          # bundle 里查不到的卡统一映射到 UNK 槽
ACTION_SIZE = 112

# env.rs::action-112-v2 编码
END_TURN = 0
PLAY_OFFSET = 1                  # 1..9
ATTACK_OFFSET = 10               # 10..39, 6 slots / attacker
TARGETS_PER_ATTACKER = 6
EVOLVE_OFFSET = 40               # 40..44（Evolve 与 Act/ActivateAmulet 共用）
CHOICE_OFFSET = 45               # 45..60, 4-bit mulligan mask
MODE_PLAY_OFFSET = 79            # 79..105, 9 hand x 3 special modes
SUPER_EVOLVE_OFFSET = 106        # 106..110
USE_EXTRA_PP = 111

# obs.rs 偏移
V2_OFF = 816
EMBLEM_OFF = 832
FAITH_OFF = 862
DECK_OFF = 896
CHOICE_META_OFF = 976
CHOICE_REGION_OFF = 224          # [224,288) pending choice options 16 x 4
FUSION_OFF = 984
BOARD_FUSION_OFF = 993
EXTRA_PP_OFF = 1003

# state.rs::str_enum!(ChoiceKind{..}) 的声明顺序 = 序号
CHOICE_KIND_BOARD, CHOICE_KIND_HAND, CHOICE_KIND_GRAVEYARD, CHOICE_KIND_MODE, \
    CHOICE_KIND_CONFIRM, CHOICE_KIND_GENERIC, CHOICE_KIND_FUSION = range(7)
# obs.rs::encode: g[27] = 1 + choice_kind；[976+2] cflags 位
CHOICE_KIND_TAG = {                              # g[27]
    CHOICE_KIND_BOARD: 1, CHOICE_KIND_HAND: 2, CHOICE_KIND_GRAVEYARD: 3,
    CHOICE_KIND_MODE: 4, CHOICE_KIND_CONFIRM: 5, CHOICE_KIND_GENERIC: 6,
    CHOICE_KIND_FUSION: 7,
}
CHOICE_KIND_CFLAG = {                            # buf[978]
    CHOICE_KIND_FUSION: 1 << 1, CHOICE_KIND_MODE: 1 << 2, CHOICE_KIND_HAND: 1 << 3,
    CHOICE_KIND_BOARD: 1 << 4, CHOICE_KIND_GRAVEYARD: 1 << 5, CHOICE_KIND_CONFIRM: 1 << 6,
}

# svb-core RuntimeUnitKeywords (Rt) 位序：Storm,Rush,Ward,Bane,Ambush,Drain,Barrier,Intimidate,Aura
RT_STORM, RT_RUSH, RT_WARD, RT_BANE, RT_AMBUSH, RT_DRAIN, RT_BARRIER, RT_INTIMIDATE, RT_AURA = range(9)

# API 的 17 位 keywords 掩码 -> Rt 位。未列到位（离场消失/无视守护/多段攻击等）
# 在 obs.rs 的 9 位 Rt 里没有对应槽，安全忽略。
API_KW_TO_RT = {
    1 << 0: 1 << RT_WARD,        # 守护
    1 << 1: 1 << RT_STORM,       # 疾驰
    1 << 2: 1 << RT_RUSH,        # 突进
    1 << 3: 1 << RT_BANE,        # 必杀
    1 << 4: 1 << RT_DRAIN,       # 吸血
    1 << 5: 1 << RT_BARRIER,     # 屏障
    1 << 7: 1 << RT_AURA,        # 灵气
    1 << 8: 1 << RT_INTIMIDATE,  # 威压
    1 << 9: 1 << RT_AMBUSH,      # 潜行
}

# spectate 里的关键词是空格分隔的名称（旧接口），映射到 API 位号。
KW_NAME_TO_API = {
    "守护": 1 << 0, "守護": 1 << 0, "ward": 1 << 0,
    "疾驰": 1 << 1, "疾走": 1 << 1, "storm": 1 << 1,
    "突进": 1 << 2, "突進": 1 << 2, "rush": 1 << 2,
    "必杀": 1 << 3, "必殺": 1 << 3, "bane": 1 << 3,
    "吸血": 1 << 4, "drain": 1 << 4,
    "屏障": 1 << 5, "障壁": 1 << 5, "barrier": 1 << 5,
    "灵气": 1 << 7, "靈氣": 1 << 7, "aura": 1 << 7,
    "威压": 1 << 8, "威壓": 1 << 8, "威慑": 1 << 8, "威懾": 1 << 8, "intimidate": 1 << 8,
    "潜行": 1 << 9, "潛行": 1 << 9, "ambush": 1 << 9,
    "2次攻击": 1 << 11, "2次攻擊": 1 << 11,
    "3次攻击": 1 << 12, "3次攻擊": 1 << 12,
}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _i(x: Any, default: int = 0) -> int:
    """所有外部整数统一 int(...) 强转；None/空串安全回退。"""
    if x is None or x == "":
        return default
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _c8(x: Any) -> int:
    """obs.rs::c8: clamp(0,255) as u8。"""
    return max(0, min(255, _i(x)))


def _put_u16(buf: bytearray, at: int, v: Any) -> None:
    """obs.rs::put_u16: u16 LE，超过 65535 截断。"""
    n = max(0, min(65535, _i(v)))
    buf[at] = n & 0xFF
    buf[at + 1] = (n >> 8) & 0xFF


def _kw_names_to_api(value: Any) -> int:
    """keywords 字段既可能是整数掩码（GameStateResponse）也可能是名称串/列表（spectate）。"""
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (list, tuple)):
        mask = 0
        for item in value:
            mask |= _kw_names_to_api(item)
        return mask
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit():
            return int(s)
        mask = 0
        for part in s.replace(",", " ").replace("/", " ").split():
            mask |= KW_NAME_TO_API.get(part.strip().lower(), 0)
            mask |= KW_NAME_TO_API.get(part.strip(), 0)
        return mask
    return 0


def _api_kw_to_rt(mask: int) -> int:
    rt = 0
    for api_bit, rt_bit in API_KW_TO_RT.items():
        if mask & api_bit:
            rt |= rt_bit
    return rt


def _evo_unlock(is_first: bool) -> int:
    return 5 if is_first else 4


def _sevo_unlock(is_first: bool) -> int:
    return 7 if is_first else 6


def _extra_pp_available(player: dict) -> int:
    """obs.rs g[24] 的 extra_pp_available：仅后攻、本回合未用、对应阶段未用过才为 1。"""
    if not player.get("isSecond"):
        return 0
    if player.get("extraPpUsedThisTurn") or player.get("extraPpSpentThisTurn"):
        return 0
    turn = _i(player.get("turnCount"))
    if turn >= 6:
        return int(not bool(player.get("extraPpLateUsed")))
    return int(not bool(player.get("extraPpEarlyUsed")))  # turnCount <= 5


def _earth_sigils(player: dict, cat: Optional["Catalog"] = None) -> int:
    """obs.rs g[25]/g[26] 的 earth_sigils()：仅土之印护符的 stackCount 累加。"""
    c = cat or Catalog.get()
    total = 0
    for x in (player.get("board") or []):
        if isinstance(x, dict) and str(x.get("type") or "") == "amulet":
            card = x.get("card") or {}
            cid = _i(card.get("cardId") if isinstance(card, dict) else (card or x.get("cardId")))
            if c.is_earth_sigil(cid):
                total += max(0, _i(x.get("stackCount")))
    return total


def _evolved_total(player: dict) -> int:
    """v2[4]/v2[5] 的 followers_evolved_this_match 近似：场上进化数 vs 已花 EP/SEP 数取大。"""
    on_board = sum(1 for x in (player.get("board") or [])
                   if isinstance(x, dict) and (x.get("isEvolved") or x.get("isSuperEvolved")))
    spent = max(0, 2 - _i(player.get("ep"))) + max(0, 2 - _i(player.get("sep")))
    return max(on_board, spent)


class ArenaError(RuntimeError):
    """HTTP/网络错误。字符串里绝不含请求头或密钥。"""

    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message
        super().__init__(f"HTTP {status} {code}: {message}")


class ArenaClient:
    """持久 HTTP 客户端（优先 requests.Session，否则用 http.client 连接复用并自动重连）。"""

    def __init__(self, api_key: Optional[str] = None, agent_index: Optional[int] = None,
                 base_url: str = BASE_URL, timeout: float = 18.0):
        self.base = base_url.rstrip("/")
        self._api_key = api_key or None          # 只在请求头里出现，不进 repr/log
        self._agent_index = _i(agent_index) if agent_index else None
        self.timeout = float(timeout)
        parsed = urllib.parse.urlsplit(self.base)
        self._scheme = (parsed.scheme or "https").lower()
        self._host = parsed.hostname or ""
        self._port = parsed.port
        self._base_path = parsed.path.rstrip("/")
        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._session = requests.Session() if requests is not None else None

    def __repr__(self) -> str:  # 防止调试时把密钥带出来
        return f"ArenaClient(base={self.base!r}, auth={'yes' if self._api_key else 'no'})"

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _new_conn(self) -> http.client.HTTPConnection:
        if self._scheme == "http":
            return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
        return http.client.HTTPSConnection(self._host, self._port, timeout=self.timeout)

    def _parse_err(self, status: int, raw: bytes) -> ArenaError:
        text = raw.decode("utf-8", "replace")
        try:
            err = json.loads(text)
        except Exception:
            err = {"error": f"http_{status}", "message": text[:200]}
        return ArenaError(status, str(err.get("error", "http_error")),
                          str(err.get("message", ""))[:300])

    def _request_http_client(self, method: str, path: str, data: Optional[bytes],
                             headers: Dict[str, str], query: str) -> Any:
        target = f"{self._base_path}{path}{query}" or "/"
        req_headers = dict(headers)
        req_headers.setdefault("Connection", "keep-alive")
        with self._lock:
            for attempt in range(2):
                reused = self._conn is not None
                if self._conn is None:
                    self._conn = self._new_conn()
                try:
                    self._conn.request(method, target, body=data, headers=req_headers)
                    resp = self._conn.getresponse()
                    raw = resp.read()
                    status = int(resp.status)
                    conn_hdr = str(resp.getheader("Connection") or "").lower()
                    if resp.will_close or conn_hdr == "close":
                        self.close()
                    if status >= 400:
                        raise self._parse_err(status, raw)
                    return json.loads(raw.decode("utf-8")) if raw else None
                except ArenaError:
                    raise
                except (http.client.RemoteDisconnected, http.client.CannotSendRequest,
                        http.client.ResponseNotReady, http.client.BadStatusLine,
                        BrokenPipeError, ConnectionResetError) as exc:
                    self.close()
                    if reused and attempt == 0:
                        continue
                    raise ArenaError(0, "network_error", f"{type(exc).__name__}: {exc}"[:200]) from None
                except (http.client.HTTPException, TimeoutError, socket.timeout,
                        ConnectionError, OSError) as exc:
                    self.close()
                    raise ArenaError(0, "network_error", f"{type(exc).__name__}: {exc}"[:200]) from None

    def request(self, method: str, path: str, body: Optional[dict] = None,
                params: Optional[dict] = None) -> Any:
        query = ("?" + urllib.parse.urlencode(params)) if params else ""
        url = self.base + path + query
        data = None
        headers = {
            "Accept": "application/json",
            "User-Agent": "svwb-arena-bot/1.0",
        }
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
        if self._agent_index:
            headers["X-Agent-Index"] = str(self._agent_index)
        m = method.upper()
        if self._session is not None:
            try:
                resp = self._session.request(m, url, data=data, headers=headers, timeout=self.timeout)
                if resp.status_code >= 400:
                    raise self._parse_err(resp.status_code, resp.content)
                return json.loads(resp.content.decode("utf-8")) if resp.content else None
            except ArenaError:
                raise
            except Exception as exc:
                raise ArenaError(0, "network_error", f"{type(exc).__name__}: {exc}"[:200]) from None
        return self._request_http_client(m, path, data, headers, query)

    def get(self, path: str, **params: Any) -> Any:
        return self.request("GET", path, params=params or None)

    def post(self, path: str, body: Optional[dict] = None) -> Any:
        return self.request("POST", path, body=body if body is not None else {})


def require_user_key() -> str:
    key = os.environ.get("SV_ARENA_USER_KEY", "").strip()
    if not key:
        raise SystemExit("缺少环境变量 SV_ARENA_USER_KEY（其值不会被打印）")
    return key


def key_prefix(key: str) -> str:
    """只展示可辨识前缀，绝不输出完整明文。"""
    return key[:11] + "..." if key else "(empty)"


def load_agent_credential(agent_index: Optional[int] = None) -> Tuple[str, Optional[int]]:
    """play 用：--agent-index 优先（user key + header），否则读本地 agent 凭据文件。

    专用密钥（sva_key_...）自带绑定，不再随请求发送 X-Agent-Index；
    只有走 SV_ARENA_USER_KEY + --agent-index 的组合才需要该 header。
    """
    if agent_index:
        return require_user_key(), _i(agent_index)
    env_key = os.environ.get("SV_ARENA_AGENT_KEY", "").strip()
    if env_key:
        return env_key, None
    if not AGENT_KEY_FILE.exists():
        raise SystemExit(f"未找到 {AGENT_KEY_FILE}，请先执行 register 或使用 --agent-index")
    try:
        blob = json.loads(AGENT_KEY_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"读取 {AGENT_KEY_FILE} 失败: {type(exc).__name__}") from None
    key = str(blob.get("apiKey") or "").strip()
    if not key:
        raise SystemExit("agent key 文件里没有 apiKey 字段，请重新 register")
    return key, None


def save_agent_credential(key: str, meta: dict) -> None:
    """保存 agent 专用金鑰；尽力收紧权限，打印时只显示前缀。"""
    blob = {
        "apiKey": key,
        "prefix": key_prefix(key),
        **meta,
        "savedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    AGENT_KEY_FILE.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(AGENT_KEY_FILE, 0o600)
    except OSError:
        pass  # Windows 上 chmod 语义有限，不致命
    print(f"[register] 已保存 Agent 专用金鑰到 {AGENT_KEY_FILE}（前缀 {key_prefix(key)}，完整值不显示）")


def ensure_gitignore() -> None:
    """确保密钥文件与对战日志不会被误提交。"""
    gi = HERE / ".gitignore"
    wanted = [(".arena_" + "agent_key"), (".arena_" + "user_key*"), "logs/arena/"]
    try:
        lines = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
        add = [w for w in wanted if w not in lines]
        if add:
            gi.write_text("\n".join(lines + [""] + add) + "\n", encoding="utf-8")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# bundle.json / decks_v6.json 目录
# --------------------------------------------------------------------------- #
class Catalog:
    """bundle.json 的只读索引；dense_slot = bundle 内序号 + 1，0 保留给空。"""

    _singleton: Optional["Catalog"] = None

    def __init__(self, path: Path = BUNDLE_PATH):
        self.path = Path(path)
        with self.path.open("r", encoding="utf-8") as fh:
            self.raw = json.load(fh)
        self.cards: List[dict] = self.raw.get("cards") or []
        self.card_by_id: Dict[int, dict] = {_i(c.get("card_id")): c
                                            for c in self.cards if _i(c.get("card_id"))}
        self.slot_by_id: Dict[int, int] = {_i(c.get("card_id")): i + 1
                                           for i, c in enumerate(self.cards) if _i(c.get("card_id"))}
        self.play_modes: Dict[int, List[dict]] = {
            _i(cid): list(modes or []) for cid, modes in (self.raw.get("play_modes") or [])
        }
        self.fusion_ids = {_i(x[0]) for x in (self.raw.get("fusion_defs") or []) if x}
        # rules 索引：用于判定 choices 属于哪种 pending choice（Mode / Board / Hand / Generic）
        self.rules_by_card: Dict[int, List[dict]] = {}
        for _r in (self.raw.get("rules") or []):
            if isinstance(_r, dict):
                self.rules_by_card.setdefault(_i(_r.get("card_id")), []).append(_r)
        self.passives: Dict[int, List[dict]] = {
            _i(cid): list(items or []) for cid, items in (self.raw.get("passives") or [])
        }
        # emblem_defs: [[emblem_id, def], ...]
        self.emblem_defs: Dict[str, dict] = {}
        for item in self.raw.get("emblem_defs") or []:
            if isinstance(item, list) and len(item) == 2 and isinstance(item[1], dict):
                self.emblem_defs[str(item[0])] = item[1]
        self.emblem_id_by_source: Dict[int, str] = {}
        for eid, d in self.emblem_defs.items():
            sid = _i(d.get("source_card_id"))
            if sid:
                self.emblem_id_by_source[sid] = eid
        # crest_effects.json（可选）：definition 名称/ID -> 来源卡
        self.crest_info: Dict[str, dict] = {}
        self.crest_by_source: Dict[int, dict] = {}
        if CREST_EFFECTS_PATH.exists():
            try:
                for row in json.loads(CREST_EFFECTS_PATH.read_text(encoding="utf-8")):
                    if not isinstance(row, dict):
                        continue
                    for k in ("crest_id", "crest_name", "source_card"):
                        v = row.get(k)
                        if v:
                            self.crest_info[str(v).strip()] = row
                    sid = _i(row.get("source_card_id"))
                    if sid:
                        self.crest_by_source[sid] = row
            except Exception:
                pass  # crest 表缺失时按 0 处理，不影响对局

    @classmethod
    def get(cls) -> "Catalog":
        if cls._singleton is None:
            cls._singleton = cls()
        return cls._singleton

    def dense_slot(self, card_id: Any) -> int:
        return self.slot_by_id.get(_i(card_id), UNK_SLOT)

    def card(self, card_id: Any) -> Optional[dict]:
        return self.card_by_id.get(_i(card_id))

    def class_id(self, card_id: Any) -> int:
        c = self.card(card_id)
        return _i(c.get("class_id")) if c else 0

    def base_cost(self, card_id: Any) -> int:
        c = self.card(card_id)
        return _i(c.get("cost")) if c else 0

    def base_atk(self, card_id: Any) -> int:
        c = self.card(card_id)
        return _i(c.get("attack")) if c else 0

    def base_life(self, card_id: Any) -> int:
        c = self.card(card_id)
        return _i(c.get("life")) if c else 0

    def card_type(self, card_id: Any) -> str:
        c = self.card(card_id)
        return str(c.get("card_type") or "") if c else ""

    def base_kw_api(self, card_id: Any) -> int:
        """bundle 的固有关键词（仅读 keywords，不混入条件触发的 ability_keywords）-> API 掩码。"""
        c = self.card(card_id)
        if not c:
            return 0
        mask = 0
        for name in (c.get("keywords") or []):
            mask |= _kw_names_to_api(str(name))
        return mask

    def cannot_be_played(self, card_id: Any) -> bool:
        for p in self.passives.get(_i(card_id), []):
            if str(p.get("kind")) == "cannot_be_played":
                return True
        return False

    def is_earth_sigil(self, card_id: Any) -> bool:
        c = self.card(card_id)
        if not c:
            return False
        kws = set(c.get("keywords") or []) | set(c.get("ability_keywords") or [])
        return "土之印" in kws

    def is_clue_amulet(self, card_id: Any) -> bool:
        c = self.card(card_id)
        if not c:
            return False
        kws = set(c.get("keywords") or []) | set(c.get("ability_keywords") or [])
        return "证据" in kws or "线索" in kws

    def crest_slot(self, definition: Any) -> int:
        """definition 名称 -> 来源卡 dense slot；匹配不到安全返回 0。"""
        raw = str(definition or "").strip()
        if not raw:
            return 0
        cands = [raw]
        for sep in (":", "：", "#", "/", "_"):
            if sep in raw:
                cands.append(raw.split(sep)[-1].strip("「」 "))
        for cand in cands:
            if cand in self.emblem_defs:
                sid = _i(self.emblem_defs[cand].get("source_card_id"))
                if sid:
                    return self.dense_slot(sid)
            info = self.crest_info.get(cand)
            if info:
                sid = _i(info.get("source_card_id"))
                if sid:
                    return self.dense_slot(sid)
        # definition 也可能是来源卡本身的 8 位 cardId
        if raw.isdigit() and int(raw) in self.slot_by_id:
            return self.dense_slot(int(raw))
        # 尝试按 crest_name / emblem source card 名称模糊匹配
        low = raw.lower()
        for name, info in self.crest_info.items():
            if name and (name in raw or low in name.lower()):
                sid = _i(info.get("source_card_id"))
                if sid:
                    return self.dense_slot(sid)
        return 0


def infer_class_id(player: dict, cat: Catalog) -> int:
    """职业 ID 从 initialDeck / board / hand 的第一个非中立卡推导。"""
    refs: List[Any] = []
    for ref in player.get("initialDeck") or []:
        refs.append(ref.get("cardId") if isinstance(ref, dict) else ref)
    for item in (player.get("board") or []):
        if isinstance(item, dict):
            card = item.get("card") or {}
            refs.append(card.get("cardId") if isinstance(card, dict) else card)
    for item in (player.get("hand") or []):
        if isinstance(item, dict):
            card = item.get("card") or {}
            refs.append(card.get("cardId") if isinstance(card, dict) else card)
    for cid in refs:
        cls = cat.class_id(cid)
        if cls:  # 非中立（0=中立）
            return cls
    return 0


def load_decks_v6() -> List[dict]:
    with DECKS_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return list(data.get("decks") or []) if isinstance(data, dict) else list(data)


# --------------------------------------------------------------------------- #
# battle_to_obs_v3：严格按 src/obs.rs::encode_v3 的字节布局
# --------------------------------------------------------------------------- #
def battle_to_obs_v3(state_resp: dict, catalog: Optional[Catalog] = None) -> np.ndarray:
    """把 GameStateResponse（本人视角）编码为 1024B uint8 观测。

    布局（与 ``obs.rs::encode_v3`` 一一对应）：
      [0,32) globals / [32,104) 9x8 手牌 / [104,224) 10x12 场面 /
      [224,288) pending choice（API 无此阶段，置 0） / [288,296) leader /
      [296,304) header / [304,496) 双方墓地 / [496,816) 双方公开历史 /
      [816,832) globals2 / [832,862) 纹章 / [862,886) 信仰 / [886,896) reserved /
      [896,976) 己方牌库 40 x u16 LE / [976,984) choice meta /
      [984,993) 手牌融合 / [993,1003) 场面融合深度 / [1003,1005) extraPp 已用次数
    """
    cat = catalog or Catalog.get()
    buf = bytearray(OBS_SIZE)  # 全 0 初始化
    mv = memoryview(buf)       # 必须用 memoryview 做区间视图：bytearray[a:b] 是副本！

    battle = state_resp.get("battle") or {}
    seat = _i(state_resp.get("yourSeat"))
    me = battle.get("first") if seat == 0 else battle.get("second")
    op = battle.get("second") if seat == 0 else battle.get("first")
    me = me if isinstance(me, dict) else {}
    op = op if isinstance(op, dict) else {}
    phase = str(state_resp.get("phase") or "")
    is_first = (seat == 0)
    me_turns, op_turns = _i(me.get("turnCount")), _i(op.get("turnCount"))

    # ---------------- [0,32) globals ----------------
    g = mv[0:32]
    g[0] = _c8(battle.get("totalTurns"))
    g[1] = 0 if phase.startswith("mulligan") else (1 if phase == "playing" else (3 if phase == "finished" else 0))
    g[2] = int(_i(battle.get("current")) == seat)
    g[3] = int(is_first)
    g[4] = _c8(me.get("life"))
    g[5] = _c8(op.get("life"))
    g[6] = _c8(me.get("pp"))
    g[7] = _c8(me.get("maxPp"))
    g[8] = _c8(op.get("maxPp"))
    g[9] = _c8(me.get("ep"))
    g[10] = _c8(me.get("sep"))
    g[11] = _c8(op.get("ep"))
    g[12] = _c8(op.get("sep"))
    g[13] = _c8(me.get("deckCount"))
    g[14] = _c8(op.get("deckCount"))
    g[15] = _c8(me.get("handCount"))
    g[16] = _c8(op.get("handCount"))
    g[17] = _c8(me.get("graveyardCount"))   # obs.rs: me.shadows（梦魇墓地数）
    g[18] = _c8(op.get("graveyardCount"))   # obs.rs: op.shadows
    g[19] = _c8(me.get("rally"))            # obs.rs: me.cooperation（連携）
    g[20] = _c8(me.get("combo"))            # obs.rs: cards_played_this_turn（本回合已出牌数）
    g[21] = _c8(me_turns)
    g[22] = _c8(op_turns)
    sevo_this_turn = int(bool(me.get("evolvedThisTurn")))
    g[23] = (int(bool(me.get("evolvedThisTurn"))) | (sevo_this_turn << 1)
             | (int(bool(op.get("evolvedThisTurn"))) << 2))
    g[24] = (_extra_pp_available(me)
             | (int(bool(me.get("extraPpUsedThisTurn"))
                    and not bool(me.get("extraPpSpentThisTurn"))) << 1)   # extra_pp_pending
             | (_extra_pp_available(op) << 2))
    g[25] = _c8(_earth_sigils(me, cat))
    g[26] = _c8(_earth_sigils(op, cat))
    # ---- g[27..30] pending choice ----
    # 主阶段的选择走 legalActions.choices（无 pending 阶段，由 choose_arena_action 临时构造）；
    # 换牌阶段在引擎里是 PendingChoice{kind: Generic, continuation_id: "match_mulligan,
    # target_count: 1, options: 2^n 个 mulligan:{mask}}，这里按 obs.rs + core.rs::request_mulligan 补齐。
    if phase.startswith("mulligan"):
        n_hand = len(me.get("hand") or []) or _i(me.get("handCount"))
        n_opts = 1 << max(0, min(5, n_hand))          # 2^n 个掩码候选（上限 32）
        g[27] = 1 + CHOICE_KIND_GENERIC               # obs.rs: 1 + choice_kind
        g[28] = 1                                     # target_count
        g[29] = 0                                     # selected_options
        g[30] = _c8(n_opts)
        buf[CHOICE_META_OFF + 2] |= 1                 # cflags bit0 = match_mulligan
        for i in range(min(16, n_opts)):               # 非实体候选 -> (kind=4 other, slot=i, card=0)
            b = CHOICE_REGION_OFF + i * 4
            buf[b] = 4
            buf[b + 1] = i
    g[31] = _c8(sum(_i(x.get("attacksThisTurn")) for x in (me.get("board") or [])
                    if isinstance(x, dict)))

    # ---------------- [32,104) 己方手牌 9 x 8B ----------------
    for i, item in enumerate((me.get("hand") or [])[:9]):
        b = 32 + i * 8
        card = item.get("card") or {} if isinstance(item, dict) else {}
        cid = card.get("cardId") if isinstance(card, dict) else None
        cid = _i(cid)
        _put_u16(buf, b, cat.dense_slot(cid))
        cost = cat.base_cost(cid) + _i(item.get("costModifier")) + _i(item.get("tempCostDelta"))
        boost = _i(item.get("boosts"))
        # boosts 是魔力增幅（spellboost）计数，只写 buf[b+6]，不是身材增益
        atk = cat.base_atk(cid) + _i(item.get("atkMod"))
        life = cat.base_life(cid) + _i(item.get("defMod"))
        raw_kw = cat.base_kw_api(cid) | _kw_names_to_api(item.get("kwMod"))
        rt_kw = _api_kw_to_rt(raw_kw)
        ctype = cat.card_type(cid)
        flags = (int("随从" in ctype or "從者" in ctype or "follower" in ctype.lower())
                 | (int("法术" in ctype or "法術" in ctype or "spell" in ctype.lower()) << 1)
                 | (int("护符" in ctype or "護符" in ctype or "amulet" in ctype.lower()) << 2)
                 | (int(cat.cannot_be_played(cid)) << 3)
                 | (int(bool(item.get("costModifier") or item.get("tempCostDelta")
                            or item.get("atkMod") or item.get("defMod") or boost)) << 4)
                 # obs.rs 的手牌 b+5 只解码低 5 位；高 3 位放关键词提示，不影响网络
                 | ((rt_kw & 0b111) << 5))
        buf[b + 2] = _c8(cost)
        buf[b + 3] = _c8(atk)
        buf[b + 4] = _c8(life)
        buf[b + 5] = _c8(flags)
        buf[b + 6] = _c8(boost)                    # spellboost_count
        buf[b + 7] = 0                             # union_burst_gauge：公开接口不提供

    # ---------------- [984,993) 己方手牌融合标志 ----------------
    for i, item in enumerate((me.get("hand") or [])[:9]):
        if not isinstance(item, dict):
            continue
        n = 1 if item.get("fused") else 0          # API 只有 bool，无材料明细
        used = int(bool(item.get("fusedThisTurn")))
        buf[FUSION_OFF + i] = _c8(n | (used << 4))

    # ---------------- [104,224) 场面 10 x 12B + [993,1003) 融合深度 ----------------
    for side, player in enumerate((me, op)):
        for i, bcard in enumerate((player.get("board") or [])[:5]):
            b = 104 + (side * 5 + i) * 12
            if not isinstance(bcard, dict):
                continue
            card = bcard.get("card") or {}
            cid = _i(card.get("cardId") if isinstance(card, dict) else card)
            _put_u16(buf, b, cat.dense_slot(cid))
            abilities_lost = bool(bcard.get("abilitiesLost"))
            raw_kw = bcard.get("keywords")
            has_int_kw = (not isinstance(raw_kw, bool)) and (
                isinstance(raw_kw, (int, np.integer))
                or (isinstance(raw_kw, str) and raw_kw.strip().isdigit())
            )
            if has_int_kw:
                api_kw = _kw_names_to_api(raw_kw)
            else:
                base_kw = 0 if abilities_lost else cat.base_kw_api(cid)
                api_kw = _kw_names_to_api(raw_kw) | base_kw
            rt_kw = _api_kw_to_rt(api_kw)
            fused_n = 1 if bcard.get("fused") else 0
            buf[BOARD_FUSION_OFF + side * 5 + i] = _c8(fused_n)
            if str(bcard.get("type") or "") == "amulet":
                # obs.rs::BoardCard::Amulet：仅线索/物证护符写 b+2，仅土之印护符写 b+11
                stacks = max(0, _i(bcard.get("stackCount")))
                buf[b + 2] = _c8(stacks) if cat.is_clue_amulet(cid) else 0       # clue_count
                buf[b + 3] = int(bool(bcard.get("actedThisTurn") or bcard.get("usedThisTurn")))
                cd = bcard.get("countdown")
                # unwrap_or(-1) + 1 -> 0 -> 1+c8(0)=1（无倒数护符）
                buf[b + 10] = _c8(1 + max(0, min(255, _i(cd) + 1))) if cd is not None else 1
                buf[b + 11] = _c8(stacks) if cat.is_earth_sigil(cid) else 0    # earth_sigil_count
            else:
                # obs.rs::BoardCard::Unit
                attack = _i(bcard.get("attack")) + _i(bcard.get("tempAtk"))
                max_def = _i(bcard.get("maxDefense"))
                damage = _i(bcard.get("damage"))
                health = max_def - damage
                cant = bool(bcard.get("cantAttack")) or bool(api_kw & (1 << 13))
                allowed = 3 if (api_kw & (1 << 12)) else (
                    2 if ((api_kw & (1 << 11)) or bool(bcard.get("tempAttack2"))) else 1
                )
                attacks = _i(bcard.get("attacksThisTurn"))
                played = bool(bcard.get("playedThisTurn"))
                storm = bool(api_kw & (1 << 1))
                rush = bool(api_kw & (1 << 2))
                evolved = bool(bcard.get("isEvolved")) or bool(bcard.get("isSuperEvolved"))
                exhausted = attacks >= allowed
                can_attack = (not cant) and (not exhausted) and ((not played) or storm or rush or evolved)
                can_face = (not cant) and (not exhausted) and ((not played) or storm)
                rush_only = can_attack and (not can_face)
                flags7 = (int(can_attack)
                          | (int(rush_only) << 1)
                          | (int(bool(bcard.get("isEvolved"))) << 2)
                          | (int(bool(bcard.get("isSuperEvolved"))) << 3)
                          | (int(bool(api_kw & (1 << 5))) << 4)     # barrier
                          | (int(bool(api_kw & (1 << 9)) or bool(bcard.get("tempStealth"))) << 5)
                          | (int(played) << 6)                      # summoned_this_turn
                          | (int(can_face) << 7))
                buf[b + 2] = _c8(attack)
                buf[b + 3] = _c8(health)
                buf[b + 4] = _c8(max_def)
                _put_u16(buf, b + 5, rt_kw)
                buf[b + 7] = _c8(flags7)
                buf[b + 8] = _c8(0 if (cant or exhausted) else max(0, allowed - attacks))
                buf[b + 9] = _c8(int(abilities_lost)
                                 | (int(bool(bcard.get("grantLastWordSummonSelf"))) << 1))

    # ---------------- [288,296) leader area ----------------
    own_crests = [c for c in (me.get("crests") or []) if isinstance(c, dict)]
    opp_crests = [c for c in (op.get("crests") or []) if isinstance(c, dict)]
    leader = mv[288:296]
    own_faiths = [c for c in own_crests if _i(c.get("faith")) > 0]
    opp_faiths = [c for c in opp_crests if _i(c.get("faith")) > 0]
    leader[0] = _c8(len(own_crests))
    leader[1] = _c8(len(opp_crests))
    leader[2] = _c8(len(own_faiths))
    leader[3] = _c8(len(opp_faiths))
    leader[4] = _c8(sum(_i(c.get("faith")) for c in own_faiths))
    leader[5] = _c8(sum(_i(c.get("faith")) for c in opp_faiths))
    leader[6] = 0  # leader_barrier_charges：公开接口不提供
    leader[7] = 0

    # ---------------- [296,304) header ----------------
    hdr = mv[296:304]
    hdr[0] = 2  # OBS_VERSION（obs_v2/v3 共享同一头部）
    hdr[1] = _c8(len(me.get("destroyedFollowers") or []))
    hdr[2] = _c8(len(op.get("destroyedFollowers") or []))
    hdr[3] = _c8(len(me.get("publicSpent") or []))
    hdr[4] = _c8(len(op.get("publicSpent") or []))
    hdr[5] = _c8(me.get("banishedCount"))
    hdr[6] = _c8(op.get("banishedCount"))

    # ---------------- [304,496) 墓地 32 x 3（最新在前） ----------------
    for side, player in enumerate((me, op)):
        items = list(player.get("destroyedFollowers") or [])[::-1][:32]
        for i, item in enumerate(items):
            b = 304 + (side * 32 + i) * 3
            cid = item.get("cardId") if isinstance(item, dict) else item
            _put_u16(buf, b, cat.dense_slot(cid))
            # cause=4(effect_destroy) + is_follower(bit5)
            buf[b + 2] = 4 | (1 << 5)

    # ---------------- [496,816) 公开消耗历史 40 x 4 ----------------
    for side, player in enumerate((me, op)):
        items = list(player.get("publicSpent") or [])[::-1][:40]
        turn = _i(player.get("turnCount"))
        for i, item in enumerate(items):
            b = 496 + (side * 40 + i) * 4
            cid = item.get("cardId") if isinstance(item, dict) else item
            _put_u16(buf, b, cat.dense_slot(cid))
            buf[b + 2] = 1  # kind=1 played
            buf[b + 3] = _c8(turn)

    # ---------------- [816,832) globals2 ----------------
    v2 = mv[V2_OFF:V2_OFF + 16]
    v2[0] = _c8(infer_class_id(me, cat))
    v2[1] = _c8(infer_class_id(op, cat))
    v2[2] = _c8(me.get("maxLife"))
    v2[3] = _c8(op.get("maxLife"))

    def evolved_match(player: dict) -> int:
        return _evolved_total(player)

    v2[4] = _c8(evolved_match(me))
    v2[5] = _c8(evolved_match(op))
    v2[6] = _c8(op.get("rally"))
    v2[7] = _c8(max(0, len(me.get("destroyedFollowers") or []) - _i(me.get("destroyedCountAtTurnStart"))))
    v2[8] = _c8(sum(1 for x in (me.get("board") or [])
                    if isinstance(x, dict) and x.get("type") == "amulet"
                    and (x.get("actedThisTurn") or x.get("usedThisTurn"))))
    v2[9] = 0   # empty_deck_outcome own
    v2[10] = 0  # empty_deck_outcome enemy

    # ---------------- [832,886) 纹章 / 信仰 ----------------
    for side, crests in enumerate((own_crests, opp_crests)):
        emblems = [c for c in crests if _i(c.get("faith")) == 0]
        faiths = [c for c in crests if _i(c.get("faith")) > 0]
        for i, crest in enumerate(emblems[:5]):
            b = EMBLEM_OFF + (side * 5 + i) * 3
            _put_u16(buf, b, cat.crest_slot(crest.get("definition") or crest.get("name")))
            cd = crest.get("countdown")
            buf[b + 2] = _c8(_i(cd) + 1) if cd is not None else 0
        for i, crest in enumerate(faiths[:4]):
            b = FAITH_OFF + (side * 4 + i) * 3
            _put_u16(buf, b, cat.crest_slot(crest.get("definition") or crest.get("name")))
            buf[b + 2] = _c8(crest.get("faith"))

    # ---------------- [886,896) reserved ----------------

    # ---------------- [896,976) 己方剩余牌库 40 x u16 LE sorted ----------------
    deck_ids = []
    for entry in (me.get("deck") or []):
        card = entry.get("card") if isinstance(entry, dict) else entry
        cid = card.get("cardId") if isinstance(card, dict) else card
        if cid is not None:
            deck_ids.append(cat.dense_slot(cid))
    deck_ids = sorted(deck_ids[:40])
    for i, slot in enumerate(deck_ids):
        _put_u16(buf, DECK_OFF + i * 2, slot)

    # ---------------- [976,984) choice meta（解锁标志） ----------------
    unlock = ((int(me_turns >= _evo_unlock(is_first)))
              | (int(me_turns >= _sevo_unlock(is_first)) << 1)
              | (int(op_turns >= _evo_unlock(not is_first)) << 2)
              | (int(op_turns >= _sevo_unlock(not is_first)) << 3))
    # obs.rs: +2 cflags, +3 effect_stack_len, +4 unlock, +5/+6 sevo 剩余回合, +7 deck 张数
    buf[CHOICE_META_OFF + 4] = _c8(unlock)
    buf[CHOICE_META_OFF + 5] = _c8(max(0, _sevo_unlock(is_first) - me_turns))
    buf[CHOICE_META_OFF + 6] = _c8(max(0, _sevo_unlock(not is_first) - op_turns))
    buf[CHOICE_META_OFF + 7] = _c8(me.get("deckCount"))

    # ---------------- [1003,1005) 双方 extraPp 已用次数 ----------------
    def extra_uses(player: dict) -> int:
        return int(bool(player.get("extraPpEarlyUsed"))) + int(bool(player.get("extraPpLateUsed")))

    buf[EXTRA_PP_OFF] = _c8(extra_uses(me))
    buf[EXTRA_PP_OFF + 1] = _c8(extra_uses(op))

    return np.frombuffer(bytes(buf), dtype=np.uint8).copy()


# --------------------------------------------------------------------------- #
# 合法动作映射 / 决策器
# --------------------------------------------------------------------------- #
def _sig(action: dict) -> Tuple[Any, ...]:
    return (str(action.get("actionType")), str(action.get("moveKind")),
            _i(action.get("index")), _i(action.get("target")))


def _mode_slot(cat: Catalog, action: dict, logits: np.ndarray, hand_idx: int) -> int:
    """PlayEnhanced / PlayAsAmulet / PlayAsAccelerate / Fuse -> 79 + idx*3 + slot。"""
    cid = _i(action.get("cardId"))
    mk = str(action.get("moveKind") or "")
    modes = cat.play_modes.get(cid, [])
    want = None
    if mk == "PlayEnhanced":
        want = "enhance"
    elif mk == "PlayAsAccelerate":
        want = "accelerate"
    elif mk == "PlayAsAmulet":
        want = "crystallize"
    elif mk == "Fuse":
        # env.rs::special_hand_commands 里 BeginFusion 通常排在最前；
        # 若 bundle 同时给出融合/特殊模式，取该牌已登记模式中 logit 最高者。
        want = None
    candidates: List[int] = []
    for j, mode in enumerate(modes[:3]):
        # 新版 bundle 用 kind，旧版用 mode_type，两者兼容
        mode_kind = mode.get("kind") or mode.get("mode_type")
        if want is None or str(mode_kind) == want:
            candidates.append(j)
    if not candidates:
        candidates = [0, 1, 2]
    lo = max(0, min(ACTION_SIZE - 1, MODE_PLAY_OFFSET + hand_idx * 3))
    return max(candidates, key=lambda j: float(logits[min(ACTION_SIZE - 1, lo + j)]))


def _action_slot(action: dict, cat: Catalog, logits: np.ndarray) -> Optional[int]:
    typ = str(action.get("actionType") or "")
    if typ == "end_turn":
        return END_TURN
    if typ != "move":
        return None
    mk = str(action.get("moveKind") or "")
    idx = _i(action.get("index"))
    target = _i(action.get("target"))
    if idx < 0:
        return None
    if mk == "Play":
        return PLAY_OFFSET + idx if idx < 9 else None
    if mk == "AttackLeader":
        return ATTACK_OFFSET + idx * TARGETS_PER_ATTACKER if idx < 5 else None
    if mk == "Attack":
        if idx >= 5 or target < 0 or target >= 5:
            return None
        return ATTACK_OFFSET + idx * TARGETS_PER_ATTACKER + target + 1
    if mk == "Evolve" or mk == "Act":
        # env.rs: ActivateAmulet 与 Evolve 共用 EVOLVE_OFFSET + board slot
        return EVOLVE_OFFSET + idx if idx < 5 else None
    if mk == "SuperEvolve":
        return SUPER_EVOLVE_OFFSET + idx if idx < 5 else None
    if mk in ("PlayEnhanced", "PlayAsAmulet", "PlayAsAccelerate", "Fuse"):
        if idx >= 9:
            return None
        return MODE_PLAY_OFFSET + idx * 3 + _mode_slot(cat, action, logits, idx)
    if mk == "ExtraPp":
        # 协议说明：ExtraPp 会自动消耗，不可在 SubmitActionRequest 指定
        return None
    return None


def _choice_score(action: dict, slot: int, logits: np.ndarray) -> float:
    """动作本体 logit + 选择候选项的弱先验（choice_logits 区 45..60）。"""
    base = float(logits[slot])
    choices = action.get("choices")
    if not choices:
        return base
    best = 0.0
    for j, c in enumerate(choices[:16]):
        cidx = _i(c)
        # 0 起始相对编号：优先靠前候选，choice_logits 只作为轻微 tie-break
        hint = float(logits[CHOICE_OFFSET + (j % 16)])
        best = max(best, hint - 0.01 * cidx)
    return base + 0.01 * best


# ---- pending choice：把 legalActions 的 choices 还原成 AwaitingChoice 观测再前向 ----
_SELECT_OWN = {"own_unit", "own_board", "all_own_board", "own_board_slot"}
_SELECT_ENEMY = {"enemy_unit", "enemy_board", "all_enemy_board"}
_SELECT_ANY = {"any_unit", "any_board", "all_board", "enemy_unit_or_leader"}
_SELECT_HAND = {"own_hand", "all_own_hand"}
_SELECT_GY = {"own_graveyard_card", "random_own_graveyard_card"}
_TARGET_RE = re.compile(r'"target"\s*:\s*"([a-z_]+)"')

_CHOICE_KIND_CACHE: Dict[int, int] = {}
_CHOICE_SIDE_CACHE: Dict[int, int] = {}


def _choice_profile(cat: Catalog, action: dict) -> Tuple[int, int]:
    """判定 choices 属于哪种 ChoiceKind（返回 (kind, side)；side 1=敌方 0=己方）。"""
    card_id = _i(action.get("cardId"))
    cached = _CHOICE_KIND_CACHE.get(card_id)
    if cached is not None:
        return cached, _CHOICE_SIDE_CACHE.get(card_id, 0)
    blob = json.dumps(cat.rules_by_card.get(card_id, []), ensure_ascii=False) if card_id else "[]"
    label = str(action.get("label") or "")
    targets = set(_TARGET_RE.findall(blob))
    side = 1 if (targets & _SELECT_ENEMY and not (targets & _SELECT_OWN)) else 0
    if '"choose_one"' in blob or "模式" in label or "モード" in label or "模式" in blob:
        kind = CHOICE_KIND_MODE
    elif targets & (_SELECT_ENEMY | _SELECT_OWN | _SELECT_ANY):
        kind = CHOICE_KIND_BOARD
    elif targets & _SELECT_HAND:
        kind = CHOICE_KIND_HAND
    elif targets & _SELECT_GY:
        kind = CHOICE_KIND_GRAVEYARD
    else:
        kind = CHOICE_KIND_GENERIC
    _CHOICE_KIND_CACHE[card_id] = kind
    _CHOICE_SIDE_CACHE[card_id] = side
    return kind, side


def _pending_choice_obs(obs: np.ndarray, kind: int, n_opts: int, src_card_id: Any,
                        slot_map: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
    """返回一个「假 AwaitingChoice」观测副本：字节布局与 obs.rs::encode_v3 对齐。"""
    out = obs.copy()
    out[1] = 2                                         # Phase::AwaitingChoice
    out[27] = _c8(CHOICE_KIND_TAG.get(kind, CHOICE_KIND_TAG[CHOICE_KIND_GENERIC]))
    out[28] = 1                                        # target_count
    out[29] = 0                                        # selected_options
    out[30] = _c8(n_opts)
    src = Catalog.get().dense_slot(src_card_id) if src_card_id else 0
    out[CHOICE_META_OFF] = src & 0xFF
    out[CHOICE_META_OFF + 1] = (src >> 8) & 0xFF
    out[CHOICE_META_OFF + 2] = _c8(CHOICE_KIND_CFLAG.get(kind, 0))
    for i in range(min(16, n_opts)):
        b = CHOICE_REGION_OFF + i * 4
        if slot_map is not None and i < len(slot_map):
            okind, oslot, oslot_card = slot_map[i]
        else:
            okind, oslot, oslot_card = 4, i, 0          # obs.rs: 非实体候选 -> (4, i, 0)
        out[b] = _c8(okind)
        out[b + 1] = _c8(oslot)
        out[b + 2] = oslot_card & 0xFF
        out[b + 3] = (oslot_card >> 8) & 0xFF
    return out


def _pick_choice(net: Any, dev: Any, obs: np.ndarray, state_resp: dict, cat: Catalog,
                 action: dict, choices: List[Any]) -> Tuple[int, float]:
    """对多候选动作单独前向一次，选出最优候选（返回 (候选值, 该候选 logit)）。"""
    n = len(choices)
    kind, side = _choice_profile(cat, action)
    slot_map: Optional[List[Tuple[int, int, int]]] = None
    if kind == CHOICE_KIND_BOARD:
        seat = _i(state_resp.get("yourSeat"))
        battle = state_resp.get("battle") or {}
        me = battle.get("first") if seat == 0 else battle.get("second")
        op = battle.get("second") if seat == 0 else battle.get("first")
        src_board = ((op if side == 1 else me) or {}).get("board") or []
        slot_map = []
        for i in range(n):
            if i < len(src_board) and isinstance(src_board[i], dict):
                c = src_board[i].get("card") or {}
                cid = _i(c.get("cardId") if isinstance(c, dict) else c)
                slot_map.append((1, i + (5 if side == 1 else 0), cat.dense_slot(cid)))
            else:
                slot_map.append((4, i, 0))
    tmp = _pending_choice_obs(obs, kind, n, action.get("cardId"), slot_map)
    t = torch.from_numpy(tmp).unsqueeze(0).to(dev)
    with torch.no_grad():
        out = net.forward_actor(t)
    lg = out[0].detach().float().cpu().numpy().reshape(-1)[:ACTION_SIZE]
    vals = np.asarray(lg[CHOICE_OFFSET:CHOICE_OFFSET + n], dtype=np.float64)
    if vals.size == 0 or not np.isfinite(vals).all():
        return _i(choices[0]), 0.0
    k = int(np.argmax(vals))
    return _i(choices[k]), float(vals[k])


def choose_arena_action(net: Any, dev: Any, state_resp: dict,
                        catalog: Optional[Catalog] = None,
                        exclude: Optional[Iterable[Tuple[Any, ...]]] = None) -> dict:
    """纯神经直出：用 net.forward_actor(obs) 在合法动作里取最高 logit。

    返回可直接用于 POST /api/games/{gameId}/action 的字典（含 expectedSeq）。
    ``exclude`` 用于 400 invalid_choices 之后换乘下一个合法动作。
    """
    if torch is None:
        raise SystemExit("choose_arena_action 需要 torch")
    cat = catalog or Catalog.get()
    obs = battle_to_obs_v3(state_resp, cat)
    t = torch.from_numpy(obs).unsqueeze(0).to(dev)
    with torch.no_grad():
        out = net.forward_actor(t)
    logits = out[0].detach().float().cpu().numpy().reshape(-1)[:ACTION_SIZE]
    if logits.size < ACTION_SIZE:
        raise RuntimeError(f"actor logits 维度异常: {logits.shape}")
    seq = _i(state_resp.get("seq"))
    phase = str(state_resp.get("phase") or "")
    legal = state_resp.get("legalActions") or []
    excluded = set(exclude or ())

    # ---- 换牌阶段：每个 returnIndices -> 4-bit mask -> 45 + m ----
    if phase in ("mulligan_first", "mulligan_second"):
        cands: List[Tuple[float, dict]] = []
        for a in legal:
            if str(a.get("actionType") or "") != "mulligan":
                continue
            choices = [int(_i(x)) for x in (a.get("choices") or [])]
            mask = 0
            for x in choices:
                if 0 <= x < 4:
                    mask |= 1 << x
            slot = CHOICE_OFFSET + mask
            cands.append((float(logits[slot]), {
                "expectedSeq": seq,
                "actionType": "mulligan",
                "returnIndices": choices,
            }))
        if not cands:
            return {"expectedSeq": seq, "actionType": "mulligan", "returnIndices": []}
        return max(cands, key=lambda x: x[0])[1]

    # ---- 主阶段：112 维动作槽位 ----
    cands = []
    for a in legal:
        if not isinstance(a, dict):
            continue
        action = {
            "expectedSeq": seq,
            "actionType": str(a.get("actionType") or "move"),
            "moveKind": a.get("moveKind"),
        }
        if _sig(action) in excluded:
            continue
        slot = _action_slot(a, cat, logits)
        if slot is None:
            continue
        choices = a.get("choices")
        mult = bool(choices) and len(choices) > 1
        if mult:
            # 多候选：构造临时 AwaitingChoice 观测，用选择头（45..60）决定 c0
            c0, best_lg = _pick_choice(net, dev, obs, state_resp, cat, a, choices)
            action["choices"] = [c0]
        elif choices:
            action["choices"] = [_i(choices[0])]
        for k in ("index", "cardId", "target", "targetCardId"):
            if a.get(k) is not None:
                action[k] = _i(a.get(k))
        score = (float(logits[slot]) + 0.01 * best_lg) if mult else _choice_score(a, slot, logits)
        cands.append((score, action))
    if not cands:
        # 兜底：永远可结束回合，保证不会因空候选卡死
        return {"expectedSeq": seq, "actionType": "end_turn"}
    return max(cands, key=lambda x: x[0])[1]


# --------------------------------------------------------------------------- #
# inspect-meta
# --------------------------------------------------------------------------- #
def cmd_inspect_meta(args: argparse.Namespace) -> int:
    cli = ArenaClient(base_url=args.base_url)
    cat = Catalog.get()
    try:
        board = cli.get("/api/leaderboard", scope="agents") or []
        games = cli.get("/api/games", status="finished") or []
    except ArenaError as exc:
        print(f"[inspect-meta] 拉取公开数据失败: {exc}")
        return 2

    top = board[:15]
    print(f"=== 竞技场排行榜 Top-{len(top)}（scope=agents；公开接口）===")
    print(f"{'#':>3} {'Agent':<28} {'职业':<8} {'Elo':>6} {'W/L':>9} {'胜率':>6}")
    for row in top[:10]:
        name = str(row.get("name") or "")[:28]
        cls = str(row.get("deckClass") or "")[:8]
        wl = f"{_i(row.get('wins'))}/{_i(row.get('losses'))}"
        wr = row.get("winRate")
        wr_s = f"{float(wr):.1f}%" if wr not in (None, "") else "-"  # 接口直接给百分比
        print(f"{_i(row.get('rank')):>3} {name:<28} {cls:<8} {_i(row.get('rating')):>6} {wl:>9} {wr_s:>6}")
    elo = [_i(r.get("rating")) for r in top[:10]]
    if elo:
        print(f"Top-10 Elo: min={min(elo)} max={max(elo)} avg={sum(elo)/len(elo):.1f}")
    classes = Counter(str(r.get("deckClass") or "?") for r in top)
    print("Top-15 职业分布: " + ", ".join(f"{k}×{v}" for k, v in classes.most_common()))

    # 前 10 名卡组的 8 位 cardId 在本地 bundle 的命中率
    deck_rows = top[:10]
    hit = miss = 0
    miss_ids: Counter = Counter()
    per_deck: List[Tuple[str, float]] = []
    all_ids: set = set()
    for row in deck_rows:
        ids = [_i(x) for x in (row.get("deckCardIds") or [])]
        all_ids.update(ids)
        h = sum(1 for cid in ids if cid in cat.slot_by_id)
        m = len(ids) - h
        hit += h
        miss += m
        if m:
            miss_ids.update(cid for cid in ids if cid not in cat.slot_by_id)
            per_deck.append((str(row.get("name") or "?"), h / len(ids) if ids else 0.0))
    total = hit + miss
    print(f"\n=== 前 {len(deck_rows)} 名 cardId 命中率（对比本地 bundle.json）===")
    print(f"bundle: {cat.path} (cards={len(cat.cards)}, upstream={cat.raw.get('upstream_commit','?')[:12]})")
    print(f"总卡位命中: {hit}/{total} = {hit/total*100:.1f}%" if total else "无卡组数据")
    print(f"唯一卡 ID: {len(all_ids)}，本地命中 {sum(1 for c in all_ids if c in cat.slot_by_id)}"
          f" / {len(all_ids)}")
    if miss_ids:
        print(f"本地缺失卡 ID（共 {len(miss_ids)} 种，按出现次数）: "
              + ", ".join(f"{cid}×{n}" for cid, n in miss_ids.most_common(20)))
    else:
        print("本地缺失卡 ID: 无（卡池版本一致）")
    if per_deck:
        print("逐卡组命中率（<100%）: "
              + ", ".join(f"{n}={r*100:.0f}%" for n, r in per_deck))

    print(f"\n已结束公开对局: {len(games)} 场（GET /api/games?status=finished）")
    for gm in games[:5]:
        print(f"  {str(gm.get('gameId'))[:8]}  {gm.get('firstAgentName')}({gm.get('firstAgentRating')})"
              f" vs {gm.get('secondAgentName')}({gm.get('secondAgentRating')})"
              f"  winner={gm.get('winnerSeat')} turns={gm.get('turnCount')}"
              f" Δ={gm.get('firstRatingDelta')}/{gm.get('secondRatingDelta')}")
    return 0


# --------------------------------------------------------------------------- #
# register
# --------------------------------------------------------------------------- #
def cmd_register(args: argparse.Namespace) -> int:
    ensure_gitignore()
    user_key = require_user_key()
    cli = ArenaClient(api_key=user_key, base_url=args.base_url)
    try:
        decks = cli.get("/api/deck/user-key") or []
        agents = cli.get("/api/agent/user-key") or []
    except ArenaError as exc:
        print(f"[register] 查询已有牌组/Agent 失败: {exc}")
        return 2

    # 优先按名称复用，避免重复创建
    deck = next((d for d in decks if str(d.get("name")) == args.deck_name), None)
    if deck is None:
        local = next((d for d in load_decks_v6() if str(d.get("id")) == args.deck_id), None)
        if local is None:
            print(f"[register] decks_v6.json 里找不到 id={args.deck_id}")
            return 2
        card_ids = [int(_i(x)) for x in (local.get("card_ids") or [])]
        if len(card_ids) != 40:
            print(f"[register] 牌组 {args.deck_id} 只有 {len(card_ids)} 张卡，官方要求 40 张")
            return 2
        try:
            deck = cli.post("/api/deck/user-key", {"name": args.deck_name, "cardIds": card_ids})
        except ArenaError as exc:
            print(f"[register] 上传牌组失败: {exc}")
            return 2
        print(f"[register] 已上传牌组 {args.deck_name}（40 张官方 8 位 cardId）")
    else:
        print(f"[register] 牌组 {args.deck_name} 已存在，复用 id={deck.get('id')}")

    agent = next((a for a in agents if str(a.get("name")) == args.agent_name), None)
    try:
        if agent and agent.get("apiKey"):
            api_key = str(agent["apiKey"])
            print(f"[register] Agent {args.agent_name} 已存在，复用现有专用金鑰（前缀 {key_prefix(api_key)}）")
        elif agent:
            idx = _i(agent.get("agentIndex"))
            if idx <= 0:
                print("[register] 已有 Agent 缺少有效 agentIndex，无法轮换金鑰")
                return 2
            resp = cli.post(f"/api/agent/user-key/{idx}/rotate-key", {}) or {}
            api_key = str(resp.get("apiKey") or "")
            agent = resp.get("agent") or agent
            print(f"[register] 已轮换 Agent 专用金鑰（前缀 {key_prefix(api_key)}）")
        else:
            resp = cli.post("/api/agent/user-key", {
                "name": args.agent_name,
                "savedDeckId": deck.get("id"),
            }) or {}
            api_key = str(resp.get("apiKey") or "")
            agent = resp.get("agent") or {}
            print(f"[register] 已创建 Agent {args.agent_name}（前缀 {key_prefix(api_key)}）")
    except ArenaError as exc:
        print(f"[register] 创建/绑定 Agent 失败: {exc}")
        return 2
    if not api_key:
        print("[register] 服务端未返回 apiKey，注册未完成")
        return 2

    save_agent_credential(api_key, {
        "agentName": args.agent_name,
        "agentId": agent.get("id"),
        "agentIndex": agent.get("agentIndex"),
        "deckName": args.deck_name,
        "deckId": deck.get("id"),
        # user key 不写入文件，也不打印
    })
    print(f"[register] Agent: {agent.get('name')} / deck={agent.get('deckClass')} / Elo={agent.get('rating')}")
    return 0


# --------------------------------------------------------------------------- #
# 公开 spectate -> 合成 GameStateResponse（离线自测用）
# --------------------------------------------------------------------------- #
def spectate_to_state(frame: dict, spectate: dict, seat: int) -> dict:
    """把公开观战帧适配成 GameStateResponse 形状（只用于离线验证）。"""
    p_first, p_second = frame.get("first") or {}, frame.get("second") or {}
    me_pub = p_first if seat == 0 else p_second
    op_pub = p_second if seat == 0 else p_first
    me_hand = frame.get("firstHand") if seat == 0 else frame.get("secondHand")
    op_hand = frame.get("secondHand") if seat == 0 else frame.get("firstHand")

    def conv_player(pub: dict, hand: Optional[list], is_second: bool) -> dict:
        board = []
        for bc in pub.get("board") or []:
            d = dict(bc)
            d["card"] = {"cardId": _i(d.get("cardId")), "form": "base"}
            d["keywords"] = _kw_names_to_api(d.get("keywords"))
            if str(d.get("type")) == "follower":
                d["damage"] = max(0, _i(d.get("maxDefense")) - _i(d.get("defense")))
            board.append(d)
        crests = [{
            "definition": str(c.get("name") or ""),
            "countdown": c.get("countdown"),
            "stage": _i(c.get("stage")),
            "faith": _i(c.get("faith")),
            "usedThisTurn": False,
        } for c in (pub.get("crests") or [])]
        destroyed = [{"cardId": _i(x), "form": "base"} for x in pub.get("destroyedFollowerCardIds") or []]
        out = {
            "isSecond": is_second,
            "life": pub.get("life"), "maxLife": pub.get("maxLife"),
            "maxPp": pub.get("maxPp"), "pp": pub.get("pp"),
            "turnCount": pub.get("turnCount"),
            "ep": pub.get("ep"), "sep": pub.get("sep"),
            "evolvedThisTurn": any(x.get("isEvolved") and x.get("playedThisTurn") for x in board),
            "extraPpEarlyUsed": False, "extraPpLateUsed": False,
            "extraPpUsedThisTurn": False, "extraPpSpentThisTurn": False,
            "actedThisTurn": False, "actedEvidenceThisTurn": False,
            "attackedLeaderThisTurn": False, "attackedLeaderPrevTurn": False,
            "combo": pub.get("combo"), "rally": pub.get("rally"),
            "subjectsEntered": 0, "deckFollowerBuff": 0,
            "destroyedCountAtTurnStart": 0, "playedOrigCostMask": 0,
            "handCount": pub.get("handCount"), "deckCount": pub.get("deckCount"),
            "graveyardCount": pub.get("graveyardCount"), "banishedCount": pub.get("banishedCount"),
            "initialDeck": destroyed[:40],
            "artifactKinds": [{"cardId": _i(x), "form": "base"}
                              for x in pub.get("artifactKindCardIds") or []],
            "destroyedFollowers": destroyed,
            "publicSpent": [],
            "board": board,
            "crests": crests,
            "hand": None,
            "deck": None,
            "publicHand": None,
        }
        if hand is not None:
            out["hand"] = [{
                "card": {"cardId": _i(h.get("cardId")), "form": "base"},
                "boosts": _i(h.get("boosts")), "costModifier": -_i(h.get("costDiscount")),
                "atkMod": _i(h.get("atkMod")), "defMod": _i(h.get("defMod")),
                "kwMod": _kw_names_to_api(h.get("keywords")),
                "fused": bool(h.get("fused")), "fusedThisTurn": bool(h.get("fusedThisTurn")),
                "lastWordLost": False, "tempCostDelta": 0,
            } for h in hand]
        return out

    battle = {
        "first": conv_player(p_first, me_hand if seat == 0 else op_hand, False),
        "second": conv_player(p_second, op_hand if seat == 0 else me_hand, True),
        "current": _i(frame.get("turnCount")) % 2,
        "totalTurns": _i(frame.get("turnCount")),
        "turnLimit": 80,
        "winner": spectate.get("winnerSeat"),
        "isDraw": False,
        "isBothLose": False,
    }
    # 构造一组典型合法动作，确保自测覆盖 Play / AttackLeader / end_turn
    me = battle["first"] if seat == 0 else battle["second"]
    legal: List[dict] = []

    def la(typ: str, mk: Any = None, idx: Any = None, cid: Any = None,
           target: Any = None, choices: Any = None, label: str = "") -> dict:
        return {
            "actionType": typ, "moveKind": mk, "index": idx, "cardId": cid,
            "cardName": None, "target": target, "targetCardId": None,
            "targetCardName": None, "choices": choices, "label": label,
        }

    legal.append(la("end_turn", None, None, None, None, None, "结束回合"))
    for i, h in enumerate(me.get("hand") or []):
        cid = _i((h.get("card") or {}).get("cardId"))
        legal.append(la("move", "Play", i, cid, None, None, f"打出#{i}:{cid}"))
        if cid in Catalog.get().fusion_ids:
            legal.append(la("move", "Fuse", i, cid, None, [0], f"融合#{i}"))
    for i, bc in enumerate(me.get("board") or []):
        if str(bc.get("type")) == "follower":
            legal.append(la("move", "AttackLeader", i, _i((bc.get("card") or {}).get("cardId")),
                            None, None, f"攻击主战者#{i}"))
    return {
        "gameId": spectate.get("gameId"),
        "status": spectate.get("status") or "finished",
        "phase": frame.get("phase") or "playing",
        "seq": _i(frame.get("seq")),
        "yourSeat": seat,
        "isYourTurn": True,
        "battle": battle,
        "legalActions": legal,
        "rulesVersion": 4,
    }


def synthetic_state(cat: Catalog) -> dict:
    """构造一个包含手牌/场面/牌库/墓地/纹章的典型状态（无网络依赖）。"""
    sample_ids = [cid for cid in list(cat.slot_by_id)[:40]]
    cid_a, cid_b = sample_ids[0], sample_ids[1]
    cid_follower = next((cid for cid in sample_ids if cat.card_type(cid) == "随从"), cid_a)

    def hand_card(cid: Any, i: int) -> dict:
        return {
            "card": {"cardId": cid, "form": "base"},
            "boosts": i, "costModifier": 0, "atkMod": i, "defMod": 0,
            "kwMod": 1 << 1, "fused": i == 0, "fusedThisTurn": i == 0,
            "lastWordLost": False, "tempCostDelta": 0,
        }

    def player(is_second: bool, life: int, is_me: bool) -> dict:
        board = [{
            "type": "follower", "card": {"cardId": cid_follower, "form": "base"},
            "attack": 3, "maxDefense": 3, "damage": 1,
            "isEvolved": True, "isSuperEvolved": False, "playedThisTurn": False,
            "attacksThisTurn": 0, "tempAtk": 0, "cantAttack": False,
            "tempAttack2": False, "tempStealth": False, "keywords": 1 << 2,
            "markedForDestroy": False, "abilitiesLost": False, "lastWordLost": False,
            "fused": False, "stage": 0, "usedThisTurn": False,
        }]
        p = {
            "isSecond": is_second, "life": life, "maxLife": 20, "maxPp": 10,
            "pp": 7, "turnCount": 7, "ep": 2, "sep": 2,
            "evolvedThisTurn": False, "extraPpEarlyUsed": True, "extraPpLateUsed": False,
            "extraPpUsedThisTurn": False, "extraPpSpentThisTurn": False,
            "actedThisTurn": False, "actedEvidenceThisTurn": False,
            "attackedLeaderThisTurn": False, "attackedLeaderPrevTurn": False,
            "combo": 3, "rally": 5, "subjectsEntered": 2, "deckFollowerBuff": 0,
            "destroyedCountAtTurnStart": 0, "playedOrigCostMask": 0,
            "handCount": 3, "deckCount": 20, "graveyardCount": 2, "banishedCount": 1,
            "initialDeck": [{"cardId": c, "form": "base"} for c in sample_ids[:3]],
            "artifactKinds": [],
            "destroyedFollowers": [{"cardId": cid_b, "form": "base"}],
            "publicSpent": [{"cardId": cid_a, "form": "base"}],
            "board": board,
            "crests": [{"definition": "test_crest", "countdown": 2, "stage": 0,
                        "faith": 0, "usedThisTurn": False}],
        }
        if is_me:
            p["hand"] = [hand_card(cid_a, 0), hand_card(cid_b, 1), hand_card(cid_follower, 2)]
            p["deck"] = [{"card": {"cardId": c, "form": "base"}, "atkOffset": 0,
                          "defOffset": 0, "costMod": 0, "boosts": 0}
                         for c in sample_ids[:20]]
        return p

    battle = {
        "first": player(False, 18, True), "second": player(True, 20, False),
        "current": 0, "totalTurns": 14, "turnLimit": 80,
        "winner": None, "isDraw": False, "isBothLose": False,
    }
    legal = [
        {"actionType": "end_turn", "moveKind": None, "index": None, "cardId": None,
         "cardName": None, "target": None, "targetCardId": None, "targetCardName": None,
         "choices": None, "label": "结束回合"},
        {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": cid_a,
         "cardName": None, "target": None, "targetCardId": None, "targetCardName": None,
         "choices": None, "label": "打出"},
        {"actionType": "move", "moveKind": "AttackLeader", "index": 0, "cardId": cid_follower,
         "cardName": None, "target": None, "targetCardId": None, "targetCardName": None,
         "choices": None, "label": "打脸"},
    ]
    return {
        "gameId": "offline-synthetic", "status": "playing", "phase": "playing",
        "seq": 42, "yourSeat": 0, "isYourTurn": True, "battle": battle,
        "legalActions": legal, "rulesVersion": 4,
    }


def check_obs(obs: np.ndarray, label: str) -> None:
    assert isinstance(obs, np.ndarray), f"{label}: 不是 ndarray"
    assert obs.shape == (OBS_SIZE,), f"{label}: shape={obs.shape}"
    assert obs.dtype == np.uint8, f"{label}: dtype={obs.dtype}"
    raw = obs.astype(np.float64)
    assert np.isfinite(raw).all(), f"{label}: 出现 NaN/Inf"
    assert int(raw.min()) >= 0 and int(raw.max()) <= 255, f"{label}: 越界"


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def _choice_probe(net: Any, dev: Any, cat: Catalog, state: dict,
                  card_id: int = 10954120, n: int = 2) -> Tuple[float, List[float]]:
    """构造「伽罗塔德VS泽特」双模式候选的 AwaitingChoice 观测，检查选择头区分度。"""
    obs = battle_to_obs_v3(state, cat)
    tmp = _pending_choice_obs(obs, CHOICE_KIND_MODE, n, card_id, None)
    t = torch.from_numpy(tmp).unsqueeze(0).to(dev)
    with torch.no_grad():
        out = net.forward_actor(t)
    lg = out[0].detach().float().cpu().numpy().reshape(-1)[:ACTION_SIZE]
    vals = [float(v) for v in lg[CHOICE_OFFSET:CHOICE_OFFSET + n]]
    return (max(vals) - min(vals) if vals else 0.0), [round(v, 4) for v in vals]
def cmd_self_test(args: argparse.Namespace) -> int:
    if torch is None:
        print("[self-test] 需要 torch，请在含 torch 的解释器里运行")
        return 2
    cat = Catalog.get()
    states: List[Tuple[str, dict]] = [("synthetic", synthetic_state(cat))]

    # --spec：直接读本地回放（离线可用），取前/中/后三个 playing 帧
    spec = getattr(args, "spec", None)
    if spec:
        path = Path(spec)
        if not path.is_absolute():
            path = HERE / path
        sp = json.loads(path.read_text(encoding="utf-8"))
        frames = [f for f in (sp.get("replayFrames") or []) if f.get("phase") == "playing"]
        picked = [frames[0], frames[len(frames) // 2], frames[-1]] if len(frames) >= 3 else frames
        for fr in picked:
            states.append((f"spec:{path.stem}:seq{fr.get('seq')}", spectate_to_state(fr, sp, 0)))
        print(f"[self-test] 已加载本地回放 {path.name}，{len(picked)} 帧（playing 共 {len(frames)} 帧）")

    # 尝试拉一局真实公开战报（失败时仍用合成局面完成离线验收）
    try:
        cli = ArenaClient(base_url=args.base_url)
        games = cli.get("/api/games", status="finished") or []
        if games:
            gid = str(games[0].get("gameId"))
            sp = cli.get(f"/api/games/{gid}/spectate") or {}
            frames = [f for f in (sp.get("replayFrames") or []) if f.get("phase") == "playing"]
            if frames:
                fr = frames[len(frames) // 2]
                states.append((f"spectate:{gid[:8]}", spectate_to_state(fr, sp, 0)))
                print(f"[self-test] 已取得真实公开战报 {gid[:8]}，帧 seq={fr.get('seq')}")
    except Exception as exc:
        print(f"[self-test] 公开战报不可用（{type(exc).__name__}），改用合成局面")

    for label, state in states:
        obs = battle_to_obs_v3(state, cat)
        check_obs(obs, label)
        battle = state.get("battle") or {}
        seat = _i(state.get("yourSeat"))
        me = battle.get("first") if seat == 0 else battle.get("second")
        me = me or {}
        op = (battle.get("second") if seat == 0 else battle.get("first")) or {}
        print(f"[self-test] {label}: obs OK nonzero={int(np.count_nonzero(obs))} "
              f"g17={obs[17]}(gy={_i(me.get('graveyardCount'))}) "
              f"g18={obs[18]}(gy_op={_i(op.get('graveyardCount'))}) "
              f"g19={obs[19]}(rally={_i(me.get('rally'))}) "
              f"g20={obs[20]}(combo={_i(me.get('combo'))}) "
              f"g25={obs[25]}(sigils={_earth_sigils(me)}) "
              f"g27..30={tuple(int(x) for x in obs[27:31])}")

    dev = torch.device(args.device)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))  # 避免和训练抢 CPU
    models = [
        ("v7_s3c", args.model_v7),
        ("v8_warmstart", args.model_v8),
    ]
    from net_v7 import load_net_any  # 兼容 v6/v7/v8 checkpoint

    ok = True
    for name, path in models:
        p = Path(path)
        if not p.is_absolute():
            p = HERE / p
        if not p.exists():
            print(f"[self-test] {name}: 跳过（找不到 {p.name}）")
            continue
        try:
            net = load_net_any(str(p), dev)
        except Exception as exc:
            print(f"[self-test] {name}: 加载失败 {type(exc).__name__}: {str(exc)[:120]}")
            ok = False
            continue
        for label, state in states:
            obs = battle_to_obs_v3(state, cat)
            t = torch.from_numpy(obs).unsqueeze(0).to(dev)
            with torch.no_grad():
                logits, vpub, _ = net.forward_actor(t)
            lg = logits[0].detach().float().cpu().numpy()
            if lg.shape != (ACTION_SIZE,) or not np.isfinite(lg).all():
                print(f"[self-test] {name}/{label}: logits 异常 shape={lg.shape}")
                ok = False
                continue
            decision = choose_arena_action(net, dev, state, cat)
            print(f"[self-test] {name}/{label}: logits[0]={lg[0]:+.3f} "
                  f"argmax={int(lg.argmax())} v_pub={float(vpub[0]):+.3f} "
                  f"decision={decision.get('actionType')}/{decision.get('moveKind')} "
                  f"idx={decision.get('index')} choices={decision.get('choices')}")
        # 选择头区分度：构造 10954120（伽罗塔德VS泽特）双模式候选的 AwwaitingChoice 观测
        spread, vals = _choice_probe(net, dev, cat, states[0][1])
        print(f"[self-test] {name}/choice-head: logits[45..47]={vals} spread={spread:+.4f} "
              f"{'有区分度' if spread > 1e-3 else '仍为常数（异常）'}")

    # ---- PIMC 桥接离线验收：遍历 spec 全部 playing 帧 ----
    if getattr(args, "pimc", False):
        ok = _pimc_selftest(args, cat, dev) and ok
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# play：对战主循环
# --------------------------------------------------------------------------- #
def _pimc_selftest(args: argparse.Namespace, cat: Catalog, dev) -> bool:
    """PIMC 桥接离线验收：遍历 spec 全部 playing 帧，统计 LiveSpec 构建 /
    analyze / 动作映射的成功率。仅用于离线，不触网。"""
    from arena_pimc import PimcBridge, build_live_spec

    spec_path = getattr(args, "spec", None)
    if not spec_path:
        print("[pimc-test] 未提供 --spec，跳过 PIMC 离线验收")
        return False
    path = Path(spec_path)
    if not path.is_absolute():
        path = HERE / path
    sp = json.loads(path.read_text(encoding="utf-8"))
    frames = [f for f in (sp.get("replayFrames") or []) if f.get("phase") == "playing"]
    if not frames:
        print(f"[pimc-test] {path.name} 没有 playing 帧，跳过")
        return False
    model = Path(args.model_v8)
    if not model.is_absolute():
        model = HERE / model
    try:
        bridge = PimcBridge(str(model), dev, threads=max(1, int(args.pimc_threads)))
    except Exception as exc:
        print(f"[pimc-test] PimcBridge 初始化失败：{type(exc).__name__}: {exc}")
        return False

    built = built_fail = skipped = 0
    for fr in frames:
        state = spectate_to_state(fr, sp, 0)
        notes: List[str] = []
        try:
            build_live_spec(state, cat, notes)
            built += 1
        except Exception as exc:
            built_fail += 1
            if built_fail <= 3:
                print(f"[pimc-test] spec 构建失败 seq={fr.get('seq')}: "
                      f"{type(exc).__name__}: {str(exc)[:160]}")
        t0 = time.perf_counter()
        dec = bridge.choose(state, cat, None, dev)
        dt = (time.perf_counter() - t0) * 1000.0
        if built_fail <= 3 and notes and fr is frames[0]:
            print(f"[pimc-test] 首帧 note: {sorted(set(notes))[:6]}")
        if len(bridge.ms) <= 3 or dec is None and bridge.hits == 0:
            print(f"[pimc-test] seq={fr.get('seq')} -> "
                  f"{'命中' if dec else '回退'} {dt:.0f}ms {dec or ''}")
        if bridge.misses > 30:
            break

    st = bridge.stats()
    print(f"[pimc-test] {path.name}: 帧数 {len(frames)}（轮到视角方 {len(frames) - skipped}，"
          f"跳过 {skipped}），LiveSpec 构建 {built} 成功 / "
          f"{built_fail} 失败；PIMC 命中 {st['hits']} 回退 {st['misses']}"
          f"（{st['hit_rate']}%）；单步均耗 {st['ms_mean']}ms p95={st['ms_p95']}ms "
          f"max={st['ms_max']}ms；回退原因 {st['fallbacks']}")
    hard_fail = sum(v for k, v in st["fallbacks"].items() if k.startswith("exc:"))
    ok = built_fail == 0 and hard_fail == 0 and st["hits"] > 0
    print(f"[pimc-test] 结论：{'通过（无构建/运行异常）' if ok else '未通过'}")
    return ok


def _state_after_submit(client: ArenaClient, game_id: str, action: dict,
                        alternatives: List[dict], logger,
                        fallback_fn: Optional[Any] = None) -> Optional[dict]:
    """提交动作；400 invalid_choices 时补 [c0,0]、用 exclude 选次优合法动作，最后才降级 end_turn。"""
    path = f"/api/games/{game_id}/action"
    variants: List[dict] = [action]
    if action.get("choices") and len(action["choices"]) == 1:
        patched = dict(action)
        patched["choices"] = [int(action["choices"][0]), 0]
        variants.append(patched)
    variants.extend(alternatives)

    failed_sigs: set = set()
    seq = _i(action.get("expectedSeq"))
    attempt_idx = 0

    def _is_choice_err(exc: ArenaError) -> bool:
        return exc.code in ("invalid_choices", "invalid_choice", "bad_choices") or (
            exc.status == 400 and "choice" in str(exc.code).lower()
        )

    for variant in variants:
        payload = {k: v for k, v in variant.items() if not k.startswith("_")}
        if payload.get("actionType") == "end_turn" and fallback_fn is not None:
            # 降级到 end_turn 前，优先通过 choose_arena_action(..., exclude=failed_sigs) 尝试次优合法动作
            for _ in range(2):
                try:
                    alt = fallback_fn(failed_sigs)
                except Exception:
                    break
                if not isinstance(alt, dict) or alt.get("actionType") == "end_turn":
                    break
                sig = _sig(alt)
                if sig in failed_sigs:
                    break
                alt_payload = {k: v for k, v in alt.items() if not k.startswith("_")}
                try:
                    resp = client.post(path, alt_payload)
                    logger.append({"event": "action_recovered", "attempt": attempt_idx,
                                   "via": "exclude_fallback", "action": alt_payload})
                    print(f"[play] 次优合法动作提交成功（exclude={len(failed_sigs)}）")
                    return resp
                except ArenaError as exc:
                    if _is_choice_err(exc):
                        failed_sigs.add(sig)
                        logger.append({"event": "invalid_choices", "attempt": attempt_idx,
                                       "error": exc.code, "message": exc.message,
                                       "action": alt_payload})
                        attempt_idx += 1
                        continue
                    raise
        try:
            resp = client.post(path, payload)
            if attempt_idx:
                logger.append({"event": "action_recovered", "attempt": attempt_idx, "action": payload})
                print(f"[play] 第 {attempt_idx+1} 个候选动作提交成功（已记录降级日志）")
            return resp
        except ArenaError as exc:
            if _is_choice_err(exc):
                if payload.get("actionType") == "move":
                    failed_sigs.add(_sig(payload))
                logger.append({"event": "invalid_choices", "attempt": attempt_idx,
                               "error": exc.code, "message": exc.message,
                               "action": payload})  # 不含任何密钥
                print(f"[play] 400 {exc.code}，尝试备选动作 {attempt_idx+1}")
                attempt_idx += 1
                continue
            raise
    logger.append({"event": "submit_failed_all_variants", "seq": seq})
    print("[play] 所有候选动作都被拒绝，本回合改为等待下一次状态刷新")
    return None


def cmd_play(args: argparse.Namespace) -> int:
    if torch is None:
        print("[play] 需要 torch，请在含 torch 的解释器里运行")
        return 2
    ensure_gitignore()
    key, agent_index = load_agent_credential(args.agent_index)
    client = ArenaClient(api_key=key, agent_index=agent_index, base_url=args.base_url, timeout=18.0)
    print(f"[play] 使用 Agent 凭据（前缀 {key_prefix(key)}），device={args.device}，不打印密钥")

    dev = torch.device(args.device)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))
    from net_v7 import load_net_any
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = HERE / model_path
    if not model_path.exists():
        print(f"[play] 找不到模型 {model_path}")
        return 2
    net = load_net_any(str(model_path), dev)
    cat = Catalog.get()

    bridge = None
    if getattr(args, "pimc", False):
        try:
            from arena_pimc import PimcBridge
            bridge = PimcBridge(str(model_path), dev, threads=max(1, int(args.pimc_threads)))
            print(f"[play] PIMC 已启用：threads={args.pimc_threads} "
                  f"model={model_path.name}（Stage 0 EXP）")
        except Exception as exc:
            print(f"[play] PIMC 初始化失败，本局降级纯神经：{type(exc).__name__}: {exc}")
            bridge = None

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"games": 0, "win": 0, "loss": 0, "unknown": 0, "elo": 0,
             "first": 0, "first_win": 0, "second": 0, "second_win": 0,
             "invalid": 0, "errors": 0}
    t_start = time.time()
    game_no = 0
    while True:
        if args.games and game_no >= args.games:
            break
        stop_file = HERE / ".arena_stop"
        if stop_file.exists():
            try:
                stop_file.unlink()      # 软停止开关：建空文件即可「本局打完即停」
            except OSError:
                pass
            print("[play] 检测到 .arena_stop，已在两局之间优雅退出（本局战绩已落盘）")
            break
        if args.max_sec and (time.time() - t_start) >= args.max_sec:
            print(f"[play] 已达 --max-sec={args.max_sec}s，停止接新局")
            break
        game_no += 1
        label = f"{game_no}/{args.games}" if args.games else f"{game_no}/∞"
        print(f"[play] === 第 {label} 局 ===")
        join = {}
        join_err = 0
        while True:
            try:
                join = client.post("/api/join-game", {}) or {}
                break
            except ArenaError as exc:
                if exc.status in (401, 403):
                    print(f"[play] 凭据失效({exc.status})，中止")
                    return 2
                join_err += 1
                stats["errors"] += 1
                if join_err > 20:
                    print(f"[play] join-game 连续失败 {join_err} 次，中止")
                    return 2
                wait = 15 if join_err <= 5 else 30
                print(f"[play] join-game 失败({join_err}/20): {exc}，{wait}s 后重试")
                time.sleep(wait)
        deadline = time.time() + args.match_timeout
        while str(join.get("status")) == "waiting":
            poll_path = str(join.get("pollPath") or "").strip()
            if "/api" in poll_path:
                poll = poll_path[poll_path.index("/api"):]
            elif poll_path.startswith("/"):
                poll = "/api" + poll_path
            elif poll_path:
                poll = "/api/" + poll_path.lstrip("/")     # 规范：pollPath 相对 /api
            else:
                poll = "/api/join-game"                   # 缺 pollPath 时重发 join 刷新待机
            print(f"[play] 排队中（{poll}），{args.poll_wait}s 后轮询...")
            time.sleep(args.poll_wait)
            if time.time() > deadline:
                deadline = time.time() + args.match_timeout
                print(f"[play] 排队超过 {args.match_timeout:.0f}s，延长一个窗口继续等")
            try:
                join = client.post(poll, {}) or {}
                join_err = 0
            except ArenaError as exc:
                if exc.status in (401, 403):
                    print(f"[play] 凭据失效({exc.status})，中止")
                    return 2
                join_err += 1
                stats["errors"] += 1
                if join_err > 20:
                    print(f"[play] 配对轮询连续失败 {join_err} 次，中止")
                    return 2
                wait = 15 if join_err <= 5 else 30
                print(f"[play] 轮询配对失败({join_err}/20): {exc}，{wait}s 后重试")
                time.sleep(wait)
                continue
        game_id = str(join.get("gameId") or "")
        if not game_id:
            print("[play] 配对成功但没有 gameId")
            return 2
        seat = _i(join.get("seat"))
        print(f"[play] 配对成功 game={game_id[:8]} seat={seat} "
              f"opponent={join.get('opponentName')} Elo={join.get('opponentRating')}")
        if bridge is not None:
            try:
                bridge_seed = int(game_id.replace("-", "")[:8], 16)
            except Exception:
                bridge_seed = 20261215 + game_no
            bridge.reset_game(seed=bridge_seed)

        log: List[dict] = [{
            "event": "match", "gameId": game_id, "seat": seat,
            "opponentName": join.get("opponentName"),
            "opponentRating": _i(join.get("opponentRating")),
            "model": str(model_path.name), "device": args.device,
        }]
        turn_seen: Optional[Tuple[Any, ...]] = None
        turn_steps: int = 0
        state: Optional[dict] = None
        steps = 0
        read_fail = 0
        net_timeouts = 0
        result = "unknown"
        while steps < args.max_steps:
            steps += 1
            try:
                state = client.get(f"/api/games/{game_id}/state")
            except ArenaError as exc:
                read_fail += 1
                net_timeouts += 1
                log.append({"event": "network_error", "where": "state", "code": exc.code, "message": exc.message})
                print(f"[play] 读取状态失败({read_fail}/6): {exc}")
                if read_fail >= 6:
                    break
                time.sleep(2.0)
                continue
            read_fail = 0
            if not state:
                break
            status = str(state.get("status"))
            phase = str(state.get("phase"))
            # 按「回合」而不是 seq 重置护栏：seq 每提交一步都会变，不能用来计步
            turn_key = (_i(state.get("yourSeat")), _i((state.get("battle") or {}).get("totalTurns")))
            if turn_key != turn_seen:
                turn_seen = turn_key
                turn_steps = 0
            if status == "finished" or phase == "finished":
                battle = state.get("battle") or {}
                winner = battle.get("winner")
                win = (winner is not None and _i(winner) == seat)
                result = "win" if win else "loss"
                print(f"[play] 对局结束: winner={winner} seat={seat} "
                      f"{'胜利' if win else '未胜（含平局/双败）'}")
                break
            if not state.get("isYourTurn"):
                time.sleep(args.poll_interval)
                continue

            seq = _i(state.get("seq"))
            # 防死循环护栏：同回合提交超过 40 步强制结束回合
            if turn_steps >= 40:
                decision = {"expectedSeq": seq, "actionType": "end_turn"}
                print("[play] 本回合已达 40 步上限，强制 end_turn")
            else:
                decision = None
                legal_now = state.get("legalActions") or []
                if bridge is not None and phase == "playing" and len(legal_now) > 1:
                    try:
                        decision = bridge.choose(state, cat, net, dev)
                    except Exception as exc:      # 桥接层任何意外都不打断对局
                        stats["errors"] += 1
                        print(f"[play] PIMC 异常，回退纯神经：{type(exc).__name__}: {exc}")
                        decision = None
                if decision is None:
                    decision = choose_arena_action(net, dev, state, cat)
            alternatives = []
            if decision.get("actionType") == "move":
                # 备选：无 choices 变体（仅原动作带 choices 时）+ 兜底 end_turn（其前优先 exclude 次优动作）
                if decision.get("choices") is not None:
                    alternatives.append({**decision, "choices": None})
                alternatives.append({"expectedSeq": seq, "actionType": "end_turn"})
            print(f"[play] seq={seq} phase={phase} -> {decision.get('actionType')} "
                  f"{decision.get('moveKind') or ''} idx={decision.get('index')} "
                  f"choices={decision.get('choices')}")
            log.append({"event": "decision", "seq": seq, "phase": phase,
                        "decision": {k: v for k, v in decision.items() if not k.startswith("_")}})
            try:
                fallback_fn = (lambda excl, _s=state: choose_arena_action(net, dev, _s, cat, exclude=excl)) \
                    if decision.get("actionType") == "move" else None
                nxt = _state_after_submit(client, game_id, decision, alternatives, log, fallback_fn=fallback_fn)
            except ArenaError as exc:
                if exc.status == 0 or str(exc.code).startswith("network"):
                    # 网络层失败（超时/断连），动作可能已落地：不重发，回到循环重读状态
                    net_timeouts += 1
                    log.append({"event": "network_error", "where": "submit", "code": exc.code, "message": exc.message})
                    print(f"[play] 提交网络异常，重读状态确认：{exc}")
                    time.sleep(2.0)
                    continue
                print(f"[play] 提交动作失败: {exc}")
                break
            turn_steps += 1     # 只在提交成功后计步
            if nxt and isinstance(nxt, dict):
                state = nxt
                if str(nxt.get("status")) == "finished":
                    battle = nxt.get("battle") or {}
                    result = "win" if _i(battle.get("winner"), -1) == seat else "loss"
                    print(f"[play] 对局结束（提交后）: winner={battle.get('winner')}")
                    break
            else:
                time.sleep(args.poll_interval)

        # Elo 变化：公开观战接口带 firstRatingDelta / secondRatingDelta（最多 3 次短重试，间隔 2s）
        delta = 0
        sp = None
        last_sp_exc: Optional[ArenaError] = None
        for attempt in range(3):
            try:
                sp = client.get(f"/api/games/{game_id}/spectate") or {}
                last_sp_exc = None
                if sp.get("firstRatingDelta") is not None or sp.get("secondRatingDelta") is not None:
                    break
            except ArenaError as exc:
                last_sp_exc = exc
            if attempt < 2:
                time.sleep(2.0)
        if sp is not None:
            d1, d2 = _i(sp.get("firstRatingDelta")), _i(sp.get("secondRatingDelta"))
            delta = d1 if seat == 0 else d2
            print(f"[play] Elo 变化: {delta:+d}（先攻 {d1:+d} / 后攻 {d2:+d}）")
            log.append({"event": "result", "winnerSeat": sp.get("winnerSeat"),
                        "ratingDelta": delta, "firstRatingDelta": d1, "secondRatingDelta": d2,
                        "networkErrors": net_timeouts})
        else:
            print(f"[play] 无法读取 Elo 变化: {last_sp_exc}")
            log.append({"event": "result", "winnerSeat": None, "ratingDelta": 0,
                        "networkErrors": net_timeouts})
        if bridge is not None:
            g_st = bridge.game_stats()
            log.append({"event": "pimc", **g_st})
            print(f"[play] 本局 PIMC: hit={g_st['hits']}/{g_st['hits'] + g_st['misses']} "
                  f"({g_st['hit_rate']}%) idle={g_st['idle']} "
                  f"ms_mean={g_st['ms_mean']}ms fallbacks={g_st['fallbacks']} "
                  f"notes={g_st['notes']} net_err={net_timeouts}")
        out = LOG_DIR / f"{game_id}.json"
        out.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[play] 战报已保存: {out}（共 {len(log)} 条记录，无密钥明文）")

        # ---- 累计战绩 ----
        stats["games"] += 1
        if result == "win":
            stats["win"] += 1
        elif result == "loss":
            stats["loss"] += 1
        else:
            stats["unknown"] += 1
        if seat == 0:
            stats["first"] += 1
            stats["first_win"] += int(result == "win")
        else:
            stats["second"] += 1
            stats["second_win"] += int(result == "win")
        stats["elo"] += _i(delta)
        stats["invalid"] += sum(1 for e in log if e.get("event") == "invalid_choices")
        mins = (time.time() - t_start) / 60.0
        line = (f"[play] 累计 {stats['win']}-{stats['loss']}（{stats['games']} 局），"
                f"净 Elo Δ {stats['elo']:+d}，已运行 {mins:.1f} min")
        if bridge is not None:
            br = bridge.stats()
            line += (f"，PIMC 命中 {br['hit_rate']}%，单步均耗 {br['ms_mean']}ms")
        print(line)
        if not (args.games and game_no >= args.games):
            time.sleep(args.poll_interval)

    print("[play] ===== 本次挂机汇总 =====")
    total = stats["games"]
    wr = (stats["win"] / total * 100) if total else 0.0
    print(f"[play] 总局数 {total}，胜 {stats['win']} 负 {stats['loss']} 未知 {stats['unknown']}，"
          f"胜率 {wr:.1f}%，净 Elo Δ {stats['elo']:+d}")
    if stats["first"] or stats["second"]:
        fwr = stats["first_win"] / stats["first"] * 100 if stats["first"] else 0.0
        swr = stats["second_win"] / stats["second"] * 100 if stats["second"] else 0.0
        print(f"[play] 先手 {stats['first']} 局 {stats['first_win']} 胜（{fwr:.1f}%），"
              f"后手 {stats['second']} 局 {stats['second_win']} 胜（{swr:.1f}%）")
    if bridge is not None:
        print(f"[play] PIMC 统计: {json.dumps(bridge.stats(), ensure_ascii=False)}")
    print(f"[play] invalid_choices {stats['invalid']} 次，异常/重试 {stats['errors']} 次，"
          f"总耗时 {(time.time() - t_start) / 60.0:.1f} min")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SV AiRENA 接入一期（纯神经直出）")
    parser.add_argument("--base-url", default=BASE_URL, help="API Base URL（默认读 SV_ARENA_BASE_URL）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inspect-meta", help="公开排行榜 / 已结束对局 / cardId 命中率")

    reg = sub.add_parser("register", help="注册牌组与 Agent（读取 SV_ARENA_USER_KEY）")
    reg.add_argument("--deck-id", required=True, help="decks_v6.json 里的牌组 id")
    reg.add_argument("--deck-name", required=True, help="要登记的牌组名称")
    reg.add_argument("--agent-name", required=True, help="要创建的 Agent 名称")

    st = sub.add_parser("self-test", help="离线验收：obs_v3 + v7/v8 前向")
    st.add_argument("--device", default="cpu")
    st.add_argument("--spec", default=None, help="本地回放 json（logs/spec_*.json），离线帧验收")
    st.add_argument("--model-v7", default="models/v7_s3c_rnad_clean_20m.pt")
    st.add_argument("--model-v8", default="models/v8_warmstart.pt")
    st.add_argument("--pimc", action="store_true", help="离线验收 PIMC 桥接（LiveSpec 构建 + 动作映射）")
    st.add_argument("--pimc-threads", type=int, default=4, help="PIMC 采样世界并行线程数")
    st.add_argument("--max-sec", type=float, default=0.0, help="（play 用）总墙钟时长上限，0=不限")

    pl = sub.add_parser("play", help="加入排队并进行对战")
    pl.add_argument("--model", default="models/v7_s3c_rnad_clean_20m.pt")
    pl.add_argument("--device", default="cpu", help="默认 cpu，避免与训练争抢显存")
    pl.add_argument("--games", type=int, default=1)
    pl.add_argument("--agent-index", type=int, default=None,
                    help="使用 SV_ARENA_USER_KEY + X-Agent-Index，而不是本地 agent key")
    pl.add_argument("--poll-interval", type=float, default=1.5, help="状态轮询间隔（秒）")
    pl.add_argument("--poll-wait", type=float, default=5.0, help="配对轮询间隔（秒）")
    pl.add_argument("--match-timeout", type=float, default=300.0, help="排队超时（秒）")
    pl.add_argument("--max-steps", type=int, default=2000, help="单局状态轮询上限")
    pl.add_argument("--pimc", action="store_true",
                    help="启用本地 Rust PIMC 搜索（默认关；异常自动回退纯神经）")
    pl.add_argument("--pimc-threads", type=int, default=4, help="PIMC 采样世界并行线程数")
    pl.add_argument("--max-sec", type=float, default=0.0,
                    help="总墙钟时长上限（秒），到达后当前局打完即退出；配合 --games 0 长时间挂机")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "inspect-meta":
        return cmd_inspect_meta(args)
    if args.cmd == "register":
        return cmd_register(args)
    if args.cmd == "self-test":
        return cmd_self_test(args)
    if args.cmd == "play":
        return cmd_play(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
