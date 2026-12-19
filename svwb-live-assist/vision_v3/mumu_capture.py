# -*- coding: utf-8 -*-
"""Vision v3 模块 0c：MuMu 本地无损帧输入适配器。

主通道：external_renderer_ipc.dll 内部渲染帧接口（nemu_connect / nemu_get_display_width /
nemu_get_display_height / nemu_capture_display），返回无标题栏、无压缩的原始 RGB 帧；
备选通道：标准 ADB 截图 `adb exec-out screencap -p`（PNG 解码为 RGB 数组，同样无标题栏）。

对外接口：
  - status()  -> dict：当前可用状态、首选后端与分辨率
  - grab_rgb() -> np.ndarray (H, W, 3) uint8 RGB；主通道未就绪/失败时自动降级 ADB
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache")
PROBE_PATH = os.path.join(CACHE_DIR, "mumu_probe.json")

DEFAULT_DLLS = [
    r"D:\Program Files\Netease\MuMu\nx_main\sdk\external_renderer_ipc.dll",
    r"C:\Program Files\Netease\MuMu\nx_main\sdk\external_renderer_ipc.dll",
    r"D:\Program Files\Netease\MuMu\nx_device\15.0\shell\sdk\external_renderer_ipc.dll",
]
DEFAULT_ADBS = [
    r"D:\Program Files\Netease\MuMu\nx_main\adb.exe",
    r"C:\Program Files\Netease\MuMu\nx_main\adb.exe",
    r"D:\Program Files\Netease\MuMu\nx_device\15.0\shell\adb.exe",
]
DEFAULT_MANAGERS = [
    r"D:\Program Files\Netease\MuMu\nx_main\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMu\nx_main\MuMuManager.exe",
]
CREATE_NO_WINDOW = 0x08000000


def _first_existing(cands: List[str]) -> Optional[str]:
    for p in cands:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return None


def _load_probe() -> dict:
    try:
        with open(PROBE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


class MumuCapture:
    """MuMu 本地无损帧采集适配器（主通道 IPC，不可用时自动降级 ADB）。"""

    def __init__(self, index: int = 0, status_ttl: float = 2.0):
        self.index = int(index)
        self.status_ttl = float(status_ttl)
        self._lock = threading.RLock()
        self._probe = _load_probe()
        bins = self._probe.get("binaries") or {}
        self.dll_path = _first_existing(list(bins.get("external_renderer_ipc.dll") or []) + DEFAULT_DLLS)
        self.adb_path = _first_existing(list(bins.get("adb.exe") or []) + DEFAULT_ADBS)
        self.manager_path = _first_existing(list(bins.get("MuMuManager.exe") or []) + DEFAULT_MANAGERS)
        self.app_dir = os.path.dirname(self.manager_path) if self.manager_path else (
            os.path.dirname(os.path.dirname(self.dll_path)) if self.dll_path else None)
        # nemu_connect 需要模拟器安装根目录（nx_main 的上级目录），仍保留 app_dir 作为兼容候选
        self.install_root = os.path.dirname(self.app_dir) if self.app_dir else None
        self._lib = None
        self._cid = 0
        self._ipc_w = 0
        self._ipc_h = 0
        self._last_backend = "none"
        self._last_resolution: Tuple[int, int] = (0, 0)
        self._last_error = ""
        self._status_cache: Optional[dict] = None
        self._status_at = 0.0
        self._instance_info: Optional[dict] = None
        self._instance_at = 0.0
        self._adb_res_cache: Tuple[int, int] = (0, 0)
        self._adb_res_at = 0.0
        self._adb_connected_try_at = 0.0

    # --------------------------- 基础探测 ---------------------------
    def _manager_info(self) -> Optional[dict]:
        now = time.time()
        if self._instance_info is not None and now - self._instance_at < 2.0:
            return self._instance_info
        info = None
        if self.manager_path and os.path.isfile(self.manager_path):
            try:
                cp = subprocess.run(
                    [self.manager_path, "info", "-v", str(self.index)],
                    capture_output=True, text=True, timeout=3, errors="ignore",
                    creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                txt = (cp.stdout or "").strip()
                if txt:
                    info = json.loads(txt)
            except Exception:  # noqa: BLE001
                info = None
        self._instance_info = info
        self._instance_at = now
        return info

    def _instance_started(self) -> bool:
        info = self._manager_info() or {}
        try:
            if info.get("is_android_started") is True or info.get("is_process_started") is True:
                return True
            if str(info.get("index", "0")) == str(self.index) and int(info.get("error_code", 1)) == 0 \
                    and bool(info.get("pid") or info.get("is_android_started")):
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def _adb_devices(self) -> List[str]:
        if not self.adb_path or not os.path.isfile(self.adb_path):
            return []
        flags = CREATE_NO_WINDOW if os.name == "nt" else 0

        def _list() -> List[str]:
            try:
                cp = subprocess.run(
                    [self.adb_path, "devices"], capture_output=True, text=True, timeout=2.5,
                    errors="ignore", creationflags=flags,
                )
                out = cp.stdout or ""
            except Exception:  # noqa: BLE001
                return []
            serials = []
            for line in out.splitlines()[1:]:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1] == "device":
                    serials.append(parts[0])
            return serials

        serials = _list()
        if not serials:
            # MuMu 实例已启动但 ADB 尚未连接：用 manager info 里的 adb_host_ip:adb_port 自动连接
            now = time.time()
            info = self._manager_info() or {}
            host = str(info.get("adb_host_ip") or "").strip()
            port = info.get("adb_port")
            if host and port and (self._instance_started()) and now - self._adb_connected_try_at >= 3.0:
                self._adb_connected_try_at = now
                try:
                    subprocess.run([self.adb_path, "connect", f"{host}:{int(port)}"],
                                   capture_output=True, text=True, timeout=2.5,
                                   errors="ignore", creationflags=flags)
                except Exception:  # noqa: BLE001
                    pass
                serials = _list()
        return serials

    def _adb_resolution(self, serial: Optional[str] = None) -> Tuple[int, int]:
        """从 `adb shell wm size` 获取实际显示分辨率（带 5s 缓存）。"""
        now = time.time()
        if self._adb_res_cache[0] > 0 and now - self._adb_res_at < 5.0:
            return self._adb_res_cache
        if not self.adb_path or not os.path.isfile(self.adb_path):
            return (0, 0)
        if serial is None:
            devs = self._adb_devices()
            if not devs:
                return (0, 0)
            serial = sorted(devs, key=lambda s: (0 if ("emulator" in s or "127.0.0.1" in s or "localhost" in s) else 1, s))[0]
        try:
            cp = subprocess.run(
                [self.adb_path, "-s", serial, "shell", "wm", "size"],
                capture_output=True, text=True, timeout=2.5, errors="ignore",
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            txt = cp.stdout or ""
            for line in txt.splitlines():
                line = line.strip()
                if line.lower().startswith("physical size:") or line.lower().startswith("override size:"):
                    wh = line.split(":", 1)[1].strip().lower().split("x")
                    if len(wh) == 2 and wh[0].isdigit() and wh[1].isdigit():
                        pair = (int(wh[0]), int(wh[1]))
                        self._adb_res_cache = pair
                        self._adb_res_at = now
                        return pair
        except Exception:  # noqa: BLE001
            pass
        return (0, 0)

    def _ipc_connect(self) -> bool:
        """连接 external_renderer_ipc；成功则缓存句柄与显示分辨率。"""
        if self._cid > 0:
            return True
        if not self.dll_path or not os.path.isfile(self.dll_path) or not self.app_dir:
            self._last_error = "external_renderer_ipc.dll/app_dir 不可用"
            return False
        try:
            lib = self._lib or ctypes.CDLL(self.dll_path)
            self._lib = lib
            connect = getattr(lib, "nemu_connect", None)
            cap = getattr(lib, "nemu_capture_display", None)
            if not (connect and cap):
                self._last_error = "IPC 导出函数缺失"
                return False
            connect.restype = ctypes.c_int
            # 实测 SDK：宽字符安装根目录 + 实例 index
            connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
            # 实测 SDK 6 参签名：(cid, display_id, buffer_size, width_ptr, height_ptr, pixels_ptr)
            cap.restype = ctypes.c_int
            cap.argtypes = [
                ctypes.c_int, ctypes.c_uint, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
            ]
            paths: List[str] = []
            for p in (self.install_root, self.app_dir):
                if p and p not in paths:
                    paths.append(p)
            cid = 0
            tried: List[str] = []
            for p in paths:
                cid = int(connect(p, int(self.index)))
                tried.append(f"{p}={cid}")
                if cid > 0:
                    break
            if cid <= 0:
                self._last_error = f"nemu_connect 返回 {cid}（renderer RPC 未就绪；尝试 {', '.join(tried)}）"
                return False
            # buffer_size=0、pixels=None 时由 width_ptr/height_ptr 直接输出真实显示分辨率
            w_i = ctypes.c_int(0)
            h_i = ctypes.c_int(0)
            rc_q = int(cap(cid, 0, 0, ctypes.byref(w_i), ctypes.byref(h_i), None))
            w, h = int(w_i.value), int(h_i.value)
            if w <= 0 or h <= 0:
                # 仅作最后兜底；正常情况下动态分辨率查询已给出真实尺寸
                w, h = self._adb_resolution()
            if w <= 0 or h <= 0:
                self._last_error = f"IPC 分辨率无效 {w}x{h}（查询 rc={rc_q}）"
                try:
                    disc = getattr(lib, "nemu_disconnect", None)
                    if disc:
                        disc.argtypes = [ctypes.c_int]
                        disc(cid)
                except Exception:  # noqa: BLE001
                    pass
                return False
            self._cid = cid
            self._ipc_w, self._ipc_h = int(w), int(h)
            return True
        except Exception as e:  # noqa: BLE001
            self._last_error = f"IPC 异常：{type(e).__name__}: {e}"
            self._cid = 0
            return False

    def _ipc_close(self) -> None:
        if self._cid > 0 and self._lib is not None:
            try:
                disc = getattr(self._lib, "nemu_disconnect", None)
                if disc:
                    disc.argtypes = [ctypes.c_int]
                    disc(self._cid)
            except Exception:  # noqa: BLE001
                pass
        self._cid = 0
        self._ipc_w = self._ipc_h = 0

    # --------------------------- 帧抓取 ---------------------------
    def _grab_ipc(self) -> np.ndarray:
        if not self._ipc_connect():
            raise RuntimeError(self._last_error or "IPC 未就绪")
        w, h = self._ipc_w, self._ipc_h
        cap = getattr(self._lib, "nemu_capture_display")
        cap.restype = ctypes.c_int
        cap.argtypes = [
            ctypes.c_int, ctypes.c_uint, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
        ]

        def _capture_once(cid: int, cw: int, ch: int):
            size = int(cw * ch * 4)
            buf = ctypes.create_string_buffer(size)
            w_i = ctypes.c_int(cw)
            h_i = ctypes.c_int(ch)
            rc = int(cap(cid, 0, size, ctypes.byref(w_i), ctypes.byref(h_i),
                         ctypes.cast(buf, ctypes.c_void_p)))
            return rc, buf

        rc, buf = _capture_once(self._cid, w, h)
        if rc != 0:
            # 句柄可能已失效：断开后重连重试一次
            self._ipc_close()
            if not self._ipc_connect():
                raise RuntimeError(f"nemu_capture_display rc={rc}; 重连失败：{self._last_error}")
            w, h = self._ipc_w, self._ipc_h
            rc, buf = _capture_once(self._cid, w, h)
            if rc != 0:
                raise RuntimeError(f"nemu_capture_display rc={rc}")
        raw = np.frombuffer(buf.raw, dtype=np.uint8).reshape(h, w, 4)
        # 渲染缓冲为自底向上 RGBA：先垂直翻转校正方向，再取 RGB 三通道
        rgb = np.ascontiguousarray(raw[::-1, :, :3])
        self._last_backend = "renderer_ipc"
        self._last_resolution = (int(w), int(h))
        return rgb

    def _grab_adb(self) -> np.ndarray:
        if not self.adb_path or not os.path.isfile(self.adb_path):
            raise RuntimeError("adb.exe 不可用")
        serials = self._adb_devices()
        if not serials:
            # 未列出设备时仍尝试一次默认设备（部分版本 adb 自动连接本地模拟器）
            serials_try = [None]
        else:
            serials_try = sorted(serials, key=lambda s: (0 if ("emulator" in s or "127.0.0.1" in s or "localhost" in s) else 1, s))
        last_err = ""
        for serial in serials_try:
            cmd = [self.adb_path] + (["-s", serial] if serial else []) + ["exec-out", "screencap", "-p"]
            try:
                cp = subprocess.run(
                    cmd, capture_output=True, timeout=6,
                    creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                data = cp.stdout or b""
                if len(data) < 100:
                    last_err = f"adb 截图数据为空（rc={cp.returncode}）"
                    continue
                arr = np.frombuffer(data, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None or bgr.ndim != 3:
                    last_err = "adb 截图 PNG 解码失败"
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self._last_backend = "adb"
                self._last_resolution = (int(rgb.shape[1]), int(rgb.shape[0]))
                self._adb_res_cache = self._last_resolution
                self._adb_res_at = time.time()
                return np.ascontiguousarray(rgb)
            except Exception as e:  # noqa: BLE001
                last_err = f"adb 异常：{type(e).__name__}: {e}"
        raise RuntimeError(last_err or "ADB 截图失败")

    def grab_rgb(self) -> np.ndarray:
        """抓取一帧无标题栏、无压缩的 RGB 数组；主通道失败自动降级 ADB。"""
        with self._lock:
            errs = []
            if self.dll_path and self.app_dir:
                try:
                    return self._grab_ipc()
                except Exception as e:  # noqa: BLE001
                    errs.append(f"ipc: {e}")
            try:
                return self._grab_adb()
            except Exception as e:  # noqa: BLE001
                errs.append(f"adb: {e}")
            self._last_error = "; ".join(errs)
            self._last_backend = "none"
            raise RuntimeError("MuMu 帧采集不可用：" + self._last_error)

    # --------------------------- 状态 ---------------------------
    def status(self, force: bool = False) -> dict:
        """返回轻量状态：可用性、首选/当前后端、分辨率与实例信息（2s 缓存避免频繁起子进程）。"""
        with self._lock:
            now = time.time()
            if not force and self._status_cache is not None and now - self._status_at < self.status_ttl:
                return dict(self._status_cache)
            info = self._manager_info() or {}
            started = self._instance_started()
            adb_serials = self._adb_devices() if not started else self._adb_devices()
            if started and self.dll_path:
                # 实例已启动：尝试连接 IPC 以确认主通道与分辨率
                primary_ready = bool(self._ipc_connect())
            else:
                primary_ready = False
            adb_res = self._adb_resolution(adb_serials[0] if adb_serials else None) if adb_serials else (0, 0)
            if primary_ready:
                backend = "renderer_ipc"
                resolution = [self._ipc_w, self._ipc_h] if self._ipc_w > 0 else list(adb_res)
                reason = ""
            elif adb_serials:
                backend = "adb"
                if self._last_backend == "adb" and self._last_resolution[0] > 0:
                    resolution = [self._last_resolution[0], self._last_resolution[1]]
                else:
                    resolution = list(adb_res) if adb_res[0] > 0 else list(self._last_resolution)
                reason = "主通道 IPC 未就绪，已降级 ADB 截图" + (f"：{self._last_error}" if self._last_error else "")
            else:
                backend = "none"
                resolution = [0, 0]
                reason = "MuMu 实例未启动，且无可用 ADB 设备"
            if self._last_resolution != (0, 0) and not (primary_ready and self._ipc_w > 0) and resolution == [0, 0]:
                resolution = [self._last_resolution[0], self._last_resolution[1]]
            available = bool(primary_ready or adb_serials)
            out = {
                "ok": True,
                "available": available,
                "started": bool(started),
                "primary_ready": bool(primary_ready),
                "backend": backend if backend != "none" else self._last_backend,
                "fallback_ready": bool(adb_serials),
                "resolution": resolution,
                "reason": reason,
                "instance": {
                    "index": info.get("index", str(self.index)),
                    "name": info.get("name", ""),
                    "android_version": info.get("android_version", ""),
                    "is_android_started": bool(info.get("is_android_started", False)),
                    "is_process_started": bool(info.get("is_process_started", False)),
                },
                "dll": self.dll_path or "",
                "adb": self.adb_path or "",
                "last_error": self._last_error,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self._status_cache = dict(out)
            self._status_at = now
            return out

    def preview_jpeg(self, quality: int = 85) -> bytes:
        """抓取一帧并编码为 JPEG（仅用于预览/调试，不用于视觉推理主链路）。"""
        rgb = self.grab_rgb()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        return enc.tobytes()

    def close(self) -> None:
        with self._lock:
            self._ipc_close()


_GLOBAL: Optional[MumuCapture] = None
_GLOBAL_LOCK = threading.Lock()


def get_capture() -> MumuCapture:
    global _GLOBAL
    with _GLOBAL_LOCK:
        if _GLOBAL is None:
            _GLOBAL = MumuCapture()
        return _GLOBAL


def status(force: bool = False) -> dict:
    return get_capture().status(force=force)


def grab_rgb() -> np.ndarray:
    return get_capture().grab_rgb()