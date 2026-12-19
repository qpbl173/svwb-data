"""Vision v3 模块 0b：MuMu 本地无损取帧只读探针（不阻塞主评测，不启动/不关闭模拟器）。

探测内容：
  1. 本机 MuMu 安装路径下的 MuMuManager.exe / external_renderer_ipc.dll / adb.exe / mumu-cli.exe；
  2. 当前是否有 MuMu 相关进程在运行；`MuMuManager.exe info -v 0` 返回的实例状态（是否已启动安卓）；
  3. 若存在可见的 MuMu 顶层窗口：用 Win32 BitBlt 实测一次客户区抓屏的分辨率与耗时（ms）；
  4. 若实例已启动：尝试 external_renderer_ipc.dll 内部无损取帧接口（nemu_connect /
     nemu_get_display_width/height / nemu_capture_display），记录分辨率与耗时（ms）。

结果打印并写入 vision_v3/cache/mumu_probe.json，供 eval_v3 报告引用。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import glob
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache")

SEARCH_ROOTS = [
    r"C:\Program Files\Netease\MuMu",
    r"D:\Program Files\Netease\MuMu",
    r"C:\Program Files\MuMuNxVbox",
    r"C:\Program Files\Netease",
    r"C:\Program Files (x86)\MuMuGamePartnership",
    os.path.expandvars(r"%LOCALAPPDATA%\MuMu模拟器x影之诗高清版"),
]
WANTED = ["MuMuManager.exe", "external_renderer_ipc.dll", "adb.exe", "mumu-cli.exe",
          "MuMuNxDevice.exe", "MuMuNxMain.exe"]


def find_binaries() -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = {k: [] for k in WANTED}
    for root in SEARCH_ROOTS:
        if not root or not os.path.isdir(root):
            continue
        for name in WANTED:
            for depth in ("*", "*/*", "*/*/*", "*/*/*/*", "*/*/*/*/*"):
                for p in glob.glob(os.path.join(root, depth, name)):
                    ap = os.path.abspath(p)
                    if ap not in found[name]:
                        found[name].append(ap)
    return found


def running_processes() -> List[str]:
    try:
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                             timeout=5, errors="ignore").stdout
    except Exception:  # noqa: BLE001
        return []
    hits = []
    for line in out.splitlines():
        low = line.lower()
        if any(k in low for k in ("mumu", "nemu", "adb.exe")):
            hits.append(line.split(",")[0].strip('"'))
    return sorted(set(hits))


def mumu_manager_info(manager_exe: Optional[str]) -> Optional[dict]:
    if not manager_exe or not os.path.isfile(manager_exe):
        return None
    try:
        cp = subprocess.run([manager_exe, "info", "-v", "0"], capture_output=True, text=True,
                            timeout=5, errors="ignore")
        txt = (cp.stdout or "").strip()
        if not txt:
            return None
        return json.loads(txt)
    except Exception:  # noqa: BLE001
        return None


# --------------------------- Win32 窗口枚举 + BitBlt ---------------------------
user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:  # noqa: BLE001
    pass

WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def list_mumu_windows() -> List[dict]:
    wins: List[dict] = []

    def cb(hwnd, _lp):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(max(1, n + 1))
        user32.GetWindowTextW(hwnd, buf, max(1, n + 1))
        title = buf.value
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        key = (title + " " + cls.value).lower()
        if any(k in key for k in ("mumu", "nemu", "shadowverse", "影之诗")):
            rect = wt.RECT()
            user32.GetClientRect(hwnd, ctypes.byref(rect))
            wins.append({"hwnd": int(hwnd), "title": title, "class": cls.value,
                         "client_w": int(rect.right - rect.left), "client_h": int(rect.bottom - rect.top)})
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return wins


def capture_window_client(hwnd: int) -> dict:
    """BitBlt 抓窗口客户区一次，返回分辨率与耗时(ms)。仅作兜底能力验证（可能带缩放/黑屏）。"""
    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return {"ok": False, "err": "GetClientRect failed"}
    w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
    if w <= 0 or h <= 0:
        return {"ok": False, "err": f"empty client {w}x{h}"}
    hdc = user32.GetDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    gdi32.SelectObject(mdc, bmp)
    t0 = time.perf_counter()
    ok = gdi32.BitBlt(mdc, 0, 0, w, h, hdc, 0, 0, 0x00CC0020)  # SRCCOPY
    dt = (time.perf_counter() - t0) * 1000.0
    if not ok:
        gdi32.DeleteObject(bmp); gdi32.DeleteDC(mdc); user32.ReleaseDC(hwnd, hdc)
        return {"ok": False, "err": "BitBlt failed"}
    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                    ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
                    ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]
    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]
    bi = BITMAPINFO()
    bi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.bmiHeader.biWidth = w; bi.bmiHeader.biHeight = -h  # top-down
    bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32; bi.bmiHeader.biCompression = 0
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0)
    gdi32.DeleteObject(bmp); gdi32.DeleteDC(mdc); user32.ReleaseDC(hwnd, hdc)
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
    nonblack = float((arr[:, :, :3].max(axis=2) > 8).mean())
    return {"ok": True, "w": w, "h": h, "ms": round(dt, 2), "nonblack_frac": round(nonblack, 3)}


# --------------------------- external_renderer_ipc 无损取帧 ---------------------------
def probe_renderer_ipc(dll_path: Optional[str], app_dir: Optional[str], index: int = 0) -> dict:
    """MuMu12/Nx external_renderer_ipc.dll 内部取帧接口（仅当实例已启动时尝试）。"""
    if not dll_path or not os.path.isfile(dll_path):
        return {"ok": False, "err": "external_renderer_ipc.dll not found"}
    if not app_dir:
        return {"ok": False, "err": "app_dir not found"}
    try:
        lib = ctypes.CDLL(dll_path)
        connect = getattr(lib, "nemu_connect", None)
        if connect is None:
            return {"ok": False, "err": "nemu_connect export missing"}
        connect.restype = ctypes.c_int
        connect.argtypes = [ctypes.c_char_p, ctypes.c_int]
        t0 = time.perf_counter()
        cid = int(connect(app_dir.encode("utf-8"), int(index)))
        if cid <= 0:
            return {"ok": False, "err": f"nemu_connect returned {cid}"}
        get_w = getattr(lib, "nemu_get_display_width", None)
        get_h = getattr(lib, "nemu_get_display_height", None)
        cap = getattr(lib, "nemu_capture_display", None)
        disc = getattr(lib, "nemu_disconnect", None)
        if not (get_w and get_h and cap):
            return {"ok": False, "err": "capture exports missing"}
        get_w.restype = ctypes.c_int; get_w.argtypes = [ctypes.c_int, ctypes.c_int]
        get_h.restype = ctypes.c_int; get_h.argtypes = [ctypes.c_int, ctypes.c_int]
        w = int(get_w(cid, 0)); h = int(get_h(cid, 0))
        if w <= 0 or h <= 0:
            return {"ok": False, "err": f"bad display size {w}x{h}"}
        cap.restype = ctypes.c_int
        cap.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        buf = ctypes.create_string_buffer(w * h * 4)
        t1 = time.perf_counter()
        rc = int(cap(cid, 0, w, h, ctypes.cast(buf, ctypes.c_void_p)))
        dt = (time.perf_counter() - t1) * 1000.0
        if disc:
            try:
                disc.argtypes = [ctypes.c_int]; disc(cid)
            except Exception:  # noqa: BLE001
                pass
        if rc != 0:
            return {"ok": False, "err": f"nemu_capture_display rc={rc}", "w": w, "h": h}
        return {"ok": True, "w": w, "h": h, "ms": round(dt, 2),
                "connect_ms": round((t1 - t0) * 1000.0, 2), "api": "external_renderer_ipc"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": f"{type(e).__name__}: {e}"}


def probe() -> dict:
    bins = find_binaries()
    procs = running_processes()
    manager = (bins.get("MuMuManager.exe") or [None])[0]
    info = mumu_manager_info(manager)
    started = bool(info and (info.get("is_android_started") or info.get("is_process_started")))
    wins = list_mumu_windows()
    win_caps = []
    for w in wins:
        if w["client_w"] >= 200 and w["client_h"] >= 200:
            c = capture_window_client(w["hwnd"])
            win_caps.append({"title": w["title"], "class": w["class"],
                             "client": [w["client_w"], w["client_h"]], **c})
    ipc = {"ok": False, "err": "instance not started (skipped)"}
    if started:
        dll = (bins.get("external_renderer_ipc.dll") or [None])[0]
        app_dir = os.path.dirname(manager) if manager else None
        ipc = probe_renderer_ipc(dll, app_dir, 0)
    result = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "binaries": {k: v for k, v in bins.items() if v},
        "processes": procs,
        "instance_info": info,
        "android_started": started,
        "mumu_windows": wins,
        "window_capture": win_caps,
        "renderer_ipc_capture": ipc,
        "notes": [
            "只读探针：不启动/不关闭模拟器、不改任何配置",
            "BitBlt 抓客户区受窗口缩放影响，仅作兜底能力验证；内部无损取帧以 external_renderer_ipc.dll 为准",
        ],
    }
    return result


if __name__ == "__main__":
    res = probe()
    os.makedirs(CACHE_DIR, exist_ok=True)
    out_path = os.path.join(CACHE_DIR, "mumu_probe.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("saved ->", out_path)