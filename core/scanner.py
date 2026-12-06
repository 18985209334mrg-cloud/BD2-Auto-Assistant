"""PC 环境自动扫描与多显示器/DPI/黑边校准器（参考 MaaFramework / BetterGI 启动自检方案）。

核心能力：
1. 枚举本机所有显示器及其物理边界、DPI 缩放比（完美支持多屏、副屏负坐标、混合 DPI）。
2. 自动检测游戏窗口所在显示器、物理客户区尺寸与画面宽高比。
3. 检测 Windows UIPI 权限匹配状态（如果游戏是管理员权限启动而脚本不是，第一时间预警）。
4. 自动检测 16:10 / 21:9 带鱼屏 / 窗口模式下的上下或左右黑边（Letterbox / Pillarbox），
   输出真实游戏内容有效区 ContentRect，所有识别和点击坐标全部基于 ContentRect 归一化映射。
5. 持久化校准结果与“自学习锚点”到 calibration.json，换屏或改分辨率时自动重校。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.controller import (
    WindowInfo,
    capture_window_background,
    is_admin,
    user32,
)

kernel32 = ctypes.windll.kernel32
advapi32 = ctypes.windll.advapi32

try:
    shcore = ctypes.windll.shcore
except Exception:
    shcore = None

MONITOR_DEFAULTTONEAREST = 2
MDT_EFFECTIVE_DPI = 0
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION = 20
ERROR_ACCESS_DENIED = 5


class MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


class TOKEN_ELEVATION_STRUCT(ctypes.Structure):
    _fields_ = [("TokenIsElevated", wintypes.DWORD)]


@dataclass
class MonitorInfo:
    index: int
    device: str
    rect: Tuple[int, int, int, int]  # (left, top, right, bottom)
    is_primary: bool
    dpi_x: int = 96
    dpi_y: int = 96

    @property
    def width(self) -> int:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> int:
        return self.rect[3] - self.rect[1]

    @property
    def scale_percent(self) -> int:
        return int(round(self.dpi_x * 100 / 96.0))


@dataclass
class CalibrationProfile:
    """单台 PC + 当前游戏窗口的完整自动校准档案。"""

    window_title: str = ""
    process_name: str = ""
    client_size: Tuple[int, int] = (1280, 720)
    # 真实有效画面区 (x, y, w, h)，已自动剔除黑边
    content_rect: Tuple[int, int, int, int] = (0, 0, 1280, 720)
    has_letterbox: bool = False
    monitor_index: int = 0
    monitor_desc: str = ""
    dpi_scale_percent: int = 100
    script_is_admin: bool = False
    game_is_elevated: Optional[bool] = None
    elevation_mismatch: bool = False
    bg_capture_ok: bool = False
    recommended_capture: str = "printwindow"  # printwindow | mss
    recommended_input: str = "sendmessage_cursor"  # sendmessage_cursor | postmessage_cursor | sendinput
    # 自学习锚点：node_id -> [x, y, w, h]（1280x720 参考系）
    learned_rois: Dict[str, List[int]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def map_720_to_client(self, x_720: int, y_720: int, ref_w: int = 1280, ref_h: int = 720) -> Tuple[int, int]:
        """将 1280x720 参考坐标精准逆映射回窗口客户区真实像素（自动补偿黑边偏移）。"""
        cx, cy, cw, ch = self.content_rect
        real_x = cx + int(round(x_720 * (cw / float(ref_w))))
        real_y = cy + int(round(y_720 * (ch / float(ref_h))))
        return real_x, real_y

    def map_720_to_screen(
        self,
        x_720: int,
        y_720: int,
        win_rect: Tuple[int, int, int, int],
        ref_w: int = 1280,
        ref_h: int = 720,
    ) -> Tuple[int, int]:
        """将 1280x720 参考坐标精准逆映射回多显示器虚拟桌面绝对坐标。"""
        rx, ry = self.map_720_to_client(x_720, y_720, ref_w, ref_h)
        return win_rect[0] + rx, win_rect[1] + ry

    def summary_text(self) -> str:
        cw, ch = self.client_size
        cx, cy, rw, rh = self.content_rect
        ratio = rw / float(max(1, rh))
        lb = f"已自动裁切黑边 ({cx},{cy} {rw}x{rh})" if self.has_letterbox else f"全画幅 ({rw}x{rh}, {ratio:.2f}:1)"
        cap = "PrintWindow 后台直抓可用" if self.bg_capture_ok else "仅前台 MSS 可用"
        uac = "⚠️ 游戏已提权但脚本未以管理员运行！" if self.elevation_mismatch else "权限匹配正常"
        return (
            f"显示器: {self.monitor_desc or '默认'} ({self.dpi_scale_percent}% DPI) | "
            f"客户区: {cw}x{ch} | 有效区: {lb} | 截屏: {cap} | {uac}"
        )


def enumerate_monitors() -> List[MonitorInfo]:
    """枚举当前 PC 连接的所有显示器及其物理分辨率与 DPI 缩放比。"""
    monitors: List[MonitorInfo] = []
    MonitorEnumProc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def _cb(hmon, _hdc, _lprect, _lparam) -> bool:
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            dpi_x = wintypes.UINT(96)
            dpi_y = wintypes.UINT(96)
            if shcore is not None:
                try:
                    shcore.GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
                except Exception:
                    pass
            r = info.rcMonitor
            monitors.append(
                MonitorInfo(
                    index=len(monitors),
                    device=info.szDevice,
                    rect=(r.left, r.top, r.right, r.bottom),
                    is_primary=bool(info.dwFlags & 1),
                    dpi_x=int(dpi_x.value or 96),
                    dpi_y=int(dpi_y.value or 96),
                )
            )
        return True

    try:
        user32.EnumDisplayMonitors(None, None, MonitorEnumProc(_cb), 0)
    except Exception:
        pass
    return monitors


def check_window_elevated(hwnd: int) -> Optional[bool]:
    """检测目标窗口进程是否处于管理员提权状态（用于提前预警 Windows UIPI 消息拦截）。"""
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return None
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not hproc:
        err = kernel32.GetLastError()
        if err == ERROR_ACCESS_DENIED:
            return True
        return None
    try:
        htoken = wintypes.HANDLE()
        if not advapi32.OpenProcessToken(hproc, TOKEN_QUERY, ctypes.byref(htoken)):
            err = kernel32.GetLastError()
            if err == ERROR_ACCESS_DENIED:
                return True
            return None
        try:
            elev = TOKEN_ELEVATION_STRUCT()
            ret_len = wintypes.DWORD(0)
            if advapi32.GetTokenInformation(
                htoken,
                TOKEN_ELEVATION,
                ctypes.byref(elev),
                ctypes.sizeof(elev),
                ctypes.byref(ret_len),
            ):
                return bool(elev.TokenIsElevated)
            return None
        finally:
            kernel32.CloseHandle(htoken)
    finally:
        kernel32.CloseHandle(hproc)


def detect_active_content_rect(frame_bgr: np.ndarray) -> Tuple[Tuple[int, int, int, int], bool]:
    """自动检测 16:10 / 21:9 带鱼屏或窗口黑边，返回真实有效画面 (x, y, w, h) 及是否存在黑边。

    算法保守且防误伤：
    - 仅当整行/整列最大亮度 < 14 且像素标准差 < 3.5 时判定为纯黑边；
    - 单边最大裁切不超过 22%，避免暗场剧情过场被误判为黑边；
    - 若本身接近标准 16:9 且黑边不足 6px，直接返回全画幅。
    """
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 160:
        return (0, 0, w, h), False

    gray = frame_bgr.max(axis=2)  # 用三通道最大值判断纯黑最准确
    max_trim_y = int(h * 0.22)
    max_trim_x = int(w * 0.22)

    top = 0
    while top < max_trim_y and int(gray[top].max()) < 14 and float(gray[top].std()) < 3.5:
        top += 1

    bottom = h - 1
    while (h - 1 - bottom) < max_trim_y and int(gray[bottom].max()) < 14 and float(gray[bottom].std()) < 3.5:
        bottom -= 1

    left = 0
    while left < max_trim_x and int(gray[:, left].max()) < 14 and float(gray[:, left].std()) < 3.5:
        left += 1

    right = w - 1
    while (w - 1 - right) < max_trim_x and int(gray[:, right].max()) < 14 and float(gray[:, right].std()) < 3.5:
        right -= 1

    # 真正的 Letterbox/Pillarbox 必然是【上下同时对称】或【左右同时对称】黑边；
    # 若本身已是标准 16:9 (如 1920x1080 / 2560x1440) 且单边暗景导致不对称，直接维持全画幅，防误裁暗夜景！
    trim_top = top
    trim_bottom = h - 1 - bottom
    trim_left = left
    trim_right = w - 1 - right
    is_sym_tb = (trim_top >= 8 and trim_bottom >= 8 and abs(trim_top - trim_bottom) <= max(16, int(h * 0.04)))
    is_sym_lr = (trim_left >= 8 and trim_right >= 8 and abs(trim_left - trim_right) <= max(16, int(w * 0.04)))
    aspect = w / float(max(1, h))
    if (1.74 <= aspect <= 1.82) and not (is_sym_tb or is_sym_lr):
        return (0, 0, w, h), False
    if not (is_sym_tb or is_sym_lr):
        return (0, 0, w, h), False

    cw = right - left + 1
    ch = bottom - top + 1

    # 如果裁切后面积异常，维持全画幅
    if cw < int(w * 0.55) or ch < int(h * 0.55):
        return (0, 0, w, h), False

    return (left, top, cw, ch), True


class EnvironmentScanner:
    """负责开机自动扫描 PC 显示环境、校准游戏有效画面，并读写 calibration.json。"""

    def __init__(self, cache_path: str) -> None:
        self.cache_path = cache_path
        self.profile = CalibrationProfile()
        self.load_cache()

    def load_cache(self) -> None:
        if not os.path.exists(self.cache_path):
            return
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                if isinstance(raw.get("client_size"), list) and len(raw["client_size"]) == 2:
                    self.profile.client_size = (int(raw["client_size"][0]), int(raw["client_size"][1]))
                if isinstance(raw.get("content_rect"), list) and len(raw["content_rect"]) == 4:
                    self.profile.content_rect = tuple(int(v) for v in raw["content_rect"])  # type: ignore
                self.profile.has_letterbox = bool(raw.get("has_letterbox", False))
                self.profile.learned_rois = dict(raw.get("learned_rois", {}))
        except Exception:
            pass

    def save_cache(self) -> None:
        try:
            data = asdict(self.profile)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def scan_environment(
        self,
        win: WindowInfo,
        sample_frame: Optional[np.ndarray] = None,
    ) -> CalibrationProfile:
        """全面扫描当前 PC 显示器、DPI、游戏权限、后台截屏能力与画面黑边。"""
        old_learned = dict(self.profile.learned_rois)
        old_size = self.profile.client_size

        monitors = enumerate_monitors()
        wx1, wy1, wx2, wy2 = win.rect
        wcx = (wx1 + wx2) // 2
        wcy = (wy1 + wy2) // 2

        matched_mon: Optional[MonitorInfo] = None
        for m in monitors:
            mx1, my1, mx2, my2 = m.rect
            if mx1 <= wcx < mx2 and my1 <= wcy < my2:
                matched_mon = m
                break
        if matched_mon is None and monitors:
            matched_mon = monitors[0]

        script_admin = is_admin()
        game_elevated = check_window_elevated(win.hwnd)
        elev_mismatch = bool(game_elevated is True and not script_admin)

        # 探测 PrintWindow 后台截屏是否可用
        bg_frame = sample_frame
        bg_ok = False
        try:
            test_bg = capture_window_background(win.hwnd)
            if test_bg is not None and test_bg.size > 0:
                bg_ok = True
                if bg_frame is None:
                    bg_frame = test_bg
        except Exception:
            bg_ok = False

        cw, ch = win.width, win.height
        content_rect = (0, 0, cw, ch)
        has_lb = False
        if bg_frame is not None and bg_frame.size > 0:
            content_rect, has_lb = detect_active_content_rect(bg_frame)
            cw, ch = bg_frame.shape[1], bg_frame.shape[0]

        warnings: List[str] = []
        if elev_mismatch:
            warnings.append("检测到游戏以管理员权限运行，但当前脚本为普通权限！后台点击会被 Windows 拦截，请右键「启动脚本.bat」选择「以管理员身份运行」。")
        if not bg_ok:
            warnings.append("当前游戏画面不支持 PrintWindow 后台抓取（可能处于独占全屏），建议切换为「无边框窗口」或关闭后台模式。")
        if has_lb:
            warnings.append(f"检测到非标准比例黑边，已自动锁定有效画面区 {content_rect}，点击坐标将自动补偿。")

        # 若窗口分辨率发生变化，清空旧的自学习锚点，让引擎重新适应新分辨率
        learned = old_learned if old_size == (cw, ch) else {}

        mon_desc = (
            f"屏幕#{matched_mon.index + 1} {matched_mon.width}x{matched_mon.height}"
            f"{' (主屏)' if matched_mon.is_primary else ' (副屏)'}"
            if matched_mon
            else "未知显示器"
        )

        self.profile = CalibrationProfile(
            window_title=win.title,
            process_name=win.process_name,
            client_size=(cw, ch),
            content_rect=content_rect,
            has_letterbox=has_lb,
            monitor_index=matched_mon.index if matched_mon else 0,
            monitor_desc=mon_desc,
            dpi_scale_percent=matched_mon.scale_percent if matched_mon else 100,
            script_is_admin=script_admin,
            game_is_elevated=game_elevated,
            elevation_mismatch=elev_mismatch,
            bg_capture_ok=bg_ok,
            recommended_capture="printwindow" if bg_ok else "mss",
            recommended_input="sendmessage_cursor" if (bg_ok and not elev_mismatch) else "sendinput",
            learned_rois=learned,
            warnings=warnings,
        )
        self.save_cache()
        return self.profile

    def record_learned_roi(self, node_id: str, box_720: Tuple[int, int, int, int], pad: int = 32) -> None:
        """将全屏多尺度搜索新发现的目标位置记录为本机自适应锚点，后续帧直接极速命中。"""
        x1, y1, x2, y2 = box_720
        rx = max(0, x1 - pad)
        ry = max(0, y1 - pad)
        rw = min(1280 - rx, (x2 - x1) + pad * 2)
        rh = min(720 - ry, (y2 - y1) + pad * 2)
        self.profile.learned_rois[node_id] = [rx, ry, rw, rh]
        self.save_cache()
