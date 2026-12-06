"""Win32 控制器层：智能窗口锁定、MSS 高速截屏、SendInput 键鼠输入、全局热键与防抢鼠标保护。"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import mss
import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32
shell32 = ctypes.windll.shell32

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

# 后台消息与 PrintWindow 常量（参考 MaaFramework Win32Controller）
PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002
WM_ACTIVATE = 0x0006
WA_ACTIVE = 1
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_MOUSEWHEEL = 0x020A
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_CHAR = 0x0102
MK_LBUTTON = 0x0001
BI_RGB = 0
DIB_RGB_COLORS = 0

# 虚拟键码
VK_F8 = 0x77
VK_F9 = 0x78
VK_Q = 0x51
VK_SPACE = 0x20
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_TAB = 0x09
VK_ESCAPE = 0x1B
VK_E = 0x45
VK_F = 0x46
VK_R = 0x52

KEY_MAP = {
    "SPACE": VK_SPACE,
    "ENTER": VK_RETURN,
    "SHIFT": VK_SHIFT,
    "TAB": VK_TAB,
    "ESC": VK_ESCAPE,
    "E": VK_E,
    "F": VK_F,
    "R": VK_R,
}

MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

# SendInput 常量
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
KEYEVENTF_SCANCODE = 0x0008
KEYEVENTF_KEYUP = 0x0002

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
SM_CXSCREEN = 0
SM_CYSCREEN = 1

# 绝对排除的非游戏系统/工具进程，彻底避免误锁文件夹或终端
_IGNORED_PROCESSES = {
    "explorer.exe",
    "python.exe",
    "pythonw.exe",
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "windowsterminal.exe",
    "code.exe",
    "antigravity.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "wechat.exe",
    "qq.exe",
    "taskmgr.exe",
    "applicationframehost.exe",
}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", INPUT_UNION)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    rect: Tuple[int, int, int, int]  # (left, top, right, bottom)
    process_name: str = ""
    class_name: str = ""

    @property
    def width(self) -> int:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> int:
        return self.rect[3] - self.rect[1]


def enable_dpi_awareness() -> None:
    """启用 Per-Monitor DPI 感知，确保高分屏下截屏与点击坐标完全对齐。"""
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def is_admin() -> bool:
    try:
        return bool(shell32.IsUserAnAdmin())
    except Exception:
        return False


def get_primary_screen_rect() -> Tuple[int, int, int, int]:
    return (0, 0, user32.GetSystemMetrics(SM_CXSCREEN), user32.GetSystemMetrics(SM_CYSCREEN))


def get_cursor_pos() -> Tuple[int, int]:
    pt = POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def is_key_pressed(vk_code: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk_code) & 0x8000)


def is_window_minimized(hwnd: Optional[int]) -> bool:
    if hwnd is None:
        return False
    return bool(user32.IsIconic(hwnd))


def is_window_foreground(hwnd: Optional[int]) -> bool:
    if hwnd is None:
        return True
    if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return False
    fg = user32.GetForegroundWindow()
    if fg == hwnd:
        return True
    try:
        return user32.GetAncestor(fg, 2) == user32.GetAncestor(hwnd, 2)
    except Exception:
        return False


def get_window_client_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    if not hwnd or not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
        return None
    if user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w < 320 or h < 200:
        return None
    pt = POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return (pt.x, pt.y, pt.x + w, pt.y + h)


def _get_process_name(hwnd: int) -> str:
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not hproc:
        return ""
    try:
        size = wintypes.DWORD(260)
        buf = ctypes.create_unicode_buffer(260)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1].lower()
    except Exception:
        pass
    finally:
        kernel32.CloseHandle(hproc)
    return ""


def _get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(128)
    n = user32.GetClassNameW(hwnd, buf, 128)
    return buf.value[:n] if n > 0 else ""


def list_visible_windows() -> List[WindowInfo]:
    """枚举所有可见窗口（自动排除脚本自身进程）。"""
    results: List[WindowInfo] = []
    my_pid = kernel32.GetCurrentProcessId()
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd: int, _lp: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == my_pid:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        rect = get_window_client_rect(hwnd)
        if rect is None:
            return True
        results.append(
            WindowInfo(
                hwnd=hwnd,
                title=title,
                rect=rect,
                process_name=_get_process_name(hwnd),
                class_name=_get_class_name(hwnd),
            )
        )
        return True

    user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return results


def find_game_window(windows: List[WindowInfo]) -> Optional[WindowInfo]:
    """智能识别《棕色尘埃2》游戏窗口，彻底排除资源管理器、终端、浏览器等干扰。"""
    candidates = [
        w for w in windows
        if w.process_name not in _IGNORED_PROCESSES
        and w.class_name not in ("CabinetWClass", "ExploreWClass", "Progman", "WorkerW")
        and w.width >= 640
        and w.height >= 360
    ]

    for w in candidates:
        if any(k in w.process_name for k in ("browndust", "brown dust")) or any(
            k in w.title.lower() for k in ("browndust", "brown dust", "棕色尘埃")
        ):
            return w

    for w in candidates:
        if w.class_name == "UnityWndClass":
            return w

    for w in candidates:
        if any(k in w.process_name for k in ("mumu", "ldplayer", "hd-player", "nox")):
            return w

    return None


class ScreenCapturer:
    """基于 MSS 的高性能线程局部截屏器（返回 OpenCV BGR numpy 数组）。"""

    def __init__(self) -> None:
        self._sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()

    def grab_bgr(self, rect: Tuple[int, int, int, int]) -> np.ndarray:
        left, top, right, bottom = rect
        monitor = {
            "left": int(left),
            "top": int(top),
            "width": max(1, int(right - left)),
            "height": max(1, int(bottom - top)),
        }
        raw = self._sct.grab(monitor)
        # MSS 返回 BGRA，切片去掉 Alpha 通道即可得到 BGR
        return np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()


def click_screen(x: int, y: int, jitter: int = 3, hold_sec: float = 0.05) -> Tuple[int, int]:
    """使用 Win32 SendInput 在屏幕绝对坐标执行左键点击。"""
    tx = x + random.randint(-jitter, jitter)
    ty = y + random.randint(-jitter, jitter)

    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)

    nx = int((tx - vx) * 65535 / max(1, vw - 1))
    ny = int((ty - vy) * 65535 / max(1, vh - 1))

    extra = ctypes.c_ulong(0)

    def _send(flags: int) -> None:
        inp = INPUT(
            type=INPUT_MOUSE,
            union=INPUT_UNION(
                mi=MOUSEINPUT(
                    dx=nx,
                    dy=ny,
                    mouseData=0,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=ctypes.pointer(extra),
                )
            ),
        )
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    base = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    _send(base | MOUSEEVENTF_MOVE)
    time.sleep(0.02)
    _send(base | MOUSEEVENTF_LEFTDOWN)
    time.sleep(hold_sec)
    _send(base | MOUSEEVENTF_LEFTUP)
    return tx, ty


def press_key(key_name: str, hold_sec: float = 0.06) -> None:
    """使用硬件扫描码（ScanCode）发送按键，完美兼容 Unity / DirectInput 游戏（如空格冲刺）。"""
    vk = KEY_MAP.get(key_name.upper())
    if vk is None:
        return
    scan = user32.MapVirtualKeyW(vk, 0)
    extra = ctypes.c_ulong(0)

    def _send(flags: int) -> None:
        inp = INPUT(
            type=INPUT_KEYBOARD,
            union=INPUT_UNION(
                ki=KEYBDINPUT(
                    wVk=0,
                    wScan=scan,
                    dwFlags=KEYEVENTF_SCANCODE | flags,
                    time=0,
                    dwExtraInfo=ctypes.pointer(extra),
                )
            ),
        )
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    _send(0)
    time.sleep(hold_sec)
    _send(KEYEVENTF_KEYUP)


# 64位 Windows 下显式声明 GDI/User32 句柄与指针类型，彻底避免指针截断与 OverflowError
user32.GetDC.argtypes = [wintypes.HWND]
user32.GetDC.restype = ctypes.c_void_p
user32.ReleaseDC.argtypes = [wintypes.HWND, ctypes.c_void_p]
user32.ReleaseDC.restype = ctypes.c_int
user32.PrintWindow.argtypes = [wintypes.HWND, ctypes.c_void_p, wintypes.UINT]
user32.PrintWindow.restype = wintypes.BOOL
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
user32.PostMessageW.restype = wintypes.BOOL
user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
user32.SendMessageW.restype = ctypes.c_ssize_t

gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
gdi32.DeleteDC.restype = wintypes.BOOL
gdi32.CreateCompatibleBitmap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
gdi32.CreateCompatibleBitmap.restype = ctypes.c_void_p
gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
gdi32.SelectObject.restype = ctypes.c_void_p
gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
gdi32.DeleteObject.restype = wintypes.BOOL
gdi32.GetDIBits.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    wintypes.UINT,
    wintypes.UINT,
    ctypes.c_void_p,
    ctypes.c_void_p,
    wintypes.UINT,
]
gdi32.GetDIBits.restype = ctypes.c_int


def capture_window_background(hwnd: int) -> Optional[np.ndarray]:
    """使用 DWM PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT) 后台截取游戏客户区。

    即使游戏窗口被其他软件完全遮挡（只要未最小化），依然能直接拿到纯游戏画面，返回 BGR numpy 数组。
    """
    if not hwnd or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    crect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(crect)):
        return None
    w = crect.right - crect.left
    h = crect.bottom - crect.top
    if w < 100 or h < 100:
        return None

    hwnd_dc = user32.GetDC(hwnd)
    if not hwnd_dc:
        return None
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old_bmp = gdi32.SelectObject(mem_dc, bmp)
    try:
        # PW_CLIENTONLY | PW_RENDERFULLCONTENT = 3：直接向 DWM 抓取客户区合成画面
        ok = user32.PrintWindow(hwnd, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        if not ok:
            return None

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # 负值表示自上而下扫描，免翻转
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        buf = np.empty((h, w, 4), dtype=np.uint8)
        rows = gdi32.GetDIBits(
            mem_dc,
            bmp,
            0,
            h,
            ctypes.c_void_p(buf.ctypes.data),
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
        )
        if rows == 0:
            return None
        bgr = buf[:, :, :3].copy()
        # 若整帧纯黑（极少数独占全屏模式），返回 None 由上层回退到 MSS
        if int(bgr.max()) == 0:
            return None
        return bgr
    finally:
        gdi32.SelectObject(mem_dc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)


def click_window_background(
    hwnd: int,
    client_x: int,
    client_y: int,
    jitter: int = 3,
    hold_sec: float = 0.06,
    method: str = "sendmessage_cursor",
) -> Tuple[int, int]:
    """参考 MaaFramework Win32 输入方案：支持 SendMessageWithCursorPos 与 PostMessageWithCursorPos。

    - sendmessage_cursor：先发 WM_ACTIVATE(WA_ACTIVE) 唤醒 Unity 后台输入，同步 SendMessageW 确保点击生效；
    - postmessage_cursor：异步 PostMessageW + 瞬移光标，兼容部分会阻塞 SendMessage 的窗口。
    """
    cx = max(0, int(client_x + random.randint(-jitter, jitter)))
    cy = max(0, int(client_y + random.randint(-jitter, jitter)))
    lparam = ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)

    pt = POINT(cx, cy)
    has_screen = bool(user32.ClientToScreen(hwnd, ctypes.byref(pt)))
    orig_x, orig_y = get_cursor_pos()

    msg_fn = user32.PostMessageW if method == "postmessage_cursor" else user32.SendMessageW

    try:
        # 唤醒 Unity 后台消息响应（不会把窗口拉到前台）
        msg_fn(hwnd, WM_ACTIVATE, WA_ACTIVE, 0)
        if has_screen:
            user32.SetCursorPos(pt.x, pt.y)
        msg_fn(hwnd, WM_MOUSEMOVE, 0, lparam)
        time.sleep(0.025)
        msg_fn(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lparam)
        time.sleep(hold_sec)
        msg_fn(hwnd, WM_LBUTTONUP, 0, lparam)
        time.sleep(0.02)
    finally:
        if has_screen:
            user32.SetCursorPos(orig_x, orig_y)

    return cx, cy


def press_key_background(hwnd: int, key_name: str, hold_sec: float = 0.08) -> None:
    """定向向游戏窗口句柄发送后台按键（WM_ACTIVATE + 同步 SendMessageW，绝不把按键打到用户工作软件里）。"""
    vk = KEY_MAP.get(key_name.upper())
    if vk is None:
        return
    scan = user32.MapVirtualKeyW(vk, 0)
    lparam_down = 1 | (scan << 16)
    lparam_up = 1 | (scan << 16) | (1 << 30) | (1 << 31)
    user32.SendMessageW(hwnd, WM_ACTIVATE, WA_ACTIVE, 0)
    user32.SendMessageW(hwnd, WM_KEYDOWN, vk, lparam_down)
    if vk in (VK_SPACE, VK_RETURN, VK_E, VK_F, VK_R):
        user32.SendMessageW(hwnd, WM_CHAR, vk, lparam_down)
    time.sleep(hold_sec)
    user32.SendMessageW(hwnd, WM_KEYUP, vk, lparam_up)


def scroll_window(
    hwnd: Optional[int],
    client_x: int,
    client_y: int,
    notches: int = -3,
    use_background: bool = True,
    win_rect: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """在指定客户区坐标处执行鼠标滚轮翻页（notches < 0 向下滚动，> 0 向上滚动）。

    注：Win32 WM_MOUSEWHEEL 的 lParam 必须为屏幕绝对坐标（而非客户区坐标）。
    """
    wheel_delta = int(notches * 120)
    if use_background and hwnd:
        pt = POINT(int(client_x), int(client_y))
        has_screen = bool(user32.ClientToScreen(hwnd, ctypes.byref(pt)))
        orig_x, orig_y = get_cursor_pos()
        sx = pt.x if has_screen else int(client_x)
        sy = pt.y if has_screen else int(client_y)
        wparam = (wheel_delta & 0xFFFF) << 16
        lparam = ((sy & 0xFFFF) << 16) | (sx & 0xFFFF)
        try:
            user32.SendMessageW(hwnd, WM_ACTIVATE, WA_ACTIVE, 0)
            if has_screen:
                user32.SetCursorPos(sx, sy)
            user32.SendMessageW(hwnd, WM_MOUSEWHEEL, wparam, lparam)
            time.sleep(0.05)
        finally:
            if has_screen:
                user32.SetCursorPos(orig_x, orig_y)
        return

    # 前台 SendInput 滚轮模式
    if win_rect is not None:
        sx = win_rect[0] + int(client_x)
        sy = win_rect[1] + int(client_y)
        user32.SetCursorPos(sx, sy)
        time.sleep(0.03)
    inp = INPUT(
        type=INPUT_MOUSE,
        union=INPUT_UNION(
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=ctypes.c_uint32(wheel_delta & 0xFFFFFFFF).value,
                dwFlags=MOUSEEVENTF_WHEEL,
                time=0,
                dwExtraInfo=None,
            )
        ),
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
    time.sleep(0.05)


def drag_window(
    hwnd: Optional[int],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    steps: int = 26,
    duration_sec: float = 0.48,
    end_hold_sec: float = 0.14,
    use_background: bool = True,
    win_rect: Optional[Tuple[int, int, int, int]] = None,
    method: str = "sendmessage_cursor",
) -> None:
    """防误触缓出平滑拖拽（专为 Unity ScrollRect 高阻尼列表设计，如游戏卡珍藏集横滑翻页）。

    关键防误触与消惯性设计：
    1. 采用 Ease-Out 缓出曲线分 26 步插值，起手迅速拉开 >25px 触发 Unity BeginDrag（自动取消 Click，绝不误点进卡带）；
    2. 拖到终点后按住左键原地停顿 140ms 再松手，彻底消除惯性甩飞。
    """
    steps = max(8, int(steps))
    step_dt = max(0.008, duration_sec / float(steps))

    if use_background and hwnd:
        pt1 = POINT(int(x1), int(y1))
        has_screen = bool(user32.ClientToScreen(hwnd, ctypes.byref(pt1)))
        orig_x, orig_y = get_cursor_pos()
        msg_fn = user32.PostMessageW if method == "postmessage_cursor" else user32.SendMessageW

        def _lp(cx: int, cy: int) -> int:
            return ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)

        try:
            msg_fn(hwnd, WM_ACTIVATE, WA_ACTIVE, 0)
            if has_screen:
                user32.SetCursorPos(pt1.x, pt1.y)
            msg_fn(hwnd, WM_MOUSEMOVE, 0, _lp(int(x1), int(y1)))
            time.sleep(0.03)
            msg_fn(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, _lp(int(x1), int(y1)))
            time.sleep(0.035)

            for i in range(1, steps + 1):
                t = i / float(steps)
                # Ease-Out Cubic：起手快（立刻触发 Drag 取消 Click），收尾慢（稳稳停住）
                ease = 1.0 - (1.0 - t) ** 3
                cx = int(round(x1 + (x2 - x1) * ease))
                cy = int(round(y1 + (y2 - y1) * ease))
                if has_screen:
                    pt_cur = POINT(cx, cy)
                    if user32.ClientToScreen(hwnd, ctypes.byref(pt_cur)):
                        user32.SetCursorPos(pt_cur.x, pt_cur.y)
                msg_fn(hwnd, WM_MOUSEMOVE, MK_LBUTTON, _lp(cx, cy))
                time.sleep(step_dt)

            # 终点原地停顿消惯性后再抬起左键
            time.sleep(end_hold_sec)
            msg_fn(hwnd, WM_LBUTTONUP, 0, _lp(int(x2), int(y2)))
            time.sleep(0.04)
        finally:
            if has_screen:
                user32.SetCursorPos(orig_x, orig_y)
        return

    # 前台 SendInput 平滑拖拽
    ox, oy = (win_rect[0], win_rect[1]) if win_rect is not None else (0, 0)
    sx1, sy1 = ox + int(x1), oy + int(y1)
    sx2, sy2 = ox + int(x2), oy + int(y2)
    user32.SetCursorPos(sx1, sy1)
    time.sleep(0.03)
    down = INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, None)))
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
    time.sleep(0.035)
    for i in range(1, steps + 1):
        t = i / float(steps)
        ease = 1.0 - (1.0 - t) ** 3
        cx = int(round(sx1 + (sx2 - sx1) * ease))
        cy = int(round(sy1 + (sy2 - sy1) * ease))
        user32.SetCursorPos(cx, cy)
        time.sleep(step_dt)
    time.sleep(end_hold_sec)
    up = INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, None)))
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))
    time.sleep(0.04)
