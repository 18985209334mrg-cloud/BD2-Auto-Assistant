"""棕色尘埃2 自动化控制台（参考 MFABD2 三栏卡片式现代暗色仪表盘布局）。

布局结构：
- 顶部方案标签栏 + 控制器连接条（选择 Pipeline / 游戏窗口 / 置顶 / 开始任务主按钮）
- 左栏：【任务/节点列表】（含“全局任务配置”+ 全部 Pipeline 节点独立勾选与实时分数）+ 【实时视图】（OpenCV 标注预览）
- 中栏：【任务设置】（点击左栏任意项动态切换对应参数/开关）+ 【任务说明】（动态展示节点说明、快捷键与扩展指南）
- 右栏：【日志】（全高时间轴日志卡片，内置抓拍诊断图、打开目录、清空按钮）
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import glob
import os
import threading
import time
import tkinter as tk
import winsound
from tkinter import ttk
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from core.config_store import ConfigStore
from core.controller import (
    MOD_ALT,
    MOD_NOREPEAT,
    VK_F8,
    VK_F9,
    VK_Q,
    WM_HOTKEY,
    ScreenCapturer,
    WindowInfo,
    capture_window_background,
    click_screen,
    click_window_background,
    drag_window,
    find_game_window,
    get_cursor_pos,
    get_primary_screen_rect,
    get_window_client_rect,
    is_admin,
    is_key_pressed,
    is_window_foreground,
    is_window_minimized,
    list_visible_windows,
    press_key,
    press_key_background,
    scroll_window,
    user32,
)
from core.collection_scanner import CollectionOrderTester
from core.ocr_engine import get_ocr_engine
from core.pipeline_engine import PipelineEngine, PipelineEvalResult, discover_pipelines
from core.scanner import EnvironmentScanner
from core.trade_engine import TradeArbitrageEngine, TradeAutoRunner

INPUT_MODE_CHOICES = [
    ("sendmessage_cursor", "SendMessage 后台 (推荐)"),
    ("postmessage_cursor", "PostMessage 后台"),
    ("sendinput", "SendInput 前台兼容"),
]
_INPUT_KEY_TO_LABEL = dict(INPUT_MODE_CHOICES)
_INPUT_LABEL_TO_KEY = {v: k for k, v in INPUT_MODE_CHOICES}

SPRINT_MODE_CHOICES = [
    ("click_btn", "后台点冲刺靴 (零键盘干扰，推荐)"),
    ("bg_key", "后台窗口按键 (不抢输入法)"),
    ("fg_key_only", "仅游戏在前台时按硬件键 (不扰办公)"),
]
_SPRINT_KEY_TO_LABEL = dict(SPRINT_MODE_CHOICES)
_SPRINT_LABEL_TO_KEY = {v: k for k, v in SPRINT_MODE_CHOICES}
SPRINT_KEY_OPTIONS = ["SPACE", "SHIFT", "E", "F", "R"]

# 现代深邃暗蓝配色（参考 MFABD2）
BG_ROOT = "#0d131f"
BG_BAR = "#131c2e"
BG_CARD = "#162033"
BG_ITEM = "#1c283f"
BG_ITEM_SEL = "#1e3a5f"
BG_INPUT = "#0c121e"
BORDER_CARD = "#24344d"
ACCENT_BLUE = "#2563eb"
ACCENT_CYAN = "#38bdf8"
TEXT_MAIN = "#f1f5f9"
TEXT_SUB = "#94a3b8"
TEXT_DIM = "#64748b"

PREVIEW_W = 304
PREVIEW_H = 171

HK_TOGGLE = 2001  # F8
HK_STOP = 2002    # F9
HK_QUIT = 2003    # Alt+Q


def _beep(freq: int, duration_ms: int = 85) -> None:
    def _run() -> None:
        try:
            winsound.Beep(freq, duration_ms)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


class MainQuestBotApp:
    def __init__(self, root: tk.Tk, project_root: str) -> None:
        self.root = root
        self.project_root = project_root
        self.pipeline_dir = os.path.join(project_root, "pipeline")
        self.template_dir = os.path.join(project_root, "assets", "templates")
        self.debug_dir = os.path.join(project_root, "debug_logs")
        os.makedirs(self.debug_dir, exist_ok=True)
        self.log_file_path = os.path.join(self.debug_dir, "run.log")

        self.config = ConfigStore(os.path.join(project_root, "config.json"))
        self.scanner = EnvironmentScanner(os.path.join(project_root, "calibration.json"))
        self.trade_engine = TradeArbitrageEngine(project_root)
        self._pipelines: List[Tuple[str, str, str]] = discover_pipelines(self.pipeline_dir)
        if not self._pipelines:
            raise FileNotFoundError(f"未在 {self.pipeline_dir} 下找到任何 .json 任务配置文件！")

        saved_pl = str(self.config.get("active_pipeline", "main_quest.json"))
        chosen = next((p for p in self._pipelines if p[0] == saved_pl), self._pipelines[0])
        self._active_pipeline_file = chosen[0]
        self.pipeline_path = chosen[2]
        self.engine = PipelineEngine(self.pipeline_path, self.template_dir)

        self.root.title("BD2 Auto Assistant | 棕色尘埃2 主线全自动助手 [MAA Pipeline]")
        self.root.configure(bg=BG_ROOT)
        self.root.geometry("1120x680+24+24")
        self.root.minsize(1040, 620)

        # 运行状态
        self._stop_app = False
        self._running = False
        self._trade_running = False
        self._trade_stop_flag = False
        self._col_test_running = False
        self._col_test_stop_flag = False
        self._smart_mode = True
        self._selected_hwnd: Optional[int] = None
        self._smart_locked_title = ""
        self._last_smart_scan = 0.0
        self._last_bg_warn = 0.0
        self._next_action_allowed = 0.0
        self._consec_node_id: Optional[str] = None
        self._consec_count: int = 0
        self._quest_before_f_time: float = 0.0
        self._idle_since: Optional[float] = None
        self._last_stuck_snap: float = 0.0
        self._latest_raw_bgr = None

        # 5 大保险机制状态
        self._same_action_node: Optional[str] = None
        self._same_action_streak: int = 0
        self._defeat_streak: int = 0
        self._last_combat_time: float = 0.0
        self._last_progress_time: float = time.perf_counter()
        self._static_ref_gray = None
        self._static_since: Optional[float] = None
        self._last_static_tap: float = 0.0
        self._action_counts: Dict[str, int] = {n["id"]: 0 for n in self.engine.nodes}

        # 当前在左栏选中的条目（"__GLOBAL__" 表示全局任务配置，其余为节点 node_id）
        self._selected_item_id: str = "__GLOBAL__"

        # 线程共享渲染
        self._lock = threading.Lock()
        self._latest_preview_rgb = None
        self._latest_eval: Optional[PipelineEvalResult] = None
        self._latest_fps_ms: float = 0.0
        self._logs: List[str] = []
        self._tk_img: Optional[ImageTk.PhotoImage] = None
        self._windows: List[WindowInfo] = []

        # 控制变量
        self.var_pipeline = tk.StringVar(value=chosen[1])
        self.var_window = tk.StringVar()
        self.var_bg_mode = tk.BooleanVar(value=bool(self.config.get("bg_mode", True)))
        saved_in_mode = str(self.config.get("input_mode", "sendmessage_cursor"))
        self.var_input_mode = tk.StringVar(
            value=_INPUT_KEY_TO_LABEL.get(saved_in_mode, INPUT_MODE_CHOICES[0][1])
        )
        saved_sp_mode = str(self.config.get("sprint_mode", "click_btn"))
        self.var_sprint_mode = tk.StringVar(
            value=_SPRINT_KEY_TO_LABEL.get(saved_sp_mode, SPRINT_MODE_CHOICES[0][1])
        )
        self.var_sprint_key = tk.StringVar(value=str(self.config.get("sprint_key", "SPACE")).upper())
        self.var_enable_ocr = tk.BooleanVar(value=bool(self.config.get("enable_ocr", True)))
        self.var_enable_sprint = tk.BooleanVar(value=bool(self.config.get("enable_sprint", True)))
        self.var_only_fg = tk.BooleanVar(value=bool(self.config.get("only_foreground", True)))
        self.var_safety_guards = tk.BooleanVar(value=bool(self.config.get("safety_guards", True)))
        self.var_static_tap = tk.BooleanVar(value=bool(self.config.get("static_tap", True)))
        self.var_diag_mode = tk.BooleanVar(value=bool(self.config.get("diag_mode", True)))
        self.var_min_on_start = tk.BooleanVar(value=bool(self.config.get("min_on_start", False)))
        self.var_preview_only = tk.BooleanVar(value=bool(self.config.get("preview_only", False)))
        self.var_topmost = tk.BooleanVar(value=bool(self.config.get("topmost", True)))
        self.var_th_offset = tk.DoubleVar(value=float(self.config.get("threshold_offset", 0.0)))
        self.var_poll = tk.DoubleVar(value=float(self.config.get("poll_interval", 0.18)))

        # 左栏任务节点控件表
        self._node_vars: Dict[str, tk.BooleanVar] = {}
        self._list_row_frames: Dict[str, tk.Frame] = {}
        self._list_score_lbls: Dict[str, tk.Label] = {}
        self._detail_score_lbl: Optional[tk.Label] = None
        self._detail_count_lbl: Optional[tk.Label] = None
        self._detail_bar: Optional[ttk.Progressbar] = None

        self._style = ttk.Style()
        self._setup_styles()
        self._build_ui()
        self._rebuild_task_list()
        self._select_list_item("__GLOBAL__")
        self._refresh_windows(auto_select=True)
        self._apply_topmost()

        self._log(f"已加载方案：{chosen[1]}（共 {len(self.engine.nodes)} 个节点）。")
        self._log("全局快捷键：F8 启停 | F9 停止 | Alt+Q 退出 | 鼠标甩最左上角急停。")
        if not is_admin():
            self._log("提示：当前非管理员权限。如游戏无响应，请右键【启动脚本.bat】以管理员身份运行。")

        # 后台线程预热离线 OCR，并自动执行首次 PC 多屏/黑边/权限扫描校准
        threading.Thread(target=self._startup_auto_scan, daemon=True).start()
        threading.Thread(target=self._hotkey_loop, daemon=True).start()
        threading.Thread(target=self._worker_loop, daemon=True).start()

        self.root.after(70, self._ui_tick)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_styles(self) -> None:
        self._style.theme_use("clam")
        self._style.configure(
            "MFA.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_ITEM,
            foreground=TEXT_MAIN,
            arrowcolor=TEXT_SUB,
            borderwidth=0,
        )
        self._style.configure(
            "MFA.Horizontal.TProgressbar",
            troughcolor=BG_INPUT,
            background=ACCENT_CYAN,
            borderwidth=0,
            thickness=10,
        )

    def _make_card(self, parent: tk.Widget, title: str, right_tools: Optional[List[Tuple[str, object]]] = None) -> tk.Frame:
        """构建 MFABD2 风格圆角感深色卡片，返回内容容器 frame。"""
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_CARD,
            highlightthickness=1,
        )
        head = tk.Frame(card, bg=BG_CARD, padx=12, pady=8)
        head.pack(fill="x")
        tk.Label(head, text=title, font=("Microsoft YaHei UI", 9, "bold"), fg=TEXT_MAIN, bg=BG_CARD).pack(side="left")
        if right_tools:
            for label, cmd in reversed(right_tools):
                tk.Button(
                    head,
                    text=label,
                    command=cmd,
                    bg=BG_ITEM,
                    fg=ACCENT_CYAN,
                    activebackground=BG_ITEM_SEL,
                    activeforeground=TEXT_MAIN,
                    font=("Microsoft YaHei UI", 8),
                    relief="flat",
                    padx=7,
                    pady=2,
                    cursor="hand2",
                ).pack(side="right", padx=(4, 0))
        tk.Frame(card, bg=BORDER_CARD, height=1).pack(fill="x")
        body = tk.Frame(card, bg=BG_CARD, padx=10, pady=8)
        body.pack(fill="both", expand=True)
        return card, body

    def _build_ui(self) -> None:
        # ========== 顶部 1：方案标签条 ==========
        tab_strip = tk.Frame(self.root, bg=BG_BAR, padx=14, pady=6)
        tab_strip.pack(fill="x")

        tk.Label(
            tab_strip,
            text="✦  BD2 Auto",
            font=("Microsoft YaHei UI", 10, "bold"),
            fg=ACCENT_CYAN,
            bg=BG_BAR,
        ).pack(side="left", padx=(0, 14))

        self.pipeline_tabs_frame = tk.Frame(tab_strip, bg=BG_BAR)
        self.pipeline_tabs_frame.pack(side="left")
        self._rebuild_pipeline_tabs()

        self.btn_pin = tk.Button(
            tab_strip,
            text="📌 置顶: 开",
            command=self._toggle_topmost_btn,
            bg=BG_ITEM,
            fg=TEXT_MAIN,
            font=("Microsoft YaHei UI", 8),
            relief="flat",
            padx=8,
            pady=3,
            cursor="hand2",
        )
        self.btn_pin.pack(side="right")

        self.lbl_status_pill = tk.Label(
            tab_strip,
            text="● 待机监控中",
            font=("Microsoft YaHei UI", 8, "bold"),
            fg=TEXT_SUB,
            bg=BG_INPUT,
            padx=10,
            pady=3,
        )
        self.lbl_status_pill.pack(side="right", padx=(0, 8))

        tk.Frame(self.root, bg=BORDER_CARD, height=1).pack(fill="x")

        # ========== 顶部 1.5：独立快捷工具栏（绝不被方案标签挤出视野） ==========
        tool_strip = tk.Frame(self.root, bg="#101827", padx=14, pady=5)
        tool_strip.pack(fill="x")

        tk.Label(tool_strip, text="快捷工具", font=("Microsoft YaHei UI", 8), fg=TEXT_DIM, bg="#101827").pack(
            side="left", padx=(0, 8)
        )

        tk.Button(
            tool_strip,
            text="↻ 重载配置",
            command=self._reload_pipeline,
            bg=BG_ITEM,
            fg=ACCENT_CYAN,
            font=("Microsoft YaHei UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            tool_strip,
            text="🔍 扫描校准",
            command=self._manual_env_scan,
            bg=BG_ITEM,
            fg="#4ade80",
            font=("Microsoft YaHei UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=(0, 6))

        self.btn_trade_auto = tk.Button(
            tool_strip,
            text="▶ 自动跑商",
            command=self._toggle_trade_auto,
            bg=BG_ITEM,
            fg="#facc15",
            font=("Microsoft YaHei UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        )
        self.btn_trade_auto.pack(side="left", padx=(0, 6))

        tk.Button(
            tool_strip,
            text="📊 跑商报表",
            command=self._open_trade_report,
            bg=BG_ITEM,
            fg="#c084fc",
            font=("Microsoft YaHei UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        ).pack(side="left", padx=(0, 6))

        self.btn_col_test = tk.Button(
            tool_strip,
            text="🧪 卡带顺序测试",
            command=self._toggle_collection_test,
            bg="#7c2d12",
            fg="#fed7aa",
            font=("Microsoft YaHei UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
        )
        self.btn_col_test.pack(side="left", padx=(0, 6))

        tk.Frame(self.root, bg=BORDER_CARD, height=1).pack(fill="x")

        # ========== 顶部 2：控制器连接条（仿 MFABD2 顶栏） ==========
        ctrl_bar = tk.Frame(
            self.root,
            bg=BG_CARD,
            highlightbackground=BORDER_CARD,
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        ctrl_bar.pack(fill="x", padx=12, pady=(10, 8))

        tk.Label(ctrl_bar, text="任务方案", font=("Microsoft YaHei UI", 8), fg=TEXT_SUB, bg=BG_CARD).pack(side="left")
        self.combo_pipeline = ttk.Combobox(
            ctrl_bar,
            textvariable=self.var_pipeline,
            values=[p[1] for p in self._pipelines],
            state="readonly",
            width=26,
            style="MFA.TCombobox",
        )
        self.combo_pipeline.pack(side="left", padx=(6, 14))
        self.combo_pipeline.bind("<<ComboboxSelected>>", self._on_pipeline_selected)

        tk.Label(ctrl_bar, text="当前控制器", font=("Microsoft YaHei UI", 8), fg=TEXT_SUB, bg=BG_CARD).pack(side="left")
        self.combo_win = ttk.Combobox(
            ctrl_bar,
            textvariable=self.var_window,
            state="readonly",
            width=34,
            style="MFA.TCombobox",
        )
        self.combo_win.pack(side="left", padx=(6, 6), fill="x", expand=True)
        self.combo_win.bind("<<ComboboxSelected>>", self._on_win_selected)

        tk.Button(
            ctrl_bar,
            text="刷新窗口",
            command=lambda: self._refresh_windows(auto_select=False),
            bg=BG_ITEM,
            fg=TEXT_MAIN,
            font=("Microsoft YaHei UI", 8),
            relief="flat",
            padx=9,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(0, 10))

        self.btn_stop = tk.Button(
            ctrl_bar,
            text="■ 停止 (F9)",
            command=self.stop_running,
            bg="#334155",
            fg="#cbd5e1",
            font=("Microsoft YaHei UI", 9, "bold"),
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.btn_stop.pack(side="right", padx=(6, 0))

        self.btn_start = tk.Button(
            ctrl_bar,
            text="▶ 开始任务 (F8)",
            command=self.toggle_running,
            bg=ACCENT_BLUE,
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            font=("Microsoft YaHei UI", 9, "bold"),
            relief="flat",
            padx=16,
            pady=5,
            cursor="hand2",
        )
        self.btn_start.pack(side="right")

        # ========== 主体三栏仪表盘 ==========
        grid = tk.Frame(self.root, bg=BG_ROOT)
        grid.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        grid.columnconfigure(0, weight=0, minsize=330)  # 左栏：任务列表 + 实时视图
        grid.columnconfigure(1, weight=1, minsize=340)  # 中栏：任务设置 + 任务说明
        grid.columnconfigure(2, weight=1, minsize=360)  # 右栏：全高日志
        grid.rowconfigure(0, weight=1)

        # ----- 左栏 -----
        col_left = tk.Frame(grid, bg=BG_ROOT)
        col_left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        col_left.rowconfigure(0, weight=1)
        col_left.rowconfigure(1, weight=0)
        col_left.columnconfigure(0, weight=1)

        task_card, self.task_list_body = self._make_card(
            col_left,
            "任务列表",
            right_tools=[
                ("全选", lambda: self._set_all_nodes(True)),
                ("全不选", lambda: self._set_all_nodes(False)),
            ],
        )
        task_card.grid(row=0, column=0, sticky="nsew", pady=(0, 10))

        # 给任务列表加滚动画布，支持未来扩展 20+ 节点不溢出
        self.list_canvas = tk.Canvas(self.task_list_body, bg=BG_CARD, highlightthickness=0, bd=0)
        self.list_scroll = ttk.Scrollbar(self.task_list_body, orient="vertical", command=self.list_canvas.yview)
        self.list_inner = tk.Frame(self.list_canvas, bg=BG_CARD)
        self.list_inner.bind(
            "<Configure>",
            lambda _e: self.list_canvas.configure(scrollregion=self.list_canvas.bbox("all")),
        )
        self._list_win_id = self.list_canvas.create_window((0, 0), window=self.list_inner, anchor="nw")
        self.list_canvas.bind(
            "<Configure>",
            lambda e: self.list_canvas.itemconfigure(self._list_win_id, width=e.width),
        )
        self.list_canvas.configure(yscrollcommand=self.list_scroll.set)
        self.list_canvas.pack(side="left", fill="both", expand=True)
        self.list_scroll.pack(side="right", fill="y")

        # 左下：实时视图卡片
        view_card, view_body = self._make_card(
            col_left,
            "实时视图",
            right_tools=[("抓拍", self._manual_snapshot)],
        )
        view_card.grid(row=1, column=0, sticky="ew")

        # 必须先绑定一张 304x171 像素占位图，防止 Tkinter 把无图 Label 的 width/height 当作字符数撑爆布局！
        self._tk_img = ImageTk.PhotoImage(Image.new("RGB", (PREVIEW_W, PREVIEW_H), (7, 11, 20)))
        self.preview_lbl = tk.Label(
            view_body,
            bg="#070b14",
            image=self._tk_img,
            width=PREVIEW_W,
            height=PREVIEW_H,
        )
        self.preview_lbl.pack()

        self.lbl_view_meta = tk.Label(
            view_body,
            text="等待识别... | 0.0ms | 心跳 0s",
            font=("Consolas", 8),
            fg=ACCENT_CYAN,
            bg=BG_CARD,
        )
        self.lbl_view_meta.pack(anchor="w", pady=(5, 0))

        # ----- 中栏 -----
        col_mid = tk.Frame(grid, bg=BG_ROOT)
        col_mid.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        col_mid.rowconfigure(0, weight=3)
        col_mid.rowconfigure(1, weight=2)
        col_mid.columnconfigure(0, weight=1)

        cfg_card, self.settings_body = self._make_card(
            col_mid,
            "任务设置",
            right_tools=[("打开配置目录", lambda: self._open_folder(self.pipeline_dir))],
        )
        cfg_card.grid(row=0, column=0, sticky="nsew", pady=(0, 10))

        desc_card, self.desc_body = self._make_card(
            col_mid,
            "任务说明",
            right_tools=[("打开模板目录", lambda: self._open_folder(self.template_dir))],
        )
        desc_card.grid(row=1, column=0, sticky="nsew")

        self.txt_desc = tk.Text(
            self.desc_body,
            bg=BG_CARD,
            fg="#cbd5e1",
            font=("Microsoft YaHei UI", 9),
            relief="flat",
            state="disabled",
            wrap="word",
            bd=0,
        )
        self.txt_desc.pack(fill="both", expand=True)

        # ----- 右栏（全高日志） -----
        col_right = tk.Frame(grid, bg=BG_ROOT)
        col_right.grid(row=0, column=2, sticky="nsew")
        col_right.rowconfigure(0, weight=1)
        col_right.columnconfigure(0, weight=1)

        log_card, log_body = self._make_card(
            col_right,
            "日志",
            right_tools=[
                ("目录", lambda: self._open_folder(self.debug_dir)),
                ("清空", self._clear_logs),
            ],
        )
        log_card.grid(row=0, column=0, sticky="nsew")

        self.txt_log = tk.Text(
            log_body,
            bg="#0e1626",
            fg="#cbd5e1",
            font=("Consolas", 9),
            relief="flat",
            state="disabled",
            wrap="word",
            bd=0,
            padx=6,
            pady=4,
        )
        log_scroll = ttk.Scrollbar(log_body, orient="vertical", command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_scroll.set)
        self.txt_log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    def _rebuild_pipeline_tabs(self) -> None:
        for w in self.pipeline_tabs_frame.winfo_children():
            w.destroy()
        for fname, display, fpath in self._pipelines:
            is_cur = fname == self._active_pipeline_file
            short_name = display.split(" (")[0]
            btn = tk.Button(
                self.pipeline_tabs_frame,
                text=short_name,
                command=lambda fn=fname, dp=display, fp=fpath: self._switch_pipeline(fn, dp, fp),
                bg=BG_ITEM_SEL if is_cur else BG_BAR,
                fg=ACCENT_CYAN if is_cur else TEXT_SUB,
                font=("Microsoft YaHei UI", 8, "bold" if is_cur else "normal"),
                relief="flat",
                padx=10,
                pady=3,
                cursor="hand2",
            )
            btn.pack(side="left", padx=(0, 4))

    def _rebuild_task_list(self) -> None:
        for w in self.list_inner.winfo_children():
            w.destroy()
        self._node_vars.clear()
        self._list_row_frames.clear()
        self._list_score_lbls.clear()
        self._action_counts = {n["id"]: 0 for n in self.engine.nodes}

        # 第一行固定为【全局任务配置】（参考 MFABD2）
        self._add_list_row("__GLOBAL__", "⚙ 全局任务配置", is_global=True, color=ACCENT_CYAN)

        disabled_map: Dict[str, List[str]] = self.config.get("disabled_nodes", {}) or {}
        disabled_set = set(disabled_map.get(self._active_pipeline_file, []))

        for node in self.engine.nodes:
            nid = node["id"]
            var = tk.BooleanVar(value=(nid not in disabled_set))
            self._node_vars[nid] = var
            self._add_list_row(
                nid,
                f"[节点] {node['name']}",
                is_global=False,
                var=var,
                color=node.get("color", ACCENT_CYAN),
            )

    def _add_list_row(
        self,
        item_id: str,
        label_text: str,
        is_global: bool,
        var: Optional[tk.BooleanVar] = None,
        color: str = ACCENT_CYAN,
    ) -> None:
        row = tk.Frame(self.list_inner, bg=BG_CARD, padx=6, pady=4, cursor="hand2")
        row.pack(fill="x", pady=1)
        self._list_row_frames[item_id] = row

        if not is_global and var is not None:
            cb = tk.Checkbutton(
                row,
                variable=var,
                command=self._save_config,
                bg=BG_CARD,
                activebackground=BG_CARD,
                selectcolor=ACCENT_BLUE,
                fg="#ffffff",
                bd=0,
                highlightthickness=0,
            )
            cb.pack(side="left")

        lbl = tk.Label(
            row,
            text=label_text,
            font=("Microsoft YaHei UI", 9, "bold" if is_global else "normal"),
            fg=TEXT_MAIN if is_global else "#e2e8f0",
            bg=BG_CARD,
            anchor="w",
        )
        lbl.pack(side="left", fill="x", expand=True, padx=(2, 4))

        if not is_global:
            sc = tk.Label(row, text="0%", font=("Consolas", 8), fg=TEXT_DIM, bg=BG_CARD, width=4, anchor="e")
            sc.pack(side="right", padx=(2, 4))
            self._list_score_lbls[item_id] = sc

        gear = tk.Label(row, text="⚙", font=("Segoe UI Symbol", 9), fg=TEXT_DIM, bg=BG_CARD)
        gear.pack(side="right")

        for widget in (row, lbl, gear):
            widget.bind("<Button-1>", lambda _e, iid=item_id: self._select_list_item(iid))

    def _select_list_item(self, item_id: str) -> None:
        self._selected_item_id = item_id
        for iid, frame in self._list_row_frames.items():
            bg = BG_ITEM_SEL if iid == item_id else BG_CARD
            frame.configure(bg=bg)
            for child in frame.winfo_children():
                try:
                    child.configure(bg=bg)
                except Exception:
                    pass
        self._render_middle_panels(item_id)

    def _render_middle_panels(self, item_id: str) -> None:
        for w in self.settings_body.winfo_children():
            w.destroy()
        self._detail_score_lbl = None
        self._detail_count_lbl = None
        self._detail_bar = None

        if item_id == "__GLOBAL__":
            self._render_global_settings()
            p = self.scanner.profile
            ocr_st = "就绪 (RapidOCR 离线)" if get_ocr_engine().is_ready else "按需懒加载中"
            desc = (
                "【本机 PC 自动校准状态】\n"
                f"• {p.summary_text()}\n"
                f"• 离线 OCR 引擎：{ocr_st} | 自学习图标锚点：{len(p.learned_rois)} 个\n\n"
                "【快捷键（全屏游戏内均 100% 生效）】\n"
                "• F8 启停 | F9 停止 | Alt+Q 退出 | 鼠标甩最左上角急停\n\n"
                "【零代码扩展】\n"
                "将新的 xxx.json 放入 pipeline/ 目录，点顶部【↻ 重载配置】即可一键切换。"
            )
            self._set_desc_text(desc)
            return

        node = next((n for n in self.engine.nodes if n["id"] == item_id), None)
        if node is None:
            return

        # 节点设置详情
        head = tk.Frame(self.settings_body, bg=BG_CARD)
        head.pack(fill="x", pady=(0, 8))
        tk.Label(
            head,
            text=node["name"],
            font=("Microsoft YaHei UI", 11, "bold"),
            fg=node.get("color", ACCENT_CYAN),
            bg=BG_CARD,
        ).pack(side="left")

        if item_id in self._node_vars:
            tk.Checkbutton(
                head,
                text="启用该节点",
                variable=self._node_vars[item_id],
                command=self._save_config,
                bg=BG_CARD,
                fg=TEXT_MAIN,
                selectcolor=ACCENT_BLUE,
                activebackground=BG_CARD,
                activeforeground=TEXT_MAIN,
                font=("Microsoft YaHei UI", 9),
            ).pack(side="right")

        # 实时匹配度条
        stat = tk.Frame(self.settings_body, bg=BG_ITEM, padx=10, pady=8)
        stat.pack(fill="x", pady=(0, 10))
        s_top = tk.Frame(stat, bg=BG_ITEM)
        s_top.pack(fill="x")
        tk.Label(s_top, text="实时匹配度", font=("Microsoft YaHei UI", 8), fg=TEXT_SUB, bg=BG_ITEM).pack(side="left")
        self._detail_count_lbl = tk.Label(
            s_top,
            text=f"累计触发：{self._action_counts.get(item_id, 0)} 次",
            font=("Microsoft YaHei UI", 8),
            fg=TEXT_SUB,
            bg=BG_ITEM,
        )
        self._detail_count_lbl.pack(side="right")
        self._detail_score_lbl = tk.Label(
            s_top, text="0%", font=("Consolas", 10, "bold"), fg=ACCENT_CYAN, bg=BG_ITEM
        )
        self._detail_score_lbl.pack(side="right", padx=(0, 12))

        self._detail_bar = ttk.Progressbar(
            stat, orient="horizontal", mode="determinate", maximum=100, style="MFA.Horizontal.TProgressbar"
        )
        self._detail_bar.pack(fill="x", pady=(6, 0))

        # 节点只读技术参数摘要
        rec = node["recognition"]
        act = node["action"]
        info_rows = [
            ("节点 ID", node["id"]),
            ("执行优先级", str(node.get("priority", 0))),
            ("识别方式", f"{rec['type']} ({rec.get('mode', 'mixed')})"),
            ("执行动作", f"{act['type']} {act.get('key') or act.get('point') or ''}".strip()),
            ("动作后冷却", f"{node.get('post_delay', 600)} ms"),
        ]
        for k, v in info_rows:
            r = tk.Frame(self.settings_body, bg=BG_CARD)
            r.pack(fill="x", pady=3)
            tk.Label(r, text=k, font=("Microsoft YaHei UI", 8), fg=TEXT_SUB, bg=BG_CARD, width=12, anchor="w").pack(
                side="left"
            )
            tk.Label(r, text=v, font=("Consolas", 9), fg=TEXT_MAIN, bg=BG_INPUT, padx=8, pady=3, anchor="w").pack(
                side="right", fill="x", expand=True
            )

        self._set_desc_text(
            f"【{node['name']}】\n{node.get('desc', '暂无说明')}\n\n"
            f"如需微调该节点的 ROI 或阈值，点击右上角【打开配置目录】编辑 {self._active_pipeline_file}，"
            f"保存后点顶部【↻ 重载配置】即可热更新。"
        )

    def _render_global_settings(self) -> None:
        # 输入模式下拉（参考 MFABD2：解耦后台截屏与点击方式）
        in_row = tk.Frame(self.settings_body, bg=BG_CARD)
        in_row.pack(fill="x", pady=(0, 6))
        tk.Label(in_row, text="鼠标点击方式", font=("Microsoft YaHei UI", 8, "bold"), fg=ACCENT_CYAN, bg=BG_CARD).pack(
            side="left"
        )
        cb_in = ttk.Combobox(
            in_row,
            textvariable=self.var_input_mode,
            values=[label for _, label in INPUT_MODE_CHOICES],
            state="readonly",
            width=24,
            style="MFA.TCombobox",
        )
        cb_in.pack(side="right")
        cb_in.bind("<<ComboboxSelected>>", lambda _e: self._save_config())

        # 空格 / 冲刺独立配置（彻底不干扰用户打字办公）
        sp_row = tk.Frame(self.settings_body, bg=BG_CARD)
        sp_row.pack(fill="x", pady=(0, 6))
        tk.Label(sp_row, text="空格/冲刺方式", font=("Microsoft YaHei UI", 8, "bold"), fg="#4ade80", bg=BG_CARD).pack(
            side="left"
        )
        cb_key = ttk.Combobox(
            sp_row,
            textvariable=self.var_sprint_key,
            values=SPRINT_KEY_OPTIONS,
            state="readonly",
            width=7,
            style="MFA.TCombobox",
        )
        cb_key.pack(side="right", padx=(4, 0))
        cb_key.bind("<<ComboboxSelected>>", lambda _e: self._save_config())

        cb_sp = ttk.Combobox(
            sp_row,
            textvariable=self.var_sprint_mode,
            values=[label for _, label in SPRINT_MODE_CHOICES],
            state="readonly",
            width=24,
            style="MFA.TCombobox",
        )
        cb_sp.pack(side="right")
        cb_sp.bind("<<ComboboxSelected>>", lambda _e: self._save_config())

        # 策略与保险开关
        checks = [
            ("后台截屏（PrintWindow，被遮挡仍可识别，勿最小化）", self.var_bg_mode, "#38bdf8"),
            ("离线 OCR 自动找字兜底（跨分辨率/比例自适应点击）", self.var_enable_ocr, "#4ade80"),
            ("跑图时自动按空格（Space）加速冲刺", self.var_enable_sprint, "#86efac"),
            ("前台点击模式下仅游戏在前台时操作（防抢鼠标）", self.var_only_fg, "#fde047"),
            ("启用死循环 / 3连败 / 90秒无推进熔断保险", self.var_safety_guards, "#fb7185"),
            ("非战斗静止 6 秒轻点继续（过未知弹窗）", self.var_static_tap, "#2dd4bf"),
            ("实战诊断模式（卡住 4 秒自动抓拍 + 写日志）", self.var_diag_mode, "#c084fc"),
            ("启动后自动最小化本面板（单屏全屏推荐）", self.var_min_on_start, ACCENT_CYAN),
            ("仅视觉识别预览（不执行实际点击/按键）", self.var_preview_only, TEXT_MAIN),
        ]
        for text, var, fg in checks:
            tk.Checkbutton(
                self.settings_body,
                text=text,
                variable=var,
                command=self._save_config,
                bg=BG_CARD,
                fg=fg,
                selectcolor=ACCENT_BLUE,
                activebackground=BG_CARD,
                activeforeground=fg,
                font=("Microsoft YaHei UI", 8),
            ).pack(anchor="w", pady=2)

        tk.Frame(self.settings_body, bg=BORDER_CARD, height=1).pack(fill="x", pady=8)

        for label_text, var, vmin, vmax, inc in [
            ("全局阈值微调 (-0.15~+0.15)", self.var_th_offset, -0.15, 0.15, 0.02),
            ("画面检测间隔 (秒)", self.var_poll, 0.08, 1.50, 0.04),
        ]:
            r = tk.Frame(self.settings_body, bg=BG_CARD)
            r.pack(fill="x", pady=3)
            tk.Label(r, text=label_text, font=("Microsoft YaHei UI", 8), fg=TEXT_SUB, bg=BG_CARD).pack(side="left")
            tk.Spinbox(
                r,
                textvariable=var,
                from_=vmin,
                to=vmax,
                increment=inc,
                width=7,
                bg=BG_INPUT,
                fg=TEXT_MAIN,
                buttonbackground=BG_ITEM,
                relief="flat",
                command=self._save_config,
            ).pack(side="right")

    def _set_desc_text(self, text: str) -> None:
        self.txt_desc.configure(state="normal")
        self.txt_desc.delete("1.0", "end")
        self.txt_desc.insert("1.0", text)
        self.txt_desc.configure(state="disabled")

    def _set_all_nodes(self, enabled: bool) -> None:
        for var in self._node_vars.values():
            var.set(enabled)
        self._save_config()

    def _get_disabled_nodes(self) -> Set[str]:
        return {nid for nid, var in self._node_vars.items() if not var.get()}

    def _get_input_mode_key(self) -> str:
        return _INPUT_LABEL_TO_KEY.get(self.var_input_mode.get(), "sendmessage_cursor")

    def _get_sprint_mode_key(self) -> str:
        return _SPRINT_LABEL_TO_KEY.get(self.var_sprint_mode.get(), "click_btn")

    def _save_config(self) -> None:
        self.config.set("active_pipeline", self._active_pipeline_file)
        self.config.set("bg_mode", bool(self.var_bg_mode.get()))
        self.config.set("input_mode", self._get_input_mode_key())
        self.config.set("sprint_mode", self._get_sprint_mode_key())
        self.config.set("sprint_key", str(self.var_sprint_key.get()).upper())
        self.config.set("enable_ocr", bool(self.var_enable_ocr.get()))
        self.config.set("enable_sprint", bool(self.var_enable_sprint.get()))
        self.config.set("only_foreground", bool(self.var_only_fg.get()))
        self.config.set("safety_guards", bool(self.var_safety_guards.get()))
        self.config.set("static_tap", bool(self.var_static_tap.get()))
        self.config.set("diag_mode", bool(self.var_diag_mode.get()))
        self.config.set("min_on_start", bool(self.var_min_on_start.get()))
        self.config.set("preview_only", bool(self.var_preview_only.get()))
        self.config.set("topmost", bool(self.var_topmost.get()))
        try:
            self.config.set("threshold_offset", float(self.var_th_offset.get()))
            self.config.set("poll_interval", float(self.var_poll.get()))
        except Exception:
            pass
        disabled_map: Dict[str, List[str]] = dict(self.config.get("disabled_nodes", {}) or {})
        disabled_map[self._active_pipeline_file] = sorted(self._get_disabled_nodes())
        self.config.set("disabled_nodes", disabled_map)
        self.config.save()

    def _open_folder(self, path: str) -> None:
        try:
            os.startfile(path)
        except Exception as exc:
            self._log(f"无法打开目录: {exc}")

    def _clear_logs(self) -> None:
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def _startup_auto_scan(self) -> None:
        """启动后后台预热离线 OCR，并自动扫描当前 PC 显示器/DPI/黑边/权限状态。"""
        if self.var_enable_ocr.get():
            ok = get_ocr_engine().warmup()
            if ok:
                self._log("[OCR] 本地离线 RapidOCR 引擎预热完成，已启用跨分辨率自动找字。")
            else:
                self._log(f"[OCR] 离线引擎加载失败（将仅用模板匹配）: {get_ocr_engine().init_error}")
        self._run_env_scan(silent_if_no_win=True)

    def _manual_env_scan(self) -> None:
        """用户点击顶部【🔍 扫描校准】按钮时触发。"""
        self._refresh_windows(auto_select=False)
        threading.Thread(target=lambda: self._run_env_scan(silent_if_no_win=False), daemon=True).start()

    def _run_env_scan(self, silent_if_no_win: bool = False) -> None:
        win: Optional[WindowInfo] = None
        if self._selected_hwnd is not None:
            win = next((w for w in self._windows if w.hwnd == self._selected_hwnd), None)
        if win is None:
            win = find_game_window(list_visible_windows())
        if win is None:
            if not silent_if_no_win:
                self._log("[扫描校准] 未检测到《棕色尘埃2》游戏窗口，请先启动游戏后再点击扫描校准。")
            return

        with self._lock:
            sample = self._latest_raw_bgr.copy() if self._latest_raw_bgr is not None else None
        prof = self.scanner.scan_environment(win, sample_frame=sample)
        self._log(f"[PC 自动校准完成] {prof.summary_text()}")
        for w_msg in prof.warnings:
            self._log(f"[校准提示] {w_msg}")

        # 刷新中下栏校准摘要显示
        if self._selected_item_id == "__GLOBAL__":
            try:
                self.root.after(0, lambda: self._render_middle_panels("__GLOBAL__"))
            except Exception:
                pass

    def _on_learn_roi(self, node_id: str, box_720: Tuple[int, int, int, int]) -> None:
        self.scanner.record_learned_roi(node_id, box_720)
        self._log(f"[自学习锚点] 已为当前显示器记住 [{node_id}] 新位置 {box_720}，后续直接极速命中。")

    def _toggle_trade_auto(self) -> None:
        """一键启动/停止全自动跑商执行器（支持 F9 与左上角急停联动）。"""
        if self._trade_running:
            self._trade_stop_flag = True
            self._log("[自动跑商] 正在请求安全停止...")
            return

        if self._running:
            self.stop_running()
        self._trade_stop_flag = False
        self._trade_running = True
        try:
            self.btn_trade_auto.configure(text="■ 停止跑商", bg="#991b1b", fg="#ffffff")
        except Exception:
            pass
        threading.Thread(target=self._run_trade_auto_worker, daemon=True).start()

    def _run_trade_auto_worker(self) -> None:
        def _grab_720() -> Optional[np.ndarray]:
            with self._lock:
                raw = self._latest_raw_bgr.copy() if self._latest_raw_bgr is not None else None
            if raw is None:
                return None
            prof = self.scanner.profile
            fh, fw = raw.shape[:2]
            c_rect = prof.content_rect if (prof.has_letterbox and prof.client_size == (fw, fh)) else None
            return self.engine.recognizer.normalize_frame(raw, content_rect=c_rect)

        def _map_720(x720: int, y720: int) -> Optional[Tuple[int, int, Tuple[int, int, int, int]]]:
            rect = self._get_capture_rect()
            if rect is None:
                return None
            left, top, right, bottom = rect
            w, h = right - left, bottom - top
            prof = self.scanner.profile
            if prof.has_letterbox and prof.client_size == (w, h):
                cx, cy = prof.map_720_to_client(x720, y720, self.engine.ref_w, self.engine.ref_h)
            else:
                cx = int(round(x720 * w / float(self.engine.ref_w)))
                cy = int(round(y720 * h / float(self.engine.ref_h)))
            return cx, cy, rect

        def _click_720(x720: int, y720: int) -> None:
            mapped = _map_720(x720, y720)
            if mapped is None:
                return
            cx, cy, rect = mapped
            input_mode = self._get_input_mode_key()
            if input_mode != "sendinput" and self._selected_hwnd is not None:
                click_window_background(self._selected_hwnd, cx, cy, method=input_mode)
            else:
                click_screen(rect[0] + cx, rect[1] + cy)

        def _scroll_720(x720: int, y720: int, notches: int) -> None:
            mapped = _map_720(x720, y720)
            if mapped is None:
                return
            cx, cy, rect = mapped
            use_bg = self._get_input_mode_key() != "sendinput"
            scroll_window(self._selected_hwnd, cx, cy, notches=notches, use_background=use_bg, win_rect=rect)

        def _is_stopped() -> bool:
            if self._stop_app or self._trade_stop_flag:
                return True
            mx, my = get_cursor_pos()
            if mx <= 4 and my <= 4:
                self._trade_stop_flag = True
                self._log("[自动跑商] 检测到鼠标甩至最左上角，触发紧急急停！")
                return True
            return False

        try:
            runner = TradeAutoRunner(
                engine=self.trade_engine,
                grab_frame_720=_grab_720,
                click_720=_click_720,
                scroll_720=_scroll_720,
                is_stopped=_is_stopped,
                log=self._log,
            )
            runner.run_auto_detect()
        except Exception as exc:
            self._log(f"[自动跑商] 执行异常：{exc}")
        finally:
            self._trade_running = False
            self._trade_stop_flag = False
            try:
                self.root.after(0, lambda: self.btn_trade_auto.configure(text="▶ 自动跑商", bg=BG_ITEM, fg="#facc15"))
            except Exception:
                pass

    def _open_trade_report(self) -> None:
        """导出并直接在默认浏览器中打开可视化 HTML 跑商收益汇总报表。"""
        try:
            rpt = self.trade_engine.export_html_report()
            self._log(f"[跑商报表] 已生成汇总报表：{rpt}")
            os.startfile(rpt)
        except Exception as exc:
            self._log(f"[跑商报表] 打开失败：{exc}")

    def _toggle_collection_test(self) -> None:
        """一键启动/停止独立的【珍藏集卡带顺序扫描测试】（不影响现有困难主线管线）。"""
        if self._col_test_running:
            self._col_test_stop_flag = True
            self._log("[卡带顺序测试] 正在请求安全停止...")
            return

        if self._running:
            self.stop_running()
        if self._trade_running:
            self._trade_stop_flag = True

        self._col_test_stop_flag = False
        self._col_test_running = True
        try:
            self.btn_col_test.configure(text="■ 停止测试", bg="#991b1b", fg="#ffffff")
        except Exception:
            pass
        threading.Thread(target=self._run_collection_test_worker, daemon=True).start()

    def _run_collection_test_worker(self) -> None:
        def _grab_720() -> Optional[np.ndarray]:
            with self._lock:
                raw = self._latest_raw_bgr.copy() if self._latest_raw_bgr is not None else None
            if raw is None:
                return None
            prof = self.scanner.profile
            fh, fw = raw.shape[:2]
            c_rect = prof.content_rect if (prof.has_letterbox and prof.client_size == (fw, fh)) else None
            return self.engine.recognizer.normalize_frame(raw, content_rect=c_rect)

        def _map_720(x720: int, y720: int) -> Optional[Tuple[int, int, Tuple[int, int, int, int]]]:
            rect = self._get_capture_rect()
            if rect is None:
                return None
            left, top, right, bottom = rect
            w, h = right - left, bottom - top
            prof = self.scanner.profile
            if prof.has_letterbox and prof.client_size == (w, h):
                cx, cy = prof.map_720_to_client(x720, y720, self.engine.ref_w, self.engine.ref_h)
            else:
                cx = int(round(x720 * w / float(self.engine.ref_w)))
                cy = int(round(y720 * h / float(self.engine.ref_h)))
            return cx, cy, rect

        def _click_720(x720: int, y720: int) -> None:
            mapped = _map_720(x720, y720)
            if mapped is None:
                return
            cx, cy, rect = mapped
            input_mode = self._get_input_mode_key()
            if input_mode != "sendinput" and self._selected_hwnd is not None:
                click_window_background(self._selected_hwnd, cx, cy, method=input_mode)
            else:
                click_screen(rect[0] + cx, rect[1] + cy)

        def _drag_720(x1_720: int, y1_720: int, x2_720: int, y2_720: int, dur_sec: float) -> None:
            m1 = _map_720(x1_720, y1_720)
            m2 = _map_720(x2_720, y2_720)
            if m1 is None or m2 is None:
                return
            x1, y1, rect = m1
            x2, y2, _ = m2
            input_mode = self._get_input_mode_key()
            use_bg = input_mode != "sendinput" and self._selected_hwnd is not None
            drag_window(
                self._selected_hwnd,
                x1,
                y1,
                x2,
                y2,
                duration_sec=dur_sec,
                use_background=use_bg,
                win_rect=rect,
                method=input_mode,
            )

        def _scroll_720(x720: int, y720: int, notches: int) -> None:
            mapped = _map_720(x720, y720)
            if mapped is None:
                return
            cx, cy, rect = mapped
            use_bg = self._get_input_mode_key() != "sendinput"
            scroll_window(self._selected_hwnd, cx, cy, notches=notches, use_background=use_bg, win_rect=rect)

        def _is_stopped() -> bool:
            if self._stop_app or self._col_test_stop_flag:
                return True
            mx, my = get_cursor_pos()
            if mx <= 4 and my <= 4:
                self._col_test_stop_flag = True
                self._log("[卡带顺序测试] 检测到鼠标甩至最左上角，触发紧急急停！")
                return True
            return False

        try:
            tester = CollectionOrderTester(
                project_root=self.project_root,
                grab_frame_720=_grab_720,
                click_720=_click_720,
                drag_720=_drag_720,
                scroll_720=_scroll_720,
                is_stopped=_is_stopped,
                log=self._log,
            )
            tester.run()
        except Exception as exc:
            self._log(f"[卡带顺序测试] 执行异常：{exc}")
        finally:
            self._col_test_running = False
            self._col_test_stop_flag = False
            try:
                self.root.after(0, lambda: self.btn_col_test.configure(text="🧪 卡带顺序测试", bg="#7c2d12", fg="#fed7aa"))
            except Exception:
                pass

    def _toggle_topmost_btn(self) -> None:
        self.var_topmost.set(not self.var_topmost.get())
        self._apply_topmost()
        self._save_config()

    def _apply_topmost(self) -> None:
        on = bool(self.var_topmost.get())
        self.root.attributes("-topmost", on)
        self.btn_pin.configure(
            text="📌 置顶: 开" if on else "📌 置顶: 关",
            fg=ACCENT_CYAN if on else TEXT_SUB,
        )

    def _switch_pipeline(self, fname: str, display: str, fpath: str) -> None:
        self._active_pipeline_file = fname
        self.pipeline_path = fpath
        self.var_pipeline.set(display)
        self._reload_pipeline(announce_name=display)

    def _on_pipeline_selected(self, _evt: object = None) -> None:
        idx = self.combo_pipeline.current()
        if idx < 0 or idx >= len(self._pipelines):
            return
        fname, display, fpath = self._pipelines[idx]
        self._switch_pipeline(fname, display, fpath)

    def _reload_pipeline(self, announce_name: Optional[str] = None) -> None:
        try:
            self._pipelines = discover_pipelines(self.pipeline_dir)
            self.combo_pipeline["values"] = [p[1] for p in self._pipelines]
            self.engine = PipelineEngine(self.pipeline_path, self.template_dir)
            self._rebuild_pipeline_tabs()
            self._rebuild_task_list()
            self._select_list_item("__GLOBAL__")
            self._save_config()
            label = announce_name or self._active_pipeline_file
            self._log(f"已热重载方案：{label}（{len(self.engine.nodes)} 个节点）。")
        except Exception as exc:
            self._log(f"重载 Pipeline 失败: {exc}")

    def _refresh_windows(self, auto_select: bool = False) -> None:
        self._windows = list_visible_windows()
        items = [
            "[智能识别] 自动锁定 BrownDust II / 全屏画面",
            "[全屏] 主显示器",
        ] + [
            f"{w.title} [{w.process_name or w.class_name}] ({w.width}x{w.height})"
            for w in self._windows
        ]
        self.combo_win["values"] = items
        self.combo_win.current(0)
        self._smart_mode = True

        if auto_select:
            gw = find_game_window(self._windows)
            if gw is not None:
                self._selected_hwnd = gw.hwnd
                self._smart_locked_title = gw.title
                self._log(f"[智能识别] 已锁定游戏窗口：{gw.title} ({gw.process_name})")
            else:
                self._selected_hwnd = None
                self._log("[智能识别] 暂未发现独立游戏窗口，已无缝使用全屏实时识别。")

    def _on_win_selected(self, _evt: object = None) -> None:
        idx = self.combo_win.current()
        if idx <= 0:
            self._smart_mode = True
            self._last_smart_scan = 0.0
            self._log("已切换：【智能识别】自动锁定游戏 / 全屏画面")
        elif idx == 1:
            self._smart_mode = False
            self._selected_hwnd = None
            self._log("已切换：全屏主显示器")
        else:
            self._smart_mode = False
            w = self._windows[idx - 2]
            self._selected_hwnd = w.hwnd
            self._log(f"已手动锁定窗口：{w.title} ({w.process_name})")

    def _get_capture_rect(self) -> Optional[Tuple[int, int, int, int]]:
        if self._smart_mode:
            now = time.perf_counter()
            if self._selected_hwnd is not None:
                if is_window_minimized(self._selected_hwnd):
                    return None
                rect = get_window_client_rect(self._selected_hwnd)
                if rect is not None:
                    return rect
                self._selected_hwnd = None

            if now - self._last_smart_scan >= 1.5:
                self._last_smart_scan = now
                gw = find_game_window(list_visible_windows())
                if gw is not None:
                    self._selected_hwnd = gw.hwnd
                    if gw.title != self._smart_locked_title:
                        self._smart_locked_title = gw.title
                        self._log(f"[智能识别] 自动锁定：{gw.title} ({gw.process_name})")
                    return gw.rect
            return get_primary_screen_rect()

        if self._selected_hwnd is not None:
            if is_window_minimized(self._selected_hwnd):
                return None
            return get_window_client_rect(self._selected_hwnd)
        return get_primary_screen_rect()

    def _hotkey_loop(self) -> None:
        reg_f8 = bool(user32.RegisterHotKey(None, HK_TOGGLE, MOD_NOREPEAT, VK_F8))
        reg_f9 = bool(user32.RegisterHotKey(None, HK_STOP, MOD_NOREPEAT, VK_F9))
        reg_q = bool(user32.RegisterHotKey(None, HK_QUIT, MOD_ALT | MOD_NOREPEAT, VK_Q))

        msg = wintypes.MSG()
        prev_f8 = prev_f9 = False
        try:
            while not self._stop_app:
                while user32.PeekMessageW(ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, 0x0001):
                    if msg.wParam == HK_TOGGLE:
                        self.root.after(0, self.toggle_running)
                    elif msg.wParam == HK_STOP:
                        self.root.after(0, self.stop_running)
                    elif msg.wParam == HK_QUIT:
                        self.root.after(0, self._on_close)

                if not reg_f8:
                    cur = is_key_pressed(VK_F8)
                    if cur and not prev_f8:
                        self.root.after(0, self.toggle_running)
                    prev_f8 = cur
                if not reg_f9:
                    cur = is_key_pressed(VK_F9)
                    if cur and not prev_f9:
                        self.root.after(0, self.stop_running)
                    prev_f9 = cur

                if self._running:
                    mx, my = get_cursor_pos()
                    if mx <= 8 and my <= 8:
                        self._log("检测到鼠标移至屏幕最左上角，触发紧急急停！")
                        self.root.after(0, self.stop_running)

                time.sleep(0.025)
        finally:
            if reg_f8:
                user32.UnregisterHotKey(None, HK_TOGGLE)
            if reg_f9:
                user32.UnregisterHotKey(None, HK_STOP)
            if reg_q:
                user32.UnregisterHotKey(None, HK_QUIT)

    def toggle_running(self) -> None:
        if self._running:
            self.stop_running()
        else:
            self._running = True
            self._next_action_allowed = 0.0
            self._same_action_node = None
            self._same_action_streak = 0
            self._defeat_streak = 0
            self._last_progress_time = time.perf_counter()
            self._static_ref_gray = None
            self._static_since = None
            self.btn_start.configure(text="⏸ 暂停任务 (F8)", bg="#d97706")
            self.btn_stop.configure(bg="#dc2626", fg="#ffffff")
            self.lbl_status_pill.configure(text="● 任务运行中", fg="#4ade80", bg="#052e16")
            self._log("▶ 已开始任务（F8 暂停 / F9 停止 / 鼠标甩最左上角急停）。")
            _beep(1150, 90)
            if self.var_min_on_start.get():
                self.root.iconify()

    def _alarm_stop(self, reason: str) -> None:
        self._log(f"[保险熔断] {reason}")
        _beep(880, 120)
        time.sleep(0.15)
        _beep(520, 180)
        self.root.after(0, self.stop_running)

    def stop_running(self) -> None:
        if self._col_test_running:
            self._col_test_stop_flag = True
            self._log("■ 已触发卡带顺序测试停止。")
        if self._trade_running:
            self._trade_stop_flag = True
            self._log("■ 已触发自动跑商停止。")
        if self._running:
            self._running = False
            self.btn_start.configure(text="▶ 开始任务 (F8)", bg=ACCENT_BLUE)
            self.btn_stop.configure(bg="#334155", fg="#cbd5e1")
            self.lbl_status_pill.configure(text="● 已停止 / 待机", fg=TEXT_SUB, bg=BG_INPUT)
            self._log("■ 已停止任务，键鼠控制权已释放。")
            _beep(580, 110)

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"{ts}  {msg}"
        with self._lock:
            self._logs.append(line)
        if self.var_diag_mode.get():
            try:
                with open(self.log_file_path, "a", encoding="utf-8") as f:
                    f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
            except Exception:
                pass

    def _save_diag_snapshot(self, prefix: str, raw_bgr, eval_res: PipelineEvalResult) -> Optional[str]:
        try:
            tag = time.strftime("%Y%m%d_%H%M%S")
            raw_path = os.path.join(self.debug_dir, f"{prefix}_{tag}_raw.jpg")
            ov_path = os.path.join(self.debug_dir, f"{prefix}_{tag}_overlay.jpg")
            cv2.imwrite(raw_path, raw_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            ov_rgb = self.engine.render_overlay(raw_bgr, eval_res, preview_width=960)
            cv2.imwrite(ov_path, cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

            scores_str = " | ".join(f"{n.node_id}={n.score*100:.0f}%" for n in eval_res.all_nodes)
            self._log(f"[诊断抓拍] {os.path.basename(ov_path)} :: {scores_str}")

            jpgs = sorted(glob.glob(os.path.join(self.debug_dir, "*.jpg")), key=os.path.getmtime)
            if len(jpgs) > 60:
                for old in jpgs[:-60]:
                    try:
                        os.remove(old)
                    except Exception:
                        pass
            return ov_path
        except Exception as exc:
            self._log(f"诊断抓拍失败: {exc}")
            return None

    def _manual_snapshot(self) -> None:
        with self._lock:
            raw = None if self._latest_raw_bgr is None else self._latest_raw_bgr.copy()
            ev = self._latest_eval
        if raw is None or ev is None:
            self._log("暂无可抓拍画面，请稍候。")
            return
        self._save_diag_snapshot("manual", raw, ev)

    def _worker_loop(self) -> None:
        capturer = ScreenCapturer()
        while not self._stop_app:
            t0 = time.perf_counter()
            try:
                rect = self._get_capture_rect()
                if rect is None:
                    if self._running and (t0 - self._last_bg_warn > 4.0):
                        self._last_bg_warn = t0
                        self._log("游戏窗口已最小化，暂停操作（恢复窗口后自动继续）。")
                    time.sleep(0.25)
                    continue

                use_bg_cap = bool(self.var_bg_mode.get()) and (self._selected_hwnd is not None)
                input_mode = self._get_input_mode_key()
                use_bg_input = (input_mode != "sendinput") and (self._selected_hwnd is not None)

                frame_bgr = capture_window_background(self._selected_hwnd) if use_bg_cap else None
                if frame_bgr is None:
                    frame_bgr = capturer.grab_bgr(rect)

                # 若当前帧尺寸与校准档案一致，自动启用黑边有效区裁切
                fh, fw = frame_bgr.shape[:2]
                prof = self.scanner.profile
                active_content_rect = prof.content_rect if (prof.has_letterbox and prof.client_size == (fw, fh)) else None

                th_off = float(self.var_th_offset.get())
                disabled = self._get_disabled_nodes()
                eval_res = self.engine.evaluate(
                    frame_bgr,
                    threshold_offset=th_off,
                    disabled_nodes=disabled,
                    content_rect=active_content_rect,
                    enable_ocr=bool(self.var_enable_ocr.get()),
                    learned_rois=prof.learned_rois,
                    on_learn_roi=self._on_learn_roi,
                )
                eval_ms = (time.perf_counter() - t0) * 1000.0
                preview_rgb = self.engine.render_overlay(
                    frame_bgr,
                    eval_res,
                    preview_width=PREVIEW_W,
                    content_rect=active_content_rect,
                )

                with self._lock:
                    self._latest_eval = eval_res
                    self._latest_preview_rgb = preview_rgb
                    self._latest_raw_bgr = frame_bgr
                    self._latest_fps_ms = eval_ms

                if self._running and not self.var_preview_only.get():
                    # 后台点击模式下无需切前台；仅前台点击模式才检查是否在前台
                    if (not use_bg_input) and self.var_only_fg.get() and self._selected_hwnd is not None:
                        if not is_window_foreground(self._selected_hwnd):
                            if t0 - self._last_bg_warn > 4.0:
                                self._last_bg_warn = t0
                                self._log("游戏不在前台，暂缓操作（切回游戏自动继续）。")
                            time.sleep(0.2)
                            continue

                    if (
                        self.var_safety_guards.get()
                        and (t0 - self._last_combat_time > 8.0)
                        and (t0 - self._last_progress_time >= 90.0)
                    ):
                        self._save_diag_snapshot("timeout", frame_bgr, eval_res)
                        self._alarm_stop("连续 90 秒无主线推进，已自动暂停，请检查游戏画面！")
                        continue

                    if eval_res.matched_node is None:
                        if self._idle_since is None:
                            self._idle_since = t0
                        elif (
                            self.var_diag_mode.get()
                            and (t0 - self._idle_since >= 4.0)
                            and (t0 - self._last_stuck_snap >= 8.0)
                        ):
                            self._last_stuck_snap = t0
                            self._save_diag_snapshot("stuck", frame_bgr, eval_res)

                        if self.var_static_tap.get() and (t0 - self._last_combat_time > 5.0):
                            small_g = cv2.resize(
                                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA
                            )
                            if self._static_ref_gray is None:
                                self._static_ref_gray = small_g
                                self._static_since = t0
                            else:
                                diff = float(
                                    np.mean(np.abs(small_g.astype(np.int16) - self._static_ref_gray.astype(np.int16)))
                                )
                                if diff > 2.5:
                                    self._static_ref_gray = small_g
                                    self._static_since = t0
                                elif (
                                    self._static_since is not None
                                    and (t0 - self._static_since >= 6.0)
                                    and (t0 - self._last_static_tap >= 6.0)
                                ):
                                    self._last_static_tap = t0
                                    self._static_since = t0
                                    if self.var_diag_mode.get():
                                        self._save_diag_snapshot("static", frame_bgr, eval_res)
                                    cx_rel = int(0.50 * (rect[2] - rect[0]))
                                    cy_rel = int(0.18 * (rect[3] - rect[1]))
                                    if use_bg_input and self._selected_hwnd is not None:
                                        tx, ty = click_window_background(
                                            self._selected_hwnd, cx_rel, cy_rel, jitter=6, method=input_mode
                                        )
                                    else:
                                        tx, ty = click_screen(rect[0] + cx_rel, rect[1] + cy_rel, jitter=6)
                                    self._log(f"[静止兜底] 非战斗静止 6 秒，轻点安全空白区 ({tx}, {ty})。")
                    else:
                        self._idle_since = None
                        self._static_ref_gray = None
                        self._static_since = None

                    self._execute_node(eval_res, rect)

            except Exception as exc:
                self._log(f"运行异常: {exc}")

            poll = max(0.06, float(self.var_poll.get()))
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.015, poll - elapsed))

    def _execute_node(self, eval_res: PipelineEvalResult, rect: Tuple[int, int, int, int]) -> None:
        node = eval_res.matched_node
        if node is None:
            self._consec_node_id = None
            self._consec_count = 0
            return

        now = time.perf_counter()

        # 协同策略：主线与 F 同时命中时先触发主线，1 秒后若仍在原地再补点 F
        if node.node_id == "FieldInteractF":
            fq_node = next(
                (n for n in eval_res.all_nodes if n.node_id == "FieldQuestTrack" and n.passed),
                None,
            )
            if fq_node is not None:
                if self._quest_before_f_time == 0.0 or (now - self._quest_before_f_time > 4.0):
                    node = fq_node
                    self._quest_before_f_time = now
                elif now - self._quest_before_f_time < 1.0:
                    return
                else:
                    self._quest_before_f_time = 0.0
        elif node.node_id in ("AutoMovingSprint", "DialogueSkip", "SkipDialogConfirm", "AutoCombatWait"):
            self._quest_before_f_time = 0.0

        if node.node_id == self._consec_node_id:
            self._consec_count += 1
        else:
            self._consec_node_id = node.node_id
            self._consec_count = 1

        in_combat_exit_guard = (now - self._last_combat_time) < 2.0
        if node.node_id == "FieldQuestTrack" and self._consec_count < 2 and self._quest_before_f_time == 0.0:
            return
        if in_combat_exit_guard and node.node_id in ("CombatVictory", "FieldQuestTrack") and self._consec_count < 2:
            return

        if now < self._next_action_allowed:
            return

        if node.action_type == "DoNothing":
            if node.node_id == "AutoCombatWait":
                self._last_combat_time = now
                self._last_progress_time = now
            self._next_action_allowed = now + node.post_delay_ms / 1000.0
            return

        if node.optional_flag == "enable_sprint" and not self.var_enable_sprint.get():
            return

        if node.node_id == "CombatDefeat":
            self._defeat_streak += 1
            if self.var_safety_guards.get() and self._defeat_streak >= 3:
                self._alarm_stop("连续战败 3 次，触发连败熔断保护，请调整阵容后再继续！")
                return
        elif node.node_id in (
            "CombatVictory",
            "AutoMovingSprint",
            "DialogueSkip",
            "CGDialogueNext",
            "QuestCompleteClear",
            "HardRewardDismiss",
            "HardAutoProceed",
            "HardStartBattle",
            "HardGuideContinue",
            "HardGuideGoCollection",
            "HardAcceptNextDiff",
            "HardQuickExploreGo",
            "HardCollectionSelectNext",
            "HardStartNextDiffQuest",
        ):
            self._defeat_streak = 0
            self._last_progress_time = now

        if node.node_id in ("FieldQuestTrack", "FieldInteractF"):
            if node.node_id == self._same_action_node:
                self._same_action_streak += 1
            else:
                self._same_action_node = node.node_id
                self._same_action_streak = 1

            if self.var_safety_guards.get():
                if self._same_action_streak == 6:
                    sx = rect[0] + int(0.50 * (rect[2] - rect[0]))
                    sy = rect[1] + int(0.18 * (rect[3] - rect[1]))
                    tx, ty = click_screen(sx, sy, jitter=6)
                    self._log(f"[防卡自愈] 连续 6 次 {node.name} 无进展，轻点空白 ({tx}, {ty})。")
                    self._next_action_allowed = now + 1.0
                    return
                if self._same_action_streak >= 10:
                    self._alarm_stop(f"连续 10 次触发 [{node.name}] 均无进展，已自动暂停！")
                    return
        else:
            self._same_action_node = None
            self._same_action_streak = 0

        left, top, right, bottom = rect
        w = right - left
        h = bottom - top

        effective_delay_ms = (
            1000
            if (node.node_id == "FieldQuestTrack" and self._quest_before_f_time == now)
            else node.post_delay_ms
        )

        if node.action_type in ("ClickMatch", "ClickPoint") and node.action_target_720 is not None:
            rx, ry = node.action_target_720
            prof = self.scanner.profile
            if prof.has_letterbox and prof.client_size == (w, h):
                cx_rel, cy_rel = prof.map_720_to_client(rx, ry, self.engine.ref_w, self.engine.ref_h)
            else:
                cx_rel = int(round(rx * w / float(self.engine.ref_w)))
                cy_rel = int(round(ry * h / float(self.engine.ref_h)))

            input_mode = self._get_input_mode_key()
            if input_mode != "sendinput" and self._selected_hwnd is not None:
                tx, ty = click_window_background(self._selected_hwnd, cx_rel, cy_rel, method=input_mode)
                mode_tag = "SendMessage后台" if input_mode == "sendmessage_cursor" else "PostMessage后台"
            else:
                tx, ty = click_screen(left + cx_rel, top + cy_rel)
                mode_tag = "SendInput前台"
            self._action_counts[node.node_id] = self._action_counts.get(node.node_id, 0) + 1
            src_tag = (
                f' [OCR:"{node.ocr_text}"]'
                if node.match_source == "ocr"
                else (" [多尺度自学习]" if node.match_source == "multiscale" else "")
            )
            extra = "（先主线，1秒后视情况补F）" if effective_delay_ms == 1000 else ""
            self._log(f"[{node.name}]{src_tag} {node.score*100:.0f}% -> {mode_tag} ({tx}, {ty}){extra}")
            self._next_action_allowed = now + effective_delay_ms / 1000.0
        elif node.action_type == "Drag" and node.action_target_720 is not None and node.drag_to_720 is not None:
            rx1, ry1 = node.action_target_720
            rx2, ry2 = node.drag_to_720
            prof = self.scanner.profile
            if prof.has_letterbox and prof.client_size == (w, h):
                x1, y1 = prof.map_720_to_client(rx1, ry1, self.engine.ref_w, self.engine.ref_h)
                x2, y2 = prof.map_720_to_client(rx2, ry2, self.engine.ref_w, self.engine.ref_h)
            else:
                x1 = int(round(rx1 * w / float(self.engine.ref_w)))
                y1 = int(round(ry1 * h / float(self.engine.ref_h)))
                x2 = int(round(rx2 * w / float(self.engine.ref_w)))
                y2 = int(round(ry2 * h / float(self.engine.ref_h)))
            input_mode = self._get_input_mode_key()
            use_bg = input_mode != "sendinput" and self._selected_hwnd is not None
            drag_window(
                self._selected_hwnd,
                x1,
                y1,
                x2,
                y2,
                duration_sec=max(0.25, node.drag_duration_ms / 1000.0),
                use_background=use_bg,
                win_rect=rect,
                method=input_mode,
            )
            self._action_counts[node.node_id] = self._action_counts.get(node.node_id, 0) + 1
            mode_tag = "后台平滑拖拽" if use_bg else "前台平滑拖拽"
            self._log(f"[{node.name}] {node.score*100:.0f}% -> {mode_tag} ({x1},{y1}) -> ({x2},{y2})")
            self._next_action_allowed = now + effective_delay_ms / 1000.0
        elif node.action_type == "KeyPress" and node.action_key:
            input_mode = self._get_input_mode_key()
            sprint_mode = self._get_sprint_mode_key()
            custom_key = (
                str(self.var_sprint_key.get()).upper()
                if node.node_id == "AutoMovingSprint"
                else node.action_key
            )

            # 跑图冲刺优先支持【后台点击右下角冲刺靴按钮】，全程零键盘事件，绝不影响用户打字工作！
            if node.node_id == "AutoMovingSprint" and sprint_mode == "click_btn":
                prof = self.scanner.profile
                # 右下角冲刺靴标准中心坐标 (1117, 607) in 1280x720
                if prof.has_letterbox and prof.client_size == (w, h):
                    cx_rel, cy_rel = prof.map_720_to_client(1117, 607, self.engine.ref_w, self.engine.ref_h)
                else:
                    cx_rel = int(round(1117 * w / float(self.engine.ref_w)))
                    cy_rel = int(round(607 * h / float(self.engine.ref_h)))
                if input_mode != "sendinput" and self._selected_hwnd is not None:
                    tx, ty = click_window_background(self._selected_hwnd, cx_rel, cy_rel, method=input_mode)
                    mode_tag = "后台点冲刺靴(零键盘干扰)"
                else:
                    tx, ty = click_screen(left + cx_rel, top + cy_rel)
                    mode_tag = "前台点冲刺靴"
                self._action_counts[node.node_id] = self._action_counts.get(node.node_id, 0) + 1
                self._log(f"[{node.name}] {node.score*100:.0f}% -> {mode_tag} ({tx}, {ty})")
                self._next_action_allowed = now + effective_delay_ms / 1000.0
            elif sprint_mode == "fg_key_only":
                # 严格防打扰：只有游戏窗口当前处于前台时才发送真实硬件空格，你在别的软件工作时绝不误触！
                if self._selected_hwnd is not None and not is_window_foreground(self._selected_hwnd):
                    self._next_action_allowed = now + 0.8
                    return
                press_key(custom_key)
                self._action_counts[node.node_id] = self._action_counts.get(node.node_id, 0) + 1
                self._log(f"[{node.name}] {node.score*100:.0f}% -> 前台硬件按键 {custom_key}")
                self._next_action_allowed = now + effective_delay_ms / 1000.0
            else:
                if self._selected_hwnd is not None:
                    press_key_background(self._selected_hwnd, custom_key)
                    mode_tag = "后台窗口按键(不抢焦点)"
                else:
                    press_key(custom_key)
                    mode_tag = "前台按键"
                self._action_counts[node.node_id] = self._action_counts.get(node.node_id, 0) + 1
                self._log(f"[{node.name}] {node.score*100:.0f}% -> {mode_tag} {custom_key}")
                self._next_action_allowed = now + effective_delay_ms / 1000.0

    def _ui_tick(self) -> None:
        if self._stop_app:
            return

        with self._lock:
            preview_rgb = self._latest_preview_rgb
            eval_res = self._latest_eval
            ms = self._latest_fps_ms
            logs = self._logs[:]
            self._logs.clear()

        if preview_rgb is not None:
            pil_img = Image.fromarray(preview_rgb)
            self._tk_img = ImageTk.PhotoImage(pil_img)
            self.preview_lbl.configure(image=self._tk_img, text="")

        if eval_res is not None:
            m = eval_res.matched_node
            idle_prog = int(max(0, time.perf_counter() - self._last_progress_time)) if self._running else 0
            state_txt = f"{m.name} ({m.score*100:.0f}%)" if m else "过场 / 等待稳定"
            self.lbl_view_meta.configure(text=f"命中: {state_txt} | {ms:.1f}ms | 心跳 {idle_prog}s")

            active_id = m.node_id if m else None
            for ev in eval_res.all_nodes:
                nid = ev.node_id
                pct = int(round(ev.score * 100))
                if nid in self._list_score_lbls:
                    self._list_score_lbls[nid].configure(
                        text=f"{pct}%",
                        fg=ev.color if nid == active_id else TEXT_DIM,
                    )
                if nid == self._selected_item_id and self._detail_score_lbl is not None:
                    self._detail_score_lbl.configure(text=f"{pct}%")
                    if self._detail_bar is not None:
                        self._detail_bar["value"] = pct
                    if self._detail_count_lbl is not None:
                        self._detail_count_lbl.configure(text=f"累计触发：{self._action_counts.get(nid, 0)} 次")

        if logs:
            self.txt_log.configure(state="normal")
            for line in logs:
                self.txt_log.insert("end", line + "\n")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")

        self.root.after(70, self._ui_tick)

    def _on_close(self) -> None:
        self._save_config()
        self._stop_app = True
        self._running = False
        try:
            self.root.destroy()
        except Exception:
            pass
