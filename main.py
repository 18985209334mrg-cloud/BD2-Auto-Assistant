"""《棕色尘埃2》主线全自动脚本入口。"""

from __future__ import annotations

import os
import sys
import tkinter as tk
import traceback
from tkinter import messagebox

from core.controller import enable_dpi_awareness
from gui.app import MainQuestBotApp


def _resolve_project_root() -> str:
    """兼容源码运行与 PyInstaller 打包后的 exe 运行，始终定位到程序根目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    try:
        enable_dpi_awareness()
        root = tk.Tk()
        project_root = _resolve_project_root()
        MainQuestBotApp(root, project_root)
        root.mainloop()
    except Exception:
        err = traceback.format_exc()
        print(err)
        try:
            r = tk.Tk()
            r.withdraw()
            messagebox.showerror("启动失败", err)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
