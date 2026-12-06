"""《棕色尘埃2》主线全自动脚本入口。"""

from __future__ import annotations

import os
import tkinter as tk
import traceback
from tkinter import messagebox

from core.controller import enable_dpi_awareness
from gui.app import MainQuestBotApp


def main() -> None:
    try:
        enable_dpi_awareness()
        root = tk.Tk()
        project_root = os.path.dirname(os.path.abspath(__file__))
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
