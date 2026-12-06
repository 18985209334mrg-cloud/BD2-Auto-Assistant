"""用户配置持久化模块（自动保存/恢复上次选择的任务、参数与开关状态）。"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

DEFAULT_CONFIG: Dict[str, Any] = {
    "active_pipeline": "main_quest.json",
    "bg_mode": True,
    "input_mode": "sendmessage_cursor",  # sendmessage_cursor | postmessage_cursor | sendinput
    "sprint_mode": "click_btn",          # click_btn | bg_key | fg_key_only
    "sprint_key": "SPACE",               # SPACE | SHIFT | E | F | R
    "enable_ocr": True,
    "enable_sprint": True,
    "only_foreground": True,
    "safety_guards": True,
    "static_tap": True,
    "diag_mode": True,
    "min_on_start": False,
    "preview_only": False,
    "topmost": True,
    "threshold_offset": 0.0,
    "poll_interval": 0.18,
    "disabled_nodes": {},  # { "main_quest.json": ["CombatDefeat"] }
}


class ConfigStore:
    def __init__(self, path: str) -> None:
        self.path = path
        self.data: Dict[str, Any] = dict(DEFAULT_CONFIG)
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.data.update(loaded)
        except Exception:
            pass

    def save(self) -> None:
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
