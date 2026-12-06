"""棕色尘埃2 本地游戏窗口专属 MCP Server（标准 MCP JSON-RPC 2.0 over stdio，零额外依赖）。

由 Antigravity 本地 Language Server 在交互式桌面会话中启动，为 Agent 提供受控的本地游戏窗口
查看、Pipeline 评估与单步联调能力。
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.controller import (
    ScreenCapturer,
    click_screen,
    enable_dpi_awareness,
    find_game_window,
    get_primary_screen_rect,
    is_admin,
    is_window_foreground,
    list_visible_windows,
    press_key,
)
from core.pipeline_engine import PipelineEngine

DEBUG_DIR = os.path.join(ROOT, "debug_logs")
PIPELINE_PATH = os.path.join(ROOT, "pipeline", "main_quest.json")
TEMPLATE_DIR = os.path.join(ROOT, "assets", "templates")

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "bd2_list_windows",
        "description": "枚举当前桌面可见窗口，并返回智能识别到的《棕色尘埃2》游戏窗口信息与管理员权限状态。",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "bd2_capture_and_eval",
        "description": "截取《棕色尘埃2》游戏画面，使用 MAA Pipeline 评估当前处于哪个主线节点，并保存原图与带 ROI 识别框的诊断图到 debug_logs/。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "allow_fullscreen": {
                    "type": "boolean",
                    "description": "未检测到独立游戏窗口时是否允许截取主显示器全屏（默认 true）",
                    "default": True,
                },
                "threshold_offset": {
                    "type": "number",
                    "description": "全局阈值微调偏移量（默认 0.0）",
                    "default": 0.0,
                },
            },
        },
    },
    {
        "name": "bd2_click_game",
        "description": "在《棕色尘埃2》游戏窗口内按 1280x720 基准坐标执行一次左键点击（带安全护栏：默认仅允许点击游戏窗口）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x_720": {"type": "integer", "description": "1280x720 基准下的 X 坐标 (0~1279)"},
                "y_720": {"type": "integer", "description": "1280x720 基准下的 Y 坐标 (0~719)"},
                "allow_fullscreen": {
                    "type": "boolean",
                    "description": "找不到独立窗口句柄时是否允许按主显示器全屏坐标点击（默认 false）",
                    "default": False,
                },
            },
            "required": ["x_720", "y_720"],
        },
    },
    {
        "name": "bd2_press_key",
        "description": "向当前处于前台的《棕色尘埃2》游戏窗口发送单个按键（支持 SPACE / ENTER / E）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "enum": ["SPACE", "ENTER", "E", "F"],
                    "description": "要发送的按键名",
                }
            },
            "required": ["key"],
        },
    },
    {
        "name": "bd2_run_pipeline_step",
        "description": "截取当前游戏画面，评估 MAA Pipeline 并在命中节点时执行一次对应动作（Click / Space / DoNothing），用于单步实机联调。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dry_run": {
                    "type": "boolean",
                    "description": "为 true 时仅识别不执行实际点击/按键（默认 false）",
                    "default": False,
                },
                "allow_fullscreen": {
                    "type": "boolean",
                    "description": "未检测到独立窗口时是否允许回退全屏（默认 false）",
                    "default": False,
                },
            },
        },
    },
]


class BD2McpServer:
    def __init__(self) -> None:
        enable_dpi_awareness()
        os.makedirs(DEBUG_DIR, exist_ok=True)
        self.capturer = ScreenCapturer()
        self.engine = PipelineEngine(PIPELINE_PATH, TEMPLATE_DIR)

    def _resolve_rect(self, allow_fullscreen: bool) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[int], str]:
        wins = list_visible_windows()
        gw = find_game_window(wins)
        if gw is not None:
            return gw.rect, gw.hwnd, f"{gw.title} ({gw.process_name})"
        if allow_fullscreen:
            return get_primary_screen_rect(), None, "Primary Fullscreen"
        return None, None, ""

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "bd2_list_windows":
            wins = list_visible_windows()
            gw = find_game_window(wins)
            return {
                "is_admin": is_admin(),
                "game_window": None
                if gw is None
                else {
                    "hwnd": gw.hwnd,
                    "title": gw.title,
                    "process": gw.process_name,
                    "class": gw.class_name,
                    "rect": gw.rect,
                    "size": [gw.width, gw.height],
                    "is_foreground": is_window_foreground(gw.hwnd),
                },
                "visible_count": len(wins),
                "top_windows": [
                    {"title": w.title, "process": w.process_name, "size": [w.width, w.height]}
                    for w in wins[:15]
                ],
            }

        if name == "bd2_capture_and_eval":
            allow_fs = bool(args.get("allow_fullscreen", True))
            th_off = float(args.get("threshold_offset", 0.0))
            rect, hwnd, label = self._resolve_rect(allow_fs)
            if rect is None:
                return {"error": "未找到《棕色尘埃2》游戏窗口，请先打开游戏或传入 allow_fullscreen=true。"}

            # 热加载最新 pipeline，确保修改 JSON 后无需重启 MCP
            self.engine = PipelineEngine(PIPELINE_PATH, TEMPLATE_DIR)
            frame = self.capturer.grab_bgr(rect)
            ev = self.engine.evaluate(frame, threshold_offset=th_off)

            raw_path = os.path.join(DEBUG_DIR, "mcp_latest_raw.jpg")
            ov_path = os.path.join(DEBUG_DIR, "mcp_latest_overlay.jpg")
            cv2.imwrite(raw_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            ov_rgb = self.engine.render_overlay(frame, ev, preview_width=960)
            cv2.imwrite(ov_path, cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

            return {
                "target": label,
                "rect": list(rect),
                "is_foreground": is_window_foreground(hwnd),
                "matched_node": None if ev.matched_node is None else ev.matched_node.node_id,
                "matched_name": None if ev.matched_node is None else ev.matched_node.name,
                "matched_score": 0.0 if ev.matched_node is None else round(ev.matched_node.score, 4),
                "scores": {n.node_id: round(n.score, 4) for n in ev.all_nodes},
                "raw_image_path": raw_path,
                "overlay_image_path": ov_path,
            }

        if name == "bd2_click_game":
            x_720 = int(args["x_720"])
            y_720 = int(args["y_720"])
            allow_fs = bool(args.get("allow_fullscreen", False))
            rect, hwnd, label = self._resolve_rect(allow_fs)
            if rect is None:
                return {"error": "未找到《棕色尘埃2》游戏窗口，出于安全保护拒绝点击。"}
            if hwnd is not None and not is_window_foreground(hwnd):
                return {"error": f"游戏窗口 [{label}] 当前不在前台，已拒绝点击以防抢鼠标。"}
            left, top, right, bottom = rect
            sx = left + int(x_720 * (right - left) / self.engine.ref_w)
            sy = top + int(y_720 * (bottom - top) / self.engine.ref_h)
            tx, ty = click_screen(sx, sy)
            return {"ok": True, "target": label, "clicked_screen_xy": [tx, ty]}

        if name == "bd2_press_key":
            key = str(args["key"]).upper()
            wins = list_visible_windows()
            gw = find_game_window(wins)
            if gw is None or not is_window_foreground(gw.hwnd):
                return {"error": "游戏窗口未在前台，已拒绝发送按键。"}
            press_key(key)
            return {"ok": True, "pressed_key": key, "target": gw.title}

        if name == "bd2_run_pipeline_step":
            dry_run = bool(args.get("dry_run", False))
            allow_fs = bool(args.get("allow_fullscreen", False))
            rect, hwnd, label = self._resolve_rect(allow_fs)
            if rect is None:
                return {"error": "未找到《棕色尘埃2》游戏窗口。"}

            self.engine = PipelineEngine(PIPELINE_PATH, TEMPLATE_DIR)
            frame = self.capturer.grab_bgr(rect)
            ev = self.engine.evaluate(frame)

            ov_path = os.path.join(DEBUG_DIR, "mcp_latest_overlay.jpg")
            ov_rgb = self.engine.render_overlay(frame, ev, preview_width=960)
            cv2.imwrite(ov_path, cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

            m = ev.matched_node
            if m is None:
                return {
                    "target": label,
                    "matched_node": None,
                    "action_executed": "None (Idle/Loading)",
                    "scores": {n.node_id: round(n.score, 4) for n in ev.all_nodes},
                    "overlay_image_path": ov_path,
                }

            action_msg = f"dry_run:{m.action_type}"
            if not dry_run:
                if hwnd is not None and not is_window_foreground(hwnd):
                    return {"error": f"命中 {m.node_id} 但游戏窗口不在前台，未执行操作。", "overlay_image_path": ov_path}
                left, top, right, bottom = rect
                if m.action_type in ("ClickMatch", "ClickPoint") and m.action_target_720 is not None:
                    rx, ry = m.action_target_720
                    sx = left + int(rx * (right - left) / self.engine.ref_w)
                    sy = top + int(ry * (bottom - top) / self.engine.ref_h)
                    tx, ty = click_screen(sx, sy)
                    action_msg = f"clicked({tx},{ty})"
                elif m.action_type == "KeyPress" and m.action_key:
                    press_key(m.action_key)
                    action_msg = f"pressed({m.action_key})"
                else:
                    action_msg = "DoNothing"

            return {
                "target": label,
                "matched_node": m.node_id,
                "matched_name": m.name,
                "score": round(m.score, 4),
                "action_executed": action_msg,
                "overlay_image_path": ov_path,
            }

        raise ValueError(f"Unknown tool: {name}")


def _write_msg(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    server = BD2McpServer()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no id and expect no response
        if req_id is None:
            continue

        try:
            if method == "initialize":
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "bd2-game-helper", "version": "1.0.0"},
                        },
                    }
                )
            elif method == "ping":
                _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}})
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                out = server.call_tool(tool_name, tool_args)
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}
                            ]
                        },
                    }
                )
            else:
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )
        except Exception as exc:
            _write_msg(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                }
            )


if __name__ == "__main__":
    main()
