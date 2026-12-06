"""游戏卡珍藏集顺序扫描与测试引擎（独立测试模块，不修改现有困难推图管线）。

严格执行流程：
1. 点击右上角 H (1198, 42) 进入主界面（若已在主界面或珍藏集则自动跳过）；
2. 点击右下角 P 上方的卡带图标 (1130, 652) 进入【游戏卡珍藏集】；
3. 自动向上滚动到最顶部（确认顶部出现【店长游戏卡】）；
4. 自动向右拖拽剧情游戏卡行滚回最左侧（从第 1 章开始）；
5. 严格按【从左往右】顺序逐张扫描剧情游戏卡：
   - 记录所有已完成困难挑战的卡带到 collection_progress.json；
   - 若当前屏全部已完成，则防误触平滑向左拖拽翻页继续扫描；
   - 一旦遇到最左侧第一张未完成的卡带，精准点击进入挑战并结束测试。
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.ocr_engine import get_ocr_engine

# 到顶后（可见顶部「店长游戏卡 3/3」），「剧情游戏卡」行 6 个卡带槽位中心 X 坐标（1280x720）
_STORY_ROW_SLOTS_X = (178, 364, 549, 734, 920, 1105)
_STORY_ROW_CENTER_Y = 365


class CollectionOrderTester:
    """严格从左往右扫描剧情游戏卡带并持久化记录已完成进度的独立测试器。"""

    def __init__(
        self,
        project_root: str,
        grab_frame_720: Callable[[], Optional[np.ndarray]],
        click_720: Callable[[int, int], None],
        drag_720: Callable[[int, int, int, int, float], None],
        scroll_720: Callable[[int, int, int], None],
        is_stopped: Callable[[], bool],
        log: Callable[[str], None],
    ) -> None:
        self.project_root = project_root
        self.record_path = os.path.join(project_root, "collection_progress.json")
        self.badge_tpl_path = os.path.join(project_root, "assets", "templates", "hard_collection_badge.png")
        self.grab_frame_720 = grab_frame_720
        self.click_720 = click_720
        self.drag_720 = drag_720
        self.scroll_720 = scroll_720
        self.is_stopped = is_stopped
        self.log = log
        self.ocr = get_ocr_engine()

        self._badge_tpl_gray: Optional[np.ndarray] = None
        if os.path.exists(self.badge_tpl_path):
            raw = np.fromfile(self.badge_tpl_path, dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is not None:
                self._badge_tpl_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def _sleep(self, sec: float) -> bool:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            if self.is_stopped():
                return False
            time.sleep(0.05)
        return not self.is_stopped()

    def _is_in_collection(self, f720: np.ndarray) -> bool:
        boxes = self.ocr.detect_texts(f720, roi=[120, 10, 260, 65])
        txt = "".join(b.text for b in boxes)
        return ("珍藏集" in txt) or ("游戏卡" in txt) or ("遊戲卡" in txt)

    def _is_in_home(self, f720: np.ndarray) -> bool:
        boxes = self.ocr.detect_texts(f720, roi=[900, 620, 220, 90])
        txt = "".join(b.text for b in boxes)
        return ("返回战场" in txt) or ("返回戰場" in txt)

    def _is_at_top_of_collection(self, f720: np.ndarray) -> bool:
        """确认珍藏集已滚到最顶部（能完整看到顶部「店长游戏卡」标题）。"""
        boxes = self.ocr.detect_texts(f720, roi=[70, 75, 260, 55])
        txt = "".join(b.text for b in boxes)
        return ("店长" in txt) or ("店長" in txt) or ("3/3" in txt)

    def _read_slot_chapter_num(self, f720: np.ndarray, sx: int) -> Optional[int]:
        """尝试 OCR 读取卡带左上角圆形序号（如 1~20）。"""
        x1 = max(0, sx - 85)
        x2 = min(1280, sx - 32)
        boxes = self.ocr.detect_texts(f720, roi=[x1, 305, x2 - x1, 46])
        for b in boxes:
            m = re.search(r"\d{1,2}", b.text)
            if m:
                val = int(m.group(0))
                if 1 <= val <= 20:
                    return val
        return None

    def _check_slot_has_hard_badge(self, f720: np.ndarray, sx: int) -> Tuple[bool, float]:
        """检测指定槽位下方 (y=412..456) 是否有【[II] 可进行困难难度】红白标签。"""
        if self._badge_tpl_gray is None:
            return False, 0.0
        x1 = max(0, sx - 95)
        x2 = min(1280, sx + 95)
        roi = f720[412:456, x1:x2]
        if roi.shape[0] < self._badge_tpl_gray.shape[0] or roi.shape[1] < self._badge_tpl_gray.shape[1]:
            return False, 0.0
        rg = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(rg, self._badge_tpl_gray, cv2.TM_CCOEFF_NORMED))
        score = float(max(0.0, min(1.0, sc)))
        return score >= 0.72, score

    def _save_progress(self, completed: List[int], target_chapter: Optional[int], note: str) -> None:
        data: Dict[str, object] = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "completed_chapters": sorted(set(completed)),
            "next_unfinished_chapter": target_chapter,
            "note": note,
        }
        try:
            with open(self.record_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def run(self) -> None:
        self.log("[卡带顺序测试] 启动！开始执行：H进主界面 -> P上方进珍藏集 -> 滚到顶 -> 滚到最左 -> 从左往右顺序扫描。")
        f = self.grab_frame_720()
        if f is None:
            self.log("[卡带顺序测试] 未获取到游戏画面，请确保游戏窗口未最小化。")
            return

        # ---------- 步骤 1：如果不在主界面也不在珍藏集，先点右上角 H (1198, 42) 并轮询等待主界面加载完成 ----------
        if not self._is_in_collection(f) and not self._is_in_home(f):
            self.log("[卡带顺序测试] 步骤1：点击右上角 H (1198, 42) 进入主界面（智能等待加载）...")
            self.click_720(1198, 42)
            entered_home = False
            for wait_i in range(16):  # 最多等待 ~8 秒
                if not self._sleep(0.5):
                    return
                f = self.grab_frame_720()
                if f is None:
                    continue
                if self._is_in_collection(f) or self._is_in_home(f):
                    entered_home = True
                    break
                if wait_i == 6:
                    self.log("[卡带顺序测试] 主界面尚未加载完成，补点一次右上角 H (1198, 42)...")
                    self.click_720(1198, 42)
            if not entered_home:
                self.log("[卡带顺序测试] 等待进入主界面超时，停止测试（请确认当前在大地图且未在对话/战斗中）。")
                return

        # ---------- 步骤 2：在主界面点击右下角 P 上方的卡带图标 (1130, 652) 并轮询等待进入珍藏集 ----------
        if f is not None and not self._is_in_collection(f):
            self.log("[卡带顺序测试] 步骤2：已进入主界面，点击右下角 P 上方卡带图标 (1130, 652) 进入游戏卡珍藏集...")
            self.click_720(1130, 652)
            entered_col = False
            for wait_i in range(16):  # 最多等待 ~8 秒
                if not self._sleep(0.5):
                    return
                f = self.grab_frame_720()
                if f is None:
                    continue
                if self._is_in_collection(f):
                    entered_col = True
                    break
                if wait_i == 6:
                    self.log("[卡带顺序测试] 珍藏集尚未打开，补点一次 P 上方卡带图标 (1130, 652)...")
                    self.click_720(1130, 652)
            if not entered_col:
                self.log("[卡带顺序测试] 等待打开【游戏卡珍藏集】超时，停止测试。")
                return

        # ---------- 步骤 3：垂直向上滚动到最顶部（露出「店长游戏卡」） ----------
        self.log("[卡带顺序测试] 步骤3：向上滚动珍藏集至最顶部...")
        for attempt in range(4):
            if self.is_stopped():
                return
            f = self.grab_frame_720()
            if f is not None and self._is_at_top_of_collection(f):
                self.log("[卡带顺序测试] 已确认到达珍藏集最顶部（检测到【店长游戏卡】）。")
                break
            # 先滚轮向上，再补一次平滑向下拖拽确保兼容各种滚轮灵敏度
            self.scroll_720(640, 380, 6)
            if not self._sleep(0.4):
                return
            self.drag_720(640, 200, 640, 580, 0.42)
            if not self._sleep(0.75):
                return

        # ---------- 步骤 4：剧情游戏卡行滚回最左侧（向右平滑拖拽，直到画面静止） ----------
        self.log("[卡带顺序测试] 步骤4：将【剧情游戏卡】栏平滑滚回最左侧（从第 1 章开始）...")
        prev_row: Optional[np.ndarray] = None
        for step_idx in range(6):
            if self.is_stopped():
                return
            f = self.grab_frame_720()
            if f is None:
                return
            cur_row = cv2.cvtColor(f[310:425, 100:1180], cv2.COLOR_BGR2GRAY)
            if prev_row is not None:
                diff = float(np.mean(np.abs(cur_row.astype(np.int16) - prev_row.astype(np.int16))))
                if diff < 2.2:
                    self.log(f"[卡带顺序测试] 剧情卡带栏已稳定回到最左侧（第 {step_idx} 次拖拽后静止）。")
                    break
            prev_row = cur_row
            # 从左向右拖（220 -> 1080），把最左边的第 1 章拖出来
            self.drag_720(220, _STORY_ROW_CENTER_Y, 1080, _STORY_ROW_CENTER_Y, 0.48)
            if not self._sleep(0.85):
                return

        # ---------- 步骤 5：严格从左往右逐张扫描，记录已完成，找到第一张未完成卡带并进入 ----------
        completed_chapters: List[int] = []
        last_page_row: Optional[np.ndarray] = None

        for page in range(1, 6):
            if self.is_stopped():
                return
            f = self.grab_frame_720()
            if f is None:
                return

            cur_row = cv2.cvtColor(f[310:425, 100:1180], cv2.COLOR_BGR2GRAY)
            if last_page_row is not None:
                diff = float(np.mean(np.abs(cur_row.astype(np.int16) - last_page_row.astype(np.int16))))
                if diff < 2.2:
                    self.log("[卡带顺序测试] 已扫描到剧情游戏卡最右侧底部，所有可见卡带均已完成！")
                    self._save_progress(completed_chapters, None, "全部剧情卡带困难已完成")
                    return
            last_page_row = cur_row

            self.log(f"[卡带顺序测试] 步骤5：正在从左往右扫描第 {page} 屏剧情卡带...")
            page_base_idx = (page - 1) * 4
            for slot_idx, sx in enumerate(_STORY_ROW_SLOTS_X, 1):
                if self.is_stopped():
                    return
                has_badge, sc = self._check_slot_has_hard_badge(f, sx)
                chap_num = self._read_slot_chapter_num(f, sx) or (page_base_idx + slot_idx)

                if has_badge:
                    self.log(
                        f"[卡带顺序测试] >>> 命中首个未完成卡带：第 {chap_num} 章 (槽位#{slot_idx}, x={sx}, 标签分={sc*100:.1f}%) -> 点击进入！"
                    )
                    self._save_progress(completed_chapters, chap_num, f"锁定第 {chap_num} 章并进入挑战")
                    self.click_720(sx, _STORY_ROW_CENTER_Y)
                    self._sleep(1.0)
                    self.log(
                        f"[卡带顺序测试] 测试完成！已记录完成章节 {sorted(set(completed_chapters))} -> collection_progress.json"
                    )
                    return
                else:
                    if chap_num not in completed_chapters:
                        completed_chapters.append(chap_num)
                    self.log(f"[卡带顺序测试]   ✓ 第 {chap_num} 章 (槽位#{slot_idx}, x={sx}) 已完成困难（标签分={sc*100:.1f}%），已记录。")

            # 本屏 6 张卡带全部已完成 -> 平滑向左拖拽翻页继续从左往右扫描
            self._save_progress(completed_chapters, None, f"第 {page} 屏全部完成，继续左滑翻页")
            self.log(f"[卡带顺序测试] 第 {page} 屏全部已完成，平滑向左拖拽翻出后续卡带...")
            self.drag_720(1080, _STORY_ROW_CENTER_Y, 260, _STORY_ROW_CENTER_Y, 0.52)
            if not self._sleep(0.95):
                return

        self._save_progress(completed_chapters, None, "扫描达到最大页数上限")
        self.log(f"[卡带顺序测试] 扫描结束，已记录完成章节：{sorted(set(completed_chapters))}")
