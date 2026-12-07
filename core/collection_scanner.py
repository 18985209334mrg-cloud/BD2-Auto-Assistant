"""游戏卡珍藏集顺序扫描与测试引擎（纯视觉状态机驱动，绝不盲等死秒数）。

每一步动作前都必须先通过视觉（OpenCV 模板 + 离线 OCR）确认当前所处的真实画面状态：
- STATE_FIELD：识别到右上角实体【H】房屋图标 -> 点击匹配到的 H 中心进入主界面
- STATE_HOME：识别到主界面【返回战场】与【P】卡带区 -> 点击 P 上方卡带图标进入珍藏集
- STATE_COL_NEED_TOP：识别到【游戏卡珍藏集】但顶部未露出【店长游戏卡】 -> 向上滚动到顶
- STATE_COL_NEED_LEFT：顶部已露出【店长游戏卡】但剧情栏未滚回最左端 -> 向右拖拽回最左
- STATE_COL_SCAN：已确认到顶且在最左端 -> 严格从左往右逐槽扫描，记录已完成章节到 collection_progress.json，
                  命中首个未完成卡带立即点击进入；若本屏全完成则防误触左滑翻页继续扫描
- STATE_LOADING：加载转场中（任何目标 UI 均未出现） -> 静默等待画面渲染，绝不盲点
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

_STORY_ROW_SLOTS_X = (178, 364, 549, 734, 920, 1105)
_STORY_ROW_CENTER_Y = 365


class CollectionOrderTester:
    """纯视觉状态机驱动的珍藏集卡带顺序扫描测试器。"""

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
        self.tpl_dir = os.path.join(project_root, "assets", "templates")
        self.grab_frame_720 = grab_frame_720
        self.click_720 = click_720
        self.drag_720 = drag_720
        self.scroll_720 = scroll_720
        self.is_stopped = is_stopped
        self.log = log
        self.ocr = get_ocr_engine()

        self._tpl_h = self._load_gray("hud_home_h_btn.png")
        self._tpl_badge = self._load_gray("hard_collection_badge.png")
        self._tpl_pack1 = self._load_gray("story_pack_01.png")

    def _load_gray(self, fname: str) -> Optional[np.ndarray]:
        p = os.path.join(self.tpl_dir, fname)
        if not os.path.exists(p):
            return None
        bgr = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr is not None else None

    def _sleep(self, sec: float) -> bool:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            if self.is_stopped():
                return False
            time.sleep(0.05)
        return not self.is_stopped()

    # ---------------- 纯视觉状态识别器 ----------------
    def detect_hud_h(self, f720: np.ndarray) -> Optional[Tuple[int, int, float]]:
        """视觉确认大地图右上角【H】房屋按钮是否真实可见，返回 (cx, cy, score)。"""
        if self._tpl_h is None:
            return None
        roi = cv2.cvtColor(f720[6:85, 1145:1255], cv2.COLOR_BGR2GRAY)
        if float(roi.std()) < 4.0:
            return None
        _, sc, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(roi, self._tpl_h, cv2.TM_CCOEFF_NORMED))
        if sc >= 0.72:
            th, tw = self._tpl_h.shape[:2]
            return 1145 + mx + tw // 2, 6 + my + th // 2, float(sc)
        return None

    def detect_home_screen(self, f720: np.ndarray) -> bool:
        """视觉确认当前是否处于四主界面（识别右下角【返回战场】或底部【抽抽乐/珍藏集】）。"""
        boxes = self.ocr.detect_texts(f720, roi=[880, 620, 240, 95])
        txt = "".join(b.text for b in boxes)
        if ("返回战场" in txt) or ("返回戰場" in txt):
            return True
        b_left = self.ocr.detect_texts(f720, roi=[70, 645, 380, 65])
        txt_l = "".join(b.text for b in b_left)
        return ("抽抽乐" in txt_l) or ("珍藏集" in txt_l)

    def detect_collection_screen(self, f720: np.ndarray) -> bool:
        """视觉确认当前左上角是否为【游戏卡珍藏集】界面。"""
        boxes = self.ocr.detect_texts(f720, roi=[120, 10, 260, 65])
        txt = "".join(b.text for b in boxes)
        return ("珍藏集" in txt) or ("游戏卡" in txt) or ("遊戲卡" in txt)

    def detect_collection_at_top(self, f720: np.ndarray) -> bool:
        """视觉确认珍藏集已滚到最顶部（顶部完整出现【店长游戏卡】）。"""
        boxes = self.ocr.detect_texts(f720, roi=[70, 75, 280, 55])
        txt = "".join(b.text for b in boxes)
        return ("店长" in txt) or ("店長" in txt) or ("3/3" in txt)

    def detect_pack01_at_left(self, f720: np.ndarray) -> Tuple[bool, float]:
        """视觉实体确认第 1 章卡带《血骑士》已稳稳位于最左侧槽位。"""
        if self._tpl_pack1 is None:
            return False, 0.0
        roi = cv2.cvtColor(f720[300:430, 85:275], cv2.COLOR_BGR2GRAY)
        if roi.shape[0] < self._tpl_pack1.shape[0] or roi.shape[1] < self._tpl_pack1.shape[1]:
            return False, 0.0
        _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(roi, self._tpl_pack1, cv2.TM_CCOEFF_NORMED))
        score = float(max(0.0, min(1.0, sc)))
        return score >= 0.72, score

    @staticmethod
    def _row_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """用归一化相关性判断两帧剧情卡带行是否基本静止（抗局部高亮播放三角闪烁）。"""
        if a.shape != b.shape:
            return 0.0
        _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED))
        return float(max(0.0, min(1.0, sc)))

    def _read_slot_chapter_num(self, f720: np.ndarray, sx: int) -> Optional[int]:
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
        if self._tpl_badge is None:
            return False, 0.0
        x1 = max(0, sx - 95)
        x2 = min(1280, sx + 95)
        roi = cv2.cvtColor(f720[412:456, x1:x2], cv2.COLOR_BGR2GRAY)
        if roi.shape[0] < self._tpl_badge.shape[0] or roi.shape[1] < self._tpl_badge.shape[1]:
            return False, 0.0
        _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(roi, self._tpl_badge, cv2.TM_CCOEFF_NORMED))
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
        self.log("[卡带顺序测试] 纯视觉状态机启动！每步均先确认真实画面再操作，绝不盲点。")

        at_left_confirmed = False
        prev_left_row: Optional[np.ndarray] = None
        left_drag_tries = 0
        last_scan_row: Optional[np.ndarray] = None
        completed_chapters: List[int] = []
        scan_page = 0
        idle_ticks = 0
        last_action_ts = 0.0

        while not self.is_stopped():
            f = self.grab_frame_720()
            if f is None:
                if not self._sleep(0.25):
                    return
                continue

            now = time.perf_counter()

            # ========== 状态 1：已在【游戏卡珍藏集】界面 ==========
            if self.detect_collection_screen(f):
                idle_ticks = 0

                # 子状态 1A：每帧实时检索是否处于最顶部（防中途被人误往下滚动导致 Y 坐标错位）
                if not self.detect_collection_at_top(f):
                    # 一旦偏离顶部，立刻复位局部行缓存，待重新滚回顶部后再继续
                    prev_left_row = None
                    last_scan_row = None
                    if now - last_action_ts < 0.7:
                        if not self._sleep(0.15):
                            return
                        continue
                    self.log("[实时顶部守护] 检测到珍藏集不在最顶部（未见【店长游戏卡】），立即向上滚回最顶部...")
                    self.scroll_720(640, 380, 6)
                    if not self._sleep(0.3):
                        return
                    self.drag_720(640, 200, 640, 580, 0.42)
                    last_action_ts = time.perf_counter()
                    if not self._sleep(0.45):
                        return
                    continue

                # 子状态 1B：已到顶，但尚未确认剧情卡带栏已滚回最左侧
                if not at_left_confirmed:
                    cur_row = cv2.cvtColor(f[310:425, 100:1180], cv2.COLOR_BGR2GRAY)
                    is_p1, p1_sc = self.detect_pack01_at_left(f)
                    row_sim = self._row_similarity(cur_row, prev_left_row) if prev_left_row is not None else 0.0

                    if is_p1:
                        at_left_confirmed = True
                        self.log(f"[视觉确认:已在最左侧] 实体匹配到第 1 章卡带 ({p1_sc*100:.1f}%)，开始从左往右扫描！")
                    elif prev_left_row is not None and row_sim >= 0.96:
                        at_left_confirmed = True
                        self.log(
                            f"[视觉确认:已触左边界] 剧情卡带栏已静止 (相似度={row_sim*100:.1f}%, 第1章={p1_sc*100:.1f}%)，开始从左往右扫描！"
                        )
                    elif left_drag_tries >= 6:
                        at_left_confirmed = True
                        self.log(
                            f"[卡带顺序测试] 右拖达 6 次上限 (第1章={p1_sc*100:.1f}%, 相似度={row_sim*100:.1f}%)，开始扫描当前可见卡带。"
                        )
                    else:
                        prev_left_row = cur_row
                        left_drag_tries += 1
                        self.log(
                            f"[视觉确认:珍藏集已到顶] 第 {left_drag_tries} 次向右拖拽滚回最左 (第1章={p1_sc*100:.1f}%)..."
                        )
                        self.drag_720(220, _STORY_ROW_CENTER_Y, 1080, _STORY_ROW_CENTER_Y, 0.48)
                        if not self._sleep(0.75):
                            return
                        continue

                # 子状态 1C：已到顶 + 已在最左 -> 严格从左往右逐槽扫描
                cur_row = cv2.cvtColor(f[310:425, 100:1180], cv2.COLOR_BGR2GRAY)
                if last_scan_row is not None and self._row_similarity(cur_row, last_scan_row) >= 0.96:
                    self.log("[卡带顺序测试] 已扫描到剧情游戏卡最右端，所有可见卡带均已完成困难！")
                    self._save_progress(completed_chapters, None, "全部可见剧情卡带困难已完成")
                    return
                last_scan_row = cur_row
                scan_page += 1
                self.log(f"[视觉确认:扫描第 {scan_page} 屏] 严格从左往右检查 6 个卡带槽位...")

                page_base = (scan_page - 1) * 4
                re_align_top = False
                for slot_idx, sx in enumerate(_STORY_ROW_SLOTS_X, 1):
                    if self.is_stopped():
                        return
                    # 逐槽扫描前实时复检顶部状态，防中途被误往下滚动
                    live_f = self.grab_frame_720()
                    if live_f is not None and not self.detect_collection_at_top(live_f):
                        self.log("[实时顶部守护] 扫描中途检测到画面被向下滚动，中止本轮扫描并立即滚回最顶部！")
                        re_align_top = True
                        break

                    has_badge, sc = self._check_slot_has_hard_badge(f, sx)
                    chap_num = self._read_slot_chapter_num(f, sx) or (page_base + slot_idx)
                    if has_badge:
                        # 点击进入前的最后一瞬再次复检顶部位置，确保 100% 不错位
                        check_f = self.grab_frame_720()
                        if check_f is not None and not self.detect_collection_at_top(check_f):
                            self.log("[实时顶部守护] 点击前复检发现画面已偏离顶部，取消点击并立即滚回最顶部！")
                            re_align_top = True
                            break
                        self.log(
                            f"[卡带顺序测试] >>> 命中首个未完成卡带：第 {chap_num} 章 (槽位#{slot_idx}, x={sx}, 标签分={sc*100:.1f}%) -> 点击进入！"
                        )
                        self._save_progress(completed_chapters, chap_num, f"锁定第 {chap_num} 章并进入挑战")
                        self.click_720(sx, _STORY_ROW_CENTER_Y)
                        self._sleep(0.8)
                        self.log(
                            f"[卡带顺序测试] 测试完成！已完成章节 {sorted(set(completed_chapters))} 已记录至 collection_progress.json"
                        )
                        return
                    if chap_num not in completed_chapters:
                        completed_chapters.append(chap_num)
                    self.log(
                        f"[卡带顺序测试]   ✓ 第 {chap_num} 章 (槽位#{slot_idx}, x={sx}) 已完成困难（标签分={sc*100:.1f}%），已记录。"
                    )

                if re_align_top:
                    last_scan_row = None
                    scan_page = max(0, scan_page - 1)
                    continue

                self._save_progress(completed_chapters, None, f"第 {scan_page} 屏全部完成，左滑翻页")
                if scan_page >= 5:
                    self.log("[卡带顺序测试] 已达到最大翻页扫描次数，测试结束。")
                    return
                self.log(f"[卡带顺序测试] 第 {scan_page} 屏全部已完成，防误触平滑向左拖拽翻出后续卡带...")
                self.drag_720(1080, _STORY_ROW_CENTER_Y, 260, _STORY_ROW_CENTER_Y, 0.52)
                if not self._sleep(0.85):
                    return
                continue

            # ========== 状态 2：视觉确认在【四主界面】 ==========
            if self.detect_home_screen(f):
                idle_ticks = 0
                if now - last_action_ts >= 1.2:
                    self.log("[视觉确认:主界面] 检测到【返回战场】，点击右下角 P 上方卡带图标 (1130, 652)...")
                    self.click_720(1130, 652)
                    last_action_ts = time.perf_counter()
                if not self._sleep(0.3):
                    return
                continue

            # ========== 状态 3：视觉确认在【大地图】（右上角实体 H 图标可见） ==========
            h_hit = self.detect_hud_h(f)
            if h_hit is not None:
                idle_ticks = 0
                hx, hy, hsc = h_hit
                if now - last_action_ts >= 1.5:
                    self.log(f"[视觉确认:大地图] 识别到右上角 H 图标 ({hsc*100:.0f}%) -> 点击 ({hx}, {hy}) 进入主界面...")
                    self.click_720(hx, hy)
                    last_action_ts = time.perf_counter()
                if not self._sleep(0.3):
                    return
                continue

            # ========== 状态 4：加载转场中（静默等待，绝不盲点） ==========
            idle_ticks += 1
            if idle_ticks % 10 == 0:
                self.log(f"[视觉确认:转场加载中] 画面切换中，静默等待目标 UI 出现（已等 {idle_ticks * 0.25:.1f}s）...")
            if idle_ticks >= 80:  # 超过 20 秒完全无目标界面才超时退出
                self.log("[卡带顺序测试] 超过 20 秒未检测到大地图 / 主界面 / 珍藏集，已自动安全停止。")
                return
            if not self._sleep(0.25):
                return
