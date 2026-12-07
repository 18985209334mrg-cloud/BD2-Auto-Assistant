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
        self.snap_dir = os.path.join(project_root, "debug_logs", "collection_scan")
        os.makedirs(self.snap_dir, exist_ok=True)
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
        self._tpl_plus = self._load_gray("story_pack_plus_anchor.png")
        self._tpl_top = self._load_gray("collection_top_header.png")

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
        """视觉确认珍藏集已滚到最顶部（优先实体模板匹配【店长游戏卡 3/3】，再 OCR 双重兜底）。"""
        if self._tpl_top is not None:
            roi = cv2.cvtColor(f720[68:128, 70:265], cv2.COLOR_BGR2GRAY)
            if roi.shape[0] >= self._tpl_top.shape[0] and roi.shape[1] >= self._tpl_top.shape[1]:
                _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(roi, self._tpl_top, cv2.TM_CCOEFF_NORMED))
                if sc >= 0.72:
                    return True
        boxes = self.ocr.detect_texts(f720, roi=[70, 70, 320, 62])
        txt = "".join(b.text for b in boxes)
        return ("店长" in txt) or ("店長" in txt) or ("3/3" in txt)

    def detect_pack01_at_left(self, f720: np.ndarray) -> Tuple[bool, float, int]:
        """视觉实体确认第 1 章卡带《血骑士》已出现在左半屏（兼容 Unity ScrollRect 弹性过拉偏移）。"""
        if self._tpl_pack1 is None:
            return False, 0.0, _STORY_ROW_CENTER_Y
        y_off, x_off = 220, 40
        roi = cv2.cvtColor(f720[y_off:480, x_off:720], cv2.COLOR_BGR2GRAY)
        if roi.shape[0] < self._tpl_pack1.shape[0] or roi.shape[1] < self._tpl_pack1.shape[1]:
            return False, 0.0, _STORY_ROW_CENTER_Y
        _, sc, _, (_mx, my) = cv2.minMaxLoc(cv2.matchTemplate(roi, self._tpl_pack1, cv2.TM_CCOEFF_NORMED))
        score = float(max(0.0, min(1.0, sc)))
        th = self._tpl_pack1.shape[0]
        center_y = y_off + my + th // 2
        return score >= 0.70, score, center_y

    @staticmethod
    def _row_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """用归一化相关性判断两帧剧情卡带行是否基本静止（抗局部高亮播放三角闪烁）。"""
        if a.shape != b.shape:
            return 0.0
        _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED))
        return float(max(0.0, min(1.0, sc)))

    def _detect_visible_story_cards(self, f720: np.ndarray) -> List[int]:
        """利用每张卡带右上角统一的白色圆形【+】锚点，动态定位当前屏所有完整可见卡带的真实中心 X（严格从左往右）。

        彻底解决翻页拖拽后卡带位置偏移几十像素、固定 X 坐标把红白标签劈成两半或扫到右侧空位的问题！
        """
        if self._tpl_plus is None:
            return list(_STORY_ROW_SLOTS_X)
        roi = cv2.cvtColor(f720[308:365, 0:1280], cv2.COLOR_BGR2GRAY)
        if roi.shape[0] < self._tpl_plus.shape[0] or roi.shape[1] < self._tpl_plus.shape[1]:
            return list(_STORY_ROW_SLOTS_X)
        res = cv2.matchTemplate(roi, self._tpl_plus, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= 0.72)
        pts = sorted([(int(x), float(res[y, x])) for y, x in zip(ys, xs)], key=lambda item: -item[1])
        kept: List[Tuple[int, float]] = []
        for x, sc in pts:
            if all(abs(x - kx) > 130 for kx, _ in kept):
                kept.append((x, sc))
        kept.sort(key=lambda item: item[0])

        tw = self._tpl_plus.shape[1]
        centers: List[int] = []
        for px, _ in kept:
            cx = px + tw // 2 - 57
            # 仅保留画面内完整可见的卡带（过滤左右边缘只露出一半的半截卡带）
            if 90 <= cx <= 1185:
                centers.append(cx)
        return centers or list(_STORY_ROW_SLOTS_X)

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

    def _save_scan_snapshot(
        self,
        f720: np.ndarray,
        page: int,
        slot_results: List[Dict[str, object]],
        tag: str = "page",
    ) -> str:
        """在每次记录前保存带槽位与判定分数标注的追踪截图，方便后续回溯排查。"""
        canvas = f720.copy()
        for item in slot_results:
            sx = int(item["slot_x"])  # type: ignore
            done = bool(item["completed"])
            sc = float(item["badge_score"])  # type: ignore
            ch = int(item["chapter"])  # type: ignore
            color = (74, 222, 128) if done else (60, 146, 251)  # BGR: 绿=完成, 橙=未完成
            cv2.rectangle(canvas, (sx - 85, 308), (sx + 85, 456), color, 2)
            label = f"#{ch} {'OK' if done else 'TODO'} {sc*100:.0f}%"
            cv2.rectangle(canvas, (sx - 85, 288), (sx + 85, 308), color, -1)
            cv2.putText(
                canvas,
                label,
                (sx - 81, 303),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"scan_{ts}_{tag}_p{page}.jpg"
        out_path = os.path.join(self.snap_dir, fname)
        try:
            cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(out_path)
        except Exception:
            return ""
        return out_path

    def _save_progress(
        self,
        completed: List[int],
        unfinished: List[int],
        target_chapter: Optional[int],
        note: str,
        records: Optional[List[Dict[str, object]]] = None,
    ) -> None:
        data: Dict[str, object] = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "completed_chapters": sorted(set(completed)),
            "unfinished_chapters": sorted(set(unfinished)),
            "next_unfinished_chapter": target_chapter,
            "note": note,
            "page_records": records or [],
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
        unfinished_chapters: List[int] = []
        page_records: List[Dict[str, object]] = []
        first_unfinished_chapter: Optional[int] = None
        full_scan_done = False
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
                    cur_row = cv2.cvtColor(f[280:450, 100:1180], cv2.COLOR_BGR2GRAY)
                    is_p1, p1_sc, p1_cy = self.detect_pack01_at_left(f)
                    row_sim = self._row_similarity(cur_row, prev_left_row) if prev_left_row is not None else 0.0

                    if is_p1:
                        at_left_confirmed = True
                        self.log(
                            f"[视觉确认:已在最左侧] 实体匹配到第 1 章卡带 ({p1_sc*100:.1f}%, y={p1_cy})，等待弹性回弹稳定后开始扫描！"
                        )
                        if not self._sleep(0.55):
                            return
                        continue
                    elif prev_left_row is not None and row_sim >= 0.94:
                        at_left_confirmed = True
                        self.log(
                            f"[视觉确认:已触左边界] 剧情卡带栏已静止 (相似度={row_sim*100:.1f}%, 第1章={p1_sc*100:.1f}%)，开始从左往右扫描！"
                        )
                    elif left_drag_tries >= 7:
                        at_left_confirmed = True
                        self.log(
                            f"[卡带顺序测试] 右拖达 7 次上限 (第1章={p1_sc*100:.1f}%, 相似度={row_sim*100:.1f}%)，开始扫描当前可见卡带。"
                        )
                    else:
                        prev_left_row = cur_row
                        left_drag_tries += 1
                        # 保存本次回最左前的追踪截图，方便精准回溯拖拽效果
                        try:
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            lp = os.path.join(self.snap_dir, f"left_{ts}_try{left_drag_tries}.jpg")
                            cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tofile(lp)
                        except Exception:
                            pass
                        self.log(
                            f"[视觉确认:珍藏集已到顶] 第 {left_drag_tries} 次向右拖拽滚回最左 (第1章={p1_sc*100:.1f}%, 相似度={row_sim*100:.1f}%)..."
                        )
                        self.drag_720(220, _STORY_ROW_CENTER_Y, 1080, _STORY_ROW_CENTER_Y, 0.48)
                        if not self._sleep(0.75):
                            return
                        continue

                # 子状态 1C：已到顶 + 已在最左 -> 从左往右完整扫描全部剧情卡带并截图留档，扫完后进入首个未完成卡带
                cur_row = cv2.cvtColor(f[310:425, 100:1180], cv2.COLOR_BGR2GRAY)
                if not full_scan_done:
                    if last_scan_row is not None and self._row_similarity(cur_row, last_scan_row) >= 0.96:
                        full_scan_done = True
                        self.log(
                            f"[卡带顺序测试] 完整扫描结束！已完成={sorted(set(completed_chapters))} | 未完成={sorted(set(unfinished_chapters))} | 首个未完成=第 {first_unfinished_chapter} 章"
                        )
                        self._save_progress(
                            completed_chapters,
                            unfinished_chapters,
                            first_unfinished_chapter,
                            "已完成全剧情卡带扫描与截图留档",
                            page_records,
                        )
                        if first_unfinished_chapter is None:
                            self.log("[卡带顺序测试] 所有剧情游戏卡带均已完成困难挑战！")
                            return
                        # 完整盘点完成后，重新滚回最左端，按从左往右精准进入首个未完成卡带
                        self.log(f"[卡带顺序测试] 正在滚回最左侧，准备进入首个未完成卡带（第 {first_unfinished_chapter} 章）...")
                        at_left_confirmed = False
                        prev_left_row = None
                        left_drag_tries = 0
                        last_scan_row = None
                        continue

                    last_scan_row = cur_row
                    scan_page += 1
                    visible_xs = self._detect_visible_story_cards(f)
                    self.log(f"[视觉确认:完整扫描第 {scan_page} 屏] 动态定位到 {len(visible_xs)} 张完整卡带，严格从左往右检查...")

                    # 先对本屏全部可见卡带读取 OCR 编号，利用“严格公差为 1 连续整数”多数投票精确推导整屏章节号，彻底消灭乱跳与 >20 编号！
                    raw_nums: List[Optional[int]] = [self._read_slot_chapter_num(f, sx) for sx in visible_xs]
                    base_votes: Dict[int, int] = {}
                    for i_s, n_val in enumerate(raw_nums):
                        if n_val is not None:
                            b_cand = n_val - i_s
                            if 1 <= b_cand <= 20:
                                base_votes[b_cand] = base_votes.get(b_cand, 0) + 1
                    if base_votes:
                        best_base = max(base_votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                    elif scan_page == 1:
                        best_base = 1
                    else:
                        max_seen = max(completed_chapters + unfinished_chapters, default=0)
                        best_base = max(1, min(15, max_seen - 1))

                    re_align_top = False
                    slot_results: List[Dict[str, object]] = []
                    seen_chapter_20 = False
                    for slot_idx, sx in enumerate(visible_xs, 1):
                        if self.is_stopped():
                            return
                        live_f = self.grab_frame_720()
                        if live_f is not None and not self.detect_collection_at_top(live_f):
                            self.log("[实时顶部守护] 扫描中途检测到画面被向下滚动，中止本轮扫描并立即滚回最顶部！")
                            re_align_top = True
                            break

                        has_badge, sc = self._check_slot_has_hard_badge(f, sx)
                        chap_num = best_base + (slot_idx - 1)
                        if chap_num > 20:
                            continue
                        if chap_num == 20:
                            seen_chapter_20 = True
                        is_done = not has_badge
                        slot_results.append(
                            {
                                "slot_idx": slot_idx,
                                "slot_x": sx,
                                "chapter": chap_num,
                                "completed": is_done,
                                "badge_score": round(sc, 4),
                            }
                        )
                        if is_done:
                            if chap_num not in completed_chapters and chap_num not in unfinished_chapters:
                                completed_chapters.append(chap_num)
                            self.log(f"[卡带顺序测试]   ✓ 第 {chap_num} 章 (x={sx}) 已完成困难 (标签分={sc*100:.1f}%)")
                        else:
                            if chap_num not in unfinished_chapters:
                                unfinished_chapters.append(chap_num)
                            if chap_num in completed_chapters:
                                completed_chapters.remove(chap_num)
                            if first_unfinished_chapter is None or chap_num < first_unfinished_chapter:
                                first_unfinished_chapter = chap_num
                            self.log(f"[卡带顺序测试]   ○ 第 {chap_num} 章 (x={sx}) 未完成困难 (标签分={sc*100:.1f}%)")

                    if re_align_top:
                        last_scan_row = None
                        scan_page = max(0, scan_page - 1)
                        continue

                    # 每次落盘记录前先保存带标注的追踪截图！
                    snap_path = self._save_scan_snapshot(f, scan_page, slot_results, tag="full")
                    page_records.append({"page": scan_page, "screenshot": snap_path, "slots": slot_results})
                    self._save_progress(
                        completed_chapters,
                        unfinished_chapters,
                        first_unfinished_chapter,
                        f"已扫描并截图留档第 {scan_page} 屏",
                        page_records,
                    )
                    if snap_path:
                        self.log(f"[追踪截图已存] {os.path.basename(snap_path)}")

                    if seen_chapter_20 or scan_page >= 6:
                        full_scan_done = True
                        self.log(
                            f"[卡带顺序测试] 全 20 章扫描完成！已完成={sorted(set(completed_chapters))} | 未完成={sorted(set(unfinished_chapters))} | 首个未完成=第 {first_unfinished_chapter} 章"
                        )
                        self._save_progress(
                            completed_chapters,
                            unfinished_chapters,
                            first_unfinished_chapter,
                            "已完成全 20 章剧情卡带扫描与截图留档",
                            page_records,
                        )
                        if first_unfinished_chapter is None:
                            self.log("[卡带顺序测试] 全部 20 章剧情游戏卡带均已完成困难挑战！")
                            return
                        self.log(f"[卡带顺序测试] 正在滚回最左侧，准备进入首个未完成卡带（第 {first_unfinished_chapter} 章）...")
                        at_left_confirmed = False
                        prev_left_row = None
                        left_drag_tries = 0
                        last_scan_row = None
                        continue

                    self.log(f"[卡带顺序测试] 第 {scan_page} 屏记录完成，平滑向左拖拽继续扫描后续卡带...")
                    self.drag_720(1080, _STORY_ROW_CENTER_Y, 260, _STORY_ROW_CENTER_Y, 0.52)
                    if not self._sleep(0.85):
                        return
                    continue

                # ---------- 阶段 2（完整盘点已完成）：精确核对章节号，双向定位到 first_unfinished_chapter 再点击 ----------
                re_align_top = False
                visible_xs = self._detect_visible_story_cards(f)
                raw_nums_2: List[Optional[int]] = [self._read_slot_chapter_num(f, sx) for sx in visible_xs]
                votes_2: Dict[int, int] = {}
                for i_s, n_val in enumerate(raw_nums_2):
                    if n_val is not None:
                        b_cand = n_val - i_s
                        if 1 <= b_cand <= 20:
                            votes_2[b_cand] = votes_2.get(b_cand, 0) + 1

                if votes_2:
                    base_2 = max(votes_2.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                else:
                    is_p1_now, _, _ = self.detect_pack01_at_left(f)
                    base_2 = 1 if is_p1_now else 0

                target_ch = first_unfinished_chapter or 1
                if base_2 > 0:
                    min_ch = base_2
                    max_ch = base_2 + len(visible_xs) - 1
                    if target_ch < min_ch:
                        self.log(f"[精准定位] 当前屏为第 {min_ch}~{max_ch} 章，目标为第 {target_ch} 章 -> 继续向右拖拽回拉...")
                        self.drag_720(220, _STORY_ROW_CENTER_Y, 1080, _STORY_ROW_CENTER_Y, 0.48)
                        if not self._sleep(0.8):
                            return
                        continue
                    if target_ch > max_ch:
                        self.log(f"[精准定位] 当前屏为第 {min_ch}~{max_ch} 章，目标为第 {target_ch} 章 -> 继续向左拖拽翻页...")
                        self.drag_720(1080, _STORY_ROW_CENTER_Y, 260, _STORY_ROW_CENTER_Y, 0.52)
                        if not self._sleep(0.85):
                            return
                        continue

                for slot_idx, sx in enumerate(visible_xs, 1):
                    if self.is_stopped():
                        return
                    chap_num = (base_2 + slot_idx - 1) if base_2 > 0 else (self._read_slot_chapter_num(f, sx) or 0)
                    if chap_num != target_ch:
                        continue
                    has_badge, sc = self._check_slot_has_hard_badge(f, sx)
                    check_f = self.grab_frame_720()
                    if check_f is not None and not self.detect_collection_at_top(check_f):
                        self.log("[实时顶部守护] 点击前复检发现画面已偏离顶部，取消点击并立即滚回最顶部！")
                        re_align_top = True
                        break
                    snap_enter = self._save_scan_snapshot(
                        f,
                        0,
                        [{"slot_idx": slot_idx, "slot_x": sx, "chapter": chap_num, "completed": not has_badge, "badge_score": sc}],
                        tag="enter",
                    )
                    self.log(
                        f"[卡带顺序测试] >>> 精准核对并进入首个未完成卡带：第 {chap_num} 章 (x={sx}, 标签分={sc*100:.1f}%) | 截图={os.path.basename(snap_enter)}"
                    )
                    self.click_720(sx, _STORY_ROW_CENTER_Y)
                    self._sleep(0.8)
                    return
                if re_align_top:
                    continue
                self.drag_720(220, _STORY_ROW_CENTER_Y, 1080, _STORY_ROW_CENTER_Y, 0.48)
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


def step_select_next_hard_card(
    project_root: str,
    frame_720: np.ndarray,
    click_720: Callable[[int, int], None],
    drag_720: Callable[[int, int, int, int, float], None],
    scroll_720: Callable[[int, int, int], None],
    log: Callable[[str], None],
) -> str:
    """在【游戏卡珍藏集】界面执行自适应单步智能选章（彻底免疫后台滚屏失效与误滚动偏移）。

    核心原理：
    1. 实时扫描【剧情游戏卡】标题的真实 Y 坐标 title_y（无论当前在最顶部还是被滚偏了任意距离）；
    2. 仅当【剧情游戏卡】整行已完全滚出屏幕不可见时，才向上滚回找回它；
    3. 一旦定位到 title_y，立即在其正下方用【+】号锚点动态找出当前屏全部完整卡带的真实 (cx, cy)，
       严格按从左往右（X 从小到大）扫描，命中首个带【[II] 可进行困难难度】标签的卡带直接精准点击进入！
    """
    helper = CollectionOrderTester(
        project_root=project_root,
        grab_frame_720=lambda: frame_720,
        click_720=click_720,
        drag_720=drag_720,
        scroll_720=scroll_720,
        is_stopped=lambda: False,
        log=log,
    )

    # 1. 实时动态查找第 2 行【剧情游戏卡 20/20】标题的真实 Y 坐标
    # 注意：第 1 行【店长游戏卡 3/3】副标题含“主线剧情游戏卡”，必须严格排除“店长/主线/3/3”且要求 y >= 150！
    boxes = helper.ocr.detect_texts(frame_720, roi=[60, 145, 360, 420])
    title_y: Optional[int] = None
    for b in boxes:
        t = b.text
        if any(ex in t for ex in ("店长", "店長", "主线", "主線", "3/3", "角色", "战斗玩法")):
            continue
        if ("20/20" in t) or ("过往" in t) or ("過往" in t) or ("剧情游戏卡" in t) or ("劇情遊戲卡" in t):
            title_y = b.center[1]
            break

    # 只有当【剧情游戏卡】整行已经完全滚出可视区时，才向上滚回
    if title_y is None or title_y < 145 or title_y > 540:
        log("[珍藏集选章] 未在可视区找到【剧情游戏卡】行，向上滚回顶部寻找...")
        scroll_720(640, 420, 12)
        time.sleep(0.25)
        drag_720(640, 230, 640, 650, 0.45)
        return "scroll_top"

    # 2. 在 title_y 正下方动态定位所有完整卡带的 (cx, cy)（严格从左往右）
    cards: List[Tuple[int, int]] = []
    if helper._tpl_plus is not None:
        y1 = max(0, title_y + 15)
        y2 = min(720, title_y + 90)
        roi_p = cv2.cvtColor(frame_720[y1:y2, 0:1280], cv2.COLOR_BGR2GRAY)
        if roi_p.shape[0] >= helper._tpl_plus.shape[0] and roi_p.shape[1] >= helper._tpl_plus.shape[1]:
            res = cv2.matchTemplate(roi_p, helper._tpl_plus, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= 0.72)
            pts = sorted([(int(x), int(y), float(res[y, x])) for y, x in zip(ys, xs)], key=lambda item: -item[2])
            kept: List[Tuple[int, int, float]] = []
            for x, y, sc in pts:
                if all(abs(x - kx) > 130 for kx, _, _ in kept):
                    kept.append((x, y, sc))
            kept.sort(key=lambda item: item[0])
            tw = helper._tpl_plus.shape[1]
            for px, py, _ in kept:
                cx = px + tw // 2 - 57
                cy = y1 + py + 32
                if 90 <= cx <= 1185:
                    cards.append((cx, cy))

    if not cards:
        cards = [(sx, title_y + 65) for sx in _STORY_ROW_SLOTS_X]

    # 3. 严格从左往右检查每张卡带正下方的【可进行困难难度】红白标签
    for idx_c, (cx, cy) in enumerate(cards, 1):
        if helper._tpl_badge is None:
            continue
        by1 = max(0, min(719, cy + 56))
        by2 = min(720, cy + 114)
        bx1 = max(0, cx - 95)
        bx2 = min(1280, cx + 95)
        if (by2 - by1) < helper._tpl_badge.shape[0] or (bx2 - bx1) < helper._tpl_badge.shape[1]:
            continue
        b_roi = cv2.cvtColor(frame_720[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
        _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(b_roi, helper._tpl_badge, cv2.TM_CCOEFF_NORMED))
        if sc >= 0.72:
            log(
                f"[珍藏集选章] 锁定【剧情游戏卡】(y={title_y}) 从左往右第 {idx_c} 张未完成卡带 (cx={cx}, cy={cy}, 标签分={sc*100:.0f}%) -> 点击进入！"
            )
            click_720(cx, cy)
            return f"enter_slot_{idx_c}"

    # 4. 本屏全部已完成 -> 在当前真实行高 row_y 上防误触平滑向左拖拽翻出右侧新卡带
    row_y = cards[0][1] if cards else (title_y + 65)
    log(f"[珍藏集选章] 本屏 {len(cards)} 张剧情卡带均已完成困难，在 y={row_y} 平滑向左拖拽翻出后续卡带...")
    drag_720(1080, row_y, 260, row_y, 0.52)
    return "swipe_left"
