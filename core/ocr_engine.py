"""本地离线 OCR 文字识别引擎（基于 rapidocr-onnxruntime，纯 CPU 运行，无需联网）。

设计参考 MaaFramework / BetterGI：
- 懒加载单例，不拖慢界面启动速度；
- 支持按需单帧共享扫描结果，避免多个节点重复调用 OCR 浪费 CPU；
- 支持关键词列表 / 正则表达式匹配，自动返回文字框的 1280x720 坐标供直接点击。
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class OcrTextBox:
    text: str
    score: float
    box_720: Tuple[int, int, int, int]  # (x1, y1, x2, y2)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.box_720
        return (x1 + x2) // 2, (y1 + y2) // 2


class LocalOCREngine:
    """RapidOCR 线程安全懒加载封装。"""

    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()
        self._init_error: Optional[str] = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    def warmup(self) -> bool:
        """初始化 RapidOCR 模型（可在后台线程提前预热）。"""
        if self._ready:
            return True
        with self._lock:
            if self._ready:
                return True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                self._ready = True
                self._init_error = None
                return True
            except Exception as e:
                self._init_error = str(e)
                self._ready = False
                return False

    def detect_texts(
        self,
        frame_720: np.ndarray,
        roi: Optional[List[int]] = None,
    ) -> List[OcrTextBox]:
        """对整帧或指定 ROI [x, y, w, h] 执行离线文字识别，返回 1280x720 坐标系下的文字框列表。"""
        if not self.warmup() or self._engine is None:
            return []

        h, w = frame_720.shape[:2]
        ox, oy = 0, 0
        img = frame_720
        if roi is not None and len(roi) == 4:
            rx, ry, rw, rh = roi
            x1 = max(0, min(w - 1, int(rx)))
            y1 = max(0, min(h - 1, int(ry)))
            x2 = max(x1 + 1, min(w, int(rx + rw)))
            y2 = max(y1 + 1, min(h, int(ry + rh)))
            img = frame_720[y1:y2, x1:x2]
            ox, oy = x1, y1

        with self._lock:
            result, _ = self._engine(img)

        if not result:
            return []

        boxes: List[OcrTextBox] = []
        for item in result:
            try:
                pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
                if not text:
                    continue
                xs = [int(round(p[0])) + ox for p in pts]
                ys = [int(round(p[1])) + oy for p in pts]
                bx1, bx2 = max(0, min(xs)), min(w, max(xs))
                by1, by2 = max(0, min(ys)), min(h, max(ys))
                boxes.append(OcrTextBox(text=text, score=conf, box_720=(bx1, by1, bx2, by2)))
            except Exception:
                continue
        return boxes

    @staticmethod
    def match_keywords(
        boxes: List[OcrTextBox],
        keywords: List[str],
        roi: Optional[List[int]] = None,
        min_score: float = 0.60,
        use_regex: bool = False,
        exclude_keywords: Optional[List[str]] = None,
    ) -> Optional[OcrTextBox]:
        """在已识别的文字框中查找满足关键词（及可选 ROI 约束）的最佳命中项。"""
        excludes = exclude_keywords or []
        best: Optional[OcrTextBox] = None

        for box in boxes:
            if box.score < min_score:
                continue

            # 若配置了区域过滤，要求文字框中心落在 ROI 内
            if roi is not None and len(roi) == 4:
                rx, ry, rw, rh = roi
                cx, cy = box.center
                if not (rx <= cx <= rx + rw and ry <= cy <= ry + rh):
                    continue

            clean_text = box.text.replace(" ", "")
            if any(ex in clean_text for ex in excludes):
                continue

            hit = False
            for kw in keywords:
                if use_regex:
                    if re.search(kw, clean_text):
                        hit = True
                        break
                else:
                    if kw.replace(" ", "") in clean_text:
                        hit = True
                        break

            if hit:
                if best is None or box.score > best.score:
                    best = box

        return best


# 全局共享单例，避免重复占用内存
_GLOBAL_OCR = LocalOCREngine()


def get_ocr_engine() -> LocalOCREngine:
    return _GLOBAL_OCR
