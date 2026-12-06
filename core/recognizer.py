"""OpenCV 高速视觉识别层（参考 MaaFramework 1280x720 归一化模板匹配 + 白色 UI 抗背景干扰掩码）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MatchHit:
    score: float
    box_720: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in 1280x720
    roi_720: Tuple[int, int, int, int]  # (x, y, w, h) in 1280x720
    passed: bool


def _to_white_ui_mask(bgr: np.ndarray) -> np.ndarray:
    """提取高亮度、低饱和度的白色 UI 文字/图标前景，屏蔽复杂多变的游戏地图背景。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 165), (180, 105, 255))
    return mask


def _to_edge_mag(gray: np.ndarray) -> np.ndarray:
    """提取 Sobel 梯度幅值图，对纯白雪地/亮色屋顶上的白色轮廓图标依然保持高识别度。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))


class TemplateRecognizer:
    """支持 gray / white_ui / edge / white_or_edge / robust_ui 多模式的 OpenCV 模板匹配器。"""

    def __init__(self, template_dir: str, ref_size: Tuple[int, int] = (1280, 720)) -> None:
        self.template_dir = template_dir
        self.ref_w, self.ref_h = ref_size
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _load_template(self, filename: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if filename in self._cache:
            return self._cache[filename]
        path = os.path.join(self.template_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺少模板文件: {path}")
        raw = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"无法解码模板图片: {path}")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        wmask = _to_white_ui_mask(bgr)
        edge = _to_edge_mag(gray)
        clahe_g = _CLAHE.apply(gray)
        self._cache[filename] = (bgr, gray, wmask, edge, clahe_g)
        return self._cache[filename]

    def normalize_frame(
        self,
        frame_bgr: np.ndarray,
        content_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """将原始窗口客户区画面裁切掉黑边（若有）后归一化到参考分辨率（默认 1280x720）。"""
        src = frame_bgr
        if content_rect is not None:
            cx, cy, cw, ch = content_rect
            h, w = frame_bgr.shape[:2]
            x1 = max(0, min(w - 1, cx))
            y1 = max(0, min(h - 1, cy))
            x2 = max(x1 + 1, min(w, cx + cw))
            y2 = max(y1 + 1, min(h, cy + ch))
            if (x2 - x1) >= 100 and (y2 - y1) >= 100 and (x1 != 0 or y1 != 0 or x2 != w or y2 != h):
                src = frame_bgr[y1:y2, x1:x2]

        h, w = src.shape[:2]
        if (w, h) == (self.ref_w, self.ref_h):
            return src
        interp = cv2.INTER_AREA if w > self.ref_w else cv2.INTER_LINEAR
        return cv2.resize(src, (self.ref_w, self.ref_h), interpolation=interp)

    def match_multiscale_full(
        self,
        frame_720: np.ndarray,
        template_file: str,
        threshold: float,
        scales: Tuple[float, ...] = (0.85, 0.92, 1.0, 1.08, 1.15),
    ) -> MatchHit:
        """全屏多尺度搜索兜底（适配不同显示器/UI 缩放导致局部 ROI 失配的纯图标按钮）。"""
        _, tpl_gray, _, _, _ = self._load_template(template_file)
        th0, tw0 = tpl_gray.shape[:2]
        frame_gray = cv2.cvtColor(frame_720, cv2.COLOR_BGR2GRAY)

        best_score = 0.0
        best_box = (0, 0, tw0, th0)

        for s in scales:
            tw = max(8, int(round(tw0 * s)))
            th = max(8, int(round(th0 * s)))
            if tw >= self.ref_w or th >= self.ref_h:
                continue
            resized_tpl = tpl_gray if abs(s - 1.0) < 1e-3 else cv2.resize(tpl_gray, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(frame_gray, resized_tpl, cv2.TM_CCOEFF_NORMED)
            _, max_v, _, (mx, my) = cv2.minMaxLoc(res)
            sc = float(max(0.0, min(1.0, max_v)))
            if sc > best_score:
                best_score = sc
                best_box = (mx, my, mx + tw, my + th)

        return MatchHit(
            score=best_score,
            box_720=best_box,
            roi_720=(0, 0, self.ref_w, self.ref_h),
            passed=best_score >= threshold,
        )

    def match(
        self,
        frame_720: np.ndarray,
        template_file: str,
        roi: List[int],
        threshold: float,
        mode: str = "gray",
    ) -> MatchHit:
        """在指定 ROI [x, y, w, h] 内执行 OpenCV 模板匹配。"""
        tpl_bgr, tpl_gray, tpl_wmask, tpl_edge, tpl_clahe = self._load_template(template_file)
        th, tw = tpl_gray.shape[:2]

        rx, ry, rw, rh = roi
        x1 = max(0, min(self.ref_w - 1, rx))
        y1 = max(0, min(self.ref_h - 1, ry))
        x2 = max(x1 + tw, min(self.ref_w, rx + rw))
        y2 = max(y1 + th, min(self.ref_h, ry + rh))
        if x2 - x1 < tw:
            x1 = max(0, x2 - tw)
        if y2 - y1 < th:
            y1 = max(0, y2 - th)

        roi_bgr = frame_720[y1:y2, x1:x2]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        # 纯黑/纯白/纯平无纹理区域（如室内大片黑色阴影、黑屏过场）直接判 0 分，
        # 彻底杜绝 OpenCV 5.x TM_CCOEFF_NORMED 在方差为 0 时返回 1.0 (100%) 误判！
        if float(roi_gray.std()) < 4.0:
            return MatchHit(
                score=0.0,
                box_720=(x1, y1, x1 + tw, y1 + th),
                roi_720=(rx, ry, rw, rh),
                passed=False,
            )

        if mode == "robust_ui":
            cands = []
            # 1. 标准灰度
            _, sg, _, lg = cv2.minMaxLoc(cv2.matchTemplate(roi_gray, tpl_gray, cv2.TM_CCOEFF_NORMED))
            cands.append((float(sg), lg))
            # 2. CLAHE 局部对比度均衡（抗全白雪地 / 过曝高亮）
            _, sc, _, lc = cv2.minMaxLoc(cv2.matchTemplate(_CLAHE.apply(roi_gray), tpl_clahe, cv2.TM_CCOEFF_NORMED))
            cands.append((float(sc), lc))
            # 3. Sobel 梯度边缘（抗背景色翻转）
            roi_edge = _to_edge_mag(roi_gray)
            if float(roi_edge.std()) >= 2.0:
                _, se, _, le = cv2.minMaxLoc(cv2.matchTemplate(roi_edge, tpl_edge, cv2.TM_CCOEFF_NORMED))
                cands.append((float(se), le))
            # 4. 蓝色通道（B 通道天生抑制全黄强光眩光）
            if float(roi_bgr[:, :, 0].std()) >= 3.0:
                _, sb, _, lb = cv2.minMaxLoc(cv2.matchTemplate(roi_bgr[:, :, 0], tpl_bgr[:, :, 0], cv2.TM_CCOEFF_NORMED))
                cands.append((float(sb), lb))

            best_s, (mx, my) = max(cands, key=lambda item: item[0])
            score = max(0.0, min(1.0, best_s))
            bx1 = x1 + mx
            by1 = y1 + my
            return MatchHit(
                score=score,
                box_720=(bx1, by1, bx1 + tw, by1 + th),
                roi_720=(rx, ry, rw, rh),
                passed=score >= threshold,
            )

        res_gray = cv2.matchTemplate(roi_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
        _, max_gray, _, loc_gray = cv2.minMaxLoc(res_gray)
        max_gray = float(max(0.0, min(1.0, max_gray)))

        if mode in ("white_ui", "white_or_edge"):
            roi_wmask = _to_white_ui_mask(roi_bgr)
            if np.count_nonzero(roi_wmask) < max(12, int(0.015 * tw * th)) or float(roi_wmask.std()) < 2.0:
                w_score = 0.0
                loc_w = loc_gray
            else:
                res_mask = cv2.matchTemplate(roi_wmask, tpl_wmask, cv2.TM_CCOEFF_NORMED)
                _, max_mask, _, loc_w = cv2.minMaxLoc(res_mask)
                max_mask = float(max(0.0, min(1.0, max_mask)))
                w_score = 0.70 * max_mask + 0.30 * max_gray

            if mode == "white_ui":
                score = w_score
                mx, my = loc_w
            else:
                # 融合 Sobel 梯度边缘分：暗图靠 white_ui，雪地白底靠 edge！
                roi_edge = _to_edge_mag(roi_gray)
                if float(roi_edge.std()) < 2.0:
                    max_edge, loc_e = 0.0, loc_gray
                else:
                    res_edge = cv2.matchTemplate(roi_edge, tpl_edge, cv2.TM_CCOEFF_NORMED)
                    _, max_edge, _, loc_e = cv2.minMaxLoc(res_edge)
                    max_edge = float(max(0.0, min(1.0, max_edge)))
                if max_edge > w_score:
                    score = max_edge
                    mx, my = loc_e
                else:
                    score = w_score
                    mx, my = loc_w
        elif mode == "edge":
            roi_edge = _to_edge_mag(roi_gray)
            if float(roi_edge.std()) < 2.0:
                score, mx, my = 0.0, 0, 0
            else:
                res_edge = cv2.matchTemplate(roi_edge, tpl_edge, cv2.TM_CCOEFF_NORMED)
                _, max_edge, _, loc_e = cv2.minMaxLoc(res_edge)
                score = float(max(0.0, min(1.0, max_edge)))
                mx, my = loc_e
        else:
            score = max_gray
            mx, my = loc_gray

        bx1 = x1 + mx
        by1 = y1 + my
        return MatchHit(
            score=score,
            box_720=(bx1, by1, bx1 + tw, by1 + th),
            roi_720=(rx, ry, rw, rh),
            passed=score >= threshold,
        )
