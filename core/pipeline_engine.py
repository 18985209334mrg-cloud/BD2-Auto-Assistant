"""MAA 风格声明式 JSON Pipeline 执行引擎（支持 OpenCV 模板匹配 + 本地离线 OCR 自动找字 + 黑边自适应 + 自学习锚点）。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.ocr_engine import OcrTextBox, get_ocr_engine
from core.recognizer import MatchHit, TemplateRecognizer


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


@dataclass
class NodeEval:
    node_id: str
    name: str
    color: str
    score: float
    passed: bool
    hits: List[MatchHit]
    action_type: str
    action_target_720: Optional[Tuple[int, int]]
    action_key: Optional[str]
    optional_flag: Optional[str]
    post_delay_ms: int
    desc: str
    match_source: str = "template"  # template | ocr | multiscale
    ocr_text: str = ""
    drag_to_720: Optional[Tuple[int, int]] = None
    drag_duration_ms: int = 480


@dataclass
class PipelineEvalResult:
    matched_node: Optional[NodeEval]
    all_nodes: List[NodeEval]
    ocr_ran: bool = False
    ocr_box_count: int = 0


def discover_pipelines(pipeline_dir: str) -> List[Tuple[str, str, str]]:
    """自动扫描 pipeline/*.json，返回 [(文件名, 任务名称, 完整路径), ...]。"""
    results: List[Tuple[str, str, str]] = []
    if not os.path.isdir(pipeline_dir):
        return results
    for fname in sorted(os.listdir(pipeline_dir)):
        if not fname.lower().endswith(".json"):
            continue
        fpath = os.path.join(pipeline_dir, fname)
        display = fname
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                meta = json.load(f).get("meta", {})
                if meta.get("name"):
                    display = f"{meta['name']} ({fname})"
        except Exception:
            pass
        results.append((fname, display, fpath))
    return results


class PipelineEngine:
    """加载 pipeline/*.json，按优先级评估所有节点（模板优先 + 离线 OCR 自动兜底 + 多尺度自学习）。"""

    def __init__(self, pipeline_path: str, template_dir: str) -> None:
        self.pipeline_path = pipeline_path
        with open(pipeline_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        ref = self.config.get("meta", {}).get("reference_resolution", [1280, 720])
        self.ref_w, self.ref_h = int(ref[0]), int(ref[1])
        self.recognizer = TemplateRecognizer(template_dir=template_dir, ref_size=(self.ref_w, self.ref_h))
        self.ocr = get_ocr_engine()

        self._last_ocr_ts: float = 0.0
        self._last_multiscale_ts: float = 0.0

        # 按 priority 降序排列
        self.nodes: List[Dict[str, Any]] = sorted(
            self.config.get("nodes", []),
            key=lambda n: n.get("priority", 0),
            reverse=True,
        )

    def _run_ocr_match(
        self,
        ocr_boxes: List[OcrTextBox],
        spec: Dict[str, Any],
    ) -> Optional[Tuple[MatchHit, str]]:
        keywords = [str(k) for k in spec.get("expected", [])]
        if not keywords:
            return None
        excludes = [str(k) for k in spec.get("exclude", [])]
        roi = spec.get("roi")
        min_score = float(spec.get("threshold", 0.60))
        use_regex = bool(spec.get("regex", False))

        box = self.ocr.match_keywords(
            ocr_boxes,
            keywords=keywords,
            roi=roi,
            min_score=min_score,
            use_regex=use_regex,
            exclude_keywords=excludes,
        )
        if box is None:
            return None

        roi_tuple = (
            (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            if isinstance(roi, list) and len(roi) == 4
            else (0, 0, self.ref_w, self.ref_h)
        )
        hit = MatchHit(
            score=box.score,
            box_720=box.box_720,
            roi_720=roi_tuple,
            passed=True,
        )
        return hit, box.text

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        threshold_offset: float = 0.0,
        disabled_nodes: Optional[set[str]] = None,
        content_rect: Optional[Tuple[int, int, int, int]] = None,
        enable_ocr: bool = True,
        ocr_min_interval: float = 0.45,
        learned_rois: Optional[Dict[str, List[int]]] = None,
        on_learn_roi: Optional[Callable[[str, Tuple[int, int, int, int]], None]] = None,
    ) -> PipelineEvalResult:
        """评估当前画面匹配到了哪个 Pipeline 节点。

        执行策略（兼顾高帧率与零手动适配）：
        1. 先基于校准有效区 content_rect 裁切黑边并归一化到 1280x720；
        2. 第一轮跑极速 OpenCV 模板匹配（<5ms，支持本机自学习锚点 learned_rois）；
        3. 若第一轮未命中（或存在纯 OCRMatch 节点）且满足 OCR 节流间隔，执行一次单帧共享全屏离线 OCR，
           按优先级补检 OCRMatch 与带 ocr_fallback 的节点，直接锁定文字框中心点击；
        4. 若仍未命中且间隔 >= 2.5s，对允许 multiscale_fallback 的纯图标节点执行全屏多尺度搜索并自动记忆锚点。
        """
        frame_720 = self.recognizer.normalize_frame(frame_bgr, content_rect=content_rect)
        evals: List[NodeEval] = []
        matched: Optional[NodeEval] = None
        disabled = disabled_nodes or set()
        learned = learned_rois or {}

        # 是否需要本帧提前执行全屏 OCR（若存在启用的纯 OCRMatch 节点）
        has_pure_ocr_node = any(
            (n["id"] not in disabled) and n.get("recognition", {}).get("type") == "OCRMatch"
            for n in self.nodes
        )

        ocr_boxes: Optional[List[OcrTextBox]] = None
        ocr_ran = False
        now = time.time()

        def _ensure_ocr() -> List[OcrTextBox]:
            nonlocal ocr_boxes, ocr_ran
            if ocr_boxes is not None:
                return ocr_boxes
            if not enable_ocr:
                ocr_boxes = []
                return ocr_boxes
            if (now - self._last_ocr_ts) < ocr_min_interval:
                ocr_boxes = []
                return ocr_boxes
            self._last_ocr_ts = now
            ocr_boxes = self.ocr.detect_texts(frame_720)
            ocr_ran = True
            return ocr_boxes

        if has_pure_ocr_node and enable_ocr:
            _ensure_ocr()

        # ---------- 第一轮：极速模板匹配 + 纯 OCRMatch ----------
        for node in self.nodes:
            nid = node["id"]
            is_disabled = nid in disabled
            rec = node["recognition"]
            rec_type = rec["type"]
            hits: List[MatchHit] = []
            match_source = "template"
            ocr_text = ""

            if is_disabled:
                passed = False
                score = 0.0
            elif rec_type == "OCRMatch":
                boxes = _ensure_ocr()
                res = self._run_ocr_match(boxes, rec)
                if res is not None:
                    hit, txt = res
                    hits.append(hit)
                    passed = True
                    score = hit.score
                    match_source = "ocr"
                    ocr_text = txt
                else:
                    passed = False
                    score = 0.0
            elif rec_type == "TemplateMatch":
                th = max(0.35, min(0.98, float(rec["threshold"]) + threshold_offset))
                roi_to_use = learned.get(nid, rec["roi"])
                hit = self.recognizer.match(
                    frame_720,
                    template_file=rec["template"],
                    roi=roi_to_use,
                    threshold=th,
                    mode=rec.get("mode", "gray"),
                )
                # 如果自学习锚点没中，再退回默认 ROI 试一次
                if not hit.passed and nid in learned and learned[nid] != rec["roi"]:
                    hit = self.recognizer.match(
                        frame_720,
                        template_file=rec["template"],
                        roi=rec["roi"],
                        threshold=th,
                        mode=rec.get("mode", "gray"),
                    )
                hits.append(hit)
                passed = hit.passed
                score = hit.score
            elif rec_type in ("TemplateMatchAll", "TemplateMatchAny"):
                default_mode = rec.get("mode", "gray")
                all_ok = True
                any_ok = False
                scores: List[float] = []
                for item in rec["items"]:
                    th = max(0.35, min(0.98, float(item["threshold"]) + threshold_offset))
                    hit = self.recognizer.match(
                        frame_720,
                        template_file=item["template"],
                        roi=item["roi"],
                        threshold=th,
                        mode=item.get("mode", default_mode),
                    )
                    hits.append(hit)
                    scores.append(hit.score)
                    if hit.passed:
                        any_ok = True
                    else:
                        all_ok = False
                if rec_type == "TemplateMatchAll":
                    passed = all_ok
                    score = min(scores) if scores else 0.0
                else:
                    passed = any_ok
                    score = max(scores) if scores else 0.0
            else:
                passed = False
                score = 0.0

            act = node["action"]
            act_type = act["type"]
            target_pt: Optional[Tuple[int, int]] = None
            drag_to_pt: Optional[Tuple[int, int]] = None
            drag_dur_ms: int = int(act.get("duration_ms", 480))
            act_key: Optional[str] = None
            opt_flag: Optional[str] = act.get("optional_flag")

            if act_type == "ClickMatch" and hits:
                idx = min(int(act.get("item_index", 0)), len(hits) - 1)
                bx1, by1, bx2, by2 = hits[idx].box_720
                ox, oy = act.get("offset", [0, 0])
                target_pt = ((bx1 + bx2) // 2 + int(ox), (by1 + by2) // 2 + int(oy))
            elif act_type == "ClickPoint":
                pt = act["point"]
                target_pt = (int(pt[0]), int(pt[1]))
            elif act_type == "Drag":
                p1 = act["from"]
                p2 = act["to"]
                target_pt = (int(p1[0]), int(p1[1]))
                drag_to_pt = (int(p2[0]), int(p2[1]))
            elif act_type == "KeyPress":
                act_key = str(act["key"])

            ev = NodeEval(
                node_id=nid,
                name=node["name"],
                color=node.get("color", "#38bdf8"),
                score=score,
                passed=passed,
                hits=hits,
                action_type=act_type,
                action_target_720=target_pt,
                action_key=act_key,
                optional_flag=opt_flag,
                post_delay_ms=int(node.get("post_delay", 600)),
                desc=node.get("desc", ""),
                match_source=match_source,
                ocr_text=ocr_text,
                drag_to_720=drag_to_pt,
                drag_duration_ms=drag_dur_ms,
            )
            evals.append(ev)
            if passed and matched is None:
                matched = ev

        # ---------- 第二轮：模板全未命中时，启动全屏离线 OCR 自动寻字兜底 ----------
        if matched is None and enable_ocr:
            has_ocr_fallback = any(
                (n["id"] not in disabled) and bool(n.get("ocr_fallback"))
                for n in self.nodes
            )
            if has_ocr_fallback:
                boxes = _ensure_ocr()
                if boxes:
                    for idx_n, node in enumerate(self.nodes):
                        nid = node["id"]
                        if nid in disabled:
                            continue
                        fb = node.get("ocr_fallback")
                        if not fb:
                            continue
                        res = self._run_ocr_match(boxes, fb)
                        if res is None:
                            continue
                        hit, txt = res
                        ev = evals[idx_n]
                        ev.passed = True
                        ev.score = hit.score
                        ev.hits = [hit]
                        ev.match_source = "ocr"
                        ev.ocr_text = txt
                        # 若动作是点击类且未要求固定坐标，直接点击 OCR 扫出的文字框中心
                        if ev.action_type in ("ClickMatch", "ClickPoint") and not fb.get("keep_point", False):
                            bx1, by1, bx2, by2 = hit.box_720
                            ox, oy = fb.get("offset", [0, 0])
                            ev.action_target_720 = ((bx1 + bx2) // 2 + int(ox), (by1 + by2) // 2 + int(oy))
                        matched = ev
                        break

        # ---------- 第三轮：纯图标节点全屏多尺度自学习兜底（低频 2.5s 一次） ----------
        if matched is None and (now - self._last_multiscale_ts) >= 2.5:
            ms_nodes = [
                (i, n) for i, n in enumerate(self.nodes)
                if (n["id"] not in disabled)
                and n.get("recognition", {}).get("type") == "TemplateMatch"
                and bool(n.get("recognition", {}).get("multiscale_fallback", False))
            ]
            if ms_nodes:
                self._last_multiscale_ts = now
                for idx_n, node in ms_nodes:
                    rec = node["recognition"]
                    th = max(0.72, min(0.96, float(rec["threshold"]) + 0.04))
                    ms_hit = self.recognizer.match_multiscale_full(
                        frame_720,
                        template_file=rec["template"],
                        threshold=th,
                    )
                    if ms_hit.passed:
                        ev = evals[idx_n]
                        ev.passed = True
                        ev.score = ms_hit.score
                        ev.hits = [ms_hit]
                        ev.match_source = "multiscale"
                        if ev.action_type in ("ClickMatch", "ClickPoint"):
                            bx1, by1, bx2, by2 = ms_hit.box_720
                            ox, oy = node["action"].get("offset", [0, 0])
                            ev.action_target_720 = ((bx1 + bx2) // 2 + int(ox), (by1 + by2) // 2 + int(oy))
                        if on_learn_roi is not None:
                            on_learn_roi(node["id"], ms_hit.box_720)
                        matched = ev
                        break

        return PipelineEvalResult(
            matched_node=matched,
            all_nodes=evals,
            ocr_ran=ocr_ran,
            ocr_box_count=len(ocr_boxes) if ocr_boxes is not None else 0,
        )

    def render_overlay(
        self,
        frame_bgr: np.ndarray,
        eval_res: PipelineEvalResult,
        preview_width: int = 640,
        content_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """在 1280x720 画面上绘制所有节点 ROI、命中框（模板/OCR/多尺度）与点击准星，缩放到预览尺寸（返回 RGB）。"""
        canvas = self.recognizer.normalize_frame(frame_bgr, content_rect=content_rect).copy()
        active_id = eval_res.matched_node.node_id if eval_res.matched_node else None

        for ev in eval_res.all_nodes:
            is_active = ev.node_id == active_id
            color = _hex_to_bgr(ev.color) if is_active else (105, 116, 130)
            thick = 3 if is_active else 1

            for idx, hit in enumerate(ev.hits):
                rx, ry, rw, rh = hit.roi_720
                # 全屏 ROI 不画外框，避免遮挡视野
                if not (rx == 0 and ry == 0 and rw == self.ref_w and rh == self.ref_h):
                    cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), color, thick)
                if is_active:
                    bx1, by1, bx2, by2 = hit.box_720
                    box_color = (0, 255, 255) if ev.match_source == "ocr" else (255, 255, 0)
                    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), box_color, 2)
                if idx == 0:
                    tag = "OCR" if ev.match_source == "ocr" else ("MS" if ev.match_source == "multiscale" else "")
                    prefix = f"[{tag}]" if tag else ""
                    label = f"{prefix}{ev.node_id[:10]} {ev.score*100:.0f}%"
                    tx = hit.box_720[0] if (rx == 0 and rw == self.ref_w) else rx
                    ty = max(16, (hit.box_720[1] if (rx == 0 and rw == self.ref_w) else ry) - 4)
                    cv2.rectangle(canvas, (tx, ty - 14), (min(self.ref_w, tx + 150), ty + 2), color, -1)
                    cv2.putText(
                        canvas,
                        label,
                        (tx + 3, ty - 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (15, 23, 42) if is_active else (245, 248, 252),
                        1,
                        cv2.LINE_AA,
                    )

        # 绘制当前命中动作的红准星或按键徽标
        if eval_res.matched_node is not None:
            m = eval_res.matched_node
            if m.action_target_720 is not None:
                cx, cy = m.action_target_720
                cv2.circle(canvas, (cx, cy), 14, (0, 0, 255), 3)
                cv2.line(canvas, (cx - 22, cy), (cx + 22, cy), (0, 0, 255), 2)
                cv2.line(canvas, (cx, cy - 22), (cx, cy + 22), (0, 0, 255), 2)
            elif m.action_key:
                cv2.rectangle(canvas, (520, 650), (760, 692), (34, 197, 94), -1)
                cv2.putText(
                    canvas,
                    f"PRESS KEY: {m.action_key}",
                    (545, 678),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (5, 46, 22),
                    2,
                    cv2.LINE_AA,
                )

        preview_h = int(self.ref_h * (preview_width / self.ref_w))
        resized = cv2.resize(canvas, (preview_width, preview_h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
