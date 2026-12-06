"""棕色尘埃2 商业跑商套利引擎（基于真实 1280x720 全屏画面精确校准）。

核心能力：
1. read_gold: 读取商店/大厅右上角持有金币（兼容购买页与出售页位置）。
2. parse_price_list_page: 解析「价目表」弹窗 4 行商品的当前收购倍率、最高价日期与收购卡带，并落库 market_history.json。
3. inspect_shop_buy_stars: 扫描商店「购买」页 4 列商品名称与收藏星标（HSV 精准区分黄星/灰星），输出需点亮/点灭的清单。
4. inspect_shop_sell_page: 扫描商店「出售」页，一次性读取持有食物/食材库存数量与当前收购倍率（比翻背包快 10 倍）。
5. inspect_cook_grid: 扫描料理界面 8 列食谱网格，自动区分可制作（亮色）与材料不足（暗灰）格子。
6. export_html_report: 导出暗色可视化 HTML 跑商汇总报表（trade_data/report_YYYYMMDD.html）。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.ocr_engine import OcrTextBox, get_ocr_engine

# 商店 4 列网格参考 X 坐标（1280x720）
_SHOP_COL_NAME_X = (398, 620, 841, 1062)


@dataclass
class MarketQuote:
    name: str
    current_percent: int = 100
    current_price: int = 0
    current_pack: str = ""
    best_day: str = ""
    best_percent: int = 120
    best_pack: str = ""


@dataclass
class ShopStarItem:
    name: str
    name_box_720: Tuple[int, int, int, int]
    star_center_720: Tuple[int, int]
    is_yellow: bool
    is_target: bool
    sold_out: bool = False

    @property
    def needs_toggle(self) -> bool:
        """目标食材若是灰星需点亮；非目标若是黄星需点灭。"""
        return self.is_target != self.is_yellow


@dataclass
class SellInventoryItem:
    name: str
    quantity: int
    percent: int
    box_720: Tuple[int, int, int, int]


@dataclass
class CookSlot:
    row: int
    col: int
    center_720: Tuple[int, int]
    craftable: bool
    mean_v: float


@dataclass
class TradeSessionSummary:
    date: str = ""
    started_at: str = ""
    finished_at: str = ""
    gold_start: Optional[int] = None
    gold_end: Optional[int] = None
    quotes_scanned: int = 0
    max_price_items: List[Dict[str, Any]] = field(default_factory=list)
    inventory_snapshot: Dict[str, int] = field(default_factory=dict)
    bought_shops: List[str] = field(default_factory=list)
    cooked_items: List[Dict[str, Any]] = field(default_factory=list)
    sold_items: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def gold_delta(self) -> Optional[int]:
        if self.gold_start is not None and self.gold_end is not None:
            return self.gold_end - self.gold_start
        return None


class TradeArbitrageEngine:
    """跑商视觉解析、行情持久化、收藏星标判定、库存统计与汇总报表生成器。"""

    def __init__(self, project_root: str) -> None:
        self.project_root = project_root
        self.recipe_path = os.path.join(project_root, "data", "trade_recipes.json")
        self.data_dir = os.path.join(project_root, "trade_data")
        os.makedirs(self.data_dir, exist_ok=True)
        self.market_db_path = os.path.join(self.data_dir, "market_history.json")

        self.ocr = get_ocr_engine()
        self.config: Dict[str, Any] = self._load_recipes()
        self.market_db: Dict[str, Any] = self._load_market_db()
        self.session = self.new_session()

    def _load_recipes(self) -> Dict[str, Any]:
        if os.path.exists(self.recipe_path):
            try:
                with open(self.recipe_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"sell_min_percent": 120, "target_ingredients": [], "high_profit_recipes": []}

    def _load_market_db(self) -> Dict[str, Any]:
        if os.path.exists(self.market_db_path):
            try:
                with open(self.market_db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {"days": {}}

    def save_market_db(self) -> None:
        with open(self.market_db_path, "w", encoding="utf-8") as f:
            json.dump(self.market_db, f, ensure_ascii=False, indent=2)

    def new_session(self) -> TradeSessionSummary:
        now = datetime.now()
        self.session = TradeSessionSummary(
            date=now.strftime("%Y-%m-%d"),
            started_at=now.strftime("%Y-%m-%d %H:%M:%S"),
        )
        return self.session

    @property
    def target_ingredients(self) -> set[str]:
        return {str(x).strip() for x in self.config.get("target_ingredients", [])}

    @property
    def recipe_names(self) -> set[str]:
        return {str(r.get("name", "")).strip() for r in self.config.get("high_profit_recipes", [])}

    @property
    def sell_min_percent(self) -> int:
        return int(self.config.get("sell_min_percent", 120))

    # ---------------- 阶段 1：右上角金币读取 ----------------
    def read_gold(self, frame_720: np.ndarray) -> Optional[int]:
        """OCR 读取商店右上角持有金币数（覆盖购买页 1120..1193 与出售页 1068..1142）。"""
        boxes = self.ocr.detect_texts(frame_720, roi=[1040, 18, 210, 46])
        best_val: Optional[int] = None
        for b in boxes:
            digits = re.sub(r"[^0-9]", "", b.text)
            if len(digits) >= 4:
                val = int(digits)
                if best_val is None or val > best_val:
                    best_val = val
        if best_val is not None:
            if self.session.gold_start is None:
                self.session.gold_start = best_val
            self.session.gold_end = best_val
        return best_val

    # ---------------- 阶段 2：价目表弹窗行情解析 ----------------
    def parse_price_list_page(self, frame_720: np.ndarray) -> List[MarketQuote]:
        """精确解析全屏 1280x720「价目表」弹窗单页 4 行商品数据。"""
        boxes = self.ocr.detect_texts(frame_720, roi=[450, 232, 550, 315])
        if not boxes:
            return []

        # 按 Y 坐标划分为 4 个商品行（每行高度约 72px，起点 y=238）
        rows: List[List[OcrTextBox]] = [[] for _ in range(4)]
        for b in boxes:
            ridx = int((b.center[1] - 235) // 75)
            if 0 <= ridx < 4:
                rows[ridx].append(b)

        quotes: List[MarketQuote] = []
        for row in rows:
            if not row:
                continue
            row_sorted = sorted(row, key=lambda b: b.center[0])
            name = ""
            cur_pct = 100
            best_pct = 120
            best_day = ""
            pack_parts: List[str] = []

            for b in row_sorted:
                t = b.text.strip()
                cx = b.center[0]
                if 485 <= cx <= 665 and not name and not re.fullmatch(r"[\d,\.]+", t):
                    name = t
                pct_m = re.search(r"(\d{2,3})\s*%", t)
                if pct_m:
                    val = int(pct_m.group(1))
                    if 70 <= val <= 150:
                        if val > cur_pct:
                            cur_pct = val
                day_m = re.search(r"每月\s*\d+\s*日", t)
                if day_m:
                    best_day = day_m.group(0).replace(" ", "")
                if cx >= 900:
                    pack_parts.append(t)

            if name:
                pack_str = " ".join(pack_parts).replace("圆情", "剧情").replace("剧倩", "剧情")
                quotes.append(
                    MarketQuote(
                        name=name,
                        current_percent=cur_pct,
                        current_pack=pack_str,
                        best_day=best_day,
                        best_percent=best_pct,
                    )
                )

        if quotes:
            day_key = datetime.now().strftime("%Y-%m-%d")
            day_bucket = self.market_db.setdefault("days", {}).setdefault(day_key, {})
            for q in quotes:
                day_bucket[q.name] = asdict(q)
                if q.current_percent >= self.sell_min_percent:
                    if not any(x["name"] == q.name for x in self.session.max_price_items):
                        self.session.max_price_items.append(asdict(q))
            self.session.quotes_scanned = len(day_bucket)
            self.save_market_db()
        return quotes

    # ---------------- 阶段 3：商店购买页收藏星标识别 ----------------
    def inspect_shop_buy_stars(self, frame_720: np.ndarray) -> List[ShopStarItem]:
        """扫描全屏商店「购买」页 4 列商品名称与收藏星标（HSV 精准区分黄星/灰星）。"""
        boxes = self.ocr.detect_texts(frame_720, roi=[320, 88, 860, 520])
        items: List[ShopStarItem] = []
        targets = self.target_ingredients

        for b in boxes:
            clean = b.text.strip()
            bx1, by1, bx2, by2 = b.box_720
            # 只保留落在 4 列商品名称起始 X 附近的文字（排除价格/折扣/分类标签）
            if not any(abs(bx1 - col_x) <= 22 for col_x in _SHOP_COL_NAME_X):
                continue
            if (
                not clean
                or clean in ("材料", "升星", "食物", "装备", "普通", "售罄")
                or "%" in clean
                or re.fullmatch(r"[\d,\.xX]+", clean)
            ):
                continue

            # 常见 OCR 错别字纠偏
            clean = clean.replace("天鼠神药", "天赋神药").replace("大赋神药", "天赋神药")

            # 收藏星星位于商品名称正左侧约 21px
            sx = max(8, bx1 - 21)
            sy = (by1 + by2) // 2
            patch = frame_720[max(0, sy - 9) : min(720, sy + 9), max(0, sx - 9) : min(1280, sx + 9)]
            is_yellow = False
            if patch.size > 0:
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                ymask = cv2.inRange(hsv, (14, 90, 120), (42, 255, 255))
                is_yellow = (float(np.count_nonzero(ymask)) / float(ymask.size)) >= 0.14

            is_target = any(t == clean or (len(t) >= 2 and t in clean) for t in targets)
            items.append(
                ShopStarItem(
                    name=clean,
                    name_box_720=b.box_720,
                    star_center_720=(sx, sy),
                    is_yellow=is_yellow,
                    is_target=is_target,
                )
            )
        return items

    # ---------------- 阶段 1/5：出售页直接盘点食物/食材库存与倍率 ----------------
    def inspect_shop_sell_page(self, frame_720: np.ndarray) -> List[SellInventoryItem]:
        """直接从商店「出售」页读取食物/料理食材的持有数量与当前收购倍率，并更新 session.inventory_snapshot。"""
        boxes = self.ocr.detect_texts(frame_720, roi=[315, 95, 860, 535])
        name_boxes: List[OcrTextBox] = []
        for b in boxes:
            t = b.text.strip()
            bx1 = b.box_720[0]
            if not any(abs(bx1 - col_x) <= 22 for col_x in _SHOP_COL_NAME_X):
                continue
            if (
                not t
                or t in ("食物", "材料", "装备")
                or "%" in t
                or re.fullmatch(r"[\d,\.\-＞>]+", t)
            ):
                continue
            name_boxes.append(b)

        results: List[SellInventoryItem] = []
        for nb in name_boxes:
            nx1, ny1, nx2, ny2 = nb.box_720
            # 该商品的倍率在名称左侧 [-75..-10], 同行; 持有数量在名称左下方 [-65..-5, +25..+62]
            pct = 100
            qty = 0
            for b in boxes:
                cx, cy = b.center
                t = b.text.strip()
                if (nx1 - 85) <= cx <= (nx1 - 4) and abs(cy - ((ny1 + ny2) // 2)) <= 16:
                    m = re.search(r"(\d{2,3})\s*%", t)
                    if m:
                        pct = int(m.group(1))
                elif (nx1 - 75) <= cx <= (nx1 - 2) and (ny1 + 22) <= cy <= (ny1 + 65):
                    digits = re.sub(r"[^0-9]", "", t)
                    if digits:
                        qty = int(digits)

            name = nb.text.strip()
            results.append(SellInventoryItem(name=name, quantity=qty, percent=pct, box_720=nb.box_720))
            if qty > 0:
                self.session.inventory_snapshot[name] = qty
        return results

    # ---------------- 阶段 4：料理网格可制作状态扫描 ----------------
    def inspect_cook_grid(self, frame_720: np.ndarray) -> List[CookSlot]:
        """扫描全屏料理界面的 8 列食谱网格，通过中心亮度自动区分可制作（亮色）与材料不足（暗灰）。"""
        slots: List[CookSlot] = []
        hsv_full = cv2.cvtColor(frame_720, cv2.COLOR_BGR2HSV)
        x0, y0, step = 532, 128, 82
        for r in range(4):
            for c in range(8):
                cx = x0 + c * step
                cy = y0 + r * step
                patch = hsv_full[cy - 22 : cy + 22, cx - 22 : cx + 22]
                if patch.size == 0:
                    continue
                mean_v = float(patch[:, :, 2].mean())
                # 空白背景 mean_v < 35；暗灰缺材料格子 45~98；亮色可制作格子 >= 108
                if mean_v < 38.0:
                    continue
                slots.append(CookSlot(row=r, col=c, center_720=(cx, cy), craftable=(mean_v >= 108.0), mean_v=mean_v))
        return slots

    # ---------------- 阶段 6：生成可视化 HTML 汇总报表 ----------------
    def export_html_report(self) -> str:
        """导出本次跑商套利汇总报表到 trade_data/report_YYYYMMDD.html。"""
        self.session.finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        day_str = datetime.now().strftime("%Y%m%d")
        out_path = os.path.join(self.data_dir, f"report_{day_str}.html")

        delta = self.session.gold_delta
        delta_txt = f"{delta:+,}" if delta is not None else "暂无对比"
        gold_s = f"{self.session.gold_start:,}" if self.session.gold_start is not None else "-"
        gold_e = f"{self.session.gold_end:,}" if self.session.gold_end is not None else "-"

        max_rows = "".join(
            f"<tr><td>{x['name']}</td><td>{x['current_percent']}%</td><td>{x.get('current_pack', '-')}</td><td>{x.get('best_day', '-')}</td></tr>"
            for x in self.session.max_price_items
        ) or "<tr><td colspan='4'>今日暂未扫描到达到高价阈值的商品（继续囤货等待高价日）</td></tr>"

        inv_rows = "".join(
            f"<tr><td>{k}</td><td>{v:,}</td></tr>"
            for k, v in sorted(self.session.inventory_snapshot.items(), key=lambda kv: kv[1], reverse=True)
        ) or "<tr><td colspan='2'>暂未扫描库存</td></tr>"

        cook_rows = "".join(
            f"<tr><td>{x['name']}</td><td>+{x.get('made', 0)}</td><td>{x.get('total', '-')}</td></tr>"
            for x in self.session.cooked_items
        ) or "<tr><td colspan='3'>本次未制作料理</td></tr>"

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>BD2 跑商收益汇总报表 - {self.session.date}</title>
<style>
  body {{ font-family: "Microsoft YaHei UI", sans-serif; background: #0d131f; color: #e2e8f0; margin: 24px; }}
  .card {{ background: #162033; border: 1px solid #24344d; border-radius: 10px; padding: 16px 20px; margin-bottom: 16px; }}
  h1, h2 {{ color: #38bdf8; margin-top: 0; }}
  .kpi {{ display: flex; gap: 20px; flex-wrap: wrap; }}
  .kpi div {{ background: #0f172a; padding: 12px 18px; border-radius: 8px; min-width: 160px; }}
  .kpi .val {{ font-size: 22px; font-weight: bold; color: #4ade80; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid #24344d; padding: 8px 10px; text-align: left; }}
  th {{ color: #94a3b8; }}
</style>
</head>
<body>
  <h1>BD2 Auto Assistant · 跑商汇总报表（{self.session.date}）</h1>
  <div class="card kpi">
    <div><div>开始金币</div><div class="val">{gold_s}</div></div>
    <div><div>结束金币</div><div class="val">{gold_e}</div></div>
    <div><div>净收益变动</div><div class="val">{delta_txt}</div></div>
    <div><div>已扫描行情数</div><div class="val">{self.session.quotes_scanned}</div></div>
    <div><div>已盘点库存项</div><div class="val">{len(self.session.inventory_snapshot)}</div></div>
  </div>
  <div class="card">
    <h2>今日高价收购清单（≥ {self.sell_min_percent}%）</h2>
    <table><tr><th>商品名称</th><th>当前倍率</th><th>收购卡带</th><th>每月最高日</th></tr>{max_rows}</table>
  </div>
  <div class="card">
    <h2>本次高利料理制作记录</h2>
    <table><tr><th>料理名称</th><th>新增份数</th><th>当前持有</th></tr>{cook_rows}</table>
  </div>
  <div class="card">
    <h2>食物与食材库存盘点快照</h2>
    <table><tr><th>物品名称</th><th>持有数量</th></tr>{inv_rows}</table>
  </div>
</body>
</html>
"""
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        return out_path


class TradeAutoRunner:
    """纯原创全自动跑商执行器：自动识别当前页面并按阶段串联执行采购、扫行情、料理制作与高价售卖。"""

    def __init__(
        self,
        engine: TradeArbitrageEngine,
        grab_frame_720: Callable[[], Optional[np.ndarray]],
        click_720: Callable[[int, int], None],
        scroll_720: Callable[[int, int, int], None],
        is_stopped: Callable[[], bool],
        log: Callable[[str], None],
    ) -> None:
        self.engine = engine
        self.grab_frame_720 = grab_frame_720
        self.click_720 = click_720
        self.scroll_720 = scroll_720
        self.is_stopped = is_stopped
        self.log = log

    def _sleep(self, sec: float) -> bool:
        """可中断休眠，返回 False 表示用户已请求停止。"""
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            if self.is_stopped():
                return False
            time.sleep(0.05)
        return not self.is_stopped()

    def _click_ocr_btn(
        self,
        keywords: List[str],
        roi: Optional[List[int]] = None,
        exclude: Optional[List[str]] = None,
        min_score: float = 0.65,
    ) -> Optional[str]:
        f = self.grab_frame_720()
        if f is None:
            return None
        boxes = self.engine.ocr.detect_texts(f, roi=roi)
        hit = self.engine.ocr.match_keywords(
            boxes, keywords=keywords, min_score=min_score, exclude_keywords=exclude
        )
        if hit is None:
            return None
        cx, cy = hit.center
        self.click_720(cx, cy)
        return hit.text

    def run_auto_detect(self) -> str:
        """自动判断当前游戏页面（购买/出售/价目表/料理）并执行对应全自动跑商流程，最后导出 HTML 日报。"""
        f = self.grab_frame_720()
        if f is None:
            self.log("[自动跑商] 未获取到游戏画面，请确保游戏窗口未最小化。")
            return ""

        gold = self.engine.read_gold(f)
        if gold is not None:
            self.log(f"[自动跑商] 基准金币已记录：{gold:,}")

        # 1. 先检查是否已打开「价目表」弹窗
        if self.engine.parse_price_list_page(f):
            self.run_price_list_scan(already_open=True)
            return self._finish_and_report()

        # 2. 识别页面左上角标题
        head_boxes = self.engine.ocr.detect_texts(f, roi=[120, 10, 280, 62])
        head_txt = "".join(b.text for b in head_boxes)

        if "购买" in head_txt or "購買" in head_txt:
            self.run_shop_buy_auto()
        elif "出售" in head_txt:
            self.run_price_list_scan(already_open=False)
            if not self.is_stopped():
                self.run_sell_auto()
        elif "料理" in head_txt:
            self.run_cook_auto()
        else:
            self.log("[自动跑商] 请先进入游戏内的【商店购买】【商店出售】【价目表】或【料理】界面后再启动！")
            return ""

        return self._finish_and_report()

    def run_shop_buy_auto(self) -> None:
        """阶段 3：自动同步当前商店收藏星标（白名单点亮黄星、非目标点灭灰星）并执行「一键购买全部收藏」。"""
        self.log("[自动跑商·采购] 开始同步当前商店收藏星标...")
        for round_idx in range(2):
            if self.is_stopped():
                return
            f = self.grab_frame_720()
            if f is None:
                return
            stars = self.engine.inspect_shop_buy_stars(f)
            toggles = [s for s in stars if s.needs_toggle]
            if not toggles:
                self.log(f"[自动跑商·采购] 第 {round_idx + 1} 轮核实：收藏星标已全部符合白名单。")
                break
            for item in toggles:
                if self.is_stopped():
                    return
                act = "点亮黄星" if item.is_target else "取消黄星"
                sx, sy = item.star_center_720
                self.log(f"[自动跑商·采购] {act} -> [{item.name}] ({sx}, {sy})")
                self.click_720(sx, sy)
                if not self._sleep(0.35):
                    return
            if not self._sleep(0.45):
                return

        # 点击右下角「★ 一键购买全部收藏」
        if self.is_stopped():
            return
        hit = self._click_ocr_btn(["一键购买全部收藏", "一鍵購買全部收藏"], roi=[820, 630, 260, 80])
        if hit is None:
            self.click_720(955, 675)
        self.log("[自动跑商·采购] 已点击【★ 一键购买全部收藏】，等待确认弹窗...")
        if not self._sleep(0.85):
            return

        # 自动确认购买弹窗
        for _ in range(3):
            if self.is_stopped():
                return
            ok = self._click_ocr_btn(
                ["确认", "確認", "购买", "購買"],
                roi=[480, 360, 420, 260],
                exclude=["取消", "一键购买全部收藏"],
            )
            if ok:
                self.log(f"[自动跑商·采购] 已确认弹窗 [{ok}]。")
                if not self._sleep(0.85):
                    return
            else:
                break

    def run_price_list_scan(self, already_open: bool = False, max_pages: int = 18) -> None:
        """阶段 2：打开「价目表 → 食物」，自动多页滚轮扫描当日全部料理行情并落库。"""
        if not already_open:
            hit = self._click_ocr_btn(["价目表", "價目表"], roi=[820, 630, 240, 80])
            if hit is None:
                self.click_720(955, 675)
            self.log("[自动跑商·行情] 已打开【价目表】，切换到「食物」分类...")
            if not self._sleep(0.9):
                return

        # 点击左侧「食物」分类（只扫料理，大幅提速）
        self.click_720(310, 271)
        if not self._sleep(0.65):
            return

        last_sig: Tuple[str, ...] = ()
        same_streak = 0
        for page in range(1, max_pages + 1):
            if self.is_stopped():
                return
            f = self.grab_frame_720()
            if f is None:
                return
            quotes = self.engine.parse_price_list_page(f)
            sig = tuple(q.name for q in quotes)
            if not sig:
                self.log(f"[自动跑商·行情] 第 {page} 页未读到价目表，结束扫描。")
                break
            if sig == last_sig:
                same_streak += 1
                if same_streak >= 2:
                    self.log(f"[自动跑商·行情] 已到达价目表底部（共扫描 {page - 1} 页，累计 {self.engine.session.quotes_scanned} 项）。")
                    break
            else:
                same_streak = 0
                last_sig = sig
                highs = [q for q in quotes if q.current_percent >= self.engine.sell_min_percent]
                self.log(
                    f"[自动跑商·行情] 第 {page} 页：{', '.join(f'{q.name}({q.current_percent}%)' for q in quotes)}"
                )
                if highs:
                    self.log(
                        f"[高价发现!] 命中 ≥{self.engine.sell_min_percent}%："
                        + ", ".join(f"{q.name}@{q.current_pack}" for q in highs)
                    )

            # 在价目表列表中心向下滚轮翻页
            self.scroll_720(680, 390, -4)
            if not self._sleep(0.65):
                return

        # 关闭价目表弹窗（右上角 × 按钮）
        self.click_720(985, 168)
        self._sleep(0.55)

    def run_sell_auto(self) -> None:
        """阶段 5：盘点当前出售页食物库存，仅安全出售白名单内且达到 sell_min_percent 的高价料理。"""
        f = self.grab_frame_720()
        if f is None:
            return
        invs = self.engine.inspect_shop_sell_page(f)
        self.log(f"[自动跑商·出售] 已盘点本页 {len(invs)} 样物品库存。")

        high_recipes = self.engine.recipe_names
        min_pct = self.engine.sell_min_percent
        candidates = [
            it for it in invs
            if it.quantity > 0
            and it.percent >= min_pct
            and any(r in it.name or it.name in r for r in high_recipes)
        ]

        if not candidates:
            self.log(f"[自动跑商·出售] 本页暂无达到 ≥{min_pct}% 的高利料理，继续囤货不亏卖。")
            return

        for item in candidates:
            if self.is_stopped():
                return
            bx1, by1, bx2, by2 = item.box_720
            self.log(f"[自动跑商·出售] 命中高价料理 [{item.name}] ({item.percent}%, 持有 {item.quantity}) -> 准备出售")
            self.click_720((bx1 + bx2) // 2, (by1 + by2) // 2)
            if not self._sleep(0.65):
                return
            self._click_ocr_btn(["MAX"], roi=[400, 420, 480, 200])
            if not self._sleep(0.4):
                return
            sold = self._click_ocr_btn(["出售", "确认", "確認"], roi=[500, 460, 420, 200], exclude=["取消"])
            if sold:
                self.engine.session.sold_items.append(
                    {"name": item.name, "qty": item.quantity, "percent": item.percent}
                )
                self.log(f"[自动跑商·出售] 已提交出售 [{item.name}]。")
                if not self._sleep(0.9):
                    return
                # 兜底点掉出售成功提示
                self._click_ocr_btn(["确认", "確認"], roi=[480, 380, 360, 220], exclude=["取消"])
                self._sleep(0.5)

    def run_cook_auto(self) -> None:
        """阶段 4：自动遍历料理界面的所有亮色可制作格子，命中高利食谱即拉满 MAX 制作。"""
        f = self.grab_frame_720()
        if f is None:
            return
        slots = [s for s in self.engine.inspect_cook_grid(f) if s.craftable]
        if not slots:
            self.log("[自动跑商·料理] 当前没有可制作（亮色）的料理格子。")
            return

        self.log(f"[自动跑商·料理] 检测到 {len(slots)} 个可制作食谱格子，开始依次检查高利清单...")
        recipes = self.engine.recipe_names

        for idx, slot in enumerate(slots, 1):
            if self.is_stopped():
                return
            cx, cy = slot.center_720
            self.click_720(cx, cy)
            if not self._sleep(0.75):
                return

            detail = self.grab_frame_720()
            if detail is None:
                return
            # 读取详情页左上角菜名
            name_boxes = self.engine.ocr.detect_texts(detail, roi=[200, 110, 360, 80])
            dish_name = ""
            for b in name_boxes:
                t = b.text.strip()
                if t and "拥有" not in t and "恢复" not in t and "料理" not in t:
                    dish_name = t
                    break

            matched_recipe = next((r for r in recipes if r in dish_name or (dish_name and dish_name in r)), None)
            if matched_recipe:
                self.log(f"[自动跑商·料理] ({idx}/{len(slots)}) 命中高利食谱 [{matched_recipe}] -> 点击 MAX 制作")
                hit_max = self._click_ocr_btn(["MAX"], roi=[380, 500, 320, 120])
                if hit_max is None:
                    self.click_720(520, 595)
                if not self._sleep(0.4):
                    return
                hit_cook = self._click_ocr_btn(["料理"], roi=[680, 600, 340, 100])
                if hit_cook is None:
                    self.click_720(845, 660)
                if not self._sleep(2.2):
                    return
                # 点击空白处跳过制作完成结算弹窗
                self.click_720(640, 520)
                if not self._sleep(0.7):
                    return
                self.engine.session.cooked_items.append({"name": matched_recipe, "made": "MAX", "total": "已制作"})
            else:
                self.log(f"[自动跑商·料理] ({idx}/{len(slots)}) [{dish_name or '未知'}] 不在高利白名单，跳过。")

            # 点击左上角 < 返回料理列表
            self.click_720(115, 42)
            if not self._sleep(0.75):
                return

    def _finish_and_report(self) -> str:
        f = self.grab_frame_720()
        if f is not None:
            end_gold = self.engine.read_gold(f)
            if end_gold is not None:
                delta = self.engine.session.gold_delta
                delta_str = f"（变动 {delta:+,}）" if delta is not None else ""
                self.log(f"[自动跑商] 结束金币：{end_gold:,} {delta_str}")
        rpt = self.engine.export_html_report()
        self.log(f"[自动跑商] 流程完成！已更新汇总报表：{rpt}")
        return rpt
