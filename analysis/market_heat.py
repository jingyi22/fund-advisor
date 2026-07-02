"""
市场热度评估模块
采集：大盘趋势、北向资金、全市场换手率、涨跌比
输出：0-100 的市场热度分 + 文字描述
"""
import logging
import time
import json
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cp(key): return CACHE_DIR / f"heat_{key}.json"

def _load(key, hours=1):
    p = _cp(key)
    if not p.exists(): return None
    if (time.time() - p.stat().st_mtime) / 3600 > hours: return None
    with open(p, "r", encoding="utf-8") as f: return json.load(f)

def _save(key, data):
    with open(_cp(key), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)


def get_market_heat() -> dict:
    """
    返回市场热度综合数据：
    {
      heat_score: 0-100,
      level: "过热/偏热/中性/偏冷/极冷",
      index_trend: "上涨/下跌/横盘",
      index_change: float,          # 沪深300今日涨跌幅 %
      north_flow: float | None,     # 北向资金今日净流入（亿元）
      advance_decline: float | None,# 涨跌比（上涨家数/下跌家数）
      market_turnover: float | None,# 全市场换手率 %
      description: str,
      signals: list[str],
    }
    """
    cached = _load("composite", hours=1)
    if cached: return cached

    result = {
        "heat_score": 50,
        "level": "中性",
        "index_trend": "横盘",
        "index_change": 0.0,
        "north_flow": None,
        "advance_decline": None,
        "market_turnover": None,
        "description": "",
        "signals": [],
    }

    score = 50.0
    signals = []

    # ── 1. 大盘趋势：沪深300 今日涨跌幅 ─────────────────────
    try:
        import akshare as ak
        df_idx = ak.stock_zh_index_daily(symbol="sh000300")
        if not df_idx.empty and len(df_idx) >= 2:
            today = float(df_idx.iloc[-1]["close"])
            prev  = float(df_idx.iloc[-2]["close"])
            chg   = round((today / prev - 1) * 100, 2)
            result["index_change"] = chg
            if chg >= 1.5:
                score += 15; signals.append(f"沪深300 涨 {chg}%，大盘强势")
                result["index_trend"] = "上涨"
            elif chg >= 0.5:
                score += 7; signals.append(f"沪深300 涨 {chg}%，大盘偏强")
                result["index_trend"] = "上涨"
            elif chg <= -1.5:
                score -= 15; signals.append(f"沪深300 跌 {chg}%，大盘弱势")
                result["index_trend"] = "下跌"
            elif chg <= -0.5:
                score -= 7; signals.append(f"沪深300 跌 {chg}%，大盘偏弱")
                result["index_trend"] = "下跌"
            else:
                signals.append(f"沪深300 {chg:+.2f}%，大盘横盘")
    except Exception as e:
        logger.debug(f"大盘指数失败: {e}")

    # ── 2. 北向资金（外资态度）──────────────────────────────
    try:
        import akshare as ak
        df_north = ak.stock_em_hsgt_north_net_flow_in(indicator="今日")
        if not df_north.empty:
            # 取沪股通+深股通合计
            total = 0.0
            for _, row in df_north.iterrows():
                try: total += float(str(row.iloc[1]).replace(",",""))
                except: pass
            # 单位转换（通常为元，转亿）
            if abs(total) > 1e8:
                total = round(total / 1e8, 2)
            result["north_flow"] = total
            if total > 30:
                score += 15; signals.append(f"北向资金净流入 {total:.1f}亿，外资积极加仓")
            elif total > 10:
                score += 8;  signals.append(f"北向资金净流入 {total:.1f}亿")
            elif total > 0:
                score += 3
            elif total < -30:
                score -= 15; signals.append(f"北向资金净流出 {abs(total):.1f}亿，外资撤退")
            elif total < -10:
                score -= 8;  signals.append(f"北向资金净流出 {abs(total):.1f}亿")
            elif total < 0:
                score -= 3
    except Exception as e:
        logger.debug(f"北向资金失败: {e}")

    # ── 3. 涨跌比（市场广度）──────────────────────────────
    try:
        import akshare as ak
        df_spot = ak.stock_zh_a_spot_em()
        if not df_spot.empty and "涨跌幅" in df_spot.columns:
            changes = pd.to_numeric(df_spot["涨跌幅"], errors="coerce").dropna()
            up   = (changes > 0).sum()
            down = (changes < 0).sum()
            flat = (changes == 0).sum()
            total_stocks = up + down + flat
            ad_ratio = round(up / max(down, 1), 2)
            up_pct   = round(up / total_stocks * 100, 1) if total_stocks > 0 else 50
            result["advance_decline"] = ad_ratio
            if ad_ratio >= 3:
                score += 12; signals.append(f"涨跌比 {ad_ratio:.1f}，上涨家数大幅领先（{up_pct:.0f}%上涨）")
            elif ad_ratio >= 1.5:
                score += 6;  signals.append(f"涨跌比 {ad_ratio:.1f}，上涨家数略多")
            elif ad_ratio <= 0.33:
                score -= 12; signals.append(f"涨跌比 {ad_ratio:.1f}，下跌家数大幅领先")
            elif ad_ratio <= 0.67:
                score -= 6;  signals.append(f"涨跌比 {ad_ratio:.1f}，下跌家数略多")

            # 全市场平均换手率
            if "换手率" in df_spot.columns:
                turnovers = pd.to_numeric(df_spot["换手率"], errors="coerce").dropna()
                avg_turnover = round(float(turnovers.mean()), 2)
                result["market_turnover"] = avg_turnover
                if avg_turnover > 3.0:
                    score += 8;  signals.append(f"全市场均换手率 {avg_turnover:.1f}%，交投活跃")
                elif avg_turnover > 1.5:
                    score += 3
                elif avg_turnover < 0.5:
                    score -= 8;  signals.append(f"全市场均换手率 {avg_turnover:.1f}%，市场冷清")
    except Exception as e:
        logger.debug(f"涨跌比/换手率失败: {e}")

    # ── 综合判断 ──────────────────────────────────────────
    score = max(0, min(100, round(score, 1)))
    result["heat_score"] = score
    if score >= 75:
        level = "过热"; desc = "市场情绪高涨，注意追高风险"
    elif score >= 60:
        level = "偏热"; desc = "市场偏强，顺势但控制仓位"
    elif score >= 40:
        level = "中性"; desc = "市场中性，精选个股/基金"
    elif score >= 25:
        level = "偏冷"; desc = "市场偏弱，谨慎布局，关注超跌机会"
    else:
        level = "极冷"; desc = "市场极度悲观，可考虑逆向布局"

    result["level"] = level
    result["description"] = desc
    result["signals"] = signals

    _save("composite", result)
    return result


def heat_score_to_fund_adj(heat_score: float) -> tuple[float, str]:
    """
    将市场热度分转换为基金评分调整量和说明
    过热：-8（高位风险）
    偏热：-3
    中性：0
    偏冷：+5（逢低布局）
    极冷：+8（底部信号）
    """
    if heat_score >= 75:
        return -8, "市场过热，高位追入风险较大"
    elif heat_score >= 60:
        return -3, "市场偏热，注意控制仓位"
    elif heat_score >= 40:
        return 0,  ""
    elif heat_score >= 25:
        return +5, "市场偏冷，逢低布局机会"
    else:
        return +8, "市场极冷，历史低位，中长期布局窗口"


def heat_score_to_stock_adj(heat_score: float) -> tuple[float, str]:
    """
    股票评分调整：热度对股票影响比基金更直接
    """
    if heat_score >= 75:
        return -10, "大盘过热，追高风险极大"
    elif heat_score >= 60:
        return -4,  "大盘偏热，注意系统性风险"
    elif heat_score >= 40:
        return 0,   ""
    elif heat_score >= 25:
        return +6,  "大盘偏冷，优质标的超跌机会"
    else:
        return +10, "大盘极冷，历史低位区域"
