"""
选股评分引擎：五维评分
  1. 估值面  (Valuation)   — PE/PB/ROE/PEG
  2. 成长面  (Growth)      — 营收/净利润增速
  3. 技术面  (Technical)   — MA/RSI/MACD/量价
  4. 资金面  (Capital)     — 主力净流入/换手率/北向
  5. 情感面  (Sentiment)   — 新闻AI分析得分
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

# ── 行业合理 PE 参考区间（A股实际水位，成长行业上限放宽）──────
SECTOR_PE = {
    "科技":     (25, 80),  "半导体":   (30, 120),
    "医药":     (20, 60),  "消费":     (18, 45),
    "金融":     (5,  15),  "银行":     (4,  10),
    "能源":     (8,  20),  "地产":     (6,  18),
    "制造":     (10, 35),  "公用事业": (10, 25),
    "新能源":   (20, 80),  "军工":     (30, 100),
    "白酒":     (20, 50),  "医疗":     (25, 70),
    "默认":     (12, 50),
    # 美股
    "Technology":          (20, 60),
    "Healthcare":          (18, 45),
    "Consumer Cyclical":   (15, 40),
    "Financial Services":  (8,  20),
    "Energy":              (8,  20),
    "Communication Services": (15, 45),
}


@dataclass
class StockScore:
    code:             str   = ""
    name:             str   = ""
    market:           str   = "A"   # A / US
    # 分项分
    valuation_score:  float = 50.0
    growth_score:     float = 50.0
    technical_score:  float = 50.0
    capital_score:    float = 50.0
    sentiment_score:  float = 50.0
    # 综合
    total_score:      float = 50.0
    signal:           str   = "hold"   # buy / hold / sell
    confidence:       str   = "low"
    # 展示
    pe:               float | None = None
    pb:               float | None = None
    roe:              float | None = None
    profit_yoy:       float | None = None
    revenue_yoy:      float | None = None
    price:            float | None = None
    change_pct:       float | None = None
    main_net_inflow:  float | None = None
    price_percentile: float | None = None   # 52周价格历史分位（0-100）
    data_quality:     str   = "ok"   # ok / partial / missing
    reasons:          list  = field(default_factory=list)
    risk_warnings:    list  = field(default_factory=list)
    top_news:         list  = field(default_factory=list)


# ── 估值评分 ─────────────────────────────────────────────────
def score_valuation(pe, pb, roe, profit_yoy, sector="默认") -> tuple[float, list]:
    score, reasons = 50.0, []
    has_data = False
    lo, hi = SECTOR_PE.get(sector, SECTOR_PE["默认"])

    if pe is not None and pe > 0:
        has_data = True
        if pe < lo * 0.7:
            score += 18; reasons.append(f"PE={pe:.1f}，明显低于行业均值，估值便宜")
        elif pe < lo:
            score += 10; reasons.append(f"PE={pe:.1f}，低于行业均值，有安全边际")
        elif pe <= hi:
            score += 3
        elif pe <= hi * 1.5:
            score -= 8;  reasons.append(f"PE={pe:.1f}，略高于行业均值")
        else:
            score -= 18; reasons.append(f"PE={pe:.1f}，明显高估，注意泡沫风险")
    elif pe is not None and pe < 0:
        has_data = True
        score -= 8; reasons.append("当前亏损（PE为负），估值意义有限")

    if pb is not None and pb > 0:
        has_data = True
        if pb < 1.0:
            score += 10; reasons.append(f"PB={pb:.2f}，破净资产，极低估值")
        elif pb < 2.0:
            score += 5
        elif pb > 8.0:
            score -= 8;  reasons.append(f"PB={pb:.2f}，账面溢价较高")

    if roe is not None:
        has_data = True
        if roe >= 20:
            score += 12; reasons.append(f"ROE={roe:.1f}%，盈利能力强劲")
        elif roe >= 12:
            score += 6;  reasons.append(f"ROE={roe:.1f}%，盈利能力良好")
        elif roe < 0:
            score -= 12; reasons.append(f"ROE={roe:.1f}%，当前亏损")

    # PEG（合理区间 0.5-1.5）
    if pe and pe > 0 and profit_yoy and profit_yoy > 0:
        peg = pe / profit_yoy
        if peg < 0.8:
            score += 8;  reasons.append(f"PEG={peg:.2f}，成长性相对估值便宜")
        elif peg > 2.0:
            score -= 5;  reasons.append(f"PEG={peg:.2f}，估值相对成长性偏贵")

    return max(0, min(100, score)), reasons, has_data


# ── 成长评分 ─────────────────────────────────────────────────
def score_growth(revenue_yoy, profit_yoy) -> tuple[float, list]:
    score, reasons = 50.0, []
    has_data = False

    if profit_yoy is not None:
        has_data = True
        if profit_yoy >= 50:
            score += 20; reasons.append(f"净利润增速 +{profit_yoy:.1f}%，高速增长")
        elif profit_yoy >= 25:
            score += 12; reasons.append(f"净利润增速 +{profit_yoy:.1f}%，成长性强")
        elif profit_yoy >= 10:
            score += 5
        elif profit_yoy < -20:
            score -= 15; reasons.append(f"净利润下滑 {profit_yoy:.1f}%，基本面恶化")
        elif profit_yoy < 0:
            score -= 8;  reasons.append(f"净利润微降 {profit_yoy:.1f}%，盈利承压")

    if revenue_yoy is not None:
        has_data = True
        if revenue_yoy >= 30:
            score += 10; reasons.append(f"营收增速 +{revenue_yoy:.1f}%，业务扩张快")
        elif revenue_yoy >= 10:
            score += 5
        elif revenue_yoy < -10:
            score -= 8;  reasons.append(f"营收下滑 {revenue_yoy:.1f}%，需关注需求疲软")

    return max(0, min(100, score)), reasons, has_data


# ── 技术面评分 ───────────────────────────────────────────────
def score_technical(hist_df: pd.DataFrame) -> tuple[float, list, float | None]:
    """hist_df 需含 close, volume 列，按日期升序。返回 (score, reasons, price_percentile)"""
    score, reasons = 50.0, []
    if hist_df.empty or len(hist_df) < 20:
        return score, ["数据不足，无法技术分析"], None

    close = hist_df["close"].astype(float)
    vol   = hist_df["volume"].astype(float) if "volume" in hist_df.columns else None

    # 均线
    ma5  = close.rolling(5).mean().iloc[-1]
    ma20 = close.rolling(20).mean().iloc[-1]
    ma60 = close.rolling(min(60, len(close))).mean().iloc[-1]
    cur  = close.iloc[-1]

    if ma5 > ma20 > ma60:
        score += 12; reasons.append("均线多头排列，趋势向上")
    elif ma5 < ma20 < ma60:
        score -= 12; reasons.append("均线空头排列，趋势向下")

    # RSI
    delta = close.diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rsi   = float((100 - 100 / (1 + gain / (loss + 1e-10))).iloc[-1])
    if rsi < 30:
        score += 14; reasons.append(f"RSI={rsi:.1f}，超卖，反弹概率较高")
    elif rsi > 72:
        score -= 10; reasons.append(f"RSI={rsi:.1f}，超买，注意短期回调")

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif   = ema12 - ema26
    dea   = dif.ewm(span=9, adjust=False).mean()
    hist_m = 2 * (dif - dea)
    if len(hist_m) >= 2 and hist_m.iloc[-2] < 0 <= hist_m.iloc[-1]:
        score += 12; reasons.append("MACD 金叉，买入信号")
    elif len(hist_m) >= 2 and hist_m.iloc[-2] > 0 >= hist_m.iloc[-1]:
        score -= 12; reasons.append("MACD 死叉，卖出信号")

    # 52周分位
    recent = close.tail(252)
    percentile = round(float((recent <= cur).sum() / len(recent) * 100), 1)
    if percentile < 20:
        score += 12; reasons.append(f"价格处于52周 {percentile:.0f}% 分位，历史低位")
    elif percentile > 80:
        score -= 8;  reasons.append(f"价格处于52周 {percentile:.0f}% 分位，历史高位")

    # 量价配合：放量上涨
    if vol is not None and len(vol) >= 5:
        recent_vol = float(vol.tail(3).mean())
        avg_vol    = float(vol.tail(20).mean())
        price_up   = close.iloc[-1] > close.iloc[-5]
        if recent_vol > avg_vol * 1.5 and price_up:
            score += 8; reasons.append("近期放量上涨，资金积极介入")
        elif recent_vol > avg_vol * 1.5 and not price_up:
            score -= 5; reasons.append("放量下跌，需警惕出货")

    return max(0, min(100, score)), reasons, percentile


# ── 资金面评分 ───────────────────────────────────────────────
def score_capital(flow: dict, turnover: float = None,
                  north_ratio: float = None) -> tuple[float, list]:
    score, reasons = 50.0, []

    main_net = flow.get("main_net_inflow")
    if main_net is not None:
        net_yi = main_net / 1e8 if abs(main_net) > 1e6 else main_net
        if net_yi > 1:
            score += 15; reasons.append(f"主力净流入 {net_yi:.2f}亿，聪明钱看好")
        elif net_yi > 0:
            score += 6
        elif net_yi < -1:
            score -= 12; reasons.append(f"主力净流出 {abs(net_yi):.2f}亿，谨慎")
        elif net_yi < 0:
            score -= 5

    main_ratio = flow.get("main_net_ratio")
    if main_ratio is not None:
        if main_ratio > 5:
            score += 8; reasons.append(f"主力净流入占比 {main_ratio:.1f}%，强势吸筹")
        elif main_ratio < -5:
            score -= 8

    if turnover is not None:
        if 2 < turnover < 8:
            score += 5
        elif turnover > 15:
            score -= 5; reasons.append(f"换手率 {turnover:.1f}%，交投过热")

    return max(0, min(100, score)), reasons


# ── 综合 ──────────────────────────────────────────────────────
WEIGHTS = {
    "valuation": 0.28,
    "growth":    0.25,
    "technical": 0.25,
    "capital":   0.15,
    "sentiment": 0.07,
}

def combine_scores(val_s, gro_s, tec_s, cap_s, sen_s=50,
                   val_has_data=True, gro_has_data=True) -> tuple[float, str, str, str]:
    """
    返回 (total, signal, confidence, data_quality)
    data_quality: ok / partial / missing
    """
    missing_dims = (not val_has_data) + (not gro_has_data)
    data_quality = "ok" if missing_dims == 0 else ("partial" if missing_dims == 1 else "missing")

    total = round(
        val_s * WEIGHTS["valuation"] +
        gro_s * WEIGHTS["growth"]    +
        tec_s * WEIGHTS["technical"] +
        cap_s * WEIGHTS["capital"]   +
        sen_s * WEIGHTS["sentiment"],
        1
    )
    scores = [val_s, gro_s, tec_s, cap_s]
    aligned = sum(1 for s in scores if s >= 58) / len(scores)

    # 数据缺失时置信度降级（missing 强制 low，partial 允许 medium）
    if data_quality == "missing":
        conf = "low"
    elif total >= 65 and aligned >= 0.6:
        conf = "high" if data_quality == "ok" else "medium"
    elif total >= 55:
        conf = "medium"
    else:
        conf = "low"

    sig = "buy" if total >= 63 else ("sell" if total <= 37 else "hold")
    return total, sig, conf, data_quality
