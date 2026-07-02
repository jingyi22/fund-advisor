"""
技术面分析引擎：计算 MA / RSI / MACD / 净值分位数，输出评分与信号
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class TechnicalResult:
    fund_code: str = ""
    # 均线
    ma5:  float = 0.0
    ma20: float = 0.0
    ma60: float = 0.0
    current_nav: float = 0.0
    # RSI
    rsi_14: float = 50.0
    # MACD
    macd_dif:  float = 0.0
    macd_dea:  float = 0.0
    macd_hist: float = 0.0
    macd_cross: str = "none"   # golden / death / none
    # 分位数
    nav_percentile: float = 50.0
    # 综合
    trend:  str = "sideways"   # uptrend / downtrend / sideways
    signal: str = "hold"       # buy / sell / hold
    score:  float = 50.0
    reasons: list = field(default_factory=list)


def analyze_technical(nav_series: pd.Series, fund_code: str = "") -> TechnicalResult:
    """
    输入：按日期升序排列的净值 Series
    输出：TechnicalResult
    """
    res = TechnicalResult(fund_code=fund_code)
    nav = nav_series.dropna().astype(float).reset_index(drop=True)

    if len(nav) < 20:
        return res

    res.current_nav = round(float(nav.iloc[-1]), 4)

    # ── 均线 ──────────────────────────────────────────────
    res.ma5  = round(float(nav.rolling(5).mean().iloc[-1]), 4)
    res.ma20 = round(float(nav.rolling(20).mean().iloc[-1]), 4)
    if len(nav) >= 60:
        res.ma60 = round(float(nav.rolling(60).mean().iloc[-1]), 4)
    else:
        res.ma60 = res.ma20

    # ── RSI ───────────────────────────────────────────────
    res.rsi_14 = round(_calc_rsi(nav, 14), 2)

    # ── MACD ──────────────────────────────────────────────
    dif, dea, hist = _calc_macd(nav)
    res.macd_dif  = round(dif, 5)
    res.macd_dea  = round(dea, 5)
    res.macd_hist = round(hist, 5)

    # 金叉/死叉（最近两根 hist 柱方向变化）
    if len(nav) >= 27:
        hist_series = _calc_macd_hist_series(nav)
        if len(hist_series) >= 2:
            if hist_series.iloc[-2] < 0 <= hist_series.iloc[-1]:
                res.macd_cross = "golden"
            elif hist_series.iloc[-2] > 0 >= hist_series.iloc[-1]:
                res.macd_cross = "death"

    # ── 净值分位数（近6个月，聚焦当前行情相对高低）────────
    window = nav.tail(126)
    cur = nav.iloc[-1]
    res.nav_percentile = round(float((window <= cur).sum() / len(window) * 100), 1)

    # ── 评分逻辑 ──────────────────────────────────────────
    score = 50.0
    reasons = []

    # 1. 趋势（均线排列）
    if res.ma5 > res.ma20 > res.ma60:
        res.trend = "uptrend"
        score += 12
        reasons.append("均线多头排列（MA5 > MA20 > MA60）")
    elif res.ma5 < res.ma20 < res.ma60:
        res.trend = "downtrend"
        score -= 12
        reasons.append("均线空头排列，趋势偏弱")
    else:
        res.trend = "sideways"

    # 2. 净值在均线上方
    if res.current_nav > res.ma20:
        score += 5
        reasons.append("净值站上 MA20，短期强势")
    else:
        score -= 5

    # 3. MACD
    if res.macd_cross == "golden":
        score += 12
        reasons.append("MACD 金叉，买入信号")
    elif res.macd_cross == "death":
        score -= 12
        reasons.append("MACD 死叉，卖出信号")
    elif dif > dea:
        score += 5
        reasons.append("MACD DIF 在 DEA 上方")

    # 4. RSI
    if res.rsi_14 < 30:
        score += 15
        reasons.append(f"RSI={res.rsi_14}，超卖区间（安全边际高）")
    elif res.rsi_14 > 70:
        score -= 12
        reasons.append(f"RSI={res.rsi_14}，超买区间（谨慎追高）")
    elif 40 <= res.rsi_14 <= 60:
        score += 3

    # 5. 净值历史分位（6个月窗口，阈值适当放宽）
    if res.nav_percentile < 25:
        score += 15
        reasons.append(f"净值处于近6月 {res.nav_percentile}% 分位，阶段低位")
    elif res.nav_percentile < 40:
        score += 8
        reasons.append(f"净值处于近6月 {res.nav_percentile}% 分位，偏低位")
    elif res.nav_percentile > 75:
        score -= 8
        reasons.append(f"净值处于近6月 {res.nav_percentile}% 分位，阶段高位")

    score = max(0.0, min(100.0, score))
    res.score = round(score, 1)
    res.signal = "buy" if score >= 62 else ("sell" if score <= 38 else "hold")
    res.reasons = reasons
    return res


# ── 指标计算子函数 ────────────────────────────────────────────

def _calc_rsi(nav: pd.Series, period: int = 14) -> float:
    delta = nav.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty else 50.0


def _calc_macd(nav: pd.Series, fast=12, slow=26, sig=9) -> tuple[float, float, float]:
    ema_f = nav.ewm(span=fast, adjust=False).mean()
    ema_s = nav.ewm(span=slow, adjust=False).mean()
    dif = ema_f - ema_s
    dea = dif.ewm(span=sig, adjust=False).mean()
    hist = 2 * (dif - dea)
    return float(dif.iloc[-1]), float(dea.iloc[-1]), float(hist.iloc[-1])


def _calc_macd_hist_series(nav: pd.Series, fast=12, slow=26, sig=9) -> pd.Series:
    ema_f = nav.ewm(span=fast, adjust=False).mean()
    ema_s = nav.ewm(span=slow, adjust=False).mean()
    dif = ema_f - ema_s
    dea = dif.ewm(span=sig, adjust=False).mean()
    return 2 * (dif - dea)
