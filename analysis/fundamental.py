"""
基本面 + 风险指标评分：基于净值历史计算夏普、回撤、波动率，结合收益率综合评分
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class FundamentalResult:
    fund_code:    str   = ""
    # 收益率
    return_1m:    float | None = None
    return_3m:    float | None = None
    return_1y:    float | None = None
    # 风险指标
    sharpe_ratio: float | None = None
    max_drawdown: float | None = None   # 负值，如 -15.3
    volatility:   float | None = None   # 年化波动率 %
    # 管理质量
    manager_name: str = "--"
    fund_size:    str = "--"
    # 评分
    score:  float = 50.0
    reasons: list = field(default_factory=list)


def analyze_fundamental(nav_df: pd.DataFrame, extra_metrics: dict = None) -> FundamentalResult:
    """
    nav_df: 包含 nav_date, nav 列，按日期升序
    extra_metrics: 从数据源获取的补充指标 dict
    """
    res = FundamentalResult()
    extra = extra_metrics or {}

    res.manager_name = extra.get("manager_name", "--")
    res.fund_size    = extra.get("fund_size", "--")
    res.fund_code    = extra.get("fund_code", "")

    # 优先用 extra_metrics 中的收益率（数据源直接给的），否则自算
    res.return_1m = extra.get("return_1m") or _period_return(nav_df, 21)
    res.return_3m = extra.get("return_3m") or _period_return(nav_df, 63)
    res.return_1y = extra.get("return_1y") or _period_return(nav_df, 250)

    # 从净值历史计算风险指标
    if not nav_df.empty and "nav" in nav_df.columns:
        nav = nav_df["nav"].dropna().astype(float)
        if len(nav) >= 20:
            rets = nav.pct_change().dropna()
            res.sharpe_ratio = _calc_sharpe(rets)
            res.max_drawdown = _calc_max_drawdown(nav)
            res.volatility   = round(float(rets.std()) * np.sqrt(250) * 100, 2)

    # ── 评分逻辑 ──────────────────────────────────────────
    score = 50.0
    reasons = []

    # 1. 收益率
    if res.return_1y is not None:
        if res.return_1y >= 20:
            score += 15; reasons.append(f"近1年收益 +{res.return_1y}%，表现优秀")
        elif res.return_1y >= 10:
            score += 8;  reasons.append(f"近1年收益 +{res.return_1y}%，表现良好")
        elif res.return_1y >= 0:
            score += 2
        else:
            score -= 10; reasons.append(f"近1年收益 {res.return_1y}%，亏损中")

    if res.return_1m is not None:
        if res.return_1m >= 5:
            score += 5;  reasons.append(f"近1月涨幅 +{res.return_1m}%，近期强势")
        elif res.return_1m < -5:
            score -= 5;  reasons.append(f"近1月跌幅 {res.return_1m}%，近期走弱")

    # 2. 夏普比率（收益/风险比）
    if res.sharpe_ratio is not None:
        if res.sharpe_ratio >= 1.5:
            score += 12; reasons.append(f"夏普比率 {res.sharpe_ratio}，风险收益比优秀")
        elif res.sharpe_ratio >= 0.8:
            score += 6;  reasons.append(f"夏普比率 {res.sharpe_ratio}，风险收益比良好")
        elif res.sharpe_ratio < 0:
            score -= 10; reasons.append(f"夏普比率 {res.sharpe_ratio}，风险调整后为负收益")

    # 3. 最大回撤（控制风险能力）
    if res.max_drawdown is not None:
        if res.max_drawdown > -10:
            score += 8;  reasons.append(f"最大回撤仅 {res.max_drawdown}%，回撤控制出色")
        elif res.max_drawdown > -20:
            score += 3
        elif res.max_drawdown < -40:
            score -= 10; reasons.append(f"最大回撤 {res.max_drawdown}%，历史大幅回撤风险")

    res.score = round(max(0.0, min(100.0, score)), 1)
    res.reasons = reasons
    return res


def _period_return(nav_df: pd.DataFrame, days: int) -> float | None:
    if nav_df.empty or "nav" not in nav_df.columns:
        return None
    nav = nav_df["nav"].dropna().astype(float)
    if len(nav) < days:
        return None
    return round((float(nav.iloc[-1]) / float(nav.iloc[-days]) - 1) * 100, 2)


def _calc_sharpe(returns: pd.Series, rf_annual: float = 0.025) -> float | None:
    if len(returns) < 20:
        return None
    rf_daily = rf_annual / 250
    excess = returns - rf_daily
    sr = excess.mean() / (excess.std() + 1e-10) * np.sqrt(250)
    return round(float(sr), 3)


def _calc_max_drawdown(nav: pd.Series) -> float | None:
    if len(nav) < 5:
        return None
    rolling_max = nav.cummax()
    dd = (nav - rolling_max) / rolling_max
    return round(float(dd.min()) * 100, 2)
