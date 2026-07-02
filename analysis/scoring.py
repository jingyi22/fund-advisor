"""
综合评分引擎：汇总技术面 + 基本面 + 市场热度，生成最终推荐结果
"""
from dataclasses import dataclass, field
from analysis.technical import TechnicalResult
from analysis.fundamental import FundamentalResult

# 权重配置（可在此调整）
WEIGHTS = {
    "technical":   0.40,
    "fundamental": 0.50,
    "market_heat": 0.10,
}


@dataclass
class RecommendResult:
    fund_code:         str   = ""
    fund_name:         str   = ""
    fund_type:         str   = ""
    total_score:       float = 0.0
    technical_score:   float = 0.0
    fundamental_score: float = 0.0
    market_heat_score: float = 50.0
    confidence:        str   = "low"    # high / medium / low
    signal:            str   = "hold"   # buy / sell / hold
    hold_period:       str   = "medium" # short / medium / long
    reasons:           list  = field(default_factory=list)
    risk_warnings:     list  = field(default_factory=list)
    # 展示用字段（从 fundamental / technical 带过来）
    return_1m:      float | None = None
    return_1y:      float | None = None
    sharpe_ratio:   float | None = None
    max_drawdown:   float | None = None
    current_nav:    float = 0.0
    nav_percentile: float | None = None   # 近2年净值历史分位（0-100）


def make_recommendation(
    fund_code: str,
    fund_name: str,
    fund_type: str,
    tech: TechnicalResult,
    fund: FundamentalResult,
    market_heat: float = 50.0,
) -> RecommendResult:

    total = round(
        tech.score   * WEIGHTS["technical"]   +
        fund.score   * WEIGHTS["fundamental"] +
        market_heat  * WEIGHTS["market_heat"],
        1
    )

    # 置信度：两个维度方向一致且总分明确
    aligned = abs(tech.score - fund.score) < 25
    if total >= 65 and aligned:
        confidence = "high"
    elif total >= 55 or (total >= 50 and aligned):
        confidence = "medium"
    else:
        confidence = "low"

    # 持仓周期建议
    if tech.score >= 65 and fund.score >= 65:
        hold_period = "medium"
    elif tech.score >= 65:
        hold_period = "short"
    else:
        hold_period = "long"

    # 合并推荐理由
    reasons = []
    if tech.reasons:
        reasons.append("【技术面】" + "；".join(tech.reasons[:3]))
    if fund.reasons:
        reasons.append("【基本面】" + "；".join(fund.reasons[:3]))

    warnings = _build_warnings(tech, fund)
    signal = "buy" if total >= 63 else ("sell" if total <= 37 else "hold")

    return RecommendResult(
        fund_code=fund_code,
        fund_name=fund_name,
        fund_type=fund_type,
        total_score=total,
        technical_score=tech.score,
        fundamental_score=fund.score,
        market_heat_score=market_heat,
        confidence=confidence,
        signal=signal,
        hold_period=hold_period,
        reasons=reasons,
        risk_warnings=warnings,
        return_1m=fund.return_1m,
        return_1y=fund.return_1y,
        sharpe_ratio=fund.sharpe_ratio,
        max_drawdown=fund.max_drawdown,
        current_nav=tech.current_nav,
        nav_percentile=tech.nav_percentile,
    )


def _build_warnings(tech: TechnicalResult, fund: FundamentalResult) -> list[str]:
    w = []
    if fund.max_drawdown is not None and fund.max_drawdown < -30:
        w.append(f"历史最大回撤达 {fund.max_drawdown}%，高波动品种")
    if tech.nav_percentile > 75:
        w.append(f"净值处于近6月高位（{tech.nav_percentile}% 分位），注意追高风险")
    if tech.rsi_14 > 70:
        w.append("RSI 超买，短期可能回调")
    if tech.trend == "downtrend" and tech.score < 45:
        w.append("下降趋势中，建议等待趋势确认后再介入")
    if fund.sharpe_ratio is not None and fund.sharpe_ratio < 0:
        w.append("夏普比率为负，收益无法覆盖风险")
    if not w:
        w.append("市场风险始终存在，请结合个人风险承受能力决策")
    return w
