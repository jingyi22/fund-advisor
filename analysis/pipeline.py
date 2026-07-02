"""
分析流水线：给定基金代码，串联数据采集 → 技术分析 → 基本面分析 → 评分，返回 RecommendResult
"""
import logging
import time
from collector.data_fetcher import get_fund_nav_history, get_fund_metrics
from analysis.technical import analyze_technical
from analysis.fundamental import analyze_fundamental
from analysis.scoring import make_recommendation, RecommendResult

logger = logging.getLogger(__name__)

# 市场热度在 batch 扫描时只取一次，避免重复请求
_cached_heat: float | None = None

def _get_heat() -> float:
    global _cached_heat
    if _cached_heat is not None:
        return _cached_heat
    try:
        from analysis.market_heat import get_market_heat
        _cached_heat = float(get_market_heat().get("heat_score", 50))
    except Exception:
        _cached_heat = 50.0
    return _cached_heat

def reset_heat_cache():
    """每次新的批量扫描前调用，强制重取市场热度"""
    global _cached_heat
    _cached_heat = None


def analyze_fund(fund_code: str, fund_name: str = "", fund_type: str = "") -> RecommendResult | None:
    """分析单只基金，返回推荐结果；失败返回 None"""
    try:
        nav_df  = get_fund_nav_history(fund_code, days=365)
        metrics = get_fund_metrics(fund_code)
        metrics["fund_code"] = fund_code

        if nav_df.empty or len(nav_df) < 20:
            logger.warning(f"{fund_code} 净值数据不足，跳过")
            return None

        tech = analyze_technical(nav_df["nav"], fund_code=fund_code)
        fund = analyze_fundamental(nav_df, extra_metrics=metrics)

        return make_recommendation(
            fund_code=fund_code,
            fund_name=fund_name or fund_code,
            fund_type=fund_type,
            tech=tech,
            fund=fund,
            market_heat=_get_heat(),
        )
    except Exception as e:
        logger.error(f"分析 {fund_code} 失败: {e}")
        return None


def batch_analyze(fund_list: list[dict], top_n: int = 20, delay: float = 0.3) -> list[RecommendResult]:
    """
    批量分析基金列表，返回按总分降序的 top_n 结果
    fund_list: [{"fund_code": "110020", "fund_name": "...", "fund_type": "..."}, ...]
    """
    results = []
    total = len(fund_list)

    for i, f in enumerate(fund_list):
        code = f.get("fund_code", "")
        name = f.get("fund_name", "") or f.get("fund_abbr", "") or code
        ftype = f.get("fund_type", "")

        logger.info(f"[{i+1}/{total}] 分析 {code} {name}")
        result = analyze_fund(code, name, ftype)
        if result is not None:
            results.append(result)

        time.sleep(delay)  # 避免请求过快

    results.sort(key=lambda x: x.total_score, reverse=True)
    return results[:top_n]
