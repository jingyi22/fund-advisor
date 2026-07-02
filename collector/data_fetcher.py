"""
数据采集模块：使用 AKShare 获取基金净值、指标、持仓等公开数据
"""
import akshare as ak
import pandas as pd
import numpy as np
import json
import os
import time
import logging
from datetime import date, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _load_cache(key: str, max_age_hours: float = 6) -> dict | None:
    p = _cache_path(key)
    if not p.exists():
        return None
    age = (time.time() - p.stat().st_mtime) / 3600
    if age > max_age_hours:
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_cache(key: str, data) -> None:
    with open(_cache_path(key), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)


def get_fund_list(fund_type: str = "all", limit: int = 200) -> pd.DataFrame:
    """
    获取基金列表
    fund_type: all / 股票型 / 混合型 / 指数型 / 债券型 / ETF
    """
    cache_key = f"fund_list_{fund_type}"
    cached = _load_cache(cache_key, max_age_hours=24)
    if cached:
        return pd.DataFrame(cached)

    try:
        df = ak.fund_name_em()
        df.columns = ["fund_code", "pinyin_abbr", "fund_name", "fund_type", "pinyin_full"]
        df["fund_abbr"] = df["fund_name"]
        if fund_type != "all":
            df = df[df["fund_type"].str.contains(fund_type, na=False)]
        # 过滤后端收费基金和已清盘基金（东方财富无净值页，接口返回 HTML）
        df = df[~df["fund_name"].str.contains("后端|清盘|注销", na=False)]
        df = df.head(limit).reset_index(drop=True)
        _save_cache(cache_key, df.to_dict("records"))
        return df
    except Exception as e:
        logger.error(f"获取基金列表失败: {e}")
        return pd.DataFrame()


def get_fund_nav_history(fund_code: str, days: int = 250) -> pd.DataFrame:
    """
    获取基金净值历史（最近 N 个交易日）
    返回列：nav_date, nav, acc_nav, daily_return
    """
    cache_key = f"nav_{fund_code}"
    cached = _load_cache(cache_key, max_age_hours=8)
    if cached:
        df = pd.DataFrame(cached)
        df["nav_date"] = pd.to_datetime(df["nav_date"])
        return df

    # 最多重试 2 次，间隔递增，应对偶发限流
    for attempt in range(3):
        try:
            df = ak.fund_open_fund_info_em(symbol=fund_code, indicator="单位净值走势")
            # 接口返回 HTML 时行数为 0 或列数异常
            if df.empty or len(df.columns) < 2:
                logger.warning(f"{fund_code} 净值接口无有效数据（可能为后端/货基/已清盘）")
                return pd.DataFrame()
            df.columns = ["nav_date", "nav", "daily_return"]
            df["nav_date"] = pd.to_datetime(df["nav_date"])
            df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
            df["daily_return"] = pd.to_numeric(df["daily_return"], errors="coerce")

            try:
                df_acc = ak.fund_open_fund_info_em(symbol=fund_code, indicator="累计净值走势")
                df_acc.columns = ["nav_date", "acc_nav"]
                df_acc["nav_date"] = pd.to_datetime(df_acc["nav_date"])
                df = df.merge(df_acc, on="nav_date", how="left")
            except Exception:
                df["acc_nav"] = df["nav"]

            df = df.sort_values("nav_date").tail(days).reset_index(drop=True)
            _save_cache(cache_key, df.to_dict("records"))
            return df
        except Exception as e:
            err_str = str(e)
            # JSParseException = 接口返回 HTML，不是限流，直接放弃
            if "JSParse" in err_str or "SyntaxError" in err_str or "doctype" in err_str:
                logger.warning(f"{fund_code} 净值接口返回 HTML，跳过（后端/货基/已清盘）")
                return pd.DataFrame()
            if attempt < 2:
                wait = (attempt + 1) * 1.5
                logger.debug(f"净值获取重试 {fund_code} (attempt {attempt+1}), wait {wait}s: {e}")
                time.sleep(wait)
            else:
                logger.error(f"获取净值历史失败 {fund_code}: {e}")
    return pd.DataFrame()


def get_fund_metrics(fund_code: str) -> dict:
    """
    获取基金绩效指标：夏普、回撤、各周期收益率
    """
    cache_key = f"metrics_{fund_code}"
    cached = _load_cache(cache_key, max_age_hours=8)
    if cached:
        return cached

    try:
        df = ak.fund_individual_basic_info_xq(symbol=fund_code)
        metrics = {}
        for _, row in df.iterrows():
            metrics[row.iloc[0]] = row.iloc[1]

        result = {
            "fund_code":    fund_code,
            "return_1m":    _safe_float(metrics.get("近1月")),
            "return_3m":    _safe_float(metrics.get("近3月")),
            "return_6m":    _safe_float(metrics.get("近6月")),
            "return_1y":    _safe_float(metrics.get("近1年")),
            "return_3y":    _safe_float(metrics.get("近3年")),
            "fund_size":    metrics.get("基金规模", "--"),
            "manager_name": metrics.get("基金经理", "--"),
            "risk_level":   metrics.get("风险等级", "--"),
        }
        _save_cache(cache_key, result)
        return result
    except Exception:
        # 回退：从净值历史自行计算
        return _calc_metrics_from_nav(fund_code)


def _calc_metrics_from_nav(fund_code: str) -> dict:
    """从净值历史计算收益率和风险指标（回退方案）"""
    df = get_fund_nav_history(fund_code, days=365)
    if df.empty or "nav" not in df.columns:
        return {"fund_code": fund_code}

    nav = df["nav"].dropna()
    if len(nav) < 5:
        return {"fund_code": fund_code}

    returns = nav.pct_change().dropna()

    def period_return(n):
        if len(nav) < n:
            return None
        return round((nav.iloc[-1] / nav.iloc[-n] - 1) * 100, 2)

    # 最大回撤
    rolling_max = nav.cummax()
    drawdown = (nav - rolling_max) / rolling_max
    max_dd = round(drawdown.min() * 100, 2)

    # 夏普比率（假设无风险利率 2.5%/年）
    rf_daily = 0.025 / 250
    excess = returns - rf_daily
    sharpe = round(excess.mean() / (excess.std() + 1e-10) * np.sqrt(250), 3) if len(excess) > 5 else None

    return {
        "fund_code":    fund_code,
        "return_1m":    period_return(21),
        "return_3m":    period_return(63),
        "return_6m":    period_return(126),
        "return_1y":    period_return(250),
        "max_drawdown": max_dd,
        "sharpe_ratio": sharpe,
        "volatility":   round(float(returns.std() * np.sqrt(250) * 100), 2) if len(returns) > 5 else None,
        "manager_name": "--",
        "fund_size":    "--",
    }


def get_fund_holdings(fund_code: str) -> pd.DataFrame:
    """获取基金前十大持仓"""
    cache_key = f"holdings_{fund_code}"
    cached = _load_cache(cache_key, max_age_hours=24 * 7)
    if cached:
        return pd.DataFrame(cached)

    try:
        year = str(date.today().year)
        df = ak.fund_portfolio_hold_em(symbol=fund_code, date=year)
        if df.empty:
            df = ak.fund_portfolio_hold_em(symbol=fund_code, date=str(date.today().year - 1))
        _save_cache(cache_key, df.to_dict("records"))
        return df
    except Exception as e:
        logger.error(f"获取持仓失败 {fund_code}: {e}")
        return pd.DataFrame()


def get_market_index() -> dict:
    """获取主要市场指数当日行情"""
    cache_key = "market_index"
    cached = _load_cache(cache_key, max_age_hours=1)
    if cached:
        return cached

    result = {}
    indices = {
        "上证指数": "sh000001",
        "深证成指": "sz399001",
        "创业板指": "sz399006",
        "沪深300": "sh000300",
        "中证500": "sh000905",
    }
    for name, symbol in indices.items():
        try:
            df = ak.stock_zh_index_daily(symbol=symbol)
            if not df.empty:
                row = df.iloc[-1]
                prev = df.iloc[-2] if len(df) > 1 else row
                chg = round((float(row["close"]) / float(prev["close"]) - 1) * 100, 2)
                result[name] = {
                    "close": round(float(row["close"]), 2),
                    "change_pct": chg,
                    "date": str(row.get("date", "")),
                }
        except Exception:
            result[name] = {"close": "--", "change_pct": 0}

    _save_cache(cache_key, result)
    return result


def _safe_float(val) -> float | None:
    try:
        s = str(val).replace("%", "").strip()
        return round(float(s), 2)
    except Exception:
        return None
