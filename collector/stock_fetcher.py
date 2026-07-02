"""
股票数据采集：A股（AKShare）+ 美股（yfinance）
覆盖：行情、基本面指标、资金流向、财报摘要、新闻
"""
import akshare as ak
import pandas as pd
import numpy as np
import json, time, logging
from datetime import date, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── 缓存工具 ──────────────────────────────────────────────────
def _cp(key): return CACHE_DIR / f"stk_{key}.json"

def _load(key, hours=6):
    p = _cp(key)
    if not p.exists(): return None
    if (time.time() - p.stat().st_mtime) / 3600 > hours: return None
    with open(p, "r", encoding="utf-8") as f: return json.load(f)

def _save(key, data):
    with open(_cp(key), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)

# ── A股股票列表 ───────────────────────────────────────────────
def get_a_stock_list() -> pd.DataFrame:
    """获取A股全量股票列表"""
    cached = _load("a_list", hours=168)  # 7天缓存，列表极少变动
    if cached: return pd.DataFrame(cached)
    for fn in [
        lambda: ak.stock_info_a_code_name(),
        lambda: ak.stock_zh_a_spot_em()[["代码", "名称"]].rename(columns={"代码": "code", "名称": "name"}),
    ]:
        try:
            df = fn()
            if df.columns.tolist() != ["code", "name"]:
                df.columns = ["code", "name"]
            _save("a_list", df.to_dict("records"))
            return df
        except Exception:
            pass
    logger.error("获取A股列表失败，两个接口均不可用")
    return pd.DataFrame()


_SECTOR_ALIASES: dict[str, list[str]] = {
    "半导体": ["半导体", "芯片", "集成电路", "存储", "封测", "华虹", "中芯", "韦尔", "北方华创", "澜起", "卓胜微", "圣邦", "思瑞浦", "纳芯微"],
    "新能源": ["新能源", "光伏", "风电", "储能", "锂电", "宁德", "比亚迪", "阳光电源", "天合光能", "隆基"],
    "医药":   ["医药", "生物", "医疗", "制药", "CXO", "恒瑞", "迈瑞", "药明"],
    "银行":   ["银行"],
    "白酒":   ["白酒", "酿酒", "茅台", "五粮液", "洋河", "泸州"],
    "军工":   ["军工", "航空", "航天", "国防", "中航", "中国重工"],
    "AI":     ["人工智能", "AI", "算力", "大模型", "机器学习", "寒武纪", "商汤", "科大讯飞"],
    "汽车":   ["汽车", "整车", "新能源汽车", "比亚迪", "长城", "吉利"],
}

# 板块核心股票静态表（接口完全不通时兜底；代码为A股6位）
_SECTOR_STOCKS_FALLBACK: dict[str, list[tuple[str, str]]] = {
    "半导体": [
        ("688041", "海光信息"), ("688012", "中微公司"), ("002049", "紫光国微"),
        ("603501", "韦尔股份"), ("688981", "中芯国际"), ("002179", "中航光电"),
        ("600143", "金发科技"), ("688256", "寒武纪"),  ("300223", "北京君正"),
        ("688008", "澜起科技"), ("300567", "精测电子"), ("688521", "芯原股份"),
        ("688122", "西安奕斯伟"),("002371", "北方华创"), ("688099", "晶晨股份"),
        ("688223", "晶科能源"), ("688598", "华辰装备"), ("603659", "璞泰来"),
        ("300316", "晶盛机电"), ("688579", "山芯微电子"),("688536", "思瑞浦"),
        ("688052", "纳芯微"),   ("688018", "乐鑫科技"), ("300661", "圣邦股份"),
        ("002625", "光迅科技"), ("688138", "清溢光电"), ("300450", "先导智能"),
    ],
    "新能源": [
        ("300750", "宁德时代"), ("002594", "比亚迪"),   ("600438", "通威股份"),
        ("601012", "隆基绿能"), ("688599", "天合光能"), ("300274", "阳光电源"),
        ("002709", "天赐材料"), ("688567", "孚能科技"), ("300014", "亿纬锂能"),
        ("002460", "赣锋锂业"), ("002466", "天齐锂业"), ("300763", "锦浪科技"),
    ],
    "医药": [
        ("600276", "恒瑞医药"), ("300760", "迈瑞医疗"), ("603259", "药明康德"),
        ("688521", "芯原股份"), ("002415", "海康威视"), ("600196", "复星医药"),
        ("300015", "爱尔眼科"), ("603369", "大博医疗"), ("688180", "君实生物"),
    ],
    "银行": [
        ("601398", "工商银行"), ("601288", "农业银行"), ("601988", "中国银行"),
        ("601328", "交通银行"), ("600036", "招商银行"), ("601166", "兴业银行"),
        ("600016", "民生银行"), ("601998", "中信银行"), ("002142", "宁波银行"),
    ],
    "白酒": [
        ("600519", "贵州茅台"), ("000858", "五粮液"),   ("002304", "洋河股份"),
        ("000568", "泸州老窖"), ("000596", "古井贡酒"), ("600809", "山西汾酒"),
        ("603288", "海天味业"),
    ],
}

def get_sector_stocks(sector_kw: str) -> pd.DataFrame:
    """根据板块关键词获取成份股列表，同时将行情数据写入 quote 缓存供后续复用"""
    cache_key = f"sector_stocks_{sector_kw}"
    cached = _load(cache_key, hours=6)
    if cached: return pd.DataFrame(cached)

    # 关键词扩展：用别名表中所有同义词做匹配
    kw_list = _SECTOR_ALIASES.get(sector_kw, [sector_kw])
    pattern = "|".join(kw_list)

    try:
        boards = ak.stock_board_industry_name_em()
        name_col = boards.columns[1]
        matched = boards[boards[name_col].astype(str).str.contains(pattern, na=False)]
        if matched.empty:
            return pd.DataFrame()

        all_cons = []
        for _, brow in matched.iterrows():
            board_name = brow[name_col]
            try:
                df = ak.stock_board_industry_cons_em(symbol=board_name)
                for _, r in df.iterrows():
                    code = str(r.get("代码", ""))
                    if not code: continue
                    q = {
                        "code":       code,
                        "price":      _f(r.get("最新价")),
                        "change_pct": _f(r.get("涨跌幅")),
                        "turnover":   _f(r.get("换手率")),
                        "pe_dynamic": _f(r.get("市盈率-动态")),
                        "pb":         _f(r.get("市净率")),
                    }
                    _save(f"quote_{code}", q)
                df = df.rename(columns={"代码": "code", "名称": "name"})
                all_cons.append(df[["code", "name"]])
            except Exception as e:
                logger.debug(f"板块{board_name}成分股失败: {e}")

        if not all_cons:
            return pd.DataFrame()
        result = pd.concat(all_cons).drop_duplicates("code").reset_index(drop=True)
        _save(cache_key, result.to_dict("records"))
        return result
    except Exception as e:
        logger.error(f"板块成份股失败 {sector_kw}: {e}")

    # 静态兜底：接口完全不通时用内置核心股列表
    if sector_kw in _SECTOR_STOCKS_FALLBACK:
        rows = _SECTOR_STOCKS_FALLBACK[sector_kw]
        logger.warning(f"板块接口不可用，使用静态兜底列表({len(rows)}只): {sector_kw}")
        return pd.DataFrame(rows, columns=["code", "name"])
    return pd.DataFrame()

# ── A股行情与基本面 ───────────────────────────────────────────

# 进程内全量行情缓存（避免反复拉取 5000+ 条数据）
_spot_cache: dict | None = None
_spot_cache_time: float = 0.0
_SPOT_TTL = 3600  # 1小时

def _get_spot_df() -> "pd.DataFrame":
    """拉取一次全量A股行情，进程内缓存1小时"""
    global _spot_cache, _spot_cache_time
    import time as _time
    if _spot_cache is not None and (_time.time() - _spot_cache_time) < _SPOT_TTL:
        return pd.DataFrame(_spot_cache)
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_spot_em()
            _spot_cache = df.to_dict("records")
            _spot_cache_time = _time.time()
            return df
        except Exception as e:
            logger.warning(f"全量行情拉取失败 (attempt {attempt+1}/3): {e}")
            if attempt < 2:
                _time.sleep(2)
    # 全部失败：返回空 DataFrame，让调用方降级处理
    return pd.DataFrame()


def get_a_stock_quote(code: str) -> dict:
    """获取A股行情快照：新浪日K取最新价，百度估值取PE/PB"""
    cached = _load(f"quote_{code}", hours=4)
    if cached: return cached

    result = {"code": code}

    # ── 1. 新浪日K线 → 最新价、涨跌幅、换手率 ──────────────────
    try:
        prefix = "sh" if code.startswith("6") else ("bj" if code.startswith("8") else "sz")
        df = ak.stock_zh_a_daily(symbol=prefix + code, adjust="")
        if not df.empty:
            r = df.iloc[-1]
            result["price"]      = _f(r.get("close"))
            result["change_pct"] = None  # 新浪日K无涨跌幅，后面从历史推算
            result["turnover"]   = _f(r.get("turnover"))
            if result["turnover"] and result["turnover"] < 1:
                result["turnover"] = round(result["turnover"] * 100, 4)  # 新浪换手率为小数，转百分比
            # 计算涨跌幅
            if len(df) >= 2:
                prev_close = _f(df.iloc[-2].get("close"))
                cur_close  = result["price"]
                if prev_close and cur_close and prev_close > 0:
                    result["change_pct"] = round((cur_close / prev_close - 1) * 100, 2)
    except Exception as e:
        logger.debug(f"新浪日K失败 {code}: {e}")

    # ── 2. 百度估值 → PE(TTM) / PB ──────────────────────────────
    try:
        df_pe = ak.stock_zh_valuation_baidu(symbol=code, indicator="市盈率(TTM)")
        if df_pe is not None and not df_pe.empty:
            result["pe_dynamic"] = _f(df_pe.iloc[-1]["value"])
    except Exception as e:
        logger.debug(f"百度PE失败 {code}: {e}")

    try:
        df_pb = ak.stock_zh_valuation_baidu(symbol=code, indicator="市净率")
        if df_pb is not None and not df_pb.empty:
            result["pb"] = _f(df_pb.iloc[-1]["value"])
    except Exception as e:
        logger.debug(f"百度PB失败 {code}: {e}")

    _save(f"quote_{code}", result)
    return result

def get_a_stock_fundamentals(code: str) -> dict:
    """A股基本面：ROE/净利润增速/营收增速 — 三层 fallback 保证覆盖率"""
    cached = _load(f"fund_{code}", hours=8)
    if cached: return cached

    result = {"code": code}

    def _pct(v):
        if v is False or v is None: return None
        return _f(str(v).replace("%", ""))

    def _yoy(v):
        if v is False or v is None: return None
        s = str(v).replace("%", "").replace("亿", "").replace("万", "")
        return _f(s)

    # ── Layer 1: 同花顺按报告期（最新季报，覆盖主板+科创+创业）──
    try:
        df = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
        if not df.empty:
            # 数据从旧到新，取最新一行（iloc[-1]）
            latest = df.iloc[-1]
            result.update({
                "roe":          _pct(latest.get("净资产收益率")),
                "gross_margin": _pct(latest.get("销售毛利率")),
                "net_margin":   _pct(latest.get("销售净利率")),
                "debt_ratio":   _pct(latest.get("资产负债率")),
                "revenue_yoy":  _yoy(latest.get("营业总收入同比增长率")),
                "profit_yoy":   _yoy(latest.get("净利润同比增长率")),
                "eps":          _f(str(latest.get("基本每股收益", ""))),
                "report_date":  str(latest.get("报告期", "")),
                "data_source":  "ths_quarterly",
            })
            # 若最新期增速为空（如季报未披露），往前取一期
            if result.get("profit_yoy") is None and len(df) >= 2:
                prev = df.iloc[-2]
                result["profit_yoy"]   = _yoy(prev.get("净利润同比增长率"))
                result["revenue_yoy"]  = _yoy(prev.get("营业总收入同比增长率"))
                if result.get("roe") is None:
                    result["roe"] = _pct(prev.get("净资产收益率"))
            if result.get("roe") is not None or result.get("profit_yoy") is not None:
                _save(f"fund_{code}", result)
                return result
    except Exception as e:
        logger.debug(f"Layer1 财务摘要失败 {code}: {e}")

    # ── Layer 2: 旧接口 stock_financial_analysis_indicator（主板覆盖好）
    try:
        df2 = ak.stock_financial_analysis_indicator(symbol=code)
        if not df2.empty:
            r = df2.iloc[0]
            result.update({
                "roe":          _f(r.get("净资产收益率(%)")),
                "gross_margin": _f(r.get("销售毛利率(%)")),
                "net_margin":   _f(r.get("总资产净利率(%)")),
                "debt_ratio":   _f(r.get("资产负债率(%)")),
                "revenue_yoy":  _f(r.get("主营业务收入增长率(%)")),
                "profit_yoy":   _f(r.get("净利润增长率(%)")),
                "eps":          _f(r.get("基本每股收益(元)")),
                "data_source":  "ak_indicator",
            })
            if result.get("roe") is not None or result.get("profit_yoy") is not None:
                _save(f"fund_{code}", result)
                return result
    except Exception as e:
        logger.debug(f"Layer2 财务指标失败 {code}: {e}")

    # ── Layer 3: 从全量行情快照提取 PE/PB（至少保证估值分有数据）
    try:
        spot = _get_spot_df()
        row = spot[spot["代码"] == code]
        if not row.empty:
            r = row.iloc[0]
            result.update({
                "pe_spot":     _f(r.get("市盈率-动态")),
                "pb_spot":     _f(r.get("市净率")),
                "data_source": "spot_only",
            })
    except Exception:
        pass

    if result.get("roe") is None and result.get("profit_yoy") is None:
        result["data_missing"] = True

    _save(f"fund_{code}", result)
    return result

def get_a_stock_history(code: str, days: int = 250) -> pd.DataFrame:
    """A股历史行情（日K）：优先东方财富，fallback 新浪"""
    cached = _load(f"hist_{code}", hours=8)
    if cached:
        df = pd.DataFrame(cached)
        df["date"] = pd.to_datetime(df["date"])
        return df

    # ── 主接口：东方财富 ──────────────────────────────────────
    try:
        end   = date.today().strftime("%Y%m%d")
        start = (date.today() - timedelta(days=days + 50)).strftime("%Y%m%d")
        df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                start_date=start, end_date=end, adjust="qfq")
        df = df.rename(columns={
            "日期": "date", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume",
            "涨跌幅": "change_pct", "换手率": "turnover"
        })
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").tail(days).reset_index(drop=True)
        _save(f"hist_{code}", df.to_dict("records"))
        return df
    except Exception:
        pass

    # ── Fallback：新浪 ────────────────────────────────────────
    try:
        prefix = "sh" if code.startswith("6") else ("bj" if code.startswith("8") else "sz")
        df = ak.stock_zh_a_daily(symbol=prefix + code, adjust="qfq")
        df = df.reset_index()  # 日期在索引里，转成列
        # 索引列可能叫 "date" 或 "index"，统一重命名
        if "date" not in df.columns:
            df = df.rename(columns={df.columns[0]: "date"})
        df = df.rename(columns={"close": "close", "open": "open",
                                 "high": "high", "low": "low", "volume": "volume"})
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").tail(days).reset_index(drop=True)
        if "turnover" in df.columns and df["turnover"].max() < 1:
            df["turnover"] = (df["turnover"] * 100).round(4)
        _save(f"hist_{code}", df.to_dict("records"))
        return df
    except Exception as e:
        logger.error(f"A股历史失败 {code}: {e}")
        return pd.DataFrame()

def get_a_stock_fund_flow(code: str) -> dict:
    """A股资金流向（主力/超大单净流入）"""
    cached = _load(f"flow_{code}", hours=2)
    if cached: return cached
    try:
        df = ak.stock_individual_fund_flow(stock=code, market="sh" if code.startswith("6") else "sz")
        if df.empty: return {}
        r = df.iloc[-1]
        result = {
            "date":              str(r.get("日期", "")),
            "main_net_inflow":   _f(r.get("主力净流入-净额")),
            "main_net_ratio":    _f(r.get("主力净流入-净占比")),
            "super_net_inflow":  _f(r.get("超大单净流入-净额")),
            "retail_net_inflow": _f(r.get("散户净流入-净额")),
        }
        _save(f"flow_{code}", result)
        return result
    except Exception as e:
        logger.error(f"资金流向失败 {code}: {e}")
        return {}

def get_a_stock_news(code: str, name: str = "", limit: int = 10) -> list[dict]:
    """获取个股相关新闻"""
    cached = _load(f"news_{code}", hours=2)
    if cached: return cached
    try:
        df = ak.stock_news_em(symbol=code)
        news = []
        for _, row in df.head(limit).iterrows():
            news.append({
                "title":    str(row.get("新闻标题", "")),
                "source":   str(row.get("新闻来源", "")),
                "time":     str(row.get("发布时间", "")),
                "url":      str(row.get("新闻链接", "")),
                "content":  str(row.get("新闻内容", ""))[:500],
            })
        _save(f"news_{code}", news)
        return news
    except Exception as e:
        logger.error(f"个股新闻失败 {code}: {e}")
        return []

# ── 北向资金 ──────────────────────────────────────────────────
def get_north_flow_today() -> dict:
    """北向资金今日净流入"""
    cached = _load("north_flow", hours=1)
    if cached: return cached
    try:
        df = ak.stock_em_hsgt_north_net_flow_in(indicator="今日")
        result = {}
        for _, row in df.iterrows():
            result[str(row.iloc[0])] = _f(row.iloc[1])
        _save("north_flow", result)
        return result
    except Exception as e:
        logger.error(f"北向资金失败: {e}")
        return {}

# ── 美股（yfinance） ─────────────────────────────────────────
def get_us_stock_info(ticker: str) -> dict:
    """美股基本信息与行情"""
    cached = _load(f"us_{ticker}", hours=4)
    if cached: return cached
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.info
        hist = t.history(period="1y")
        result = {
            "ticker":       ticker,
            "name":         info.get("longName", ticker),
            "sector":       info.get("sector", "--"),
            "price":        info.get("currentPrice") or info.get("regularMarketPrice"),
            "pe":           info.get("trailingPE"),
            "forward_pe":   info.get("forwardPE"),
            "pb":           info.get("priceToBook"),
            "roe":          round(info.get("returnOnEquity", 0) * 100, 2) if info.get("returnOnEquity") else None,
            "revenue_yoy":  round(info.get("revenueGrowth", 0) * 100, 2) if info.get("revenueGrowth") else None,
            "profit_yoy":   round(info.get("earningsGrowth", 0) * 100, 2) if info.get("earningsGrowth") else None,
            "market_cap":   info.get("marketCap"),
            "52w_high":     info.get("fiftyTwoWeekHigh"),
            "52w_low":      info.get("fiftyTwoWeekLow"),
            "analyst_target": info.get("targetMeanPrice"),
            "hist_len":     len(hist),
        }
        _save(f"us_{ticker}", result)
        return result
    except Exception as e:
        logger.error(f"美股信息失败 {ticker}: {e}")
        return {}

def get_us_stock_history(ticker: str, days: int = 250) -> pd.DataFrame:
    """美股历史行情"""
    cached = _load(f"us_hist_{ticker}", hours=8)
    if cached:
        df = pd.DataFrame(cached)
        df["date"] = pd.to_datetime(df["date"])
        return df
    try:
        import yfinance as yf
        df = yf.Ticker(ticker).history(period="1y")
        df = df.reset_index()
        df = df.rename(columns={"Date": "date", "Open": "open", "High": "high",
                                 "Low": "low", "Close": "close", "Volume": "volume"})
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df[["date","open","high","low","close","volume"]].tail(days)
        _save(f"us_hist_{ticker}", df.to_dict("records"))
        return df
    except Exception as e:
        logger.error(f"美股历史失败 {ticker}: {e}")
        return pd.DataFrame()

# ── 热门板块/概念板块排行 ────────────────────────────────────
def get_sector_ranking() -> pd.DataFrame:
    """获取行业板块今日涨跌排行"""
    cached = _load("sector_rank", hours=1)
    if cached: return pd.DataFrame(cached)
    try:
        df = ak.stock_board_industry_summary_ths()
        df = df.rename(columns={
            "板块": "sector", "涨跌幅": "change_pct",
            "上涨家数": "up_count", "下跌家数": "down_count",
            "净流入": "net_inflow", "总成交额": "total_amount",
            "领涨股": "top_stock", "领涨股-涨跌幅": "top_stock_chg",
        })
        _save("sector_rank", df.to_dict("records"))
        return df
    except Exception as e:
        logger.error(f"板块排行失败: {e}")
        return pd.DataFrame()

def _f(val) -> float | None:
    try:
        return round(float(str(val).replace("%","").replace(",","")), 4)
    except: return None
