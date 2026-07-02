"""
投资智能助手 — 单文件入口，用 st.tabs() 切换基金筛选 / 选股两个功能
运行方式: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os, time

sys.path.insert(0, os.path.dirname(__file__))

from collector.data_fetcher import (
    get_fund_list, get_fund_nav_history,
    get_fund_metrics, get_fund_holdings, get_market_index,
)
from collector.stock_fetcher import (
    get_a_stock_list, get_a_stock_quote, get_a_stock_fundamentals,
    get_a_stock_history, get_a_stock_fund_flow, get_a_stock_news,
    get_us_stock_info, get_us_stock_history, get_sector_ranking,
    get_sector_stocks,
)
from analysis.pipeline import analyze_fund, reset_heat_cache
from analysis.technical import analyze_technical
from analysis.fundamental import analyze_fundamental
from analysis.scoring import _build_warnings
from analysis.stock_analyzer import (
    score_valuation, score_growth, score_technical,
    score_capital, combine_scores, StockScore, SECTOR_PE,
)
from analysis.news_analyzer import analyze_news_sentiment
from analysis.market_heat import get_market_heat, heat_score_to_stock_adj

# ── 全局页面配置（只调用一次）────────────────────────────────
st.set_page_config(
    page_title="投资智能助手",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.big-score { font-size:2.2rem; font-weight:bold; }
.score-green  { color:#52c41a; }
.score-orange { color:#faad14; }
.score-red    { color:#ff4d4f; }
.news-pos { border-left:3px solid #52c41a; padding-left:8px; margin:4px 0; }
.news-neg { border-left:3px solid #ff4d4f; padding-left:8px; margin:4px 0; }
.news-neu { border-left:3px solid #8c8c8c; padding-left:8px; margin:4px 0; }
div[data-testid="stMetricValue"] { font-size: 1.2rem !important; }
</style>
""", unsafe_allow_html=True)

US_WATCHLIST = {
    "AAPL":"苹果","MSFT":"微软","NVDA":"英伟达","GOOGL":"谷歌",
    "AMZN":"亚马逊","META":"Meta","TSLA":"特斯拉","BABA":"阿里巴巴",
    "TSM":"台积电","NFLX":"奈飞","AMD":"AMD","INTC":"英特尔",
}

# ════════════════════════════════════════════════════════════
#  所有辅助函数（必须在 Tab 块之前定义）
# ════════════════════════════════════════════════════════════

def _render_fund_detail(fund_code: str, fund_name: str = ""):
    st.markdown(f"### 🔍 基金详情：{fund_code} {fund_name}")
    with st.spinner("获取数据..."):
        nav_df   = get_fund_nav_history(fund_code, days=365)
        metrics  = get_fund_metrics(fund_code)
        holdings = get_fund_holdings(fund_code)
        metrics["fund_code"] = fund_code
    if nav_df.empty:
        st.error("无法获取净值数据，请确认基金代码正确"); return

    tech  = analyze_technical(nav_df["nav"], fund_code=fund_code)
    fund_ = analyze_fundamental(nav_df, extra_metrics=metrics)
    total = round(tech.score * 0.45 + fund_.score * 0.55, 1)

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("当前净值",  f"{tech.current_nav:.4f}")
    c2.metric("综合评分",  str(total))
    c3.metric("技术评分",  str(tech.score))
    c4.metric("基本面评分", str(fund_.score))
    c5.metric("基金经理",  metrics.get("manager_name","--"))

    col_c, col_i = st.columns([3,1])
    with col_c:
        nav   = nav_df["nav"].astype(float)
        dates = nav_df["nav_date"]
        fig   = go.Figure()
        fig.add_trace(go.Scatter(x=dates, y=nav, name="净值", line=dict(color="#1890ff",width=1.5)))
        for w,color,lbl in [(5,"#52c41a","MA5"),(20,"#faad14","MA20"),(60,"#f5222d","MA60")]:
            fig.add_trace(go.Scatter(x=dates, y=nav.rolling(w).mean(), name=lbl,
                                     line=dict(color=color,width=1,dash="dot")))
        fig.update_layout(height=260, margin=dict(t=10,b=10,l=0,r=0),
                          legend=dict(orientation="h",y=1.02))
        st.plotly_chart(fig, use_container_width=True)

        ema12 = nav.ewm(span=12,adjust=False).mean()
        ema26 = nav.ewm(span=26,adjust=False).mean()
        dif   = ema12 - ema26; dea = dif.ewm(span=9,adjust=False).mean()
        hist_m = 2*(dif-dea)
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=dates, y=hist_m,
                              marker_color=["#f5222d" if v>=0 else "#52c41a" for v in hist_m], opacity=0.7))
        fig2.add_trace(go.Scatter(x=dates,y=dif,name="DIF",line=dict(color="#1890ff",width=1.5)))
        fig2.add_trace(go.Scatter(x=dates,y=dea,name="DEA",line=dict(color="#faad14",width=1.5)))
        fig2.update_layout(height=180, margin=dict(t=5,b=10,l=0,r=0),
                           legend=dict(orientation="h",y=1.02))
        st.plotly_chart(fig2, use_container_width=True)

    with col_i:
        def _card(label, val, note=""):
            st.markdown(f"<div style='padding:4px 0'><span style='color:#8c8c8c;font-size:.75rem'>{label}</span>"
                        f"<br><strong>{val}</strong>"
                        + (f" <span style='color:#8c8c8c;font-size:.7rem'>{note}</span>" if note else "")
                        + "</div>", unsafe_allow_html=True)
        _card("MA5",  f"{tech.ma5:.4f}")
        _card("MA20", f"{tech.ma20:.4f}")
        _card("RSI",  f"{tech.rsi_14}", "超卖✅" if tech.rsi_14<30 else ("超买⚠️" if tech.rsi_14>70 else "正常"))
        _card("MACD", "🟢金叉" if tech.macd_cross=="golden" else ("🔴死叉" if tech.macd_cross=="death" else "无信号"))
        _card("分位",  f"{tech.nav_percentile}%", "低位✅" if tech.nav_percentile<30 else ("高位⚠️" if tech.nav_percentile>70 else ""))
        _card("近1月", f"{fund_.return_1m}%" if fund_.return_1m else "--")
        _card("近1年", f"{fund_.return_1y}%" if fund_.return_1y else "--")
        _card("夏普",  f"{fund_.sharpe_ratio}" if fund_.sharpe_ratio else "--")
        _card("回撤",  f"{fund_.max_drawdown}%" if fund_.max_drawdown else "--")

    cr, cw = st.columns(2)
    with cr:
        st.markdown("**✅ 亮点**")
        for r in (tech.reasons + fund_.reasons) or ["暂无显著信号"]:
            st.markdown(f"- {r}")
    with cw:
        st.markdown("**⚠️ 风险**")
        for w in _build_warnings(tech, fund_):
            st.markdown(f"- {w}")

    if not holdings.empty:
        st.markdown("**前十大持仓**")
        st.dataframe(holdings.head(10), use_container_width=True)


def _scan_a(max_pe, min_roe, min_profit_yoy, sample_n, sector_kw) -> list[StockScore]:
    # 获取市场热度调整量（本次扫描共用）
    heat_adj, heat_reason = heat_score_to_stock_adj(_heat_score)

    # 按板块动态确定合理 PE 上限（用户设定值作为兜底参考）
    sector_pe_hi = SECTOR_PE.get(sector_kw, SECTOR_PE["默认"])[1] if sector_kw else None
    effective_pe_limit = max(max_pe, sector_pe_hi) if sector_pe_hi else max_pe

    with st.spinner("获取A股列表..."):
        if sector_kw:
            df_list = get_sector_stocks(sector_kw)
            if df_list.empty:
                _aliases = {
                    "半导体": ["半导体", "芯片", "集成电路", "存储", "封测"],
                    "新能源": ["新能源", "光伏", "风电", "储能", "锂电"],
                    "医药":   ["医药", "生物", "医疗", "制药", "CXO"],
                    "银行":   ["银行"],
                    "白酒":   ["白酒", "酿酒"],
                    "军工":   ["军工", "航空", "航天", "国防"],
                    "AI":     ["人工智能", "AI", "算力", "大模型", "机器学习"],
                    "汽车":   ["汽车", "整车", "新能源汽车"],
                }
                kw_pattern = "|".join(_aliases.get(sector_kw, [sector_kw]))
                df_list = get_a_stock_list()
                df_list = df_list[df_list["name"].str.contains(kw_pattern, na=False)]
            if df_list.empty:
                st.warning(f"未找到板块关键词「{sector_kw}」对应的股票，请换个关键词（如：银行、医药、新能源、半导体）")
                return []
            st.info(f"板块「{sector_kw}」共 {len(df_list)} 只股票，PE 上限自动调整为 {effective_pe_limit}")
        else:
            df_list = get_a_stock_list()
    if df_list.empty:
        st.error("获取股票列表失败"); return []
    df_list = df_list[~df_list["code"].str.startswith("8")]
    df_list = df_list[~df_list["name"].str.contains("ST|退", na=False)]
    if df_list.empty:
        st.warning("过滤后无有效股票"); return []
    import random
    sample = df_list.sample(min(sample_n, len(df_list)), random_state=42).to_dict("records")
    results = []
    bar = st.progress(0, text="扫描A股...")
    for i, row in enumerate(sample):
        code, name = row["code"], row["name"]
        bar.progress((i+1)/len(sample), text=f"[{i+1}/{len(sample)}] {code} {name}")
        try:
            quote = get_a_stock_quote(code) or {}
            pe, pb = quote.get("pe_dynamic"), quote.get("pb")
            # PE 过滤：有数据才过滤，None/负值（亏损）不直接排除
            if pe is not None and pe > 0 and pe > effective_pe_limit: continue
            fund = get_a_stock_fundamentals(code)
            roe  = fund.get("roe")
            # ROE/利润增速：有数据才过滤，数据缺失不排除（但会降置信度）
            if roe is not None and roe < min_roe: continue
            profit_yoy  = fund.get("profit_yoy")
            revenue_yoy = fund.get("revenue_yoy")
            if profit_yoy is not None and profit_yoy < min_profit_yoy: continue
            hist = get_a_stock_history(code, days=130)
            flow = get_a_stock_fund_flow(code)
            val_s, val_r, val_has = score_valuation(pe, pb, roe, profit_yoy, sector_kw or "默认")
            gro_s, gro_r, gro_has = score_growth(revenue_yoy, profit_yoy)
            tec_s, tec_r, tec_pct = score_technical(hist)
            cap_s, cap_r          = score_capital(flow, quote.get("turnover"))
            tot, sig, conf, dq    = combine_scores(val_s, gro_s, tec_s, cap_s,
                                                    val_has_data=val_has, gro_has_data=gro_has)
            # 加入市场热度调整（直接调整总分，不改各维度分）
            tot = round(max(0, min(100, tot + heat_adj)), 1)
            sig = "buy" if tot >= 63 else ("sell" if tot <= 37 else "hold")
            reasons_all = val_r+gro_r+tec_r[:2]+cap_r[:1]
            if heat_reason: reasons_all.append(f"【市场】{heat_reason}")
            results.append(StockScore(
                code=code, name=name, market="A",
                valuation_score=val_s, growth_score=gro_s,
                technical_score=tec_s, capital_score=cap_s, sentiment_score=_heat_score,
                total_score=tot, signal=sig, confidence=conf, data_quality=dq,
                pe=pe, pb=pb, roe=roe, profit_yoy=profit_yoy, revenue_yoy=revenue_yoy,
                price=quote.get("price"), change_pct=quote.get("change_pct"),
                main_net_inflow=flow.get("main_net_inflow"),
                price_percentile=tec_pct,
                reasons=reasons_all,
            ))
        except Exception as _ex:
            logger.warning(f"扫描 {code} {name} 异常: {_ex}")
        time.sleep(0.05)
    bar.empty()
    results.sort(key=lambda x: x.total_score, reverse=True)
    return results


def _scan_us(tickers: list[str]) -> list[StockScore]:
    heat_adj, heat_reason = heat_score_to_stock_adj(_heat_score)
    results = []
    bar = st.progress(0, text="分析美股...")
    for i, ticker in enumerate(tickers):
        bar.progress((i+1)/len(tickers), text=f"[{i+1}/{len(tickers)}] {ticker}")
        try:
            info = get_us_stock_info(ticker)
            if not info: continue
            hist = get_us_stock_history(ticker, days=130)
            pe, pb, roe = info.get("pe"), info.get("pb"), info.get("roe")
            profit_yoy  = info.get("profit_yoy")
            revenue_yoy = info.get("revenue_yoy")
            val_s, val_r, val_has = score_valuation(pe, pb, roe, profit_yoy, info.get("sector", "默认"))
            gro_s, gro_r, gro_has = score_growth(revenue_yoy, profit_yoy)
            tec_s, tec_r, tec_pct = score_technical(hist)
            tot, sig, conf, dq    = combine_scores(val_s, gro_s, tec_s, 50,
                                                    val_has_data=val_has, gro_has_data=gro_has)
            tot = round(max(0, min(100, tot + heat_adj)), 1)
            sig = "buy" if tot >= 63 else ("sell" if tot <= 37 else "hold")
            reasons_all = val_r+gro_r+tec_r[:2]
            if heat_reason: reasons_all.append(f"【市场】{heat_reason}")
            results.append(StockScore(
                code=ticker, name=info.get("name", ticker), market="US",
                valuation_score=val_s, growth_score=gro_s,
                technical_score=tec_s, capital_score=50, sentiment_score=_heat_score,
                total_score=tot, signal=sig, confidence=conf, data_quality=dq,
                pe=pe, pb=pb, roe=roe, profit_yoy=profit_yoy, revenue_yoy=revenue_yoy,
                price=info.get("price"), price_percentile=tec_pct, reasons=reasons_all,
            ))
        except Exception: pass
    bar.empty()
    results.sort(key=lambda x: x.total_score, reverse=True)
    return results


def _render_stock_list(results: list[StockScore]):
    top = results[:30]
    ok_cnt      = sum(1 for r in top if r.data_quality == "ok")
    partial_cnt = sum(1 for r in top if r.data_quality == "partial")
    missing_cnt = sum(1 for r in top if r.data_quality == "missing")
    st.success(f"扫描完成，共 **{len(results)}** 只达标，展示前 30")
    if missing_cnt or partial_cnt:
        st.warning(
            f"数据质量提示：完整 {ok_cnt} 只 ✅ | 部分缺失 {partial_cnt} 只 ⚠️ | 数据不足 {missing_cnt} 只 ❌  "
            "（财务数据缺失的个股评分参考价值有限，建议优先关注 ✅ 的结果）"
        )
    dq_map   = {"ok": "✅", "partial": "⚠️", "missing": "❌"}
    sig_map  = {"buy": "🔴买入", "hold": "🟡持有", "sell": "🟢卖出"}
    conf_map = {"high": "⬆️高", "medium": "➡️中", "low": "⬇️低"}
    rows = [{
        "代码": r.code, "名称": r.name, "综合": r.total_score,
        "估值": r.valuation_score, "成长": r.growth_score,
        "技术": r.technical_score, "资金": r.capital_score,
        "信号": sig_map.get(r.signal, r.signal),
        "置信": conf_map.get(r.confidence, r.confidence),
        "数据": dq_map.get(r.data_quality, "?"),
        "52周分位%": round(r.price_percentile, 0) if r.price_percentile is not None else None,
        "PE": round(r.pe, 1) if r.pe else None,
        "ROE%": round(r.roe, 1) if r.roe else None,
        "净利增速%": round(r.profit_yoy, 1) if r.profit_yoy else None,
        "价格": r.price or None, "今日%": r.change_pct or None,
    } for r in top]
    st.dataframe(
        pd.DataFrame(rows).style.background_gradient(subset=["综合"], cmap="RdYlGn", vmin=30, vmax=85),
        use_container_width=True, height=420,
    )
    cats = ["估值","成长","技术","资金","情感"]
    fig_r = go.Figure()
    for s in top[:5]:
        vals = [s.valuation_score,s.growth_score,s.technical_score,s.capital_score,s.sentiment_score]
        fig_r.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=cats+[cats[0]],
                                        fill="toself", name=f"{s.code} {s.name[:4]}", opacity=0.6))
    fig_r.update_layout(polar=dict(radialaxis=dict(range=[0,100])),
                        height=360, legend=dict(orientation="h",y=-0.15))
    st.plotly_chart(fig_r, use_container_width=True)
    st.markdown("---")
    options = [f"{r.code} · {r.name} ({r.total_score}分)" for r in top]
    chosen  = st.selectbox("查看个股详情 + AI新闻", ["请选择..."] + options, key="stock_detail_sel")
    if chosen != "请选择...":
        code   = chosen.split("·")[0].strip()
        picked = next((r for r in top if r.code == code), None)
        if picked:
            _render_stock_detail(picked)


def _render_stock_detail(s: StockScore):
    st.markdown(f"### {s.code} · {s.name} {'🇨🇳' if s.market=='A' else '🇺🇸'}")
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    color = "score-green" if s.total_score>=65 else ("score-orange" if s.total_score>=50 else "score-red")
    c1.markdown(f"<div class='big-score {color}'>{s.total_score}</div><div>综合</div>", unsafe_allow_html=True)
    c2.metric("估值", s.valuation_score)
    c3.metric("成长", s.growth_score)
    c4.metric("技术", s.technical_score)
    c5.metric("资金", s.capital_score)
    c6.metric("信号", {"buy":"🔴买入","hold":"🟡持有","sell":"🟢卖出"}.get(s.signal,s.signal))
    left, right = st.columns([3,2])
    with left:
        with st.spinner("获取历史行情..."):
            hist = get_a_stock_history(s.code,250) if s.market=="A" else get_us_stock_history(s.code,250)
        if not hist.empty:
            close, dates = hist["close"].astype(float), hist["date"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dates,y=close,name="价格",line=dict(color="#1890ff",width=1.5)))
            for w,c,lbl in [(5,"#52c41a","MA5"),(20,"#faad14","MA20"),(60,"#f5222d","MA60")]:
                if len(close)>=w:
                    fig.add_trace(go.Scatter(x=dates,y=close.rolling(w).mean(),name=lbl,
                                             line=dict(color=c,width=1,dash="dot")))
            fig.update_layout(height=250,margin=dict(t=10,b=10,l=0,r=0),
                              legend=dict(orientation="h",y=1.02))
            st.plotly_chart(fig, use_container_width=True)
            if "volume" in hist.columns:
                fig2 = go.Figure(go.Bar(x=dates,y=hist["volume"],opacity=0.6,marker_color="#1890ff"))
                fig2.update_layout(height=120,margin=dict(t=5,b=10,l=0,r=0))
                st.plotly_chart(fig2, use_container_width=True)
    with right:
        st.markdown("**核心指标**")
        for label,val in [("PE",s.pe),("PB",s.pb),("ROE%",s.roe),
                           ("净利增速%",s.profit_yoy),("营收增速%",s.revenue_yoy),
                           ("现价",s.price),("今日%",s.change_pct)]:
            st.markdown(
                f"<div style='padding:3px 0'><span style='color:#8c8c8c;font-size:.75rem'>{label}</span>"
                f"<br><strong>{val if val is not None else '--'}</strong></div>",
                unsafe_allow_html=True)
        st.markdown("**亮点/风险**")
        for r in s.reasons[:5]:
            st.markdown(f"- {r}")
    st.markdown("---")
    st.markdown("### 📰 最新新闻 · AI 情感分析")
    with st.spinner("抓取新闻 + AI 分析..."):
        news = get_a_stock_news(s.code,s.name,10) if s.market=="A" else _fetch_us_news(s.code)
        sen_score, annotated = analyze_news_sentiment(news, s.name)
    col_a, col_b = st.columns([1,3])
    bar_color = "#52c41a" if sen_score>=60 else ("#ff4d4f" if sen_score<40 else "#faad14")
    with col_a:
        st.markdown(
            f"<div style='text-align:center;padding:16px;background:#f5f5f5;border-radius:10px'>"
            f"<div style='font-size:2rem;font-weight:bold;color:{bar_color}'>{sen_score:.0f}</div>"
            f"<div style='color:#8c8c8c'>AI情感分</div></div>", unsafe_allow_html=True)
    with col_b:
        if annotated:
            summary = next((n.get("ai_summary","") for n in annotated if n.get("ai_summary")), "")
            if summary:
                st.info(f"📌 {summary}")
            for n in annotated[:6]:
                lbl = n.get("sentiment","neutral")
                css = "news-pos" if lbl=="positive" else ("news-neg" if lbl=="negative" else "news-neu")
                icon = "🟢" if lbl=="positive" else ("🔴" if lbl=="negative" else "⚪")
                st.markdown(
                    f"<div class='{css}'>{icon} <strong>{n['title']}</strong>"
                    f"<span style='color:#8c8c8c;font-size:.75rem'> {n.get('source','')} {n.get('time','')[:16]}</span></div>",
                    unsafe_allow_html=True)
        else:
            st.info("暂无新闻数据")


def _fetch_us_news(ticker: str) -> list[dict]:
    try:
        import yfinance as yf
        return [{"title":n.get("title",""),"time":"","source":n.get("publisher",""),
                 "content":"","url":n.get("link","")} for n in (yf.Ticker(ticker).news or [])[:10]]
    except Exception:
        return []


# ════════════════════════════════════════════════════════════
#  顶部标题 + 市场热度仪表盘
# ════════════════════════════════════════════════════════════
st.title("💹 投资智能助手")
st.caption("数据来源：东方财富 · Yahoo Finance · Claude AI | 仅供参考，不构成投资建议")

# 市场热度仪表盘（全局，基金和股票共用）
try:
    with st.spinner("获取市场热度..."):
        _heat = get_market_heat()
except Exception as _e:
    _heat = {
        "heat_score": 50, "level": "中性",
        "description": f"市场数据获取失败（{_e}），使用默认值",
        "signals": [], "index_change": 0.0,
        "north_flow": None, "advance_decline": None, "market_turnover": None,
        "index_trend": "--",
    }

_heat_score = _heat.get("heat_score", 50)
_heat_level = _heat.get("level", "中性")
_heat_color = (
    "#ff4d4f" if _heat_score >= 75 else
    "#faad14" if _heat_score >= 60 else
    "#52c41a" if _heat_score >= 40 else
    "#1890ff" if _heat_score >= 25 else
    "#722ed1"
)
_heat_icon = "🔥" if _heat_score >= 75 else ("☀️" if _heat_score >= 60 else
             ("🌤" if _heat_score >= 40 else ("🌧" if _heat_score >= 25 else "❄️")))

with st.expander(f"{_heat_icon} 市场热度：**{_heat_level}** （{_heat_score:.0f}/100）  —  {_heat.get('description','')}",
                 expanded=(_heat_score >= 70 or _heat_score <= 30)):
    hc1, hc2, hc3, hc4, hc5 = st.columns(5)
    hc1.metric("热度综合分", f"{_heat_score:.0f}", help="0极冷～100过热，影响基金/股票综合评分")
    hc2.metric("大盘涨跌", f"{_heat.get('index_change', 0):+.2f}%",
               _heat.get("index_trend", "--"))
    north = _heat.get("north_flow")
    hc3.metric("北向资金", f"{north:+.1f}亿" if north is not None else "--",
               "流入" if (north or 0) > 0 else ("流出" if (north or 0) < 0 else "--"))
    ad = _heat.get("advance_decline")
    hc4.metric("涨跌比", f"{ad:.2f}" if ad is not None else "--", help="上涨家数/下跌家数")
    mt = _heat.get("market_turnover")
    hc5.metric("市场换手率", f"{mt:.2f}%" if mt is not None else "--")
    if _heat.get("signals"):
        for sig in _heat["signals"]:
            st.markdown(f"- {sig}")

st.markdown("---")
# ════════════════════════════════════════════════════════════
#  快速查询（sidebar + dialog）— 必须在 tabs 之外定义，任何 tab 下均生效
# ════════════════════════════════════════════════════════════

def _is_fund_code(c):
    return c.isdigit() and len(c) == 6 and c[0] in ("1", "5") or (
           c.isdigit() and len(c) == 6 and c[0] == "0" and c[1] in ("0","2","8","9"))
def _is_a_stock(c):
    return c.isdigit() and len(c) == 6 and c[0] in ("0", "3", "6", "8", "9")
def _is_us_stock(c):
    return c.isalpha() and 1 <= len(c) <= 6

@st.dialog("📈 快速查询 · 股票", width="large")
def _quick_stock_dialog(qc: str):
    if _is_a_stock(qc):
        with st.spinner(f"查询A股 {qc}..."):
            quote    = get_a_stock_quote(qc) or {}
            fund_d   = get_a_stock_fundamentals(qc)
            hist     = get_a_stock_history(qc, 250)
            flow     = get_a_stock_fund_flow(qc)
        stock_name = qc
        try:
            _a_list = get_a_stock_list()
            _row = _a_list[_a_list["code"] == qc]
            if not _row.empty:
                stock_name = _row.iloc[0]["name"]
        except Exception:
            pass
        if hist.empty and not quote.get("price"):
            st.error(f"未找到A股代码 {qc}，请确认代码正确")
        else:
            pe  = quote.get("pe_dynamic")
            pb  = quote.get("pb")
            roe = fund_d.get("roe")
            profit_yoy  = fund_d.get("profit_yoy")
            revenue_yoy = fund_d.get("revenue_yoy")
            val_s, val_r, val_has = score_valuation(pe, pb, roe, profit_yoy)
            gro_s, gro_r, gro_has = score_growth(revenue_yoy, profit_yoy)
            tec_s, tec_r, tec_pct = score_technical(hist)
            cap_s, cap_r          = score_capital(flow, quote.get("turnover"))
            tot, sig, conf, dq    = combine_scores(val_s, gro_s, tec_s, cap_s,
                                                    val_has_data=val_has, gro_has_data=gro_has)
            s = StockScore(
                code=qc, name=stock_name, market="A",
                valuation_score=val_s, growth_score=gro_s,
                technical_score=tec_s, capital_score=cap_s, sentiment_score=_heat_score,
                total_score=tot, signal=sig, confidence=conf, data_quality=dq,
                pe=pe, pb=pb, roe=roe, profit_yoy=profit_yoy, revenue_yoy=revenue_yoy,
                price=quote.get("price"), change_pct=quote.get("change_pct"),
                main_net_inflow=flow.get("main_net_inflow"),
                price_percentile=tec_pct,
                reasons=val_r + gro_r + tec_r[:2] + cap_r[:1],
            )
            _render_stock_detail(s)
    elif _is_us_stock(qc):
        with st.spinner(f"查询美股 {qc}..."):
            info = get_us_stock_info(qc)
            hist = get_us_stock_history(qc, 250)
        if info:
            pe, pb, roe = info.get("pe"), info.get("pb"), info.get("roe")
            profit_yoy = info.get("profit_yoy"); revenue_yoy = info.get("revenue_yoy")
            val_s, val_r, val_has = score_valuation(pe, pb, roe, profit_yoy, info.get("sector", "默认"))
            gro_s, gro_r, gro_has = score_growth(revenue_yoy, profit_yoy)
            tec_s, tec_r, tec_pct = score_technical(hist)
            tot, sig, conf, dq    = combine_scores(val_s, gro_s, tec_s, 50,
                                                    val_has_data=val_has, gro_has_data=gro_has)
            s = StockScore(
                code=qc, name=info.get("name", qc), market="US",
                valuation_score=val_s, growth_score=gro_s,
                technical_score=tec_s, capital_score=50, sentiment_score=50,
                total_score=tot, signal=sig, confidence=conf, data_quality=dq,
                pe=pe, pb=pb, roe=roe, profit_yoy=profit_yoy, revenue_yoy=revenue_yoy,
                price=info.get("price"), price_percentile=tec_pct, reasons=val_r+gro_r+tec_r[:2],
            )
            _render_stock_detail(s)
        else:
            st.error(f"未找到美股 {qc}，请确认 Ticker 正确")
    else:
        st.warning("请输入6位A股代码或英文美股Ticker（如 AAPL）")

@st.dialog("💰 快速查询 · 基金", width="large")
def _quick_fund_dialog(qc: str):
    if _is_fund_code(qc):
        _render_fund_detail(qc)
    else:
        st.warning("请输入6位基金代码（如 110020、000001）")

with st.sidebar:
    st.markdown("## ⚙️ 基金筛选配置")
    fund_types = st.multiselect(
        "基金类型",
        ["股票型", "混合型", "指数型", "债券型", "ETF"],
        default=["股票型", "混合型", "指数型"],
    )
    sample_size = st.slider("分析基金数量", 20, 200, 50, step=10)
    min_score   = st.slider("最低评分阈值", 40, 80, 55)
    st.markdown("---")
    st.markdown("**快速查询 · 基金**")
    st.caption("6位基金代码，如 110020、000001")
    quick_fund = st.text_input("基金代码", placeholder="如 110020", key="quick_fund_code")
    if st.button("查询基金", key="quick_fund_btn", use_container_width=True) and quick_fund.strip():
        st.session_state["_quick_fund_code"] = quick_fund.strip()

    st.markdown("**快速查询 · 股票**")
    st.caption("A股6位代码 或 美股Ticker，如 600519、AAPL")
    quick_stock = st.text_input("股票代码", placeholder="如 600519 / AAPL", key="quick_stock_code")
    if st.button("查询股票", key="quick_stock_btn", use_container_width=True) and quick_stock.strip():
        st.session_state["_quick_stock_code"] = quick_stock.strip().upper()

# 触发弹窗（tabs 之前，任何 tab 下都生效）
if st.session_state.get("_quick_fund_code"):
    _qc = st.session_state.pop("_quick_fund_code")
    _quick_fund_dialog(_qc)

if st.session_state.get("_quick_stock_code"):
    _qc = st.session_state.pop("_quick_stock_code")
    _quick_stock_dialog(_qc)

tab_fund, tab_stock = st.tabs(["📈 基金筛选", "🔎 智能选股"])

# ════════════════════════════════════════════════════════════
#  TAB 1：基金筛选
# ════════════════════════════════════════════════════════════
with tab_fund:

    # 市场指数
    st.markdown("### 📊 今日市场概览")
    with st.spinner("获取指数..."):
        indices = get_market_index()
    cols = st.columns(len(indices))
    for col, (name, data) in zip(cols, indices.items()):
        close = data.get("close", "--")
        chg   = data.get("change_pct", 0)
        if isinstance(chg, (int, float)):
            col.metric(name, str(close),
                       f"{'+' if chg>=0 else ''}{chg}%",
                       delta_color="normal" if chg >= 0 else "inverse")
        else:
            col.metric(name, str(close))

    st.markdown("---")

    # 板块涨跌榜
    with st.spinner("获取板块数据..."):
        df_sec_fund = get_sector_ranking()
    if not df_sec_fund.empty and "change_pct" in df_sec_fund.columns:
        st.markdown("### 📊 今日板块涨跌")
        _top = df_sec_fund.nlargest(10, "change_pct")[["sector","change_pct","up_count","down_count"]].reset_index(drop=True)
        _bot = df_sec_fund.nsmallest(10, "change_pct")[["sector","change_pct","up_count","down_count"]].reset_index(drop=True)
        col_top, col_bot = st.columns(2)
        with col_top:
            st.caption("🔴 涨幅榜 TOP 10")
            fig_top = px.bar(_top[::-1], x="change_pct", y="sector", orientation="h",
                             text="change_pct", color="change_pct",
                             color_continuous_scale=["#ffb3b3","#f5222d"],
                             labels={"change_pct":"涨跌幅%","sector":""})
            fig_top.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_top.update_layout(height=320, margin=dict(t=10,b=10,l=0,r=40),
                                  showlegend=False, coloraxis_showscale=False,
                                  yaxis=dict(tickfont=dict(size=11)))
            st.plotly_chart(fig_top, use_container_width=True)
        with col_bot:
            st.caption("🟢 跌幅榜 TOP 10")
            fig_bot = px.bar(_bot, x="change_pct", y="sector", orientation="h",
                             text="change_pct", color="change_pct",
                             color_continuous_scale=["#52c41a","#b7eb8f"],
                             labels={"change_pct":"涨跌幅%","sector":""})
            fig_bot.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_bot.update_layout(height=320, margin=dict(t=10,b=10,l=0,r=40),
                                  showlegend=False, coloraxis_showscale=False,
                                  yaxis=dict(tickfont=dict(size=11)))
            st.plotly_chart(fig_bot, use_container_width=True)


    st.markdown("### 🏆 智能筛选推荐")
    run_btn = st.button("🔍 开始扫描基金", type="primary", key="fund_scan")

    if run_btn or "fund_results" not in st.session_state:
        reset_heat_cache()  # 强制重取本轮市场热度
        all_funds = []
        for ft in (fund_types or ["股票型"]):
            df = get_fund_list(ft, limit=max(50, sample_size // max(len(fund_types),1)))
            all_funds.extend(df.to_dict("records"))
        if all_funds:
            import random; random.shuffle(all_funds)
            sample = all_funds[:sample_size]
            bar = st.progress(0, text="扫描中...")
            results = []
            for i, f in enumerate(sample):
                code  = f.get("fund_code","")
                name  = f.get("fund_name","") or code
                ftype = f.get("fund_type","")
                r = analyze_fund(code, name, ftype)
                if r: results.append(r)
                bar.progress((i+1)/len(sample), text=f"[{i+1}/{len(sample)}] {name}")
                time.sleep(0.05)
            bar.empty()
            results.sort(key=lambda x: x.total_score, reverse=True)
            st.session_state.fund_results = results

    results  = st.session_state.get("fund_results", [])
    filtered = [r for r in results if r.total_score >= min_score]

    if filtered:
        st.success(f"共 **{len(filtered)}** 只达标基金（评分 ≥ {min_score}）")
        rows = []
        for r in filtered:
            pct = r.nav_percentile
            pct_tag = ("🟢低位" if pct is not None and pct < 25 else
                       ("🔴高位" if pct is not None and pct > 75 else ""))
            rows.append({
                "代码": r.fund_code, "名称": r.fund_name, "类型": r.fund_type,
                "综合评分": r.total_score, "技术": r.technical_score, "基本面": r.fundamental_score,
                "信号": {"buy":"🔴买入","hold":"🟡持有","sell":"🟢卖出"}.get(r.signal,r.signal),
                "周期": {"short":"短","medium":"中","long":"长"}.get(r.hold_period,""),
                "近6月分位%": round(pct, 0) if pct is not None else None,
                "近1月%": r.return_1m or None, "近1年%": r.return_1y or None,
                "夏普": r.sharpe_ratio or None, "回撤%": r.max_drawdown or None,
            })
        st.dataframe(
            pd.DataFrame(rows).style.background_gradient(subset=["综合评分"], cmap="RdYlGn", vmin=30, vmax=85),
            use_container_width=True, height=400,
        )
        options = [f"{r.fund_code} · {r.fund_name} ({r.total_score}分)" for r in filtered[:20]]
        chosen = st.selectbox("查看基金详情", ["请选择..."] + options, key="fund_detail_sel")
        if chosen != "请选择...":
            code = chosen.split("·")[0].strip()
            fname = chosen.split("·")[1].split("(")[0].strip()
            _render_fund_detail(code, fname)
    elif results:
        st.info(f"没有评分 ≥ {min_score} 的基金，请降低阈值")


# ════════════════════════════════════════════════════════════
#  TAB 2：智能选股
# ════════════════════════════════════════════════════════════
with tab_stock:

    st.markdown("### ⚙️ 选股配置")
    cfg_col1, cfg_col2 = st.columns([1, 2])

    with cfg_col1:
        market = st.radio("市场", ["A股", "美股"], horizontal=True, key="stock_market")

    with cfg_col2:
        if market == "A股":
            c1, c2, c3, c4 = st.columns(4)
            max_pe         = c1.number_input("最大PE", 5, 500, 60)
            min_roe        = c2.number_input("最低ROE%", -50, 50, 0)
            min_profit_yoy = c3.number_input("净利增速%≥", -50, 200, -20)
            sample_n       = c4.number_input("抽样数量", 20, 300, 80)
            sector_kw      = st.text_input("板块关键词（可选）", placeholder="如：半导体、新能源", key="sector_kw")
        else:
            selected = st.multiselect(
                "选择美股标的",
                list(US_WATCHLIST.keys()),
                default=["AAPL","MSFT","NVDA","GOOGL","AMZN","META","TSLA"],
                format_func=lambda x: f"{x} {US_WATCHLIST.get(x,'')}",
            )
            custom = st.text_input("手动输入 Ticker（逗号分隔）", placeholder="如：PLTR,SNOW", key="us_custom")
            if custom:
                selected += [t.strip().upper() for t in custom.split(",") if t.strip()]

    # 板块涨跌（A股）
    if market == "A股":
        with st.expander("📊 今日板块涨跌", expanded=True):
            with st.spinner("获取板块数据..."):
                df_sec = get_sector_ranking()
            if not df_sec.empty and "change_pct" in df_sec.columns:
                col_map, col_rank = st.columns([3, 2])
                with col_map:
                    st.caption("板块热力图（面积=成交额，颜色=涨跌幅）")
                    fig_sec = px.treemap(
                        df_sec.head(40), path=["sector"],
                        values="total_amount" if "total_amount" in df_sec.columns else None,
                        color="change_pct",
                        color_continuous_scale=["#52c41a","#ffffff","#f5222d"],
                        color_continuous_midpoint=0,
                        custom_data=["change_pct"],
                    )
                    fig_sec.update_traces(
                        texttemplate="<b>%{label}</b><br>%{customdata[0]:.2f}%"
                    )
                    fig_sec.update_layout(height=340, margin=dict(t=10,b=0),
                                          coloraxis_showscale=False)
                    st.plotly_chart(fig_sec, use_container_width=True)
                with col_rank:
                    has_top = "top_stock" in df_sec.columns
                    _top5 = df_sec.nlargest(5, "change_pct").reset_index(drop=True)
                    _bot5 = df_sec.nsmallest(5, "change_pct").reset_index(drop=True)
                    st.caption("🔴 涨幅前5")
                    for _, r in _top5.iterrows():
                        extra = f"　{r['top_stock']} {r['top_stock_chg']:+.1f}%" if has_top else ""
                        st.markdown(f"**{r['sector']}** `+{r['change_pct']:.2f}%` ↑{int(r['up_count'])}只{extra}")
                    st.caption("🟢 跌幅前5")
                    for _, r in _bot5.iterrows():
                        extra = f"　{r['top_stock']} {r['top_stock_chg']:+.1f}%" if has_top else ""
                        st.markdown(f"**{r['sector']}** `{r['change_pct']:.2f}%` ↓{int(r['down_count'])}只{extra}")
            elif df_sec.empty:
                st.warning("板块数据暂时不可用")

    st.markdown("---")
    scan_btn = st.button(f"🚀 开始扫描{market}股票", type="primary", key="stock_scan")
    cache_key = f"stock_{market}"

    if scan_btn:
        if market == "A股":
            st.session_state[cache_key] = _scan_a(max_pe, min_roe, min_profit_yoy, int(sample_n), sector_kw)
        else:
            st.session_state[cache_key] = _scan_us(list(set(selected)))

    results = st.session_state.get(cache_key, [])
    if results:
        _render_stock_list(results)
