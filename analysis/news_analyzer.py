"""
新闻/财报/政策情感分析
- 有 API Key：调用 Claude 做深度分析
- 无 API Key：关键词规则打分（降级方案）
"""
import os, re, logging
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def _get_api_key() -> str:
    """优先从 Streamlit secrets 读取，回退到环境变量"""
    try:
        import streamlit as st
        key = st.secrets.get("ANTHROPIC_API_KEY", "")
        if key:
            return key.strip()
    except Exception:
        pass
    return os.getenv("ANTHROPIC_API_KEY", "").strip()


ANTHROPIC_API_KEY = _get_api_key()

# ── 正面/负面关键词词典 ───────────────────────────────────────
POSITIVE_KEYWORDS = [
    "业绩超预期", "大幅增长", "创历史新高", "净利润增长", "营收增长",
    "签订合同", "获得订单", "股东增持", "回购", "分红",
    "政策利好", "获批", "产品上市", "行业景气", "需求旺盛",
    "beat", "outperform", "strong growth", "record revenue", "buyback",
    "dividend", "upgrade", "raised guidance", "acquisition"
]
NEGATIVE_KEYWORDS = [
    "业绩下滑", "亏损", "净利润下降", "营收下滑", "减持", "质押",
    "监管处罚", "立案调查", "诉讼", "违规", "财务造假",
    "行业寒冬", "需求疲软", "产能过剩", "裁员", "债务违约",
    "miss", "downgrade", "cut guidance", "layoff", "investigation",
    "fraud", "default", "recall", "lawsuit", "SEC probe"
]

def analyze_news_sentiment(news_list: list[dict], stock_name: str = "") -> tuple[float, list]:
    """
    返回：(sentiment_score 0-100, annotated_news_list)
    有 API Key 时用 Claude，否则用关键词规则
    """
    if not news_list:
        return 50.0, []

    if ANTHROPIC_API_KEY:
        return _analyze_with_claude(news_list, stock_name)
    else:
        return _analyze_with_rules(news_list)


def _analyze_with_claude(news_list: list[dict], stock_name: str) -> tuple[float, list]:
    """用 Claude API 做情感分析"""
    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=ANTHROPIC_API_KEY)

        # 把新闻整理成文本
        news_text = "\n".join([
            f"{i+1}. [{n.get('time','')}] {n.get('title','')} — {n.get('source','')}"
            for i, n in enumerate(news_list[:8])
        ])

        prompt = f"""你是一位专业的A股/美股投资分析师。
请分析以下关于【{stock_name}】的最新新闻，从投资角度评估整体情感。

新闻列表：
{news_text}

请按如下JSON格式输出（只输出JSON，不要多余文字）：
{{
  "overall_score": 0到100的整数（50=中性，>70=积极，<30=消极）,
  "summary": "一句话概括对股价的潜在影响（不超过50字）",
  "key_positive": ["最多2条积极因素"],
  "key_negative": ["最多2条消极/风险因素"],
  "news_tags": [{{"index": 1, "label": "positive/neutral/negative"}}]
}}"""

        resp = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}]
        )
        import json
        raw = resp.content[0].text.strip()
        # 提取JSON（防止有额外文字）
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        data = json.loads(m.group() if m else raw)

        score = float(data.get("overall_score", 50))
        summary = data.get("summary", "")
        tags = {t["index"]: t["label"] for t in data.get("news_tags", [])}

        annotated = []
        for i, n in enumerate(news_list[:8]):
            annotated.append({
                **n,
                "sentiment": tags.get(i + 1, "neutral"),
                "ai_summary": summary if i == 0 else "",
            })

        return score, annotated

    except Exception as e:
        logger.warning(f"Claude API 调用失败，降级到规则模式: {e}")
        return _analyze_with_rules(news_list)


def _analyze_with_rules(news_list: list[dict]) -> tuple[float, list]:
    """关键词规则情感打分（无 API Key 时使用）"""
    total_score = 0.0
    annotated = []

    for news in news_list[:8]:
        text = (news.get("title", "") + " " + news.get("content", "")).lower()
        pos = sum(1 for kw in POSITIVE_KEYWORDS if kw.lower() in text)
        neg = sum(1 for kw in NEGATIVE_KEYWORDS if kw.lower() in text)

        if pos > neg:
            label = "positive"
            item_score = min(80, 55 + pos * 8)
        elif neg > pos:
            label = "negative"
            item_score = max(20, 45 - neg * 8)
        else:
            label = "neutral"
            item_score = 50

        total_score += item_score
        annotated.append({**news, "sentiment": label, "ai_summary": ""})

    avg = round(total_score / len(annotated), 1) if annotated else 50.0
    return avg, annotated


def get_policy_news(sector: str = "", limit: int = 5) -> list[dict]:
    """抓取行业/宏观政策新闻（东方财富公告板）"""
    try:
        import akshare as ak
        df = ak.stock_notice_report(market="全部")
        if sector:
            df = df[df["标题"].str.contains(sector, na=False)]
        news = []
        for _, row in df.head(limit).iterrows():
            news.append({
                "title":  str(row.get("标题", "")),
                "time":   str(row.get("公告日期", "")),
                "source": "上市公司公告",
                "content": "",
            })
        return news
    except Exception:
        return []
