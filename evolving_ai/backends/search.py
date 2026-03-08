"""搜索后端：统一接口，DuckDuckGo + Bing 备用，带缓存。"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Protocol

import requests

logger = logging.getLogger(__name__)

# ── 结果类型 ────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    query: str
    snippets: list[str]
    current_time: str = ""
    source: str = "unknown"
    fetched_at: float = field(default_factory=time.time)

    def is_fresh(self, ttl_seconds: int) -> bool:
        return (time.time() - self.fetched_at) < ttl_seconds


# ── 协议 ────────────────────────────────────────────────────────────────────

class SearchBackend(Protocol):
    async def search(self, query: str, max_results: int = 5) -> SearchResult: ...


# ── 缓存 ────────────────────────────────────────────────────────────────────

_CACHE: dict[str, SearchResult] = {}

_TTL_RULES: list[tuple[tuple[str, ...], int]] = [
    (("股票", "股价", "A股", "港股", "美股", "期货", "汇率", "比特币", "加密货币"), 0),
    (("天气", "气温", "降雨", "台风", "地震"), 1800),
    (("新闻", "最新", "刚刚", "突发", "今天", "今日"), 300),
]
DEFAULT_TTL = 600


def _get_ttl(query: str) -> int:
    for keywords, ttl in _TTL_RULES:
        if any(kw in query for kw in keywords):
            return ttl
    return DEFAULT_TTL


# ── 工具函数 ─────────────────────────────────────────────────────────────────

_TAG_RE = re.compile(r"<[^>]+>")
_DDG_SNIPPET_RE = re.compile(r'class="result__snippet"[^>]*>(.*?)</a>', re.DOTALL)
_BING_SNIPPET_RE = re.compile(r'<p[^>]*>(.*?)</p>', re.DOTALL)
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


def _strip(html: str) -> str:
    return _TAG_RE.sub("", html).strip()


def _search_ddg(query: str, max_results: int) -> list[str]:
    resp = requests.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query, "b": "", "kl": "cn-zh"},
        headers=_HEADERS,
        timeout=8,
    )
    resp.raise_for_status()
    snippets = _DDG_SNIPPET_RE.findall(resp.text)
    return [_strip(s) for s in snippets[:max_results] if s.strip()]


def _search_bing(query: str, max_results: int) -> list[str]:
    resp = requests.get(
        "https://www.bing.com/search",
        params={"q": query, "setlang": "zh-CN"},
        headers=_HEADERS,
        timeout=8,
    )
    resp.raise_for_status()
    raw = _BING_SNIPPET_RE.findall(resp.text)
    results = [_strip(s) for s in raw if len(_strip(s)) > 20]
    return results[:max_results]


def _get_network_time() -> str:
    """从 HTTP 响应头获取网络时间，失败时回退到系统时间。"""
    from datetime import datetime, timezone, timedelta as td
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    try:
        resp = requests.head("https://www.baidu.com", timeout=3, allow_redirects=True)
        date_str = resp.headers.get("Date", "")
        if date_str:
            from email.utils import parsedate_to_datetime
            utc_dt = parsedate_to_datetime(date_str)
            cst = utc_dt.astimezone(timezone(td(hours=8)))
            return cst.strftime(f"%Y年%m月%d日 %H:%M，{weekdays[cst.weekday()]}")
    except Exception as e:
        logger.warning("网络时间获取失败: %s", e)
    now = __import__("datetime").datetime.now()
    return now.strftime(f"%Y年%m月%d日 %H:%M，{weekdays[now.weekday()]}")


_TIME_KEYWORDS = ("几点", "几号", "星期", "周几", "今天是", "现在时间", "日期")


# ── 主实现 ────────────────────────────────────────────────────────────────────

class WebSearchBackend:
    """DuckDuckGo 优先，Bing 备用，带 TTL 缓存。"""

    def __init__(self, max_results: int = 5) -> None:
        self.max_results = max_results

    async def search(self, query: str, max_results: int | None = None) -> SearchResult:
        n = max_results or self.max_results
        loop = asyncio.get_running_loop()
        now_str = await loop.run_in_executor(None, _get_network_time)

        # 时间查询直接返回
        if any(kw in query for kw in _TIME_KEYWORDS):
            return SearchResult(
                query=query,
                snippets=[f"当前时间：{now_str}"],
                current_time=now_str,
                source="network_time",
            )

        # 检查缓存
        ttl = _get_ttl(query)
        cache_key = query.strip().lower()
        if ttl > 0 and cache_key in _CACHE and _CACHE[cache_key].is_fresh(ttl):
            logger.debug("搜索缓存命中: %s", query[:30])
            return _CACHE[cache_key]

        # 搜索
        snippets: list[str] = []
        source = "none"
        try:
            snippets = await loop.run_in_executor(None, _search_ddg, query, n)
            source = "duckduckgo"
            logger.info("DuckDuckGo 搜索成功，%d 条结果", len(snippets))
        except Exception as e:
            logger.warning("DuckDuckGo 失败（%s），切换 Bing", e)
            try:
                snippets = await loop.run_in_executor(None, _search_bing, query, n)
                source = "bing"
                logger.info("Bing 搜索成功，%d 条结果", len(snippets))
            except Exception as e2:
                logger.warning("Bing 也失败: %s", e2)
                raise requests.RequestException("所有搜索引擎均不可用") from e2

        result = SearchResult(
            query=query,
            snippets=snippets,
            current_time=now_str,
            source=source,
        )
        if ttl > 0:
            _CACHE[cache_key] = result
        return result


def clear_cache() -> None:
    """清空搜索缓存（测试用）。"""
    _CACHE.clear()
