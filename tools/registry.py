"""Shared tool registry used by the MCP server and agent tool calling."""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

from data import providers
from tools import financial_data, market_data, news, sec
from tools.technical_indicators import calculate_indicators


def _date(value: str | None) -> date:
    return date.fromisoformat(value) if value else date.today()


def get_financials(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    financials = providers.get_financials(ticker, _date(as_of))
    return financials.model_dump()


def get_fundamental_metrics(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    return financial_data.compute_fundamental_metrics(ticker, _date(as_of)).model_dump()


def get_peers(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    return financial_data.get_peer_comparison(ticker, _date(as_of)).model_dump()


def get_technical_indicators(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    return calculate_indicators(ticker, _date(as_of)).model_dump()


def search_news(ticker: str, query: str | None = None, as_of: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
    return news.search_news(ticker, query, _date(as_of), limit)


def get_earnings(ticker: str, as_of: str | None = None) -> list[dict[str, Any]]:
    return financial_data.get_earnings(ticker, _date(as_of))


def get_sec_filings(ticker: str, as_of: str | None = None, form_type: str | None = None) -> list[dict[str, Any]]:
    return sec.get_sec_filings(ticker, _date(as_of), form_type)


TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_price_history",
        "description": "Daily OHLCV price history for a ticker, point-in-time filtered.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "start": {"type": "string", "description": "YYYY-MM-DD"},
                "end": {"type": "string", "description": "YYYY-MM-DD"},
                "as_of": {"type": "string", "description": "YYYY-MM-DD"},
            },
            "required": ["ticker"],
        },
        "func": market_data.get_price_history,
    },
    {
        "name": "get_company_profile",
        "description": "Company profile including sector, industry and description.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
            "required": ["ticker"],
        },
        "func": market_data.get_company_profile,
    },
    {
        "name": "get_market_data",
        "description": "Latest price, returns, 52-week range and average volume.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
            "required": ["ticker"],
        },
        "func": market_data.get_market_data,
    },
    {
        "name": "get_financials",
        "description": "Normalized quarterly income statement, balance sheet and cash-flow data.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
            "required": ["ticker"],
        },
        "func": get_financials,
    },
    {
        "name": "get_fundamental_metrics",
        "description": "Deterministically computed valuation, growth, margin and return metrics.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
            "required": ["ticker"],
        },
        "func": get_fundamental_metrics,
    },
    {
        "name": "get_peers",
        "description": "Peer identification and relative fundamental comparison.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
            "required": ["ticker"],
        },
        "func": get_peers,
    },
    {
        "name": "get_technical_indicators",
        "description": "SMA, EMA, RSI, MACD, ATR, Bollinger Bands, volatility, drawdown and signals.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
            "required": ["ticker"],
        },
        "func": get_technical_indicators,
    },
    {
        "name": "search_news",
        "description": "Point-in-time news search with sentiment.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "query": {"type": "string"},
                "as_of": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["ticker"],
        },
        "func": search_news,
    },
    {
        "name": "get_earnings",
        "description": "Recent quarterly earnings metrics.",
        "parameters": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}, "as_of": {"type": "string"}},
            "required": ["ticker"],
        },
        "func": get_earnings,
    },
    {
        "name": "get_sec_filings",
        "description": "SEC 10-K / 10-Q filing metadata available at the analysis date.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "as_of": {"type": "string"},
                "form_type": {"type": "string"},
            },
            "required": ["ticker"],
        },
        "func": get_sec_filings,
    },
]

TOOL_MAP: dict[str, Callable[..., Any]] = {tool["name"]: tool["func"] for tool in TOOLS}


def call_tool(name: str, arguments: dict[str, Any]) -> Any:
    if name not in TOOL_MAP:
        raise KeyError(f"Unknown tool: {name}")
    return TOOL_MAP[name](**arguments)


def tool_schemas(provider_format: str = "openai") -> list[dict[str, Any]]:
    if provider_format == "openai":
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
            for tool in TOOLS
        ]
    return [{"name": tool["name"], "description": tool["description"], "inputSchema": tool["parameters"]} for tool in TOOLS]
