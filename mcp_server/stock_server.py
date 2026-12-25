"""Dedicated stock-data MCP server.

Run with:
    python -m mcp_server.stock_server            # stdio
    python -m mcp_server.stock_server --http     # streamable HTTP

The package is named ``mcp_server`` rather than ``mcp`` to avoid shadowing the
official MCP SDK.
"""

from __future__ import annotations

import sys
from datetime import date
from typing import Any

try:  # MCP 2.x
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - MCP 1.x compatibility
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore

from tools import financial_data, market_data, news, sec
from tools.technical_indicators import calculate_indicators

server = MCPServer(
    "stock-data",
    version="1.0.0",
    instructions=(
        "Point-in-time stock data tools. Pass as_of (YYYY-MM-DD) on every call so "
        "the analysis does not use future information."
    ),
)


def _date(value: str | None) -> date:
    return date.fromisoformat(value) if value else date.today()


@server.tool()
def get_price_history(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    as_of: str | None = None,
) -> list[dict[str, Any]]:
    """Daily OHLCV bars, filtered to information available at as_of."""
    return market_data.get_price_history(ticker, start=start, end=end, as_of=as_of)


@server.tool()
def get_company_profile(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    """Company name, sector, industry, description and market data."""
    return market_data.get_company_profile(ticker, as_of)


@server.tool()
def get_market_data(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    """Latest price, returns, 52-week range, volume and market cap."""
    return market_data.get_market_data(ticker, as_of)


@server.tool()
def get_financials(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    """Normalized quarterly income statement, balance sheet and cash flow."""
    from data import providers

    return providers.get_financials(ticker, _date(as_of)).model_dump(mode="json")


@server.tool()
def get_fundamental_metrics(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    """Deterministic growth, margin, return, leverage and valuation metrics."""
    return financial_data.compute_fundamental_metrics(ticker, _date(as_of)).model_dump(mode="json")


@server.tool()
def get_peers(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    """Peer list and relative comparison table."""
    return financial_data.get_peer_comparison(ticker, _date(as_of)).model_dump(mode="json")


@server.tool()
def get_earnings(ticker: str, as_of: str | None = None) -> list[dict[str, Any]]:
    """Recent quarterly earnings metrics."""
    return financial_data.get_earnings(ticker, _date(as_of))


@server.tool()
def search_news(ticker: str, query: str | None = None, as_of: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
    """Point-in-time news search with lexical sentiment."""
    return news.search_news(ticker, query, _date(as_of), limit)


@server.tool()
def get_sec_filings(ticker: str, as_of: str | None = None, form_type: str | None = None) -> list[dict[str, Any]]:
    """10-K / 10-Q filing metadata available at as_of."""
    return sec.get_sec_filings(ticker, _date(as_of), form_type)


@server.tool()
def calculate_indicators(ticker: str, as_of: str | None = None) -> dict[str, Any]:
    """SMA/EMA, RSI, MACD, ATR, Bollinger Bands, volatility, drawdown and signals."""
    return calculate_indicators(ticker, _date(as_of)).model_dump(mode="json")


@server.tool()
def get_sec_filing_text(document_id: str, ticker: str, as_of: str | None = None) -> dict[str, Any] | None:
    """Full text and sections of a specific SEC filing."""
    return sec.get_filing_text(document_id, ticker, _date(as_of))


def main() -> None:
    transport = "streamable-http" if "--http" in sys.argv else "stdio"
    server.run(transport=transport)


if __name__ == "__main__":
    main()
