import asyncio


def test_mcp_server_exposes_tools():
    from mcp_server.stock_server import server

    tools = asyncio.run(server.list_tools())
    names = {tool.name for tool in tools}
    assert "get_financials" in names
    assert "get_fundamental_metrics" in names
    assert "calculate_indicators" in names
    assert len(names) >= 10
