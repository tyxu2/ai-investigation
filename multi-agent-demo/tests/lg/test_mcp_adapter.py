"""
Unit tests for tools/mcp_adapter.py.

Verifies that Strands MCP tool objects are correctly converted to LangChain
BaseTool instances without making any real MCP calls.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from unittest.mock import MagicMock, patch
from aiops_lg.tools.mcp_adapter import strands_to_langchain, load_langchain_tools


def _make_strands_tool(name: str, description: str = "A test tool", schema: dict | None = None):
    """Create a minimal mock Strands MCP tool."""
    tool = MagicMock()
    tool.tool_spec = {
        "name": name,
        "description": description,
        "inputSchema": schema or {
            "properties": {
                "query": {"type": "string", "description": "The query"},
                "limit": {"type": "integer", "description": "Max results"},
            },
            "required": ["query"],
        },
    }
    tool.return_value = "mock result"
    return tool


# ── strands_to_langchain ───────────────────────────────────────────────────────

def test_converts_name_and_description():
    st = _make_strands_tool("query_logs", "Query CloudWatch Logs")
    lc = strands_to_langchain(st)
    assert lc.name == "query_logs"
    assert lc.description == "Query CloudWatch Logs"


def test_converted_tool_is_callable():
    st = _make_strands_tool("query_logs")
    lc = strands_to_langchain(st)
    result = lc._run(query="error", limit=10)
    st.assert_called_once_with(query="error", limit=10)
    assert result == "mock result"


def test_required_field_has_no_default():
    st = _make_strands_tool("query_logs")
    lc = strands_to_langchain(st)
    schema_fields = lc.args_schema.model_fields
    # 'query' is required — its default should be PydanticUndefined
    from pydantic_core import PydanticUndefinedType
    assert isinstance(schema_fields["query"].default, PydanticUndefinedType)


def test_optional_field_defaults_to_none():
    st = _make_strands_tool("query_logs")
    lc = strands_to_langchain(st)
    schema_fields = lc.args_schema.model_fields
    assert schema_fields["limit"].default is None


def test_tool_with_empty_schema():
    """Tools with no parameters should convert without error."""
    st = _make_strands_tool("ping", schema={"properties": {}, "required": []})
    lc = strands_to_langchain(st)
    assert lc.name == "ping"


# ── load_langchain_tools ───────────────────────────────────────────────────────

def test_load_langchain_tools_converts_all():
    st1 = _make_strands_tool("tool_a")
    st2 = _make_strands_tool("tool_b")

    mock_client = MagicMock()
    mock_result = MagicMock()
    mock_result.__iter__ = MagicMock(return_value=iter([st1, st2]))
    mock_result.pagination_token = None
    mock_client.list_tools_sync.return_value = mock_result

    tools = load_langchain_tools(mock_client)
    assert len(tools) == 2
    assert {t.name for t in tools} == {"tool_a", "tool_b"}


def test_load_langchain_tools_handles_pagination():
    st1 = _make_strands_tool("tool_a")
    st2 = _make_strands_tool("tool_b")

    page1 = MagicMock()
    page1.__iter__ = MagicMock(return_value=iter([st1]))
    page1.pagination_token = "page2-token"

    page2 = MagicMock()
    page2.__iter__ = MagicMock(return_value=iter([st2]))
    page2.pagination_token = None

    mock_client = MagicMock()
    mock_client.list_tools_sync.side_effect = [page1, page2]

    tools = load_langchain_tools(mock_client)
    assert len(tools) == 2
    assert mock_client.list_tools_sync.call_count == 2


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
