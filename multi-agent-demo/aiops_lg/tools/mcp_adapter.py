"""
Convert Strands MCP tools → LangChain BaseTool.

The existing MCP Gateway + SigV4 transport is kept as-is.
This module is purely a bridge layer so LangGraph's create_react_agent
can consume the same tools that the Strands executor already used.

Usage inside an execute_node:
    from aiops_lg.tools.mcp_adapter import load_langchain_tools

    with create_gateway_mcp_client(gateway_url) as mcp:
        lc_tools = load_langchain_tools(mcp)
        agent = create_react_agent(llm, lc_tools)
        result = agent.invoke({...})
"""

from __future__ import annotations

from typing import Any, Optional, Type
from pydantic import BaseModel, Field, create_model
from langchain_core.tools import BaseTool


# ── Pydantic schema builder ────────────────────────────────────────────────────

_TYPE_MAP = {
    "string":  str,
    "integer": int,
    "number":  float,
    "boolean": bool,
    "array":   list,
    "object":  dict,
}


def _build_args_schema(input_schema: dict) -> Type[BaseModel]:
    """Dynamically create a Pydantic model from a JSON Schema properties dict."""
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))

    fields: dict[str, Any] = {}
    for name, prop in properties.items():
        py_type = _TYPE_MAP.get(prop.get("type", "string"), str)
        desc = prop.get("description", "")
        if name in required:
            fields[name] = (py_type, Field(description=desc))
        else:
            fields[name] = (Optional[py_type], Field(default=None, description=desc))  # type: ignore[valid-type]

    return create_model("DynamicArgs", **fields)


# ── LangChain wrapper ──────────────────────────────────────────────────────────

class _MCPTool(BaseTool):
    """LangChain tool backed by a live Strands MCP tool within an open session."""

    # Pydantic v2: model_config allows arbitrary types
    model_config = {"arbitrary_types_allowed": True}

    _strands_tool: Any  # the callable Strands MCP tool object

    def __init__(self, *, strands_tool: Any, **kwargs: Any):
        super().__init__(**kwargs)
        object.__setattr__(self, "_strands_tool", strands_tool)

    def _run(self, **kwargs: Any) -> str:
        result = self._strands_tool(**kwargs)
        return str(result)

    async def _arun(self, **kwargs: Any) -> str:
        return self._run(**kwargs)


def strands_to_langchain(strands_tool: Any) -> BaseTool:
    """Convert a single Strands MCP tool into a LangChain BaseTool."""
    spec = strands_tool.tool_spec  # {'name': ..., 'description': ..., 'inputSchema': {...}}
    schema = _build_args_schema(spec.get("inputSchema", {}))

    return _MCPTool(
        name=spec["name"],
        description=spec.get("description", ""),
        args_schema=schema,
        strands_tool=strands_tool,
    )


def load_langchain_tools(mcp_client: Any) -> list[BaseTool]:
    """
    List all tools from an *already-open* Strands MCPClient and convert them.

    The caller is responsible for keeping the MCP session open while the
    returned tools are in use (i.e. for the lifetime of the agent run).
    """
    langchain_tools: list[BaseTool] = []
    pagination_token = None

    while True:
        result = mcp_client.list_tools_sync(pagination_token=pagination_token)
        for st in result:
            langchain_tools.append(strands_to_langchain(st))
        if getattr(result, "pagination_token", None) is None:
            break
        pagination_token = result.pagination_token

    return langchain_tools
