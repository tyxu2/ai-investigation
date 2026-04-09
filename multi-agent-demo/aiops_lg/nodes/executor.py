"""
Executor node — runs one pending task per invocation.

Original: ExecutorAgent.execute_workflow()
          - fetched task from DynamoDB
          - opened MCP session
          - created Strands Agent(model, tools, system_prompt)
          - stored findings to DynamoDB via store_task_findings tool
          - sent EVALUATION SQS message when done

Now:      Plain LangGraph node.
          - picks next pending Task from state["tasks"]
          - opens MCP session (same gateway_config + SigV4 transport)
          - converts Strands tools → LangChain tools via mcp_adapter
          - runs create_react_agent inner loop
          - findings are pushed into state["findings"] via findings_sink dict
          - no SQS: LangGraph edge triggers evaluate_node automatically
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from aiops_lg.state import InvestigationState, Finding, TimelineEvent
from aiops_lg.tools.mcp_adapter import load_langchain_tools
from aiops_lg.tools.state_tools import make_investigation_tools
from aiops_lg.tools.aws_tools import AWS_CLI_TOOLS, AGENTS_NEEDING_AWS_CLI
from aiops.tools.gateway_config import get_gateways_for_agent, get_gateway_url
from aiops.tools.mcp_client import create_gateway_mcp_client
from aiops.agents.agent_configs import get_system_prompt

# Lazy-initialised to avoid AWS credential validation at import time.
_llm_instance = None


def _get_llm():
    global _llm_instance
    if _llm_instance is None:
        model_id = os.getenv(
            "EXECUTOR_MODEL_ID",
            "global.anthropic.claude-haiku-4-5-20251001-v1:0",
        )
        _llm_instance = ChatBedrockConverse(model=model_id, temperature=0)
    return _llm_instance


class _LazyLLM:
    """Proxy that delegates to the lazily-created ChatBedrockConverse instance."""
    def invoke(self, *args, **kwargs):
        return _get_llm().invoke(*args, **kwargs)


llm = _LazyLLM()


def execute_node(state: InvestigationState) -> dict:
    """
    Pick next pending task → run its sub-agent → return findings to state.

    Replaced:  ExecutorAgent.execute_workflow() + execute_task()
    Removed:   DynamoDB get_next_task / complete_task / mark_task_failed
               send_evaluation_message (SQS) → now a LangGraph edge
               Strands Agent(...) → now create_react_agent(...)
    """
    # ── Pick next task ─────────────────────────────────────────────────
    pending = sorted(
        [t for t in state["tasks"] if not t["done"]],
        key=lambda t: t["priority"],
    )
    if not pending:
        return {"status": "complete"}

    task = pending[0]
    investigation_id = state["investigation_id"]
    print(f"\n⚡ [Executor] Task {task['id']}: [{task['agent_type']}] {task['description']}")

    # ── Shared dict — tools write findings here, node reads it after ───
    findings_sink: dict[str, Any] = {}

    # ── Build tool list ────────────────────────────────────────────────
    # 1. State tools (replaces Strands storage_tools)
    state_tools = make_investigation_tools(
        investigation_id=investigation_id,
        alarm_summary=state.get("alarm_summary", {}),
        task_id=task["id"],
        findings_sink=findings_sink,
        all_findings=state.get("findings", []),
    )

    # 2. AWS CLI tools — injected for agents that need direct boto3 access
    #    (ChangeDetectionAgent uses get_resource_info / get_resource_config)
    extra_tools = AWS_CLI_TOOLS if task["agent_type"] in AGENTS_NEEDING_AWS_CLI else []

    # 3. MCP tools from the gateway (same transport as the original)
    mcp_tools: list = []
    gateway_names = get_gateways_for_agent(task["agent_type"])
    gateway_url = get_gateway_url(gateway_names[0]) if gateway_names else None

    if gateway_url:
        mcp_client = create_gateway_mcp_client(gateway_url)
        # Keep session open for the entire agent run
        with mcp_client:
            mcp_tools = load_langchain_tools(mcp_client)
            all_tools = state_tools + extra_tools + mcp_tools

            result = _run_sub_agent(task, state, all_tools, investigation_id)
    else:
        # No gateway configured → run with state + extra tools only
        print(f"  ⚠️  No gateway for {task['agent_type']}, running without MCP tools")
        result = _run_sub_agent(task, state, state_tools + extra_tools, investigation_id)

    # ── Build Finding from sink ────────────────────────────────────────
    finding = Finding(
        task_id=task["id"],
        agent_type=task["agent_type"],
        summary=findings_sink.get("summary", result[:200]),
        key_findings=findings_sink.get("key_findings", []),
        evidence=findings_sink.get("evidence", []),
        recommendations=findings_sink.get("recommendations", []),
    )
    print(f"  📝 {finding['summary'][:100]}...")

    # ── Mark task done ─────────────────────────────────────────────────
    _mark_done(state["tasks"], task["id"])

    timeline_event = TimelineEvent(
        timestamp=datetime.now(timezone.utc).isoformat(),
        event=f"Task {task['id']} completed by {task['agent_type']}",
        source=task["agent_type"],
    )

    return {
        "tasks": state["tasks"],
        "findings": [finding],          # operator.add appends to existing list
        "timeline": [timeline_event],
        "tasks_executed": state["tasks_executed"] + 1,
        "status": "evaluating",
    }


# ── Helpers ────────────────────────────────────────────────────────────────────

def _run_sub_agent(task: dict, state: InvestigationState, tools: list, investigation_id: str) -> str:
    """Create and run the inner ReAct agent for a single task."""
    # Reuse the same system prompts from agent_configs.py (unchanged)
    system_prompt = get_system_prompt(task["agent_type"], investigation_id)
    system_prompt += f"\n\nYour Task ID: {task['id']} — use this when calling store_task_findings."

    context = (
        f"Investigation ID: {investigation_id}\n"
        f"Task ID: {task['id']}\n"
        f"Alarm context: {json.dumps(state.get('alarm_summary', {}), ensure_ascii=False)}\n\n"
        f"Task: {task['description']}"
    )

    agent = create_react_agent(_get_llm(), tools)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=context)]
    result = agent.invoke({"messages": messages})
    return result["messages"][-1].content


def _mark_done(tasks: list, task_id: str) -> None:
    for t in tasks:
        if t["id"] == task_id:
            t["done"] = True
            break
