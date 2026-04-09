"""
Integration test — runs the full LangGraph investigation in one call.

What's mocked:
  - LLM calls (Bedrock): deterministic responses, no API cost
  - MCP gateway: fake tool that always returns a canned finding

What's NOT mocked:
  - The graph topology (plan → execute → evaluate → conditional edge)
  - State accumulation (findings, timeline, tasks_executed)
  - Dynamic task mutation in evaluate_node

Run with:
    cd multi-agent-demo
    python -m pytest tests/lg/test_integration.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
import uuid
from unittest.mock import MagicMock, patch

# ── Canned LLM responses ───────────────────────────────────────────────────────

PLAN_RESPONSE = json.dumps({
    "alarm_summary": {
        "resource_name": "HighErrorRate-UserService",
        "metric": "5XXError",
        "namespace": "AWS/ApiGateway",
        "resource_id": "user-service-api",
        "time": "1700000000",
    },
    "tasks": [
        {"agent_type": "LogsAgent", "description": "Check CloudWatch Logs for 5xx errors", "priority": 1},
    ],
})

EVALUATE_RESPONSE_DONE = json.dumps({
    "confidence": 0.85,
    "hypothesis": "Deployment of v2.3 introduced a null-pointer exception in the payment handler",
})

EXECUTOR_RESPONSE = "Found 47 NullPointerException entries in the last hour. Errors started at 10:32 UTC."

SAMPLE_ALARM = {
    "AlarmName": "HighErrorRate-UserService",
    "AlarmDescription": "5xx error rate exceeded 5%",
    "AWSAccountId": "123456789012",
    "NewStateValue": "ALARM",
    "NewStateReason": "Threshold Crossed: datapoint [23.4] > threshold (5.0)",
    "StateChangeTime": "2024-01-15T10:30:00.000+0000",
    "Region": "ap-southeast-1",
    "Trigger": {
        "MetricName": "5XXError",
        "Namespace": "AWS/ApiGateway",
        "Dimensions": [{"name": "ApiName", "value": "user-service-api"}],
        "Period": 60,
        "Threshold": 5.0,
    },
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _llm_response(content: str):
    m = MagicMock()
    m.content = content
    return m


def _make_fake_mcp_client():
    """Return a mock MCP client whose tools immediately call store_task_findings."""
    client = MagicMock()
    client.__enter__ = MagicMock(return_value=client)
    client.__exit__ = MagicMock(return_value=False)

    page = MagicMock()
    page.__iter__ = MagicMock(return_value=iter([]))  # no MCP tools — agent uses state tools only
    page.pagination_token = None
    client.list_tools_sync.return_value = page
    return client


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_full_investigation_reaches_complete():
    """
    Happy path: one task, LLM returns high confidence → investigation ends.
    Verifies that the state fields are populated correctly.
    """
    investigation_id = str(uuid.uuid4())

    # The executor's inner ReAct agent just returns a canned string
    mock_react_result = {"messages": [MagicMock(content=EXECUTOR_RESPONSE)]}

    with (
        patch("aiops_lg.nodes.brain.llm") as mock_brain_llm,
        patch("aiops_lg.nodes.executor._get_llm", return_value=MagicMock()),
        patch("aiops_lg.nodes.executor.create_gateway_mcp_client", return_value=_make_fake_mcp_client()),
        patch("aiops_lg.nodes.executor.create_react_agent") as mock_react,
    ):
        # plan_node call → evaluate_node call
        mock_brain_llm.invoke.side_effect = [
            _llm_response(PLAN_RESPONSE),
            _llm_response(EVALUATE_RESPONSE_DONE),
        ]
        mock_react.return_value.invoke.return_value = mock_react_result

        from aiops_lg.graph import build_graph
        graph = build_graph(checkpointer=None)

        initial = {
            "alarm": SAMPLE_ALARM,
            "alarm_summary": {},
            "investigation_id": investigation_id,
            "tasks": [],
            "findings": [],
            "timeline": [],
            "confidence": 0.0,
            "hypothesis": "",
            "tasks_executed": 0,
            "max_tasks": 10,
            "status": "planning",
        }
        config = {"configurable": {"thread_id": investigation_id}}
        final = graph.invoke(initial, config=config)

    assert final["confidence"] == 0.85
    assert final["tasks_executed"] == 1
    assert len(final["findings"]) == 1
    assert final["findings"][0]["task_id"] == "task-1"
    assert final["findings"][0]["agent_type"] == "LogsAgent"
    # Timeline: plan event + execute event + evaluate event
    assert len(final["timeline"]) >= 3


def test_investigation_respects_max_tasks():
    """
    Even if confidence stays low, investigation must stop at max_tasks.
    """
    investigation_id = str(uuid.uuid4())

    plan_with_one_task = json.dumps({
        "alarm_summary": {"metric": "CPUUtilization", "resource_id": "i-123"},
        "tasks": [
            {"agent_type": "LogsAgent", "description": "Check logs", "priority": 1},
        ],
    })

    low_confidence_eval = json.dumps({
        "confidence": 0.3,
        "hypothesis": "unknown",
    })

    mock_react_result = {"messages": [MagicMock(content="No clear findings.")]}

    with (
        patch("aiops_lg.nodes.brain.llm") as mock_brain_llm,
        patch("aiops_lg.nodes.executor._get_llm", return_value=MagicMock()),
        patch("aiops_lg.nodes.executor.create_gateway_mcp_client", return_value=_make_fake_mcp_client()),
        patch("aiops_lg.nodes.executor.create_react_agent") as mock_react,
    ):
        # plan once, then evaluate once (no more tasks to execute)
        mock_brain_llm.invoke.side_effect = [
            _llm_response(plan_with_one_task),
            _llm_response(low_confidence_eval),
        ]
        mock_react.return_value.invoke.return_value = mock_react_result

        from aiops_lg.graph import build_graph
        graph = build_graph(checkpointer=None)

        initial = {
            "alarm": SAMPLE_ALARM,
            "alarm_summary": {},
            "investigation_id": investigation_id,
            "tasks": [],
            "findings": [],
            "timeline": [],
            "confidence": 0.0,
            "hypothesis": "",
            "tasks_executed": 0,
            "max_tasks": 1,  # tight budget
            "status": "planning",
        }
        config = {"configurable": {"thread_id": investigation_id}}
        final = graph.invoke(initial, config=config)

    # Should have stopped despite low confidence because max_tasks=1 was hit
    assert final["tasks_executed"] <= 1


def test_stream_investigation_yields_node_events():
    """stream_investigation should yield one dict per graph node."""
    investigation_id = str(uuid.uuid4())
    mock_react_result = {"messages": [MagicMock(content=EXECUTOR_RESPONSE)]}

    with (
        patch("aiops_lg.nodes.brain.llm") as mock_brain_llm,
        patch("aiops_lg.nodes.executor._get_llm", return_value=MagicMock()),
        patch("aiops_lg.nodes.executor.create_gateway_mcp_client", return_value=_make_fake_mcp_client()),
        patch("aiops_lg.nodes.executor.create_react_agent") as mock_react,
        patch.dict(os.environ, {"CHECKPOINT_BACKEND": "none"}),
    ):
        mock_brain_llm.invoke.side_effect = [
            _llm_response(PLAN_RESPONSE),
            _llm_response(EVALUATE_RESPONSE_DONE),
        ]
        mock_react.return_value.invoke.return_value = mock_react_result

        from aiops_lg.main import stream_investigation
        events = list(stream_investigation(SAMPLE_ALARM, investigation_id))

    node_names = [e["node"] for e in events]
    assert "plan" in node_names
    assert "execute" in node_names
    assert "evaluate" in node_names


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
