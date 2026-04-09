"""
Unit tests for brain.plan_node.

Mocks the LLM so no Bedrock calls are made.
Verifies that plan_node correctly parses the LLM response into state fields.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
from unittest.mock import MagicMock, patch

MOCK_PLAN_RESPONSE = {
    "alarm_summary": {
        "resource_name": "HighErrorRate-UserService",
        "metric": "5XXError",
        "namespace": "AWS/ApiGateway",
        "resource_id": "user-service-api",
        "time": "1700000000",
    },
    "tasks": [
        {"agent_type": "LogsAgent", "description": "Check CloudWatch Logs for errors", "priority": 1},
        {"agent_type": "TraceGraphAgent", "description": "Analyse X-Ray service graph", "priority": 2},
    ],
}

ALARM_STATE = {
    "alarm": {
        "AlarmName": "HighErrorRate-UserService",
        "NewStateValue": "ALARM",
        "Trigger": {"MetricName": "5XXError", "Namespace": "AWS/ApiGateway"},
    },
    "investigation_id": "test-inv-001",
    "alarm_summary": {},
    "tasks": [],
    "findings": [],
    "timeline": [],
    "confidence": 0.0,
    "hypothesis": "",
    "tasks_executed": 0,
    "max_tasks": 10,
    "status": "planning",
}


def _mock_llm_response(content: str):
    msg = MagicMock()
    msg.content = content
    return msg


def test_plan_node_parses_tasks():
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_llm_response(json.dumps(MOCK_PLAN_RESPONSE))

        from aiops_lg.nodes.brain import plan_node
        result = plan_node(ALARM_STATE)

    assert len(result["tasks"]) == 2
    assert result["tasks"][0]["agent_type"] == "LogsAgent"
    assert result["tasks"][1]["agent_type"] == "TraceGraphAgent"
    assert result["tasks"][0]["done"] is False


def test_plan_node_sets_alarm_summary():
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_llm_response(json.dumps(MOCK_PLAN_RESPONSE))

        from aiops_lg.nodes.brain import plan_node
        result = plan_node(ALARM_STATE)

    assert result["alarm_summary"]["metric"] == "5XXError"
    assert result["alarm_summary"]["resource_id"] == "user-service-api"


def test_plan_node_assigns_task_ids():
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_llm_response(json.dumps(MOCK_PLAN_RESPONSE))

        from aiops_lg.nodes.brain import plan_node
        result = plan_node(ALARM_STATE)

    ids = [t["id"] for t in result["tasks"]]
    assert ids == ["task-1", "task-2"]


def test_plan_node_handles_malformed_json():
    """plan_node should return empty tasks rather than raise on bad LLM output."""
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_llm_response("I cannot plan right now.")

        from aiops_lg.nodes.brain import plan_node
        result = plan_node(ALARM_STATE)

    # Should not raise; tasks defaults to empty list
    assert result["tasks"] == []


def test_plan_node_initialises_counters():
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_llm_response(json.dumps(MOCK_PLAN_RESPONSE))

        from aiops_lg.nodes.brain import plan_node
        result = plan_node(ALARM_STATE)

    assert result["confidence"] == 0.0
    assert result["tasks_executed"] == 0
    assert result["status"] == "executing"
    assert len(result["timeline"]) == 1


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
