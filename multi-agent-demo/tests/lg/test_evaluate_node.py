"""
Unit tests for brain.evaluate_node — including dynamic task mutation.

No Bedrock calls; LLM is mocked.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
from unittest.mock import MagicMock, patch

from aiops_lg.state import Task, Finding


def _task(task_id: str, done: bool = False, priority: int = 1) -> Task:
    return Task(id=task_id, agent_type="LogsAgent", description="test", priority=priority, done=done)


def _finding(task_id: str) -> Finding:
    return Finding(
        task_id=task_id,
        agent_type="LogsAgent",
        summary="Found errors",
        key_findings=["error rate 23%"],
        evidence=["log line"],
        recommendations=[],
    )


def _base_state(tasks=None, findings=None):
    return {
        "alarm": {"AlarmName": "TestAlarm"},
        "alarm_summary": {"metric": "5XXError"},
        "investigation_id": "test-inv-002",
        "tasks": tasks or [_task("task-1", done=True), _task("task-2", done=False)],
        "findings": findings or [_finding("task-1")],
        "timeline": [],
        "confidence": 0.0,
        "hypothesis": "",
        "tasks_executed": 1,
        "max_tasks": 10,
        "status": "evaluating",
    }


def _mock_resp(content: str):
    m = MagicMock()
    m.content = content
    return m


# ── Basic evaluation ───────────────────────────────────────────────────────────

def test_evaluate_node_updates_confidence():
    resp = json.dumps({"confidence": 0.8, "hypothesis": "CPU spike caused errors"})
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp(resp)
        from aiops_lg.nodes.brain import evaluate_node
        result = evaluate_node(_base_state())

    assert result["confidence"] == 0.8
    assert result["hypothesis"] == "CPU spike caused errors"


def test_evaluate_node_adds_timeline_event():
    resp = json.dumps({"confidence": 0.6, "hypothesis": "unknown"})
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp(resp)
        from aiops_lg.nodes.brain import evaluate_node
        result = evaluate_node(_base_state())

    assert len(result["timeline"]) == 1
    assert "0.60" in result["timeline"][0]["event"]


def test_evaluate_node_handles_bad_json():
    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp("not json at all")
        from aiops_lg.nodes.brain import evaluate_node
        result = evaluate_node(_base_state())

    # Falls back to existing state values
    assert result["confidence"] == 0.0


# ── Dynamic task removal ───────────────────────────────────────────────────────

def test_evaluate_node_removes_pending_task():
    state = _base_state(tasks=[_task("task-1", done=True), _task("task-2", done=False)])
    resp = json.dumps({"confidence": 0.5, "hypothesis": "h", "remove_task_ids": ["task-2"]})

    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp(resp)
        from aiops_lg.nodes.brain import evaluate_node
        result = evaluate_node(state)

    ids = [t["id"] for t in result["tasks"]]
    assert "task-2" not in ids
    assert "task-1" in ids  # completed task not removed


def test_evaluate_node_does_not_remove_done_task():
    """Completed tasks must not be removed even if listed in remove_task_ids."""
    state = _base_state(tasks=[_task("task-1", done=True)])
    resp = json.dumps({"confidence": 0.5, "hypothesis": "h", "remove_task_ids": ["task-1"]})

    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp(resp)
        from aiops_lg.nodes.brain import evaluate_node
        result = evaluate_node(state)

    assert any(t["id"] == "task-1" for t in result["tasks"])


# ── Dynamic task addition ──────────────────────────────────────────────────────

def test_evaluate_node_adds_new_task_when_low_confidence():
    state = _base_state(tasks=[_task("task-1", done=True)])
    new_task_def = {"agent_type": "ChangeDetectionAgent", "description": "Check CloudTrail", "priority": 2}
    resp = json.dumps({"confidence": 0.4, "hypothesis": "h", "add_tasks": [new_task_def]})

    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp(resp)
        from aiops_lg.nodes.brain import evaluate_node
        result = evaluate_node(state)

    added = [t for t in result["tasks"] if t["agent_type"] == "ChangeDetectionAgent"]
    assert len(added) == 1
    assert added[0]["done"] is False
    assert added[0]["id"] == "task-2"  # next sequential ID


def test_evaluate_node_does_not_add_tasks_when_high_confidence():
    """Tasks must NOT be added when confidence >= 0.7."""
    state = _base_state(tasks=[_task("task-1", done=True)])
    new_task_def = {"agent_type": "ChangeDetectionAgent", "description": "Check CloudTrail", "priority": 2}
    resp = json.dumps({"confidence": 0.9, "hypothesis": "h", "add_tasks": [new_task_def]})

    with patch("aiops_lg.nodes.brain.llm") as mock_llm:
        mock_llm.invoke.return_value = _mock_resp(resp)
        from aiops_lg.nodes.brain import evaluate_node
        result = evaluate_node(state)

    added = [t for t in result["tasks"] if t["agent_type"] == "ChangeDetectionAgent"]
    assert len(added) == 0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
