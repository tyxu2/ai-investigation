"""
Unit tests for graph.py should_continue routing logic.

No AWS / LLM calls needed — tests the pure conditional edge function.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from aiops_lg.graph import should_continue
from aiops_lg.state import Task


# ── Helpers ────────────────────────────────────────────────────────────────────

def _task(task_id: str, done: bool = False) -> Task:
    return Task(id=task_id, agent_type="LogsAgent", description="test", priority=1, done=done)


def _state(
    confidence: float = 0.0,
    tasks_executed: int = 0,
    max_tasks: int = 10,
    tasks: list | None = None,
) -> dict:
    return {
        "confidence": confidence,
        "tasks_executed": tasks_executed,
        "max_tasks": max_tasks,
        "tasks": tasks or [],
    }


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_high_confidence_ends():
    state = _state(confidence=0.7, tasks=[_task("t1", done=False)])
    assert should_continue(state) == "end"


def test_confidence_above_threshold_ends():
    state = _state(confidence=0.95, tasks=[_task("t1", done=False)])
    assert should_continue(state) == "end"


def test_below_confidence_with_pending_executes():
    state = _state(confidence=0.5, tasks=[_task("t1", done=False)])
    assert should_continue(state) == "execute"


def test_max_tasks_reached_ends():
    state = _state(confidence=0.3, tasks_executed=10, max_tasks=10, tasks=[_task("t1")])
    assert should_continue(state) == "end"


def test_no_pending_tasks_ends():
    state = _state(confidence=0.3, tasks=[_task("t1", done=True)])
    assert should_continue(state) == "end"


def test_empty_task_list_ends():
    state = _state(confidence=0.0, tasks=[])
    assert should_continue(state) == "end"


def test_exactly_at_max_tasks_ends():
    state = _state(confidence=0.0, tasks_executed=5, max_tasks=5, tasks=[_task("t1")])
    assert should_continue(state) == "end"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
