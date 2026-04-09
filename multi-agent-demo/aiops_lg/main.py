"""
Entry point — replaces the original main.py.

Original:
  app = BedrockAgentCoreApp()

  @app.entrypoint
  def invoke(payload):
      if message_type == EXECUTION:  → ExecutorAgent
      if message_type == EVALUATION: → BrainAgent.re_evaluate
      else:                          → BrainAgent.process_alarm_text

  The three message types existed because each Lambda invocation could only
  handle one step; SQS messages stitched the steps together across invocations.

Now:
  graph.invoke(initial_state) runs the complete investigation in one call.
  graph.stream(initial_state) yields node-by-node output for real-time UIs.

  The BedrockAgentCoreApp wrapper lives in main_agentcore.py — import it only
  when deploying to AgentCore Runtime.  Local / test code uses run_investigation
  or stream_investigation directly.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Generator

from aiops_lg.graph import build_graph_auto, build_graph


# ── Core invocation ────────────────────────────────────────────────────────────

def _initial_state(alarm: dict, investigation_id: str, max_tasks: int) -> dict:
    return {
        "alarm": alarm,
        "alarm_summary": {},
        "investigation_id": investigation_id,
        "tasks": [],
        "findings": [],
        "timeline": [],
        "confidence": 0.0,
        "hypothesis": "",
        "tasks_executed": 0,
        "max_tasks": max_tasks,
        "status": "planning",
    }


def run_investigation(
    alarm: dict,
    investigation_id: str | None = None,
    max_tasks: int | None = None,
) -> dict:
    """Run a full investigation for one alarm synchronously.

    Returns the final InvestigationState dict.
    """
    investigation_id = investigation_id or str(uuid.uuid4())
    max_tasks = max_tasks or int(os.getenv("MAX_TASKS_PER_INVESTIGATION", "10"))

    graph = build_graph_auto()
    config = {"configurable": {"thread_id": investigation_id}}

    print(f"\n{'='*55}")
    print(f"🚨  Alarm: {alarm.get('alarm_name', alarm.get('AlarmName', 'unknown'))}")
    print(f"{'='*55}")

    final_state = graph.invoke(
        _initial_state(alarm, investigation_id, max_tasks),
        config=config,
    )

    print(f"\n{'='*55}")
    print(f"📋  Investigation complete")
    print(f"    Confidence : {final_state['confidence']:.2f}")
    print(f"    Hypothesis : {final_state['hypothesis']}")
    print(f"    Tasks run  : {final_state['tasks_executed']}")
    print(f"{'='*55}")

    return final_state


def stream_investigation(
    alarm: dict,
    investigation_id: str | None = None,
    max_tasks: int | None = None,
) -> Generator[dict, None, None]:
    """Stream investigation progress node-by-node.

    Yields dicts of the form:
        {"node": "<node_name>", "state_delta": {...}}

    Useful for Streamlit or any real-time UI — each yield corresponds to one
    completed graph node (plan / execute / evaluate).

    Example:
        for event in stream_investigation(alarm):
            print(event["node"], event["state_delta"].get("confidence"))
    """
    investigation_id = investigation_id or str(uuid.uuid4())
    max_tasks = max_tasks or int(os.getenv("MAX_TASKS_PER_INVESTIGATION", "10"))

    graph = build_graph_auto()
    config = {"configurable": {"thread_id": investigation_id}}

    for update in graph.stream(
        _initial_state(alarm, investigation_id, max_tasks),
        config=config,
        stream_mode="updates",
    ):
        for node_name, state_delta in update.items():
            yield {"node": node_name, "state_delta": state_delta}


# ── Local CLI ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            alarm = json.load(f)
    else:
        alarm = {
            "AlarmName": "HighErrorRate-UserService",
            "AlarmDescription": "5xx error rate exceeded 5%",
            "AWSAccountId": "123456789012",
            "NewStateValue": "ALARM",
            "NewStateReason": "Threshold Crossed: 1 out of the last 1 datapoints [23.4] was greater than the threshold (5.0)",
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

    run_investigation(alarm)
