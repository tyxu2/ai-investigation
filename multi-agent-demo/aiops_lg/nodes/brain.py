"""
Brain nodes — planning and evaluation.

Original: BrainAgent (Strands) with two responsibilities split across
          process_alarm_text() and re_evaluate_workflow().
          State lived in DynamoDB; loop was driven by SQS messages.

Now:      Two plain LangGraph node functions.
          State lives in InvestigationState.
          Loop is driven by LangGraph conditional edges (see graph.py).
"""

import copy
import json
import os
from datetime import datetime, timezone

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import SystemMessage, HumanMessage

from aiops_lg.state import InvestigationState, Task, TimelineEvent
from aiops.tools.gateway_config import AGENT_GATEWAY_CONFIG, get_agent_description

# ── Model ──────────────────────────────────────────────────────────────────────
# Lazy-initialised to avoid AWS credential validation at import time.
_llm_instance = None


def _get_llm():
    global _llm_instance
    if _llm_instance is None:
        model_id = os.getenv(
            "BRAIN_MODEL_ID",
            "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
        )
        _llm_instance = ChatBedrockConverse(model=model_id, temperature=0)
    return _llm_instance


# Module-level alias used by nodes and by unit test mocks (patch "...brain.llm")
class _LazyLLM:
    """Proxy that delegates to the lazily-created ChatBedrockConverse instance."""
    def invoke(self, *args, **kwargs):
        return _get_llm().invoke(*args, **kwargs)


llm = _LazyLLM()

# ── Helpers ────────────────────────────────────────────────────────────────────

def _agents_list() -> str:
    lines = []
    for name in AGENT_GATEWAY_CONFIG:
        lines.append(f"- {name}: {get_agent_description(name)}")
    return "\n".join(lines)


# ── Prompts ────────────────────────────────────────────────────────────────────

PLAN_SYSTEM = f"""You are the Brain Agent for AIOps root cause analysis.

Analyze the incoming alarm and generate 2-4 investigation tasks.
Each task must be assigned to one of these specialized agents:
{_agents_list()}

Return ONLY valid JSON, no extra text:
{{
  "alarm_summary": {{
    "resource_name": "alarm name",
    "metric": "metric name",
    "namespace": "AWS namespace",
    "resource_id": "affected resource ID or ARN",
    "time": "epoch seconds as integer string"
  }},
  "tasks": [
    {{
      "agent_type": "LogsAgent",
      "description": "specific investigation task",
      "priority": 1
    }}
  ]
}}"""

EVALUATE_SYSTEM = """You are the Brain Agent evaluating investigation progress.

Assess confidence (0.0–1.0):
- 0.9–1.0: Root cause confirmed with triggering change identified
- 0.7–0.9: Clear root cause, no triggering change yet confirmed
- 0.5–0.7: Hypothesis formed, needs validation
- 0.0–0.5: Insufficient evidence

You may also adjust the remaining task list:
- add_tasks: list of new tasks if current tasks are insufficient (only when confidence < 0.7)
- remove_task_ids: list of task IDs to cancel if they are now redundant

Return ONLY valid JSON:
{
  "confidence": 0.85,
  "hypothesis": "one-sentence root cause hypothesis",
  "add_tasks": [
    {"agent_type": "ChangeDetectionAgent", "description": "...", "priority": 2}
  ],
  "remove_task_ids": ["task-3"]
}
Omit add_tasks and remove_task_ids when no changes are needed."""


# ── Nodes ──────────────────────────────────────────────────────────────────────

def plan_node(state: InvestigationState) -> dict:
    """
    Replaced: BrainAgent.process_alarm_text()
    Removed:  save_investigation_workflow tool call (state is the store now)
              trigger_investigation tool call (LangGraph edge does this)
              DynamoDB write via InvestigationStore.save_workflow()
    """
    print("\n🧠 [Brain] Analysing alarm, planning tasks...")

    alarm_text = json.dumps(state["alarm"], ensure_ascii=False, indent=2)
    current_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    messages = [
        SystemMessage(content=f"Current time: {current_time}\n\n{PLAN_SYSTEM}"),
        HumanMessage(content=f"Alarm:\n{alarm_text}"),
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract JSON block if model added preamble
        import re
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(match.group()) if match else {}

    alarm_summary = parsed.get("alarm_summary", {})
    tasks: list[Task] = [
        Task(
            id=f"task-{i+1}",
            agent_type=t["agent_type"],
            description=t["description"],
            priority=t.get("priority", i + 1),
            done=False,
        )
        for i, t in enumerate(parsed.get("tasks", []))
    ]

    for t in tasks:
        print(f"  📌 [{t['agent_type']}] {t['description']}")

    timeline_event = TimelineEvent(
        timestamp=datetime.now(timezone.utc).isoformat(),
        event=f"Investigation planned with {len(tasks)} tasks",
        source="BrainAgent",
    )

    return {
        "alarm_summary": alarm_summary,
        "tasks": tasks,
        "findings": [],
        "timeline": [timeline_event],
        "confidence": 0.0,
        "hypothesis": "",
        "tasks_executed": 0,
        "status": "executing",
    }


def evaluate_node(state: InvestigationState) -> dict:
    """
    Replaced: BrainAgent.re_evaluate_workflow()
    Removed:  update_confidence tool call (direct state write now)
              add_tasks_to_workflow / remove_pending_tasks tool calls
                → keeping the graph simple; dynamic task mutation can be
                  added back as a node if needed
              trigger_investigation tool call (LangGraph edge does this)
              DynamoDB read/write via InvestigationContextStore
    """
    print("\n🔍 [Brain] Evaluating progress...")

    findings_text = json.dumps(state["findings"], ensure_ascii=False, indent=2)
    alarm_text = json.dumps(state["alarm_summary"], ensure_ascii=False)
    pending = [t for t in state["tasks"] if not t["done"]]

    messages = [
        SystemMessage(content=EVALUATE_SYSTEM),
        HumanMessage(content=(
            f"Alarm: {alarm_text}\n\n"
            f"Tasks executed: {state['tasks_executed']}\n"
            f"Pending tasks remaining: {len(pending)}\n\n"
            f"Findings:\n{findings_text}"
        )),
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    try:
        parsed = json.loads(raw)
        confidence = float(parsed.get("confidence", 0.0))
        hypothesis = parsed.get("hypothesis", "")
    except (json.JSONDecodeError, ValueError):
        confidence = state.get("confidence", 0.0)
        hypothesis = state.get("hypothesis", "")
        parsed = {}

    print(f"  📊 Confidence: {confidence:.2f}")
    print(f"  💡 Hypothesis: {hypothesis}")

    # ── Dynamic task mutation (replaces add_tasks_to_workflow / remove_pending_tasks) ──
    tasks = copy.deepcopy(state["tasks"])
    remove_ids = set(parsed.get("remove_task_ids", []))
    if remove_ids:
        before = len(tasks)
        tasks = [t for t in tasks if t["id"] not in remove_ids or t["done"]]
        print(f"  🗑  Removed {before - len(tasks)} task(s): {remove_ids}")

    new_task_defs = parsed.get("add_tasks", [])
    if new_task_defs and confidence < 0.7:
        # Assign IDs continuing from current highest task number
        existing_nums = [
            int(t["id"].split("-")[1]) for t in tasks if t["id"].startswith("task-")
        ]
        next_num = max(existing_nums, default=0) + 1
        for t_def in new_task_defs:
            new_task = Task(
                id=f"task-{next_num}",
                agent_type=t_def["agent_type"],
                description=t_def["description"],
                priority=t_def.get("priority", next_num),
                done=False,
            )
            tasks.append(new_task)
            print(f"  ➕ Added task-{next_num}: [{new_task['agent_type']}] {new_task['description'][:60]}")
            next_num += 1

    timeline_events = [TimelineEvent(
        timestamp=datetime.now(timezone.utc).isoformat(),
        event=f"Evaluated: confidence={confidence:.2f}" + (
            f", removed={list(remove_ids)}" if remove_ids else ""
        ) + (
            f", added {len(new_task_defs)} task(s)" if new_task_defs and confidence < 0.7 else ""
        ),
        source="BrainAgent",
    )]

    return {
        "confidence": confidence,
        "hypothesis": hypothesis,
        "tasks": tasks,
        "timeline": timeline_events,
    }
