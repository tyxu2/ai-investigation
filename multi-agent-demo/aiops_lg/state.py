"""
InvestigationState — single source of truth replacing two DynamoDB tables.

Original mapping:
  InvestigationStore    (aiops-investigations)        → tasks, alarm_summary
  InvestigationContextStore (aiops-investigation-context) → findings, confidence,
                                                            hypothesis, timeline
Both are now plain TypedDict fields in this state object.
LangGraph handles persistence via a checkpointer (SqliteSaver locally,
or a DynamoDB checkpointer in prod).
"""

from typing import TypedDict, List, Optional, Annotated
import operator


class Task(TypedDict):
    id: str
    agent_type: str     # LogsAgent | TraceGraphAgent | ChangeDetectionAgent | ...
    description: str
    priority: int       # 1 = highest
    done: bool


class Finding(TypedDict):
    task_id: str
    agent_type: str
    summary: str
    key_findings: List[str]
    evidence: List[str]
    recommendations: List[str]


class TimelineEvent(TypedDict):
    timestamp: str
    event: str
    source: str


class InvestigationState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────
    alarm: dict                             # raw alarm payload
    alarm_summary: dict                     # parsed by Brain (resource_id, metric…)
    investigation_id: str

    # ── Plan (written once by plan_node) ───────────────────────────────
    tasks: List[Task]

    # ── Accumulated across loop iterations ────────────────────────────
    # operator.add means each execute_node appends to the list rather
    # than replacing it — the direct replacement for context_store.update_finding
    findings: Annotated[List[Finding], operator.add]
    timeline: Annotated[List[TimelineEvent], operator.add]

    # ── Brain evaluation output (overwritten each evaluate_node call) ──
    confidence: float
    hypothesis: str

    # ── Loop control ───────────────────────────────────────────────────
    tasks_executed: int
    max_tasks: int
    status: str         # planning | executing | evaluating | complete
