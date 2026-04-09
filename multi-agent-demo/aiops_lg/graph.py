"""
LangGraph state machine — replaces the SQS-driven orchestration loop.

Original flow (asynchronous, driven by SQS):
  ALARM msg    → Lambda → AgentCore → main.py → BrainAgent.process_alarm_text()
  EXECUTION msg → Lambda → AgentCore → main.py → ExecutorAgent.execute_workflow()
  EVALUATION msg → Lambda → AgentCore → main.py → BrainAgent.re_evaluate_workflow()
  ... (each step is a separate Lambda invocation)

New flow (synchronous, single process):
  START → plan_node → execute_node → evaluate_node
                          ↑__________________________↓  (loop until done)

Persistence — controlled by CHECKPOINT_BACKEND env var:
  memory   (default / local dev):  MemorySaver (in-process, no extra deps)
  sqlite   (local persistent):     SqliteSaver (requires langgraph-checkpoint-sqlite)
  dynamodb (production):           DynamoDBSaver (requires langgraph-checkpoint-aws)
  none:    no checkpointing (useful for unit tests)

This replaces the dual-DynamoDB-table approach entirely.
"""

import os
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from aiops_lg.state import InvestigationState
from aiops_lg.nodes.brain import plan_node, evaluate_node
from aiops_lg.nodes.executor import execute_node


# ── Conditional edge (replaces the SQS message-type routing) ──────────────────

def should_continue(state: InvestigationState) -> str:
    """
    Replaced: the three-way SQS message_type check in main.py
              + the explicit trigger_investigation tool calls in Brain.

    Returns the name of the next node.
    """
    confidence     = state.get("confidence", 0.0)
    tasks_executed = state.get("tasks_executed", 0)
    max_tasks      = state.get("max_tasks", int(os.getenv("MAX_TASKS_PER_INVESTIGATION", "10")))
    pending        = [t for t in state["tasks"] if not t["done"]]

    if confidence >= 0.7:
        print(f"\n✅ Confidence {confidence:.2f} ≥ 0.7 — investigation complete")
        return "end"

    if tasks_executed >= max_tasks:
        print(f"\n⏹  Max tasks ({max_tasks}) reached — forcing conclusion")
        return "end"

    if not pending:
        print(f"\n✅ All tasks completed")
        return "end"

    print(f"\n🔄 Confidence {confidence:.2f} < 0.7 — executing next task...")
    return "execute"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph(checkpointer=None) -> StateGraph:
    graph = StateGraph(InvestigationState)

    graph.add_node("plan",     plan_node)
    graph.add_node("execute",  execute_node)
    graph.add_node("evaluate", evaluate_node)

    graph.add_edge(START,     "plan")
    graph.add_edge("plan",    "execute")
    graph.add_edge("execute", "evaluate")

    graph.add_conditional_edges(
        "evaluate",
        should_continue,
        {"execute": "execute", "end": END},
    )

    return graph.compile(checkpointer=checkpointer)


def build_graph_with_memory() -> StateGraph:
    """Build graph with in-memory checkpointer (local dev, no extra deps)."""
    return build_graph(checkpointer=MemorySaver())


def build_graph_with_sqlite(db_path: str = "/tmp/aiops_checkpoints.db") -> StateGraph:
    """Build graph with SQLite checkpointer for local persistent storage.

    Requires: pip install langgraph-checkpoint-sqlite
    """
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install langgraph-checkpoint-sqlite for SQLite persistence:\n"
            "  pip install langgraph-checkpoint-sqlite"
        ) from exc
    saver = SqliteSaver.from_conn_string(db_path)
    return build_graph(checkpointer=saver)


def build_graph_with_dynamodb(table_name: str = "aiops-lg-checkpoints") -> StateGraph:
    """
    Build graph with DynamoDB checkpointer for production.

    Requires the `langgraph-checkpoint-aws` package:
        pip install langgraph-checkpoint-aws

    The table must exist with:
        Partition key: pk  (String)
        Sort key:      sk  (String)
    CDK example:
        new dynamodb.Table(this, 'LgCheckpoints', {
            partitionKey: { name: 'pk', type: dynamodb.AttributeType.STRING },
            sortKey:      { name: 'sk', type: dynamodb.AttributeType.STRING },
        });
    """
    try:
        from langgraph.checkpoint.dynamodb import DynamoDBSaver  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install langgraph-checkpoint-aws to use the DynamoDB checkpointer:\n"
            "  pip install langgraph-checkpoint-aws"
        ) from exc

    saver = DynamoDBSaver(table_name=table_name)
    return build_graph(checkpointer=saver)


def build_graph_auto() -> StateGraph:
    """
    Select checkpointer based on CHECKPOINT_BACKEND environment variable.
    Values: 'memory' (default) | 'sqlite' | 'dynamodb' | 'none'
    """
    backend = os.getenv("CHECKPOINT_BACKEND", "memory").lower()

    if backend == "dynamodb":
        table = os.getenv("CHECKPOINT_TABLE", "aiops-lg-checkpoints")
        print(f"🗄  Using DynamoDB checkpointer (table={table})")
        return build_graph_with_dynamodb(table)

    if backend == "sqlite":
        db_path = os.getenv("CHECKPOINT_DB_PATH", "/tmp/aiops_checkpoints.db")
        print(f"🗄  Using SQLite checkpointer (path={db_path})")
        return build_graph_with_sqlite(db_path)

    if backend == "none":
        print("🗄  No checkpointer (stateless)")
        return build_graph(checkpointer=None)

    # Default: memory (no extra deps, works out of the box)
    print("🗄  Using in-memory checkpointer")
    return build_graph_with_memory()
