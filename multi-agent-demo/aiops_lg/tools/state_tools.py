"""
LangChain replacements for aiops/tools/storage_tools.py.

Original: @strands.tools.tool + DynamoDB writes
Replaced: @langchain_core.tools.tool + in-memory state via a shared dict.

The execute_node passes a `findings_sink` dict by reference so that tools
called inside create_react_agent can push data back to the LangGraph state.
This is the standard LangGraph pattern for tool→state communication when
you cannot use ToolNode's built-in state injection.
"""

import json
from datetime import datetime, timezone
from typing import List, Optional

from langchain_core.tools import tool


def make_investigation_tools(
    investigation_id: str,
    alarm_summary: dict,
    task_id: str,
    findings_sink: dict,       # mutated in-place by tools; read back by execute_node
    all_findings: Optional[List[dict]] = None,  # findings accumulated so far in state
):
    """
    Factory: create a set of LangChain tools bound to a specific task execution.

    findings_sink keys written:
      "summary"         → str
      "key_findings"    → List[str]
      "evidence"        → List[str]
      "recommendations" → List[str]
      "final_result"    → dict   (only by RootCauseAnalysisAgent)
    """

    @tool
    def get_alarm_summary_tool() -> str:
        """Return the alarm summary for the current investigation."""
        return json.dumps(alarm_summary, default=str)

    @tool
    def get_investigation_context_tool() -> str:
        """Return accumulated findings so far for this investigation."""
        return json.dumps({
            "investigation_id": investigation_id,
            "alarm_summary": alarm_summary,
            "accumulated_findings": all_findings or [],
        }, default=str)

    @tool
    def get_investigation_summary_tool() -> str:
        """Return the full investigation summary including alarm info and all findings.

        Use this before composing a notification or final root-cause report.
        Returns alarm_summary, all completed task findings, and the investigation ID.
        """
        return json.dumps({
            "investigation_id": investigation_id,
            "alarm_summary": alarm_summary,
            "findings": all_findings or [],
            "total_findings": len(all_findings) if all_findings else 0,
        }, default=str, indent=2)

    @tool
    def store_task_findings_tool(
        summary: str,
        key_findings: List[str],
        evidence: Optional[List[str]] = None,
        recommendations: Optional[List[str]] = None,
    ) -> str:
        """
        Save structured findings from this task.
        Always call this at the end of your investigation.

        Args:
            summary: One-sentence overview of what you found.
            key_findings: Bullet-point list of important observations.
            evidence: Supporting log lines, metric values, event IDs, etc.
            recommendations: Follow-up investigation suggestions.
        """
        findings_sink["summary"] = summary
        findings_sink["key_findings"] = key_findings or []
        findings_sink["evidence"] = evidence or []
        findings_sink["recommendations"] = recommendations or []
        findings_sink["timestamp"] = datetime.now(timezone.utc).isoformat()
        return f"Findings saved for task {task_id}."

    @tool
    def store_final_result_tool(
        root_cause: str,
        findings: List[str],
        confidence: str,
        summary: str,
    ) -> str:
        """
        Store the final root-cause conclusion (used by RootCauseAnalysisAgent only).

        Args:
            root_cause: One definitive root-cause statement.
            findings: Top 3-5 supporting observations.
            confidence: "High / Medium / Low — <reason>"
            summary: Brief investigation summary.
        """
        findings_sink["final_result"] = {
            "root_cause": root_cause,
            "findings": findings,
            "confidence": confidence,
            "summary": summary,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        # Also populate standard fields so evaluate_node has something to read
        findings_sink["summary"] = root_cause
        findings_sink["key_findings"] = findings
        findings_sink["evidence"] = []
        findings_sink["recommendations"] = []
        return f"Final result stored for investigation {investigation_id}."

    return [
        get_alarm_summary_tool,
        get_investigation_context_tool,
        get_investigation_summary_tool,
        store_task_findings_tool,
        store_final_result_tool,
    ]
