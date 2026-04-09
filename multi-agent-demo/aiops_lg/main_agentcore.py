"""
BedrockAgentCoreApp wrapper — deploy this file to AgentCore Runtime.

Separated from main.py so that local code, tests, and the Streamlit UI
can import run_investigation / stream_investigation without pulling in the
AgentCore SDK.
"""

from __future__ import annotations

import json
import uuid

from bedrock_agentcore import BedrockAgentCoreApp
from aiops_lg.main import run_investigation

app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload: dict) -> dict:
    """Single entry point — no more message_type routing.

    Every incoming payload is treated as an alarm to investigate.
    The complete investigation runs synchronously within this one invocation.
    """
    alarm_raw = payload.get("alarm", payload.get("prompt", ""))
    investigation_id = payload.get("investigation_id", str(uuid.uuid4()))

    # Accept both raw text and pre-parsed alarm dicts
    if isinstance(alarm_raw, str):
        try:
            alarm = json.loads(alarm_raw)
        except json.JSONDecodeError:
            alarm = {"alarm_name": alarm_raw, "raw": alarm_raw}
    else:
        alarm = alarm_raw

    final_state = run_investigation(alarm, investigation_id)

    return {
        "investigation_id": investigation_id,
        "confidence": final_state["confidence"],
        "hypothesis": final_state["hypothesis"],
        "tasks_executed": final_state["tasks_executed"],
        "status": "complete",
    }


if __name__ == "__main__":
    app.run()
