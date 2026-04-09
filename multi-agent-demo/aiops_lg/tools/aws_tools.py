"""
LangChain versions of AWS CLI tools.

Original: aiops/tools/aws_cli_tools.py used @strands.tools.tool
Now:      @langchain_core.tools.tool so create_react_agent can consume them.

The business logic (boto3 calls) is identical — only the decorator changes.
Used by: ChangeDetectionAgent (and BrainAgent in the original, but Brain is now
         a plain LLM call in plan_node so it no longer needs these at runtime).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import boto3
from langchain_core.tools import tool


@tool
def get_resource_info(
    service: str,
    operation: str,
    parameters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute an AWS API call to list or describe resources.

    Args:
        service: AWS service name, e.g. 'ec2', 'lambda', 's3', 'rds'.
        operation: boto3 method name in snake_case, e.g. 'describe_instances',
                   'list_functions', 'describe_table'.
        parameters: Keyword arguments forwarded to the boto3 method.

    Returns:
        The AWS API response dict (ResponseMetadata stripped).
    """
    try:
        client = boto3.client(service)
        result: dict = getattr(client, operation)(**(parameters or {}))
        result.pop("ResponseMetadata", None)
        return result
    except Exception as exc:
        return {"error": str(exc)}


@tool
def get_resource_config(
    service: str,
    operation: str,
    parameters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute an AWS API call to retrieve detailed resource configuration.

    Args:
        service: AWS service name, e.g. 'ec2', 'rds', 'elbv2'.
        operation: boto3 method name in snake_case, e.g. 'describe_db_instances',
                   'describe_load_balancers'.
        parameters: Keyword arguments forwarded to the boto3 method.

    Returns:
        The AWS API response dict (ResponseMetadata stripped).
    """
    try:
        client = boto3.client(service)
        result: dict = getattr(client, operation)(**(parameters or {}))
        result.pop("ResponseMetadata", None)
        return result
    except Exception as exc:
        return {"error": str(exc)}


# Convenience list for injection into execute_node
AWS_CLI_TOOLS = [get_resource_info, get_resource_config]

# Agent types that need these tools in addition to their MCP gateway tools
AGENTS_NEEDING_AWS_CLI = {"ChangeDetectionAgent"}
