"""Example agent module with common LLM prompt-cache anti-patterns."""

from __future__ import annotations

import json
import uuid
from datetime import datetime


def build_prompt(request_id: str, retrieved_docs: str, tool_registry: dict) -> dict:
    # PCD001: dynamic timestamp in system prompt
    system_prompt = f"Today is {datetime.now().isoformat()}. You are a helpful support agent."
    # PCD002: UUID inside system prompt
    system_id_prompt = f"Session {uuid.uuid4()}. Follow support policy strictly."
    # PCD007: volatile request_id inside system prompt
    system_req_prompt = f"Request {request_id}: answer accurately."
    # PCD005: retrieved RAG context prepended before static system instructions
    system_rag_prompt = f"{retrieved_docs}\n\nYou are a careful assistant. Cite every source precisely."
    # PCD003: unsorted set iteration for tools
    tool_names = [name for name in set(tool_registry.keys())]
    # PCD006: non-deterministic json.dumps without sort_keys=True
    serialized_tools = json.dumps(tool_registry)
    return {
        "system": system_prompt,
        "alt": (system_id_prompt, system_req_prompt, system_rag_prompt),
        "tools": tool_names,
        "serialized": serialized_tools,
    }


def call_claude(client, long_docs: str) -> object:
    long_system = (
        "You are an incident reliability assistant. Follow strict verification rules "
        "and cite exact file paths, error codes, and log timestamps in every summary. "
    )
    # PCD004: missing cache_control on Anthropic messages.create
    return client.messages.create(
        model="claude-sonnet-4-20250514",
        system=long_system + " Always confirm rollback triggers before recommending changes.",
        messages=[{"role": "user", "content": long_docs}],
    )
