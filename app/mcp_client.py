"""Agents get their tools from the MCP server (Step 7), filtered by a per-agent ALLOW-LIST.

How it works:
1. load_server_tools() asks the MCP server "which tools do you have?" (langchain-mcp-adapters
   turns each MCP tool into a LangChain tool with the server's name, description and schema).
2. tools_for(agent) keeps ONLY the tools in AGENT_TOOL_ALLOWLIST[agent]. A tool that isn't
   listed is never bound to that agent's model and never put in its ToolNode, so the model
   can't see it, and a made-up call to it fails ("not a valid tool").
3. Each tool is wrapped (_StoreTool) to:
   - hide INJECTED_ARGS (thread_id) from the model and fill them in from code,
   - work in our SYNC graph (adapter tools are async-only),
   - return our usual {"ok": ..., "error": ...} dict, also when the server is down.
"""
import asyncio
import copy
import logging
from functools import lru_cache
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.tools import load_mcp_tools

from app.config import settings

logger = logging.getLogger(__name__)

# THE allow-list: one place that says which agent may use which tool (least privilege).
# The order agent can look up refunds but never create one; the general agent has no tools.
AGENT_TOOL_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "order_agent": ("get_order_status", "list_customer_orders", "get_refund_status"),
    "refund_agent": ("get_order_status", "get_refund_status", "request_refund"),
    "general_agent": (),
}

# Tool arguments that our CODE fills in. They are removed from the schema the model sees, and
# anything the model sends for them is overwritten. thread_id decides which conversation a
# refund belongs to (and its idempotency key), so the model must never choose it.
INJECTED_ARGS = frozenset({"thread_id"})


class MCPServerUnavailable(RuntimeError):
    """The tool server can't be reached while LOADING tools (startup)."""


def _connection(url: str) -> dict:
    return {"transport": "streamable_http", "url": url}


@lru_cache(maxsize=4)
def load_server_tools(url: str | None = None) -> dict[str, BaseTool]:
    """All tools the server offers, by name. Cached: one "list tools" call per process.

    The adapter tools keep only the connection settings and open a short session per call,
    so the cache stays valid even if the server restarts.
    """
    url = url or settings.mcp_server_url
    try:
        tools = asyncio.run(load_mcp_tools(None, connection=_connection(url)))
    except Exception as exc:  # noqa: BLE001  (connection refused arrives as an ExceptionGroup)
        raise MCPServerUnavailable(
            f"Can't reach the MCP tool server at {url}. Start it in another terminal with: "
            "python -m app.mcp_server"
        ) from exc
    return {t.name: t for t in tools}


def _visible_schema(schema: dict) -> dict:
    """The server's JSON schema minus the injected args: what the model is allowed to fill."""
    visible = copy.deepcopy(schema)
    for name in INJECTED_ARGS:
        visible.get("properties", {}).pop(name, None)
    visible["required"] = [r for r in visible.get("required", []) if r not in INJECTED_ARGS]
    return visible


def _result_from_message(msg: Any) -> dict:
    """Adapter ToolMessage -> our {"ok": ...} dict."""
    if getattr(msg, "status", None) == "error":
        # The SERVER rejected the call before our tool ran (e.g. a missing argument).
        text = " ".join(b.get("text", "") for b in msg.content if isinstance(b, dict)) if isinstance(msg.content, list) else str(msg.content)
        return {"ok": False, "error": "bad_tool_call", "message": text[:300]}
    artifact = getattr(msg, "artifact", None) or {}
    if isinstance(artifact.get("structured_content"), dict):
        return artifact["structured_content"]  # FastMCP sends our dict as structured content
    return {"ok": False, "error": "bad_tool_result", "message": "The tool server returned an unexpected result."}


def _wrap(mcp_tool: BaseTool) -> StructuredTool:
    schema = mcp_tool.args_schema if isinstance(mcp_tool.args_schema, dict) else mcp_tool.tool_call_schema.model_json_schema()
    visible = _visible_schema(schema)
    allowed_args = set(visible.get("properties", {}))
    needs = INJECTED_ARGS & set(schema.get("properties", {}))

    def _arguments(config: RunnableConfig, kwargs: dict) -> dict | None:
        # Keep only arguments the model may set (drops invented ones AND a fake thread_id) ...
        args = {k: v for k, v in kwargs.items() if k in allowed_args}
        # ... then add the injected ones from code.
        if "thread_id" in needs:
            thread_id = (config or {}).get("configurable", {}).get("thread_id")
            if not thread_id:
                return None
            args["thread_id"] = thread_id
        return args

    async def acall(config: RunnableConfig, **kwargs: Any) -> dict:
        args = _arguments(config, kwargs)
        if args is None:
            return {"ok": False, "error": "invalid_input", "message": "No conversation id for this tool call."}
        try:
            # Passing a ToolCall (not plain args) makes the adapter return a full ToolMessage,
            # including status="error" and the structured result (artifact).
            msg = await mcp_tool.ainvoke({"type": "tool_call", "name": mcp_tool.name, "args": args, "id": "mcp"})
        except Exception:  # noqa: BLE001
            # Server down / network error mid-chat. Same rule as every tool: never raise at
            # the agent. The error code also counts as a failed turn (Step 6 handoff).
            logger.exception("MCP call %s failed", mcp_tool.name)
            return {
                "ok": False,
                "error": "tool_server_unavailable",
                "message": "The store system is unavailable right now. Please try again later.",
            }
        return _result_from_message(msg)

    def call(config: RunnableConfig, **kwargs: Any) -> dict:
        # Our graph runs synchronously; ToolNode runs each tool in a worker thread, where
        # asyncio.run can start a fresh event loop for this one call.
        return asyncio.run(acall(config, **kwargs))

    return StructuredTool(
        name=mcp_tool.name,
        description=mcp_tool.description,
        args_schema=visible,
        func=call,
        coroutine=acall,  # used if the graph is ever run async (e.g. FastAPI in Step 8)
    )


def tools_for(agent: str, url: str | None = None) -> list[StructuredTool]:
    """The tools this agent may use, loaded from the MCP server. Fails fast if one is missing."""
    allowed = AGENT_TOOL_ALLOWLIST[agent]  # KeyError for an unknown agent: a bug, not a fallback
    available = load_server_tools(url)
    missing = [name for name in allowed if name not in available]
    if missing:
        raise RuntimeError(f"MCP server doesn't offer {missing} (needed by {agent}).")
    return [_wrap(available[name]) for name in allowed]
